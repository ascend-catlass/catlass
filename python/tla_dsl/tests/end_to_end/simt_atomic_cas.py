"""SIMT atomic compare-and-swap regression; run while holding the project's NPU lock."""

from __future__ import annotations

import argparse
import json
import struct

from catlass import tla

OUTPUT_ELEMS = 256
RECORD_ELEMS = 256

# (label, torch dtype, unsigned view, threads)
GM_CASES = (
    ("i32", "int32", None, 32),
    ("i32", "int32", None, 49),
    ("u32", "int32", "uint32", 32),
    ("f32", "float32", None, 32),
    ("f32", "float32", None, 49),
    ("i64", "int64", None, 32),
    ("i64", "int64", None, 49),
    ("u64", "int64", "uint64", 32),
)

# UB is private to a block, so UB cases always run with block_num=1. The
# hardware UB atom unit has no 64-bit forms, so i64/u64 are GM-only.
UB_CASES = (
    ("i32", "int32", None, 32),
    ("i32", "int32", None, 49),
    ("u32", "int32", "uint32", 32),
    ("f32", "float32", None, 32),
    ("f32", "float32", None, 49),
)

_TLA_TYPES = {
    "float32": tla.Float32,
    "int32": tla.Int32,
    "uint32": tla.UInt32,
}


def _bits(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def _signed32(bits: int) -> int:
    return bits - (1 << 32) if bits >= (1 << 31) else bits


def make_gm_kernel(threads, record_kind):
    @tla.kernel
    def kernel(compare: tla.Tensor, newval: tla.Tensor, output: tla.Tensor, oldvals: tla.Tensor) -> None:
        block = tla.arch.block_idx()
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=threads):
                tx, _, _ = tla.arch.thread_idx()
                index = block * threads + tx
                old = tla.arch.atomic_cas(output.ptr + index, compare[index], newval[index])
                oldvals[index] = old.to(record_kind)
            tla.pipe_barrier(tla.pipes.ALL)

    return kernel


def check_gm_case(torch, case, blocks, npu_arch):
    from catlass.tla.runtime import from_dlpack

    label, dtype_name, view_name, threads = case
    dtype = getattr(torch, dtype_name)
    is_float = dtype.is_floating_point
    count = threads * blocks
    if count > OUTPUT_ELEMS:
        raise AssertionError(f"case exceeds output capacity: {count} > {OUTPUT_ELEMS}")

    # Element i starts at base+i. Even elements compare against that value and
    # swap to 200; odd elements compare against base+i+1 and miss. The returned
    # old value is base+i in both cases.
    base = 10 if not is_float else 10.0
    init = torch.tensor(
        [base + i if not is_float else base + float(i) for i in range(count)],
        dtype=dtype,
        device="npu",
    )
    compare = torch.tensor(
        [
            (base + i if i % 2 == 0 else base + i + 1)
            if not is_float
            else (base + float(i) if i % 2 == 0 else base + float(i) + 1.0)
            for i in range(count)
        ],
        dtype=dtype,
        device="npu",
    )
    newval = torch.full((count,), 200.0 if is_float else 200, dtype=dtype, device="npu")
    output = torch.full((OUTPUT_ELEMS,), 7, dtype=dtype, device="npu")
    output[:count] = init
    record_dtype = torch.float32 if is_float else torch.int64
    record_kind = tla.Float32 if is_float else tla.Int64
    oldvals = torch.zeros((RECORD_ELEMS,), dtype=record_dtype, device="npu")

    view = getattr(torch, view_name) if view_name else None
    compare_arg = from_dlpack(
        compare.view(view) if view else compare, layout_tag=tla.arch.RowMajor
    )
    newval_arg = from_dlpack(
        newval.view(view) if view else newval, layout_tag=tla.arch.RowMajor
    )
    output_arg = from_dlpack(
        output.view(view) if view else output, layout_tag=tla.arch.RowMajor
    )
    oldvals_arg = from_dlpack(oldvals, layout_tag=tla.arch.RowMajor)

    artifact = tla.compile(
        make_gm_kernel(threads, record_kind),
        compare_arg,
        newval_arg,
        output_arg,
        oldvals_arg,
        options=f"--npu-arch {npu_arch}",
    )
    artifact(compare_arg, newval_arg, output_arg, oldvals_arg, block_num=blocks)
    torch.npu.synchronize()

    actual = output.cpu()
    expected = [
        (200 if i % 2 == 0 else base + i)
        if not is_float
        else (200.0 if i % 2 == 0 else base + float(i))
        for i in range(count)
    ]
    if is_float:
        exp_t = torch.tensor(expected, dtype=torch.float32)
        got = actual[:count]
        if not torch.equal(got, exp_t):
            raise AssertionError(f"output mismatch: {got.tolist()} expected {expected}")
    else:
        got = actual[:count].to(torch.int64)
        exp_t = torch.tensor(expected, dtype=torch.int64)
        if not torch.equal(got, exp_t):
            raise AssertionError(f"output mismatch: {got.tolist()} expected {expected}")

    old_cpu = oldvals[:count].cpu()
    old_expected = [
        (base + i) if not is_float else (base + float(i)) for i in range(count)
    ]
    if is_float:
        if not torch.equal(old_cpu, torch.tensor(old_expected, dtype=torch.float32)):
            raise AssertionError(
                f"old values mismatch: {old_cpu.tolist()} expected {old_expected}"
            )
    else:
        if not torch.equal(old_cpu.to(torch.int64), torch.tensor(old_expected, dtype=torch.int64)):
            raise AssertionError(
                f"old values mismatch: {old_cpu.to(torch.int64).tolist()} expected {old_expected}"
            )

    # Elements past the active range must keep their guard value.
    guard = actual[count:]
    if not torch.all(guard == (7.0 if is_float else 7)):
        raise AssertionError("guard elements changed")

    return {
        "dtype": label,
        "space": "gm",
        "threads": threads,
        "blocks": blocks,
        "passed": True,
    }


def make_ub_kernel(threads, tla_dtype, record_kind):
    @tla.kernel
    def kernel(compare: tla.Tensor, newval: tla.Tensor, output: tla.Tensor, oldvals: tla.Tensor) -> None:
        ub_loaded = tla.flag("ub_loaded", tla.pipes.MTE2, tla.pipes.VECTOR)
        vec_done = tla.flag("vec_done", tla.pipes.VECTOR, tla.pipes.MTE3)
        out_ub_ptr = tla.allocate(OUTPUT_ELEMS, tla_dtype, tla.AddressSpace.ub, 256)
        out_ub = tla.make_tensor_like(out_ub_ptr, output, tla.arch.RowMajor)

        with tla.vector():
            tla.copy(out_ub, output)
            tla.set_flag(ub_loaded)
            tla.wait_flag(ub_loaded)
            with tla.vec.func(mode="simt", thread_block_dim=threads):
                tx, _, _ = tla.arch.thread_idx()
                old = tla.arch.atomic_cas(out_ub.ptr + tx, compare[tx], newval[tx])
                oldvals[tx] = old.to(record_kind)
            tla.set_flag(vec_done)
            tla.wait_flag(vec_done)
            tla.copy(output, out_ub)
            tla.pipe_barrier(tla.pipes.ALL)

    return kernel


def check_ub_case(torch, case, npu_arch):
    from catlass.tla.runtime import from_dlpack

    label, dtype_name, view_name, threads = case
    dtype = getattr(torch, dtype_name)
    is_float = dtype.is_floating_point
    tla_dtype = _TLA_TYPES[view_name or dtype_name]

    base = 10 if not is_float else 10.0
    init = torch.tensor(
        [base + i if not is_float else base + float(i) for i in range(threads)],
        dtype=dtype,
        device="npu",
    )
    compare = torch.tensor(
        [
            (base + i if i % 2 == 0 else base + i + 1)
            if not is_float
            else (base + float(i) if i % 2 == 0 else base + float(i) + 1.0)
            for i in range(threads)
        ],
        dtype=dtype,
        device="npu",
    )
    newval = torch.full((threads,), 200.0 if is_float else 200, dtype=dtype, device="npu")
    output = torch.full((OUTPUT_ELEMS,), 7, dtype=dtype, device="npu")
    output[:threads] = init
    record_dtype = torch.float32 if is_float else torch.int64
    record_kind = tla.Float32 if is_float else tla.Int64
    oldvals = torch.zeros((RECORD_ELEMS,), dtype=record_dtype, device="npu")

    view = getattr(torch, view_name) if view_name else None
    compare_arg = from_dlpack(
        compare.view(view) if view else compare, layout_tag=tla.arch.RowMajor
    )
    newval_arg = from_dlpack(
        newval.view(view) if view else newval, layout_tag=tla.arch.RowMajor
    )
    output_arg = from_dlpack(
        output.view(view) if view else output, layout_tag=tla.arch.RowMajor
    )
    oldvals_arg = from_dlpack(oldvals, layout_tag=tla.arch.RowMajor)

    artifact = tla.compile(
        make_ub_kernel(threads, tla_dtype, record_kind),
        compare_arg,
        newval_arg,
        output_arg,
        oldvals_arg,
        options=f"--npu-arch {npu_arch}",
    )
    artifact(compare_arg, newval_arg, output_arg, oldvals_arg, block_num=1)
    torch.npu.synchronize()

    actual = output.cpu()
    expected = [
        (200 if i % 2 == 0 else base + i)
        if not is_float
        else (200.0 if i % 2 == 0 else base + float(i))
        for i in range(threads)
    ]
    if is_float:
        exp_t = torch.tensor(expected, dtype=torch.float32)
        got = actual[:threads]
        if not torch.equal(got, exp_t):
            raise AssertionError(f"ub output mismatch: {got.tolist()} expected {expected}")
    else:
        got = actual[:threads].to(torch.int64)
        exp_t = torch.tensor(expected, dtype=torch.int64)
        if not torch.equal(got, exp_t):
            raise AssertionError(f"ub output mismatch: {got.tolist()} expected {expected}")

    old_cpu = oldvals[:threads].cpu()
    old_expected = [
        (base + i) if not is_float else (base + float(i)) for i in range(threads)
    ]
    if is_float:
        if not torch.equal(old_cpu, torch.tensor(old_expected, dtype=torch.float32)):
            raise AssertionError(
                f"ub old values mismatch: {old_cpu.tolist()} expected {old_expected}"
            )
    else:
        if not torch.equal(old_cpu.to(torch.int64), torch.tensor(old_expected, dtype=torch.int64)):
            raise AssertionError(
                f"ub old values mismatch: {old_cpu.to(torch.int64).tolist()} expected {old_expected}"
            )

    guard = actual[threads:]
    if not torch.all(guard == 7):
        raise AssertionError("ub guard elements changed")

    return {
        "dtype": label,
        "space": "ub",
        "threads": threads,
        "blocks": 1,
        "passed": True,
    }


def make_gm_contention_kernel(threads):
    @tla.kernel
    def kernel(slot: tla.Tensor, results: tla.Tensor) -> None:
        block = tla.arch.block_idx()
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=threads):
                tx, _, _ = tla.arch.thread_idx()
                index = block * threads + tx
                old = tla.arch.atomic_cas(slot.ptr, tla.Int32(0), tla.Int32(1))
                results[index] = old
            tla.pipe_barrier(tla.pipes.ALL)

    return kernel


def check_gm_contention(torch, blocks, npu_arch):
    from catlass.tla.runtime import from_dlpack

    threads = 32
    count = blocks * threads
    slot = torch.zeros((1,), dtype=torch.int32, device="npu")
    results = torch.full((count,), -1, dtype=torch.int32, device="npu")
    slot_arg = from_dlpack(slot, layout_tag=tla.arch.RowMajor)
    results_arg = from_dlpack(results, layout_tag=tla.arch.RowMajor)

    artifact = tla.compile(
        make_gm_contention_kernel(threads),
        slot_arg,
        results_arg,
        options=f"--npu-arch {npu_arch}",
    )
    artifact(slot_arg, results_arg, block_num=blocks)
    torch.npu.synchronize()

    actual_slot = slot.cpu().item()
    result_cpu = results.cpu().tolist()
    winners = result_cpu.count(0)
    if winners != 1:
        raise AssertionError(f"expected exactly one winner, got {winners}: {result_cpu}")
    if any(value not in (0, 1) for value in result_cpu):
        raise AssertionError(f"unexpected old values: {result_cpu}")
    if actual_slot != 1:
        raise AssertionError(f"slot={actual_slot} expected 1")

    return {
        "dtype": "i32",
        "space": "gm",
        "threads": threads,
        "blocks": blocks,
        "passed": True,
        "case": "contention",
    }


def make_ub_contention_kernel(threads, tla_dtype, record_kind, compare_literal, value_literal):
    @tla.kernel
    def kernel(slot: tla.Tensor, results: tla.Tensor) -> None:
        ub_loaded = tla.flag("ub_loaded", tla.pipes.MTE2, tla.pipes.VECTOR)
        vec_done = tla.flag("vec_done", tla.pipes.VECTOR, tla.pipes.MTE3)
        slot_ub_ptr = tla.allocate(1, tla_dtype, tla.AddressSpace.ub, 256)
        slot_ub = tla.make_tensor_like(slot_ub_ptr, slot, tla.arch.RowMajor)

        with tla.vector():
            tla.copy(slot_ub, slot)
            tla.set_flag(ub_loaded)
            tla.wait_flag(ub_loaded)
            with tla.vec.func(mode="simt", thread_block_dim=threads):
                tx, _, _ = tla.arch.thread_idx()
                old = tla.arch.atomic_cas(slot_ub.ptr, compare_literal, value_literal)
                results[tx] = old.to(record_kind)
            tla.set_flag(vec_done)
            tla.wait_flag(vec_done)
            tla.copy(slot, slot_ub)
            tla.pipe_barrier(tla.pipes.ALL)

    return kernel


def check_ub_contention(torch, npu_arch):
    from catlass.tla.runtime import from_dlpack

    threads = 32
    for label, dtype_name, view_name, tla_dtype, record_kind, cmp_lit, val_lit in (
        ("i32", "int32", None, tla.Int32, tla.Int64, 0, 1),
        ("f32", "float32", None, tla.Float32, tla.Float32, 0.0, 1.0),
    ):
        dtype = getattr(torch, dtype_name)
        is_float = dtype.is_floating_point
        slot = torch.zeros((1,), dtype=dtype, device="npu")
        record_dtype = torch.float32 if is_float else torch.int64
        results = torch.full((threads,), -1, dtype=record_dtype, device="npu")
        view = getattr(torch, view_name) if view_name else None
        slot_arg = from_dlpack(
            slot.view(view) if view else slot, layout_tag=tla.arch.RowMajor
        )
        results_arg = from_dlpack(results, layout_tag=tla.arch.RowMajor)
        artifact = tla.compile(
            make_ub_contention_kernel(
                threads, tla_dtype, record_kind, cmp_lit, val_lit
            ),
            slot_arg,
            results_arg,
            options=f"--npu-arch {npu_arch}",
        )
        artifact(slot_arg, results_arg, block_num=1)
        torch.npu.synchronize()

        result_cpu = results.cpu().tolist()
        winners = result_cpu.count(0.0 if is_float else 0)
        if winners != 1:
            raise AssertionError(
                f"ub {label} contention expected one winner, got {winners}: {result_cpu}"
            )
        final_value = slot.cpu().item()
        if final_value != (1.0 if is_float else 1):
            raise AssertionError(f"ub {label} slot={final_value} expected 1")

    return {
        "dtype": "i32,f32",
        "space": "ub",
        "threads": threads,
        "blocks": 1,
        "passed": True,
        "case": "contention",
    }


def make_f32_special_kernel(threads):
    @tla.kernel
    def kernel(compare: tla.Tensor, newval: tla.Tensor, output: tla.Tensor, oldvals: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=threads):
                tx, _, _ = tla.arch.thread_idx()
                old = tla.arch.atomic_cas(output.ptr + tx, compare[tx], newval[tx])
                oldvals[tx] = old
            tla.pipe_barrier(tla.pipes.ALL)

    return kernel


# The device atom unit compares f32 operands bitwise, not by IEEE numeric
# equality. Measured on Ascend 950: matching NaN payloads swap even though the
# value is NaN, +0.0 and -0.0 do not compare equal, and infinities compare by
# identical bits. The old value and stored NaN preserve the input bit pattern.
_F32_SPECIAL_CASES = (
    ("nan_vs_nan", 0x7FC00000, 0x7FC00000, 0x3F800000, 0x3F800000, 0x7FC00000),
    ("num_vs_nan", 0x3F800000, 0x7FC00000, 0x40000000, 0x3F800000, 0x3F800000),
    ("nan_vs_num", 0x7FC00000, 0x3F800000, 0x40000000, 0x7FC00000, 0x7FC00000),
    ("pos0_vs_neg0", 0x00000000, 0x80000000, 0x40400000, 0x00000000, 0x00000000),
    ("neg0_vs_pos0", 0x80000000, 0x00000000, 0x40800000, 0x80000000, 0x80000000),
    ("pos0_vs_pos0", 0x00000000, 0x00000000, 0x40A00000, 0x40A00000, 0x00000000),
    ("inf_vs_inf", 0x7F800000, 0x7F800000, 0x40C00000, 0x40C00000, 0x7F800000),
    ("ninf_vs_ninf", 0xFF800000, 0xFF800000, 0x40E00000, 0x40E00000, 0xFF800000),
    ("inf_vs_ninf", 0x7F800000, 0xFF800000, 0x41000000, 0x7F800000, 0x7F800000),
    ("max_vs_max", 0x7F7FFFFF, 0x7F7FFFFF, 0x41100000, 0x41100000, 0x7F7FFFFF),
    ("nan_store", 0x3F800000, 0x3F800000, 0x7FC00000, 0x7FC00000, 0x3F800000),
    ("nan_payload_diff", 0x7FC00001, 0x7FC00000, 0x41200000, 0x7FC00001, 0x7FC00001),
    ("nan_negative", 0xFFC00000, 0x7FC00000, 0x41300000, 0xFFC00000, 0xFFC00000),
    ("nan_same_payload", 0x7FC00001, 0x7FC00001, 0x41400000, 0x41400000, 0x7FC00001),
    ("neg0_same_bits", 0x80000000, 0x80000000, 0x41500000, 0x41500000, 0x80000000),
)


def check_f32_special_values(torch, npu_arch):
    from catlass.tla.runtime import from_dlpack

    cases = list(_F32_SPECIAL_CASES)
    pad = 16 - len(cases)
    cases += [("pad", 0x3F800000, 0x40000000, 0x40400000, 0x3F800000, 0x3F800000)] * pad
    threads = 16

    init_bits = [c[1] for c in cases]
    compare_bits = [c[2] for c in cases]
    new_bits = [c[3] for c in cases]
    expected_out_bits = [c[4] for c in cases]
    expected_old_bits = [c[5] for c in cases]

    init = torch.tensor([_bits(b) for b in init_bits], dtype=torch.float32, device="npu")
    compare = torch.tensor([_bits(b) for b in compare_bits], dtype=torch.float32, device="npu")
    newval = torch.tensor([_bits(b) for b in new_bits], dtype=torch.float32, device="npu")
    output = init.clone()
    oldvals = torch.zeros_like(init)

    compare_arg = from_dlpack(compare, layout_tag=tla.arch.RowMajor)
    newval_arg = from_dlpack(newval, layout_tag=tla.arch.RowMajor)
    output_arg = from_dlpack(output, layout_tag=tla.arch.RowMajor)
    oldvals_arg = from_dlpack(oldvals, layout_tag=tla.arch.RowMajor)
    artifact = tla.compile(
        make_f32_special_kernel(threads),
        compare_arg,
        newval_arg,
        output_arg,
        oldvals_arg,
        options=f"--npu-arch {npu_arch}",
    )
    artifact(compare_arg, newval_arg, output_arg, oldvals_arg, block_num=1)
    torch.npu.synchronize()

    out_bits = output.cpu().view(torch.int32).tolist()
    old_bits = oldvals.cpu().view(torch.int32).tolist()
    for i, (name, *_) in enumerate(cases):
        got_out = out_bits[i] & 0xFFFFFFFF
        got_old = old_bits[i] & 0xFFFFFFFF
        if got_out != expected_out_bits[i] or got_old != expected_old_bits[i]:
            raise AssertionError(
                f"f32 special case {name}: out=0x{got_out:08x} (expected "
                f"0x{expected_out_bits[i]:08x}) old=0x{got_old:08x} "
                f"(expected 0x{expected_old_bits[i]:08x})"
            )

    return {
        "dtype": "f32",
        "space": "gm",
        "threads": threads,
        "blocks": 1,
        "passed": True,
        "case": "f32-special",
    }


def check_error_cases(torch, npu_arch):
    """Compile-only error paths; no kernel is launched."""
    from catlass.tla.runtime import from_dlpack

    results = []

    def expect_error(name, match, make_kernel, type_args):
        try:
            tla.compile(make_kernel(), *type_args, options=f"--npu-arch {npu_arch}")
        except Exception as error:
            if match not in str(error):
                raise AssertionError(
                    f"{name}: error did not mention {match!r}: {error}"
                ) from error
            results.append({"case": name, "passed": True})
            return
        raise AssertionError(f"{name}: expected an error containing {match!r}")

    # 64-bit pointee in UB.
    def make_ub64():
        @tla.kernel
        def kernel(out: tla.Tensor) -> None:
            with tla.vector():
                with tla.vec.func(mode="simt", thread_block_dim=32):
                    p = tla.arch.get_dyn_ub(tla.Int64)
                    tla.arch.atomic_cas(p, tla.Int64(0), tla.Int64(1))

        return kernel

    out_i64 = torch.zeros((16,), dtype=torch.int64, device="npu")
    expect_error(
        "ub-i64",
        "only supported on gm",
        make_ub64,
        (from_dlpack(out_i64, layout_tag=tla.arch.RowMajor),),
    )

    # Scalar f16 / bf16 are not provided by the atom CAS unit.
    for name, dtype_name, tla_dtype in (
        ("f16", "float16", tla.Float16),
        ("bf16", "bfloat16", tla.BFloat16),
    ):

        def make_unsupported(tla_dtype=tla_dtype):
            @tla.kernel
            def kernel(out: tla.Tensor) -> None:
                with tla.vector():
                    with tla.vec.func(mode="simt", thread_block_dim=32):
                        tla.arch.atomic_cas(out.ptr, tla_dtype(0), tla_dtype(1))

            return kernel

        arg = torch.zeros((16,), dtype=getattr(torch, dtype_name), device="npu")
        expect_error(
            name,
            "unsupported pointee type",
            make_unsupported,
            (from_dlpack(arg, layout_tag=tla.arch.RowMajor),),
        )

    # Non-SIMT regions reject the call rather than falling back.
    def make_scalar_region():
        @tla.kernel
        def kernel(out: tla.Tensor) -> None:
            with tla.vector():
                tla.arch.atomic_cas(out.ptr, tla.Float32(0.0), tla.Float32(1.0))

        return kernel

    def make_simd_region():
        @tla.kernel
        def kernel(out: tla.Tensor) -> None:
            with tla.vector():
                with tla.vec.func(mode="simd"):
                    tla.arch.atomic_cas(out.ptr, tla.Float32(0.0), tla.Float32(1.0))

        return kernel

    arg_f32 = torch.zeros((16,), dtype=torch.float32, device="npu")
    f32_arg = from_dlpack(arg_f32, layout_tag=tla.arch.RowMajor)
    expect_error(
        "scalar-region",
        "SIMD/scalar form of atomic_cas is not implemented yet",
        make_scalar_region,
        (f32_arg,),
    )
    expect_error(
        "simd-region",
        "SIMD/scalar form of atomic_cas is not implemented yet",
        make_simd_region,
        (f32_arg,),
    )

    # Pointer must be built inside the SIMT region.
    def make_outside_ptr():
        @tla.kernel
        def kernel(out: tla.Tensor) -> None:
            with tla.vector():
                p = out.ptr + 1
                with tla.vec.func(mode="simt", thread_block_dim=32):
                    tla.arch.atomic_cas(p, tla.Int32(0), tla.Int32(1))

        return kernel

    out_i32 = torch.zeros((16,), dtype=torch.int32, device="npu")
    expect_error(
        "pointer-outside-region",
        "ptr must be built inside the SIMT region",
        make_outside_ptr,
        (from_dlpack(out_i32, layout_tag=tla.arch.RowMajor),),
    )

    return {
        "dtype": "error-paths",
        "space": "-",
        "threads": 0,
        "blocks": 0,
        "passed": True,
        "case": "error-paths",
        "checked": results,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--npu-arch", default="3510")
    parser.add_argument("--only", default="", help="run one label, e.g. i32")
    args = parser.parse_args()

    import torch

    torch.npu.set_device(args.device)

    failures = 0

    def run(name, fn):
        nonlocal failures
        if args.only and args.only != name:
            return
        try:
            print(json.dumps(fn()))
        except Exception as error:
            failures += 1
            print(json.dumps({"case": name, "passed": False, "error": str(error)}))

    run("contention", lambda: check_gm_contention(torch, max(args.blocks, 4), args.npu_arch))
    run("ub-contention", lambda: check_ub_contention(torch, args.npu_arch))
    run("f32-special", lambda: check_f32_special_values(torch, args.npu_arch))
    run("error-paths", lambda: check_error_cases(torch, args.npu_arch))

    for case in GM_CASES:
        if args.only and args.only != case[0]:
            continue
        try:
            print(json.dumps(check_gm_case(torch, case, args.blocks, args.npu_arch)))
        except Exception as error:
            failures += 1
            print(json.dumps({"dtype": case[0], "space": "gm", "threads": case[3], "passed": False, "error": str(error)}))

    for case in UB_CASES:
        if args.only and args.only != case[0]:
            continue
        try:
            print(json.dumps(check_ub_case(torch, case, args.npu_arch)))
        except Exception as error:
            failures += 1
            print(json.dumps({"dtype": case[0], "space": "ub", "threads": case[3], "passed": False, "error": str(error)}))

    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
