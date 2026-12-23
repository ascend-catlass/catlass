"""SIMT atomic bitwise OR regression; run while holding the project's NPU lock."""

from __future__ import annotations

import argparse
import json

from catlass import tla

GUARD_INT = -13
OUTPUT_ELEMS = 256

# (label, torch dtype, unsigned view, threads)
GM_CASES = (
    ("i32", "int32", None, 32),
    ("i32", "int32", None, 49),
    ("u32", "int32", "uint32", 32),
    ("u32", "int32", "uint32", 49),
    ("i64", "int64", None, 32),
    ("i64", "int64", None, 49),
    ("u64", "int64", "uint64", 32),
    ("u64", "int64", "uint64", 49),
)

# UB is private to a block, so UB cases always run with block_num=1. The
# hardware UB atom unit has no 64-bit forms, so i64/u64 are GM-only.
UB_CASES = (
    ("i32", "int32", None, 32),
    ("i32", "int32", None, 49),
    ("u32", "int32", "uint32", 32),
    ("u32", "int32", "uint32", 49),
)

_TLA_TYPES = {
    "int32": tla.Int32,
    "uint32": tla.UInt32,
}


def _signed(value: int, bits: int) -> int:
    value &= (1 << bits) - 1
    if value >= 1 << (bits - 1):
        value -= 1 << bits
    return value


def _case_pattern(i: int, bits: int) -> tuple[int, int]:
    """Initial value and OR mask for element ``i``.

    The pattern includes negative/high-bit values so signed and unsigned bit
    semantics are both exercised.
    """
    init = _signed(-5 - i, bits) if i % 3 == 0 else _signed(GUARD_INT + i, bits)
    if i % 4 == 0:
        mask = 1 << (bits - 1)  # set the sign bit
    elif i % 4 == 1:
        mask = 1 << (i % (bits - 1))
    elif i % 4 == 2:
        mask = -1 & ((1 << 8) - 1)
    else:
        mask = 0
    if bits == 64 and i % 4 == 2:
        mask = (1 << 63) | 0xF
    return init, _signed(mask, bits)


def make_gm_kernel(threads):
    @tla.kernel
    def kernel(mask: tla.Tensor, output: tla.Tensor, oldvals: tla.Tensor) -> None:
        block = tla.arch.block_idx()
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=threads):
                tx, _, _ = tla.arch.thread_idx()
                index = block * threads + tx
                old = tla.arch.atomic_or(output.ptr + index, mask[index])
                oldvals[index] = old
            tla.pipe_barrier(tla.pipes.ALL)

    return kernel


def check_gm_case(torch, case, blocks, npu_arch):
    from catlass.tla.runtime import from_dlpack

    label, dtype_name, view_name, threads = case
    dtype = getattr(torch, dtype_name)
    is_64 = dtype_name == "int64"
    bits = 64 if is_64 else 32
    count = threads * blocks
    if count > OUTPUT_ELEMS:
        raise AssertionError(f"case exceeds output capacity: {count} > {OUTPUT_ELEMS}")

    init_list = []
    mask_list = []
    out_expected = []
    old_expected = []
    for i in range(count):
        init, mask = _case_pattern(i, bits)
        init_list.append(init)
        mask_list.append(mask)
        out_expected.append(_signed(init | mask, bits))
        old_expected.append(init)

    mask = torch.tensor(mask_list, dtype=dtype, device="npu")
    output = torch.full((OUTPUT_ELEMS,), GUARD_INT, dtype=dtype, device="npu")
    output[:count] = torch.tensor(init_list, dtype=dtype, device="npu")
    oldvals = torch.zeros((count,), dtype=dtype, device="npu")
    view = getattr(torch, view_name) if view_name else None

    mask_arg = from_dlpack(mask.view(view) if view else mask, layout_tag=tla.arch.RowMajor)
    output_arg = from_dlpack(output.view(view) if view else output, layout_tag=tla.arch.RowMajor)
    oldvals_arg = from_dlpack(oldvals.view(view) if view else oldvals, layout_tag=tla.arch.RowMajor)

    artifact = tla.compile(
        make_gm_kernel(threads),
        mask_arg,
        output_arg,
        oldvals_arg,
        options=f"--npu-arch {npu_arch}",
    )
    artifact(mask_arg, output_arg, oldvals_arg, block_num=blocks)
    torch.npu.synchronize()

    actual = output.cpu().tolist()
    old_cpu = oldvals.cpu().tolist()
    for i in range(count):
        if actual[i] != out_expected[i]:
            raise AssertionError(
                f"{label} gm element {i}: output={actual[i]} expected {out_expected[i]}"
            )
        if old_cpu[i] != old_expected[i]:
            raise AssertionError(
                f"{label} gm element {i}: old={old_cpu[i]} expected {old_expected[i]}"
            )
    guard = output.cpu()[count:]
    if not torch.all(guard == GUARD_INT):
        raise AssertionError(f"{label} gm guard elements changed")

    return {
        "dtype": label,
        "space": "gm",
        "threads": threads,
        "blocks": blocks,
        "passed": True,
    }


def make_ub_kernel(threads, tla_dtype):
    @tla.kernel
    def kernel(mask: tla.Tensor, output: tla.Tensor, oldvals: tla.Tensor) -> None:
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
                old = tla.arch.atomic_or(out_ub.ptr + tx, mask[tx])
                oldvals[tx] = old
            tla.set_flag(vec_done)
            tla.wait_flag(vec_done)
            tla.copy(output, out_ub)
            tla.pipe_barrier(tla.pipes.ALL)

    return kernel


def check_ub_case(torch, case, npu_arch):
    from catlass.tla.runtime import from_dlpack

    label, dtype_name, view_name, threads = case
    dtype = getattr(torch, dtype_name)
    tla_dtype = _TLA_TYPES[view_name or dtype_name]
    bits = 32

    init_list = []
    mask_list = []
    out_expected = []
    old_expected = []
    for i in range(threads):
        init, mask = _case_pattern(i, bits)
        init_list.append(init)
        mask_list.append(mask)
        out_expected.append(_signed(init | mask, bits))
        old_expected.append(init)

    mask = torch.tensor(mask_list, dtype=dtype, device="npu")
    output = torch.full((OUTPUT_ELEMS,), GUARD_INT, dtype=dtype, device="npu")
    output[:threads] = torch.tensor(init_list, dtype=dtype, device="npu")
    oldvals = torch.zeros((threads,), dtype=dtype, device="npu")
    view = getattr(torch, view_name) if view_name else None

    mask_arg = from_dlpack(mask.view(view) if view else mask, layout_tag=tla.arch.RowMajor)
    output_arg = from_dlpack(output.view(view) if view else output, layout_tag=tla.arch.RowMajor)
    oldvals_arg = from_dlpack(oldvals.view(view) if view else oldvals, layout_tag=tla.arch.RowMajor)

    artifact = tla.compile(
        make_ub_kernel(threads, tla_dtype),
        mask_arg,
        output_arg,
        oldvals_arg,
        options=f"--npu-arch {npu_arch}",
    )
    artifact(mask_arg, output_arg, oldvals_arg, block_num=1)
    torch.npu.synchronize()

    actual = output.cpu().tolist()
    old_cpu = oldvals.cpu().tolist()
    for i in range(threads):
        if actual[i] != out_expected[i]:
            raise AssertionError(
                f"{label} ub element {i}: output={actual[i]} expected {out_expected[i]}"
            )
        if old_cpu[i] != old_expected[i]:
            raise AssertionError(
                f"{label} ub element {i}: old={old_cpu[i]} expected {old_expected[i]}"
            )
    guard = output.cpu()[threads:]
    if not torch.all(guard == GUARD_INT):
        raise AssertionError(f"{label} ub guard elements changed")

    return {
        "dtype": label,
        "space": "ub",
        "threads": threads,
        "blocks": 1,
        "passed": True,
    }


def make_gm_contention_kernel(threads):
    @tla.kernel
    def kernel(slot: tla.Tensor, bits_in: tla.Tensor, results: tla.Tensor) -> None:
        block = tla.arch.block_idx()
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=threads):
                tx, _, _ = tla.arch.thread_idx()
                index = block * threads + tx
                old = tla.arch.atomic_or(slot.ptr, bits_in[index])
                results[index] = old
            tla.pipe_barrier(tla.pipes.ALL)

    return kernel


def _check_contention_oldvals(label, result_cpu, bits_width):
    """Verify each thread's returned old value against the serialized prefix OR.

    Every thread ORs a distinct bit into a zero-initialized slot. In the actual
    execution order the i-th thread sees the OR of all earlier threads' bits,
    so sorting by the number of set bits recovers that order and lets us check
    every returned old value exactly. This also rejects an all-zero old value.
    """
    mask = (1 << bits_width) - 1
    records = []
    for i, raw in enumerate(result_cpu):
        old = int(raw) & mask
        own_bit = 1 << i
        if old & own_bit:
            raise AssertionError(
                f"{label} contention thread {i} old={old:#x} already holds its own bit"
            )
        records.append((old.bit_count(), i, old))
    records.sort()
    accumulated = 0
    for order, (_, i, old) in enumerate(records):
        if old != accumulated:
            raise AssertionError(
                f"{label} contention thread {i} old={old:#x} at rank {order}, "
                f"expected {accumulated:#x}"
            )
        accumulated |= 1 << i
    expected_final = (1 << bits_width) - 1
    if accumulated != expected_final:
        raise AssertionError(
            f"{label} contention accumulated={accumulated:#x} expected {expected_final:#x}"
        )


def check_gm_contention(torch, label, dtype_name, view_name, blocks, threads, npu_arch):
    from catlass.tla.runtime import from_dlpack

    dtype = getattr(torch, dtype_name)
    bits_width = 64 if dtype_name == "int64" else 32
    count = blocks * threads
    if count != bits_width:
        raise AssertionError(f"contention expects one thread per bit, got {count} vs {bits_width}")

    bits_list = [_signed(1 << i, bits_width) for i in range(count)]
    bits = torch.tensor(bits_list, dtype=dtype, device="npu")
    slot = torch.zeros((1,), dtype=dtype, device="npu")
    results = torch.zeros((count,), dtype=dtype, device="npu")
    view = getattr(torch, view_name) if view_name else None

    bits_arg = from_dlpack(bits.view(view) if view else bits, layout_tag=tla.arch.RowMajor)
    slot_arg = from_dlpack(slot.view(view) if view else slot, layout_tag=tla.arch.RowMajor)
    results_arg = from_dlpack(results.view(view) if view else results, layout_tag=tla.arch.RowMajor)

    artifact = tla.compile(
        make_gm_contention_kernel(threads),
        slot_arg,
        bits_arg,
        results_arg,
        options=f"--npu-arch {npu_arch}",
    )
    artifact(slot_arg, bits_arg, results_arg, block_num=blocks)
    torch.npu.synchronize()

    final = int(slot.cpu().item()) & ((1 << bits_width) - 1)
    expected_final = (1 << bits_width) - 1
    if final != expected_final:
        raise AssertionError(f"{label} contention final={final:#x} expected {expected_final:#x}")

    result_cpu = results.cpu().tolist()
    _check_contention_oldvals(f"{label} gm", result_cpu, bits_width)

    return {
        "dtype": label,
        "space": "gm",
        "threads": threads,
        "blocks": blocks,
        "passed": True,
        "case": "contention",
    }


def make_ub_contention_kernel(threads, tla_dtype):
    @tla.kernel
    def kernel(slot: tla.Tensor, bits_in: tla.Tensor, results: tla.Tensor) -> None:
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
                old = tla.arch.atomic_or(slot_ub.ptr, bits_in[tx])
                results[tx] = old
            tla.set_flag(vec_done)
            tla.wait_flag(vec_done)
            tla.copy(slot, slot_ub)
            tla.pipe_barrier(tla.pipes.ALL)

    return kernel


def check_ub_contention(torch, npu_arch):
    from catlass.tla.runtime import from_dlpack

    threads = 32
    dtype = torch.int32
    bits = torch.tensor([_signed(1 << i, 32) for i in range(threads)], dtype=dtype, device="npu")
    slot = torch.zeros((1,), dtype=dtype, device="npu")
    results = torch.zeros((threads,), dtype=dtype, device="npu")
    bits_arg = from_dlpack(bits.view(torch.uint32), layout_tag=tla.arch.RowMajor)
    slot_arg = from_dlpack(slot.view(torch.uint32), layout_tag=tla.arch.RowMajor)
    results_arg = from_dlpack(results.view(torch.uint32), layout_tag=tla.arch.RowMajor)

    artifact = tla.compile(
        make_ub_contention_kernel(threads, tla.UInt32),
        slot_arg,
        bits_arg,
        results_arg,
        options=f"--npu-arch {npu_arch}",
    )
    artifact(slot_arg, bits_arg, results_arg, block_num=1)
    torch.npu.synchronize()

    final = int(slot.cpu().item()) & 0xFFFFFFFF
    if final != 0xFFFFFFFF:
        raise AssertionError(f"ub contention final={final:#x} expected 0xffffffff")
    result_cpu = results.cpu().tolist()
    _check_contention_oldvals("u32 ub", result_cpu, 32)

    return {
        "dtype": "u32",
        "space": "ub",
        "threads": threads,
        "blocks": 1,
        "passed": True,
        "case": "contention",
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
                    tla.arch.atomic_or(p, tla.Int64(1))

        return kernel

    out_i64 = torch.zeros((16,), dtype=torch.int64, device="npu")
    expect_error(
        "ub-i64",
        "only supported on gm",
        make_ub64,
        (from_dlpack(out_i64, layout_tag=tla.arch.RowMajor),),
    )

    # Floating-point pointees have no atomic OR form.
    for name, dtype_name, tla_dtype in (
        ("f32", "float32", tla.Float32),
        ("f16", "float16", tla.Float16),
        ("bf16", "bfloat16", tla.BFloat16),
    ):

        def make_unsupported(tla_dtype=tla_dtype):
            @tla.kernel
            def kernel(out: tla.Tensor) -> None:
                with tla.vector():
                    with tla.vec.func(mode="simt", thread_block_dim=32):
                        tla.arch.atomic_or(out.ptr, tla_dtype(1))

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
                tla.arch.atomic_or(out.ptr, 1)

        return kernel

    def make_simd_region():
        @tla.kernel
        def kernel(out: tla.Tensor) -> None:
            with tla.vector():
                with tla.vec.func(mode="simd"):
                    tla.arch.atomic_or(out.ptr, 1)

        return kernel

    def make_top_level():
        @tla.kernel
        def kernel(out: tla.Tensor) -> None:
            tla.arch.atomic_or(out.ptr, 1)

        return kernel

    arg_i32 = torch.zeros((16,), dtype=torch.int32, device="npu")
    i32_arg = from_dlpack(arg_i32, layout_tag=tla.arch.RowMajor)
    for name, maker in (
        ("scalar-region", make_scalar_region),
        ("simd-region", make_simd_region),
        ("top-level", make_top_level),
    ):
        expect_error(
            name,
            "SIMD/scalar form of atomic_or is not implemented yet",
            maker,
            (i32_arg,),
        )

    # Pointer must be built inside the SIMT region.
    def make_outside_ptr():
        @tla.kernel
        def kernel(out: tla.Tensor) -> None:
            with tla.vector():
                p = out.ptr + 1
                with tla.vec.func(mode="simt", thread_block_dim=32):
                    tla.arch.atomic_or(p, 1)

        return kernel

    expect_error(
        "pointer-outside-region",
        "ptr must be built inside the SIMT region",
        make_outside_ptr,
        (i32_arg,),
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
    parser.add_argument("--blocks", type=int, default=4)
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

    run("gm-contention-u32", lambda: check_gm_contention(torch, "u32", "int32", "uint32", 4, 8, args.npu_arch))
    run("gm-contention-u64", lambda: check_gm_contention(torch, "u64", "int64", "uint64", 4, 16, args.npu_arch))
    run("ub-contention", lambda: check_ub_contention(torch, args.npu_arch))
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
