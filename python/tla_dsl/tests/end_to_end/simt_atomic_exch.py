"""SIMT atomic exchange regression; run while holding the project's NPU lock."""

from __future__ import annotations

import argparse
import json

from catlass import tla

OUTPUT_ELEMS = 256
RECORD_ELEMS = 256
GUARD_INT = 7
GUARD_FLOAT = 7.0

# (label, torch dtype, unsigned view, threads)
GM_CASES = (
    ("i32", "int32", None, 32),
    ("i32", "int32", None, 49),
    ("u32", "int32", "uint32", 32),
    ("i64", "int64", None, 32),
    ("i64", "int64", None, 49),
    ("u64", "int64", "uint64", 32),
    ("f32", "float32", None, 32),
    ("f32", "float32", None, 49),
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


def _signed32(bits: int) -> int:
    return bits - (1 << 32) if bits >= (1 << 31) else bits


def _record_kind(dtype):
    if dtype.is_floating_point:
        return tla.Float32
    return tla.Int64


def make_gm_kernel(threads, record_kind):
    @tla.kernel
    def kernel(newval: tla.Tensor, output: tla.Tensor, oldvals: tla.Tensor) -> None:
        block = tla.arch.block_idx()
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=threads):
                tx, _, _ = tla.arch.thread_idx()
                index = block * threads + tx
                old = tla.arch.atomic_exch(output.ptr + index, newval[index])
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

    base = 10 if not is_float else 10.0
    init = torch.tensor(
        [base + i if not is_float else base + float(i) for i in range(count)],
        dtype=dtype,
        device="npu",
    )
    newval = torch.full((count,), 200.0 if is_float else 200, dtype=dtype, device="npu")
    output = torch.full((OUTPUT_ELEMS,), GUARD_FLOAT if is_float else GUARD_INT, dtype=dtype, device="npu")
    output[:count] = init
    record_kind = _record_kind(dtype)
    oldvals = torch.zeros((RECORD_ELEMS,), dtype=torch.float32 if is_float else torch.int64, device="npu")

    view = getattr(torch, view_name) if view_name else None
    newval_arg = from_dlpack(
        newval.view(view) if view else newval, layout_tag=tla.arch.RowMajor
    )
    output_arg = from_dlpack(
        output.view(view) if view else output, layout_tag=tla.arch.RowMajor
    )
    oldvals_arg = from_dlpack(oldvals, layout_tag=tla.arch.RowMajor)

    artifact = tla.compile(
        make_gm_kernel(threads, record_kind),
        newval_arg,
        output_arg,
        oldvals_arg,
        options=f"--npu-arch {npu_arch}",
    )
    artifact(newval_arg, output_arg, oldvals_arg, block_num=blocks)
    torch.npu.synchronize()

    actual = output.cpu()
    expected = [200.0 if is_float else 200] * count
    if is_float:
        if not torch.equal(actual[:count], torch.tensor(expected, dtype=torch.float32)):
            raise AssertionError(
                f"output mismatch: {actual[:count].tolist()} expected {expected}"
            )
    else:
        if not torch.equal(
            actual[:count].to(torch.int64), torch.tensor(expected, dtype=torch.int64)
        ):
            raise AssertionError(
                f"output mismatch: {actual[:count].to(torch.int64).tolist()} expected {expected}"
            )

    old_cpu = oldvals[:count].cpu()
    old_expected = [base + i if not is_float else base + float(i) for i in range(count)]
    if is_float:
        if not torch.equal(old_cpu, torch.tensor(old_expected, dtype=torch.float32)):
            raise AssertionError(
                f"old values mismatch: {old_cpu.tolist()} expected {old_expected}"
            )
    else:
        if not torch.equal(
            old_cpu.to(torch.int64), torch.tensor(old_expected, dtype=torch.int64)
        ):
            raise AssertionError(
                f"old values mismatch: {old_cpu.to(torch.int64).tolist()} expected {old_expected}"
            )

    # Elements past the active range must keep their guard value.
    guard = actual[count:]
    if not torch.all(guard == (GUARD_FLOAT if is_float else GUARD_INT)):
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
    def kernel(newval: tla.Tensor, output: tla.Tensor, oldvals: tla.Tensor) -> None:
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
                old = tla.arch.atomic_exch(out_ub.ptr + tx, newval[tx])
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
    newval = torch.full((threads,), 200.0 if is_float else 200, dtype=dtype, device="npu")
    output = torch.full((OUTPUT_ELEMS,), GUARD_FLOAT if is_float else GUARD_INT, dtype=dtype, device="npu")
    output[:threads] = init
    record_kind = _record_kind(dtype)
    oldvals = torch.zeros((RECORD_ELEMS,), dtype=torch.float32 if is_float else torch.int64, device="npu")

    view = getattr(torch, view_name) if view_name else None
    newval_arg = from_dlpack(
        newval.view(view) if view else newval, layout_tag=tla.arch.RowMajor
    )
    output_arg = from_dlpack(
        output.view(view) if view else output, layout_tag=tla.arch.RowMajor
    )
    oldvals_arg = from_dlpack(oldvals, layout_tag=tla.arch.RowMajor)

    artifact = tla.compile(
        make_ub_kernel(threads, tla_dtype, record_kind),
        newval_arg,
        output_arg,
        oldvals_arg,
        options=f"--npu-arch {npu_arch}",
    )
    artifact(newval_arg, output_arg, oldvals_arg, block_num=1)
    torch.npu.synchronize()

    actual = output.cpu()
    if is_float:
        expected_slice = torch.tensor(
            [200.0 for _ in range(threads)], dtype=torch.float32
        )
        if not torch.equal(actual[:threads], expected_slice):
            raise AssertionError(
                f"ub output mismatch: {actual[:threads].tolist()} expected {expected_slice.tolist()}"
            )
    else:
        expected_slice = torch.tensor([200 for _ in range(threads)], dtype=torch.int64)
        if not torch.equal(actual[:threads].to(torch.int64), expected_slice):
            raise AssertionError(
                f"ub output mismatch: {actual[:threads].to(torch.int64).tolist()} expected {expected_slice.tolist()}"
            )

    old_cpu = oldvals[:threads].cpu()
    old_expected = torch.tensor(
        [base + i if not is_float else base + float(i) for i in range(threads)],
        dtype=torch.float32 if is_float else torch.int64,
    )
    if is_float:
        if not torch.equal(old_cpu, old_expected):
            raise AssertionError(
                f"ub old values mismatch: {old_cpu.tolist()} expected {old_expected.tolist()}"
            )
    else:
        if not torch.equal(old_cpu.to(torch.int64), old_expected):
            raise AssertionError(
                f"ub old values mismatch: {old_cpu.to(torch.int64).tolist()} expected {old_expected.tolist()}"
            )

    guard = actual[threads:]
    if not torch.all(guard == (GUARD_FLOAT if is_float else GUARD_INT)):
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
                old = tla.arch.atomic_exch(slot.ptr, index + 1)
                results[index] = old
            tla.pipe_barrier(tla.pipes.ALL)

    return kernel


def _assert_exchange_order(old_values, final_slot, count, space):
    """Check the old values describe one serial exchange order.

    Thread ``i`` writes ``i + 1`` and records the value it replaced. Starting
    from the initial slot value 0, the recorded old value must select the next
    writer, and following the chain must visit every thread exactly once and
    end at ``final_slot``.
    """
    written = set(range(1, count + 1))
    if final_slot not in written:
        raise AssertionError(f"{space} final slot={final_slot} is not one of the written values")
    if len(old_values) != count or len(set(old_values)) != count:
        raise AssertionError(f"{space} old values are not one per thread: {old_values}")
    by_old = {old: rank + 1 for rank, old in enumerate(old_values)}
    current = 0
    used = set()
    for _ in range(count):
        if current not in by_old:
            raise AssertionError(
                f"{space} old values do not form a valid exchange chain: "
                f"old_values={old_values} final_slot={final_slot} current={current}"
            )
        next_writer = by_old[current]
        if next_writer in used:
            raise AssertionError(
                f"{space} exchange chain repeats writer {next_writer}: "
                f"old_values={old_values} final_slot={final_slot}"
            )
        used.add(next_writer)
        current = next_writer
    if used != written or current != final_slot:
        raise AssertionError(
            f"{space} exchange chain ended at {current} instead of final slot "
            f"{final_slot}: old_values={old_values}"
        )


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

    final_slot = slot.cpu().item()
    old_values = results.cpu().tolist()
    _assert_exchange_order(old_values, final_slot, count, "gm")

    return {
        "dtype": "i32",
        "space": "gm",
        "threads": threads,
        "blocks": blocks,
        "passed": True,
        "case": "contention",
    }


def make_ub_contention_kernel(threads):
    @tla.kernel
    def kernel(slot: tla.Tensor, results: tla.Tensor) -> None:
        ub_loaded = tla.flag("ub_loaded", tla.pipes.MTE2, tla.pipes.VECTOR)
        vec_done = tla.flag("vec_done", tla.pipes.VECTOR, tla.pipes.MTE3)
        slot_ub_ptr = tla.allocate(1, tla.Int32, tla.AddressSpace.ub, 256)
        slot_ub = tla.make_tensor_like(slot_ub_ptr, slot, tla.arch.RowMajor)

        with tla.vector():
            tla.copy(slot_ub, slot)
            tla.set_flag(ub_loaded)
            tla.wait_flag(ub_loaded)
            with tla.vec.func(mode="simt", thread_block_dim=threads):
                tx, _, _ = tla.arch.thread_idx()
                old = tla.arch.atomic_exch(slot_ub.ptr, tx + 1)
                results[tx] = old
            tla.set_flag(vec_done)
            tla.wait_flag(vec_done)
            tla.copy(slot, slot_ub)
            tla.pipe_barrier(tla.pipes.ALL)

    return kernel


def check_ub_contention(torch, npu_arch):
    from catlass.tla.runtime import from_dlpack

    threads = 32
    slot = torch.zeros((1,), dtype=torch.int32, device="npu")
    results = torch.full((threads,), -1, dtype=torch.int32, device="npu")
    slot_arg = from_dlpack(slot, layout_tag=tla.arch.RowMajor)
    results_arg = from_dlpack(results, layout_tag=tla.arch.RowMajor)

    artifact = tla.compile(
        make_ub_contention_kernel(threads),
        slot_arg,
        results_arg,
        options=f"--npu-arch {npu_arch}",
    )
    artifact(slot_arg, results_arg, block_num=1)
    torch.npu.synchronize()

    final_slot = slot.cpu().item()
    old_values = results.cpu().tolist()
    _assert_exchange_order(old_values, final_slot, threads, "ub")

    return {
        "dtype": "i32",
        "space": "ub",
        "threads": threads,
        "blocks": 1,
        "passed": True,
        "case": "contention",
    }


def make_f32_special_kernel(threads):
    @tla.kernel
    def kernel(newval: tla.Tensor, output: tla.Tensor, oldvals: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=threads):
                tx, _, _ = tla.arch.thread_idx()
                old = tla.arch.atomic_exch(output.ptr + tx, newval[tx])
                oldvals[tx] = old
            tla.pipe_barrier(tla.pipes.ALL)

    return kernel


# Exchange moves the exact bit pattern, so NaN payloads, signed zeros and
# infinities must survive both the stored value and the returned old value.
_F32_SPECIAL_CASES = (
    ("nan_q", 0x7FC00000, 0x7FC00001),
    ("nan_payload", 0x7FC00001, 0x7FC00123),
    ("nan_negative", 0xFFC00000, 0x7FC00000),
    ("nan_signaling", 0x7F800001, 0xFF800001),
    ("pos0", 0x00000000, 0x80000000),
    ("neg0", 0x80000000, 0x00000000),
    ("pos_inf", 0x7F800000, 0xFF800000),
    ("neg_inf", 0xFF800000, 0x7F800000),
    ("max_finite", 0x7F7FFFFF, 0xFF7FFFFF),
    ("min_normal", 0x00800000, 0x80800000),
    ("subnormal", 0x00000001, 0x80000001),
    ("one", 0x3F800000, 0xBF800000),
)


def check_f32_special_values(torch, npu_arch):
    from catlass.tla.runtime import from_dlpack

    cases = list(_F32_SPECIAL_CASES)
    pad = 16 - len(cases)
    cases += [("pad", 0x3F800000, 0x40000000)] * pad
    threads = 16

    init_bits = [c[1] for c in cases]
    new_bits = [c[2] for c in cases]

    init = torch.tensor([_signed32(b) for b in init_bits], dtype=torch.int32, device="npu").view(
        torch.float32
    )
    newval = torch.tensor([_signed32(b) for b in new_bits], dtype=torch.int32, device="npu").view(
        torch.float32
    )
    output = init.clone()
    oldvals = torch.zeros_like(init)

    newval_arg = from_dlpack(newval, layout_tag=tla.arch.RowMajor)
    output_arg = from_dlpack(output, layout_tag=tla.arch.RowMajor)
    oldvals_arg = from_dlpack(oldvals, layout_tag=tla.arch.RowMajor)
    artifact = tla.compile(
        make_f32_special_kernel(threads),
        newval_arg,
        output_arg,
        oldvals_arg,
        options=f"--npu-arch {npu_arch}",
    )
    artifact(newval_arg, output_arg, oldvals_arg, block_num=1)
    torch.npu.synchronize()

    out_bits = output.cpu().view(torch.int32).tolist()
    old_bits = oldvals.cpu().view(torch.int32).tolist()
    for i, (name, init_bit, new_bit) in enumerate(cases):
        got_out = out_bits[i] & 0xFFFFFFFF
        got_old = old_bits[i] & 0xFFFFFFFF
        if got_out != new_bit or got_old != init_bit:
            raise AssertionError(
                f"f32 special case {name}: out=0x{got_out:08x} (expected "
                f"0x{new_bit:08x}) old=0x{got_old:08x} (expected "
                f"0x{init_bit:08x})"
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
                    tla.arch.atomic_exch(p, tla.Int64(1))

        return kernel

    out_i64 = torch.zeros((16,), dtype=torch.int64, device="npu")
    expect_error(
        "ub-i64",
        "only supported on gm",
        make_ub64,
        (from_dlpack(out_i64, layout_tag=tla.arch.RowMajor),),
    )

    # Scalar f16 / bf16 are not provided by the atom exchange unit.
    for name, dtype_name, tla_dtype in (
        ("f16", "float16", tla.Float16),
        ("bf16", "bfloat16", tla.BFloat16),
    ):

        def make_unsupported(tla_dtype=tla_dtype):
            @tla.kernel
            def kernel(out: tla.Tensor) -> None:
                with tla.vector():
                    with tla.vec.func(mode="simt", thread_block_dim=32):
                        tla.arch.atomic_exch(out.ptr, tla_dtype(1))

            return kernel

        arg = torch.zeros((16,), dtype=getattr(torch, dtype_name), device="npu")
        expect_error(
            name,
            "unsupported pointee type",
            make_unsupported,
            (from_dlpack(arg, layout_tag=tla.arch.RowMajor),),
        )

    # The scalar PIPE_S form keeps its u32/u64-only matrix and rejects SIMD.
    def make_scalar_i32():
        @tla.kernel
        def kernel(out: tla.Tensor) -> None:
            with tla.vector():
                tla.arch.atomic_exch(out.ptr, 1)

        return kernel

    arg_i32 = torch.zeros((16,), dtype=torch.int32, device="npu")
    expect_error(
        "scalar-i32",
        "supported types are u32, u64",
        make_scalar_i32,
        (from_dlpack(arg_i32, layout_tag=tla.arch.RowMajor),),
    )

    def make_simd_region():
        @tla.kernel
        def kernel(out: tla.Tensor) -> None:
            with tla.vector():
                with tla.vec.func(mode="simd"):
                    tla.arch.atomic_exch(out.ptr, 1)

        return kernel

    arg_f32 = torch.zeros((16,), dtype=torch.float32, device="npu")
    expect_error(
        "simd-region",
        "outside tla.vec.func",
        make_simd_region,
        (from_dlpack(arg_f32, layout_tag=tla.arch.RowMajor),),
    )

    # Pointer must be built inside the SIMT region.
    def make_outside_ptr():
        @tla.kernel
        def kernel(out: tla.Tensor) -> None:
            with tla.vector():
                p = out.ptr + 1
                with tla.vec.func(mode="simt", thread_block_dim=32):
                    tla.arch.atomic_exch(p, tla.Int32(1))

        return kernel

    expect_error(
        "pointer-outside-region",
        "ptr must be built inside the SIMT region",
        make_outside_ptr,
        (from_dlpack(arg_i32, layout_tag=tla.arch.RowMajor),),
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
