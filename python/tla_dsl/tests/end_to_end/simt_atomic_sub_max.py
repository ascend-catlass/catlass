"""SIMT atomic sub/max regression; run while holding the project's NPU lock."""

from __future__ import annotations

import argparse
import json
import math

from catlass import tla

GUARD_INT = -13
GUARD_FLOAT = -13.0
OUTPUT_ELEMS = 64

# (label, torch dtype, unsigned view, subtrahend, threads)
SUB_CASES = (
    ("f16", "float16", None, 1.0, 32),
    ("f16", "float16", None, 1.0, 49),
    ("f32", "float32", None, 0.5, 32),
    ("f32", "float32", None, 0.5, 49),
    ("bf16", "bfloat16", None, 1.0, 32),
    ("i32", "int32", None, 3, 32),
    ("i32", "int32", None, 3, 49),
    ("ui32", "int32", "uint32", 3, 32),
    ("i64", "int64", None, 3, 32),
    ("i64", "int64", None, 3, 49),
    ("ui64", "int64", "uint64", 3, 32),
    ("i32", "int32", None, -2, 32),
)

# UB is private to a block, so a second block would see its own buffer; UB
# cases therefore always run with block_num=1. 64-bit types are GM-only.
SUB_CASES_UB = (
    ("f16", "float16", None, 1.0, 32),
    ("f16", "float16", None, 1.0, 49),
    ("f32", "float32", None, 0.5, 32),
    ("f32", "float32", None, 0.5, 49),
    ("bf16", "bfloat16", None, 1.0, 32),
    ("i32", "int32", None, 3, 32),
    ("i32", "int32", None, 3, 49),
    ("ui32", "int32", "uint32", 3, 32),
    ("i32", "int32", None, -2, 32),
)

# (label, torch dtype, unsigned view, threads)
MAX_CASES = (
    ("f16", "float16", None, 32),
    ("f16", "float16", None, 49),
    ("f32", "float32", None, 32),
    ("f32", "float32", None, 49),
    ("bf16", "bfloat16", None, 32),
    ("i32", "int32", None, 32),
    ("i32", "int32", None, 49),
    ("ui32", "int32", "uint32", 32),
    ("i64", "int64", None, 32),
    ("i64", "int64", None, 49),
    ("ui64", "int64", "uint64", 32),
)

MAX_CASES_UB = (
    ("f16", "float16", None, tla.Float16, 32),
    ("f16", "float16", None, tla.Float16, 49),
    ("f32", "float32", None, tla.Float32, 32),
    ("f32", "float32", None, tla.Float32, 49),
    ("bf16", "bfloat16", None, tla.BFloat16, 32),
    ("i32", "int32", None, tla.Int32, 32),
    ("i32", "int32", None, tla.Int32, 49),
    ("ui32", "int32", "uint32", tla.UInt32, 32),
)

# (label, torch dtype, unsigned view)
OLD_CASES = (
    ("i32", "int32", None),
    ("ui32", "int32", "uint32"),
    ("i64", "int64", None),
    ("ui64", "int64", "uint64"),
    ("f32", "float32", None),
)

_TLA_TYPES = {
    "float16": tla.Float16,
    "bfloat16": tla.BFloat16,
    "float32": tla.Float32,
    "int32": tla.Int32,
    "uint32": tla.UInt32,
}


def _wrap_signed(value: int, width: int) -> int:
    value &= (1 << width) - 1
    if value >= 1 << (width - 1):
        value -= 1 << width
    return value


def _float_close(actual: float, expected: float) -> bool:
    if math.isnan(expected):
        return math.isnan(actual)
    if math.isinf(expected):
        return actual == expected
    return abs(actual - expected) <= 1e-3 * max(1.0, abs(expected))


def _from_view(torch, tensor, view_name):
    from catlass.tla.runtime import from_dlpack

    view = getattr(torch, view_name) if view_name else None
    return from_dlpack(tensor.view(view) if view else tensor, layout_tag=tla.arch.RowMajor)


def make_gm_sub_kernel(threads):
    @tla.kernel
    def kernel(source: tla.Tensor, output: tla.Tensor) -> None:
        block = tla.arch.block_idx()
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=threads):
                tx, _, _ = tla.arch.thread_idx()
                tla.arch.atomic_sub(output.ptr, source[block * threads + tx])
            tla.pipe_barrier(tla.pipes.ALL)

    return kernel


def make_gm_max_kernel(threads):
    @tla.kernel
    def kernel(source: tla.Tensor, output: tla.Tensor) -> None:
        block = tla.arch.block_idx()
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=threads):
                tx, _, _ = tla.arch.thread_idx()
                tla.arch.atomic_max(output.ptr, source[block * threads + tx])
            tla.pipe_barrier(tla.pipes.ALL)

    return kernel


def make_old_sub_kernel(threads, old_kind):
    @tla.kernel
    def kernel(source: tla.Tensor, output: tla.Tensor, oldvals: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=threads):
                tx, _, _ = tla.arch.thread_idx()
                old = tla.arch.atomic_sub(output.ptr + tx, source[tx])
                oldvals[tx] = old.to(old_kind)
            tla.pipe_barrier(tla.pipes.ALL)

    return kernel


def make_old_max_kernel(threads, old_kind):
    @tla.kernel
    def kernel(source: tla.Tensor, output: tla.Tensor, oldvals: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=threads):
                tx, _, _ = tla.arch.thread_idx()
                old = tla.arch.atomic_max(output.ptr + tx, source[tx])
                oldvals[tx] = old.to(old_kind)
            tla.pipe_barrier(tla.pipes.ALL)

    return kernel


def make_ub_sub_kernel(threads, dtype):
    @tla.kernel
    def kernel(source: tla.Tensor, output: tla.Tensor) -> None:
        ub_loaded = tla.flag("ub_loaded", tla.pipes.MTE2, tla.pipes.VECTOR)
        vec_done = tla.flag("vec_done", tla.pipes.VECTOR, tla.pipes.MTE3)
        out_ub_ptr = tla.allocate(OUTPUT_ELEMS, dtype, tla.AddressSpace.ub, 256)
        out_ub = tla.make_tensor_like(out_ub_ptr, output, tla.arch.RowMajor)

        with tla.vector():
            tla.copy(out_ub, output)
            tla.set_flag(ub_loaded)
            tla.wait_flag(ub_loaded)
            with tla.vec.func(mode="simt", thread_block_dim=threads):
                tx, _, _ = tla.arch.thread_idx()
                tla.arch.atomic_sub(out_ub.ptr, source[tx])
            tla.set_flag(vec_done)
            tla.wait_flag(vec_done)
            tla.copy(output, out_ub)
            tla.pipe_barrier(tla.pipes.ALL)

    return kernel


def make_ub_max_kernel(threads, dtype):
    @tla.kernel
    def kernel(source: tla.Tensor, output: tla.Tensor) -> None:
        ub_loaded = tla.flag("ub_loaded", tla.pipes.MTE2, tla.pipes.VECTOR)
        vec_done = tla.flag("vec_done", tla.pipes.VECTOR, tla.pipes.MTE3)
        out_ub_ptr = tla.allocate(OUTPUT_ELEMS, dtype, tla.AddressSpace.ub, 256)
        out_ub = tla.make_tensor_like(out_ub_ptr, output, tla.arch.RowMajor)

        with tla.vector():
            tla.copy(out_ub, output)
            tla.set_flag(ub_loaded)
            tla.wait_flag(ub_loaded)
            with tla.vec.func(mode="simt", thread_block_dim=threads):
                tx, _, _ = tla.arch.thread_idx()
                tla.arch.atomic_max(out_ub.ptr, source[tx])
            tla.set_flag(vec_done)
            tla.wait_flag(vec_done)
            tla.copy(output, out_ub)
            tla.pipe_barrier(tla.pipes.ALL)

    return kernel


def _max_source(torch, label: str, dtype_name: str, view_name: str, count: int):
    """Build the contended source values and the expected surviving maximum.

    Signed cases mix negatives and positives; unsigned cases include a value
    above the sign bit, so using the wrong signedness token changes the result.
    """
    if view_name:
        width = 32 if view_name == "uint32" else 64
        u_vals = [((index * 2654435761) % (1 << (width - 1))) for index in range(count)]
        u_vals[-1] = (1 << (width - 1)) + 12345
        bits = [_wrap_signed(value, width) for value in u_vals]
        torch_dtype = torch.int32 if width == 32 else torch.int64
        source = torch.tensor(bits, dtype=torch_dtype, device="npu")
        return source, _wrap_signed(max(u_vals), width)
    if dtype_name in ("int32", "int64"):
        width = 32 if dtype_name == "int32" else 64
        vals = [((index * 37 + 11) % 400) - 200 for index in range(count)]
        # Include a large negative that would win under unsigned comparison.
        vals[0] = -(1 << (width - 2))
        torch_dtype = torch.int32 if width == 32 else torch.int64
        source = torch.tensor(vals, dtype=torch_dtype, device="npu")
        return source, max(vals)
    step = 0.25 if label == "f32" else 0.5
    vals = [index * step - 4.0 for index in range(count)]
    dtype = getattr(torch, dtype_name)
    source = torch.tensor(vals, dtype=dtype, device="npu")
    return source, max(vals)


def check_sub_gm(torch, case, blocks, npu_arch):
    label, dtype_name, view_name, subtrahend, threads = case
    dtype = getattr(torch, dtype_name)
    guard = GUARD_FLOAT if dtype.is_floating_point else GUARD_INT
    count = threads * blocks

    source = torch.full((count,), subtrahend, dtype=dtype, device="npu")
    output = torch.full((OUTPUT_ELEMS,), guard, dtype=dtype, device="npu")
    source_arg = _from_view(torch, source, view_name)
    output_arg = _from_view(torch, output, view_name)

    artifact = tla.compile(
        make_gm_sub_kernel(threads),
        source_arg,
        output_arg,
        options=f"--npu-arch {npu_arch}",
    )
    artifact(source_arg, output_arg, block_num=blocks)
    torch.npu.synchronize()

    actual = output.cpu()
    expected = guard - count * subtrahend
    if view_name:
        width = 32 if view_name == "uint32" else 64
        expected = _wrap_signed(int(expected), width)
    if actual[0].item() != expected:
        raise AssertionError(f"output[0]={actual[0].item()} expected {expected}")
    if not torch.all(actual[1:] == guard):
        raise AssertionError("guard elements changed")
    return {
        "op": "sub",
        "dtype": label,
        "space": "gm",
        "threads": threads,
        "blocks": blocks,
        "result": str(actual[0].item()),
        "passed": True,
    }


def check_sub_ub(torch, case, npu_arch):
    label, dtype_name, view_name, subtrahend, threads = case
    dtype = getattr(torch, dtype_name)
    guard = GUARD_FLOAT if dtype.is_floating_point else GUARD_INT
    tla_dtype = _TLA_TYPES[view_name or dtype_name]

    source = torch.full((threads,), subtrahend, dtype=dtype, device="npu")
    output = torch.full((OUTPUT_ELEMS,), guard, dtype=dtype, device="npu")
    source_arg = _from_view(torch, source, view_name)
    output_arg = _from_view(torch, output, view_name)

    artifact = tla.compile(
        make_ub_sub_kernel(threads, tla_dtype),
        source_arg,
        output_arg,
        options=f"--npu-arch {npu_arch}",
    )
    artifact(source_arg, output_arg, block_num=1)
    torch.npu.synchronize()

    actual = output.cpu()
    expected = guard - threads * subtrahend
    if view_name:
        width = 32 if view_name == "uint32" else 64
        expected = _wrap_signed(int(expected), width)
    if actual[0].item() != expected:
        raise AssertionError(f"output[0]={actual[0].item()} expected {expected}")
    if not torch.all(actual[1:] == guard):
        raise AssertionError("guard elements changed")
    return {
        "op": "sub",
        "dtype": label,
        "space": "ub",
        "threads": threads,
        "blocks": 1,
        "result": str(actual[0].item()),
        "passed": True,
    }


def check_max_gm(torch, case, blocks, npu_arch):
    label, dtype_name, view_name, threads = case
    dtype = getattr(torch, dtype_name)
    guard = GUARD_FLOAT if dtype.is_floating_point else GUARD_INT
    count = threads * blocks
    # Unsigned output starts small so the sign-bit-crossing source can win.
    init = 5 if view_name else guard

    source, expected = _max_source(torch, label, dtype_name, view_name, count)
    output = torch.full((OUTPUT_ELEMS,), init, dtype=dtype, device="npu")
    source_arg = _from_view(torch, source, view_name)
    output_arg = _from_view(torch, output, view_name)

    artifact = tla.compile(
        make_gm_max_kernel(threads),
        source_arg,
        output_arg,
        options=f"--npu-arch {npu_arch}",
    )
    artifact(source_arg, output_arg, block_num=blocks)
    torch.npu.synchronize()

    actual = output.cpu()
    value = actual[0].item()
    ok = _float_close(float(value), float(expected)) if dtype.is_floating_point else value == expected
    if not ok:
        raise AssertionError(f"output[0]={value} expected {expected}")
    if not torch.all(actual[1:] == init):
        raise AssertionError("guard elements changed")
    return {
        "op": "max",
        "dtype": label,
        "space": "gm",
        "threads": threads,
        "blocks": blocks,
        "result": str(value),
        "passed": True,
    }


def check_max_ub(torch, case, npu_arch):
    label, dtype_name, view_name, tla_dtype, threads = case
    dtype = getattr(torch, dtype_name)
    guard = GUARD_FLOAT if dtype.is_floating_point else GUARD_INT
    init = 5 if view_name else guard

    source, expected = _max_source(torch, label, dtype_name, view_name, threads)
    output = torch.full((OUTPUT_ELEMS,), init, dtype=dtype, device="npu")
    source_arg = _from_view(torch, source, view_name)
    output_arg = _from_view(torch, output, view_name)

    artifact = tla.compile(
        make_ub_max_kernel(threads, tla_dtype),
        source_arg,
        output_arg,
        options=f"--npu-arch {npu_arch}",
    )
    artifact(source_arg, output_arg, block_num=1)
    torch.npu.synchronize()

    actual = output.cpu()
    value = actual[0].item()
    ok = _float_close(float(value), float(expected)) if dtype.is_floating_point else value == expected
    if not ok:
        raise AssertionError(f"output[0]={value} expected {expected}")
    if not torch.all(actual[1:] == init):
        raise AssertionError("guard elements changed")
    return {
        "op": "max",
        "dtype": label,
        "space": "ub",
        "threads": threads,
        "blocks": 1,
        "result": str(value),
        "passed": True,
    }


def check_old_values(torch, op, label, dtype_name, view_name, npu_arch):
    threads = 32
    dtype = getattr(torch, dtype_name)
    is_float = dtype.is_floating_point
    width = 32 if dtype_name == "int32" else 64
    old_kind = tla.Float32 if is_float else tla.Int64
    old_torch_dtype = torch.float32 if is_float else torch.int64
    if is_float:
        init_vals = [1000.0 + index for index in range(threads)]
        if op == "max":
            src_vals = [
                init_vals[index] + (100.0 + (index % 7))
                if index % 2 == 0
                else init_vals[index] - (100.0 + (index % 7))
                for index in range(threads)
            ]
        else:
            src_vals = [100.0 + (index % 7) for index in range(threads)]
    else:
        init_vals = [1000 + index for index in range(threads)]
        if op == "max":
            src_vals = [
                init_vals[index] + 100 + (index % 7)
                if index % 2 == 0
                else init_vals[index] - 100 - (index % 7)
                for index in range(threads)
            ]
        else:
            src_vals = [100 + (index % 7) for index in range(threads)]

    source = torch.tensor(src_vals, dtype=dtype, device="npu")
    output = torch.tensor(init_vals, dtype=dtype, device="npu")
    oldvals = torch.zeros((threads,), dtype=old_torch_dtype, device="npu")
    source_arg = _from_view(torch, source, view_name)
    output_arg = _from_view(torch, output, view_name)
    old_arg = _from_view(torch, oldvals, None)

    factory = make_old_sub_kernel if op == "sub" else make_old_max_kernel
    artifact = tla.compile(
        factory(threads, old_kind),
        source_arg,
        output_arg,
        old_arg,
        options=f"--npu-arch {npu_arch}",
    )
    artifact(source_arg, output_arg, old_arg, block_num=1)
    torch.npu.synchronize()

    if op == "sub":
        expected_final = [a - b for a, b in zip(init_vals, src_vals)]
    else:
        expected_final = [max(a, b) for a, b in zip(init_vals, src_vals)]
    actual_final = output.cpu().tolist()
    actual_old = oldvals.cpu().tolist()
    if is_float:
        good_final = all(_float_close(a, b) for a, b in zip(actual_final, expected_final))
        good_old = all(_float_close(a, b) for a, b in zip(actual_old, init_vals))
    else:
        expected_final = [_wrap_signed(int(v), width) for v in expected_final]
        expected_old = [_wrap_signed(int(v), width) for v in init_vals]
        good_final = actual_final == expected_final
        good_old = actual_old == expected_old
    if not good_final:
        raise AssertionError(f"final mismatch: {actual_final} expected {expected_final}")
    if not good_old:
        raise AssertionError(f"old value mismatch: {actual_old} expected {init_vals}")
    return {
        "op": op,
        "dtype": label,
        "space": "gm",
        "threads": threads,
        "blocks": 1,
        "case": "old-values",
        "passed": True,
    }


def check_sub_underflow(torch, npu_arch):
    """Unsigned subtraction wraps modulo 2**width on the device."""
    results = []
    for label, dtype_name, view_name, width in (
        ("ui32", "int32", "uint32", 32),
        ("ui64", "int64", "uint64", 64),
    ):
        torch_dtype = torch.int32 if width == 32 else torch.int64
        source = torch.tensor([10], dtype=torch_dtype, device="npu")
        output = torch.tensor([5], dtype=torch_dtype, device="npu")
        source_arg = _from_view(torch, source, view_name)
        output_arg = _from_view(torch, output, view_name)
        artifact = tla.compile(
            make_gm_sub_kernel(1),
            source_arg,
            output_arg,
            options=f"--npu-arch {npu_arch}",
        )
        artifact(source_arg, output_arg, block_num=1)
        torch.npu.synchronize()
        actual = output.cpu().item()
        expected = _wrap_signed(5 - 10, width)
        if actual != expected:
            raise AssertionError(f"{label} underflow: raw={actual} expected={expected}")
        results.append(
            {
                "op": "sub",
                "dtype": label,
                "case": "underflow",
                "raw_result": actual,
                "unsigned_result": str(actual % (1 << width)),
                "passed": True,
            }
        )
    return results


def check_sub_f32_specials(torch, npu_arch):
    """f32 subtraction follows IEEE arithmetic for NaN and +/-Inf."""
    threads = 4
    init_vals = [float("nan"), float("inf"), float("-inf"), 5.0]
    output = torch.tensor(init_vals, dtype=torch.float32, device="npu")
    source = torch.tensor([1.0, 1.0, 1.0, float("-inf")], dtype=torch.float32, device="npu")
    olds = torch.zeros((threads,), dtype=torch.float32, device="npu")
    sa, oa, ea = _from_view(torch, source, None), _from_view(torch, output, None), _from_view(torch, olds, None)
    artifact = tla.compile(
        make_old_sub_kernel(threads, tla.Float32), sa, oa, ea, options=f"--npu-arch {npu_arch}"
    )
    artifact(sa, oa, ea, block_num=1)
    torch.npu.synchronize()
    expected = [float("nan"), float("inf"), float("-inf"), float("inf")]
    actual = output.cpu().tolist()
    if not all(_float_close(a, b) for a, b in zip(actual, expected)):
        raise AssertionError(f"f32 special sub: {actual} expected {expected}")
    actual_old = olds.cpu().tolist()
    if not all(_float_close(a, b) for a, b in zip(actual_old, init_vals)):
        raise AssertionError(f"f32 special sub old: {actual_old} expected {init_vals}")
    return {
        "op": "sub",
        "dtype": "f32",
        "case": "specials",
        "values": [str(v) for v in actual],
        "passed": True,
    }


def check_max_f32_specials(torch, npu_arch):
    """Measured f32 atom-max follows maxNum: NaN loses to any non-NaN operand.

    - init -3, value NaN  -> -3  (NaN value ignored, old kept)
    - init NaN, value 1   -> 1   (NaN old replaced by finite)
    - init -3, value +inf -> +inf
    - init -3, value -inf -> -3
    - init +inf, value NaN -> +inf
    - init NaN, value NaN -> NaN
    """
    threads = 6
    init_vals = [-3.0, float("nan"), -3.0, -3.0, float("inf"), float("nan")]
    src_vals = [float("nan"), 1.0, float("inf"), float("-inf"), float("nan"), float("nan")]
    expected = [-3.0, 1.0, float("inf"), -3.0, float("inf"), float("nan")]
    output = torch.tensor(init_vals, dtype=torch.float32, device="npu")
    source = torch.tensor(src_vals, dtype=torch.float32, device="npu")
    olds = torch.zeros((threads,), dtype=torch.float32, device="npu")
    sa, oa, ea = _from_view(torch, source, None), _from_view(torch, output, None), _from_view(torch, olds, None)
    artifact = tla.compile(
        make_old_max_kernel(threads, tla.Float32), sa, oa, ea, options=f"--npu-arch {npu_arch}"
    )
    artifact(sa, oa, ea, block_num=1)
    torch.npu.synchronize()
    actual = output.cpu().tolist()
    if not all(_float_close(a, b) for a, b in zip(actual, expected)):
        raise AssertionError(f"f32 special max: {actual} expected {expected}")
    actual_old = olds.cpu().tolist()
    if not all(_float_close(a, b) for a, b in zip(actual_old, init_vals)):
        raise AssertionError(f"f32 special max old: {actual_old} expected {init_vals}")
    return {
        "op": "max",
        "dtype": "f32",
        "case": "specials",
        "values": [str(v) for v in actual],
        "passed": True,
    }


def check_error_paths(torch, npu_arch):
    results = []

    @tla.kernel
    def x2_sub(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                p = tla.arch.get_dyn_ub(tla.Int4x2)
                tla.arch.atomic_sub(p, tla.Int4x2(1))

    @tla.kernel
    def x2_max(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                p = tla.arch.get_dyn_ub(tla.Int4x2)
                tla.arch.atomic_max(p, tla.Int4x2(1))

    @tla.kernel
    def ub64_sub(output: tla.Tensor) -> None:
        with tla.vector():
            buf_ptr = tla.allocate(64, tla.Int64, tla.AddressSpace.ub, 256)
            buf = tla.make_tensor_like(buf_ptr, output, tla.arch.RowMajor)
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tla.arch.atomic_sub(buf.ptr, tla.Int64(1))

    @tla.kernel
    def ub64_max(output: tla.Tensor) -> None:
        with tla.vector():
            buf_ptr = tla.allocate(64, tla.Int64, tla.AddressSpace.ub, 256)
            buf = tla.make_tensor_like(buf_ptr, output, tla.arch.RowMajor)
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tla.arch.atomic_max(buf.ptr, tla.Int64(1))

    @tla.kernel
    def scalar_sub(dst: tla.Tensor) -> None:
        with tla.vector():
            tla.arch.atomic_sub(dst.ptr, tla.Int32(1))

    @tla.kernel
    def simd_max(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simd"):
                tla.arch.atomic_max(dst.ptr, tla.Int32(1))

    x = torch.zeros((64,), dtype=torch.int32, device="npu")
    x_arg = _from_view(torch, x, None)
    y = torch.zeros((64,), dtype=torch.int64, device="npu")
    y_arg = _from_view(torch, y, None)
    for name, kernel, arg, needle in (
        ("x2-sub", x2_sub, x_arg, "unsupported pointee type"),
        ("x2-max", x2_max, x_arg, "unsupported pointee type"),
        ("ub64-sub", ub64_sub, y_arg, "only supported on gm"),
        ("ub64-max", ub64_max, y_arg, "only supported on gm"),
        ("scalar-sub", scalar_sub, x_arg, "not implemented yet"),
        ("simd-max", simd_max, x_arg, "cannot run inside tla.vec.func"),
    ):
        try:
            kernel.compile(type_args=(arg,), options=f"--npu-arch {npu_arch}")
        except Exception as error:
            if needle not in str(error):
                raise AssertionError(f"{name}: unexpected error: {error}") from error
            results.append({"case": name, "error_matched": True, "passed": True})
        else:
            raise AssertionError(f"{name}: expected an error containing {needle!r}")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--npu-arch", default="3510")
    parser.add_argument("--only", default="", help="run one op group: sub, max, old, special, errors")
    args = parser.parse_args()

    import torch

    torch.npu.set_device(args.device)

    failures = 0

    def run(label, func):
        nonlocal failures
        try:
            result = func()
            if isinstance(result, list):
                for item in result:
                    print(json.dumps(item))
            else:
                print(json.dumps(result))
        except Exception as error:
            failures += 1
            print(json.dumps({"case": label, "passed": False, "error": str(error)}))

    if not args.only or args.only == "sub":
        for case in SUB_CASES:
            run(f"sub-gm-{case[0]}-{case[4]}", lambda c=case: check_sub_gm(torch, c, args.blocks, args.npu_arch))
        for case in SUB_CASES_UB:
            run(f"sub-ub-{case[0]}-{case[4]}", lambda c=case: check_sub_ub(torch, c, args.npu_arch))
    if not args.only or args.only == "max":
        for case in MAX_CASES:
            run(f"max-gm-{case[0]}-{case[3]}", lambda c=case: check_max_gm(torch, c, args.blocks, args.npu_arch))
        for case in MAX_CASES_UB:
            run(f"max-ub-{case[0]}-{case[4]}", lambda c=case: check_max_ub(torch, c, args.npu_arch))
    if not args.only or args.only == "old":
        for op in ("sub", "max"):
            for label, dtype_name, view_name in OLD_CASES:
                run(
                    f"old-{op}-{label}",
                    lambda o=op, l=label, d=dtype_name, v=view_name: check_old_values(
                        torch, o, l, d, v, args.npu_arch
                    ),
                )
    if not args.only or args.only == "special":
        run("sub-underflow", lambda: check_sub_underflow(torch, args.npu_arch))
        run("sub-f32-specials", lambda: check_sub_f32_specials(torch, args.npu_arch))
        run("max-f32-specials", lambda: check_max_f32_specials(torch, args.npu_arch))
    if not args.only or args.only == "errors":
        run("error-paths", lambda: check_error_paths(torch, args.npu_arch))

    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
