# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""End-to-end ``tla.full`` runtime-scalar broadcast across dtypes.

Every case fills one UB tile from a runtime scalar and copies it out; the
cases differ only in where the scalar comes from and its dtype:

- scalar ABI parameter: ``flag`` matches the vector dtype exactly
  (``i8``/``i16`` launch typed scalars, ``i32``/``f32`` launch raw values);
- tensor input: the scale tensor is the vector dtype itself and the
  ``[]``-read scalar matches ``dtype`` exactly -- no scalar ABI parameter
  (the supported form for f16/bf16, whose kernel ABI scalar parameters
  cannot combine with SIMD vector-helper scalar calls on device).

A last group loads a 64-bit register, casts it (``to`` or ``bitcast``) and
broadcasts lane 0: the 32-lane tile runs on the device, and views of 31 and
1 lanes are rejected when the tile is loaded.

Battery case: ``full-scalar-broadcast``.
"""

from __future__ import annotations

import argparse

from catlass import tla
from catlass.tla.runtime import from_dlpack


def _flat(ptr, n):
    return tla.make_tensor(ptr, tla.make_layout(tla.make_shape(n), tla.make_stride(1)))


def make_fill_kernel(out_dtype, vl):
    """Fill ``vl`` elements from a scalar kernel ABI parameter of ``out_dtype``."""

    @tla.kernel
    def fill_kernel(gm_out: tla.Tensor, flag: out_dtype) -> None:
        p_out = tla.allocate(vl, out_dtype, tla.AddressSpace.ub, 512)
        ub_out = _flat(p_out, vl)
        st = tla.flag("fsb_st", tla.pipes.VECTOR, tla.pipes.MTE3)
        with tla.vector():
            with tla.vec.func(mode="simd"):
                out_tile = tla.tile_view(ub_out, tla.make_shape(vl), tla.make_coord(0))
                out_tile.store(tla.full(flag, out_dtype))
            tla.set_flag(st)
            tla.wait_flag(st)
            tla.copy(_flat(gm_out.ptr, vl), ub_out)
            tla.pipe_barrier(tla.pipes.ALL)

    return fill_kernel


def make_fill_from_tensor_kernel(out_dtype, vl):
    """Fill ``vl`` elements from the scalar read off a scale tensor (the
    scale tensor carries ``out_dtype`` itself)."""

    @tla.kernel
    def fill_from_tensor(gm_scale: tla.Tensor, gm_out: tla.Tensor) -> None:
        p_out = tla.allocate(vl, out_dtype, tla.AddressSpace.ub, 512)
        ub_out = _flat(p_out, vl)
        st = tla.flag("fsb_t_st", tla.pipes.VECTOR, tla.pipes.MTE3)
        with tla.vector():
            with tla.vec.func(mode="simd"):
                scale = gm_scale[0]
                out_tile = tla.tile_view(ub_out, tla.make_shape(vl), tla.make_coord(0))
                out_tile.store(tla.full(scale, out_dtype))
            tla.set_flag(st)
            tla.wait_flag(st)
            tla.copy(_flat(gm_out.ptr, vl), ub_out)
            tla.pipe_barrier(tla.pipes.ALL)

    return fill_from_tensor


def make_cast_fill_kernel(src_dtype, out_dtype, vl, cast, lanes):
    """Broadcast lane 0 of a 64-bit register after a cast: ``to`` converts to
    ``out_dtype``, ``bitcast`` reinterprets the bits. ``lanes`` is the width
    of the loaded view."""

    @tla.kernel
    def cast_fill(gm_src: tla.Tensor, gm_out: tla.Tensor) -> None:
        p_src = tla.allocate(32, src_dtype, tla.AddressSpace.ub, 512)
        ub_src = _flat(p_src, 32)
        p_out = tla.allocate(vl, out_dtype, tla.AddressSpace.ub, 512)
        ub_out = _flat(p_out, vl)
        loaded = tla.flag("cf_loaded", tla.pipes.MTE2, tla.pipes.VECTOR)
        stored = tla.flag("cf_stored", tla.pipes.VECTOR, tla.pipes.MTE3)
        with tla.vector():
            tla.copy(ub_src, gm_src)
            tla.set_flag(loaded)
            tla.wait_flag(loaded)
            with tla.vec.func(mode="simd"):
                value = tla.tile_view(ub_src, tla.make_shape(lanes), tla.make_coord(0)).load()
                if tla.const_expr(cast == "to"):
                    value = value.to(out_dtype, tla.params.CastParams())
                else:
                    value = value.bitcast(out_dtype)
                out_tile = tla.tile_view(ub_out, tla.make_shape(vl), tla.make_coord(0))
                out_tile.store(tla.full(value, out_dtype))
            tla.set_flag(stored)
            tla.wait_flag(stored)
            tla.copy(_flat(gm_out.ptr, vl), ub_out)
            tla.pipe_barrier(tla.pipes.ALL)

    return cast_fill


def run(args: argparse.Namespace) -> int:
    import torch
    import torch_npu  # noqa: F401

    from catlass.tla.runtime import from_dlpack

    torch_dtype = {
        tla.Int8: torch.int8,
        tla.Int16: torch.int16,
        tla.Int32: torch.int32,
        tla.Float16: torch.float16,
        tla.BFloat16: torch.bfloat16,
        tla.Float32: torch.float32,
    }

    torch.npu.set_device(args.device)

    def bind(buf):
        return from_dlpack(buf.contiguous(), layout_tag=tla.arch.RowMajor)

    def check(name, out, expected, atol):
        got = out.cpu().float()
        # torch.allclose rejects NaN/inf by default, so a non-finite output
        # cannot pass the tolerance check.
        if not torch.allclose(got, torch.full_like(got, expected), rtol=0.0, atol=atol):
            raise AssertionError(
                f"{name}: expected all {expected}, got head={got[:8].tolist()}"
            )
        print(f"PASS case={name} value={expected} head={got[:4].tolist()}")

    passed = 0

    # Scalar ABI parameter cases: i8/i16 launch typed scalars (kernel ABI),
    # i32/f32 launch raw values. One register per dtype: 256B.
    scalar_cases = (
        ("fill-i32", tla.Int32, 64, 9, 0.0),
        ("fill-f32", tla.Float32, 64, 2.5, 1e-6),
        ("fill-i8", tla.Int8, 256, 9, 0.0),
        ("fill-i16", tla.Int16, 128, 9, 0.0),
    )
    for name, dtype, vl, value, atol in scalar_cases:
        kernel = make_fill_kernel(dtype, vl)
        launch = value if dtype in (tla.Int32, tla.Float32) else dtype(value)
        out = torch.zeros(vl, dtype=torch_dtype[dtype]).npu()
        to = bind(out)
        torch.npu.synchronize()
        artifact = tla.compile(kernel, to, launch, options="--npu-arch 3510")
        artifact(to, launch, block_num=args.block_num)
        torch.npu.synchronize()
        check(name, out, value, atol)
        passed += 1

    # Tensor-input cases: the scale tensor carries the vector dtype itself, so
    # the ``[]``-read scalar matches ``dtype`` exactly. This is the supported
    # form for f16/bf16 (16-bit float kernel ABI parameters cannot combine
    # with SIMD vector-helper scalar calls on device).
    tensor_cases = (
        ("fill-f16-from-tensor", tla.Float16, 128, 2.5, 1e-6),
        ("fill-bf16-from-tensor", tla.BFloat16, 128, 2.5, 1e-6),
    )
    for name, dtype, vl, value, atol in tensor_cases:
        kernel = make_fill_from_tensor_kernel(dtype, vl)
        out = torch.zeros(vl, dtype=torch_dtype[dtype]).npu()
        scale = torch.full((1,), value, dtype=torch_dtype[dtype]).npu()
        ts, to = bind(scale), bind(out)
        torch.npu.synchronize()
        artifact = tla.compile(kernel, ts, to, options="--npu-arch 3510")
        artifact(ts, to, block_num=args.block_num)
        torch.npu.synchronize()
        check(name, out, value, atol)
        passed += 1

    print(f"tla.full runtime scalar: {passed} passed, 0 failed, 0 skipped")

    # Register cases: lane 0 of a 64-bit register, cast before the broadcast.
    # A view shorter than one 64-bit register (32 lanes) is rejected when the
    # tile is loaded, whatever happens to the vector afterwards.
    register_cases = (
        ("cast-to-f32", tla.Int64, tla.Float32, 64, "to", torch.float32),
        ("cast-bitcast-u64", tla.Int64, tla.UInt64, 32, "bitcast", torch.int64),
        ("cast-bitcast-i64", tla.UInt64, tla.Int64, 32, "bitcast", torch.int64),
    )
    register_passed = 0
    for name, src_dtype, out_dtype, vl, cast, torch_out in register_cases:
        for lanes in (32, 31, 1):
            kernel = make_cast_fill_kernel(src_dtype, out_dtype, vl, cast, lanes)
            source = (torch.arange(32, dtype=torch.int64) + 40).npu()
            out = torch.full((vl,), -1, dtype=torch_out).npu()
            ts, to = (
                from_dlpack(buffer, layout_tag=tla.arch.RowMajor, element_type=dtype)
                for buffer, dtype in ((source, src_dtype), (out, out_dtype))
            )
            torch.npu.synchronize()
            if lanes != 32:
                try:
                    tla.compile(kernel, ts, to, options="--npu-arch 3510")
                except tla.TlaCoreAPIError as exc:
                    if "64-bit register load requires a full 256-byte vector register" not in str(exc):
                        raise
                else:
                    raise AssertionError(f"{name}: a {lanes}-lane 64-bit tile compiled")
                print(f"PASS case={name} lanes={lanes} rejected at compile time")
                register_passed += 1
                continue
            artifact = tla.compile(kernel, ts, to, options="--npu-arch 3510")
            artifact(ts, to, block_num=args.block_num)
            torch.npu.synchronize()
            check(f"{name} lanes={lanes}", out, 40, 0.0)
            register_passed += 1

    print(f"tla.full register cast: {register_passed} passed, 0 failed, 0 skipped")
    return 0


@tla.kernel
def _duplicate_x2(
    src: tla.Tensor,
    dst: tla.Tensor,
    scalar,
    valid: tla.Int32,
    from_register: tla.Constexpr,
):
    src_ptr = tla.allocate(64, src.element_type, tla.AddressSpace.ub, 32)
    src_ub = tla.make_tensor_like(src_ptr, src, tla.arch.RowMajor)
    dst_ptr = tla.allocate(64, dst.element_type, tla.AddressSpace.ub, 32)
    dst_ub = tla.make_tensor_like(dst_ptr, dst, tla.arch.RowMajor)
    loaded = tla.flag("loaded", tla.pipes.MTE2, tla.pipes.VECTOR)
    stored = tla.flag("stored", tla.pipes.VECTOR, tla.pipes.MTE3)
    with tla.vector():
        tla.copy(src_ub, src)
        tla.copy(dst_ub, dst)
        tla.set_flag(loaded)
        tla.wait_flag(loaded)
        with tla.vec.func(mode="simd"):
            active, _ = tla.update_mask(
                valid, dtype=src.element_type, length=tla.arch.VLx2
            )
            if tla.const_expr(from_register):
                wide = tla.params.NormalLoadParams(length=tla.arch.VLx2)
                source = src_ub.load(wide)
                result = tla.full(
                    source, src.element_type, length=tla.arch.VLx2, mask=active
                )
            else:
                result = tla.full(
                    scalar, src.element_type, length=tla.arch.VLx2, mask=active
                )
            dst_ub.store(result, mask=active)
        tla.set_flag(stored)
        tla.wait_flag(stored)
        tla.copy(dst, dst_ub)
        tla.pipe_barrier(tla.pipes.ALL)


def check_duplicate_x2(device, dtype, from_register, valid):
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(device)

    lanes = torch.arange(64, dtype=torch.int64)
    source = (lanes - 32) * ((1 << 34) + 7) + 3
    scalar = (1 << 42) + 53
    if dtype is tla.UInt64:
        scalar = -scalar
    initial = torch.full((64,), -9123456789, dtype=torch.int64)
    expected = initial.clone()
    expected[:valid] = source[0] if from_register else scalar

    device_buffers = tuple(buffer.npu() for buffer in (source, initial))
    tensors = tuple(
        from_dlpack(buffer, layout_tag=tla.arch.RowMajor, element_type=dtype)
        for buffer in device_buffers
    )
    args = (
        *tensors,
        dtype(scalar if dtype is tla.Int64 else scalar % (1 << 64)),
        tla.Int32(valid),
    )
    artifact = tla.compile(
        _duplicate_x2, *args, from_register, options="--npu-arch 3510"
    )
    artifact(*args, block_num=1)
    torch.npu.synchronize()

    torch.testing.assert_close(device_buffers[-1].cpu(), expected, rtol=0, atol=0)


def _run_duplicate_x2(device: int) -> None:
    for dtype in (tla.Int64, tla.UInt64):
        for from_register in (False, True):
            for valid in (64, 43):
                check_duplicate_x2(device, dtype, from_register, valid)
                print(
                    f"PASS duplicate_x2 dtype={dtype.__name__} from_register={from_register} valid={valid}"
                )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--block-num", type=int, default=1)
    vlx2_cases = {
        "duplicate": _run_duplicate_x2,
    }
    parser.add_argument("--vlx2", choices=vlx2_cases, help="Run the selected double-VL case.")
    args = parser.parse_args()
    if args.vlx2 is not None:
        vlx2_cases[args.vlx2](args.device)
        return 0
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
