# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with
# the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Check the FixPipe export to a zN destination in GM on one cube block."""

from __future__ import annotations

import argparse
import os

from catlass import tla
from catlass.tla.runtime import from_dlpack, make_fake_tensor

GUARD = 64
# MMAD depth per accumulator: the row and the column code ride in the first two K slices.
DEPTH = {"f32": 16, "i32": 32}
TLA_DTYPES = {"f32": tla.Float32, "f16": tla.Float16, "bf16": tla.BFloat16, "i8": tla.Int8, "u8": tla.UInt8}
ITEM_SIZE = {"f32": 4, "f16": 2, "bf16": 2, "i8": 1, "u8": 1}
SENTINEL = {"f32": -8192, "f16": -8192, "bf16": -8192, "i8": -128, "u8": 255}
# With the row and column weights in run_case both multiples of 8, every scaled
# accumulator is an integer, so the quantized output compares exactly.
SCALE = 0.125
OFFSET = {"i8": -3, "u8": 130}
QUANT_MODES = {
    "none": tla.params.QuantMode.NO_QUANT,
    "tensor": tla.params.QuantMode.PER_TENSOR,
    "channel": tla.params.QuantMode.PER_CHANNEL,
}

#: case -> (quant, accumulator, destination, relu, M, N). f32 -> f32 rides the
#: channel split and syncs FIX by flag; every other route drives it by unit flag.
CASES = {
    "noquant-f32": ("none", "f32", "f32", False, 64, 64),
    "noquant-relu-f32-f16": ("none", "f32", "f16", True, 64, 48),
    "pertensor-f32-i8": ("tensor", "f32", "i8", True, 64, 64),
    "pertensor-i32-u8": ("tensor", "i32", "u8", False, 64, 64),
    "perchannel-f32-i8": ("channel", "f32", "i8", False, 64, 64),
}


def check_fractal_storage(name, shape, stride, allocated_elements):
    # These staging views start at coordinate zero and have static, positive strides.
    required_elements = 1 + sum(
        (extent - 1) * step
        for axis_shape, axis_stride in zip(shape, stride)
        for extent, step in zip(axis_shape, axis_stride)
    )
    if required_elements > allocated_elements:
        raise ValueError(f"{name} needs {required_elements} elements, allocation has {allocated_elements}")


def make_kernel(m, n, k, input_dtype, acc_dtype, dst_dtype, quant, relu):
    rows_ru = (m + 15) // 16 * 16
    cols_ru = (n + 15) // 16 * 16
    in_c0 = 32 // (input_dtype.width // 8)
    dst_c0 = 32 // (dst_dtype.width // 8)
    b_l1_elements = (k + 15) // 16 * 16 * ((n + in_c0 - 1) // in_c0 * in_c0)
    quant_mode = QUANT_MODES[quant]
    channel_split = quant_mode is tla.params.QuantMode.NO_QUANT and dst_dtype is tla.Float32
    params = dict(quant_mode=quant_mode, relu_enable=relu, unit_flag=0 if channel_split else 3)
    if quant == "tensor":
        params["quant_scale"] = SCALE
        params["quant_offset"] = OFFSET["i8" if dst_dtype is tla.Int8 else "u8"]

    @tla.kernel
    def export(a: tla.Tensor, b: tla.Tensor, quant_in: tla.Tensor, out: tla.Tensor):
        loaded_l1 = tla.flag("loaded_l1", tla.pipes.MTE2, tla.pipes.MTE1)
        loaded_l0 = tla.flag("loaded_l0", tla.pipes.MTE1, tla.pipes.CUBE)
        quant_ready = tla.flag("quant_ready", tla.pipes.MTE2, tla.pipes.FIX)
        result_ready = tla.flag("result_ready", tla.pipes.CUBE, tla.pipes.FIX)

        a_l1 = tla.allocate(m * k, input_dtype, tla.AddressSpace.l1, 512)
        b_l1 = tla.allocate(b_l1_elements, input_dtype, tla.AddressSpace.l1, 512)
        a_l0 = tla.allocate(m * k, input_dtype, tla.AddressSpace.l0a, 512)
        b_l0 = tla.allocate(k * cols_ru, input_dtype, tla.AddressSpace.l0b, 512)
        c_l0 = tla.allocate(rows_ru * cols_ru, acc_dtype, tla.AddressSpace.l0c, 1024)
        l1_quant_ptr = tla.allocate(n, tla.UInt64, tla.AddressSpace.l1, 512)

        with tla.cube():
            a1 = tla.make_tensor_like(a_l1, a, tla.arch.zN)
            b1 = tla.make_tensor_like(b_l1, b, tla.arch.zN)
            a0 = tla.make_tensor_like(a_l0, a, tla.arch.zN)
            b0 = tla.make_tensor_like(b_l0, b, tla.arch.nZ)
            acc = tla.make_tensor(
                c_l0,
                tla.make_layout(
                    tla.make_shape((16, rows_ru // 16), (16, cols_ru // 16)),
                    tla.make_stride((16, 256), (1, rows_ru * 16)),
                    origin_shape=tla.make_shape(m, n),
                    layoutTag=tla.arch.L0Clayout,
                ),
            )
            dst = tla.make_tensor(
                out.ptr + GUARD,
                tla.make_layout(
                    tla.make_shape((16, rows_ru // 16), (dst_c0, n // dst_c0)),
                    tla.make_stride((dst_c0, 16 * dst_c0), (1, rows_ru * dst_c0)),
                    origin_shape=tla.make_shape(m, n),
                    layoutTag=tla.arch.zN,
                ),
            )
            check_fractal_storage("A L1", a1.shape, a1.stride, m * k)
            check_fractal_storage("B L1", b1.shape, b1.stride, b_l1_elements)
            check_fractal_storage("A L0A", a0.shape, a0.stride, m * k)
            check_fractal_storage("B L0B", b0.shape, b0.stride, k * cols_ru)
            check_fractal_storage("accumulator L0C", acc.shape, acc.stride, rows_ru * cols_ru)
            tla.copy(a1, a)
            tla.copy(b1, b)
            tla.set_flag(loaded_l1)
            tla.wait_flag(loaded_l1)
            tla.copy(a0, a1)
            tla.copy(b0, b1)
            tla.set_flag(loaded_l0)
            tla.wait_flag(loaded_l0)
            l1_quant = tla.make_tensor(
                l1_quant_ptr,
                tla.make_layout(tla.make_shape(n), tla.make_stride(1), layoutTag=tla.arch.VectorLayout),
            )
            tla.copy(l1_quant, quant_in)
            tla.set_flag(quant_ready)
            tla.wait_flag(quant_ready)
            if tla.const_expr(channel_split):
                tla.mmad(acc, a0, b0, init_c=True)
                tla.set_flag(result_ready)
                tla.wait_flag(result_ready)
            else:
                tla.mmad(acc, a0, b0, init_c=True, unit_flag=3)
            if tla.const_expr(quant == "channel"):
                tla.copy(dst, acc, tla.params.CopyL0C2DstParams(quant_tensor=l1_quant, **params))
            else:
                tla.copy(dst, acc, tla.params.CopyL0C2DstParams(**params))
            tla.pipe_barrier(tla.pipes.ALL)

    return export


def compile_case(case):
    quant, src, dst, relu, m, n = CASES[case]
    if src == "i32":
        input_dtype, acc_dtype = tla.Int8, tla.Int32
    else:
        input_dtype, acc_dtype = tla.Float16, tla.Float32
    k = DEPTH[src]
    kernel = make_kernel(m, n, k, input_dtype, acc_dtype, TLA_DTYPES[dst], quant, relu)
    storage = GUARD + (m + 15) // 16 * 16 * n + GUARD
    tensors = (
        make_fake_tensor(input_dtype, (m, k), (k, 1)),
        make_fake_tensor(input_dtype, (k, n), (n, 1)),
        make_fake_tensor(tla.UInt64, (n,), (1,), layout_tag=tla.arch.VectorLayout),
        make_fake_tensor(TLA_DTYPES[dst], (storage,), (1,)),
    )
    return tla.compile(kernel, *tensors, options="--npu-arch 3510")


def run_case(case, artifact, device):
    import torch

    quant, src, dst, relu, m, n = CASES[case]
    # The row code and the column code each ride in their own K slice, so the
    # accumulator is 16 * row + 8 * column with no carry between them.
    k = DEPTH[src]
    row_code = torch.arange(m, dtype=torch.int32) - m // 2
    col_code = torch.arange(n, dtype=torch.int32) - n // 2
    acc = 16 * row_code[:, None] + 8 * col_code[None, :]
    if src == "i32":
        left = torch.zeros(m, k, dtype=torch.int8)
        right = torch.zeros(k, n, dtype=torch.int8)
        left[:, 0] = row_code.to(torch.int8)
        right[1] = col_code.to(torch.int8)
    else:
        left = torch.zeros(m, k, dtype=torch.float16)
        right = torch.zeros(k, n, dtype=torch.float16)
        left[:, 0] = row_code.to(torch.float16)
        right[1] = col_code.to(torch.float16)
        acc = acc.to(torch.float32)
    left[:, 1] = 8
    right[0] = 16

    words = torch.zeros(n, dtype=torch.int64)
    if quant == "none":
        expected = acc.clamp_min(0) if relu else acc
    else:
        scale = torch.full((1, n), SCALE)
        offset = torch.full((1, n), OFFSET[dst])
        if quant == "channel":
            scale = (torch.arange(n) % 3 + 1).to(torch.float32).reshape(1, n) * SCALE
            offset = ((torch.arange(n) % 7 - 3) + OFFSET[dst]).to(torch.int64).reshape(1, n)
            bits = scale.view(torch.uint32).to(torch.int64) & 0xFFFFFFFF
            if dst == "i8":
                bits = bits | (1 << 46)
            words = (bits | ((offset & 0x1FF) << 37)).reshape(-1)
        scaled = acc * scale
        if relu:
            scaled = torch.where(acc > 0, scaled, torch.zeros_like(scaled))
        lo, hi = (-128, 127) if dst == "i8" else (0, 255)
        quantized = torch.round(torch.clamp(scaled, -256, 255)).to(torch.int16) + offset.to(torch.int16)
        expected = torch.clamp(quantized, lo, hi)

    dst_torch = {
        "f32": torch.float32,
        "f16": torch.float16,
        "bf16": torch.bfloat16,
        "i8": torch.int8,
        "u8": torch.uint8,
    }[dst]
    c0 = 32 // ITEM_SIZE[dst]
    rows_ru = (m + 15) // 16 * 16
    storage = GUARD + rows_ru * n + GUARD
    sentinel = SENTINEL[dst]
    # (M, N) -> (N / c0, M / 16, 16, c0): the physical order FixPipe lands.
    packed = expected.to(dst_torch).reshape(m // 16, 16, n // c0, c0).permute(2, 0, 1, 3).reshape(-1)
    out = torch.full((storage,), sentinel, dtype=dst_torch).npu()
    args = (
        from_dlpack(left.npu(), layout_tag=tla.arch.RowMajor),
        from_dlpack(right.npu(), layout_tag=tla.arch.RowMajor),
        from_dlpack(words.view(torch.uint64).npu(), layout_tag=tla.arch.VectorLayout),
        from_dlpack(out, layout_tag=tla.arch.RowMajor),
    )
    artifact(*args, block_num=1)
    torch.npu.synchronize()
    got = out.cpu()
    guards = (got[:GUARD], got[GUARD + packed.numel() :])
    for guard in guards:
        torch.testing.assert_close(guard, torch.full_like(guard, sentinel), atol=0, rtol=0)
    payload = got[GUARD : GUARD + packed.numel()]
    torch.testing.assert_close(payload, packed, atol=0, rtol=0)
    print(
        f"PASS case={case} m={m} n={n} dst={dst} quant={quant} relu={int(relu)} kernel={artifact.kernel_binary_path}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=tuple(CASES), action="append", help="Case to run (default: all)")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    cases = args.case or tuple(CASES)
    if args.compile_only:
        for case in cases:
            artifact = compile_case(case)
            print(f"compiled case={case} kernel={artifact.kernel_binary_path}", flush=True)
    else:
        import torch
        import torch_npu

        del torch_npu  # import required for torch.npu
        torch.npu.set_device(args.device)
        preflight = torch.arange(8, dtype=torch.float32, device=f"npu:{args.device}")
        torch.npu.synchronize()
        if preflight[-1].item() != 7:
            raise RuntimeError("NPU allocation preflight failed")
        print(
            f"preflight=passed visible={os.getenv('ASCEND_RT_VISIBLE_DEVICES', 'unset')} "
            f"logical={args.device}",
            flush=True,
        )
        for case in cases:
            run_case(case, compile_case(case), args.device)
    print(f"FixPipe L0C -> GM zN: {len(cases)} passed", flush=True)


if __name__ == "__main__":
    main()
