# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Check the physical FP32 or INT32 FixPipe export on both AIVs of one mixed block."""

from __future__ import annotations

import argparse
import hashlib
import os

from catlass import tla
from catlass.tla.runtime import from_dlpack, make_fake_tensor

GUARD = 64
STORAGE = 16384
SENTINEL = -8192


def check_fractal_storage(name, shape, stride, allocated_elements):
    # These staging views start at coordinate zero and have static, positive strides.
    required_elements = 1 + sum(
        (extent - 1) * step
        for axis_shape, axis_stride in zip(shape, stride)
        for extent, step in zip(axis_shape, axis_stride)
    )
    if required_elements > allocated_elements:
        raise ValueError(f"{name} needs {required_elements} elements, allocation has {allocated_elements}")


def local_tile(m, n, mode):
    # Rows, columns and column-block stride of the NZ tile that lands in each AIV.
    if mode == tla.params.L0C2UBMode.SPLIT_M:
        return m // 2, n, m // 2 * 16
    if mode == tla.params.L0C2UBMode.SPLIT_N:
        return m, n // 2, m * 16
    return m, n, m * 16


def make_kernel(m, n, k, input_dtype, acc_dtype, direct_nz, mode):
    local_rows, local_cols, local_pitch = local_tile(m, n, mode)
    c0 = 32 // (input_dtype.width // 8)
    b_l1_rows = ((k + 15) // 16) * 16
    b_l1_cols = ((n + c0 - 1) // c0) * c0
    b_l1_elements = b_l1_rows * b_l1_cols

    @tla.kernel
    def export(a: tla.Tensor, b: tla.Tensor, fill: tla.Tensor, out: tla.Tensor):
        loaded_l1 = tla.flag("loaded_l1", tla.pipes.MTE2, tla.pipes.MTE1)
        loaded_l0 = tla.flag("loaded_l0", tla.pipes.MTE1, tla.pipes.CUBE)
        ready = tla.cross_flag("sentinel_ready", mode=4)
        done = tla.cross_flag("fix_done", mode=2)
        store_ready = tla.flag("store_ready", tla.pipes.VECTOR, tla.pipes.MTE3)

        a_l1 = tla.allocate(m * k, input_dtype, tla.AddressSpace.l1, 512)
        b_l1 = tla.allocate(b_l1_elements, input_dtype, tla.AddressSpace.l1, 512)
        a_l0 = tla.allocate(m * k, input_dtype, tla.AddressSpace.l0a, 512)
        b_l0 = tla.allocate(k * n, input_dtype, tla.AddressSpace.l0b, 512)
        c_l0 = tla.allocate(m * n, acc_dtype, tla.AddressSpace.l0c, 1024)
        ub = tla.allocate(STORAGE, acc_dtype, tla.AddressSpace.ub, 256)
        ub_storage = tla.make_tensor_like(ub, fill, tla.arch.RowMajor)

        with tla.cube():
            a1 = tla.make_tensor_like(a_l1, a, tla.arch.zN)
            b1 = tla.make_tensor_like(b_l1, b, tla.arch.zN)
            a0 = tla.make_tensor_like(a_l0, a, tla.arch.zN)
            b0 = tla.make_tensor_like(b_l0, b, tla.arch.nZ)
            acc = tla.make_tensor(
                c_l0,
                tla.make_layout(
                    tla.make_shape((16, m // 16), (16, n // 16)),
                    tla.make_stride((16, 256), (1, m * 16)),
                    layoutTag=tla.arch.L0Clayout,
                ),
            )
            check_fractal_storage("A L1", a1.shape, a1.stride, m * k)
            check_fractal_storage("B L1", b1.shape, b1.stride, b_l1_elements)
            check_fractal_storage("A L0A", a0.shape, a0.stride, m * k)
            check_fractal_storage("B L0B", b0.shape, b0.stride, k * n)
            check_fractal_storage("accumulator L0C", acc.shape, acc.stride, m * n)
            tla.copy(a1, a)
            tla.copy(b1, b)
            tla.set_flag(loaded_l1)
            tla.wait_flag(loaded_l1)
            tla.copy(a0, a1)
            tla.copy(b0, b1)
            tla.set_flag(loaded_l0)
            tla.wait_flag(loaded_l0)
            tla.mmad(acc, a0, b0, init_c=True, unit_flag=3)

            tla.cross_core_wait_flag(ready, tla.pipes.FIX, aiv_id=0)
            tla.cross_core_wait_flag(ready, tla.pipes.FIX, aiv_id=1)
            if tla.const_expr(direct_nz):
                dst = tla.make_tensor(
                    ub + GUARD,
                    tla.make_layout(
                        tla.make_shape((16, m // 16), (16, n // 16)),
                        tla.make_stride((16, 256), (1, m * 16)),
                        layoutTag=tla.arch.L0Clayout,
                    ),
                )
                tla.copy(
                    dst,
                    acc,
                    tla.params.CopyL0C2DstParams(
                        l0c2ub_mode=mode,
                        unit_flag=3,
                    ),
                )
            else:
                row = tla.make_tensor(
                    ub + GUARD,
                    tla.make_layout(tla.make_shape(m, n), tla.make_stride(n, 1)),
                )
                tla.copy(
                    row,
                    acc,
                    tla.params.CopyL0C2DstParams(
                        l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M,
                        unit_flag=3,
                    ),
                )
            tla.cross_core_set_flag(done, tla.pipes.FIX)
            tla.pipe_barrier(tla.pipes.ALL)

        with tla.vector():
            aiv = tla.arch.sub_block_idx()
            out_row = tla.tile_view(
                out, tla.make_shape(1, STORAGE), tla.make_coord(aiv, 0)
            )
            tla.copy(ub_storage, fill)
            tla.cross_core_set_flag(ready, tla.pipes.MTE2, aiv_id=0)
            tla.cross_core_set_flag(ready, tla.pipes.MTE2, aiv_id=1)
            tla.cross_core_wait_flag(done, tla.pipes.VECTOR)
            tla.set_flag(store_ready)
            tla.wait_flag(store_ready)
            if tla.const_expr(direct_nz):
                scores = tla.make_tensor(
                    ub + GUARD,
                    tla.make_layout(
                        tla.make_shape((16, local_rows // 16), (16, local_cols // 16)),
                        tla.make_stride((16, 256), (1, local_pitch)),
                        layoutTag=tla.arch.L0Clayout,
                    ),
                )
                # The readback preserves the physical order and both guard regions.
                payload = scores.origin_shape[0] * scores.origin_shape[1]
                offsets = (0, GUARD, GUARD + payload)
                lengths = (GUARD, payload, STORAGE - GUARD - payload)
                for part in tla.range_constexpr(3):
                    offset, length = offsets[part], lengths[part]
                    layout = tla.make_layout(tla.make_shape(1, length), tla.make_stride(length, 1))
                    local_part = tla.make_tensor(scores.ptr + (offset - GUARD), layout)
                    out_part = tla.make_tensor(out_row.ptr_with_coord + offset, layout)
                    tla.copy(out_part, local_part)
            else:
                tla.copy(out_row, ub_storage)
            tla.pipe_barrier(tla.pipes.ALL)

    return export


def nz_block(scores, aiv, mode):
    # Rows and columns of the score tile that land in the UB of this AIV, or None.
    m, n = scores.shape
    if mode == tla.params.L0C2UBMode.SPLIT_M:
        return scores[aiv * (m // 2) : (aiv + 1) * (m // 2)]
    if mode == tla.params.L0C2UBMode.SPLIT_N:
        return scores[:, aiv * (n // 2) : (aiv + 1) * (n // 2)]
    target = 1 if mode == tla.params.L0C2UBMode.NO_SPLIT_VEC_1 else 0
    return scores if aiv == target else None


# Each sample is (direct_nz, mode); the RowMajor reference leg exists only for SPLIT_M.
SPLIT_M, SPLIT_N, VEC_0, VEC_1 = (
    tla.params.L0C2UBMode.SPLIT_M,
    tla.params.L0C2UBMode.SPLIT_N,
    tla.params.L0C2UBMode.NO_SPLIT_VEC_0,
    tla.params.L0C2UBMode.NO_SPLIT_VEC_1,
)
SAMPLES = {
    "splitm": ((True, SPLIT_M), (False, SPLIT_M), (False, SPLIT_M), (True, SPLIT_M), (True, SPLIT_M), (False, SPLIT_M)),
    "nosplit": ((True, VEC_0), (True, VEC_1), (True, VEC_0), (True, VEC_1)),
    "splitn": ((True, SPLIT_N), (True, SPLIT_N), (True, SPLIT_N), (True, SPLIT_N)),
}


def compile_case(m, n, direct_nz, dtype, mode):
    if dtype == "i32":
        k, input_dtype, acc_dtype = 2 * n, tla.Int8, tla.Int32
    else:
        k, input_dtype, acc_dtype = n, tla.Float16, tla.Float32
    kernel = make_kernel(m, n, k, input_dtype, acc_dtype, direct_nz, mode)
    tensors = (
        make_fake_tensor(input_dtype, (m, k), (k, 1)),
        make_fake_tensor(input_dtype, (k, n), (n, 1)),
        make_fake_tensor(acc_dtype, (1, STORAGE), (STORAGE, 1)),
        make_fake_tensor(acc_dtype, (2, STORAGE), (STORAGE, 1)),
    )
    return tla.compile(kernel, *tensors, options="--npu-arch 3510")


def run_device(m, n, samples, dtype, *, device=0):
    import torch
    import torch_npu

    torch.npu.set_device(device)
    preflight = torch.arange(8, dtype=torch.float32, device=f"npu:{device}")
    torch.npu.synchronize()
    observed = preflight[-1].item()
    if observed != 7:
        raise RuntimeError(f"NPU allocation preflight read back {observed}, expected 7")
    print(
        f"preflight=passed visible={os.getenv('ASCEND_RT_VISIBLE_DEVICES', 'unset')} logical={device} "
        f"torch={torch.__version__} torch_npu={torch_npu.__version__}",
        flush=True,
    )
    kernels = {case: compile_case(m, n, case[0], dtype, case[1]) for case in set(samples)}
    acc_dtype = torch.int32 if dtype == "i32" else torch.float32
    fill = torch.full((1, STORAGE), SENTINEL, dtype=acc_dtype).npu()
    initial = torch.full((2, STORAGE), SENTINEL, dtype=acc_dtype)
    if dtype == "i32":
        eye = torch.eye(n, dtype=torch.int8)
        right = torch.cat((eye * 64, eye)).npu()
    else:
        right = torch.eye(n, dtype=torch.float16).npu()

    for sample, (direct_nz, mode) in enumerate(samples):
        if dtype == "i32":
            # The two K ranges contribute the row and column codes independently.
            row_code = (torch.arange(m, dtype=torch.int32) - m // 2).roll(sample * 3)
            col_code = (torch.arange(n, dtype=torch.int32) - n // 2).roll(sample * 5)
            scores = row_code[:, None] * 64 + col_code[None, :]
            left = torch.cat(
                (row_code[:, None].expand(m, n), col_code[None, :].expand(m, n)),
                dim=1,
            ).to(torch.int8)
        else:
            scores = torch.arange(m * n, dtype=torch.float32) - (m * n // 2)
            scores = scores.roll(sample * 13).reshape(m, n)
            left = scores.to(torch.float16)
        out = torch.full_like(initial, 65536).npu()
        artifact = kernels[direct_nz, mode]
        args = (left.npu(), right, fill, out)
        _ = artifact(
            *(from_dlpack(t, layout_tag=tla.arch.RowMajor) for t in args), block_num=1
        )
        torch.npu.synchronize()
        got = out.cpu().view(torch.int32)
        expected = initial.clone()
        for aiv in range(2):
            if direct_nz:
                block = nz_block(scores, aiv, mode)
            else:
                block = scores[aiv * (m // 2) : (aiv + 1) * (m // 2)]
            if block is None:
                continue
            if direct_nz:
                physical = torch.cat(
                    [block[:, col : col + 16].flatten() for col in range(0, block.shape[1], 16)]
                )
            else:
                physical = block.flatten()
            expected[aiv, GUARD : GUARD + physical.numel()] = physical
        local_rows, local_cols, _ = local_tile(m, n, mode)
        expected_bits = expected.view(torch.int32)
        wrong = got != expected_bits
        end = GUARD + local_rows * local_cols
        payload_errors = wrong[:, GUARD:end].sum(dim=1).tolist()
        guard_errors = (
            wrong[:, :GUARD].sum(dim=1) + wrong[:, end:].sum(dim=1)
        ).tolist()
        digest = hashlib.sha256(got.numpy().tobytes()).hexdigest()
        print(
            f"sample={sample} m={m} n={n} nz={direct_nz} mode={mode.name} dtype={dtype} "
            f"payload_errors={payload_errors} "
            f"guard_errors={guard_errors} sha256={digest} kernel={artifact.kernel_binary_path}",
            flush=True,
        )
        torch.testing.assert_close(got, expected_bits, atol=0, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, default=64, choices=(32, 48, 64))
    parser.add_argument("--n", type=int, default=64, choices=(48, 64, 96))
    parser.add_argument("--dtype", default="f32", choices=("f32", "i32"))
    parser.add_argument("--mode", default="splitm", choices=tuple(SAMPLES))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    samples = SAMPLES[args.mode]
    if args.compile_only:
        for direct_nz, mode in dict.fromkeys(samples):
            artifact = compile_case(args.m, args.n, direct_nz, args.dtype, mode)
            print(
                f"m={args.m} n={args.n} nz={direct_nz} mode={mode.name} dtype={args.dtype} "
                f"kernel={artifact.kernel_binary_path}"
            )
    else:
        run_device(args.m, args.n, samples, args.dtype, device=args.device)


if __name__ == "__main__":
    main()
