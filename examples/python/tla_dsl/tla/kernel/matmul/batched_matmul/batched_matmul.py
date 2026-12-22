# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Basic batched MMAD (flag sync): Kernel + Host in one file.

Dynamic GM; batch/mnk/dtype/layout from CLI. A/B/C are packed 2D:
A (B*M, K), B (B*K, N), C (B*M, N); per batch C[b] = A[b] @ B[b].
"""

from __future__ import annotations

import sys
from pathlib import Path

_DSL_EXAMPLE_PATH = str(next(p for p in Path(__file__).resolve().parents if (p / "helpers").is_dir()))

if _DSL_EXAMPLE_PATH not in sys.path:
    sys.path.append(_DSL_EXAMPLE_PATH)

import argparse  # noqa: E402

import catlass.tla as tla  # noqa: E402
import torch  # noqa: E402
import torch_npu  # noqa: F401, E402

from helpers import TilingParams  # noqa: E402


def _batch_tensor(tensor, batch_idx, rows, cols) -> tla.Tensor:
    """View one batch with a 64-bit base-pointer shift."""
    from catlass.core_api import _as_value, _tensor_metadata_field

    tag = str(_tensor_metadata_field(_as_value(tensor), "layout_tag"))
    offset = batch_idx.to(tla.Int64) * tla.Int64(rows) * tla.Int64(tensor.stride[0])
    return tla.make_tensor(
        tensor.ptr + offset,
        tla.make_layout(
            tla.make_shape(rows, cols),
            tla.make_stride(tensor.stride[0], tensor.stride[1]),
            origin_shape=tla.make_shape(rows, cols),
            layoutTag=(tla.arch.ColumnMajor if tag == "ColumnMajor" else tla.arch.RowMajor),
        ),
    )


def _batch_matmul_golden(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Float32 batched matmul golden, chunked over the batch axis.

    ``a`` is ``(B, M, K)`` and ``b`` is ``(B, K, N)``. A single CPU
    ``torch.matmul`` over the whole batch corrupts results once its output
    exceeds 2**32 elements (bits of the output offset wrap, so the tail batches
    overwrite low addresses). Split ``B`` so each chunk's output stays under
    that limit.
    """
    batch = a.shape[0]
    per_batch_elem = a.shape[-2] * b.shape[-1]  # Per-batch, m*n element count
    chunk = max(1, 1 << 31 // per_batch_elem)

    ref = torch.empty(batch, a.shape[-2], b.shape[-1], dtype=torch.float32, device=a.device)
    for start in range(0, batch, chunk):
        stop = min(start + chunk, batch)
        ref[start:stop] = torch.matmul(a[start:stop].float(), b[start:stop].float())
    return ref


@tla.kernel
def batched_matmul_kernel(
    gm_a: tla.Tensor,
    gm_b: tla.Tensor,
    gm_c: tla.Tensor,
    batch: tla.Int32,
    m: tla.Int32,
    n: tla.Int32,
    k: tla.Int32,
    _tiling: tla.Constexpr[TilingParams],
) -> None:
    c0 = 0
    c1 = 1

    dtype_a = gm_a.ptr.dtype
    dtype_b = gm_b.ptr.dtype
    DTYPE_C = tla.Float32  # L0C accumulator only

    batch_cnt = batch
    m_dim = m
    n_dim = n
    k_dim = k

    l1a0_copy_end = tla.flag("l1a0_copy_end", tla.pipes.MTE2, tla.pipes.MTE1)
    l1a1_copy_end = tla.flag("l1a1_copy_end", tla.pipes.MTE2, tla.pipes.MTE1)
    l1b0_copy_end = tla.flag("l1b0_copy_end", tla.pipes.MTE2, tla.pipes.MTE1)
    l1b1_copy_end = tla.flag("l1b1_copy_end", tla.pipes.MTE2, tla.pipes.MTE1)
    l1a0_copy_start = tla.flag("l1a0_copy_start", tla.pipes.MTE1, tla.pipes.MTE2)
    l1a1_copy_start = tla.flag("l1a1_copy_start", tla.pipes.MTE1, tla.pipes.MTE2)
    l1b0_copy_start = tla.flag("l1b0_copy_start", tla.pipes.MTE1, tla.pipes.MTE2)
    l1b1_copy_start = tla.flag("l1b1_copy_start", tla.pipes.MTE1, tla.pipes.MTE2)
    l0a0_copy_start = tla.flag("l0a0_copy_start", tla.pipes.CUBE, tla.pipes.MTE1)
    l0a1_copy_start = tla.flag("l0a1_copy_start", tla.pipes.CUBE, tla.pipes.MTE1)
    l0b0_copy_start = tla.flag("l0b0_copy_start", tla.pipes.CUBE, tla.pipes.MTE1)
    l0b1_copy_start = tla.flag("l0b1_copy_start", tla.pipes.CUBE, tla.pipes.MTE1)
    l0_copy_end = tla.flag("l0_copy_end", tla.pipes.MTE1, tla.pipes.CUBE)

    l1a0_ptr = tla.allocate(_tiling.l1_tm * _tiling.l1_tk, dtype_a, tla.AddressSpace.l1, 512)
    l1a1_ptr = tla.allocate(_tiling.l1_tm * _tiling.l1_tk, dtype_a, tla.AddressSpace.l1, 512)
    l1b0_ptr = tla.allocate(_tiling.l1_tk * _tiling.l1_tn, dtype_b, tla.AddressSpace.l1, 512)
    l1b1_ptr = tla.allocate(_tiling.l1_tk * _tiling.l1_tn, dtype_b, tla.AddressSpace.l1, 512)
    l0a0_ptr = tla.allocate(_tiling.l0_tm * _tiling.l0_tk, dtype_a, tla.AddressSpace.l0a, 512)
    l0a1_ptr = tla.allocate(_tiling.l0_tm * _tiling.l0_tk, dtype_a, tla.AddressSpace.l0a, 512)
    l0b0_ptr = tla.allocate(_tiling.l0_tk * _tiling.l0_tn, dtype_b, tla.AddressSpace.l0b, 512)
    l0b1_ptr = tla.allocate(_tiling.l0_tk * _tiling.l0_tn, dtype_b, tla.AddressSpace.l0b, 512)
    l0c_ptr = tla.allocate(_tiling.l0_tm * _tiling.l0_tn, DTYPE_C, tla.AddressSpace.l0c, 1024)

    grid_m = (m_dim + _tiling.l1_tm - 1) // _tiling.l1_tm
    grid_n = (n_dim + _tiling.l1_tn - 1) // _tiling.l1_tn
    mn_blocks = grid_m * grid_n
    total_blocks = batch_cnt * mn_blocks

    with tla.cube():
        tla.set_flag(l1a0_copy_start)
        tla.set_flag(l1a1_copy_start)
        tla.set_flag(l1b0_copy_start)
        tla.set_flag(l1b1_copy_start)
        tla.set_flag(l0a0_copy_start)
        tla.set_flag(l0a1_copy_start)
        tla.set_flag(l0b0_copy_start)
        tla.set_flag(l0b1_copy_start)

        l1_buf_idx = c0
        l0_buf_idx = c0

        block_range = tla.range(tla.arch.block_idx(), total_blocks, tla.arch.block_num())
        for loop_idx in block_range:
            batch_idx = loop_idx // mn_blocks
            mn_linear = loop_idx % mn_blocks
            block_row = mn_linear // grid_n
            block_col = mn_linear % grid_n

            # Shift each batch's base pointer in Int64,
            # then tile the core block inside it.
            gm_a_batch = _batch_tensor(gm_a, batch_idx, m_dim, k_dim)
            gm_b_batch = _batch_tensor(gm_b, batch_idx, k_dim, n_dim)
            gm_c_batch = _batch_tensor(gm_c, batch_idx, m_dim, n_dim)

            gm_a_by_core = tla.tile_view(
                gm_a_batch,
                tla.make_shape(_tiling.l1_tm, k_dim),
                tla.make_coord(block_row, c0),
            )
            gm_b_by_core = tla.tile_view(
                gm_b_batch,
                tla.make_shape(k_dim, _tiling.l1_tn),
                tla.make_coord(c0, block_col),
            )
            gm_c_by_core = tla.tile_view(
                gm_c_batch,
                tla.make_shape(_tiling.l1_tm, _tiling.l1_tn),
                tla.make_coord(block_row, block_col),
            )

            k_block = gm_a_by_core.origin_shape[1]
            k_l1_count = (k_block + _tiling.l1_tk - 1) // _tiling.l1_tk
            k_l1_range = tla.range(c0, k_l1_count, c1)

            l0_c = tla.make_tensor_like(l0c_ptr, gm_c_by_core)

            for k_l1 in k_l1_range:
                gm_a_l1 = tla.tile_view(
                    gm_a_by_core,
                    tla.make_shape(_tiling.l1_tm, _tiling.l1_tk),
                    tla.make_coord(c0, k_l1),
                )
                gm_b_l1 = tla.tile_view(
                    gm_b_by_core,
                    tla.make_shape(_tiling.l1_tk, _tiling.l1_tn),
                    tla.make_coord(k_l1, c0),
                )

                l1_a = tla.make_tensor_like(l1a0_ptr if (l1_buf_idx == c0) else l1a1_ptr, gm_a_l1)
                l1_b = tla.make_tensor_like(l1b0_ptr if (l1_buf_idx == c0) else l1b1_ptr, gm_b_l1)
                if l1_buf_idx == c0:
                    tla.wait_flag(l1a0_copy_start)
                else:
                    tla.wait_flag(l1a1_copy_start)
                tla.copy(l1_a, gm_a_l1)
                if l1_buf_idx == c0:
                    tla.set_flag(l1a0_copy_end)
                else:
                    tla.set_flag(l1a1_copy_end)

                if l1_buf_idx == c0:
                    tla.wait_flag(l1b0_copy_start)
                else:
                    tla.wait_flag(l1b1_copy_start)
                tla.copy(l1_b, gm_b_l1)
                if l1_buf_idx == c0:
                    tla.set_flag(l1b0_copy_end)
                else:
                    tla.set_flag(l1b1_copy_end)

                k_l0_count = (l1_a.origin_shape[1] + _tiling.l0_tk - 1) // _tiling.l0_tk
                k_l0_range = tla.range(c0, k_l0_count, c1)
                for k_l0 in k_l0_range:
                    l1_a_l0 = tla.tile_view(
                        l1_a,
                        tla.make_shape(_tiling.l0_tm, _tiling.l0_tk),
                        tla.make_coord(c0, k_l0),
                    )
                    l1_b_l0 = tla.tile_view(
                        l1_b,
                        tla.make_shape(_tiling.l0_tk, _tiling.l0_tn),
                        tla.make_coord(k_l0, c0),
                    )
                    l0_a = tla.make_tensor_like(l0a0_ptr if (l0_buf_idx == c0) else l0a1_ptr, l1_a_l0)
                    l0_b = tla.make_tensor_like(l0b0_ptr if (l0_buf_idx == c0) else l0b1_ptr, l1_b_l0)
                    if k_l0 == 0:
                        if l1_buf_idx == c0:
                            tla.wait_flag(l1a0_copy_end)
                        else:
                            tla.wait_flag(l1a1_copy_end)

                    if l0_buf_idx == c0:
                        tla.wait_flag(l0a0_copy_start)
                    else:
                        tla.wait_flag(l0a1_copy_start)
                    tla.copy(l0_a, l1_a_l0)
                    if k_l0 == k_l0_count - 1:
                        if l1_buf_idx == c0:
                            tla.set_flag(l1a0_copy_start)
                        else:
                            tla.set_flag(l1a1_copy_start)

                    if k_l0 == 0:
                        if l1_buf_idx == c0:
                            tla.wait_flag(l1b0_copy_end)
                        else:
                            tla.wait_flag(l1b1_copy_end)
                    if l0_buf_idx == c0:
                        tla.wait_flag(l0b0_copy_start)
                    else:
                        tla.wait_flag(l0b1_copy_start)
                    tla.copy(l0_b, l1_b_l0)
                    if k_l0 == k_l0_count - 1:
                        if l1_buf_idx == c0:
                            tla.set_flag(l1b0_copy_start)
                        else:
                            tla.set_flag(l1b1_copy_start)

                    tla.set_flag(l0_copy_end)
                    tla.wait_flag(l0_copy_end)

                    unit_flag = 0b11 if (k_l1 == k_l1_count - 1) and (k_l0 == k_l0_count - 1) else 0b10
                    init_c = True if k_l1 == 0 and k_l0 == 0 else False
                    tla.mmad(l0_c, l0_a, l0_b, init_c=init_c, unit_flag=unit_flag)
                    if l0_buf_idx == c0:
                        tla.set_flag(l0a0_copy_start)
                        tla.set_flag(l0b0_copy_start)
                    else:
                        tla.set_flag(l0a1_copy_start)
                        tla.set_flag(l0b1_copy_start)
                    l0_buf_idx = c1 - l0_buf_idx
                l1_buf_idx = c1 - l1_buf_idx

            tla.copy(
                gm_c_by_core,
                l0_c,
                tla.params.CopyL0C2DstParams(unit_flag=0b11),
            )

        tla.wait_flag(l1a0_copy_start)
        tla.wait_flag(l1a1_copy_start)
        tla.wait_flag(l1b0_copy_start)
        tla.wait_flag(l1b1_copy_start)
        tla.wait_flag(l0a0_copy_start)
        tla.wait_flag(l0a1_copy_start)
        tla.wait_flag(l0b0_copy_start)
        tla.wait_flag(l0b1_copy_start)


def run(args: argparse.Namespace) -> int:
    from helpers import (
        get_block_num,
        create_tla_tensor,
        compare,
    )

    torch.npu.set_device(args.device)
    print(
        f"--- batch=({args.batch}) mnk=({args.m},{args.n},{args.k}) "
        f"layout={args.layout_a}/{args.layout_b} "
        f"dtype={args.dtype_a}/{args.dtype_b}/{args.dtype_c} ---"
    )
    torch.manual_seed(0)
    dtypes = {"f16": torch.float16, "bf16": torch.bfloat16}
    dtype_a = dtypes[args.dtype_a]
    dtype_b = dtypes[args.dtype_b]
    dtype_c = dtypes[args.dtype_c]

    a = torch.rand(args.batch, args.m, args.k, dtype=dtype_a, device="cpu") * 10.0 - 5.0
    b = torch.rand(args.batch, args.k, args.n, dtype=dtype_b, device="cpu") * 10.0 - 5.0
    c = torch.rand(args.batch, args.m, args.n, dtype=dtype_c, device="cpu") * 10.0 - 5.0
    ref = _batch_matmul_golden(a, b)
    if dtype_c in (torch.float16, torch.bfloat16):
        ref = ref.to(dtype_c).float()
    ref = ref.reshape(args.batch * args.m, args.n)

    a = a.reshape(args.batch * args.m, args.k)
    b = b.reshape(args.batch * args.k, args.n)
    c = c.reshape(args.batch * args.m, args.n)

    a = (a.contiguous() if args.layout_a == "row" else a.permute(1, 0).contiguous()).npu()
    b = (b.contiguous() if args.layout_b == "row" else b.permute(1, 0).contiguous()).npu()
    c = c.contiguous().npu()
    a_tensor = create_tla_tensor(a, args.layout_a)
    b_tensor = create_tla_tensor(b, args.layout_b)
    c_tensor = create_tla_tensor(c, "row")
    batch_arg = tla.Int32(args.batch)
    m_arg = tla.Int32(args.m)
    n_arg = tla.Int32(args.n)
    k_arg = tla.Int32(args.k)

    artifact = tla.compile(
        batched_matmul_kernel,
        a_tensor,
        b_tensor,
        c_tensor,
        batch_arg,
        m_arg,
        n_arg,
        k_arg,
        TilingParams(dtype=args.dtype_a),
        options="--npu-arch 3510",
    )
    block_num = get_block_num(args.block_num, args.device, kind="cube")
    artifact(
        a_tensor,
        b_tensor,
        c_tensor,
        batch_arg,
        m_arg,
        n_arg,
        k_arg,
        block_num=block_num,
    )
    torch.npu.synchronize()

    passed = compare(c.detach().cpu(), ref, args.k)
    print(f"passed={passed} cache_key={artifact.cache_key}")
    print(f"kernel.o={artifact.kernel_binary_path}")
    return 0 if passed else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch", type=int, default=5)
    parser.add_argument("--m", type=int, default=256)
    parser.add_argument("--n", type=int, default=512)
    parser.add_argument("--k", type=int, default=1024)
    parser.add_argument("--layout-a", choices=("row", "col"), default="row")
    parser.add_argument("--layout-b", choices=("row", "col"), default="row")
    parser.add_argument("--dtype-a", choices=("f16", "bf16"), default="f16")
    parser.add_argument("--dtype-b", choices=("f16", "bf16"), default="f16")
    parser.add_argument("--dtype-c", choices=("f16", "bf16"), default="f16")
    parser.add_argument("--block-num", type=int, default=-1)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
