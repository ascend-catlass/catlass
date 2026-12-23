# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Verify SIMT loop tails, reverse indexing and cross-lane operations."""

import argparse

from catlass import tla

_THREADS = 128
_CAPACITY = 1024


@tla.kernel
def _grid(src: tla.Tensor, dst: tla.Tensor, n: tla.Int32, runtime_step: tla.Int32):
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=_THREADS):
            tid, _, _ = tla.arch.thread_idx()
            step, _, _ = tla.arch.thread_block_dim()
            for i in tla.range(tid, n, step, unroll=4):
                dst[i] = src[i] + 1
            for j in tla.range(tid, n, runtime_step, unroll=4):
                dst[_CAPACITY + j] = src[j] + 2
            reverse = tla.range(n - 1 - tid, -1, step=-runtime_step, unroll=4)
            for k in reverse:
                dst[2 * _CAPACITY + k] = src[k] + 3
        tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def _nested(src: tla.Tensor, dst: tla.Tensor):
    rows = tla.range(7, -1, step=-1, unroll_full=True)
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=_THREADS):
            tid, _, _ = tla.arch.thread_idx()
            total = tla.Int32(0)
            for row in rows:
                peer = tla.arch.shuffle_sync_bfly(src[row * _THREADS + tid], 1)
                for j in tla.range(3, unroll=1):
                    total = total + peer + j
                dst[row * _THREADS + tid] = total
                tla.arch.sync_threads()
        tla.pipe_barrier(tla.pipes.ALL)


def main():
    import torch
    import torch_npu  # noqa: F401

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    host = torch.arange(_CAPACITY, dtype=torch.int32)
    src = host.to(f"npu:{args.device}")
    dst = torch.empty(3 * _CAPACITY, dtype=torch.int32, device=src.device)
    a = tla.from_dlpack(src, layout_tag=tla.arch.RowMajor)
    b = tla.from_dlpack(dst, layout_tag=tla.arch.RowMajor)
    grid = tla.compile(_grid, a, b, tla.Int32(0), tla.Int32(_THREADS), options="--npu-arch 3510")
    for n in (0, 1, 3, 127, 128, 129, 511, 512, 513, 1003, _CAPACITY):
        dst.fill_(-1)
        # A runtime stride larger than the block leaves mirrored gaps in the two traversals.
        runtime_step = _THREADS + n % 32
        grid(a, b, tla.Int32(n), tla.Int32(runtime_step), block_num=1)
        expected = torch.full((3, _CAPACITY), -1, dtype=torch.int32)
        for row in range(3):
            expected[row, :n] = host[:n] + row + 1
        gaps = host[:n] % runtime_step >= _THREADS
        expected[1, :n].masked_fill_(gaps, -1)
        expected[2, :n].masked_fill_(gaps.flip(0), -1)
        torch.testing.assert_close(dst.cpu(), expected.flatten(), rtol=0, atol=0)

    nested = tla.compile(_nested, a, b, options="--npu-arch 3510")
    dst.fill_(-1)
    nested(a, b, block_num=1)
    peers = host.reshape(-1, _THREADS)[:, torch.arange(_THREADS) ^ 1]
    prefix = (3 * peers + 3).flip(0).cumsum(0, dtype=torch.int32).flip(0)
    expected = torch.full((3 * _CAPACITY,), -1, dtype=torch.int32)
    expected[:_CAPACITY] = prefix.flatten()
    torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)


if __name__ == "__main__":
    main()
