# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check MTE tile transfers on two Ascend 950 devices with cann-shmem.

Run from python/tla_dsl after building with --enable-dist:
    torchrun --standalone --nproc-per-node=2 tests/end_to_end/tla_dist_mte.py
"""

import os
from dataclasses import dataclass
from datetime import timedelta

import shmem
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401 - register the NPU backend

from catlass import tla, tla_dist


@dataclass(frozen=True)
class CopyCase:
    direction: str
    columns: int
    mixed: bool = False
    direct: bool = False
    atomic: bool = False
    compact: bool = False
    dynamic: bool = False


@tla.kernel
def remote_copy(dst: tla.Tensor, src: tla.Tensor, peer: tla.Int32, case: tla.Constexpr[CopyCase]):
    shape = tla.make_shape(5, case.columns)
    src = tla.tile_view(src, shape, tla.make_coord(0, 0))
    dst = tla.tile_view(dst, shape, tla.make_coord(0, 0))
    buf = tla.allocate(5 * 16, tla.Float32, tla.AddressSpace.ub, 32)
    stride = case.columns if case.compact else 16
    tile = tla.make_tensor(
        buf,
        tla.make_layout(
            tla.make_shape(5, stride), tla.make_stride(stride, 1), origin_shape=shape, layoutTag=tla.arch.RowMajor
        ),
    )
    if tla.const_expr(case.direct):
        ready = tla.flag("ready", tla.pipes.MTE2, tla.pipes.MTE3, id=0)
    done = tla.flag("done", tla.pipes.MTE3, tla.pipes.MTE2, id=0)
    params = tla_dist.params.MTERemoteCopyParams(
        ub_workspace=None if case.direct else tile,
        event_id=None if case.direct else 1,
        atomic_mode=tla.params.AtomicMode.ADD if case.atomic else tla.params.AtomicMode.NONE,
        compact=case.compact,
    )
    if tla.const_expr(case.mixed):
        with tla.cube():
            tla.pipe_barrier(tla.pipes.ALL)
    with tla.vector():
        if tla.arch.sub_block_idx() == 0:
            for _ in tla.range(2):
                if tla.const_expr(case.direct):
                    if tla.const_expr(case.direction == "get"):
                        tla_dist.get_nbi(tile, src, peer, params)
                    elif tla.const_expr(case.compact):
                        # Load one contiguous packet so there are no gaps between UB rows.
                        n = 5 * case.columns
                        flat = tla.make_layout(tla.make_shape(1, n), tla.make_stride(n, 1), layoutTag=tla.arch.RowMajor)
                        tla.copy(tla.make_tensor(buf, flat), tla.make_tensor(src.ptr, flat))
                    else:
                        tla.copy(tile, src)
                    tla.set_flag(ready)
                    tla.wait_flag(ready)
                    if tla.const_expr(case.direction == "get"):
                        tla.copy(dst, tile)
                    else:
                        tla_dist.put_nbi(dst, tile, peer, params)
                elif tla.const_expr(case.direction == "get"):
                    tla_dist.get_nbi(dst, src, peer, params)
                else:
                    tla_dist.put_nbi(dst, src, peer, params)
                # Complete the store before the next iteration reuses the tile.
                tla.set_flag(done)
                tla.wait_flag(done)


def _check(status, operation):
    if status not in (None, 0):
        raise RuntimeError(f"{operation} failed with status {status}")


def _cases():
    for direction in ("get", "put"):
        yield CopyCase(direction, 16)
        yield CopyCase(direction, 13, mixed=True, dynamic=True)
        yield CopyCase(direction, 13, direct=True)
        yield CopyCase(direction, 16, mixed=True, atomic=True)
    yield CopyCase("put", 13, direct=True, compact=True)


def _run(rank, device):
    src = shmem.aclshmem_create_tensor((5, 24), device_id=device)
    dst = shmem.aclshmem_create_tensor((5, 32), device_id=device)
    try:
        values = torch.arange(5 * 24, dtype=torch.float32).reshape(5, 24)
        src.copy_(values + rank * 1000)
        for case in _cases():
            views = [tla.from_dlpack(t, layout_tag=tla.arch.RowMajor) for t in (dst, src)]
            if case.dynamic:
                views = [view.mark_layout_dynamic() for view in views]
            args = (*views, tla.Int32(1 - rank))
            # The two ranks share a cache. Let rank 0 finish compiling before
            # rank 1 opens the same artifacts.
            if rank == 1:
                dist.barrier()
            kernel = tla.compile(remote_copy, *args, case)
            if rank == 0:
                dist.barrier()
            dst.fill_(-7.0)
            torch.npu.synchronize()
            dist.barrier()
            # Only rank 0 initiates aligned transfers. This distinguishes Get
            # from Put even if two symmetric exchanges would look identical.
            bidirectional = case.columns != 16
            if rank == 0 or bidirectional:
                kernel(*args, block_num=1)
                torch.npu.synchronize()
            dist.barrier()

            expected = torch.full((5, 32), -7.0)
            if bidirectional or rank == (0 if case.direction == "get" else 1):
                source = values + (1 - rank) * 1000
                if case.compact:
                    source = source.flatten()[: 5 * case.columns].reshape(5, case.columns)
                tile = source[:, : case.columns]
                expected[:, : case.columns] = -7.0 + 2 * tile if case.atomic else tile
            torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)
            torch.testing.assert_close(src.cpu(), values + rank * 1000, rtol=0, atol=0)
            dist.barrier()
            if rank == 0:
                print(f"passed {case}", flush=True)
    finally:
        shmem.aclshmem_free_tensor(dst)
        shmem.aclshmem_free_tensor(src)


def main():
    device = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(device)
    dist.init_process_group("gloo", timeout=timedelta(seconds=180))
    try:
        if dist.get_world_size() != 2:
            raise ValueError("This test requires exactly two ranks")
        rank = dist.get_rank()
        _check(shmem.set_conf_store_tls(False, ""), "set_conf_store_tls")
        uid = [shmem.aclshmem_get_unique_id() if rank == 0 else None]
        dist.broadcast_object_list(uid, src=0)
        _check(shmem.aclshmem_init_using_unique_id(rank, 2, 64 * 1024 * 1024, uid[0]), "SHMEM initialization")
        try:
            _run(rank, device)
        finally:
            _check(shmem.aclshmem_finalize(), "SHMEM finalize")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
