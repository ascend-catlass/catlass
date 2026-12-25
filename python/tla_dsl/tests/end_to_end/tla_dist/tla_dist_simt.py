# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise scalar and SIMT remote access with torchrun on two NPUs."""

import argparse
import os

from catlass import tla, tla_dist


def make_kernel(name, scope, engine):
    grouped_nbi = scope in ("warp", "block") and name.endswith("_nbi")
    if scope in ("warp", "block"):
        name += "_" + scope
    op = getattr(tla_dist, name)
    quiet = getattr(tla_dist, "quiet_" + scope, None)

    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor, pe: tla.Int32):
        with tla.vector():
            if tla.arch.block_idx() == 0 and tla.arch.sub_block_idx() == 0:
                with tla.vec.func(mode="simt", thread_block_dim=32):
                    if tla.const_expr(engine == "udma"):
                        params = tla_dist.params.UDMARemoteCopyParams(qp_idx=1)
                        op(dst, src, pe, params)
                        quiet(pe, params)
                    elif tla.const_expr(scope == "thread"):
                        lane, _, _ = tla.arch.thread_idx()
                        if lane == 0:
                            op(dst, src, pe)
                    elif tla.const_expr(grouped_nbi):
                        op(dst, src, pe, tla_dist.params.MTERemoteCopyParams())
                    else:
                        op(dst, src, pe)

    return kernel


@tla.kernel
def via_ub(dst: tla.Tensor, src: tla.Tensor, pe: tla.Int32):
    with tla.vector():
        if tla.arch.block_idx() == 0 and tla.arch.sub_block_idx() == 0:
            layout = tla.make_layout(tla.make_shape(1, 47), tla.make_stride(47, 1), layoutTag=tla.arch.RowMajor)
            ub = tla.make_tensor(tla.allocate(47, tla.Float32, tla.AddressSpace.ub, 32), layout)
            with tla.vec.func(mode="simt", thread_block_dim=1):
                tla_dist.get_nbi(ub, src, pe)
                tla_dist.put_nbi(dst, ub, pe)


@tla.kernel
def scalar_round_trip(dst: tla.Tensor, src: tla.Tensor, pe: tla.Int32, simt: tla.Constexpr[bool]):
    with tla.vector():
        if tla.arch.block_idx() == 0 and tla.arch.sub_block_idx() == 0:
            layout = tla.make_layout(tla.make_shape(1, 1), tla.make_stride(1, 1), layoutTag=tla.arch.RowMajor)
            source = tla.make_tensor(src.ptr + 3, layout)
            target = tla.make_tensor(dst.ptr + 2, layout)
            if tla.const_expr(simt):
                with tla.vec.func(mode="simt", thread_block_dim=1):
                    tla_dist.p(target, tla_dist.g(source, pe), pe)
            else:
                tla_dist.p(target, tla_dist.g(source, pe), pe)


@tla.kernel
def multi_queue_get(dst: tla.Tensor, src: tla.Tensor, pe: tla.Int32):
    with tla.cube():
        tla.pipe_barrier(tla.pipes.ALL)
    with tla.vector():
        row = tla.arch.sub_block_idx()
        layout = tla.make_layout(tla.make_shape(1, 47), tla.make_stride(47, 1), layoutTag=tla.arch.RowMajor)
        source = tla.make_tensor(src.ptr + row * 47, layout)
        target = tla.make_tensor(dst.ptr + row * 64, layout)
        one = tla.make_layout(tla.make_shape(1, 1), tla.make_stride(1, 1), layoutTag=tla.arch.RowMajor)
        before = tla.make_tensor(dst.ptr + row * 64 + 60, one)
        head = tla.make_tensor(dst.ptr + row * 64, one)
        with tla.vec.func(mode="simt", thread_block_dim=32):
            lane, _, _ = tla.arch.thread_idx()
            if lane == 0:
                tla_dist.p(before, tla_dist.g(head, 1 - pe) + 3, 1 - pe)
            params = tla_dist.params.UDMARemoteCopyParams(qp_idx=row)
            tla_dist.get_nbi_block(target, source, pe, params)
            tla_dist.quiet_block(pe, params)
        # The destination was read before GET. Consume the result through a
        # cache-bypassing scalar load after leaving the completed SIMT function.
        finished = tla.flag("get_complete", tla.pipes.VECTOR, tla.pipes.SCALAR)
        tla.set_flag(finished)
        tla.wait_flag(finished)
        tla.arch.store_bypass_dcache(dst.ptr + row * 64 + 61, tla.arch.load_bypass_dcache(dst.ptr + row * 64))


def run_extra(runtime, engine):
    torch = runtime.torch
    peer = 1 - runtime.rank
    cases = ("ub", "scalar p/g", "simt p/g") if engine == "mte" else ("multi-qp cached get",)
    for case in cases:
        with runtime.allocations() as allocate:
            rows = 1 if engine == "mte" else 2
            dtype = torch.float32 if engine == "mte" else torch.int32
            src, dst = allocate((rows, 47), dtype), allocate((rows, 64), dtype)
            values = torch.arange(rows * 47, dtype=dtype).reshape(rows, 47)
            src.copy_(values + 100 * runtime.rank)
            dst.fill_(-1)
            args = (
                tla.from_dlpack(dst, layout_tag=tla.arch.RowMajor),
                tla.from_dlpack(src, layout_tag=tla.arch.RowMajor),
                tla.Int32(peer),
            )
            expected = torch.full((rows, 64), -1, dtype=dtype)
            if case == "ub":
                kernel = via_ub
                expected[:, :47] = values + 100 * runtime.rank
            elif engine == "mte":
                kernel = scalar_round_trip
                args += (case == "simt p/g",)
                expected[0, 2] = values[0, 3] + 100 * runtime.rank
            else:
                kernel = multi_queue_get
                expected[:, :47] = values + 100 * peer
                expected[:, 60] = 2
                expected[:, 61] = expected[:, 0]
            artifact = runtime.compile(kernel, *args)
            runtime.launch(artifact, *args[:3])
            runtime.assert_equal(dst, expected)
            if runtime.rank == 0:
                print(f"PASS {engine}/{case}", flush=True)


def main():
    from tla_dist_runtime import initialized_runtime

    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=("mte", "udma"), default="mte")
    engine = parser.parse_args().engine
    if os.environ.get("WORLD_SIZE") != "2" or "LOCAL_RANK" not in os.environ:
        parser.error("launch with torchrun --standalone --nproc-per-node=2")
    with initialized_runtime(engine) as runtime:
        torch = runtime.torch
        peer = 1 - runtime.rank
        run_extra(runtime, engine)
        for scope in ("thread", "warp", "block") if engine == "mte" else ("warp", "block"):
            names = ("get_nbi", "put_nbi")
            if engine == "mte" and scope != "thread":
                names += ("get", "put")
            for name in names:
                with runtime.allocations() as allocate:
                    src, dst = allocate((1, 47)), allocate((1, 64))
                    values = torch.arange(47, dtype=torch.float32).reshape(1, 47)
                    src.copy_(values + 100 * runtime.rank)
                    dst.fill_(-1)
                    args = (
                        tla.from_dlpack(dst, layout_tag=tla.arch.RowMajor),
                        tla.from_dlpack(src, layout_tag=tla.arch.RowMajor),
                        tla.Int32(peer),
                    )
                    artifact = runtime.compile(make_kernel(name, scope, engine), *args)
                    runtime.launch(artifact, *args)
                    expected = torch.full((1, 64), -1, dtype=torch.float32)
                    expected[:, :47] = values + 100 * peer
                    runtime.assert_equal(dst, expected)
                    if runtime.rank == 0:
                        print(f"PASS {engine}/{scope}/{name}", flush=True)


if __name__ == "__main__":
    main()
