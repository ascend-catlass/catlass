# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Capture and replay a three-kernel CATLASS SIMD pipeline with TorchNPU."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from math import prod
from statistics import median
from time import perf_counter

import torch
from torch_npu import npu

from catlass import tla
from catlass.tla.runtime import from_dlpack


def build_graph(launch_kernels: Callable[[], None], stream) -> npu.NPUGraph:
    """Capture the launches enqueued by the callback on the given stream."""
    graph = npu.NPUGraph()
    with npu.graph(graph, stream=stream):
        launch_kernels()
    return graph


SIMD_LANES = 64  # FP32 elements per vector register.
MAX_ELEMENTS = 8192  # Single-block UB limit for this demo.


@tla.kernel
def vector_binary(
    lhs: tla.Tensor,
    rhs: tla.Tensor,
    out: tla.Tensor,
    elements: tla.Constexpr,
    op: tla.Constexpr,
) -> None:
    ub_loaded = tla.flag("ub_loaded", tla.pipes.MTE2, tla.pipes.VECTOR)
    vec_done = tla.flag("vec_done", tla.pipes.VECTOR, tla.pipes.MTE3)
    chunks = (elements + SIMD_LANES - 1) // SIMD_LANES
    capacity = chunks * SIMD_LANES
    lhs_ptr = tla.allocate(capacity, tla.Float32, tla.AddressSpace.ub, 256)
    rhs_ptr = tla.allocate(capacity, tla.Float32, tla.AddressSpace.ub, 256)
    out_ptr = tla.allocate(capacity, tla.Float32, tla.AddressSpace.ub, 256)
    lhs_ub = tla.make_tensor_like(lhs_ptr, lhs, tla.arch.RowMajor)
    rhs_ub = tla.make_tensor_like(rhs_ptr, rhs, tla.arch.RowMajor)
    out_ub = tla.make_tensor_like(out_ptr, out, tla.arch.RowMajor)

    with tla.vector():
        tla.copy(lhs_ub, lhs)
        tla.copy(rhs_ub, rhs)
        tla.set_flag(ub_loaded)
        tla.wait_flag(ub_loaded)

        with tla.vec.func(mode="simd"):
            for i in tla.range(chunks):
                vl_shape, coord = tla.make_shape(SIMD_LANES), tla.make_coord(i)
                lhs_v = tla.tile_view(lhs_ub, vl_shape, coord)
                rhs_v = tla.tile_view(rhs_ub, vl_shape, coord)
                out_v = tla.tile_view(out_ub, vl_shape, coord)
                out_v.store(op(lhs_v.load(), rhs_v.load()))

        tla.set_flag(vec_done)
        tla.wait_flag(vec_done)
        tla.copy(out, out_ub)
        tla.pipe_barrier(tla.pipes.ALL)


@dataclass(frozen=True)
class PreparedKernel:
    name: str
    launch: Callable[[], object]
    output: torch.Tensor
    reference: Callable[[torch.Tensor], torch.Tensor]


def prepare_pipeline(device: str, shape: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor, list[PreparedKernel]]:
    elements = prod(shape)
    index = torch.arange(elements, dtype=torch.float32).reshape(shape)
    x_cpu = index.remainder(31)
    center_cpu = index.remainder(7)
    scale_cpu = (index.remainder(5) + 1) * 0.25
    bias_cpu = index.remainder(11) - 5

    x, center, scale, bias = (t.to(device) for t in (x_cpu, center_cpu, scale_cpu, bias_cpu))
    centered, scaled, out = (torch.empty_like(x) for _ in range(3))

    # Each intermediate device buffer is the next kernel's input.
    stages = (
        ("subtract center", tla.sub, torch.sub, x, center, centered, center_cpu),
        ("multiply by scale", tla.mul, torch.mul, centered, scale, scaled, scale_cpu),
        ("add bias", tla.add, torch.add, scaled, bias, out, bias_cpu),
    )
    cases = []
    for name, op, cpu_op, lhs, rhs, output, rhs_cpu in stages:
        # Elementwise kernels use flat views of the original buffers.
        tensors = tuple(from_dlpack(t.flatten(), layout_tag=tla.arch.RowMajor) for t in (lhs, rhs, output))
        artifact = tla.compile(vector_binary, *tensors, elements, op, options="--npu-arch 3510")
        launch = partial(artifact, *tensors, block_num=1)
        reference = partial(cpu_op, other=rhs_cpu)
        cases.append(PreparedKernel(name, launch, output, reference))
    return x, x_cpu, cases


def check_outputs(cases: list[PreparedKernel], x_cpu: torch.Tensor, stage: str) -> None:
    expected = x_cpu
    for case in cases:
        expected = case.reference(expected)
        torch.testing.assert_close(
            case.output.cpu(),
            expected,
            atol=0,
            rtol=0,
            msg=lambda message, name=case.name: f"{stage}: {name}\n{message}",
        )


def batch_time_us(launch, stream, repeats: int) -> float:
    """Measure completed work with one completion sync per batch."""
    stream.synchronize()
    start = perf_counter()
    for _ in range(repeats):
        launch()
    stream.synchronize()
    return (perf_counter() - start) * 1e6 / repeats


def run(args: argparse.Namespace) -> None:
    npu.set_device(args.device)
    x, x_cpu, cases = prepare_pipeline(f"npu:{args.device}", tuple(args.shape))

    def launch_kernels() -> None:
        for case in cases:
            case.launch()

    def clear_outputs() -> None:
        for case in cases:
            case.output.fill_(float("nan"))

    def steady_us(launch) -> float:
        for _ in range(args.warmup):
            launch()
        return median(batch_time_us(launch, stream, args.iterations) for _ in range(args.batches))

    npu.synchronize()  # Finish input copies.
    stream = npu.Stream()
    with npu.stream(stream):
        # Capture before any eager launch.
        start = perf_counter()
        graph = build_graph(launch_kernels, stream)
        build_ms = (perf_counter() - start) * 1e3

        clear_outputs()
        first_us = batch_time_us(graph.replay, stream, 1)
        check_outputs(cases, x_cpu, "Graph replay")
        replay_us = steady_us(graph.replay)

        clear_outputs()
        eager_us = steady_us(launch_kernels)
        check_outputs(cases, x_cpu, "Eager")

        # Reuse the captured graph with new values at the same input address.
        for offset in (8, -4):
            next_x = x_cpu + offset
            x.copy_(next_x)
            clear_outputs()
            graph.replay()
            stream.synchronize()
            check_outputs(cases, next_x, f"Graph replay with input offset {offset}")

    first_graph_ms = build_ms + first_us / 1000
    shape_label = "x".join(map(str, args.shape))
    eager_label = f"Eager ({len(cases)}-kernel chain, shape={shape_label})"
    first_label = "Graph first run (build + first replay)"
    replay_label = "Graph replay"
    width = max(len(eager_label), len(first_label), len(replay_label))
    print(f"{eager_label:<{width}}  {eager_us:>8.2f} us/group")
    print(f"{first_label:<{width}}  {first_graph_ms:>8.2f} ms")
    print(f"{replay_label:<{width}}  {replay_us:>8.2f} us/group   (Eager / replay: {eager_us / replay_us:.2f}x)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", type=int, default=0, help="NPU device index")
    parser.add_argument(
        "--shape",
        type=int,
        nargs="+",
        default=(128,),
        metavar="DIM",
        help="input dimensions, e.g. --shape 16 32 (default: 128)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=20,
        help="untimed runs before each steady-state measurement",
    )
    parser.add_argument("--iterations", type=int, default=1000, help="calls per batch")
    parser.add_argument("--batches", type=int, default=5, help="batches per measured case")
    args = parser.parse_args()
    if any(dim < 1 for dim in args.shape):
        parser.error("--shape dimensions must be positive")
    if prod(args.shape) > MAX_ELEMENTS:
        parser.error(f"--shape supports at most {MAX_ELEMENTS} elements")
    if args.warmup < 0 or min(args.iterations, args.batches) < 1:
        parser.error("--warmup must be non-negative; --iterations and --batches must be positive")
    run(args)


if __name__ == "__main__":
    main()
