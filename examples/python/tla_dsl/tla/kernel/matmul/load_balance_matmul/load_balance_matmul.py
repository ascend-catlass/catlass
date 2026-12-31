# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Full-K matmul with balanced edges and M/N splitting in the last round."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import catlass.tla as tla
import torch
from torch_npu import npu

from scheduler import MODES, LoadBalanceScheduler
from tiling import TilingParams, do_tiling

_EXAMPLES = str(next(p for p in Path(__file__).resolve().parents if (p / "helpers").is_dir()))
if _EXAMPLES not in sys.path:
    sys.path.append(_EXAMPLES)

from helpers import compare, create_tla_tensor, get_block_num, to_hf32  # noqa: E402

_TORCH_DTYPES = {
    "f16": torch.float16,
    "bf16": torch.bfloat16,
    "f32": torch.float32,
}

# Compile the scheduler's scalar mapping for device use.
device_task_bounds = tla.jit(LoadBalanceScheduler._task_bounds)


@tla.jit
def _load_l1_tiles(
    gm_a: tla.Tensor,
    gm_b: tla.Tensor,
    l1_a_ptr,
    l1_b_ptr,
    mutex_l1a,
    mutex_l1b,
    m_start,
    n_start,
    start_k,
    height,
    width,
    k1: tla.Constexpr[int],
    cache_policy_a: tla.Constexpr[tla.params.CachePolicy],
    cache_policy_b: tla.Constexpr[tla.params.CachePolicy],
) -> None:
    """Load one K slice of A and B from GM into an L1 double-buffer slot."""
    tile_a = tla.get_tile(gm_a, tla.make_coord(m_start, start_k), tla.make_shape(height, k1))
    tile_b = tla.get_tile(gm_b, tla.make_coord(start_k, n_start), tla.make_shape(k1, width))
    l1_a = tla.make_tensor_like(l1_a_ptr, tile_a)
    l1_b = tla.make_tensor_like(l1_b_ptr, tile_b)
    with tla.mutex_guard(mutex_l1a):
        tla.copy(l1_a, tile_a, cache_policy=cache_policy_a)
    with tla.mutex_guard(mutex_l1b):
        tla.copy(l1_b, tile_b, cache_policy=cache_policy_b)


@tla.kernel
def load_balance_matmul_kernel(
    gm_a: tla.Tensor,
    gm_b: tla.Tensor,
    gm_c: tla.Tensor,
    tiling: tla.Constexpr[TilingParams],
    schedule: tla.Constexpr[LoadBalanceScheduler],
    disable_l2_a: tla.Constexpr[bool],
    disable_l2_b: tla.Constexpr[bool],
) -> None:
    dtype = gm_a.ptr.dtype
    k = gm_a.origin_shape[1]
    k_l1_count = (k + tiling.k1 - 1) // tiling.k1
    cache_policy_a = tla.params.CachePolicy.DISABLE if tla.const_expr(disable_l2_a) else tla.params.CachePolicy.NORMAL
    cache_policy_b = tla.params.CachePolicy.DISABLE if tla.const_expr(disable_l2_b) else tla.params.CachePolicy.NORMAL
    hf32_mode = (
        tla.params.HF32Mode.HF32_NEAREST_EVEN
        if tla.const_expr(dtype == tla.Float32)
        else tla.params.HF32Mode.HF32_DISABLE
    )

    # A and B advance together through the two slots at each memory level.
    l1a0 = tla.allocate(tiling.m1 * tiling.k1, dtype, tla.AddressSpace.l1, 512)
    l1a1 = tla.allocate(tiling.m1 * tiling.k1, dtype, tla.AddressSpace.l1, 512)
    l1b0 = tla.allocate(tiling.k1 * tiling.n1, dtype, tla.AddressSpace.l1, 512)
    l1b1 = tla.allocate(tiling.k1 * tiling.n1, dtype, tla.AddressSpace.l1, 512)
    l0a0 = tla.allocate(tiling.m0 * tiling.k0, dtype, tla.AddressSpace.l0a, 512)
    l0a1 = tla.allocate(tiling.m0 * tiling.k0, dtype, tla.AddressSpace.l0a, 512)
    l0b0 = tla.allocate(tiling.k0 * tiling.n0, dtype, tla.AddressSpace.l0b, 512)
    l0b1 = tla.allocate(tiling.k0 * tiling.n0, dtype, tla.AddressSpace.l0b, 512)
    l0c = tla.allocate(tiling.m0 * tiling.n0, tla.Float32, tla.AddressSpace.l0c, 1024)

    # Each A/B buffer slot has its own mutex so the alternate slot can stay in flight.
    mutex_l1a0 = tla.mutex(resource="l1a0", id=0)
    mutex_l1a1 = tla.mutex(resource="l1a1", id=1)
    mutex_l1b0 = tla.mutex(resource="l1b0", id=2)
    mutex_l1b1 = tla.mutex(resource="l1b1", id=3)
    mutex_l0a0 = tla.mutex(resource="l0a0", id=4)
    mutex_l0a1 = tla.mutex(resource="l0a1", id=5)
    mutex_l0b0 = tla.mutex(resource="l0b0", id=6)
    mutex_l0b1 = tla.mutex(resource="l0b1", id=7)

    with tla.cube():
        for task in tla.range(tla.arch.block_idx(), schedule.total_tasks, tla.arch.block_num()):
            m_start, n_start, height, width = device_task_bounds(task, schedule, tiling)
            if height > 0 and width > 0:
                out = tla.get_tile(gm_c, tla.make_coord(m_start, n_start), tla.make_shape(height, width))
                acc = tla.make_tensor_like(l0c, out)

                # Start every output tile with a known L1/L0 slot. The mutexes
                # still protect reuse when the previous task has a pending pipe
                # operation on the same slot.
                l1_slot = tla.as_numeric(0)
                l0_slot = tla.as_numeric(0)

                # Prologue: load the first K tile before entering the compute loop.
                # Later iterations prefetch into the alternate slot while this tile
                # is consumed by MTE1 and CUBE.
                _load_l1_tiles(
                    gm_a,
                    gm_b,
                    l1a0,
                    l1b0,
                    mutex_l1a0,
                    mutex_l1b0,
                    m_start,
                    n_start,
                    0,
                    height,
                    width,
                    tiling.k1,
                    cache_policy_a,
                    cache_policy_b,
                )

                for k1_idx in tla.range(0, k_l1_count, 1):
                    # Recreate the descriptor for the already-loaded slot. It
                    # carries the clipped edge shape for the final K tile, while the
                    # data was loaded by the prologue or previous prefetch.
                    start_k = k1_idx * tiling.k1
                    a = tla.get_tile(gm_a, tla.make_coord(m_start, start_k), tla.make_shape(height, tiling.k1))
                    b = tla.get_tile(gm_b, tla.make_coord(start_k, n_start), tla.make_shape(tiling.k1, width))
                    l1_a = tla.make_tensor_like(l1a0 if l1_slot == 0 else l1a1, a)
                    l1_b = tla.make_tensor_like(l1b0 if l1_slot == 0 else l1b1, b)
                    mutex_l1a = mutex_l1a0 if l1_slot == 0 else mutex_l1a1
                    mutex_l1b = mutex_l1b0 if l1_slot == 0 else mutex_l1b1

                    # Steady-state prefetch into the alternate L1 slot on MTE2
                    # before the current tile's MTE1/CUBE work.
                    if k1_idx + 1 < k_l1_count:
                        next_slot = 1 - l1_slot
                        _load_l1_tiles(
                            gm_a,
                            gm_b,
                            l1a0 if next_slot == 0 else l1a1,
                            l1b0 if next_slot == 0 else l1b1,
                            mutex_l1a0 if next_slot == 0 else mutex_l1a1,
                            mutex_l1b0 if next_slot == 0 else mutex_l1b1,
                            m_start,
                            n_start,
                            (k1_idx + 1) * tiling.k1,
                            height,
                            width,
                            tiling.k1,
                            cache_policy_a,
                            cache_policy_b,
                        )

                    k_l0_count = (l1_a.origin_shape[1] + tiling.k0 - 1) // tiling.k0
                    for k0_idx in tla.range(0, k_l0_count, 1):
                        a_part = tla.tile_view(l1_a, tla.make_shape(tiling.m0, tiling.k0), tla.make_coord(0, k0_idx))
                        b_part = tla.tile_view(l1_b, tla.make_shape(tiling.k0, tiling.n0), tla.make_coord(k0_idx, 0))
                        l0_a = tla.make_tensor_like(l0a0 if l0_slot == 0 else l0a1, a_part)
                        l0_b = tla.make_tensor_like(l0b0 if l0_slot == 0 else l0b1, b_part)

                        mutex_l0a = mutex_l0a0 if l0_slot == 0 else mutex_l0a1
                        mutex_l0b = mutex_l0b0 if l0_slot == 0 else mutex_l0b1
                        with tla.mutex_guard(mutex_l1a, mutex_l0a):
                            tla.copy(l0_a, a_part)
                        with tla.mutex_guard(mutex_l1b, mutex_l0b):
                            tla.copy(l0_b, b_part)

                        init_c = k1_idx == 0 and k0_idx == 0
                        is_last_k = k1_idx == k_l1_count - 1 and k0_idx == k_l0_count - 1
                        unit_flag = 0b11 if is_last_k else 0b10
                        with tla.mutex_guard(mutex_l0a, mutex_l0b):
                            tla.mmad(acc, l0_a, l0_b, init_c=init_c, unit_flag=unit_flag, hf32_mode=hf32_mode)
                        l0_slot = 1 - l0_slot
                    l1_slot = 1 - l1_slot

                tla.copy(out, acc, tla.params.CopyL0C2DstParams(unit_flag=0b11))


def run(args: argparse.Namespace) -> int:
    npu.set_device(args.device)
    core_num = get_block_num(-1, args.device, kind="cube")
    selected_tiling = do_tiling(
        args.m,
        args.n,
        args.k,
        args.dtype,
        core_num=core_num,
    )
    dtype = _TORCH_DTYPES[args.dtype]
    torch.manual_seed(0)
    a = torch.rand(args.m, args.k, dtype=dtype) * 10 - 5
    b = torch.rand(args.k, args.n, dtype=dtype) * 10 - 5
    if args.dtype == "f32":
        hf32_mode = tla.params.HF32Mode.HF32_NEAREST_EVEN
        expected = to_hf32(a, hf32_mode) @ to_hf32(b, hf32_mode)
    else:
        expected = (a.float() @ b.float()).to(dtype)
    a_dev = (a.contiguous() if args.layout_a == "row" else a.t().contiguous()).npu()
    b_dev = (b.contiguous() if args.layout_b == "row" else b.t().contiguous()).npu()
    c = torch.empty((args.m, args.n), dtype=dtype, device="npu")
    tensors = (
        create_tla_tensor(a_dev, args.layout_a),
        create_tla_tensor(b_dev, args.layout_b),
        create_tla_tensor(c, "row"),
    )

    print(
        f"mnk=({args.m},{args.n},{args.k}) layout={args.layout_a}/{args.layout_b} "
        f"dtype={args.dtype} cores={core_num} "
        f"l1_tile=({selected_tiling.m1},{selected_tiling.n1},{selected_tiling.k1}) "
        f"l0_tile=({selected_tiling.m0},{selected_tiling.n0},{selected_tiling.k0}) "
        f"swizzle=({selected_tiling.swizzle_direction},{selected_tiling.swizzle_offset})"
    )
    schedule = LoadBalanceScheduler.make_schedule(
        selected_tiling,
        core_num,
        args.mode,
    )
    # A is reused across N tiles and B is reused across M tiles. When there is
    # only one L1 tile in the reuse direction, keeping that operand in L2 gives
    # no benefit, so bypass L2 for its GM->L1 copies.
    disable_l2_a = schedule.grid_n == 1
    disable_l2_b = schedule.grid_m == 1
    artifact = tla.compile(
        load_balance_matmul_kernel,
        *tensors,
        selected_tiling,
        schedule,
        disable_l2_a,
        disable_l2_b,
        options="--npu-arch 3510",
    )
    c.fill_(float("nan"))
    artifact(*tensors, block_num=core_num)
    npu.synchronize()
    passed = compare(c.cpu(), expected, args.k)
    print(
        f"mode={args.mode} tasks={schedule.total_tasks} "
        f"split={schedule.m_split_num}x{schedule.n_split_num} passed={passed}"
    )
    return 0 if passed else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--m", type=int, default=3376)
    parser.add_argument("--n", type=int, default=1396)
    parser.add_argument("--k", type=int, default=4096)
    parser.add_argument("--layout-a", choices=("row", "col"), default="row")
    parser.add_argument("--layout-b", choices=("row", "col"), default="row")
    parser.add_argument("--dtype", choices=tuple(_TORCH_DTYPES), default="f16")
    parser.add_argument("--mode", choices=MODES, default="combined")
    args = parser.parse_args()
    if min(args.m, args.n, args.k) <= 0:
        parser.error("M, N and K must be positive")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
