# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Shared BSA configuration, constants, and device helpers."""

# Keep explicit branches/scopes interpreted by the DSL frontend.
# ruff: noqa: PLR1730
from __future__ import annotations

from dataclasses import dataclass

from catlass import tla

Q_ROWS_PER_AIV = 64
EXPONENT_FLOOR = -32768.0


@dataclass(frozen=True)
class BSAConfig:
    """Physical extents are runtime i32 scalars. Constexpr fields specialize the kernel."""

    b: int
    nq: int
    nkv: int
    sq: int
    skv: int
    d: tla.Constexpr[int]
    cq: int
    ck: int
    row_cap: int
    block_x: tla.Constexpr[int]
    block_y: tla.Constexpr[int]
    scale_value: tla.Constexpr[float]
    output_dtype: tla.Constexpr[str]
    lse_enabled: tla.Constexpr[bool]
    has_effective: tla.Constexpr[bool]
    effective_blocks: int = 0


def align_up(value: int, unit: int) -> int:
    if value < 0 or unit <= 0:
        raise ValueError("value must be nonnegative and unit must be positive")
    return ((value + unit - 1) // unit) * unit


@tla.jit
def mutex_event(mutex, pipe):
    mutex.lock(pipe=pipe)
    mutex.unlock(pipe=pipe)


@tla.jit
def mutex_handoff(mutex, producer, consumer):
    """Order work already queued on one pipe before the other pipe proceeds."""
    mutex_event(mutex, producer)
    mutex_event(mutex, consumer)


@tla.jit
def access_slot_mutex(slot, slots, pipe, acquire: tla.Constexpr[bool]):
    for i in tla.range_constexpr(len(slots)):
        if slot == i:
            if tla.const_expr(acquire):
                slots[i].lock(pipe=pipe)
            else:
                slots[i].unlock(pipe=pipe)


@tla.jit
def ring_index(value: tla.Int64, modulus: tla.Constexpr[int]) -> tla.Int32:
    """Reduce the full runtime stream position before narrowing to a buffer index."""
    return (value % tla.Int64(modulus)).to(tla.Int32)


@tla.jit
def active_q_rows(
    eff: tla.Tensor,
    qlens: tla.Tensor,
    batch: tla.Int32,
    head: tla.Int32,
    q_block: tla.Int32,
    q_part: tla.Int32,
    cfg: BSAConfig,
) -> tla.Int32:
    """Intersect the Q128 task with the sequence and original block prefix."""
    part_start = q_part * 128
    q_start = q_block * cfg.block_x + part_start
    rows = qlens[batch].to(tla.Int32) - q_start
    if rows > 128:
        rows = tla.Int32(128)
    block_remaining = cfg.block_x - part_start
    if rows > block_remaining:
        rows = block_remaining
    if tla.const_expr(cfg.has_effective):
        offset = (
            (batch * cfg.nq + head).to(tla.Int64) * tla.Int64(cfg.effective_blocks) + q_block.to(tla.Int64)
        ) * tla.Int64(2)
        prefix = eff[offset]
        if prefix < 0:
            prefix = tla.Int32(0)
        if prefix > cfg.block_x:
            prefix = tla.Int32(cfg.block_x)
        prefix_remaining = prefix - part_start
        if rows > prefix_remaining:
            rows = prefix_remaining
    if rows < 0:
        rows = tla.Int32(0)
    return rows


@tla.jit
def active_tile_count(
    indices: tla.Tensor,
    row_base: tla.Int64,
    count: tla.Int32,
    kv_len: tla.Int32,
    cfg: BSAConfig,
) -> tla.Int32:
    """Bound a generic upper-bound search by selected/unselected capacities.

    With B possible in-range block indices and C selected indices out of K,
    their intersection lies in [max(0,C-(K-B)), min(C,B)]. These bounds hold
    for every sparse pattern; no full-length or all-selected probe is needed.
    """
    parts = (cfg.block_y + 127) // 128
    possible = ((kv_len.to(tla.Int64) + tla.Int64(cfg.block_y - 1)) // tla.Int64(cfg.block_y)).to(tla.Int32)
    valid_blocks = clamp_nonnegative_i32(possible, cfg.ck)
    low = clamp_nonnegative_i32(count - tla.Int32(cfg.ck) + valid_blocks, cfg.ck)
    high = min(count, valid_blocks)
    while low < high:
        middle = low + (high - low) // 2
        block = indices[row_base + middle.to(tla.Int64)]
        if block.to(tla.Int64) * tla.Int64(cfg.block_y) < kv_len.to(tla.Int64):
            low = middle + 1
        else:
            high = middle
    active = tla.Int32(0)
    if low > 0:
        last_block = indices[row_base + (low - 1).to(tla.Int64)]
        remaining = kv_len.to(tla.Int64) - last_block.to(tla.Int64) * tla.Int64(cfg.block_y)
        last_parts = ((remaining + tla.Int64(127)) // tla.Int64(128)).to(tla.Int32)
        # Every selected in-range block has at least one live tile. Clipping
        # the missing suffix to parts-1 lets ordinary constant folding remove
        # the last-index read whenever the block geometry contains one tile.
        missing = clamp_nonnegative_i32(tla.Int32(parts) - last_parts, parts - 1)
        active = low * parts - missing
    return active


@tla.jit
def pair_transfer_extent(y0, y1, capacity):
    """Conservative extent for two independent prefixes."""
    return clamp_nonnegative_i32(max(y0, y1), capacity)


@tla.jit
def clamp_nonnegative_i32(value, capacity):
    """Bound an index count or a missing-tile count."""
    return min(max(value, tla.Int32(0)), tla.Int32(capacity))
