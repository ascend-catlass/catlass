# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Host-side schedulers for fixed-tile and load-balanced matmul."""

from dataclasses import dataclass

from tiling import DATA_TYPE_SIZE, normalize_dtype

MODES = ("baseline", "edge", "tail", "combined")


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _tile_step(dtype: str) -> int:
    return max(16, 32 // DATA_TYPE_SIZE[dtype])


def _validate_inputs(tiling, core_num: int) -> None:
    if min(tiling.m, tiling.n, tiling.m1, tiling.n1, core_num, tiling.swizzle_offset) <= 0:
        raise ValueError("M, N, tile sizes, core count and swizzle offset must be positive")
    if tiling.swizzle_direction not in (0, 1):
        raise ValueError("Invalid swizzle direction")
    normalize_dtype(tiling.dtype)


@dataclass(frozen=True)
class NormalSwizzleScheduler:
    """Fixed-tile Zn/Nz swizzle scheduler for M/N output blocks.

    Every task covers one output tile, with the last row and column clipped to
    the problem shape. ``LoadBalanceScheduler`` inherits this common grid and
    coordinate logic and adds edge tile balancing and tail-round M/N splitting.
    """

    grid_m: int
    grid_n: int
    m_full_block: int
    n_full_block: int
    m_tile_size: int
    n_tile_size: int
    normal_tile_num: int
    tail_tile_num: int
    m_split_num: int = 1
    n_split_num: int = 1

    @classmethod
    def _from_axes(
        cls,
        *,
        core_num: int,
        m_axis: tuple[int, int, int],
        n_axis: tuple[int, int, int],
        m_split_num: int = 1,
        n_split_num: int = 1,
    ) -> "NormalSwizzleScheduler":
        grid_m, full_m, size_m = m_axis
        grid_n, full_n, size_n = n_axis
        total = grid_m * grid_n
        tail = total % core_num
        return cls(
            grid_m=grid_m,
            grid_n=grid_n,
            m_full_block=full_m,
            n_full_block=full_n,
            m_tile_size=size_m,
            n_tile_size=size_n,
            normal_tile_num=total - tail,
            tail_tile_num=tail,
            m_split_num=m_split_num,
            n_split_num=n_split_num,
        )

    @classmethod
    def make_schedule(
        cls,
        tiling,
        core_num: int,
    ) -> "NormalSwizzleScheduler":
        _validate_inputs(tiling, core_num)
        return cls._from_axes(
            core_num=core_num,
            m_axis=(_ceil_div(tiling.m, tiling.m1), 0, tiling.m1),
            n_axis=(_ceil_div(tiling.n, tiling.n1), 0, tiling.n1),
        )

    @property
    def split_num_per_tile(self) -> int:
        return self.m_split_num * self.n_split_num

    @property
    def total_tasks(self) -> int:
        return self.normal_tile_num + self.tail_tile_num * self.split_num_per_tile

    def task_bounds(self, task: int, tiling) -> tuple[int, int, int, int]:
        """Return this scheduler's element bounds."""
        return self._task_bounds(task, self, tiling)

    @staticmethod
    def _task_bounds(task: int, schedule, tiling) -> tuple[int, int, int, int]:
        """Map a task index to output origin and shape ``(m_start, n_start, height, width)``."""
        parts = schedule.split_num_per_tile
        is_split = parts > 1 and task >= schedule.normal_tile_num
        tile_idx = schedule.normal_tile_num + (task - schedule.normal_tile_num) // parts if is_split else task

        # Zn traverses bands of rows; Nz transposes the traversal. Reverse the
        # long axis in odd bands, including a partial last band.
        zn = tiling.swizzle_direction == 0
        major = schedule.grid_m if zn else schedule.grid_n
        minor = schedule.grid_n if zn else schedule.grid_m
        offset = tiling.swizzle_offset
        band = tile_idx // (offset * minor)
        within = tile_idx % (offset * minor)
        band_size = min(offset, major - band * offset)
        along = band * offset + within % band_size
        across = within // band_size
        across = minor - across - 1 if band % 2 == 1 else across
        row = along if zn else across
        col = across if zn else along

        # Compute the output origin and clipped edge shape without special cases.
        m_start = row * schedule.m_tile_size + min(row, schedule.m_full_block) * (tiling.m1 - schedule.m_tile_size)
        n_start = col * schedule.n_tile_size + min(col, schedule.n_full_block) * (tiling.n1 - schedule.n_tile_size)
        height = (
            tiling.m - m_start
            if row == schedule.grid_m - 1
            else (schedule.m_tile_size if row >= schedule.m_full_block else tiling.m1)
        )
        width = (
            tiling.n - n_start
            if col == schedule.grid_n - 1
            else (schedule.n_tile_size if col >= schedule.n_full_block else tiling.n1)
        )

        if is_split:
            sub = (task - schedule.normal_tile_num) % parts
            rows = schedule.m_split_num
            cols = schedule.n_split_num
            step = _tile_step(tiling.dtype)
            sub_row = sub // cols
            sub_col = sub % cols
            sub_m = _ceil_div(height, rows) // step * step
            sub_n = _ceil_div(width, cols) // step * step
            m_start = m_start + sub_row * sub_m
            n_start = n_start + sub_col * sub_n
            height = height - sub_row * sub_m if sub_row == rows - 1 else sub_m
            width = width - sub_col * sub_n if sub_col == cols - 1 else sub_n
        return m_start, n_start, height, width


@dataclass(frozen=True)
class LoadBalanceScheduler(NormalSwizzleScheduler):
    """Edge and tail scheduler derived from ``NormalSwizzleScheduler``."""

    @staticmethod
    def _balance_axis(length: int, tile: int, step: int, balance: bool) -> tuple[int, int, int]:
        """Keep the grid size and shorten selected tiles by one step."""
        count = _ceil_div(length, tile)
        if tile <= step:
            return count, 0, tile
        reduced = tile - step
        extra = length - count * reduced
        if balance and length % tile and extra > 0:
            return count, _ceil_div(extra, step), reduced
        return count, 0, tile

    @staticmethod
    def _compute_tail_split(tile_m: int, tile_n: int, step: int, core_num: int, tail: int) -> tuple[int, int]:
        """Choose M/N split factors so tail tiles use the available cores."""
        if tail == 0 or tail > core_num // 2:
            return 1, 1
        budget = core_num // tail
        rows = min(max(1, tile_m // step), budget)
        cols = min(max(1, tile_n // step), budget)
        while rows * cols > budget:
            if rows >= cols:
                rows -= 1
            else:
                cols -= 1
        return rows, cols

    @classmethod
    def make_schedule(
        cls,
        tiling,
        core_num: int,
        mode: str = "combined",
    ) -> "LoadBalanceScheduler":
        _validate_inputs(tiling, core_num)
        if mode not in MODES:
            raise ValueError("Invalid scheduling mode")

        step = _tile_step(tiling.dtype)
        balance = mode in ("edge", "combined")
        m_axis = cls._balance_axis(tiling.m, tiling.m1, step, balance)
        n_axis = cls._balance_axis(tiling.n, tiling.n1, step, balance)
        tail = (m_axis[0] * n_axis[0]) % core_num
        if mode in ("tail", "combined"):
            m_split, n_split = cls._compute_tail_split(m_axis[2], n_axis[2], step, core_num, tail)
        else:
            m_split, n_split = 1, 1
        return cls._from_axes(
            core_num=core_num,
            m_axis=m_axis,
            n_axis=n_axis,
            m_split_num=m_split,
            n_split_num=n_split,
        )
