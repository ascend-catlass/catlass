# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Host-side M/N/K tiling for the load-balanced matmul example.

L1, L0A, L0B, and L0C capacities always come from the CATLASS DSL host query.
"""

from __future__ import annotations

from dataclasses import dataclass

# Supported input/output dtypes and their element sizes in bytes.
DATA_TYPE_SIZE = {
    "f16": 2,
    "bf16": 2,
    "f32": 4,
}

# Cube fractal alignment along M and N (16 elements for FP16, BF16, and FP32).
_TILE_MN_ALIGN = 16

_BASE_TILE_MN = 256
_BASE_TILE_AREA = _BASE_TILE_MN * _BASE_TILE_MN
_MAX_TILE_MN = 1024
_K1_CANDIDATES = (1024, 512, 256, 128, 64)
_DOUBLE_BUFFER = 2
_ACC_TYPE_SIZE = 4
_BYTES_PER_C0 = 32
_FRACTAL_SIZE = 16


def normalize_dtype(dtype: str) -> str:
    """Return the canonical key used by ``DATA_TYPE_SIZE``."""
    if not isinstance(dtype, str):
        raise TypeError("dtype must be a string")
    key = dtype.strip().lower()
    if key not in DATA_TYPE_SIZE:
        supported = ", ".join(sorted(DATA_TYPE_SIZE))
        raise ValueError(f"Unsupported dtype {dtype!r}; expected one of {supported}")
    return key


@dataclass(frozen=True)
class TilingParams:
    """Problem shape, data type, selected L1/L0 tiles, and swizzle order."""

    m: int
    n: int
    k: int
    dtype: str
    m1: int
    n1: int
    k1: int
    m0: int
    n0: int
    k0: int
    swizzle_direction: int
    swizzle_offset: int = 3

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", normalize_dtype(self.dtype))


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _round_up(value: int, align: int) -> int:
    return _ceil_div(value, align) * align


def _query_capacities(label: str, first_space: str, second_space: str) -> tuple[int, int]:
    import catlass.tla as tla

    capacities = (
        int(tla.arch.get_capacity_in_bytes(getattr(tla.AddressSpace, first_space))),
        int(tla.arch.get_capacity_in_bytes(getattr(tla.AddressSpace, second_space))),
    )
    if min(capacities) <= 0:
        raise ValueError(f"{label} capacities must be positive")
    return capacities


def _get_memory_capacities() -> tuple[int, int]:
    """Query the compile target's L1 and L0C capacities from CATLASS DSL."""
    return _query_capacities("L1 and L0C", "l1", "l0c")


def _get_l0_capacities() -> tuple[int, int]:
    """Query the compile target's L0A and L0B capacities from CATLASS DSL."""
    return _query_capacities("L0A and L0B", "l0a", "l0b")


def _fits_memory(
    m1: int,
    n1: int,
    k1: int,
    dtype_size: int,
    l1_size: int,
    l0c_size: int,
) -> bool:
    if min(m1, n1, k1) <= 0:
        return False
    l1_used = (m1 + n1) * k1 * _DOUBLE_BUFFER * dtype_size
    l0c_used = m1 * n1 * _ACC_TYPE_SIZE
    return l1_used <= l1_size and l0c_used <= l0c_size


def _k_align(dtype_size: int) -> int:
    return max(_FRACTAL_SIZE, _BYTES_PER_C0 // dtype_size)


def _max_mn_tiles(dtype_size: int, l0a_size: int, l0b_size: int) -> tuple[int, int]:
    """Derive upper bounds on M1/N1 so double-buffered L0A/L0B fit at least one K fractal."""
    k_align = _k_align(dtype_size)
    denom = _DOUBLE_BUFFER * dtype_size * k_align
    max_m1 = min(_MAX_TILE_MN, l0a_size // denom // _TILE_MN_ALIGN * _TILE_MN_ALIGN)
    max_n1 = min(_MAX_TILE_MN, l0b_size // denom // _TILE_MN_ALIGN * _TILE_MN_ALIGN)
    if min(max_m1, max_n1) <= 0:
        raise ValueError("L0A and L0B capacities are too small for a single tile")
    return max_m1, max_n1


def _get_max_k1(m1: int, n1: int, dtype: str) -> int:
    """Select the largest supported K tile that fits L1 and L0C capacities."""
    dtype_size = DATA_TYPE_SIZE[normalize_dtype(dtype)]
    l1_size, l0c_size = _get_memory_capacities()
    for candidate in _K1_CANDIDATES:
        if _fits_memory(m1, n1, candidate, dtype_size, l1_size, l0c_size):
            return candidate
    k_align = _k_align(dtype_size)
    max_k1 = l1_size // (_DOUBLE_BUFFER * dtype_size * (m1 + n1)) // k_align * k_align
    if max_k1 <= 0 or not _fits_memory(m1, n1, max_k1, dtype_size, l1_size, l0c_size):
        raise ValueError(f"Tile ({m1}, {n1}) for {dtype} does not fit L1/L0C")
    return max_k1


def _select_l0_tile(
    m1: int,
    n1: int,
    k1: int,
    dtype_size: int,
    l0a_size: int,
    l0b_size: int,
) -> tuple[int, int, int]:
    """Select the L0 tile from the L1 tile and double-buffered L0 capacities.

    K is rounded down to a complete Cube fractal and C0 storage block.
    """
    if min(m1, n1, k1) <= 0:
        raise ValueError("L1 M, N and K tiles must be positive")
    k_align = _k_align(dtype_size)
    max_k_a = l0a_size // (_DOUBLE_BUFFER * dtype_size * m1)
    max_k_b = l0b_size // (_DOUBLE_BUFFER * dtype_size * n1)
    k0 = min(max_k_a, max_k_b, k1) // k_align * k_align
    if k0 <= 0:
        raise ValueError(f"L1 tile ({m1}, {n1}) does not fit double-buffered L0A/L0B")
    return m1, n1, k0


def _balance_axis(
    primary: int,
    secondary: int,
    tile_primary: int,
    tile_secondary: int,
    core_num: int,
) -> tuple[int, int]:
    """Shrink ``tile_primary`` while keeping total blocks in the same core wave."""
    align = _TILE_MN_ALIGN
    max_blocks = _round_up(_ceil_div(primary, tile_primary) * _ceil_div(secondary, tile_secondary), core_num)
    while (
        tile_primary > align
        and _ceil_div(primary, tile_primary - align) * _ceil_div(secondary, tile_secondary) <= max_blocks
    ):
        tile_primary -= align
    if primary < tile_primary:
        tile_primary = _round_up(primary, align)
    if secondary < tile_secondary:
        tile_secondary = _round_up(secondary, align)
    return tile_primary, tile_secondary


def _balance_tile_pair(
    primary: int,
    secondary: int,
    tile_primary: int,
    tile_secondary: int,
    core_num: int,
) -> tuple[int, int]:
    """Balance the primary axis first, then the secondary axis if cores remain idle."""
    tile_primary, tile_secondary = _balance_axis(primary, secondary, tile_primary, tile_secondary, core_num)
    if _ceil_div(primary, tile_primary) * _ceil_div(secondary, tile_secondary) < core_num:
        tile_secondary, tile_primary = _balance_axis(secondary, primary, tile_secondary, tile_primary, core_num)
    return tile_primary, tile_secondary


def _initial_small_axis_tiles(small_dim: int, max_large: int) -> tuple[int, int]:
    """Seed a rectangular tile when one output dimension fits in one base tile."""
    align = _TILE_MN_ALIGN
    small_tile = _round_up(small_dim, align)
    large_tile = min(_BASE_TILE_AREA // small_tile // align * align, max_large)
    return large_tile, small_tile


def _rebalance_aspect(
    short_dim: int,
    long_dim: int,
    tile_short: int,
    tile_long: int,
    max_long: int,
    core_num: int,
) -> tuple[int, int]:
    """Halve an overly wide tile along the shorter axis without adding core waves."""
    while tile_short > 2 * tile_long and short_dim < long_dim:
        blocks = _ceil_div(short_dim, tile_short) * _ceil_div(long_dim, tile_long)
        next_short = _round_up(tile_short // 2, _TILE_MN_ALIGN)
        next_long = tile_long * 2
        if next_long > max_long:
            break
        next_blocks = _ceil_div(short_dim, next_short) * _ceil_div(long_dim, next_long)
        if blocks <= next_blocks <= _round_up(blocks, core_num):
            tile_short, tile_long = next_short, next_long
        else:
            break
    return tile_short, tile_long


def _select_mn_tile(m: int, n: int, max_m1: int, max_n1: int, core_num: int) -> tuple[int, int]:
    """Choose balanced L1 M/N tile extents within the hardware tile limits."""
    base_m = min(_BASE_TILE_MN, max_m1)
    base_n = min(_BASE_TILE_MN, max_n1)
    if n <= base_n:
        m1, n1 = _initial_small_axis_tiles(n, max_m1)
        m1, n1 = _balance_tile_pair(m, n, m1, n1, core_num)
    elif m <= base_m:
        n1, m1 = _initial_small_axis_tiles(m, max_n1)
        n1, m1 = _balance_tile_pair(n, m, n1, m1, core_num)
    elif m > n:
        n1, m1 = _balance_tile_pair(n, m, base_n, base_m, core_num)
    else:
        m1, n1 = _balance_tile_pair(m, n, base_m, base_n, core_num)

    m1, n1 = _rebalance_aspect(m, n, m1, n1, max_n1, core_num)
    n1, m1 = _rebalance_aspect(n, m, n1, m1, max_m1, core_num)
    n1, m1 = _balance_axis(n, m, n1, m1, core_num)
    m1, n1 = _balance_axis(m, n, m1, n1, core_num)
    return m1, n1


def do_tiling(
    m: int,
    n: int,
    k: int,
    dtype: str = "f16",
    *,
    core_num: int,
) -> TilingParams:
    """Determine L1/L0 tiles and swizzle order from shape, dtype, and core count.

    L1, L0A, L0B, and L0C capacities are queried from CATLASS DSL.
    """
    m, n, k = int(m), int(n), int(k)
    if min(m, n, k) <= 0:
        raise ValueError("M, N and K must be positive")
    if core_num <= 0:
        raise ValueError("Core count must be positive")
    dtype = normalize_dtype(dtype)
    dtype_size = DATA_TYPE_SIZE[dtype]
    l0a_size, l0b_size = _get_l0_capacities()
    max_m1, max_n1 = _max_mn_tiles(dtype_size, l0a_size, l0b_size)

    m1, n1 = _select_mn_tile(m, n, max_m1, max_n1, core_num)
    k1 = _get_max_k1(m1, n1, dtype)
    m0, n0, k0 = _select_l0_tile(m1, n1, k1, dtype_size, l0a_size, l0b_size)
    return TilingParams(
        m=m,
        n=n,
        k=k,
        dtype=dtype,
        m1=m1,
        n1=n1,
        k1=k1,
        m0=m0,
        n0=n0,
        k0=k0,
        swizzle_direction=0 if m > n else 1,
    )


__all__ = [
    "DATA_TYPE_SIZE",
    "TilingParams",
    "do_tiling",
    "normalize_dtype",
]
