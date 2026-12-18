# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""MXFP8 P quantization and scale generation for each AIV's Q64 rows."""

from __future__ import annotations

from catlass import tla

from .bsa_common import EXPONENT_FLOOR, Q_ROWS_PER_AIV

KEYS = 32
QUERIES = 128
HALF_INV_LN2 = 1.4423828125
HALF_LN2 = 0.693359375
P_SNAP_OFFSET = 7.8046875


@tla.jit
def _prefix_splat_f16(value):
    # The prefix row counts are exactly representable in FP16.
    return tla.full(value.to(tla.Float16), dtype=tla.Float16)


@tla.jit
def _merge_exact_lse(snap_half, sum_even, sum_odd, old_m, old_s):
    half_mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float16)
    snap_even = snap_half.to(
        tla.Float32,
        tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO),
        mask=half_mask,
    )
    snap_odd = snap_half.to(
        tla.Float32,
        tla.params.CastParams(reg_slot=tla.params.RegSlot.ONE),
        mask=half_mask,
    )
    lo_m, hi_m = tla.interleave(snap_even, snap_odd)
    lo_s, hi_s = tla.interleave(sum_even, sum_odd)
    zero = tla.full(0.0, dtype=tla.Float32)
    negative_infinity = tla.full(float("-inf"), dtype=tla.Float32)
    lo_m = tla.where(tla.cmp(lo_s, zero, "gt"), lo_m, negative_infinity)
    hi_m = tla.where(tla.cmp(hi_s, zero, "gt"), hi_m, negative_infinity)
    new_m = tla.max(tla.max(old_m, lo_m), hi_m)
    safe_m = tla.where(tla.cmp(new_m, negative_infinity, "gt"), new_m, zero)
    new_s = tla.add(
        tla.add(
            tla.mul(old_s, tla.exp(tla.sub(old_m, safe_m))),
            tla.mul(lo_s, tla.exp(tla.sub(lo_m, safe_m))),
        ),
        tla.mul(hi_s, tla.exp(tla.sub(hi_m, safe_m))),
    )
    return new_m, new_s


@tla.jit
def make_pscale_batch_q64(kg_ptr, group_max: tla.Tensor, ps_ptr, count: tla.Int32, start_slot: tla.Int32) -> None:
    even_cast = tla.params.CastParams(
        reg_slot=tla.params.RegSlot.ZERO,
        sat_mode=tla.params.SatMode.SAT,
        round_mode=tla.params.RoundMode.CAST_ROUND,
    )
    odd_cast = tla.params.CastParams(
        reg_slot=tla.params.RegSlot.ONE,
        sat_mode=tla.params.SatMode.SAT,
        round_mode=tla.params.RoundMode.CAST_ROUND,
    )
    kg_all = tla.make_tensor(kg_ptr, tla.make_layout(tla.make_shape(4096), tla.make_stride(1)))
    ps_all = tla.make_tensor(ps_ptr, tla.make_layout(tla.make_shape(4096), tla.make_stride(1)))
    ps_second = tla.make_tensor(ps_ptr + 32, tla.make_layout(tla.make_shape(4096), tla.make_stride(1)))
    ps_high01 = tla.make_tensor(ps_ptr + -448, tla.make_layout(tla.make_shape(4096), tla.make_stride(1)))
    ps_high23 = tla.make_tensor(ps_ptr + -416, tla.make_layout(tla.make_shape(4096), tla.make_stride(1)))
    with tla.vec.func(mode="simd"):
        all_half = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float16)
        all_byte = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.UInt8)
        all_f32 = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        half_even = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO,
            sat_mode=tla.params.SatMode.NOSAT,
            round_mode=tla.params.RoundMode.CAST_ROUND,
        )
        low = tla.tile_view(group_max, tla.make_shape(Q_ROWS_PER_AIV), tla.make_coord(0))
        high = tla.tile_view(group_max, tla.make_shape(Q_ROWS_PER_AIV), tla.make_coord(1))
        merged = tla.max(low.load(), high.load(), mask=all_f32)
        low.store(merged, mask=all_f32)
        merged_even = merged.to(tla.Float16, half_even, mask=all_f32)
        gmax, _ = tla.deinterleave(merged_even, merged_even)
        base = tla.sub(gmax, tla.full(119.0, dtype=tla.Float16), mask=all_half)
        for local in tla.range(count):
            slot = (start_slot + local) % 8
            kg0 = tla.tile_view(kg_all, tla.make_shape(128), tla.make_coord(slot * 4)).load()
            kg1 = tla.tile_view(kg_all, tla.make_shape(128), tla.make_coord(slot * 4 + 1)).load()
            kg2 = tla.tile_view(kg_all, tla.make_shape(128), tla.make_coord(slot * 4 + 2)).load()
            kg3 = tla.tile_view(kg_all, tla.make_shape(128), tla.make_coord(slot * 4 + 3)).load()
            second_half = tla.tile_view(ps_second, tla.make_shape(256), tla.make_coord(local * 2))
            high01 = tla.tile_view(ps_high01, tla.make_shape(256), tla.make_coord(local * 2))
            high23 = tla.tile_view(ps_high23, tla.make_shape(256), tla.make_coord(local * 2))
            c0 = tla.sub(kg0, base, mask=all_half).to(tla.UInt8, even_cast, mask=all_half)
            c1 = tla.sub(kg1, base, mask=all_half).to(tla.UInt8, odd_cast, mask=all_half)
            c2 = tla.sub(kg2, base, mask=all_half).to(tla.UInt8, even_cast, mask=all_half)
            c3 = tla.sub(kg3, base, mask=all_half).to(tla.UInt8, odd_cast, mask=all_half)
            paired01 = tla.bitwise_or(c0, c1, mask=all_byte)
            paired23 = tla.bitwise_or(c2, c3, mask=all_byte)
            low_byte, _ = tla.update_mask(128, dtype=tla.UInt8)
            high_byte = tla.bitwise_not(low_byte)
            first_half = tla.tile_view(ps_all, tla.make_shape(256), tla.make_coord(local * 2))
            first_half.store(
                paired01,
                params=tla.params.BlockStoreParams(block_stride=4),
                mask=low_byte,
            )
            high01.store(
                paired01,
                params=tla.params.BlockStoreParams(block_stride=4),
                mask=high_byte,
            )
            second_half.store(
                paired23,
                params=tla.params.BlockStoreParams(block_stride=4),
                mask=low_byte,
            )
            high23.store(
                paired23,
                params=tla.params.BlockStoreParams(block_stride=4),
                mask=high_byte,
            )


@tla.jit
def _packet_max(ub_scores, row, mask):
    """Find the maximum score for each query across four key rows."""
    v0 = tla.tile_view(ub_scores, tla.make_shape(1, QUERIES), tla.make_coord(row, 0)).load()
    v1 = tla.tile_view(ub_scores, tla.make_shape(1, QUERIES), tla.make_coord(row + 1, 0)).load()
    v2 = tla.tile_view(ub_scores, tla.make_shape(1, QUERIES), tla.make_coord(row + 2, 0)).load()
    v3 = tla.tile_view(ub_scores, tla.make_shape(1, QUERIES), tla.make_coord(row + 3, 0)).load()
    pair01 = tla.max(v0, v1, mask=mask)
    pair23 = tla.max(v2, v3, mask=mask)
    return tla.max(pair01, pair23, mask=mask)


@tla.jit
def _update_group_scale(ub_ring_kg, group, remaining_h, max_h, tile_max_h, mask):
    """Store the group exponent and return the offset for quantization and the updated tile maximum."""
    visible_h = tla.cmp(remaining_h, tla.full(0.0, dtype=tla.Float16), "gt")
    max_h = tla.where(visible_h, max_h, tla.full(0.0, dtype=tla.Float16))
    kg_scaled_h = tla.mul(max_h, HALF_INV_LN2, mask=mask)
    kg_half = kg_scaled_h.to(
        tla.Float16,
        tla.params.CastParams(round_mode=tla.params.RoundMode.CAST_FLOOR),
        mask=mask,
    )
    snap_natural_h = tla.mul(tla.sub(kg_half, P_SNAP_OFFSET, mask=mask), HALF_LN2, mask=mask)
    kg_masked_h = tla.where(visible_h, kg_half, tla.full(EXPONENT_FLOOR, dtype=tla.Float16))
    tile_max_h = tla.max(tile_max_h, kg_masked_h, mask=mask)
    tla.tile_view(ub_ring_kg, tla.make_shape(1, QUERIES), tla.make_coord(group, 0)).store(kg_masked_h, mask=mask)
    return snap_natural_h, tile_max_h


@tla.jit
def _fp8_byte(value, slot, mask):
    return value.to(
        tla.Float8E4M3FN,
        tla.params.CastParams(
            reg_slot=slot,
            sat_mode=tla.params.SatMode.SAT,
            round_mode=tla.params.RoundMode.CAST_RINT,
        ),
        mask=mask,
    ).bitcast(tla.Int8)


@tla.jit
def _pack_fp8x4(v0, v1, v2, v3, all_f, all_b):
    """Pack four FP8 values into the four byte slots of each lane."""
    b0 = _fp8_byte(v0, tla.params.RegSlot.ZERO, all_f)
    b1 = _fp8_byte(v1, tla.params.RegSlot.ONE, all_f)
    b2 = _fp8_byte(v2, tla.params.RegSlot.TWO, all_f)
    b3 = _fp8_byte(v3, tla.params.RegSlot.THREE, all_f)
    packed = tla.bitwise_or(b0, b1, mask=all_b)
    packed = tla.bitwise_or(packed, b2, mask=all_b)
    return tla.bitwise_or(packed, b3, mask=all_b)


@tla.jit
def _quantize_packet(
    ub_scores,
    row,
    snap_natural_h,
    gather_index,
    phys_bytes,
    phys_high_bytes,
    masks,
    sum_even,
    sum_odd,
    track_lse: tla.Constexpr[bool],
):
    """Quantize four score rows and update the optional LSE sums before rounding."""
    all_h, all_f, all_b, low_b, high_b = masks
    s0 = tla.tile_view(ub_scores, tla.make_shape(1, QUERIES), tla.make_coord(row + 0, 0)).load()
    e0 = tla.arch.sub_exp(s0, snap_natural_h, reg_slot=tla.params.RegSlot.ZERO, mask=all_h)
    o0 = tla.arch.sub_exp(s0, snap_natural_h, reg_slot=tla.params.RegSlot.ONE, mask=all_h)
    s1 = tla.tile_view(ub_scores, tla.make_shape(1, QUERIES), tla.make_coord(row + 1, 0)).load()
    e1 = tla.arch.sub_exp(s1, snap_natural_h, reg_slot=tla.params.RegSlot.ZERO, mask=all_h)
    o1 = tla.arch.sub_exp(s1, snap_natural_h, reg_slot=tla.params.RegSlot.ONE, mask=all_h)
    s2 = tla.tile_view(ub_scores, tla.make_shape(1, QUERIES), tla.make_coord(row + 2, 0)).load()
    e2 = tla.arch.sub_exp(s2, snap_natural_h, reg_slot=tla.params.RegSlot.ZERO, mask=all_h)
    o2 = tla.arch.sub_exp(s2, snap_natural_h, reg_slot=tla.params.RegSlot.ONE, mask=all_h)
    s3 = tla.tile_view(ub_scores, tla.make_shape(1, QUERIES), tla.make_coord(row + 3, 0)).load()
    e3 = tla.arch.sub_exp(s3, snap_natural_h, reg_slot=tla.params.RegSlot.ZERO, mask=all_h)
    o3 = tla.arch.sub_exp(s3, snap_natural_h, reg_slot=tla.params.RegSlot.ONE, mask=all_h)
    if tla.const_expr(track_lse):
        sum_even = tla.add(sum_even, tla.add(tla.add(e0, e1), tla.add(e2, e3)))
        sum_odd = tla.add(sum_odd, tla.add(tla.add(o0, o1), tla.add(o2, o3)))
    epack = _pack_fp8x4(e0, e1, e2, e3, all_f, all_b)
    opack = _pack_fp8x4(o0, o1, o2, o3, all_f, all_b)
    qlo, qhi = tla.interleave(epack, opack)
    zlo = tla.gather(qlo, gather_index)
    zhi = tla.gather(qhi, gather_index)
    slab = row // 4
    tla.tile_view(phys_bytes, tla.make_shape(128), tla.make_coord(slab)).store(zlo, mask=low_b)
    tla.tile_view(phys_high_bytes, tla.make_shape(128), tla.make_coord(64 + slab)).store(zlo, mask=high_b)
    tla.tile_view(phys_bytes, tla.make_shape(128), tla.make_coord(32 + slab)).store(zhi, mask=low_b)
    tla.tile_view(phys_high_bytes, tla.make_shape(128), tla.make_coord(96 + slab)).store(zhi, mask=high_b)
    return sum_even, sum_odd


@tla.jit
def quantize_prepad_stateful_dynamicmax_fakeq_q64(
    ub_scores: tla.Tensor,
    ub_ring_kg: tla.Tensor,
    group_max: tla.Tensor,
    ub_phys: tla.Tensor,
    ub_index: tla.Tensor,
    valid_rows0: tla.Int32,
    valid_rows1: tla.Int32,
    lse_m: tla.Tensor,
    lse_s: tla.Tensor,
    track_lse: tla.Constexpr[bool] = False,
) -> None:
    even_cast = tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO)
    odd_cast = tla.params.CastParams(reg_slot=tla.params.RegSlot.ONE)
    phys_byte_ptr = tla.recast_ptr(ub_phys.ptr, dtype=tla.Int8)
    phys_bytes = tla.make_tensor(phys_byte_ptr, tla.make_layout(tla.make_shape(16384), tla.make_stride(1)))
    phys_high_bytes = tla.make_tensor(phys_byte_ptr + -128, tla.make_layout(tla.make_shape(16384), tla.make_stride(1)))
    # One pipeline handles every pair of independent prefixes. Partition
    # padding into one-sided and two-sided intervals, then bound arithmetic
    # by the longer prefix. The final group includes a possible full tail32.
    short_rows = valid_rows0
    long_rows = valid_rows1
    if valid_rows0 > valid_rows1:
        short_rows = valid_rows1
        long_rows = valid_rows0
    full_groups = tla.Int32(0)
    if long_rows > 0:
        full_groups = (long_rows - 1) // KEYS
    packet_count = (long_rows - full_groups * KEYS + 3) // 4
    with tla.vec.func(mode="simd"):
        pad_mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float16)
        pad_value = tla.full(-65504.0, dtype=tla.Float16)
        low_h, _ = tla.update_mask(64, dtype=tla.Float16)
        prefix0_h = _prefix_splat_f16(valid_rows0)
        prefix1_h = _prefix_splat_f16(valid_rows1)
        remaining_h = tla.where(low_h, prefix0_h, prefix1_h)
        one_sided_pad = tla.cmp(remaining_h, _prefix_splat_f16(long_rows), "lt")
        for pad_one_row in tla.range(short_rows, long_rows):
            tla.tile_view(ub_scores, tla.make_shape(1, 128), tla.make_coord(pad_one_row, 0)).store(
                pad_value, mask=one_sided_pad
            )
        for pad_both_row in tla.range(long_rows, 128):
            tla.tile_view(ub_scores, tla.make_shape(1, 128), tla.make_coord(pad_both_row, 0)).store(
                pad_value, mask=pad_mask
            )
        all_h = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float16)
        all_f = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        all_b = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int8)
        low_b, _ = tla.update_mask(128, dtype=tla.Int8)
        high_b = tla.bitwise_not(low_b)
        packet_masks = (all_h, all_f, all_b, low_b, high_b)
        gather_index = ub_index.load()
        exact_m = tla.full(0.0, dtype=tla.Float32)
        exact_s = tla.full(0.0, dtype=tla.Float32)
        if tla.const_expr(track_lse):
            exact_m = lse_m.load()
            exact_s = lse_s.load()
        sum_even = tla.full(0.0, dtype=tla.Float32)
        sum_odd = tla.full(0.0, dtype=tla.Float32)
        tile_max_h = tla.full(EXPONENT_FLOOR, dtype=tla.Float16)
        max_h = tla.full(-65504.0, dtype=tla.Float16)
        for chunk_max in tla.range(8):
            row_base = chunk_max * 4
            chunk_max_h = _packet_max(ub_scores, row_base, all_h)
            max_h = tla.max(max_h, chunk_max_h, mask=all_h)
        for group in tla.range(full_groups):
            snap_natural_h, tile_max_h = _update_group_scale(ub_ring_kg, group, remaining_h, max_h, tile_max_h, all_h)
            next_max_h = tla.full(-65504.0, dtype=tla.Float16)
            sum_even = tla.full(0.0, dtype=tla.Float32)
            sum_odd = tla.full(0.0, dtype=tla.Float32)
            for packet in tla.range(8):
                row = group * KEYS + packet * 4
                next_row = (group + 1) * KEYS + packet * 4
                next_packet_max = _packet_max(ub_scores, next_row, all_h)
                next_max_h = tla.max(next_max_h, next_packet_max, mask=all_h)
                sum_even, sum_odd = _quantize_packet(
                    ub_scores,
                    row,
                    snap_natural_h,
                    gather_index,
                    phys_bytes,
                    phys_high_bytes,
                    packet_masks,
                    sum_even,
                    sum_odd,
                    track_lse,
                )
            if tla.const_expr(track_lse):
                exact_m, exact_s = _merge_exact_lse(snap_natural_h, sum_even, sum_odd, exact_m, exact_s)
            max_h = next_max_h
            remaining_h = tla.sub(remaining_h, tla.full(float(KEYS), dtype=tla.Float16))
        snap_natural_h_tail, tile_max_h = _update_group_scale(
            ub_ring_kg, full_groups, remaining_h, max_h, tile_max_h, all_h
        )
        sum_even = tla.full(0.0, dtype=tla.Float32)
        sum_odd = tla.full(0.0, dtype=tla.Float32)
        for packet_tail in tla.range(packet_count):
            row_tail = full_groups * KEYS + packet_tail * 4
            sum_even, sum_odd = _quantize_packet(
                ub_scores,
                row_tail,
                snap_natural_h_tail,
                gather_index,
                phys_bytes,
                phys_high_bytes,
                packet_masks,
                sum_even,
                sum_odd,
                track_lse,
            )
        if tla.const_expr(track_lse):
            exact_m, exact_s = _merge_exact_lse(snap_natural_h_tail, sum_even, sum_odd, exact_m, exact_s)
        zeros = tla.full(0, dtype=tla.Int8)
        for empty_group in tla.range(full_groups + 1, 4):
            tla.tile_view(ub_ring_kg, tla.make_shape(1, 128), tla.make_coord(empty_group, 0)).store(
                tla.full(EXPONENT_FLOOR, dtype=tla.Float16), mask=all_h
            )
        # Each byte vector covers two adjacent 128-byte slabs. A masked final
        # vector handles any remainder independently of the two prefix values.
        for zero_slab in tla.range(full_groups * (KEYS // 4) + packet_count, 32, 2):
            zero_tail, _ = tla.update_mask((32 - zero_slab) * 128, dtype=tla.Int8)
            tla.tile_view(phys_bytes, tla.make_shape(128), tla.make_coord(zero_slab)).store(zeros, mask=zero_tail)
            tla.tile_view(phys_bytes, tla.make_shape(128), tla.make_coord(32 + zero_slab)).store(zeros, mask=zero_tail)
            tla.tile_view(phys_bytes, tla.make_shape(128), tla.make_coord(64 + zero_slab)).store(zeros, mask=zero_tail)
            tla.tile_view(phys_bytes, tla.make_shape(128), tla.make_coord(96 + zero_slab)).store(zeros, mask=zero_tail)
        if tla.const_expr(track_lse):
            lse_m.store(exact_m, mask=all_f)
            lse_s.store(exact_s, mask=all_f)
        max_even = tile_max_h.to(tla.Float32, even_cast, mask=all_h)
        max_odd = tile_max_h.to(tla.Float32, odd_cast, mask=all_h)
        max_lo, max_hi = tla.interleave(max_even, max_odd)
        g_lo = tla.tile_view(group_max, tla.make_shape(Q_ROWS_PER_AIV), tla.make_coord(0))
        g_hi = tla.tile_view(group_max, tla.make_shape(Q_ROWS_PER_AIV), tla.make_coord(1))
        g_lo.store(tla.max(g_lo.load(), max_lo, mask=all_f), mask=all_f)
        g_hi.store(tla.max(g_hi.load(), max_hi, mask=all_f), mask=all_f)
