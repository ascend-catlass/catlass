# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""SIMD online softmax and output correction with fixed 128-column scratch."""

import catlass.tla as tla

from .modifiers import (
    MIN_NORMAL_F32,
    apply_score_mod_and_mask_mod,
    query_coordinates,
    scalar_callbacks,
    score_row,
    vector_score_before_scalar_mask,
)


def _row(tensor, row):
    return tla.tile_view(tensor, tla.make_shape(1), tla.make_coord(row))


def _chunk(tensor, row, column):
    return tla.tile_view(tensor, tla.make_shape(1, 64), tla.make_coord(row, column))


def _broadcast(tensor, row):
    return _row(tensor, row).load(params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32))


def _store_probability(packed, key, prob, dtype, full, half):
    narrow = prob.to(
        dtype,
        tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO,
            sat_mode=tla.params.SatMode.SAT,
            round_mode=tla.params.RoundMode.CAST_ROUND,
        ),
        mask=full,
    )
    values, _ = tla.deinterleave(narrow, narrow)
    # Four C0 blocks of 16 halfwords; their K-row pitch is 129.
    dst = tla.make_tensor(packed.ptr + key * 16, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    dst.store(values, params=tla.params.BlockStoreParams(block_stride=129), mask=half)


@tla.jit
def _prob(scores, packed, k, scale, safe_m, dtype, full, half, raw, valid_rows=None):
    value = score_row(scores, k).load()
    if tla.const_expr(raw):
        value = value * scale
    if tla.const_expr(valid_rows is not None):
        value = tla.where(valid_rows, value, tla.full(float("-inf"), tla.Float32))
    prob = tla.exp(value - safe_m, mask=full)
    _store_probability(packed, k, prob, dtype, full, half)
    return prob


@tla.jit
def _tile_score(scores, key, coords, positions, mods, prepared, callbacks, keep_rows, fast, modify, apply_window):
    line = score_row(scores, key)
    value = line.load()
    if tla.const_expr(modify):
        if tla.const_expr(not prepared):
            value = value * mods.scale
        q, b, h = coords
        kv = positions[1] + key
        if tla.const_expr(callbacks is not None):
            mask_mod, score_mod = callbacks
            value = apply_score_mod_and_mask_mod(
                value,
                b,
                h,
                q,
                tla.full(0, tla.Int32) + kv,
                mods.seqlen_info,
                mods.aux_tensors,
                mods.aux_scalars,
                mask_mod,
                score_mod,
                True,
                True,
            )
        if tla.const_expr(apply_window):
            center = q + mods.seqlen_info.seqlen_k - mods.seqlen_info.seqlen_q
            if tla.const_expr(mods.window_left is not None):
                value = tla.where(
                    tla.cmp(center - mods.window_left, kv, "le"), value, tla.full(float("-inf"), tla.Float32)
                )
            if tla.const_expr(mods.window_right is not None):
                value = tla.where(
                    tla.cmp(center + mods.window_right, kv, "ge"), value, tla.full(float("-inf"), tla.Float32)
                )
        if tla.const_expr(not fast):
            value = tla.where(keep_rows, value, tla.full(float("-inf"), tla.Float32))
        line.store(value)
    return value


@tla.jit
def _dn_tile(
    scores,
    packed,
    maxima,
    sums,
    alpha,
    first,
    rows,
    columns,
    dtype,
    positions,
    mods,
    prepared,
    callbacks,
    apply_window,
    fast,
):
    """Each vector lane owns a query and reduces along the physical key rows."""
    with tla.vec.func(mode="simd"):
        full = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        half, _ = tla.update_mask(64, dtype=dtype)
        neg = tla.full(float("-inf"), tla.Float32)
        zero = tla.full(0.0, tla.Float32)
        modify = callbacks is not None or apply_window or (not prepared and mods.scale < MIN_NORMAL_F32)
        q, valid_q = query_coordinates(positions[0], rows, mods.seqlen_info.seqlen_q)
        base = tla.full(0, tla.Int32)
        coords = (q, base + positions[2], base + positions[3])
        args = (coords, positions, mods, prepared, callbacks, valid_q, fast, modify, apply_window)
        raw = not prepared and not modify
        if tla.const_expr(fast):
            m0 = neg
            m1 = neg
            m2 = neg
            m3 = neg
            m4 = neg
            m5 = neg
            m6 = neg
            m7 = neg
            for group_m in tla.range(0, 128, 8):
                m0 = tla.max(m0, _tile_score(scores, group_m, *args), mask=full)
                m1 = tla.max(m1, _tile_score(scores, group_m + 1, *args), mask=full)
                m2 = tla.max(m2, _tile_score(scores, group_m + 2, *args), mask=full)
                m3 = tla.max(m3, _tile_score(scores, group_m + 3, *args), mask=full)
                m4 = tla.max(m4, _tile_score(scores, group_m + 4, *args), mask=full)
                m5 = tla.max(m5, _tile_score(scores, group_m + 5, *args), mask=full)
                m6 = tla.max(m6, _tile_score(scores, group_m + 6, *args), mask=full)
                m7 = tla.max(m7, _tile_score(scores, group_m + 7, *args), mask=full)
            maximum = tla.max(tla.max(tla.max(m0, m1), tla.max(m2, m3)), tla.max(tla.max(m4, m5), tla.max(m6, m7)))
        else:
            maximum = neg
            for key_m in tla.range(columns):
                value = _tile_score(scores, key_m, *args)
                maximum = tla.max(maximum, value, mask=full)
        if tla.const_expr(raw):
            maximum = maximum * mods.scale
            if tla.const_expr(not fast):
                maximum = tla.where(valid_q, maximum, neg)
        if tla.const_expr(modify):
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        old = neg
        if tla.const_expr(not first):
            old = maxima.load()
            maximum = tla.max(maximum, old, mask=full)
        safe_m = tla.where(tla.cmp(maximum, neg, "gt"), maximum, zero)
        rescale = tla.where(tla.cmp(old, neg, "gt"), tla.exp(old - safe_m, mask=full), zero)
        maxima.store(maximum, mask=full)
        alpha.store(rescale, mask=full)
        if tla.const_expr(fast):
            s0 = zero
            s1 = zero
            s2 = zero
            s3 = zero
            s4 = zero
            s5 = zero
            s6 = zero
            s7 = zero
            for group_p in tla.range(0, 128, 8):
                s0 = s0 + _prob(scores, packed, group_p, mods.scale, safe_m, dtype, full, half, raw)
                s1 = s1 + _prob(scores, packed, group_p + 1, mods.scale, safe_m, dtype, full, half, raw)
                s2 = s2 + _prob(scores, packed, group_p + 2, mods.scale, safe_m, dtype, full, half, raw)
                s3 = s3 + _prob(scores, packed, group_p + 3, mods.scale, safe_m, dtype, full, half, raw)
                s4 = s4 + _prob(scores, packed, group_p + 4, mods.scale, safe_m, dtype, full, half, raw)
                s5 = s5 + _prob(scores, packed, group_p + 5, mods.scale, safe_m, dtype, full, half, raw)
                s6 = s6 + _prob(scores, packed, group_p + 6, mods.scale, safe_m, dtype, full, half, raw)
                s7 = s7 + _prob(scores, packed, group_p + 7, mods.scale, safe_m, dtype, full, half, raw)
            total = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))
        else:
            total = zero
            for key_p in tla.range(columns):
                total = total + _prob(
                    scores, packed, key_p, mods.scale, safe_m, dtype, full, half, raw, valid_q if raw else None
                )
            for pad_key in tla.range(columns, (columns + 15) // 16 * 16):
                _store_probability(packed, pad_key, zero, dtype, full, half)
        if tla.const_expr(not first):
            total = total + sums.load() * rescale
        sums.store(total, mask=full)


@tla.jit
def _dispatch_tile(
    scores, packed, maxima, sums, alpha, first, rows, columns, dtype, positions, mods, prepared, callbacks, apply_window
):
    args = (
        scores,
        packed,
        maxima,
        sums,
        alpha,
        first,
        rows,
        columns,
        dtype,
        positions,
        mods,
        prepared,
        callbacks,
        apply_window,
    )
    if columns == 128 and rows == 64:
        _dn_tile(*args, fast=True)
    else:
        _dn_tile(*args, fast=False)


@tla.jit
def _online_tile(
    scores, packed, maxima, sums, alpha, first, rows, columns, dtype, positions, mods, prepared, callbacks, apply_window
):
    args = (rows, columns, dtype, positions, mods, prepared, callbacks, apply_window)
    if first:
        _dispatch_tile(scores, packed, maxima, sums, alpha, True, *args)
    else:
        _dispatch_tile(scores, packed, maxima, sums, alpha, False, *args)


@tla.jit
def online_softmax_tile(
    scores, packed, maxima, sums, alpha, first, rows, columns, dtype, positions, mods, mask_mod, apply_window=False
):
    args = (scores, packed, maxima, sums, alpha, first, rows, columns, dtype, positions, mods)
    if tla.const_expr(mask_mod is None and mods.score_mod is None):
        _online_tile(*args, prepared=False, callbacks=None, apply_window=apply_window)
    elif tla.const_expr((mask_mod is None or mods.mask_uses_simd) and (mods.score_mod is None or mods.score_uses_simd)):
        _online_tile(*args, prepared=False, callbacks=(mask_mod, mods.score_mod), apply_window=apply_window)
    elif tla.const_expr(mods.score_mod is not None and mods.score_uses_simd):
        vector_score_before_scalar_mask(scores, rows, columns, positions, mods)
        scalar_callbacks(scores, rows, positions, mods, mask_mod, None, False)
        _online_tile(*args, prepared=True, callbacks=None, apply_window=apply_window)
    elif tla.const_expr(mask_mod is not None and mods.mask_uses_simd):
        scalar_callbacks(scores, rows, positions, mods, None, mods.score_mod, True)
        _online_tile(*args, prepared=True, callbacks=(mask_mod, None), apply_window=apply_window)
    else:
        scalar_callbacks(scores, rows, positions, mods, mask_mod, mods.score_mod, True)
        _online_tile(*args, prepared=True, callbacks=None, apply_window=apply_window)


def _load_pv_row(pv, row, head_mask):
    odd, even = _chunk(pv, row, 0).load(
        params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B32)
    )
    if tla.const_expr(head_mask is not None):
        # FIX writes only D columns into a 128-column row. Each deinterleaved
        # register has D/2 valid lanes; never propagate stale scratch padding.
        zero = tla.full(0.0, tla.Float32)
        odd = tla.where(head_mask, odd, zero)
        even = tla.where(head_mask, even, zero)
    return odd, even


def _pack_output_row(first, second, packed_output, row, output_dtype, full_mask, packed_mask):
    zero_slot = tla.params.CastParams(
        reg_slot=tla.params.RegSlot.ZERO,
        sat_mode=tla.params.SatMode.SAT,
        round_mode=tla.params.RoundMode.CAST_ROUND,
    )
    one_slot = tla.params.CastParams(
        reg_slot=tla.params.RegSlot.ONE,
        sat_mode=tla.params.SatMode.SAT,
        round_mode=tla.params.RoundMode.CAST_ROUND,
    )
    packed = tla.bitwise_or(
        first.to(output_dtype, zero_slot, mask=full_mask),
        second.to(output_dtype, one_slot, mask=full_mask),
        mask=packed_mask,
    )
    tla.tile_view(packed_output, tla.make_shape(1, 128), tla.make_coord(row, 0)).store(packed, mask=packed_mask)


def output_empty_row(packed_output, row, output_dtype, packed_mask):
    dst = tla.tile_view(packed_output, tla.make_shape(1, 128), tla.make_coord(row, 0))
    dst.store(tla.full(0.0, output_dtype), mask=packed_mask)


@tla.jit
def _output_update_tile_impl(
    pv,
    output,
    alpha,
    running_max,
    running_sum,
    lse,
    rows,
    packed_output,
    output_dtype,
    last,
    first,
    head_dim,
):
    """Only the final PV tile needs synchronized normalization and packing."""
    with tla.vec.func(mode="simd"):
        full_mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        head_mask = None
        if tla.const_expr(head_dim < 128):
            head_mask, _ = tla.update_mask(head_dim // 2, dtype=tla.Float32)
        if tla.const_expr(last):
            total = running_sum.load()
            zero = tla.full(0.0, tla.Float32)
            valid = tla.cmp(total, zero, "gt")
            one = tla.full(1.0, tla.Float32)
            safe = tla.where(valid, total, one)
            if tla.const_expr(lse is not None):
                lse.store(
                    tla.where(valid, running_max.load() + tla.log(safe), tla.full(float("-inf"), tla.Float32)),
                    mask=full_mask,
                )
            running_sum.store(tla.where(valid, one / safe, zero), mask=full_mask)
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
            packed_mask = tla.create_mask(pattern=tla.mask.ALL, dtype=output_dtype)
        for row in tla.range(rows):
            odd, even = _load_pv_row(pv, row, head_mask)
            if tla.const_expr(not first):
                factor = _broadcast(alpha, row)
                odd = _chunk(output, row, 0).load() * factor + odd
                even = _chunk(output, row, 1).load() * factor + even
            if tla.const_expr(last):
                # Ascending rows consume both FP32 halves before writing the aliased packed row.
                inv = _broadcast(running_sum, row)
                keep = tla.cmp(inv, zero, "gt")
                odd = tla.where(keep, odd * inv, zero)
                even = tla.where(keep, even * inv, zero)
                _pack_output_row(odd, even, packed_output, row, output_dtype, full_mask, packed_mask)
            else:
                _chunk(output, row, 0).store(odd, mask=full_mask)
                _chunk(output, row, 1).store(even, mask=full_mask)


@tla.jit
def output_update_tile(
    pv,
    output,
    alpha,
    running_max,
    running_sum,
    lse,
    rows,
    valid_idx,
    active_tiles,
    packed_output,
    output_dtype,
    head_dim,
):
    """Dispatch outside the VF so intermediate tiles only accumulate."""
    args = (pv, output, alpha, running_max, running_sum, lse, rows, packed_output, output_dtype)
    if valid_idx == active_tiles - 1:
        if valid_idx == 0:
            _output_update_tile_impl(*args, True, True, head_dim)
        else:
            _output_update_tile_impl(*args, True, False, head_dim)
    elif valid_idx == 0:
        _output_update_tile_impl(*args, False, True, head_dim)
    else:
        _output_update_tile_impl(*args, False, False, head_dim)
