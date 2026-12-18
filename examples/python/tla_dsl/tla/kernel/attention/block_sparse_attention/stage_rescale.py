# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Group accumulation, normalization, and exact-length output writes."""

# Keep explicit branches/scopes interpreted by the DSL frontend.
# ruff: noqa: PLR1730
from __future__ import annotations

from catlass import tla

from .bsa_common import EXPONENT_FLOOR, Q_ROWS_PER_AIV, mutex_event, mutex_handoff
from .stage_memory import transpose_output_128x64_half

D = 128
LN2 = 0.6931471805599453
LSE_NEG_INF = float("-inf")


@tla.jit
def init_group_max(group_max: tla.Tensor, anchor: tla.Constexpr[float] = EXPONENT_FLOOR) -> None:
    """Initialize a per-query FP32 exponent maximum for one group."""
    with tla.vec.func(mode="simd"):
        full = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        for half in tla.range(2):
            view = tla.tile_view(group_max, tla.make_shape(Q_ROWS_PER_AIV), tla.make_coord(half))
            view.store(tla.full(anchor, dtype=tla.Float32), mask=full)


@tla.jit
def merge_group_dq_q64(
    pv_dq: tla.Tensor,
    acc_dq: tla.Tensor,
    group_k: tla.Tensor,
    global_k: tla.Tensor,
    global_sum: tla.Tensor,
    first_group: tla.Constexpr[bool],
) -> None:
    """Merge one D128×Q64 numerator and the seeded D=128 denominator row."""
    with tla.vec.func(mode="simd"):
        full = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        gk = group_k.load()
        denom = tla.tile_view(pv_dq, tla.make_shape(1, Q_ROWS_PER_AIV), tla.make_coord(D, 0)).load()
        new_k = gk
        new_sum = denom
        old_factor = tla.full(0.0, dtype=tla.Float32)
        tile_factor = tla.full(1.0, dtype=tla.Float32)
        if not first_group:
            old_k = global_k.load()
            old_sum = global_sum.load()
            new_k = tla.max(old_k, gk, mask=full)
            old_factor = tla.exp(tla.mul(tla.sub(old_k, new_k, mask=full), LN2, mask=full), mask=full)
            tile_factor = tla.exp(tla.mul(tla.sub(gk, new_k, mask=full), LN2, mask=full), mask=full)
            new_sum = tla.add(
                tla.mul(old_sum, old_factor, mask=full),
                tla.mul(denom, tile_factor, mask=full),
                mask=full,
            )
        global_k.store(new_k, mask=full)
        global_sum.store(new_sum, mask=full)
        for dimension_base in tla.range(D // 4):
            for dimension_part in tla.range_constexpr(4):
                dimension = dimension_base * 4 + dimension_part
                pv_view = tla.tile_view(pv_dq, tla.make_shape(1, Q_ROWS_PER_AIV), tla.make_coord(dimension, 0))
                acc_view = tla.tile_view(acc_dq, tla.make_shape(1, Q_ROWS_PER_AIV), tla.make_coord(dimension, 0))
                if first_group:
                    acc_view.store(pv_view.load(), mask=full)
                else:
                    acc_view.store(
                        tla.add(
                            tla.mul(acc_view.load(), old_factor, mask=full),
                            tla.mul(pv_view.load(), tile_factor, mask=full),
                            mask=full,
                        ),
                        mask=full,
                    )


@tla.jit
def finish_group_dq_q64(
    acc_dq: tla.Tensor,
    out_dq: tla.Tensor,
    out_qd: tla.Tensor,
    global_sum: tla.Tensor,
    ub_lse: tla.Tensor,
    out: tla.Tensor,
    lse: tla.Tensor,
    batch: tla.Int32,
    head: tla.Int32,
    q_start: tla.Int32,
    q_rows: tla.Int32,
    aiv_id: tla.Int32,
    cfg,
    vector_order,
    epilogue_scratch,
    exact_lse_m,
    exact_lse_s,
) -> None:
    """Write this AIV's q64 slice; zero active rows cause no GM access."""
    local_rows = q_rows - aiv_id * Q_ROWS_PER_AIV
    if local_rows > Q_ROWS_PER_AIV:
        local_rows = Q_ROWS_PER_AIV
    if local_rows > 0:
        # The preceding merge VF reads PV; the normalization VF now reuses
        # its physical bytes as out_dq. Join Vector before launching writes.
        mutex_handoff(vector_order, tla.pipes.VECTOR, tla.pipes.SCALAR)
        epilogue_scratch.lock(pipe=tla.pipes.VECTOR)
        if tla.const_expr(cfg.output_dtype == "fp16"):
            out_dtype = tla.Float16
        else:
            out_dtype = tla.BFloat16
        cast_zero = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO,
            sat_mode=tla.params.SatMode.SAT,
            round_mode=tla.params.RoundMode.CAST_ROUND,
        )
        pack_half = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
        with tla.vec.func(mode="simd"):
            full_f = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            full_h = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float16)
            sums = global_sum.load()
            safe = tla.max(sums, tla.full(1.0e-38, dtype=tla.Float32), mask=full_f)
            valid = tla.cmp(sums, tla.full(0.0, dtype=tla.Float32), "gt")
            inverse = tla.div(tla.full(1.0, dtype=tla.Float32), safe, mask=full_f)
            for dimension_base in tla.range(D // 4):
                for dimension_part in tla.range_constexpr(4):
                    dimension = dimension_base * 4 + dimension_part
                    src = tla.tile_view(acc_dq, tla.make_shape(1, Q_ROWS_PER_AIV), tla.make_coord(dimension, 0))
                    out_value = tla.mul(src.load(), inverse, mask=full_f)
                    out_value = tla.where(valid, out_value, tla.full(0.0, dtype=tla.Float32))
                    half = out_value.to(out_dtype, cast_zero, mask=full_f)
                    dst = tla.tile_view(out_dq, tla.make_shape(1, Q_ROWS_PER_AIV), tla.make_coord(dimension, 0))
                    dst.store(half, params=pack_half, mask=full_h)
            if tla.const_expr(cfg.lse_enabled):
                exact_sum = exact_lse_s.load()
                exact_safe = tla.max(exact_sum, tla.full(1.0e-38, dtype=tla.Float32), mask=full_f)
                exact_valid = tla.cmp(exact_sum, tla.full(0.0, dtype=tla.Float32), "gt")
                lse_value = tla.add(exact_lse_m.load(), tla.log(exact_safe, mask=full_f), mask=full_f)
                lse_value = tla.where(exact_valid, lse_value, tla.full(float("-inf"), dtype=tla.Float32))
                ub_lse.store(lse_value, mask=full_f)
        # The SIMD normalization writes out_dq in VECTOR.  The transpose
        # below also uses VECTOR instructions but is issued by Scalar code;
        # wait for the producer without draining unrelated MTE/FIX pipes.
        mutex_handoff(vector_order, tla.pipes.VECTOR, tla.pipes.SCALAR)
        transpose_output_128x64_half(
            tla.recast_ptr(out_dq.ptr, dtype=tla.Float16),
            tla.recast_ptr(out_qd.ptr, dtype=tla.Float16),
        )
        epilogue_scratch.unlock(pipe=tla.pipes.VECTOR)
        gm_out = tla.make_tensor(
            out.ptr
            + (
                (
                    (batch * cfg.nq + head).to(tla.Int64) * tla.Int64(cfg.sq)
                    + q_start.to(tla.Int64)
                    + aiv_id.to(tla.Int64) * tla.Int64(Q_ROWS_PER_AIV)
                )
                * tla.Int64(D)
            ),
            tla.make_layout(
                tla.make_shape(local_rows, D),
                tla.make_stride(D, 1),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        epilogue_scratch.lock(pipe=tla.pipes.MTE3)
        tla.copy(
            gm_out,
            tla.get_tile(out_qd, tla.make_coord(0, 0), tla.make_shape(local_rows, D)),
        )
        if tla.const_expr(cfg.lse_enabled):
            gm_lse = tla.make_tensor(
                lse.ptr
                + (batch * cfg.nq + head).to(tla.Int64) * tla.Int64(cfg.sq)
                + q_start.to(tla.Int64)
                + aiv_id.to(tla.Int64) * tla.Int64(Q_ROWS_PER_AIV),
                tla.make_layout(
                    tla.make_shape(local_rows),
                    tla.make_stride(1),
                    layoutTag=tla.arch.RowMajor,
                ),
            )
            ub_lse_slice = tla.make_tensor(
                ub_lse.ptr,
                tla.make_layout(tla.make_shape(local_rows), tla.make_stride(1)),
            )
            tla.copy(gm_lse, ub_lse_slice)
        epilogue_scratch.unlock(pipe=tla.pipes.MTE3)
        # The subsequent VECTOR notification returns the PV buffer to FIX.
        mutex_event(epilogue_scratch, tla.pipes.VECTOR)


@tla.jit
def _write_empty_tile(
    ub_out,
    ub_lse,
    out,
    lse,
    batch,
    head,
    q_start,
    q_rows,
    cfg,
    epilogue_scratch,
):
    """Write zero output and -inf LSE through UB→GM DMA, including tail rows."""
    if tla.const_expr(cfg.output_dtype == "fp16"):
        output_type = tla.Float16
    else:
        output_type = tla.BFloat16
    epilogue_scratch.lock(pipe=tla.pipes.VECTOR)
    with tla.vec.func(mode="simd"):
        all_b16 = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float16)
        for empty_idx in tla.range(q_rows):
            o_view = tla.tile_view(ub_out, tla.make_shape(1, D), tla.make_coord(empty_idx, 0))
            o_view.store(tla.full(0, dtype=output_type), mask=all_b16)
            if tla.const_expr(cfg.lse_enabled):
                lse_view = tla.tile_view(ub_lse, tla.make_shape(1), tla.make_coord(empty_idx))
                lse_view.store(
                    tla.full(LSE_NEG_INF, dtype=tla.Float32),
                    tla.params.UnalignStoreParams(),
                )
    epilogue_scratch.unlock(pipe=tla.pipes.VECTOR)
    gm_o = tla.make_tensor(
        out.ptr + (((batch * cfg.nq + head).to(tla.Int64) * tla.Int64(cfg.sq) + q_start.to(tla.Int64)) * tla.Int64(D)),
        tla.make_layout(
            tla.make_shape(q_rows, D),
            tla.make_stride(D, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    epilogue_scratch.lock(pipe=tla.pipes.MTE3)
    tla.copy(gm_o, tla.get_tile(ub_out, tla.make_coord(0, 0), tla.make_shape(q_rows, D)))
    if tla.const_expr(cfg.lse_enabled):
        gm_lse = tla.make_tensor(
            lse.ptr + (batch * cfg.nq + head).to(tla.Int64) * tla.Int64(cfg.sq) + q_start.to(tla.Int64),
            tla.make_layout(tla.make_shape(q_rows), tla.make_stride(1), layoutTag=tla.arch.RowMajor),
        )
        ub_lse_slice_empty = tla.make_tensor(ub_lse.ptr, tla.make_layout(tla.make_shape(q_rows), tla.make_stride(1)))
        tla.copy(gm_lse, ub_lse_slice_empty)
    epilogue_scratch.unlock(pipe=tla.pipes.MTE3)
