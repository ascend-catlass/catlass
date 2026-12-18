# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""BNSD D128 MXFP8 attention: resident Q, paired KV, and Q64 per AIV."""

# Keep explicit branches/scopes interpreted by the DSL frontend.
# ruff: noqa: PLR1730, SIM102, SIM114, SIM117
from __future__ import annotations

from catlass import tla

from .stage_memory import (
    clear_v_pair_interval,
    copy_k_pair_gm_to_l1,
    copy_ub_to_l1_bytes,
    copy_v_pair_ndnum2,
    copy_v_scale_half_k256,
    fixpipe_qpartition_prefix,
    init_parity_pack,
    load_p_pair_half_to_l0b,
    load_v_pair_half_to_l0a_m144,
)
from .stage_softmax import (
    make_pscale_batch_q64,
    quantize_prepad_stateful_dynamicmax_fakeq_q64 as quantize_prepad_stateful_dynamicmax,
)
from .bsa_common import (
    Q_ROWS_PER_AIV,
    BSAConfig,
    access_slot_mutex,
    active_q_rows,
    active_tile_count,
    clamp_nonnegative_i32,
    mutex_event,
    mutex_handoff,
    pair_transfer_extent,
    ring_index,
)
from .stage_rescale import (
    _write_empty_tile,
    finish_group_dq_q64,
    init_group_max,
    merge_group_dq_q64,
)
from .stage_mask import build_mask_stage

TILE = 128
PV_ROWS = 144
PV_OUTPUT_ROWS = TILE + 1
GROUP = 32
SCALE_GROUPS = 4
GROUP_TILES = 16
GROUP_PAIRS = GROUP_TILES // 2
P_RING_SLOTS = 18
PAIR_RING_SLOTS = P_RING_SLOTS // 2
PAIR_DELAY = PAIR_RING_SLOTS
KG_RING_SLOTS = GROUP_PAIRS
GMAX_RING_SLOTS = 10
PAIR_ROWS = 256
PV_SCALE_GROUPS = PAIR_ROWS // GROUP


@tla.jit
def _copy_ks_rows(src, dst, rows, token_base):
    source = tla.get_tile(
        src,
        tla.make_coord(0, token_base.to(tla.Int32)),
        tla.make_shape(4, rows.to(tla.Int32)),
    )
    destination = tla.make_tensor(
        tla.recast_ptr(dst, dtype=tla.Float8E8M0),
        tla.make_layout(
            tla.make_shape((2, 2), (16, 8)),
            tla.make_stride((1, 32), (2, 64)),
            origin_shape=tla.make_shape(4, rows),
            layoutTag=tla.arch.nNMxScale,
        ),
    )
    tla.copy(destination, source)


@tla.jit
def _copy_k_pair_to_l1(
    k_ptr,
    ks_tensor,
    l1k_slot,
    l1ks_slot_ptr,
    kv_linear_head,
    skv,
    even_start,
    even_rows,
    odd_start,
    odd_rows,
):
    """Write one 256-row K pair and its scales into a specified L1 slot."""
    if even_rows > 0:
        gm_even = tla.make_tensor(
            k_ptr + (kv_linear_head.to(tla.Int64) * tla.Int64(skv) + even_start.to(tla.Int64)) * tla.Int64(TILE),
            tla.make_layout(
                tla.make_shape(even_rows, TILE),
                tla.make_stride(TILE, 1),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        tla.copy(
            tla.get_tile(l1k_slot, tla.make_coord(0, 0), tla.make_shape(even_rows, TILE)),
            gm_even,
        )
    if odd_rows > 0:
        gm_odd = tla.make_tensor(
            k_ptr + (kv_linear_head.to(tla.Int64) * tla.Int64(skv) + odd_start.to(tla.Int64)) * tla.Int64(TILE),
            tla.make_layout(
                tla.make_shape(odd_rows, TILE),
                tla.make_stride(TILE, 1),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        tla.copy(
            tla.get_tile(l1k_slot, tla.make_coord(TILE, 0), tla.make_shape(odd_rows, TILE)),
            gm_odd,
        )
    if even_rows > 0:
        _copy_ks_rows(
            ks_tensor,
            tla.recast_ptr(l1ks_slot_ptr, dtype=tla.UInt8),
            even_rows,
            kv_linear_head.to(tla.Int64) * tla.Int64(skv) + even_start.to(tla.Int64),
        )
    if odd_rows > 0:
        _copy_ks_rows(
            ks_tensor,
            tla.recast_ptr(l1ks_slot_ptr, dtype=tla.UInt8) + TILE * SCALE_GROUPS,
            odd_rows,
            kv_linear_head.to(tla.Int64) * tla.Int64(skv) + odd_start.to(tla.Int64),
        )


@tla.jit
def _copy_k_pair_to_l1_batched(
    k_slot,
    k_ptr,
    ks_tensor,
    l1k_slot,
    l1ks_slot_ptr,
    kv_linear_head,
    skv,
    even_start,
    even_rows,
    odd_start,
    odd_rows,
    eff,
    q_linear_head,
    cfg,
):
    """Use one conservative extent for every independent pair of prefixes."""
    k_slot.lock(pipe=tla.pipes.MTE2)
    if even_rows == TILE and odd_rows == TILE and odd_start > even_start:
        transfer_rows = tla.Int32(TILE)
        if tla.const_expr(cfg.has_effective):
            even_y = eff[
                (
                    q_linear_head.to(tla.Int64) * tla.Int64(cfg.effective_blocks)
                    + (even_start // cfg.block_y).to(tla.Int64)
                )
                * tla.Int64(2)
                + tla.Int64(1)
            ]
            odd_y = eff[
                (
                    q_linear_head.to(tla.Int64) * tla.Int64(cfg.effective_blocks)
                    + (odd_start // cfg.block_y).to(tla.Int64)
                )
                * tla.Int64(2)
                + tla.Int64(1)
            ]
            transfer_rows = pair_transfer_extent(even_y, odd_y, TILE)
        token_base = kv_linear_head.to(tla.Int64) * tla.Int64(skv) + even_start.to(tla.Int64)
        copy_k_pair_gm_to_l1(
            tla.recast_ptr(k_ptr, dtype=tla.UInt8) + token_base * tla.Int64(TILE),
            tla.recast_ptr(ks_tensor.ptr, dtype=tla.UInt8) + token_base * tla.Int64(SCALE_GROUPS),
            tla.recast_ptr(l1k_slot.ptr, dtype=tla.UInt8),
            tla.recast_ptr(l1ks_slot_ptr, dtype=tla.UInt8),
            odd_start - even_start,
            transfer_rows,
        )
    else:
        _copy_k_pair_to_l1(
            k_ptr,
            ks_tensor,
            l1k_slot,
            l1ks_slot_ptr,
            kv_linear_head,
            skv,
            even_start,
            even_rows,
            odd_start,
            odd_rows,
        )
    k_slot.unlock(pipe=tla.pipes.MTE2)


@tla.jit
def _write_empty_q64(
    ub_out_qd,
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
    """Each AIV writes only its own Q64 slice, including a short Q tail."""
    sub = tla.arch.sub_block_idx()
    local_rows = q_rows - sub * Q_ROWS_PER_AIV
    if local_rows > Q_ROWS_PER_AIV:
        local_rows = Q_ROWS_PER_AIV
    if local_rows < 0:
        local_rows = 0
    if local_rows > 0:
        _write_empty_tile(
            ub_out_qd,
            ub_lse,
            out,
            lse,
            batch,
            head,
            q_start + sub * Q_ROWS_PER_AIV,
            local_rows,
            cfg,
            epilogue_scratch,
        )


@tla.jit
def _prefetch_next_task_k(
    global_clock,
    next_task,
    old_pair,
    old_total,
    indices,
    counts,
    qlens,
    klens,
    k_ptr,
    ks_tensor,
    eff,
    l1k0,
    l1k1,
    l1ks_ptr,
    k_slot0,
    k_slot1,
    cfg,
):
    q_parts = (cfg.block_x + TILE - 1) // TILE
    kv_parts = (cfg.block_y + TILE - 1) // TILE
    prefetch_tasks = cfg.b * cfg.nq * cfg.cq * q_parts
    if next_task < prefetch_tasks:
        row = next_task // q_parts
        head = (row // cfg.cq) % cfg.nq
        batch = row // (cfg.cq * cfg.nq)
        row_base = row.to(tla.Int64) * tla.Int64(cfg.row_cap)
        count = counts[row]
        kv_len = klens[batch].to(tla.Int32)
        next_qrows = active_q_rows(eff, qlens, batch, head, row % cfg.cq, next_task % q_parts, cfg)
        if next_qrows > 0 and count > 0:
            if indices[row_base] * cfg.block_y < kv_len:
                active = active_tile_count(indices, row_base, count, kv_len, cfg)
                even = (old_pair + 2 - old_total) * 2
                odd = even + 1
                if even < active:
                    even_block = indices[row_base + (even // kv_parts).to(tla.Int64)]
                    even_part = even % kv_parts
                    even_start = even_block * cfg.block_y + even_part * TILE
                    even_rows = kv_len - even_start
                    if even_rows > TILE:
                        even_rows = TILE
                    even_part_rows = cfg.block_y - even_part * TILE
                    if even_rows > even_part_rows:
                        even_rows = even_part_rows
                    odd_start = tla.Int32(0)
                    odd_rows = tla.Int32(0)
                    if odd < active:
                        odd_block = indices[row_base + (odd // kv_parts).to(tla.Int64)]
                        odd_part = odd % kv_parts
                        odd_start = odd_block * cfg.block_y + odd_part * TILE
                        odd_rows = kv_len - odd_start
                        if odd_rows > TILE:
                            odd_rows = TILE
                        odd_part_rows = cfg.block_y - odd_part * TILE
                        if odd_rows > odd_part_rows:
                            odd_rows = odd_part_rows
                    kv_head = head // (cfg.nq // cfg.nkv)
                    if (global_clock % tla.Int64(2)).to(tla.Int32) == 0:
                        _copy_k_pair_to_l1_batched(
                            k_slot0,
                            k_ptr,
                            ks_tensor,
                            l1k0,
                            l1ks_ptr,
                            batch * cfg.nkv + kv_head,
                            cfg.skv,
                            even_start,
                            even_rows,
                            odd_start,
                            odd_rows,
                            eff,
                            batch * cfg.nq + head,
                            cfg,
                        )
                    else:
                        _copy_k_pair_to_l1_batched(
                            k_slot1,
                            k_ptr,
                            ks_tensor,
                            l1k1,
                            l1ks_ptr + PAIR_ROWS * SCALE_GROUPS,
                            batch * cfg.nkv + kv_head,
                            cfg.skv,
                            even_start,
                            even_rows,
                            odd_start,
                            odd_rows,
                            eff,
                            batch * cfg.nq + head,
                            cfg,
                        )


@tla.jit
def _qk_compute_only(
    global_clock,
    l0a_qk0,
    l0a_qk1,
    l0b_qk,
    l0c_qk0,
    l0c_qk1,
    l1k0_as_b,
    l1ks0_as_b,
    l1k1_as_b,
    l1ks1_as_b,
    k_slot0,
    k_slot1,
    qk_l0,
    qk_acc0,
    qk_acc1,
    ub_score_ptr,
    p_ready0,
    p_ready1,
    qk_ready0,
    qk_ready1,
    cur_task,
    cur_local,
    cur_total,
    cur_active,
    cur_qrows,
    cur_kvlen,
    cfg,
    indices,
    eff,
    k_ptr,
    ks_tensor,
    l1k0,
    l1k1,
    l1ks_ptr,
    next_task,
    counts,
    qlens,
    klens,
):
    # Current resident Q/K only: no delayed PV context is referenced here.
    score_slot = (global_clock % tla.Int64(2)).to(tla.Int32)
    score_slot_ptr = ub_score_ptr + score_slot * TILE * TILE
    qk_l0.lock(pipe=tla.pipes.MTE1)
    if (global_clock % tla.Int64(2)).to(tla.Int32) == 0:
        k_slot0.lock(pipe=tla.pipes.MTE1)
        tla.copy(l0b_qk, l1k0_as_b, scale=l1ks0_as_b)
        k_slot0.unlock(pipe=tla.pipes.MTE1)
    else:
        k_slot1.lock(pipe=tla.pipes.MTE1)
        tla.copy(l0b_qk, l1k1_as_b, scale=l1ks1_as_b)
        k_slot1.unlock(pipe=tla.pipes.MTE1)
    qk_l0.unlock(pipe=tla.pipes.MTE1)
    # Run the current dot product while Scalar resolves and queues future K.
    # Future DMA only reuses L1; the current operands already reside in L0.
    # Every issued task has positive Q rows; only its second partition may be empty.
    qk_m1 = clamp_nonnegative_i32(cur_qrows - tla.Int32(Q_ROWS_PER_AIV), Q_ROWS_PER_AIV)
    qk_l0.lock(pipe=tla.pipes.CUBE)
    qk_acc0.lock(pipe=tla.pipes.CUBE)
    tla.mmad_mx(l0c_qk0, l0a_qk0, l0b_qk, init_c=True)
    qk_acc0.unlock(pipe=tla.pipes.CUBE)
    q_parts = (cfg.block_x + TILE - 1) // TILE
    kv_parts = (cfg.block_y + TILE - 1) // TILE
    early_mask_row = cur_task // q_parts
    head = (early_mask_row // cfg.cq) % cfg.nq
    batch = early_mask_row // (cfg.cq * cfg.nq)
    kv_head = head // (cfg.nq // cfg.nkv)
    index_row_base = early_mask_row.to(tla.Int64) * tla.Int64(cfg.row_cap)
    pair_clock = cur_local
    pair_total = cur_total
    active_total = cur_active
    kv_len = cur_kvlen
    if pair_clock + 2 < pair_total:
        future_even = (pair_clock + 2) * 2
        future_odd = future_even + 1
        future_even_block = indices[index_row_base + (future_even // kv_parts).to(tla.Int64)]
        future_even_part = future_even % kv_parts
        future_even_start = future_even_block * cfg.block_y + future_even_part * TILE
        future_even_rows = kv_len - future_even_start
        if future_even_rows > TILE:
            future_even_rows = TILE
        future_even_part_rows = cfg.block_y - future_even_part * TILE
        if future_even_rows > future_even_part_rows:
            future_even_rows = future_even_part_rows
        future_odd_start = tla.Int32(0)
        future_odd_rows = tla.Int32(0)
        if future_odd < active_total:
            future_odd_block = indices[index_row_base + (future_odd // kv_parts).to(tla.Int64)]
            future_odd_part = future_odd % kv_parts
            future_odd_start = future_odd_block * cfg.block_y + future_odd_part * TILE
            future_odd_rows = kv_len - future_odd_start
            if future_odd_rows > TILE:
                future_odd_rows = TILE
            future_odd_part_rows = cfg.block_y - future_odd_part * TILE
            if future_odd_rows > future_odd_part_rows:
                future_odd_rows = future_odd_part_rows
        if (global_clock % tla.Int64(2)).to(tla.Int32) == 0:
            _copy_k_pair_to_l1_batched(
                k_slot0,
                k_ptr,
                ks_tensor,
                l1k0,
                l1ks_ptr,
                batch * cfg.nkv + kv_head,
                cfg.skv,
                future_even_start,
                future_even_rows,
                future_odd_start,
                future_odd_rows,
                eff,
                batch * cfg.nq + head,
                cfg,
            )
        else:
            _copy_k_pair_to_l1_batched(
                k_slot1,
                k_ptr,
                ks_tensor,
                l1k1,
                l1ks_ptr + PAIR_ROWS * SCALE_GROUPS,
                batch * cfg.nkv + kv_head,
                cfg.skv,
                future_even_start,
                future_even_rows,
                future_odd_start,
                future_odd_rows,
                eff,
                batch * cfg.nq + head,
                cfg,
            )
    else:
        # After MTE1 reads K, reuse the slot to prefetch a pair for the next task.
        _prefetch_next_task_k(
            global_clock,
            next_task,
            pair_clock,
            pair_total,
            indices,
            counts,
            qlens,
            klens,
            k_ptr,
            ks_tensor,
            eff,
            l1k0,
            l1k1,
            l1ks_ptr,
            k_slot0,
            k_slot1,
            cfg,
        )

    if global_clock >= tla.Int64(2):
        if score_slot == 0:
            tla.cross_core_wait_flag(p_ready0, tla.pipes.FIX, aiv_id=0)
        else:
            tla.cross_core_wait_flag(p_ready1, tla.pipes.FIX, aiv_id=0)
    qk_acc0.lock(pipe=tla.pipes.FIX)
    fixpipe_qpartition_prefix(l0c_qk0.ptr, score_slot_ptr, 0, cur_qrows, cfg.scale_value)
    qk_acc0.unlock(pipe=tla.pipes.FIX)
    if score_slot == 0:
        tla.cross_core_set_flag(qk_ready0, tla.pipes.FIX, aiv_id=0)
    else:
        tla.cross_core_set_flag(qk_ready1, tla.pipes.FIX, aiv_id=0)
    # Independent C1 can run while FIX0 exports C0; shared K remains resident.
    if qk_m1 > 0:
        qk_acc1.lock(pipe=tla.pipes.CUBE)
        tla.mmad_mx(l0c_qk1, l0a_qk1, l0b_qk, init_c=True)
        qk_acc1.unlock(pipe=tla.pipes.CUBE)
    # Both MMAs have now consumed the shared L0B and resident Q halves.
    qk_l0.unlock(pipe=tla.pipes.CUBE)
    if global_clock >= tla.Int64(2):
        if score_slot == 0:
            tla.cross_core_wait_flag(p_ready0, tla.pipes.FIX, aiv_id=1)
        else:
            tla.cross_core_wait_flag(p_ready1, tla.pipes.FIX, aiv_id=1)
    # The second partition configures the source pitch of its own dynamic-M result.
    qk_acc1.lock(pipe=tla.pipes.FIX)
    fixpipe_qpartition_prefix(l0c_qk1.ptr, score_slot_ptr, 1, cur_qrows - 64, cfg.scale_value)
    qk_acc1.unlock(pipe=tla.pipes.FIX)
    if score_slot == 0:
        tla.cross_core_set_flag(qk_ready0, tla.pipes.FIX, aiv_id=1)
    else:
        tla.cross_core_set_flag(qk_ready1, tla.pipes.FIX, aiv_id=1)


@tla.kernel
def block_sparse_attention(
    q: tla.Tensor,
    k: tla.Tensor,
    v: tla.Tensor,
    qs: tla.Tensor,
    ks: tla.Tensor,
    vs: tla.Tensor,
    mask: tla.Tensor,
    eff: tla.Tensor,
    qlens: tla.Tensor,
    klens: tla.Tensor,
    indices: tla.Tensor,
    counts: tla.Tensor,
    out: tla.Tensor,
    lse: tla.Tensor,
    cfg: BSAConfig,
    mask_workers: tla.Constexpr[int],
) -> None:
    q_ptr = tla.recast_ptr(q.ptr, dtype=tla.Float8E4M3FN)
    k_ptr = tla.recast_ptr(k.ptr, dtype=tla.Float8E4M3FN)
    v_ptr = tla.recast_ptr(v.ptr, dtype=tla.Float8E4M3FN)
    l1p_ptr = tla.allocate(P_RING_SLOTS * TILE * TILE, tla.Float8E4M3FN, tla.AddressSpace.l1, 512)
    l1ps_ptr = tla.allocate(P_RING_SLOTS * TILE * SCALE_GROUPS, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l1q_ptr = tla.allocate(TILE * TILE, tla.Float8E4M3FN, tla.AddressSpace.l1, 512)
    l1k_ptr = tla.allocate(2 * PAIR_ROWS * TILE, tla.Float8E4M3FN, tla.AddressSpace.l1, 512)
    # PV initialization reuses the V and VS buffers before the first V prefetch.
    l1v_ptr = tla.allocate(4 * TILE * PAIR_ROWS, tla.Float8E4M3FN, tla.AddressSpace.l1, 512)
    l1qs_ptr = tla.allocate(TILE * SCALE_GROUPS, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l1ks_ptr = tla.allocate(2 * PAIR_ROWS * SCALE_GROUPS, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l1vs_ptr = tla.allocate(4 * TILE * 2 * SCALE_GROUPS, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l0a_qk_ptr = tla.allocate(TILE * TILE, tla.Float8E4M3FN, tla.AddressSpace.l0a, 1024)
    l0a_pv_ptr = tla.allocate(PV_ROWS * PAIR_ROWS, tla.Float8E4M3FN, tla.AddressSpace.l0a, 1024)
    l0b_qk_ptr = tla.allocate(TILE * PAIR_ROWS, tla.Float8E4M3FN, tla.AddressSpace.l0b, 1024)
    l0b_pv_ptr = tla.allocate(PAIR_ROWS * TILE, tla.Float8E4M3FN, tla.AddressSpace.l0b, 1024)
    l0c_qk_ptr = tla.allocate(PAIR_ROWS * TILE, tla.Float32, tla.AddressSpace.l0c, 1024)
    l0c_pv_ptr = tla.allocate(PV_ROWS * TILE, tla.Float32, tla.AddressSpace.l0c, 1024)

    # Each AIV has two QK score slots and a separate buffer for the PV result.
    ub_work_ptr = tla.allocate(3 * TILE * TILE // 4, tla.Float32, tla.AddressSpace.ub, 256)
    ub_index_ptr = tla.allocate(256, tla.UInt8, tla.AddressSpace.ub, 256)
    ub_score_ptr = tla.allocate(2 * TILE * TILE, tla.Float16, tla.AddressSpace.ub, 256)
    # SPLIT_N writes D128×Q64 into a separate per-AIV raw buffer and appends
    # its 256-byte denominator row. Neither score slot aliases PV raw.
    ub_pv_ptr = tla.allocate(PV_OUTPUT_ROWS * Q_ROWS_PER_AIV, tla.Float32, tla.AddressSpace.ub, 256)
    ub_acc_ptr = tla.allocate(TILE * Q_ROWS_PER_AIV, tla.Float32, tla.AddressSpace.ub, 256)
    ub_ps_ptr = tla.recast_ptr(ub_work_ptr + 8192, dtype=tla.Int8)
    ub_global_k_ptr = tla.allocate(Q_ROWS_PER_AIV, tla.Float32, tla.AddressSpace.ub, 256)
    ub_global_sum_ptr = tla.allocate(Q_ROWS_PER_AIV, tla.Float32, tla.AddressSpace.ub, 256)
    ub_lse_ptr = tla.allocate(Q_ROWS_PER_AIV, tla.Float32, tla.AddressSpace.ub, 256)
    ub_kg_ring_ptr = tla.allocate(KG_RING_SLOTS * TILE * SCALE_GROUPS, tla.Float16, tla.AddressSpace.ub, 256)
    ub_group_max_ring_ptr = tla.allocate(GMAX_RING_SLOTS * TILE, tla.Float32, tla.AddressSpace.ub, 256)
    lse_exact_m_ptr = ub_global_k_ptr
    lse_exact_s_ptr = ub_global_sum_ptr
    lse_exact_m_ring_ptr = ub_global_k_ptr
    lse_exact_s_ring_ptr = ub_global_sum_ptr
    if tla.const_expr(cfg.lse_enabled):
        lse_exact_m_ptr = tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256)
        lse_exact_s_ptr = tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256)
        lse_exact_m_ring_ptr = tla.allocate((PAIR_DELAY + 1) * 64, tla.Float32, tla.AddressSpace.ub, 256)
        lse_exact_s_ring_ptr = tla.allocate((PAIR_DELAY + 1) * 64, tla.Float32, tla.AddressSpace.ub, 256)
    lse_exact_m = tla.make_tensor(lse_exact_m_ptr, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    lse_exact_s = tla.make_tensor(lse_exact_s_ptr, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    if tla.const_expr(cfg.output_dtype == "fp16"):
        out_type = tla.Float16
    else:
        out_type = tla.BFloat16

    l1q = tla.make_tensor(l1q_ptr, tla.make_layout_with_tag((TILE, TILE), tla.Float8E4M3FN, tla.arch.nZ))
    l1k0 = tla.make_tensor(
        l1k_ptr,
        tla.make_layout_with_tag((PAIR_ROWS, TILE), tla.Float8E4M3FN, tla.arch.zN),
    )
    l1k1 = tla.make_tensor(
        l1k_ptr + PAIR_ROWS * TILE,
        tla.make_layout_with_tag((PAIR_ROWS, TILE), tla.Float8E4M3FN, tla.arch.zN),
    )
    # Temporary seeds are fully initialized and drained before either V/VS prefetch starts.
    l1seed_scratch = tla.make_tensor(
        l1v_ptr,
        tla.make_layout_with_tag((PV_ROWS, PAIR_ROWS), tla.Float8E4M3FN, tla.arch.zN),
    )
    l1seed_scale_scratch = tla.make_tensor(
        l1vs_ptr,
        tla.make_layout_with_tag((PV_ROWS, PV_SCALE_GROUPS), tla.Float8E8M0, tla.arch.zZMxScale),
    )
    l1p_seed_scratch = tla.make_tensor(
        l1v_ptr,
        tla.make_layout_with_tag((PAIR_ROWS, TILE), tla.Float8E4M3FN, tla.arch.zN),
    )
    l1ps_seed_scratch = tla.make_tensor(
        l1vs_ptr,
        tla.make_layout_with_tag((PV_SCALE_GROUPS, TILE), tla.Float8E8M0, tla.arch.nNMxScale),
    )
    l1qs_zero = tla.make_tensor(
        tla.recast_ptr(l1qs_ptr, dtype=tla.Float8E4M3FN),
        tla.make_layout_with_tag((16, 32), tla.Float8E4M3FN, tla.arch.zN),
    )
    l1ks_zero0 = tla.make_tensor(
        tla.recast_ptr(l1ks_ptr, dtype=tla.Float8E4M3FN),
        tla.make_layout_with_tag((32, 32), tla.Float8E4M3FN, tla.arch.zN),
    )
    l1ks_zero1 = tla.make_tensor(
        tla.recast_ptr(l1ks_ptr + PAIR_ROWS * SCALE_GROUPS, dtype=tla.Float8E4M3FN),
        tla.make_layout_with_tag((32, 32), tla.Float8E4M3FN, tla.arch.zN),
    )
    # These views reinterpret the existing physical GM-to-L1 arrangements.
    l1q_as_a = tla.make_tensor(l1q_ptr, tla.make_layout_with_tag((TILE, TILE), tla.Float8E4M3FN, tla.arch.zN))
    l1qs_as_a = tla.make_tensor(
        l1qs_ptr,
        tla.make_layout_with_tag((TILE, SCALE_GROUPS), tla.Float8E8M0, tla.arch.zZMxScale),
    )
    # Element-coordinate Q64 slices retain the original L1 plane stride.
    l1q0_as_a = tla.get_tile(l1q_as_a, tla.make_coord(0, 0), tla.make_shape(64, TILE))
    l1q1_as_a = tla.get_tile(l1q_as_a, tla.make_coord(64, 0), tla.make_shape(64, TILE))
    l1qs0_as_a = tla.get_tile(l1qs_as_a, tla.make_coord(0, 0), tla.make_shape(64, SCALE_GROUPS))
    l1qs1_as_a = tla.get_tile(l1qs_as_a, tla.make_coord(64, 0), tla.make_shape(64, SCALE_GROUPS))
    l1k0_as_b = tla.make_tensor(
        l1k_ptr,
        tla.make_layout_with_tag((TILE, PAIR_ROWS), tla.Float8E4M3FN, tla.arch.nZ),
    )
    l1k1_as_b = tla.make_tensor(
        l1k_ptr + PAIR_ROWS * TILE,
        tla.make_layout_with_tag((TILE, PAIR_ROWS), tla.Float8E4M3FN, tla.arch.nZ),
    )
    l1ks0_as_b = tla.make_tensor(
        l1ks_ptr,
        tla.make_layout_with_tag((SCALE_GROUPS, PAIR_ROWS), tla.Float8E8M0, tla.arch.nNMxScale),
    )
    l1ks1_as_b = tla.make_tensor(
        l1ks_ptr + PAIR_ROWS * SCALE_GROUPS,
        tla.make_layout_with_tag((SCALE_GROUPS, PAIR_ROWS), tla.Float8E8M0, tla.arch.nNMxScale),
    )
    l0a_qk0 = tla.make_tensor(l0a_qk_ptr, tla.make_layout_with_tag((64, TILE), tla.Float8E4M3FN, tla.arch.zN))
    l0a_qk1 = tla.make_tensor(
        l0a_qk_ptr + 64 * TILE,
        tla.make_layout_with_tag((64, TILE), tla.Float8E4M3FN, tla.arch.zN),
    )
    l0a_pv_full = tla.make_tensor(
        l0a_pv_ptr,
        tla.make_layout_with_tag((PV_ROWS, PAIR_ROWS), tla.Float8E4M3FN, tla.arch.zN),
    )
    l0b_qk = tla.make_tensor(
        l0b_qk_ptr,
        tla.make_layout_with_tag((TILE, PAIR_ROWS), tla.Float8E4M3FN, tla.arch.nZ),
    )
    l0b_pv_full = tla.make_tensor(
        l0b_pv_ptr,
        tla.make_layout_with_tag((PAIR_ROWS, TILE), tla.Float8E4M3FN, tla.arch.nZ),
    )
    l0c_qk0 = tla.make_tensor(
        l0c_qk_ptr,
        tla.make_layout_with_tag((64, PAIR_ROWS), tla.Float32, tla.arch.L0Clayout),
    )
    l0c_qk1 = tla.make_tensor(
        l0c_qk_ptr + 64 * PAIR_ROWS,
        tla.make_layout_with_tag((64, PAIR_ROWS), tla.Float32, tla.arch.L0Clayout),
    )
    l0c_pv = tla.make_tensor(
        l0c_pv_ptr,
        tla.make_layout_with_tag((PV_ROWS, TILE), tla.Float32, tla.arch.L0Clayout),
    )

    ub_index = tla.make_tensor(ub_index_ptr, tla.make_layout(tla.make_shape(256), tla.make_stride(1)))
    # Two P slots use the first 32 KiB of the 48 KiB work buffer.
    # P scales and the transposed output share the last 16 KiB.
    ub_ps = tla.make_tensor(
        ub_ps_ptr,
        tla.make_layout(tla.make_shape(GROUP_PAIRS * TILE * SCALE_GROUPS), tla.make_stride(1)),
    )
    # Fixpipe sees logical 129×128 but writes only 64 columns per AIV.
    ub_pv_fix_split = tla.make_tensor(
        ub_pv_ptr,
        tla.make_layout(tla.make_shape(PV_OUTPUT_ROWS, TILE), tla.make_stride(Q_ROWS_PER_AIV, 1)),
    )
    ub_pv = tla.make_tensor(
        ub_pv_ptr,
        tla.make_layout(
            tla.make_shape(PV_OUTPUT_ROWS, Q_ROWS_PER_AIV),
            tla.make_stride(Q_ROWS_PER_AIV, 1),
        ),
    )
    ub_acc = tla.make_tensor(
        ub_acc_ptr,
        tla.make_layout(tla.make_shape(TILE, Q_ROWS_PER_AIV), tla.make_stride(Q_ROWS_PER_AIV, 1)),
    )
    ub_global_k = tla.make_tensor(
        ub_global_k_ptr,
        tla.make_layout(tla.make_shape(Q_ROWS_PER_AIV), tla.make_stride(1)),
    )
    ub_global_sum = tla.make_tensor(
        ub_global_sum_ptr,
        tla.make_layout(tla.make_shape(Q_ROWS_PER_AIV), tla.make_stride(1)),
    )
    ub_lse = tla.make_tensor(ub_lse_ptr, tla.make_layout(tla.make_shape(Q_ROWS_PER_AIV), tla.make_stride(1)))
    # Normalization starts only after merge has finished reading PV.
    # group_done prevents the next Fixpipe from reusing this PV allocation
    # until transpose, output DMA, and its return edge have all completed.
    ub_out_dq = tla.make_tensor(
        tla.recast_ptr(ub_pv_ptr, dtype=out_type),
        tla.make_layout(tla.make_shape(TILE, Q_ROWS_PER_AIV), tla.make_stride(Q_ROWS_PER_AIV, 1)),
    )
    ub_out_qd = tla.make_tensor(
        tla.recast_ptr(ub_work_ptr + 8192, dtype=out_type),
        tla.make_layout(tla.make_shape(Q_ROWS_PER_AIV, TILE), tla.make_stride(TILE, 1)),
    )
    # Suffix 0/1 denotes score slot, not AIV. Each flag has directed AIV0/1
    # banks, set and consumed exactly once per slot generation.
    qk_ready0 = tla.cross_flag("pair_qk_ready0", mode=4)
    qk_ready1 = tla.cross_flag("pair_qk_ready1", mode=4)
    p_ready0 = tla.cross_flag("pair_p_ready0", mode=4)
    p_ready1 = tla.cross_flag("pair_p_ready1", mode=4)
    p_slot_free0 = tla.cross_flag("pair_ring_p_slot_free0", mode=4)
    p_slot_free1 = tla.cross_flag("pair_ring_p_slot_free1", mode=4)
    pscale_ready0 = tla.cross_flag("pair_pscale_ready0", mode=4)
    pscale_ready1 = tla.cross_flag("pair_pscale_ready1", mode=4)
    pv_ready = tla.cross_flag("group_pv_ready", mode=4)
    group_done = tla.cross_flag("group_done", mode=4)
    # AIC mutexes follow the L1 and L0 buffer lifetimes.
    l1_fill = tla.mutex("l1_fill", id=0)
    q_l1 = tla.mutex("q_l1", id=1)
    k_slot0 = tla.mutex("k_slot0", id=2)
    k_slot1 = tla.mutex("k_slot1", id=3)
    v_slots = (
        tla.mutex("v_slot0", id=4),
        tla.mutex("v_slot1", id=5),
        tla.mutex("v_slot2", id=6),
        tla.mutex("v_slot3", id=7),
    )
    qk_l0 = tla.mutex("qk_l0", id=8)
    pv_l0 = tla.mutex("pv_l0", id=9)
    qk_acc0 = tla.mutex("qk_acc0", id=10)
    qk_acc1 = tla.mutex("qk_acc1", id=11)
    pv_acc = tla.mutex("pv_acc", id=12)

    # AIV mutex IDs 0–2 are used by mask compaction.
    p_bytes = (
        tla.mutex("p_bytes0", id=3),
        tla.mutex("p_bytes1", id=4),
    )
    epilogue_scratch = tla.mutex("epilogue_scratch", id=5)
    announce = tla.mutex("announce", id=6)
    vector_order = tla.mutex("vector_order", id=7)

    q_parts = (cfg.block_x + TILE - 1) // TILE
    kv_parts = (cfg.block_y + TILE - 1) // TILE
    v_scale_groups = (tla.Int64(cfg.skv) + tla.Int64(63)) // tla.Int64(64)
    total_tasks = cfg.b * cfg.nq * cfg.cq * q_parts
    # The zz_ prefix keeps the IDs of the 14 attention flags unchanged.
    # Each AIC waits for both AIVs, then releases them with the same local flag.
    fused_local_join = tla.cross_flag("zz_fused_local_join", mode=2)
    fused_world_join = tla.cross_flag("zz_fused_world_join", mode=0)
    with tla.vector():
        fused_worker = tla.arch.block_idx() * 2 + tla.arch.sub_block_idx()
        fused_stride = tla.arch.block_num() * 2
        # Virtual workers preserve the logical mask row partition even
        # when a caller requests fewer attention blocks than mask workers.
        for mask_worker in tla.range(fused_worker, mask_workers, fused_stride):
            build_mask_stage(
                mask,
                indices,
                counts,
                cfg,
                tla.recast_ptr(ub_work_ptr, dtype=tla.UInt8),
                mask_worker,
                mask_workers,
            )
        tla.cross_core_set_flag(fused_local_join, tla.pipes.MTE3)
        tla.cross_core_wait_flag(fused_local_join, tla.pipes.SCALAR)
    with tla.cube():
        tla.cross_core_wait_flag(fused_local_join, tla.pipes.SCALAR)
        tla.cross_core_set_flag(fused_world_join, tla.pipes.FIX)
        tla.cross_core_wait_flag(fused_world_join, tla.pipes.SCALAR)
        tla.cross_core_set_flag(fused_local_join, tla.pipes.SCALAR)
    with tla.vector():
        init_parity_pack(ub_index_ptr)
    vs_original_ptr = tla.recast_ptr(vs.ptr, dtype=tla.UInt8)
    with tla.cube():
        # Queue all K/KS initialization before the PV seed loads.
        l1k0.fill(0)
        l1k1.fill(0)
        l1ks_zero0.fill(0)
        l1ks_zero1.fill(0)
        mutex_handoff(l1_fill, tla.pipes.MTE2, tla.pipes.SCALAR)
        l1_fill.lock(pipe=tla.pipes.MTE2)
        l1seed_scratch.fill(1.0)
        l1seed_scale_scratch.fill(1.0)
        l1_fill.unlock(pipe=tla.pipes.MTE2)
        l1_fill.lock(pipe=tla.pipes.MTE1)
        # Preserve seeded denom rows and attach native MX metadata to all four fixed views.
        pv_l0.lock(pipe=tla.pipes.MTE1)
        tla.copy(l0a_pv_full, l1seed_scratch, scale=l1seed_scale_scratch)
        tla.copy(l0b_pv_full, l1p_seed_scratch, scale=l1ps_seed_scratch)
        pv_l0.unlock(pipe=tla.pipes.MTE1)
        # Drain MTE1 before a later MTE2 V/scale DMA reuses this scratch.
        l1_fill.unlock(pipe=tla.pipes.MTE1)
        mutex_event(l1_fill, tla.pipes.MTE2)
    stream_records = tla.make_rmem_tensor(7 * 32 + 4, tla.Int64)
    # One actual written extent per V slot; no input-equality metadata.
    initial_v_extent = tla.Int64(TILE)
    with tla.cube():
        for v_init_slot in tla.range_constexpr(4):
            stream_records[224 + v_init_slot] = initial_v_extent
    stream_delay_i64 = tla.Int64(PAIR_DELAY)
    next_task = tla.arch.block_idx().to(tla.Int32)
    task_stride = tla.arch.block_num().to(tla.Int32)
    global_clock = tla.Int64(0)
    issued = tla.Int64(0)
    producer_done = tla.Int32(0)
    have_current = tla.Int32(0)
    cur_task = tla.Int32(0)
    cur_local = tla.Int32(0)
    cur_total = tla.Int32(0)
    cur_active = tla.Int32(0)
    cur_qrows = tla.Int32(0)
    cur_kvlen = tla.Int32(0)
    cur_gbase = tla.Int64(0)
    next_global_group = tla.Int64(0)
    task = tla.Int32(0)
    pair_clock = tla.Int32(0)
    pair_total = tla.Int32(0)
    active_total = tla.Int32(0)
    q_rows = tla.Int32(0)
    kv_len = tla.Int32(0)
    stage_gbase = tla.Int64(0)
    mask_row = tla.Int32(0)
    q_part = tla.Int32(0)
    x_block = tla.Int32(0)
    head = tla.Int32(0)
    batch = tla.Int32(0)
    kv_head = tla.Int32(0)
    q_start = tla.Int32(0)
    q_token_base = tla.Int64(0)
    kv_head_base = tla.Int64(0)
    index_row_base = tla.Int64(0)
    count = tla.Int32(0)
    stream_slot = tla.Int32(0)
    while producer_done == 0 or global_clock < issued + stream_delay_i64:
        while have_current == 0 and next_task < total_tasks:
            task = next_task
            next_task = next_task + task_stride
            mask_row = task // q_parts
            q_part = task % q_parts
            x_block = mask_row % cfg.cq
            head = (mask_row // cfg.cq) % cfg.nq
            batch = mask_row // (cfg.cq * cfg.nq)
            kv_head = head // (cfg.nq // cfg.nkv)
            q_start = x_block * cfg.block_x + q_part * TILE
            q_token_base = (batch * cfg.nq + head).to(tla.Int64) * tla.Int64(cfg.sq) + q_start.to(tla.Int64)
            kv_head_base = (batch * cfg.nkv + kv_head).to(tla.Int64) * tla.Int64(cfg.skv)
            index_row_base = mask_row.to(tla.Int64) * tla.Int64(cfg.row_cap)
            kv_len = klens[batch].to(tla.Int32)
            q_rows = active_q_rows(eff, qlens, batch, head, x_block, q_part, cfg)
            count = counts[mask_row]
            if q_rows > 0:
                if count == 0:
                    with tla.vector():
                        _write_empty_q64(
                            ub_out_qd,
                            ub_lse,
                            out,
                            lse,
                            batch,
                            head,
                            q_start,
                            q_rows,
                            cfg,
                            epilogue_scratch,
                        )
                elif indices[index_row_base] * cfg.block_y >= kv_len:
                    with tla.vector():
                        _write_empty_q64(
                            ub_out_qd,
                            ub_lse,
                            out,
                            lse,
                            batch,
                            head,
                            q_start,
                            q_rows,
                            cfg,
                            epilogue_scratch,
                        )
                else:
                    active_total = active_tile_count(indices, index_row_base, count, kv_len, cfg)
                    pair_total = (active_total + 1) // 2
                    cur_task = task
                    cur_local = tla.Int32(0)
                    cur_total = pair_total
                    cur_active = active_total
                    cur_qrows = q_rows
                    cur_kvlen = kv_len
                    cur_gbase = next_global_group
                    next_global_group = next_global_group + ((pair_total + GROUP_PAIRS - 1) // GROUP_PAIRS).to(
                        tla.Int64
                    )
                    have_current = tla.Int32(1)
        if have_current == 0:
            producer_done = tla.Int32(1)
        issue = have_current
        if issue != 0:
            stream_slot = (global_clock % tla.Int64(32)).to(tla.Int32)
            stream_records[stream_slot] = cur_task.to(tla.Int64)
            stream_records[32 + stream_slot] = cur_local.to(tla.Int64)
            stream_records[64 + stream_slot] = cur_total.to(tla.Int64)
            stream_records[96 + stream_slot] = cur_active.to(tla.Int64)
            stream_records[128 + stream_slot] = cur_qrows.to(tla.Int64)
            stream_records[160 + stream_slot] = cur_kvlen.to(tla.Int64)
            stream_records[192 + stream_slot] = cur_gbase.to(tla.Int64)
        # The buffers keep their maximum capacity. Each live view is packed
        # using this task's actual M so MX load, MMAD and Fixpipe agree.
        qk_rows0 = clamp_nonnegative_i32(cur_qrows, Q_ROWS_PER_AIV)
        qk_rows1 = clamp_nonnegative_i32(cur_qrows - tla.Int32(Q_ROWS_PER_AIV), Q_ROWS_PER_AIV)
        qk_a0 = tla.make_tensor(
            l0a_qk0.ptr,
            tla.make_layout_with_tag((qk_rows0, TILE), tla.Float8E4M3FN, tla.arch.zN),
        )
        qk_a1 = tla.make_tensor(
            l0a_qk1.ptr,
            tla.make_layout_with_tag((qk_rows1, TILE), tla.Float8E4M3FN, tla.arch.zN),
        )
        qk_c0 = tla.make_tensor(
            l0c_qk0.ptr,
            tla.make_layout_with_tag((qk_rows0, PAIR_ROWS), tla.Float32, tla.arch.L0Clayout),
        )
        qk_c1 = tla.make_tensor(
            l0c_qk1.ptr,
            tla.make_layout_with_tag((qk_rows1, PAIR_ROWS), tla.Float32, tla.arch.L0Clayout),
        )
        if issue != 0 and cur_local == 0:
            task = cur_task
            pair_clock = cur_local
            pair_total = cur_total
            active_total = cur_active
            q_rows = cur_qrows
            kv_len = cur_kvlen
            stage_gbase = cur_gbase
            mask_row = task // q_parts
            q_part = task % q_parts
            x_block = mask_row % cfg.cq
            head = (mask_row // cfg.cq) % cfg.nq
            batch = mask_row // (cfg.cq * cfg.nq)
            kv_head = head // (cfg.nq // cfg.nkv)
            q_start = x_block * cfg.block_x + q_part * TILE
            q_token_base = (batch * cfg.nq + head).to(tla.Int64) * tla.Int64(cfg.sq) + q_start.to(tla.Int64)
            kv_head_base = (batch * cfg.nkv + kv_head).to(tla.Int64) * tla.Int64(cfg.skv)
            index_row_base = mask_row.to(tla.Int64) * tla.Int64(cfg.row_cap)
            with tla.cube():
                gm_qt = tla.make_tensor(
                    q_ptr + q_token_base * tla.Int64(TILE),
                    tla.make_layout(
                        tla.make_shape(TILE, q_rows),
                        tla.make_stride(1, TILE),
                        layoutTag=tla.arch.ColumnMajor,
                    ),
                )
                q_l1.lock(pipe=tla.pipes.MTE2)
                if q_rows < TILE:
                    # Both partial-Q zero fills complete before either overlapping GM copy.
                    l1q.fill(0)
                    l1qs_zero.fill(0)
                    mutex_handoff(l1_fill, tla.pipes.MTE2, tla.pipes.SCALAR)
                tla.copy(
                    tla.get_tile(l1q, tla.make_coord(0, 0), tla.make_shape(TILE, q_rows)),
                    gm_qt,
                )
                gm_qs = tla.get_tile(
                    qs,
                    tla.make_coord(q_token_base.to(tla.Int32), 0),
                    tla.make_shape(q_rows.to(tla.Int32), 4),
                )
                l1qs_tile = tla.make_tensor(
                    tla.recast_ptr(l1qs_ptr, dtype=tla.Float8E8M0),
                    tla.make_layout(
                        tla.make_shape((16, 8), (2, 2)),
                        tla.make_stride((2, 64), (1, 32)),
                        origin_shape=tla.make_shape(q_rows, 4),
                        layoutTag=tla.arch.zZMxScale,
                    ),
                )
                tla.copy(l1qs_tile, gm_qs)
                q_l1.unlock(pipe=tla.pipes.MTE2)
                qk_l0.lock(pipe=tla.pipes.MTE1)
                q_l1.lock(pipe=tla.pipes.MTE1)
                # Q stays resident in L0 across this task's K pairs.
                q0_live = tla.get_tile(l1q0_as_a, tla.make_coord(0, 0), tla.make_shape(qk_rows0, TILE))
                qs0_live = tla.get_tile(
                    l1qs0_as_a,
                    tla.make_coord(0, 0),
                    tla.make_shape(qk_rows0, SCALE_GROUPS),
                )
                tla.copy(qk_a0, q0_live, scale=qs0_live)
                if qk_rows1 > 0:
                    q1_live = tla.get_tile(l1q1_as_a, tla.make_coord(0, 0), tla.make_shape(qk_rows1, TILE))
                    qs1_live = tla.get_tile(
                        l1qs1_as_a,
                        tla.make_coord(0, 0),
                        tla.make_shape(qk_rows1, SCALE_GROUPS),
                    )
                    tla.copy(qk_a1, q1_live, scale=qs1_live)
                q_l1.unlock(pipe=tla.pipes.MTE1)
                qk_l0.unlock(pipe=tla.pipes.MTE1)
            reuse_first_k = tla.Int32(0)
            reuse_second_k = tla.Int32(0)
            if cur_task >= task_stride:
                previous_task = cur_task - task_stride
                previous_row = previous_task // q_parts
                previous_batch = previous_row // (cfg.cq * cfg.nq)
                previous_count = counts[previous_row]
                previous_row_base = previous_row.to(tla.Int64) * tla.Int64(cfg.row_cap)
                previous_kvlen = klens[previous_batch].to(tla.Int32)
                previous_head = (previous_row // cfg.cq) % cfg.nq
                previous_qrows = active_q_rows(
                    eff,
                    qlens,
                    previous_batch,
                    previous_head,
                    previous_row % cfg.cq,
                    previous_task % q_parts,
                    cfg,
                )
                if previous_qrows > 0 and previous_count > 0:
                    if indices[previous_row_base] * cfg.block_y < previous_kvlen:
                        previous_active = active_tile_count(
                            indices,
                            previous_row_base,
                            previous_count,
                            previous_kvlen,
                            cfg,
                        )
                        reuse_second_k = tla.Int32(1)
                        if previous_active > 2:
                            reuse_first_k = tla.Int32(1)
            for boot_pair in tla.range(2):
                need_boot = tla.Int32(1)
                if boot_pair == 0 and reuse_first_k != 0:
                    need_boot = tla.Int32(0)
                if boot_pair == 1 and reuse_second_k != 0:
                    need_boot = tla.Int32(0)
                if boot_pair < pair_total and need_boot != 0:
                    boot_even = boot_pair * 2
                    boot_odd = boot_even + 1
                    boot_even_block = indices[index_row_base + (boot_even // kv_parts).to(tla.Int64)]
                    boot_even_part = boot_even % kv_parts
                    boot_even_start = boot_even_block * cfg.block_y + boot_even_part * TILE
                    boot_even_rows = kv_len - boot_even_start
                    if boot_even_rows > TILE:
                        boot_even_rows = TILE
                    boot_even_part_rows = cfg.block_y - boot_even_part * TILE
                    if boot_even_rows > boot_even_part_rows:
                        boot_even_rows = boot_even_part_rows
                    boot_odd_start = 0
                    boot_odd_rows = 0
                    if boot_odd < active_total:
                        boot_odd_block = indices[index_row_base + (boot_odd // kv_parts).to(tla.Int64)]
                        boot_odd_part = boot_odd % kv_parts
                        boot_odd_start = boot_odd_block * cfg.block_y + boot_odd_part * TILE
                        boot_odd_rows = kv_len - boot_odd_start
                        if boot_odd_rows > TILE:
                            boot_odd_rows = TILE
                        boot_odd_part_rows = cfg.block_y - boot_odd_part * TILE
                        if boot_odd_rows > boot_odd_part_rows:
                            boot_odd_rows = boot_odd_part_rows
                    with tla.cube():
                        if ((global_clock + boot_pair.to(tla.Int64)) % tla.Int64(2)).to(tla.Int32) == 0:
                            _copy_k_pair_to_l1_batched(
                                k_slot0,
                                k_ptr,
                                ks,
                                l1k0,
                                l1ks_ptr,
                                batch * cfg.nkv + kv_head,
                                cfg.skv,
                                boot_even_start,
                                boot_even_rows,
                                boot_odd_start,
                                boot_odd_rows,
                                eff,
                                batch * cfg.nq + head,
                                cfg,
                            )
                        else:
                            _copy_k_pair_to_l1_batched(
                                k_slot1,
                                k_ptr,
                                ks,
                                l1k1,
                                l1ks_ptr + PAIR_ROWS * SCALE_GROUPS,
                                batch * cfg.nkv + kv_head,
                                cfg.skv,
                                boot_even_start,
                                boot_even_rows,
                                boot_odd_start,
                                boot_odd_rows,
                                eff,
                                batch * cfg.nq + head,
                                cfg,
                            )
        if global_clock >= tla.Int64(PAIR_DELAY):
            pv_global = global_clock - tla.Int64(PAIR_DELAY)
            if pv_global < issued:
                pv_record_slot = (pv_global % tla.Int64(32)).to(tla.Int32)
                task = stream_records[pv_record_slot].to(tla.Int32)
                pair_clock = stream_records[1 * 32 + pv_record_slot].to(tla.Int32)
                pair_total = stream_records[2 * 32 + pv_record_slot].to(tla.Int32)
                active_total = stream_records[3 * 32 + pv_record_slot].to(tla.Int32)
                q_rows = stream_records[4 * 32 + pv_record_slot].to(tla.Int32)
                kv_len = stream_records[5 * 32 + pv_record_slot].to(tla.Int32)
                stage_gbase = stream_records[6 * 32 + pv_record_slot]
                mask_row = task // q_parts
                q_part = task % q_parts
                x_block = mask_row % cfg.cq
                head = (mask_row // cfg.cq) % cfg.nq
                batch = mask_row // (cfg.cq * cfg.nq)
                kv_head = head // (cfg.nq // cfg.nkv)
                q_start = x_block * cfg.block_x + q_part * TILE
                q_token_base = (batch * cfg.nq + head).to(tla.Int64) * tla.Int64(cfg.sq) + q_start.to(tla.Int64)
                kv_head_base = (batch * cfg.nkv + kv_head).to(tla.Int64) * tla.Int64(cfg.skv)
                index_row_base = mask_row.to(tla.Int64) * tla.Int64(cfg.row_cap)
                old_pair = pair_clock
                pv_global_group = stage_gbase + (old_pair // GROUP_PAIRS).to(tla.Int64)
                pv_group = old_pair // GROUP_PAIRS
                pv_gmax = tla.make_tensor(
                    ub_group_max_ring_ptr
                    + ring_index(
                        pv_global_group,
                        GMAX_RING_SLOTS,
                    )
                    * TILE,
                    tla.make_layout(tla.make_shape(TILE), tla.make_stride(1)),
                )
                # Issue QK before an old V DMA can block the ready K's
                # MTE1 reader. Their L1 and L0 operand ranges are disjoint.
                with tla.cube():
                    if issue != 0:
                        _qk_compute_only(
                            global_clock,
                            qk_a0,
                            qk_a1,
                            l0b_qk,
                            qk_c0,
                            qk_c1,
                            l1k0_as_b,
                            l1ks0_as_b,
                            l1k1_as_b,
                            l1ks1_as_b,
                            k_slot0,
                            k_slot1,
                            qk_l0,
                            qk_acc0,
                            qk_acc1,
                            ub_score_ptr,
                            p_ready0,
                            p_ready1,
                            qk_ready0,
                            qk_ready1,
                            cur_task,
                            cur_local,
                            cur_total,
                            cur_active,
                            cur_qrows,
                            cur_kvlen,
                            cfg,
                            indices,
                            eff,
                            k_ptr,
                            ks,
                            l1k0,
                            l1k1,
                            l1ks_ptr,
                            next_task,
                            counts,
                            qlens,
                            klens,
                        )
                # The selected blocks may be nonadjacent in GM.
                # Gather both only when each contributes a full
                # K128; the old route below keeps every tail case.
                pair_v_batched = 0
                v_slot = (pv_global % tla.Int64(4)).to(tla.Int32)
                l1v_slot_ptr = l1v_ptr + v_slot * TILE * PAIR_ROWS
                l1vs_slot_ptr = l1vs_ptr + v_slot * TILE * 2 * SCALE_GROUPS
                l1v_slot = tla.make_tensor(
                    l1v_slot_ptr,
                    tla.make_layout_with_tag((TILE, PAIR_ROWS), tla.Float8E4M3FN, tla.arch.nZ),
                )
                first_tile = old_pair * 2
                second_tile = first_tile + 1
                if second_tile < active_total:
                    first_block = indices[index_row_base + (first_tile // kv_parts).to(tla.Int64)]
                    second_block = indices[index_row_base + (second_tile // kv_parts).to(tla.Int64)]
                    first_part = first_tile % kv_parts
                    second_part = second_tile % kv_parts
                    first_start = first_block * cfg.block_y + first_part * TILE
                    second_start = second_block * cfg.block_y + second_part * TILE
                    first_part_rows = cfg.block_y - first_part * TILE
                    second_part_rows = cfg.block_y - second_part * TILE
                    if (
                        first_start + TILE <= kv_len
                        and second_start + TILE <= kv_len
                        and first_part_rows >= TILE
                        and second_part_rows >= TILE
                        and second_start > first_start
                    ):
                        pair_v_batched = 1
                first_pv = old_pair % GROUP_PAIRS == 0
                last_pv = old_pair % GROUP_PAIRS == GROUP_PAIRS - 1 or old_pair + 1 == pair_total
                with tla.cube():
                    if pair_v_batched == 0:
                        access_slot_mutex(v_slot, v_slots, tla.pipes.MTE2, True)
                        stream_records[224 + v_slot] = tla.Int64(TILE)
                        # Assemble both K128 halves in a single paired
                        # V slot; missing keys stay zero with unit scale.
                        l1v_slot.fill(0)
                        v_padding_scale = tla.make_tensor(
                            l1vs_slot_ptr,
                            tla.make_layout_with_tag(
                                (TILE, PV_SCALE_GROUPS),
                                tla.Float8E8M0,
                                tla.arch.zZMxScale,
                            ),
                        )
                        v_padding_scale.fill(1.0)
                        # Preserve zero/one padding and join both disjoint fills before valid copies.
                        mutex_handoff(l1_fill, tla.pipes.MTE2, tla.pipes.SCALAR)
                        for pv_half in tla.range(2):
                            old_tile = old_pair * 2 + pv_half
                            if old_tile < active_total:
                                original_v = indices[index_row_base + (old_tile // kv_parts).to(tla.Int64)]
                                part_v = old_tile % kv_parts
                                k_start_v = original_v * cfg.block_y + part_v * TILE
                                k_rows_v = kv_len - k_start_v
                                if k_rows_v > TILE:
                                    k_rows_v = TILE
                                part_rows_v = cfg.block_y - part_v * TILE
                                if k_rows_v > part_rows_v:
                                    k_rows_v = part_rows_v
                                gm_vt = tla.make_tensor(
                                    v_ptr + (kv_head_base + k_start_v.to(tla.Int64)) * tla.Int64(TILE),
                                    tla.make_layout(
                                        tla.make_shape(TILE, k_rows_v),
                                        tla.make_stride(1, TILE),
                                        layoutTag=tla.arch.ColumnMajor,
                                    ),
                                )
                                tla.copy(
                                    tla.get_tile(
                                        l1v_slot,
                                        tla.make_coord(0, pv_half * TILE),
                                        tla.make_shape(TILE, k_rows_v),
                                    ),
                                    gm_vt,
                                )
                                v_scale_rows = (k_rows_v + GROUP - 1) // GROUP
                                copy_v_scale_half_k256(
                                    vs_original_ptr
                                    + (
                                        (batch * cfg.nkv + kv_head).to(tla.Int64) * v_scale_groups
                                        + (k_start_v // 64).to(tla.Int64)
                                    )
                                    * tla.Int64(TILE * 2),
                                    tla.recast_ptr(l1vs_slot_ptr, dtype=tla.UInt8),
                                    pv_half,
                                    v_scale_rows,
                                )
                        access_slot_mutex(v_slot, v_slots, tla.pipes.MTE2, False)
                    # QK uses disjoint L0 operands; full PV loads overlap its compute.
                    pv_l0.lock(pipe=tla.pipes.MTE1)
                    access_slot_mutex(v_slot, v_slots, tla.pipes.MTE1, True)
                    load_v_pair_half_to_l0a_m144(l1v_slot_ptr, l1vs_slot_ptr, l0a_pv_ptr)
                    access_slot_mutex(v_slot, v_slots, tla.pipes.MTE1, False)
                    pv_slot = ring_index(
                        pv_global,
                        PAIR_RING_SLOTS,
                    )
                    p_l1 = tla.make_tensor(
                        l1p_ptr + pv_slot * PAIR_ROWS * TILE,
                        tla.make_layout_with_tag((PAIR_ROWS, TILE), tla.Float8E4M3FN, tla.arch.zN),
                    )
                    ps_l1 = tla.make_tensor(
                        l1ps_ptr + pv_slot * TILE * PV_SCALE_GROUPS,
                        tla.make_layout_with_tag((PV_SCALE_GROUPS, TILE), tla.Float8E8M0, tla.arch.nNMxScale),
                    )
                    if old_pair % GROUP_PAIRS == 0:
                        tla.cross_core_wait_flag(pscale_ready0, tla.pipes.MTE1, aiv_id=0)
                        tla.cross_core_wait_flag(pscale_ready1, tla.pipes.MTE1, aiv_id=1)
                    load_p_pair_half_to_l0b(p_l1.ptr, ps_l1.ptr, l0b_pv_ptr)
                    pv_l0.unlock(pipe=tla.pipes.MTE1)
                    pv_l0.lock(pipe=tla.pipes.CUBE)
                    # The whole group accumulates into the same L0C tile.
                    if first_pv:
                        pv_acc.lock(pipe=tla.pipes.CUBE)
                        tla.mmad_mx(l0c_pv, l0a_pv_full, l0b_pv_full, init_c=True)
                    else:
                        tla.mmad_mx(l0c_pv, l0a_pv_full, l0b_pv_full, init_c=False)
                    pv_l0.unlock(pipe=tla.pipes.CUBE)
                if last_pv:
                    with tla.cube():
                        pv_acc.unlock(pipe=tla.pipes.CUBE)
                        pv_acc.lock(pipe=tla.pipes.FIX)
                        if pv_global_group > tla.Int64(0):
                            # Previous raw generation remains owned by both AIV merge pipelines.
                            tla.cross_core_wait_flag(group_done, tla.pipes.FIX, aiv_id=0)
                            tla.cross_core_wait_flag(group_done, tla.pipes.FIX, aiv_id=1)
                        # Keep the hardware copy geometry fixed
                        # even when only AIV0 owns valid Q rows.
                        # AIV1 still consumes its ready generation
                        # and acknowledges group completion below.
                        tla.copy(
                            ub_pv_fix_split,
                            l0c_pv,
                            tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_N),
                        )
                        # FIX completion returns L0C ownership independently of the AIV merge.
                        pv_acc.unlock(pipe=tla.pipes.FIX)
                        tla.cross_core_set_flag(pv_ready, tla.pipes.FIX, aiv_id=0)
                        tla.cross_core_set_flag(pv_ready, tla.pipes.FIX, aiv_id=1)
                    with tla.vector():
                        sub_pv = tla.arch.sub_block_idx()
                        if sub_pv == 0:
                            tla.cross_core_wait_flag(pv_ready, tla.pipes.VECTOR, aiv_id=0)
                        else:
                            tla.cross_core_wait_flag(pv_ready, tla.pipes.VECTOR, aiv_id=1)
                        if sub_pv * Q_ROWS_PER_AIV < q_rows:
                            pv_gmax_half = tla.make_tensor(
                                pv_gmax.ptr,
                                tla.make_layout(tla.make_shape(Q_ROWS_PER_AIV), tla.make_stride(1)),
                            )
                            if pv_group == 0:
                                merge_group_dq_q64(
                                    ub_pv,
                                    ub_acc,
                                    pv_gmax_half,
                                    ub_global_k,
                                    ub_global_sum,
                                    True,
                                )
                            else:
                                merge_group_dq_q64(
                                    ub_pv,
                                    ub_acc,
                                    pv_gmax_half,
                                    ub_global_k,
                                    ub_global_sum,
                                    False,
                                )
                        if old_pair + 1 == pair_total:
                            lse_slot = ring_index(pv_global, PAIR_DELAY + 1)
                            lse_m_snapshot = tla.make_tensor(
                                lse_exact_m_ring_ptr + lse_slot * 64,
                                tla.make_layout(tla.make_shape(64), tla.make_stride(1)),
                            )
                            lse_s_snapshot = tla.make_tensor(
                                lse_exact_s_ring_ptr + lse_slot * 64,
                                tla.make_layout(tla.make_shape(64), tla.make_stride(1)),
                            )
                            finish_group_dq_q64(
                                ub_acc,
                                ub_out_dq,
                                ub_out_qd,
                                ub_global_sum,
                                ub_lse,
                                out,
                                lse,
                                batch,
                                head,
                                q_start,
                                q_rows,
                                sub_pv,
                                cfg,
                                vector_order,
                                epilogue_scratch,
                                lse_m_snapshot,
                                lse_s_snapshot,
                            )
                        if sub_pv == 0:
                            tla.cross_core_set_flag(group_done, tla.pipes.VECTOR, aiv_id=0)
                        else:
                            tla.cross_core_set_flag(group_done, tla.pipes.VECTOR, aiv_id=1)
        if global_clock >= tla.Int64(PAIR_DELAY - 4):
            prefetch_global = global_clock - tla.Int64(PAIR_DELAY - 4)
            if prefetch_global < issued:
                prefetch_record_slot = (prefetch_global % tla.Int64(32)).to(tla.Int32)
                task = stream_records[prefetch_record_slot].to(tla.Int32)
                pair_clock = stream_records[1 * 32 + prefetch_record_slot].to(tla.Int32)
                active_total = stream_records[3 * 32 + prefetch_record_slot].to(tla.Int32)
                kv_len = stream_records[5 * 32 + prefetch_record_slot].to(tla.Int32)
                mask_row = task // q_parts
                head = (mask_row // cfg.cq) % cfg.nq
                batch = mask_row // (cfg.cq * cfg.nq)
                kv_head = head // (cfg.nq // cfg.nkv)
                kv_head_base = (batch * cfg.nkv + kv_head).to(tla.Int64) * tla.Int64(cfg.skv)
                index_row_base = mask_row.to(tla.Int64) * tla.Int64(cfg.row_cap)
                prefetch_pair = pair_clock
                prefetch_slot = (prefetch_global % tla.Int64(4)).to(tla.Int32)
                prefetch_tile0 = prefetch_pair * 2
                prefetch_tile1 = prefetch_tile0 + 1
                if prefetch_tile1 < active_total:
                    prefetch_block0 = indices[index_row_base + (prefetch_tile0 // kv_parts).to(tla.Int64)]
                    prefetch_block1 = indices[index_row_base + (prefetch_tile1 // kv_parts).to(tla.Int64)]
                    prefetch_part0 = prefetch_tile0 % kv_parts
                    prefetch_part1 = prefetch_tile1 % kv_parts
                    prefetch_start0 = prefetch_block0 * cfg.block_y + prefetch_part0 * TILE
                    prefetch_start1 = prefetch_block1 * cfg.block_y + prefetch_part1 * TILE
                    prefetch_rows0 = cfg.block_y - prefetch_part0 * TILE
                    prefetch_rows1 = cfg.block_y - prefetch_part1 * TILE
                    if (
                        prefetch_start0 + TILE <= kv_len
                        and prefetch_start1 + TILE <= kv_len
                        and prefetch_rows0 >= TILE
                        and prefetch_rows1 >= TILE
                        and prefetch_start1 > prefetch_start0
                    ):
                        with tla.cube():
                            v_base = kv_head_base * tla.Int64(TILE)
                            vs_base = (batch * cfg.nkv + kv_head).to(tla.Int64) * (v_scale_groups * tla.Int64(TILE * 2))
                            transfer_rows = tla.Int32(TILE)
                            if tla.const_expr(cfg.has_effective):
                                y0 = eff[
                                    (
                                        (batch * cfg.nq + head).to(tla.Int64) * tla.Int64(cfg.effective_blocks)
                                        + prefetch_block0.to(tla.Int64)
                                    )
                                    * tla.Int64(2)
                                    + tla.Int64(1)
                                ]
                                y1 = eff[
                                    (
                                        (batch * cfg.nq + head).to(tla.Int64) * tla.Int64(cfg.effective_blocks)
                                        + prefetch_block1.to(tla.Int64)
                                    )
                                    * tla.Int64(2)
                                    + tla.Int64(1)
                                ]
                                transfer_rows = pair_transfer_extent(y0, y1, TILE)
                            previous_extent = stream_records[224 + prefetch_slot].to(tla.Int32)
                            clear_rows = previous_extent - transfer_rows
                            access_slot_mutex(prefetch_slot, v_slots, tla.pipes.MTE2, True)
                            if clear_rows > 0:
                                # Clear exactly the newly invalid interval, then join the fill.
                                clear_v_pair_interval(
                                    tla.recast_ptr(l1v_ptr, dtype=tla.UInt8) + prefetch_slot * TILE * PAIR_ROWS,
                                    transfer_rows,
                                    clear_rows,
                                )
                                mutex_handoff(l1_fill, tla.pipes.MTE2, tla.pipes.SCALAR)
                            copy_v_pair_ndnum2(
                                tla.recast_ptr(v_ptr, dtype=tla.UInt8)
                                + v_base
                                + prefetch_start0.to(tla.Int64) * tla.Int64(TILE),
                                vs_original_ptr + vs_base + (prefetch_start0 // 64).to(tla.Int64) * tla.Int64(TILE * 2),
                                tla.recast_ptr(l1v_ptr, dtype=tla.UInt8) + prefetch_slot * TILE * PAIR_ROWS,
                                tla.recast_ptr(l1vs_ptr, dtype=tla.UInt8) + prefetch_slot * TILE * 2 * SCALE_GROUPS,
                                transfer_rows,
                                (prefetch_start1 - prefetch_start0).to(tla.Int64) * tla.Int64(TILE),
                                ((prefetch_start1 // 64) - (prefetch_start0 // 64)).to(tla.Int64) * tla.Int64(TILE * 2),
                            )
                            access_slot_mutex(prefetch_slot, v_slots, tla.pipes.MTE2, False)
                            stream_records[224 + prefetch_slot] = transfer_rows.to(tla.Int64)

        if global_clock >= tla.Int64(PAIR_DELAY - 1):
            announce_global = global_clock - tla.Int64(PAIR_DELAY - 1)
            if announce_global < issued:
                announce_local = stream_records[32 + (announce_global % tla.Int64(32)).to(tla.Int32)].to(tla.Int32)
                if announce_local % GROUP_PAIRS == 0:
                    with tla.vector():
                        # Old PVready -> VECTOR -> MTE3 -> new PSready.
                        # Both AIVs join even when this AIV owns no Q rows.
                        mutex_handoff(announce, tla.pipes.VECTOR, tla.pipes.MTE3)
                        if tla.arch.sub_block_idx() == 0:
                            tla.cross_core_set_flag(pscale_ready0, tla.pipes.MTE3, aiv_id=0)
                        else:
                            tla.cross_core_set_flag(pscale_ready1, tla.pipes.MTE3, aiv_id=1)
        if issue != 0:
            task = cur_task
            pair_clock = cur_local
            pair_total = cur_total
            active_total = cur_active
            q_rows = cur_qrows
            kv_len = cur_kvlen
            stage_gbase = cur_gbase
            mask_row = task // q_parts
            q_part = task % q_parts
            x_block = mask_row % cfg.cq
            head = (mask_row // cfg.cq) % cfg.nq
            batch = mask_row // (cfg.cq * cfg.nq)
            kv_head = head // (cfg.nq // cfg.nkv)
            q_start = x_block * cfg.block_x + q_part * TILE
            q_token_base = (batch * cfg.nq + head).to(tla.Int64) * tla.Int64(cfg.sq) + q_start.to(tla.Int64)
            kv_head_base = (batch * cfg.nkv + kv_head).to(tla.Int64) * tla.Int64(cfg.skv)
            index_row_base = mask_row.to(tla.Int64) * tla.Int64(cfg.row_cap)
            even_valid = tla.Int32(0)
            odd_valid = tla.Int32(0)
            current_even = pair_clock * 2
            current_odd = current_even + 1
            even_block = indices[index_row_base + (current_even // kv_parts).to(tla.Int64)]
            even_part = current_even % kv_parts
            even_start = even_block * cfg.block_y + even_part * TILE
            even_rows = kv_len - even_start
            if even_rows > TILE:
                even_rows = TILE
            even_part_rows = cfg.block_y - even_part * TILE
            if even_rows > even_part_rows:
                even_rows = even_part_rows
            even_valid = even_rows
            if tla.const_expr(cfg.has_effective):
                even_eff = eff[
                    ((batch * cfg.nq + head).to(tla.Int64) * tla.Int64(cfg.effective_blocks) + even_block.to(tla.Int64))
                    * tla.Int64(2)
                    + tla.Int64(1)
                ]
                if even_eff < even_valid:
                    even_valid = even_eff
                if even_valid < 0:
                    even_valid = 0
            odd_start = 0
            odd_rows = 0
            odd_valid = 0
            if current_odd < active_total:
                odd_block = indices[index_row_base + (current_odd // kv_parts).to(tla.Int64)]
                odd_part = current_odd % kv_parts
                odd_start = odd_block * cfg.block_y + odd_part * TILE
                odd_rows = kv_len - odd_start
                if odd_rows > TILE:
                    odd_rows = TILE
                odd_part_rows = cfg.block_y - odd_part * TILE
                if odd_rows > odd_part_rows:
                    odd_rows = odd_part_rows
                odd_valid = odd_rows
                if tla.const_expr(cfg.has_effective):
                    odd_eff = eff[
                        (
                            (batch * cfg.nq + head).to(tla.Int64) * tla.Int64(cfg.effective_blocks)
                            + odd_block.to(tla.Int64)
                        )
                        * tla.Int64(2)
                        + tla.Int64(1)
                    ]
                    if odd_eff < odd_valid:
                        odd_valid = odd_eff
                    if odd_valid < 0:
                        odd_valid = 0
            p_group = pair_clock // GROUP_PAIRS
            p_gmax = tla.make_tensor(
                ub_group_max_ring_ptr
                + ring_index(
                    cur_gbase + p_group.to(tla.Int64),
                    GMAX_RING_SLOTS,
                )
                * TILE,
                tla.make_layout(tla.make_shape(TILE), tla.make_stride(1)),
            )
            score_slot = (global_clock % tla.Int64(2)).to(tla.Int32)
            score_slot_ptr = ub_score_ptr + score_slot * TILE * TILE
            ub_score = tla.make_tensor(
                score_slot_ptr,
                tla.make_layout(tla.make_shape(TILE, TILE), tla.make_stride(TILE, 1)),
            )
            ub_p_phys = tla.make_tensor(
                tla.recast_ptr(ub_work_ptr, dtype=tla.Int8) + score_slot * TILE * TILE,
                tla.make_layout(tla.make_shape(TILE * TILE), tla.make_stride(1)),
            )
            with tla.cube():
                if global_clock < tla.Int64(PAIR_DELAY):
                    _qk_compute_only(
                        global_clock,
                        qk_a0,
                        qk_a1,
                        l0b_qk,
                        qk_c0,
                        qk_c1,
                        l1k0_as_b,
                        l1ks0_as_b,
                        l1k1_as_b,
                        l1ks1_as_b,
                        k_slot0,
                        k_slot1,
                        qk_l0,
                        qk_acc0,
                        qk_acc1,
                        ub_score_ptr,
                        p_ready0,
                        p_ready1,
                        qk_ready0,
                        qk_ready1,
                        cur_task,
                        cur_local,
                        cur_total,
                        cur_active,
                        cur_qrows,
                        cur_kvlen,
                        cfg,
                        indices,
                        eff,
                        k_ptr,
                        ks,
                        l1k0,
                        l1k1,
                        l1ks_ptr,
                        next_task,
                        counts,
                        qlens,
                        klens,
                    )
                if global_clock >= tla.Int64(PAIR_DELAY):
                    # Retained QKfront/FixDone/Pready feedback bounds
                    # the counted PslotFree credits by four.
                    tla.cross_core_set_flag(p_slot_free0, tla.pipes.MTE1, aiv_id=0)
                    tla.cross_core_set_flag(p_slot_free1, tla.pipes.MTE1, aiv_id=1)
            if tla.const_expr(cfg.lse_enabled):
                if pair_clock == 0:
                    with tla.vector():
                        with tla.vec.func(mode="simd"):
                            lse_exact_m.store(tla.full(float("-inf"), dtype=tla.Float32))
                            lse_exact_s.store(tla.full(0.0, dtype=tla.Float32))
            with tla.vector():
                access_slot_mutex(score_slot, p_bytes, tla.pipes.VECTOR, True)
                aiv = tla.arch.sub_block_idx()
                if aiv == 0:
                    if score_slot == 0:
                        tla.cross_core_wait_flag(qk_ready0, tla.pipes.VECTOR, aiv_id=0)
                    else:
                        tla.cross_core_wait_flag(qk_ready1, tla.pipes.VECTOR, aiv_id=0)
                else:
                    if score_slot == 0:
                        tla.cross_core_wait_flag(qk_ready0, tla.pipes.VECTOR, aiv_id=1)
                    else:
                        tla.cross_core_wait_flag(qk_ready1, tla.pipes.VECTOR, aiv_id=1)
                if pair_clock % GROUP_PAIRS == 0:
                    init_group_max(p_gmax)
                kg_slot = tla.make_tensor(
                    ub_kg_ring_ptr + ring_index(global_clock, KG_RING_SLOTS) * TILE * SCALE_GROUPS,
                    tla.make_layout(tla.make_shape(SCALE_GROUPS, TILE), tla.make_stride(TILE, 1)),
                )
                if tla.const_expr(cfg.lse_enabled):
                    mutex_handoff(vector_order, tla.pipes.VECTOR, tla.pipes.SCALAR)
                quantize_prepad_stateful_dynamicmax(
                    ub_score,
                    kg_slot,
                    p_gmax,
                    ub_p_phys,
                    ub_index,
                    even_valid,
                    odd_valid,
                    lse_exact_m,
                    lse_exact_s,
                    cfg.lse_enabled,
                )
                access_slot_mutex(score_slot, p_bytes, tla.pipes.VECTOR, False)
                access_slot_mutex(score_slot, p_bytes, tla.pipes.MTE3, True)
                if aiv == 0:
                    if global_clock >= tla.Int64(PAIR_DELAY):
                        tla.cross_core_wait_flag(p_slot_free0, tla.pipes.MTE3, aiv_id=0)
                    p_slot0 = ring_index(
                        global_clock,
                        PAIR_RING_SLOTS,
                    )
                    copy_ub_to_l1_bytes(
                        tla.recast_ptr(ub_p_phys.ptr, dtype=tla.UInt8),
                        tla.recast_ptr(l1p_ptr, dtype=tla.UInt8) + p_slot0 * PAIR_ROWS * TILE,
                        1,
                        16384 // 32,
                        0,
                        0,
                    )
                    if score_slot == 0:
                        tla.cross_core_set_flag(p_ready0, tla.pipes.MTE3, aiv_id=0)
                    else:
                        tla.cross_core_set_flag(p_ready1, tla.pipes.MTE3, aiv_id=0)
                else:
                    if global_clock >= tla.Int64(PAIR_DELAY):
                        tla.cross_core_wait_flag(p_slot_free1, tla.pipes.MTE3, aiv_id=1)
                    p_slot1 = ring_index(
                        global_clock,
                        PAIR_RING_SLOTS,
                    )
                    copy_ub_to_l1_bytes(
                        tla.recast_ptr(ub_p_phys.ptr, dtype=tla.UInt8),
                        tla.recast_ptr(l1p_ptr, dtype=tla.UInt8) + p_slot1 * PAIR_ROWS * TILE + 16384,
                        1,
                        16384 // 32,
                        0,
                        0,
                    )
                    if score_slot == 0:
                        tla.cross_core_set_flag(p_ready0, tla.pipes.MTE3, aiv_id=1)
                    else:
                        tla.cross_core_set_flag(p_ready1, tla.pipes.MTE3, aiv_id=1)
                access_slot_mutex(score_slot, p_bytes, tla.pipes.MTE3, False)
            if tla.const_expr(cfg.lse_enabled):
                if pair_clock + 1 == pair_total:
                    producer_lse_slot = ring_index(global_clock, PAIR_DELAY + 1)
                    producer_lse_m_snapshot = tla.make_tensor(
                        lse_exact_m_ring_ptr + producer_lse_slot * 64,
                        tla.make_layout(tla.make_shape(64), tla.make_stride(1)),
                    )
                    producer_lse_s_snapshot = tla.make_tensor(
                        lse_exact_s_ring_ptr + producer_lse_slot * 64,
                        tla.make_layout(tla.make_shape(64), tla.make_stride(1)),
                    )
                    with tla.vector():
                        mutex_handoff(vector_order, tla.pipes.VECTOR, tla.pipes.SCALAR)
                        with tla.vec.func(mode="simd"):
                            producer_lse_m_snapshot.store(lse_exact_m.load())
                            producer_lse_s_snapshot.store(lse_exact_s.load())
            if pair_clock % GROUP_PAIRS == GROUP_PAIRS - 1 or pair_clock + 1 == pair_total:
                scale_global = global_clock
                scale_end = pair_clock
                scale_group = pair_clock // GROUP_PAIRS
                scale_start = scale_group * GROUP_PAIRS
                scale_gmax = p_gmax
                with tla.vector():
                    ps_count = scale_end - scale_start + 1
                    ps_group_global = scale_global - scale_end.to(tla.Int64) + scale_start.to(tla.Int64)
                    ps_kg_start = ring_index(ps_group_global, KG_RING_SLOTS)
                    epilogue_scratch.lock(pipe=tla.pipes.VECTOR)
                    make_pscale_batch_q64(
                        ub_kg_ring_ptr,
                        scale_gmax,
                        ub_ps_ptr,
                        ps_count,
                        ps_kg_start,
                    )
                    # Each AIV contributes eight 64-byte stripes
                    # per paired PS slot, with 64-byte gaps.
                    # Consecutive pairs form one strided batch;
                    # split once at the nine-pair ring wrap.
                    ps_sub = tla.arch.sub_block_idx()
                    ps_start_slot = ring_index(ps_group_global, PAIR_RING_SLOTS)
                    ps_fit = PAIR_RING_SLOTS - ps_start_slot
                    ps_first_count = ps_count
                    if ps_first_count > ps_fit:
                        ps_first_count = ps_fit
                    ps_second_count = ps_count - ps_first_count
                    epilogue_scratch.unlock(pipe=tla.pipes.VECTOR)
                    epilogue_scratch.lock(pipe=tla.pipes.MTE3)
                    copy_ub_to_l1_bytes(
                        tla.recast_ptr(ub_ps.ptr, dtype=tla.UInt8),
                        tla.recast_ptr(l1ps_ptr, dtype=tla.UInt8)
                        + ps_start_slot * TILE * PV_SCALE_GROUPS
                        + ps_sub * 512,
                        ps_first_count,
                        512 // 32,
                        0,
                        512 // 32,
                    )
                    if ps_second_count > 0:
                        copy_ub_to_l1_bytes(
                            tla.recast_ptr(ub_ps.ptr, dtype=tla.UInt8) + ps_first_count * TILE * SCALE_GROUPS,
                            tla.recast_ptr(l1ps_ptr, dtype=tla.UInt8) + ps_sub * 512,
                            ps_second_count,
                            512 // 32,
                            0,
                            512 // 32,
                        )
                    epilogue_scratch.unlock(pipe=tla.pipes.MTE3)
                    mutex_event(epilogue_scratch, tla.pipes.VECTOR)
        if issue != 0:
            issued = issued + tla.Int64(1)
            cur_local = cur_local + 1
            if cur_local == cur_total:
                have_current = tla.Int32(0)
        global_clock = global_clock + tla.Int64(1)
    with tla.cube():
        if issued > tla.Int64(0):
            for final_p_offset in tla.range(2):
                final_p_pair = issued - tla.Int64(2) + final_p_offset.to(tla.Int64)
                if final_p_pair >= tla.Int64(0):
                    final_score_slot = (final_p_pair % tla.Int64(2)).to(tla.Int32)
                    if final_score_slot == 0:
                        tla.cross_core_wait_flag(p_ready0, tla.pipes.FIX, aiv_id=0)
                        tla.cross_core_wait_flag(p_ready0, tla.pipes.FIX, aiv_id=1)
                    else:
                        tla.cross_core_wait_flag(p_ready1, tla.pipes.FIX, aiv_id=0)
                        tla.cross_core_wait_flag(p_ready1, tla.pipes.FIX, aiv_id=1)
            tla.cross_core_wait_flag(group_done, tla.pipes.FIX, aiv_id=0)
            tla.cross_core_wait_flag(group_done, tla.pipes.FIX, aiv_id=1)


__all__ = ["block_sparse_attention"]
