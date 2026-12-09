# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Standalone Ascend950 BSND D64/96/128 forward kernel.

QK/PV tiling, buffers and synchronization derive from the official
flash_attention_infer example and are defined locally.
The two-QK lookahead and three P/alpha stages operate on *active ordinals*;
physical KV indices are used only for data and callback coordinates.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import catlass.tla as tla

from .block_sparsity import _FULL_BLOCK, _PARTIAL_BLOCK
from .cube_stages import PRE_LAUNCH, _pv_mmad, _qk_mmad
from .modifiers import SCORE_PITCH
from .seqlen_info import create_seqlen_info

from .softmax import (
    output_empty_row,
    output_update_tile,
    online_softmax_tile,
)

DTYPE_S = tla.Float32
DTYPE_OTMP = tla.Float32
DTYPE_ACC = tla.Float32
L0_TILE_M = 128
L0_TILE_N = 128
L0_TILE_K = 128


@dataclass
class _QueryTile:
    curBatch: tla.Int32
    qHeadIdx: tla.Int32
    qSTileIdx: tla.Int32
    q_offset: tla.Numeric
    k_offset: tla.Numeric
    v_offset: tla.Numeric
    rowNum: tla.Int32


@tla.jit
def _head_offset(batch, head, batches, heads, batch_stride, head_stride):
    """Offset to sequence row zero, in elements relative to the view's data_ptr."""
    # Singleton dimensions can carry arbitrary unused strides.
    b_step = batch_stride if batches > 1 else 0
    h_step = head_stride if heads > 1 else 0
    if tla.const_expr((batches - 1) * b_step + (heads - 1) * h_step > 0x7FFFFFFF):
        return tla.Int64(batch) * tla.Int64(b_step) + tla.Int64(head) * tla.Int64(h_step)
    return batch * b_step + head * h_step


@tla.jit
def _sparse_block(sparse_tensors, ordinal, partial_count, partial_base, full_base):
    """Map one continuous partial-then-full ordinal for both QK and delayed PV."""
    physical_index = tla.as_numeric(0)
    block_kind = tla.as_numeric(_FULL_BLOCK)
    if tla.const_expr(sparse_tensors[1] is not None):
        if tla.const_expr(sparse_tensors[3] is not None):
            if ordinal < partial_count:
                physical_index = sparse_tensors[1][partial_base + ordinal]
                block_kind = _PARTIAL_BLOCK
            else:
                physical_index = sparse_tensors[3][full_base + (ordinal - partial_count)]
        else:
            physical_index = sparse_tensors[1][partial_base + ordinal]
            block_kind = _PARTIAL_BLOCK
    elif tla.const_expr(sparse_tensors[3] is not None):
        physical_index = sparse_tensors[3][full_base + ordinal]
    return physical_index, block_kind


@tla.jit
def _declare_events():
    sync = SimpleNamespace()
    # --- L1->L0 完成 -> GM->L1 可开始 ---
    sync.q_l0a_ready_l1 = tla.flag("l0a_ready_l1", tla.pipes.MTE1, tla.pipes.MTE2)
    sync.k_l0b_ready_l1_0 = tla.flag("k_l0b_ready_l1_0", tla.pipes.MTE1, tla.pipes.MTE2)
    sync.k_l0b_ready_l1_1 = tla.flag("k_l0b_ready_l1_1", tla.pipes.MTE1, tla.pipes.MTE2)
    sync.v_l0b_ready_l1_0 = tla.flag("v_l0b_ready_l1_0", tla.pipes.MTE1, tla.pipes.MTE2)
    sync.v_l0b_ready_l1_1 = tla.flag("v_l0b_ready_l1_1", tla.pipes.MTE1, tla.pipes.MTE2)

    # --- CUBE MMAD 完成 -> L1->L0 可开始 ---
    sync.mmad_ready_l0a_0 = tla.flag("mmad_ready_l0a_0", tla.pipes.CUBE, tla.pipes.MTE1)
    sync.mmad_ready_l0a_1 = tla.flag("mmad_ready_l0a_1", tla.pipes.CUBE, tla.pipes.MTE1)
    sync.mmad_ready_l0b_0 = tla.flag("mmad_ready_l0b_0", tla.pipes.CUBE, tla.pipes.MTE1)
    sync.mmad_ready_l0b_1 = tla.flag("mmad_ready_l0b_1", tla.pipes.CUBE, tla.pipes.MTE1)

    # --- FIX (L0C->UB) 完成 -> CUBE 可开始 ---
    sync.fix_ready_mmad_0 = tla.flag("fix_ready_mmad_0", tla.pipes.FIX, tla.pipes.CUBE)
    sync.fix_ready_mmad_1 = tla.flag("fix_ready_mmad_1", tla.pipes.FIX, tla.pipes.CUBE)
    sync.fix_ready_mmad_2 = tla.flag("fix_ready_mmad_2", tla.pipes.FIX, tla.pipes.CUBE)
    sync.fix_ready_mmad_3 = tla.flag("fix_ready_mmad_3", tla.pipes.FIX, tla.pipes.CUBE)
    # --- GM->L1 加载完成 -> L1->L0 可开始 ---
    sync.q_l1_ready_l0 = tla.flag("q_l1_ready_l0", tla.pipes.MTE2, tla.pipes.MTE1)
    sync.k_l1_ready_l0_0 = tla.flag("k_l1_ready_l0_0", tla.pipes.MTE2, tla.pipes.MTE1)
    sync.k_l1_ready_l0_1 = tla.flag("k_l1_ready_l0_1", tla.pipes.MTE2, tla.pipes.MTE1)
    sync.v_l1_ready_l0_0 = tla.flag("v_l1_ready_l0_0", tla.pipes.MTE2, tla.pipes.MTE1)
    sync.v_l1_ready_l0_1 = tla.flag("v_l1_ready_l0_1", tla.pipes.MTE2, tla.pipes.MTE1)

    # --- L1->L0 完成 -> CUBE 可开始 ---
    sync.l0a_ready_mmad_0 = tla.flag("l0a_ready_mmad_0", tla.pipes.MTE1, tla.pipes.CUBE)
    sync.l0a_ready_mmad_1 = tla.flag("l0a_ready_mmad_1", tla.pipes.MTE1, tla.pipes.CUBE)
    sync.l0b_ready_mmad_0 = tla.flag("l0b_ready_mmad_0", tla.pipes.MTE1, tla.pipes.CUBE)
    sync.l0b_ready_mmad_1 = tla.flag("l0b_ready_mmad_1", tla.pipes.MTE1, tla.pipes.CUBE)

    # --- CUBE MMAD 完成 -> FIX (L0C -> UB) 可开始 ---
    sync.mmad_ready_fix_0 = tla.flag("mmad_ready_fix_0", tla.pipes.CUBE, tla.pipes.FIX)
    sync.mmad_ready_fix_1 = tla.flag("mmad_ready_fix_1", tla.pipes.CUBE, tla.pipes.FIX)
    sync.mmad_ready_fix_2 = tla.flag("mmad_ready_fix_2", tla.pipes.CUBE, tla.pipes.FIX)
    sync.mmad_ready_fix_3 = tla.flag("mmad_ready_fix_3", tla.pipes.CUBE, tla.pipes.FIX)

    # --- softmax
    sync.mte3_ready_softmax_0 = tla.flag("mte3_ready_softmax_0", tla.pipes.MTE3, tla.pipes.VECTOR)
    sync.mte3_ready_softmax_1 = tla.flag("mte3_ready_softmax_1", tla.pipes.MTE3, tla.pipes.VECTOR)
    # --- rescale
    sync.mte3_ready_rescale = tla.flag("mte3_ready_rescale", tla.pipes.MTE3, tla.pipes.VECTOR)

    sync.p_ub_ready_l1_0 = tla.flag("p_ub_ready_l1_0", tla.pipes.VECTOR, tla.pipes.MTE3)
    sync.p_ub_ready_l1_1 = tla.flag("p_ub_ready_l1_1", tla.pipes.VECTOR, tla.pipes.MTE3)

    sync.mm1_ready_sm_0 = tla.cross_flag("mm1_ready_sm_0")
    sync.mm1_ready_sm_1 = tla.cross_flag("mm1_ready_sm_1")

    sync.mm2_ready_re_0 = tla.cross_flag("mm2_ready_re_0")
    sync.mm2_ready_re_1 = tla.cross_flag("mm2_ready_re_1")

    sync.sm_ready_mm2_0 = tla.cross_flag("sm_ready_mm2_0")
    sync.sm_ready_mm2_1 = tla.cross_flag("sm_ready_mm2_1")
    sync.sm_ready_mm2_2 = tla.cross_flag("sm_ready_mm2_2")
    return sync


@tla.jit
def _allocate_buffers(dtype, with_lse: tla.Constexpr[bool]):
    bufs = SimpleNamespace()
    # 片上内存分配
    bufs.l1Q_ptrs = [
        tla.allocate(128 * 128, dtype, tla.AddressSpace.l1, 512),
    ]
    bufs.l1K_ptrs = [
        tla.allocate(128 * 128, dtype, tla.AddressSpace.l1, 512),
        tla.allocate(128 * 128, dtype, tla.AddressSpace.l1, 512),
    ]
    bufs.l1P_ptrs = [
        tla.allocate(128 * 128, dtype, tla.AddressSpace.l1, 512),
        tla.allocate(128 * 128, dtype, tla.AddressSpace.l1, 512),
        tla.allocate(128 * 128, dtype, tla.AddressSpace.l1, 512),
    ]
    bufs.l1V_ptrs = [
        tla.allocate(128 * 128, dtype, tla.AddressSpace.l1, 512),
        tla.allocate(128 * 128, dtype, tla.AddressSpace.l1, 512),
    ]

    bufs.l0a_ptrs = [
        tla.allocate(L0_TILE_M * L0_TILE_K, dtype, tla.AddressSpace.l0a, 512),
        tla.allocate(L0_TILE_M * L0_TILE_K, dtype, tla.AddressSpace.l0a, 512),
    ]
    bufs.l0b_ptrs = [
        tla.allocate(L0_TILE_K * L0_TILE_N, dtype, tla.AddressSpace.l0b, 512),
        tla.allocate(L0_TILE_K * L0_TILE_N, dtype, tla.AddressSpace.l0b, 512),
    ]
    bufs.l0c_ptrs = [
        tla.allocate(L0_TILE_M * L0_TILE_N, DTYPE_ACC, tla.AddressSpace.l0c, 1024),
        tla.allocate(L0_TILE_M * L0_TILE_N, DTYPE_ACC, tla.AddressSpace.l0c, 1024),
        tla.allocate(L0_TILE_M * L0_TILE_N, DTYPE_ACC, tla.AddressSpace.l0c, 1024),
        tla.allocate(L0_TILE_M * L0_TILE_N, DTYPE_ACC, tla.AddressSpace.l0c, 1024),
    ]

    bufs.ubS_ptrs = [
        tla.allocate(SCORE_PITCH * 128, DTYPE_S, tla.AddressSpace.ub, 256),
        tla.allocate(SCORE_PITCH * 128, DTYPE_S, tla.AddressSpace.ub, 256),
    ]
    bufs.ubP_ptrs = [
        tla.allocate((128 // 2 + 1) * 128, dtype, tla.AddressSpace.ub, 256),
        tla.allocate((128 // 2 + 1) * 128, dtype, tla.AddressSpace.ub, 256),
    ]
    bufs.ubOTmp_ptrs = [
        tla.allocate(128 // 2 * 128, DTYPE_OTMP, tla.AddressSpace.ub, 256),
        tla.allocate(128 // 2 * 128, DTYPE_OTMP, tla.AddressSpace.ub, 256),
    ]

    # O 累加器 + 行统计标量
    bufs.ubO_ptr = tla.allocate(128 // 2 * 128, DTYPE_OTMP, tla.AddressSpace.ub, 256)
    bufs.ubO16_ptr = tla.recast_ptr(bufs.ubO_ptr, dtype=dtype)
    bufs.expMax_ptrs = [
        tla.allocate(128 // 2, tla.Float32, tla.AddressSpace.ub, 256),
        tla.allocate(128 // 2, tla.Float32, tla.AddressSpace.ub, 256),
        tla.allocate(128 // 2, tla.Float32, tla.AddressSpace.ub, 256),
    ]
    bufs.lastMax_ptr = tla.allocate(128 // 2, tla.Float32, tla.AddressSpace.ub, 256)
    bufs.lastSum_ptr = tla.allocate(128 // 2, tla.Float32, tla.AddressSpace.ub, 256)

    if tla.const_expr(with_lse):
        bufs.lse_ub_ptr = tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256)
    else:
        bufs.lse_ub_ptr = None
    return bufs


@tla.jit
def _write_output(sync, bufs, tile, attention_out, shape, lse):
    final_subIdxEff = tla.arch.sub_block_idx()
    final_m = max(0, min(64, tile.rowNum - final_subIdxEff * 64))
    tla.wait_flag(sync.mte3_ready_rescale)
    if final_m > 0:
        final_out_layout = tla.make_layout(tla.make_shape(final_m, 128), tla.make_stride(128, 1))
        final_packed_output = tla.make_tensor(bufs.ubO16_ptr, final_out_layout)
        tla.set_flag(sync.p_ub_ready_l1_0)
        tla.wait_flag(sync.p_ub_ready_l1_0)
        output_row = tile.qSTileIdx * 128 + final_subIdxEff * 64
        output_stride = shape.q_heads * shape.head_dim
        if tla.const_expr((shape.q_len - 1) * output_stride > 0x7FFFFFFF):
            output_row = tla.Int64(output_row)
        output_base = _head_offset(
            tile.curBatch,
            tile.qHeadIdx,
            shape.batch,
            shape.q_heads,
            shape.q_len * output_stride,
            shape.head_dim,
        )
        final_gm_out = tla.make_tensor(
            attention_out.ptr + output_base + output_row * output_stride,
            tla.make_layout(
                tla.make_shape(final_m, shape.head_dim),
                tla.make_stride(output_stride, 1),
            ),
        )
        final_packed_valid = tla.tile_view(
            final_packed_output,
            tla.make_shape(final_m, shape.head_dim),
            tla.make_coord(0, 0),
        )
        tla.copy(final_gm_out, final_packed_valid)
        if tla.const_expr(lse is not None):
            final_lse_layout = tla.make_layout(tla.make_shape(final_m), tla.make_stride(1))
            lse_base = _head_offset(
                tile.curBatch,
                tile.qHeadIdx,
                shape.batch,
                shape.q_heads,
                shape.q_heads * shape.q_len,
                shape.q_len,
            )
            final_gm_lse = tla.make_tensor(
                lse.ptr + lse_base + output_row,
                final_lse_layout,
            )
            tla.copy(final_gm_lse, tla.make_tensor(bufs.lse_ub_ptr, final_lse_layout))
    tla.set_flag(sync.mte3_ready_rescale)


@tla.jit
def _score_and_softmax(
    sync,
    bufs,
    tile,
    ubSBufId,
    l1PBufId,
    ubS_ptr,
    mods,
    gatheredKvSTileIdx,
    shape,
    block_kind,
    full_window,
    validIdx,
    kvSTileSizeAct,
    DTYPE_P,
    l1PTensorTla,
):
    subIdxEff = tla.arch.sub_block_idx()
    m = max(0, min(64, tile.rowNum - subIdxEff * 64))
    if ubSBufId == 0:
        tla.cross_core_wait_flag(sync.mm1_ready_sm_0, tla.pipes.VECTOR)
        tla.wait_flag(sync.mte3_ready_softmax_0)
    else:
        tla.cross_core_wait_flag(sync.mm1_ready_sm_1, tla.pipes.VECTOR)
        tla.wait_flag(sync.mte3_ready_softmax_1)
    if m > 0:
        ubP_ptr = bufs.ubP_ptrs[0] if ubSBufId == 0 else bufs.ubP_ptrs[1]
        expMax_ptr = (
            bufs.expMax_ptrs[0] if l1PBufId == 0 else (bufs.expMax_ptrs[1] if l1PBufId == 1 else bufs.expMax_ptrs[2])
        )
        ub_s = tla.make_tensor(ubS_ptr, tla.make_layout(tla.make_shape(128, 64), tla.make_stride(SCORE_PITCH, 1)))
        ub_p = tla.make_tensor(ubP_ptr, tla.make_layout(tla.make_shape(129, 64), tla.make_stride(64, 1)))
        packed = tla.make_tensor_like(ubP_ptr, ub_p, tla.arch.zNUnAlign)
        state_layout = tla.make_layout(tla.make_shape(64), tla.make_stride(1))
        running_max = tla.make_tensor(bufs.lastMax_ptr, state_layout)
        running_sum = tla.make_tensor(bufs.lastSum_ptr, state_layout)
        alpha = tla.make_tensor(expMax_ptr, state_layout)
        positions = (tile.qSTileIdx * 128 + subIdxEff * 64, gatheredKvSTileIdx * 128, tile.curBatch, tile.qHeadIdx)
        args = (
            ub_s,
            packed,
            running_max,
            running_sum,
            alpha,
            validIdx == 0,
            m,
            kvSTileSizeAct,
            DTYPE_P,
            positions,
            mods,
        )
        if tla.const_expr(full_window is not None):
            k_lo = gatheredKvSTileIdx * 128
            k_hi = k_lo + (kvSTileSizeAct - 1)
            if (k_lo >= full_window[0]) & (k_hi <= full_window[1]):
                online_softmax_tile(*args, mask_mod=None)
            else:
                online_softmax_tile(*args, mask_mod=None, apply_window=True)
        elif mods.mask_mod is not None and block_kind == _PARTIAL_BLOCK:
            online_softmax_tile(*args, mask_mod=mods.mask_mod)
        else:
            online_softmax_tile(*args, mask_mod=None)
        if ubSBufId == 0:
            tla.set_flag(sync.p_ub_ready_l1_0)
            tla.wait_flag(sync.p_ub_ready_l1_0)
        else:
            tla.set_flag(sync.p_ub_ready_l1_1)
            tla.wait_flag(sync.p_ub_ready_l1_1)
    if ubSBufId == 0:
        tla.cross_core_set_flag(sync.mm1_ready_sm_0, tla.pipes.VECTOR)
    else:
        tla.cross_core_set_flag(sync.mm1_ready_sm_1, tla.pipes.VECTOR)
    if l1PBufId == 0:
        tla.cross_core_wait_flag(sync.sm_ready_mm2_0, tla.pipes.MTE3)
    elif l1PBufId == 1:
        tla.cross_core_wait_flag(sync.sm_ready_mm2_1, tla.pipes.MTE3)
    else:
        tla.cross_core_wait_flag(sync.sm_ready_mm2_2, tla.pipes.MTE3)
    if m > 0:
        ubP_copy_ptr = bufs.ubP_ptrs[0] if ubSBufId == 0 else bufs.ubP_ptrs[1]
        p_copy_source = tla.make_tensor(
            ubP_copy_ptr,
            tla.make_layout(tla.make_shape(129, 64), tla.make_stride(64, 1)),
        )
        p_copy_source_zn = tla.make_tensor_like(ubP_copy_ptr, p_copy_source, tla.arch.zNUnAlign)
        p_copy_tile = tla.tile_view(
            p_copy_source_zn,
            tla.make_shape(kvSTileSizeAct, 64),
            tla.make_coord(0, 0),
        )
        l1P_tile = tla.tile_view(
            l1PTensorTla,
            tla.make_shape(kvSTileSizeAct, 64),
            tla.make_coord(0, subIdxEff),
        )
        tla.copy(l1P_tile, p_copy_tile)
    if ubSBufId == 0:
        tla.set_flag(sync.mte3_ready_softmax_0)
    else:
        tla.set_flag(sync.mte3_ready_softmax_1)
    if l1PBufId == 0:
        tla.cross_core_set_flag(sync.sm_ready_mm2_0, tla.pipes.MTE3)
    elif l1PBufId == 1:
        tla.cross_core_set_flag(sync.sm_ready_mm2_1, tla.pipes.MTE3)
    else:
        tla.cross_core_set_flag(sync.sm_ready_mm2_2, tla.pipes.MTE3)


@tla.jit
def _rescale(
    sync,
    bufs,
    tile,
    ubOTmpBufId,
    l1PBufIdDe,
    ubOTmp_ptr,
    lse,
    pv_ordinal,
    kvSLoopNum,
    shape,
    output_dtype,
):
    re_subIdxEff = tla.arch.sub_block_idx()
    re_m = max(0, min(64, tile.rowNum - re_subIdxEff * 64))
    if ubOTmpBufId == 0:
        tla.cross_core_wait_flag(sync.mm2_ready_re_0, tla.pipes.VECTOR)
    else:
        tla.cross_core_wait_flag(sync.mm2_ready_re_1, tla.pipes.VECTOR)
    tla.wait_flag(sync.mte3_ready_rescale)
    if re_m > 0:
        expMax_ptrDe = (
            bufs.expMax_ptrs[0]
            if l1PBufIdDe == 0
            else (bufs.expMax_ptrs[1] if l1PBufIdDe == 1 else bufs.expMax_ptrs[2])
        )
        re_out_layout = tla.make_layout(tla.make_shape(re_m, 128), tla.make_stride(128, 1))
        re_state_layout = tla.make_layout(tla.make_shape(64), tla.make_stride(1))
        re_pv_ub = tla.make_tensor(ubOTmp_ptr, re_out_layout)
        re_output_ub = tla.make_tensor(bufs.ubO_ptr, re_out_layout)
        re_alpha = tla.make_tensor(expMax_ptrDe, re_state_layout)
        re_running_max = tla.make_tensor(bufs.lastMax_ptr, re_state_layout)
        re_running_sum = tla.make_tensor(bufs.lastSum_ptr, re_state_layout)
        re_lse_ub = None
        if tla.const_expr(lse is not None):
            re_lse_ub = tla.make_tensor(bufs.lse_ub_ptr, re_state_layout)
        output_update_tile(
            re_pv_ub,
            re_output_ub,
            re_alpha,
            re_running_max,
            re_running_sum,
            re_lse_ub,
            re_m,
            pv_ordinal,
            kvSLoopNum,
            tla.make_tensor(bufs.ubO16_ptr, re_out_layout),
            output_dtype,
            shape.head_dim,
        )
    if ubOTmpBufId == 0:
        tla.cross_core_set_flag(sync.mm2_ready_re_0, tla.pipes.VECTOR)
    else:
        tla.cross_core_set_flag(sync.mm2_ready_re_1, tla.pipes.VECTOR)
    tla.set_flag(sync.mte3_ready_rescale)


@tla.kernel
def flex_attention_kernel(
    query: tla.Tensor,
    key: tla.Tensor,
    value: tla.Tensor,
    attention_out: tla.Tensor,
    lse,
    sparse_tensors,
    aux_tensors,
    aux_scalars,
    batch: tla.Constexpr[int],
    q_heads: tla.Constexpr[int],
    kv_heads: tla.Constexpr[int],
    q_len: tla.Constexpr[int],
    kv_len: tla.Constexpr[int],
    scale: tla.Constexpr[float],
    is_fp16: tla.Constexpr[bool],
    mask_mod: tla.Constexpr,
    score_mod: tla.Constexpr,
    window_left: tla.Constexpr,
    window_right: tla.Constexpr,
    mask_uses_simd: tla.Constexpr[bool],
    score_uses_simd: tla.Constexpr[bool],
    head_dim: tla.Constexpr[int],
    sparse_strides: tla.Constexpr,
    input_strides: tla.Constexpr,
) -> None:
    if tla.const_expr(is_fp16):
        DTYPE_Q = tla.Float16
        DTYPE_P = tla.Float16
    else:
        DTYPE_Q = tla.BFloat16
        DTYPE_P = tla.BFloat16
    q_batch_stride, qSOffset, qNOffset = input_strides[0]
    k_batch_stride, kSOffset, kNOffset = input_strides[1]
    v_batch_stride, vSOffset, v_head_stride = input_strides[2]
    q_tiles = (q_len + 127) // 128
    kv_tiles = (kv_len + 127) // 128
    total_tasks = batch * q_heads * q_tiles
    seqlen_info = create_seqlen_info(q_len, kv_len)
    shape = SimpleNamespace(
        q_len=q_len,
        kv_len=kv_len,
        q_heads=q_heads,
        batch=batch,
        head_dim=head_dim,
        qSOffset=qSOffset,
        kSOffset=kSOffset,
        vSOffset=vSOffset,
    )
    mods = SimpleNamespace(
        mask_uses_simd=mask_uses_simd,
        score_uses_simd=score_uses_simd,
        mask_mod=mask_mod,
        score_mod=score_mod,
        window_left=window_left,
        window_right=window_right,
        scale=scale,
        seqlen_info=seqlen_info,
        aux_tensors=aux_tensors,
        aux_scalars=aux_scalars,
    )
    sync = _declare_events()
    with tla.cube():
        tla.set_flag(sync.q_l0a_ready_l1)
        tla.set_flag(sync.k_l0b_ready_l1_0)
        tla.set_flag(sync.k_l0b_ready_l1_1)
        tla.set_flag(sync.v_l0b_ready_l1_0)
        tla.set_flag(sync.v_l0b_ready_l1_1)
        tla.set_flag(sync.mmad_ready_l0a_0)
        tla.set_flag(sync.mmad_ready_l0a_1)
        tla.set_flag(sync.mmad_ready_l0b_0)
        tla.set_flag(sync.mmad_ready_l0b_1)
        tla.set_flag(sync.fix_ready_mmad_0)
        tla.set_flag(sync.fix_ready_mmad_1)
        tla.set_flag(sync.fix_ready_mmad_2)
        tla.set_flag(sync.fix_ready_mmad_3)

        tla.cross_core_set_flag(sync.sm_ready_mm2_0, tla.pipes.MTE1)
        tla.cross_core_set_flag(sync.sm_ready_mm2_1, tla.pipes.MTE1)
        tla.cross_core_set_flag(sync.sm_ready_mm2_2, tla.pipes.MTE1)
    with tla.vector():
        tla.set_flag(sync.mte3_ready_softmax_0)
        tla.set_flag(sync.mte3_ready_softmax_1)
        tla.set_flag(sync.mte3_ready_rescale)

        tla.cross_core_set_flag(sync.mm1_ready_sm_0, tla.pipes.VECTOR)
        tla.cross_core_set_flag(sync.mm1_ready_sm_1, tla.pipes.VECTOR)
        tla.cross_core_set_flag(sync.mm2_ready_re_0, tla.pipes.VECTOR)
        tla.cross_core_set_flag(sync.mm2_ready_re_1, tla.pipes.VECTOR)

    bufs = _allocate_buffers(DTYPE_Q, lse is not None)
    # Pair early and late queries on each core across successive waves.
    core = tla.arch.block_idx()
    cores = tla.arch.block_num()
    # Reserve the shortest queries for cores with an extra (partial-wave) task.
    remainder = total_tasks % cores
    for work in tla.range(core, total_tasks, cores):
        wave = work // cores
        paired = (wave // 2) * cores + core
        logical = remainder + paired if wave % 2 == 0 else total_tasks - 1 - paired
        if work >= total_tasks - remainder:
            logical = core
        qSTileIdx = logical // (batch * q_heads)
        qHeadIdx = logical % q_heads
        curBatch = (logical % (batch * q_heads)) // q_heads
        kvHeadIdx = qHeadIdx // (q_heads // kv_heads)
        rowNum = min(128, q_len - qSTileIdx * 128)
        tile = _QueryTile(
            curBatch=curBatch,
            qHeadIdx=qHeadIdx,
            qSTileIdx=qSTileIdx,
            q_offset=_head_offset(curBatch, qHeadIdx, batch, q_heads, q_batch_stride, qNOffset),
            k_offset=_head_offset(curBatch, kvHeadIdx, batch, kv_heads, k_batch_stride, kNOffset),
            v_offset=_head_offset(curBatch, kvHeadIdx, batch, kv_heads, v_batch_stride, v_head_stride),
            rowNum=rowNum,
        )
        full_window = None
        if tla.const_expr(window_left is not None or window_right is not None):
            q_start = qSTileIdx * 128
            first_center = q_start + (kv_len - q_len)
            full_lo, full_hi = 0, kv_len - 1
            if tla.const_expr(window_left is not None):
                full_lo = max(0, first_center + (rowNum - 1) - window_left)
            if tla.const_expr(window_right is not None):
                # The remaining Q positions also bound the distance to the last key.
                full_hi = first_center + min(window_right, q_len - 1 - q_start)
            full_window = (full_lo, full_hi)
        first_kv = 0
        partial_count = 0
        partial_base = 0
        full_base = 0
        if tla.const_expr(sparse_tensors is None):
            end_kv = kv_tiles
            if tla.const_expr(window_left is not None):
                first_kv = min(
                    kv_tiles,
                    max(0, (qSTileIdx * 128 + kv_len - q_len - window_left) // 128),
                )
            if tla.const_expr(window_right is not None):
                end_kv = min(
                    kv_tiles,
                    max(
                        0,
                        (qSTileIdx * 128 + rowNum + kv_len - q_len + window_right + 127) // 128,
                    ),
                )
            kvSLoopNum = max(0, end_kv - first_kv)
        else:
            full_count = 0
            if tla.const_expr(sparse_tensors[1] is not None):
                partial_count = sparse_tensors[0][
                    curBatch * sparse_strides[0][0] + qHeadIdx * sparse_strides[0][1] + qSTileIdx * sparse_strides[0][2]
                ]
                partial_base = (
                    curBatch * sparse_strides[1][0] + qHeadIdx * sparse_strides[1][1] + qSTileIdx * sparse_strides[1][2]
                )
            if tla.const_expr(sparse_tensors[3] is not None):
                full_count = sparse_tensors[2][
                    curBatch * sparse_strides[2][0] + qHeadIdx * sparse_strides[2][1] + qSTileIdx * sparse_strides[2][2]
                ]
                full_base = (
                    curBatch * sparse_strides[3][0] + qHeadIdx * sparse_strides[3][1] + qSTileIdx * sparse_strides[3][2]
                )
            kvSLoopNum = partial_count + full_count
        if kvSLoopNum > 0:
            with tla.cube():
                gm_q = tla.make_tensor(
                    query.ptr + tile.q_offset,
                    tla.make_layout(
                        tla.make_shape(head_dim, q_len), tla.make_stride(1, qSOffset), layoutTag=tla.arch.ColumnMajor
                    ),
                )
                gm_q_tile = tla.tile_view(gm_q, tla.make_shape(head_dim, 128), tla.make_coord(0, qSTileIdx))
                l1_q = tla.make_tensor(
                    bufs.l1Q_ptrs[0], tla.make_layout_with_tag((head_dim, 128), DTYPE_Q, tla.arch.nZ)
                )
                tla.wait_flag(sync.q_l0a_ready_l1)
                tla.copy(tla.tile_view(l1_q, tla.make_shape(head_dim, rowNum), tla.make_coord(0, 0)), gm_q_tile)
                tla.set_flag(sync.q_l1_ready_l0)
                tla.wait_flag(sync.q_l1_ready_l0)

            for step in tla.range(0, kvSLoopNum + PRE_LAUNCH):
                if step < kvSLoopNum:
                    qk_ordinal = step
                    qk_kv_block_idx = first_kv + qk_ordinal
                    # With a custom mask, dense traversal checks every KV block.
                    block_kind = _PARTIAL_BLOCK
                    if tla.const_expr(mask_mod is None):
                        block_kind = _FULL_BLOCK
                    if tla.const_expr(sparse_tensors is not None):
                        qk_kv_block_idx, block_kind = _sparse_block(
                            sparse_tensors,
                            qk_ordinal,
                            partial_count,
                            partial_base,
                            full_base,
                        )
                    kvSTileSizeAct = min(128, kv_len - qk_kv_block_idx * 128)
                    ubSBufId = qk_ordinal % 2
                    ubS_ptr = bufs.ubS_ptrs[0] if ubSBufId == 0 else bufs.ubS_ptrs[1]
                    ubSTensorTla = tla.make_tensor(
                        ubS_ptr,
                        tla.make_layout(
                            tla.make_shape(kvSTileSizeAct, 128),
                            tla.make_stride(SCORE_PITCH, 1),
                        ),
                    )
                    # QK Mmad
                    with tla.cube():
                        _qk_mmad(
                            sync,
                            bufs,
                            query,
                            tile,
                            shape,
                            key,
                            qk_ordinal,
                            qk_kv_block_idx,
                            ubSTensorTla,
                            ubSBufId,
                            kvSLoopNum,
                        )

                    l1PBufId = qk_ordinal % 3
                    l1p_ptr = (
                        bufs.l1P_ptrs[0] if l1PBufId == 0 else (bufs.l1P_ptrs[1] if l1PBufId == 1 else bufs.l1P_ptrs[2])
                    )
                    l1PTensorTla = tla.make_tensor_like(
                        l1p_ptr,
                        tla.tile_view(ubSTensorTla, tla.make_shape(128, 128), tla.make_coord(0, 0)),
                        tla.arch.zN,
                    )
                    with tla.vector():
                        _score_and_softmax(
                            sync,
                            bufs,
                            tile,
                            ubSBufId,
                            l1PBufId,
                            ubS_ptr,
                            mods,
                            qk_kv_block_idx,
                            shape,
                            block_kind,
                            full_window,
                            qk_ordinal,
                            kvSTileSizeAct,
                            DTYPE_P,
                            l1PTensorTla,
                        )

                if step >= PRE_LAUNCH:
                    pv_ordinal = step - PRE_LAUNCH
                    pv_kv_block_idx = first_kv + pv_ordinal
                    if tla.const_expr(sparse_tensors is not None):
                        pv_kv_block_idx, _ = _sparse_block(
                            sparse_tensors,
                            pv_ordinal,
                            partial_count,
                            partial_base,
                            full_base,
                        )
                    kvSTileSizeActDe = min(128, kv_len - pv_kv_block_idx * 128)
                    ubOTmpBufId = pv_ordinal % 2
                    ubOTmp_ptr = bufs.ubOTmp_ptrs[0] if ubOTmpBufId == 0 else bufs.ubOTmp_ptrs[1]
                    ubOTmpTensorTla = tla.make_tensor(
                        ubOTmp_ptr,
                        tla.make_layout(tla.make_shape(128, head_dim), tla.make_stride(128, 1)),
                    )
                    l1PBufIdDe = pv_ordinal % 3
                    l1P_ptrDe = (
                        bufs.l1P_ptrs[0]
                        if l1PBufIdDe == 0
                        else (bufs.l1P_ptrs[1] if l1PBufIdDe == 1 else bufs.l1P_ptrs[2])
                    )
                    # The L1 zN(K, Q) tile is the transposed nZ(Q, K) operand for PV.
                    l1PTensorTlaDe = tla.make_tensor(
                        l1P_ptrDe, tla.make_layout_with_tag((128, kvSTileSizeActDe), DTYPE_P, tla.arch.nZ)
                    )

                    # PV Mmad
                    with tla.cube():
                        _pv_mmad(
                            sync,
                            bufs,
                            shape,
                            value,
                            tile,
                            step,
                            kvSLoopNum,
                            pv_ordinal,
                            pv_kv_block_idx,
                            l1PBufIdDe,
                            ubOTmpTensorTla,
                            l1PTensorTlaDe,
                            ubOTmpBufId,
                        )

                    with tla.vector():
                        _rescale(
                            sync,
                            bufs,
                            tile,
                            ubOTmpBufId,
                            l1PBufIdDe,
                            ubOTmp_ptr,
                            lse,
                            pv_ordinal,
                            kvSLoopNum,
                            shape,
                            DTYPE_Q,
                        )
        else:
            with tla.vector():
                empty_subIdxEff = tla.arch.sub_block_idx()
                empty_m = max(0, min(64, rowNum - empty_subIdxEff * 64))
                tla.wait_flag(sync.mte3_ready_rescale)
                if empty_m > 0:
                    empty_output_ub = tla.make_tensor(
                        bufs.ubO16_ptr,
                        tla.make_layout(tla.make_shape(empty_m, 128), tla.make_stride(128, 1)),
                    )
                    empty_lse_ub = None
                    if tla.const_expr(lse is not None):
                        empty_lse_ub = tla.make_tensor(
                            bufs.lse_ub_ptr,
                            tla.make_layout(tla.make_shape(64), tla.make_stride(1)),
                        )
                    with tla.vec.func(mode="simd"):
                        empty_packed_mask = tla.create_mask(pattern=tla.mask.ALL, dtype=DTYPE_Q)
                        if tla.const_expr(lse is not None):
                            empty_lse_ub.store(
                                tla.full(float("-inf"), tla.Float32),
                                mask=tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32),
                            )
                        for empty_row in tla.range(empty_m):
                            output_empty_row(
                                empty_output_ub,
                                empty_row,
                                DTYPE_Q,
                                empty_packed_mask,
                            )
                tla.set_flag(sync.mte3_ready_rescale)

        # Every task, including an empty sparse row, writes its complete O/LSE.
        with tla.vector():
            _write_output(sync, bufs, tile, attention_out, shape, lse)
    # release
    with tla.cube():
        tla.wait_flag(sync.q_l0a_ready_l1)
        tla.wait_flag(sync.k_l0b_ready_l1_0)
        tla.wait_flag(sync.k_l0b_ready_l1_1)
        tla.wait_flag(sync.v_l0b_ready_l1_0)
        tla.wait_flag(sync.v_l0b_ready_l1_1)
        tla.wait_flag(sync.mmad_ready_l0a_0)
        tla.wait_flag(sync.mmad_ready_l0a_1)
        tla.wait_flag(sync.mmad_ready_l0b_0)
        tla.wait_flag(sync.mmad_ready_l0b_1)
        tla.wait_flag(sync.fix_ready_mmad_0)
        tla.wait_flag(sync.fix_ready_mmad_1)
        tla.wait_flag(sync.fix_ready_mmad_2)
        tla.wait_flag(sync.fix_ready_mmad_3)
        tla.cross_core_wait_flag(sync.mm1_ready_sm_0, tla.pipes.FIX)
        tla.cross_core_wait_flag(sync.mm1_ready_sm_1, tla.pipes.FIX)
        tla.cross_core_wait_flag(sync.mm2_ready_re_0, tla.pipes.FIX)
        tla.cross_core_wait_flag(sync.mm2_ready_re_1, tla.pipes.FIX)
        tla.pipe_barrier(tla.pipes.ALL)
    with tla.vector():
        tla.wait_flag(sync.mte3_ready_softmax_0)
        tla.wait_flag(sync.mte3_ready_softmax_1)
        tla.wait_flag(sync.mte3_ready_rescale)
        tla.cross_core_wait_flag(sync.sm_ready_mm2_0, tla.pipes.MTE3)
        tla.cross_core_wait_flag(sync.sm_ready_mm2_1, tla.pipes.MTE3)
        tla.cross_core_wait_flag(sync.sm_ready_mm2_2, tla.pipes.MTE3)
        tla.pipe_barrier(tla.pipes.ALL)
