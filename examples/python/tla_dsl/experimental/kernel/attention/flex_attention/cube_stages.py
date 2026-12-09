# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Cube stages sharing L0 buffers between QK and delayed PV."""

import catlass.tla as tla

PRE_LAUNCH = 2
L0_STAGES = 2
K_L1_BUF = 2
V_L1_BUF = 2


@tla.jit
def _qk_mmad(
    sync,
    bufs,
    query,
    tile,
    shape,
    key,
    validIdx,
    gatheredKvSTileIdx,
    ubSTensorTla,
    ubSBufId,
    kvSLoopNum,
):
    l1_q = tla.make_tensor(
        bufs.l1Q_ptrs[0], tla.make_layout_with_tag((shape.head_dim, 128), query.ptr.dtype, tla.arch.nZ)
    )
    gm_k = tla.make_tensor(
        key.ptr + tile.k_offset,
        tla.make_layout(tla.make_shape(shape.kv_len, shape.head_dim), tla.make_stride(shape.kSOffset, 1)),
    )

    # Count QK and delayed PV users of the shared L0 operand buffers.
    prefixSumL0AStages = validIdx + max(0, validIdx - PRE_LAUNCH)
    prefixSumL0BStages = prefixSumL0AStages
    nLoopCounterL1 = validIdx

    # copy gm_k to L1
    l1BBufId = nLoopCounterL1 % K_L1_BUF
    l1K_ptr = bufs.l1K_ptrs[0] if l1BBufId == 0 else bufs.l1K_ptrs[1]
    gm_k_tile = tla.tile_view(
        gm_k,
        tla.make_shape(128, shape.head_dim),
        tla.make_coord(gatheredKvSTileIdx, 0),
    )
    l1_k_tile = tla.make_tensor_like(l1K_ptr, gm_k_tile, layoutTag=tla.arch.zN)
    if l1BBufId == 0:
        tla.wait_flag(sync.k_l0b_ready_l1_0)  # MTE1_MTE2
    else:
        tla.wait_flag(sync.k_l0b_ready_l1_1)
    tla.copy(l1_k_tile, gm_k_tile)
    if l1BBufId == 0:
        tla.set_flag(sync.k_l1_ready_l0_0)  # MTE2_MTE1
    else:
        tla.set_flag(sync.k_l1_ready_l0_1)

    # copy L1 to l0
    l0CBufId = (nLoopCounterL1) % L0_STAGES
    l0c_ptr = bufs.l0c_ptrs[0] if l0CBufId == 0 else bufs.l0c_ptrs[1]
    ub_s_tile = tla.tile_view(
        ubSTensorTla,
        tla.make_shape(128, 128),
        tla.make_coord(0, 0),
    )
    l0c_s = tla.make_tensor_like(l0c_ptr, ub_s_tile, layoutTag=tla.arch.L0Clayout)

    l0ALoopCounter = prefixSumL0AStages
    l0BLoopCounter = prefixSumL0BStages
    l0ABufId = l0ALoopCounter % L0_STAGES
    l0BBufId = l0BLoopCounter % L0_STAGES

    l0a_ptr = bufs.l0a_ptrs[0] if l0ABufId == 0 else bufs.l0a_ptrs[1]
    l0a_k = tla.make_tensor_like(l0a_ptr, l1_k_tile, tla.arch.zN)

    if l0ABufId == 0:
        tla.wait_flag(sync.mmad_ready_l0a_0)  # CUBE_MTE1
    else:
        tla.wait_flag(sync.mmad_ready_l0a_1)
    if l1BBufId == 0:
        tla.wait_flag(sync.k_l1_ready_l0_0)  # MTE2_MTE1
    else:
        tla.wait_flag(sync.k_l1_ready_l0_1)
    tla.copy(l0a_k, l1_k_tile)
    if l0ABufId == 0:
        tla.set_flag(sync.l0a_ready_mmad_0)  # MTE1_CUBE
    else:
        tla.set_flag(sync.l0a_ready_mmad_1)

    l0b_ptr = bufs.l0b_ptrs[0] if l0BBufId == 0 else bufs.l0b_ptrs[1]
    l0b_q = tla.make_tensor_like(l0b_ptr, l1_q)
    if l0BBufId == 0:
        tla.wait_flag(sync.mmad_ready_l0b_0)  # CUBE_MTE1
    else:
        tla.wait_flag(sync.mmad_ready_l0b_1)
    tla.copy(l0b_q, l1_q)

    if l0BBufId == 0:
        tla.set_flag(sync.l0b_ready_mmad_0)  # MTE1_CUBE
    else:
        tla.set_flag(sync.l0b_ready_mmad_1)
    if l1BBufId == 0:
        tla.set_flag(sync.k_l0b_ready_l1_0)  # MTE1_MTE2
    else:
        tla.set_flag(sync.k_l0b_ready_l1_1)

    if l0ABufId == 0:
        tla.wait_flag(sync.l0a_ready_mmad_0)  # MTE1_CUBE
    else:
        tla.wait_flag(sync.l0a_ready_mmad_1)
    if l0BBufId == 0:
        tla.wait_flag(sync.l0b_ready_mmad_0)  # MTE1_CUBE
    else:
        tla.wait_flag(sync.l0b_ready_mmad_1)
    if l0CBufId == 0:
        tla.wait_flag(sync.fix_ready_mmad_0)  # FIX_CUBE
    else:
        tla.wait_flag(sync.fix_ready_mmad_1)

    tla.mmad(l0c_s, l0a_k, l0b_q, init_c=True)

    if l0ABufId == 0:
        tla.set_flag(sync.mmad_ready_l0a_0)  # CUBE_MTE1
    else:
        tla.set_flag(sync.mmad_ready_l0a_1)
    if l0BBufId == 0:
        tla.set_flag(sync.mmad_ready_l0b_0)  # CUBE_MTE1
    else:
        tla.set_flag(sync.mmad_ready_l0b_1)

    # ---- fixPipe：L0C(fp32) -> UB(fp32 S) ----
    if ubSBufId == 0:
        tla.cross_core_wait_flag(sync.mm1_ready_sm_0, tla.pipes.FIX)
    else:
        tla.cross_core_wait_flag(sync.mm1_ready_sm_1, tla.pipes.FIX)
    if l0CBufId == 0:
        tla.set_flag(sync.mmad_ready_fix_0)  # CUBE-FIX
        tla.wait_flag(sync.mmad_ready_fix_0)  # CUBE-FIX
    else:
        tla.set_flag(sync.mmad_ready_fix_1)
        tla.wait_flag(sync.mmad_ready_fix_1)

    tla.copy(
        ubSTensorTla,
        l0c_s,
        tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_N),
    )

    if l0CBufId == 0:
        tla.set_flag(sync.fix_ready_mmad_0)  # FIX_CUBE
    else:
        tla.set_flag(sync.fix_ready_mmad_1)
    if ubSBufId == 0:
        tla.cross_core_set_flag(sync.mm1_ready_sm_0, tla.pipes.FIX)
    else:
        tla.cross_core_set_flag(sync.mm1_ready_sm_1, tla.pipes.FIX)

    if validIdx == kvSLoopNum - 1:
        tla.set_flag(sync.q_l0a_ready_l1)  # MTE1_MTE2


@tla.jit
def _pv_mmad(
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
):
    kvShapeRowDe = shape.kv_len
    kvShapeColDe = tla.as_numeric(shape.head_dim)
    gm_v = tla.make_tensor(
        value.ptr + tile.v_offset,
        tla.make_layout(
            tla.make_shape(kvShapeRowDe, kvShapeColDe),
            tla.make_stride(shape.vSOffset, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    # 跨相 L0A/L0B 前缀和
    prefixSumL0AStagesDe = min(step + 1, kvSLoopNum) + pv_ordinal
    prefixSumL0BStagesDe = prefixSumL0AStagesDe
    # L1 buffer 选择
    l1BvBufId = pv_ordinal % V_L1_BUF
    l1V_ptr = bufs.l1V_ptrs[0] if l1BvBufId == 0 else bufs.l1V_ptrs[1]
    gm_v_tile = tla.tile_view(
        gm_v,
        tla.make_shape(128, shape.head_dim),
        tla.make_coord(pv_kv_block_idx, 0),
    )
    l1_v_tile = tla.make_tensor_like(l1V_ptr, gm_v_tile, layoutTag=tla.arch.zN)
    if l1BvBufId == 0:
        tla.wait_flag(sync.v_l0b_ready_l1_0)  # MTE1_MTE2
    else:
        tla.wait_flag(sync.v_l0b_ready_l1_1)
    tla.copy(l1_v_tile, gm_v_tile)
    if l1BvBufId == 0:
        tla.set_flag(sync.v_l1_ready_l0_0)  # MTE2_MTE1
    else:
        tla.set_flag(sync.v_l1_ready_l0_1)
    if l1PBufIdDe == 0:
        tla.cross_core_wait_flag(sync.sm_ready_mm2_0, tla.pipes.MTE1)
    elif l1PBufIdDe == 1:
        tla.cross_core_wait_flag(sync.sm_ready_mm2_1, tla.pipes.MTE1)
    else:
        tla.cross_core_wait_flag(sync.sm_ready_mm2_2, tla.pipes.MTE1)
    # copy L1 to l0
    nLoopCounter = pv_ordinal
    l0CBufIdDe = nLoopCounter % L0_STAGES  # l0C 只按 n 分 buffer
    l0c_ptrDe = bufs.l0c_ptrs[2] if l0CBufIdDe == 0 else bufs.l0c_ptrs[3]
    ub_o_tile = tla.tile_view(
        ubOTmpTensorTla,
        tla.make_shape(128, shape.head_dim),
        tla.make_coord(0, 0),
    )
    l0c_o = tla.make_tensor_like(l0c_ptrDe, ub_o_tile, layoutTag=tla.arch.L0Clayout)

    # L0A/L0B buffer id = (跨相前缀和 + 本 mmad 内 stage 号) % L0_STAGES
    l0ALoopCounterDe = prefixSumL0AStagesDe
    l0BLoopCounterDe = prefixSumL0BStagesDe
    l0ABufIdDe = l0ALoopCounterDe % L0_STAGES
    l0BBufIdDe = l0BLoopCounterDe % L0_STAGES
    # V: L1 -> L0B
    l0b_ptrDe = bufs.l0b_ptrs[0] if l0BBufIdDe == 0 else bufs.l0b_ptrs[1]
    l0_b2 = tla.make_tensor_like(l0b_ptrDe, l1_v_tile, tla.arch.nZ)
    if l0BBufIdDe == 0:
        tla.wait_flag(sync.mmad_ready_l0b_0)  # M_MTE1
    else:
        tla.wait_flag(sync.mmad_ready_l0b_1)
    if l1BvBufId == 0:
        tla.wait_flag(sync.v_l1_ready_l0_0)
    else:
        tla.wait_flag(sync.v_l1_ready_l0_1)
    tla.copy(l0_b2, l1_v_tile)  # copyL1ToL0B
    if l0BBufIdDe == 0:
        tla.set_flag(sync.l0b_ready_mmad_0)  # MTE1_M
    else:
        tla.set_flag(sync.l0b_ready_mmad_1)
    if l1BvBufId == 0:
        tla.set_flag(sync.v_l0b_ready_l1_0)  # MTE1_MTE2
    else:
        tla.set_flag(sync.v_l0b_ready_l1_1)
    l1_p_l0 = tla.tile_view(
        l1PTensorTlaDe,
        tla.make_shape(128, 128),
        tla.make_coord(0, 0),
    )
    l0a_ptrDe = bufs.l0a_ptrs[0] if l0ABufIdDe == 0 else bufs.l0a_ptrs[1]
    l0_a2 = tla.make_tensor_like(l0a_ptrDe, l1PTensorTlaDe, tla.arch.zN)
    if l0ABufIdDe == 0:
        tla.wait_flag(sync.mmad_ready_l0a_0)  # M_MTE1
    else:
        tla.wait_flag(sync.mmad_ready_l0a_1)
    tla.copy(l0_a2, l1_p_l0)  # copyL1ToL0A
    if l0ABufIdDe == 0:
        tla.set_flag(sync.l0a_ready_mmad_0)  # MTE1_M
    else:
        tla.set_flag(sync.l0a_ready_mmad_1)
    if l1PBufIdDe == 0:
        tla.cross_core_set_flag(sync.sm_ready_mm2_0, tla.pipes.MTE1)
    elif l1PBufIdDe == 1:
        tla.cross_core_set_flag(sync.sm_ready_mm2_1, tla.pipes.MTE1)
    else:
        tla.cross_core_set_flag(sync.sm_ready_mm2_2, tla.pipes.MTE1)

    if l0ABufIdDe == 0:
        tla.wait_flag(sync.l0a_ready_mmad_0)  # MTE1_M
    else:
        tla.wait_flag(sync.l0a_ready_mmad_1)
    if l0BBufIdDe == 0:
        tla.wait_flag(sync.l0b_ready_mmad_0)  # MTE1_M
    else:
        tla.wait_flag(sync.l0b_ready_mmad_1)
    if l0CBufIdDe == 0:
        tla.wait_flag(sync.fix_ready_mmad_2)  # WaitFlag(FIX_M, l0CEventId=l0CBufIdDe+2)
    else:
        tla.wait_flag(sync.fix_ready_mmad_3)
    tla.mmad(l0c_o, l0_a2, l0_b2, init_c=True)
    if l0ABufIdDe == 0:
        tla.set_flag(sync.mmad_ready_l0a_0)  # M_MTE1
    else:
        tla.set_flag(sync.mmad_ready_l0a_1)
    if l0BBufIdDe == 0:
        tla.set_flag(sync.mmad_ready_l0b_0)  # M_MTE1
    else:
        tla.set_flag(sync.mmad_ready_l0b_1)
    if ubOTmpBufId == 0:
        tla.cross_core_wait_flag(sync.mm2_ready_re_0, tla.pipes.FIX)
    else:
        tla.cross_core_wait_flag(sync.mm2_ready_re_1, tla.pipes.FIX)
    if l0CBufIdDe == 0:
        tla.set_flag(sync.mmad_ready_fix_2)  # SetFlag(M_FIX, l0CEventId=l0CBufIdDe+2)
        tla.wait_flag(sync.mmad_ready_fix_2)  # M_FIX
    else:
        tla.set_flag(sync.mmad_ready_fix_3)
        tla.wait_flag(sync.mmad_ready_fix_3)
    tla.copy(
        ubOTmpTensorTla,
        l0c_o,
        tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M),
    )
    if l0CBufIdDe == 0:
        tla.set_flag(sync.fix_ready_mmad_2)  # FIX_M
    else:
        tla.set_flag(sync.fix_ready_mmad_3)
    if ubOTmpBufId == 0:
        tla.cross_core_set_flag(sync.mm2_ready_re_0, tla.pipes.FIX)
    else:
        tla.cross_core_set_flag(sync.mm2_ready_re_1, tla.pipes.FIX)
