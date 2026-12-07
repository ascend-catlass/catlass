/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file fag_ascend950_events.hpp
 * @brief Ascend950 FAG block-level event/cell table (namespace FAG950).
 *
 * Authoritative event id, L0 slot and L1 ownership table of the FAG backward
 * block layer: S = Q @ K^T (QK, and its H64 step-scheduler), dp = dO @ V^T (PV),
 * dK/dV (KV) and dQ (DQ). Event ids, L0 slots and L1 ownership are defined
 * solely by the FAG950 table below; the individual components do not include
 * each other, they include this table explicitly.
 *
 * This header depends on no block component.
 */

#ifndef CATLASS_GEMM_BLOCK_FAG_ASCEND950_EVENTS_HPP
#define CATLASS_GEMM_BLOCK_FAG_ASCEND950_EVENTS_HPP

#include "catlass/catlass.hpp"

namespace Catlass::Gemm::Block {

// ---- FAG950 event/cell table and shared synchronization constants ----
namespace FAG950 {

// ---- Domain 1: cross-core CrossCore (mode4; valid ids 0-7; AIC sends base and 16+base twins) ----
constexpr uint64_t SYNC_MODE = 4;         // hard-routing mode shared with FAI
constexpr uint8_t CC_C1_SLOT[2] = {0, 1}; // MM1(dp) fixpipe done -> AIV V2 (slot T&1)
constexpr uint8_t CC_C2_SLOT[2] = {2, 3}; // MM2(S) fixpipe done -> AIV reads S (slot T&1)
//  dS/P L1 write-landing flag (AIV->AIC): issued from PIPE_MTE3, tightly coupled
//   with the L1 write queue; AIC waits on id and 16+id (both subs) in PIPE_MTE1.
constexpr uint8_t FLAG_V1_L1[3] = {4, 5, 6}; // CC domain 4/5/6 (three slots: H128 rotates %3;
//   H64/H>128 use [0]/[1] only). 0-3 are used by C1/C2; 4-7 are free.
//  dp-read-complete release flag (AIV->AIC): issued by AIV from the V pipe after V3,
//   so hardware ordering guarantees dp has been read. It replaces the GM counter
//   mailbox (two DCCI+barrier+preload+GM reads per block).
//   Single slot with strict 1:1 pairing (AIV posts once per block, AIC waits once);
//   Only id 7 is free (0-3=C1/C2, 4-6=V1_L1), hence the single slot.
constexpr uint8_t CC_V3D_FLAG = 7;

// ---- Domain 2: in-core M_MTE1 (AIC; M-pipe Set = mmad consumed / MTE1 Wait = load permit) ----
// Global L0 physical-slot tokens shared by QK and PV (one token per physical slot):
constexpr uint8_t CELL_L0A0 = 0;
constexpr uint8_t CELL_L0A1 = 1;
constexpr uint8_t CELL_L0B0 = 2;
constexpr uint8_t CELL_L0B1 = 3;
// Shared token in the single-slot state:
constexpr uint8_t CELL_DQ_L0B_ALIAS_H128 = 3; // DQ H>128 single slot: EV_L0B aliases CELL_L0B1
// Other users outside the clean domain: DK(evBase=4) l0A=5/l0B=6; DQ H>128 EV_L0A=4.
//  H>128 DV token relocation: QK/PV use only {0,2} in the H>128 single-slot state,
//   leaving CELL_L0A1/L0B1 idle. DV(evBase=1) l0A=2 collides with the active
//   CELL_L0B0 (H>128 doReuse=false activates that token; reproduced as a multi-core
//   race), so l0A moves to 1 and l0B to 7. H<=128 keeps the original aliases.
constexpr uint8_t CELL_DV_L0A_H128 = 1;
constexpr uint8_t CELL_DV_L0B_H128 = 7;
constexpr uint8_t CELL_DK_L0A = 5;
constexpr uint8_t CELL_DK_L0B = 6;
constexpr uint8_t CELL_DQ_L0A_H128 = 4;

// ---- Domain 3: in-core FIX_M (L0C slot / load-complete gate; kernel prime pairs with Init) ----
constexpr uint8_t FIX_QK_L0C = 2; // QK  (QK_EV_BASE)
constexpr uint8_t FIX_PV_L0C = 5; // PV  (PV_EV_BASE)
constexpr uint8_t FIX_DQ_L0C = 0; // DQ EV_L0C; kernel primes FIX_M(0)
constexpr uint8_t FIX_DK_L0C = 4; // KV(DK evBase); kernel primes FIX_M(4)
constexpr uint8_t FIX_DV_L0C = 1; // KV(DV evBase); kernel primes FIX_M(1)
// ids 3, 6, 7 are free.

// ---- Domain 4: in-core MTE1_MTE2 / MTE2_MTE1 (GM->L1 load; 4-bit id: <=15 valid,
//    >15 truncates and hits the SyncAll intra mechanism, causing a tail deadlock) ----
constexpr uint8_t L1Q_DO_SELFPAIR = 0; // kernel: dO GM->L1 self-pair (H<=128)
constexpr uint8_t L1Q_DQ_K = 1;        // DQ: K GM->L1
constexpr uint8_t L1Q_QK_A = 2;        // QK: Q GM->L1 (BLOCK_EVENT_ID+0)
constexpr uint8_t L1Q_QK_B = 3;        // QK: K GM->L1 (BLOCK_EVENT_ID+STAGES)
constexpr uint8_t L1Q_DV_DO = 4;       // KV(DV evBase+3): dO GM->L1
constexpr uint8_t L1Q_PV_B = 6;        // PV: V GM->L1 (PV_EV_BASE+STAGES)
constexpr uint8_t L1Q_DK_K = 7;        // KV(DK evBase+3): Q prefetch GM->L1
constexpr uint8_t L1Q_DO_SLOT0 = 8;    // dO slot gate A (MTE1_MTE2)
constexpr uint8_t L1Q_DO_SLOT1 = 9;    // dO slot gate B
//  MTE1_MTE2 physical event table = ids 0-9. id10 causes an early all-core hang
//   (before the first QK block); 10-15 are unusable, id5 is usable.
// KV template evBase layout: {L0C=base(FIX_M), L0A=base+1, L0B=base+2(M_MTE1), L1K=base+3(domain 4)}
constexpr uint8_t KV_DK_EVBASE = 4; // -> FIX 4 / M_MTE1 5,6 / L1Q 7
constexpr uint8_t KV_DV_EVBASE = 1; // -> FIX 1 / M_MTE1 2,3 (aliases) / L1Q 4

// ---- Domain 5: AIV in-core (Vector pipe pairs; no aliases, single owner) ----
constexpr uint8_t AIV_V_MTE3_L1WR = 0; // AIV L1 write (dS/P) completion gate
constexpr uint8_t AIV_MTE2_V_LOAD = 1; // GM->UB load completion
constexpr uint8_t AIV_V_MTE2_UB0 = 2;  // UB consumer gate 0 (per-tile gate in the dQ stage)
constexpr uint8_t AIV_V_MTE2_UB1 = 3;  // UB consumer gate 1
constexpr uint8_t AIV_MTE3_V_REAP = 8; // MTE3 queue reclaim
// V->S event after V3 reads dp; the ordered scalar then posts the GM counter mailbox.
constexpr uint8_t AIV_V_S_DPREAD = 9;

// ---- Buffer address map (authoritative; check it before allocating a new region) ----
//   [0x8FC0, 0x9000) production control words (0x8FC8-0x8FD8 / 0x8FDC / 0x8FE0-0x8FFC)
//   [0xF000, 0xF500) gmSync signal slots + constant 1
//   [0x10000, 0x11000) V3 counter mailbox (row = blockIdx*128B, V0@+0/V1@+64)
//   [0x13000, 0x13E00) exit counter mailbox (row = blockIdx*128B, count@+0)

// ---- C1 flag ordering (not an event id, no parameters) ----
//   C1 is issued by CrossCoreSetFlag<SYNC_MODE=4, PIPE_FIX>: mode4 is the in-core
//   hard route set_intra_block(pipe, id). The flag set is an instruction in the FIX
//   queue that retires after the MM1(dp=dO*V^T) FixPipe, so flag arrival implies dp
//   has landed; there is no window between flag arrival and data landing. The H>128
//   Nop<8> padding (two PIPE_ALL per block) is therefore unnecessary.
//   The reverse control (C1 from PIPE_S) immediately reproduces dq/dk errors, so the
//   padding only compensated for flags not issued from the FIX pipe.
//   Re-evaluate if C1 ever moves off the FIX pipe.

// ---- Domain validity / uniqueness static assertions (a new id must pass these first) ----
static_assert(
    FLAG_V1_L1[0] < 8 && FLAG_V1_L1[1] < 8 && FLAG_V1_L1[2] < 8 && FLAG_V1_L1[0] != FLAG_V1_L1[1] &&
        FLAG_V1_L1[0] != FLAG_V1_L1[2] && FLAG_V1_L1[1] != FLAG_V1_L1[2] && FLAG_V1_L1[0] > 3 && FLAG_V1_L1[1] > 3 &&
        FLAG_V1_L1[2] > 3,
    "FLAG_V1_L1 must occupy free CC ids 4-7");
static_assert(
    CC_C1_SLOT[0] < 8 && CC_C1_SLOT[1] < 8 && CC_C2_SLOT[0] < 8 && CC_C2_SLOT[1] < 8, "CrossCore ids must be in 0-7");
// A new flag must be exclusive and must not collide with the existing CC domain
static_assert(
    CC_V3D_FLAG < 8 && CC_V3D_FLAG != CC_C1_SLOT[0] && CC_V3D_FLAG != CC_C1_SLOT[1] && CC_V3D_FLAG != CC_C2_SLOT[0] &&
        CC_V3D_FLAG != CC_C2_SLOT[1] && CC_V3D_FLAG != FLAG_V1_L1[0] && CC_V3D_FLAG != FLAG_V1_L1[1] &&
        CC_V3D_FLAG != FLAG_V1_L1[2],
    "CC_V3D_FLAG must be a free CC id");
static_assert(
    CC_C1_SLOT[0] != CC_C1_SLOT[1] && CC_C2_SLOT[0] != CC_C2_SLOT[1] && CC_C1_SLOT[0] != CC_C2_SLOT[0] &&
        CC_C1_SLOT[0] != CC_C2_SLOT[1] && CC_C1_SLOT[1] != CC_C2_SLOT[0] && CC_C1_SLOT[1] != CC_C2_SLOT[1],
    "CrossCore slots must be distinct");
static_assert(
    FIX_QK_L0C != FIX_PV_L0C && FIX_QK_L0C != FIX_DQ_L0C && FIX_QK_L0C != FIX_DK_L0C && FIX_QK_L0C != FIX_DV_L0C &&
        FIX_PV_L0C != FIX_DQ_L0C && FIX_PV_L0C != FIX_DK_L0C && FIX_PV_L0C != FIX_DV_L0C && FIX_DQ_L0C != FIX_DK_L0C &&
        FIX_DQ_L0C != FIX_DV_L0C && FIX_DK_L0C != FIX_DV_L0C,
    "FIX_M domain ids must be distinct");
static_assert(
    L1Q_DO_SELFPAIR != L1Q_DQ_K && L1Q_DO_SELFPAIR != L1Q_QK_A && L1Q_DO_SELFPAIR != L1Q_QK_B &&
        L1Q_DO_SELFPAIR != L1Q_DV_DO && L1Q_DO_SELFPAIR != L1Q_PV_B && L1Q_DO_SELFPAIR != L1Q_DK_K &&
        L1Q_DO_SELFPAIR != L1Q_DO_SLOT0 && L1Q_DO_SELFPAIR != L1Q_DO_SLOT1 && L1Q_DQ_K != L1Q_QK_A &&
        L1Q_DQ_K != L1Q_QK_B && L1Q_DQ_K != L1Q_DV_DO && L1Q_DQ_K != L1Q_PV_B && L1Q_DQ_K != L1Q_DK_K &&
        L1Q_DQ_K != L1Q_DO_SLOT0 && L1Q_DQ_K != L1Q_DO_SLOT1 && L1Q_QK_A != L1Q_QK_B && L1Q_QK_A != L1Q_DV_DO &&
        L1Q_QK_A != L1Q_PV_B && L1Q_QK_A != L1Q_DK_K && L1Q_QK_A != L1Q_DO_SLOT0 && L1Q_QK_A != L1Q_DO_SLOT1 &&
        L1Q_QK_B != L1Q_DV_DO && L1Q_QK_B != L1Q_PV_B && L1Q_QK_B != L1Q_DK_K && L1Q_QK_B != L1Q_DO_SLOT0 &&
        L1Q_QK_B != L1Q_DO_SLOT1 && L1Q_DV_DO != L1Q_PV_B && L1Q_DV_DO != L1Q_DK_K && L1Q_DV_DO != L1Q_DO_SLOT0 &&
        L1Q_DV_DO != L1Q_DO_SLOT1 && L1Q_PV_B != L1Q_DK_K && L1Q_PV_B != L1Q_DO_SLOT0 && L1Q_PV_B != L1Q_DO_SLOT1 &&
        L1Q_DK_K != L1Q_DO_SLOT0 && L1Q_DK_K != L1Q_DO_SLOT1 && L1Q_DO_SLOT0 != L1Q_DO_SLOT1,
    "MTE1_MTE2 active ids must be distinct");
static_assert(
    L1Q_DO_SLOT0 < 10 && L1Q_DO_SLOT1 < 10,
    "MTE1_MTE2 physical event table is 0-9 (id10 hangs all cores early); >15 truncates and deadlocks");
static_assert(CELL_DK_L0A < 8 && CELL_DK_L0B < 8 && CELL_DQ_L0A_H128 < 8, "M_MTE1 domain ids must be 0-7");
static_assert(AIV_V_S_DPREAD < 16 && AIV_V_S_DPREAD != AIV_MTE3_V_REAP, "AIV in-core event ids must be distinct");

} // namespace FAG950

} // namespace Catlass::Gemm::Block

#endif // CATLASS_GEMM_BLOCK_FAG_ASCEND950_EVENTS_HPP
