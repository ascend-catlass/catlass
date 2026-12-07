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
 * @file block_mmad_fag_dq_ascend950.hpp
 * @brief BlockMmadFAGDQ950: dQ = dS @ K (MM3), atomically accumulated.
 *
 * Event ids, L0 slots and L1 ownership come from fag_ascend950_events.hpp;
 * this header includes no other FAG block component.
 */

#ifndef CATLASS_GEMM_BLOCK_BLOCK_MMAD_FAG_DQ_ASCEND950_HPP
#define CATLASS_GEMM_BLOCK_BLOCK_MMAD_FAG_DQ_ASCEND950_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/helper.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "tla/tensor.hpp"
#include "tla/layout.hpp"
#include "catlass/gemm/block/fag_ascend950_events.hpp"

namespace Catlass::Gemm::Block {

// ---- BlockMmadFAGDQ950: dQ = dS @ K (MM3), atomically accumulated ----
template <class DispatchPolicy_, class TileCopy_, class TileMmad_>
struct BlockMmadFAGDQ950 {
public:
    using DispatchPolicy = DispatchPolicy_;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using TileCopy = TileCopy_;
    using TileMmad = TileMmad_;
    static constexpr uint32_t HEAD_SIZE = DispatchPolicy::HEAD_SIZE;
    using ElementA = typename TileCopy::ElementA; // dS (half/bf16)
    using ElementB = typename TileCopy::ElementB; // K (half/bf16)
    using ElementC = float;                       // dQ
    using ElementAccumulator = typename TileCopy::ElementAccumulator;
    using CopyL1ToL0A = typename TileCopy::CopyL1ToL0A;
    using CopyL1ToL0B = typename TileCopy::CopyL1ToL0B;
    using LayoutTagL1A = typename TileCopy::LayoutTagL1A; // zN (half RowMajor -> zN)
    using LayoutTagL1B = typename TileCopy::LayoutTagL1B; // zN (half RowMajor -> zN)
    using LayoutTagL0A = typename TileCopy::LayoutTagL0A; // zZ (Ascend950)
    using LayoutTagL0B = typename TileCopy::LayoutTagL0B; // nZ
    static constexpr uint32_t L1_TILE_M = 128;
    static constexpr uint32_t L1_TILE_K = 128;
    static constexpr uint32_t L1_TILE_N = HEAD_SIZE;
    static constexpr uint32_t L0_TILE_M = L1_TILE_M;
    static constexpr uint32_t L0_TILE_K = L1_TILE_K;
    static constexpr uint32_t L0_TILE_N = L1_TILE_N;
    static constexpr uint32_t L1B_TILE_SIZE = L1_TILE_K * L1_TILE_N * sizeof(ElementB);
    static constexpr uint32_t L0A_TILE_SIZE = L1_TILE_M * L1_TILE_K * sizeof(ElementA);
    static constexpr uint32_t L0B_TILE_SIZE = L1_TILE_K * L1_TILE_N * sizeof(ElementB);
    static constexpr uint32_t L0C_TILE_SIZE = L1_TILE_M * L1_TILE_N * sizeof(ElementC);
    static constexpr uint32_t M_ALIGN = 16;
    // In-core event ids (M_MTE1 domain): long-lived objects must not share a slot with
    //   QK/PV (occupied: QK{0,2} PV{0,1} DQ{4,3} Dk=Dv{5,6}). EV_L0A is 4 instead of 2
    //   because 2 collides with QK l0B; a per-block constructor can re-arm every block,
    //   but a resident object deadlocks.
    //  Global L0 slot tokens (H<=128): M_MTE1 {s} for L0A and {2+s} for L0B; QK
    //   primes/drains them centrally. EV_L0A/EV_L0B are used only in the H>128
    //   single-slot case. This class does not prime L0 tokens for H<=128 (avoids
    //   duplicate tokens).
    static constexpr uint32_t L0_SLOTS = (HEAD_SIZE <= 128) ? 2 : 1;
    // unitFlag hardware chain: enabled for H128/H192/H256. The H>128 single-issue
    //   mmad+fixpipe sequence naturally matches the chain semantics. H64 uses the
    //   scalar-gated form.
    static constexpr bool NEW_UF = (HEAD_SIZE != 64);
    static constexpr uint32_t EV_L1K = Catlass::Gemm::Block::FAG950::L1Q_DQ_K;   // MTE1_MTE2: K GM->L1
    static constexpr uint32_t EV_L0C = Catlass::Gemm::Block::FAG950::FIX_DQ_L0C; // FIX_M (same id as kernel prime)
    static constexpr uint32_t EV_L0A = Catlass::Gemm::Block::FAG950::CELL_DQ_L0A_H128; // M_MTE1, H>128 single slot
    static constexpr uint32_t EV_L0B =
        Catlass::Gemm::Block::FAG950::CELL_DQ_L0B_ALIAS_H128; // aliases CELL_L0B1, H>128 only
    CATLASS_DEVICE
    BlockMmadFAGDQ950()
    {}
    CATLASS_DEVICE
    void Init(Catlass::Arch::Resource<ArchTag>& resource, uint32_t& l1BufAddrStart, uint32_t l0COffset)
    {
        // L1 K tile (the dS L1 tile is passed in; this class owns the K L1 tile).
        l1BTensor_ = resource.l1Buf.template GetBufferByByte<ElementB>(l1BufAddrStart);
        l1BufAddrStart += L1B_TILE_SIZE;
        //  L0A/L0B: two slots for H<=128 (slot s at L0?_TILE_SIZE*s), one slot for H>128.
        for (uint32_t s = 0; s < L0_SLOTS; ++s) {
            l0ATensor_[s] = resource.l0ABuf.template GetBufferByByte<ElementA>(L0A_TILE_SIZE * s);
            l0BTensor_[s] = resource.l0BBuf.template GetBufferByByte<ElementB>(L0B_TILE_SIZE * s);
        }
        l0CTensor_ = resource.l0CBuf.template GetBufferByByte<ElementAccumulator>(l0COffset);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EV_L1K);
        // L0C gate is per-chain (H<=128, same as KV): Init does not self-arm, to avoid
        //   consuming the ⑦ landing token. DQ is head+tail of every chain (initC=true
        //   plus a ⑦ atomic write per block): account = one prime + one ⑦ per block;
        //   each block consumes one isInitC Wait. The first arm comes from the kernel prime.
        if constexpr (L0_SLOTS == 1) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EV_L0C);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EV_L0A);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EV_L0B);
        }
        inited_ = true;
    }
    CATLASS_DEVICE
    ~BlockMmadFAGDQ950()
    {
        // The destructor must be guarded by Init(): otherwise these flags were never set
        //   and WaitFlag blocks forever, hanging kernel teardown.
        // Per-chain gate (H<=128): the destructor does not wait on L0C; the ⑦ landing
        //   token is left for the next chain head.
        if (inited_) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EV_L1K);
            if constexpr (L0_SLOTS == 1) {
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EV_L0C);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EV_L0A);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EV_L0B);
            }
        }
    }
    // actualShape = (s1Real, headSize, s2Real) -> (blockM, blockN, blockK)
    // isInitC: first s2 block (initC=true); later s2 blocks accumulate (initC=false).
    // isLastS2: last s2 block, writes dQ from L0C to GM.
    // copyK: false skips ① K GM->L1 (K is constant within f and already loaded; the L1
    //   data is stable). The ① flag pair and the ⑥ EV_L1K re-arm are skipped together,
    //   so both forms balance under per-block ctor Init / dtor Wait.
    template <class TensorL1DS, class TensorGmK, class TensorGmDQ, class Shape>
    CATLASS_DEVICE void operator()(
        TensorL1DS& tensorL1DS, TensorGmK& tensorGmK, TensorGmDQ& tensorGmDQ, Shape& actualShape, bool isInitC,
        bool isLastS2, bool atomicAdd = false, bool copyK = true, uint32_t l0Slot = 0)
    {
        int32_t blockM = tla::get<0>(actualShape); // s1Real
        int32_t blockN = tla::get<1>(actualShape); // headSize
        int32_t blockK = tla::get<2>(actualShape); // s2Real
        const uint32_t l0S = (L0_SLOTS == 2) ? (l0Slot & 1) : 0;
        const uint32_t evSlotA = (L0_SLOTS == 2) ? l0S : EV_L0A;
        const uint32_t evSlotB = (L0_SLOTS == 2) ? 2 + l0S : EV_L0B;
        // ① K GM->L1 (once per (s1 block, s2 block); skipped when copyK=false)
        auto layoutBInL1 = tla::MakeLayout<ElementB, LayoutTagL1B>(blockK, blockN);
        auto tensorL1B = tla::MakeTensor(l1BTensor_, layoutBInL1, Catlass::Arch::PositionL1{});
        if (copyK) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EV_L1K);
            {
                using CopyGmToL1BOp = typename TileCopy::template CopyGmToL1B<TensorGmK>;
                CopyGmToL1BOp copyGmToL1B;
                auto tensorL1TileB = tla::GetTile(tensorL1B, tla::MakeCoord(0, 0), tla::MakeShape(blockK, blockN));
                auto tensorGmTileB = tla::GetTile(tensorGmK, tla::MakeCoord(0, 0), tla::MakeShape(blockK, blockN));
                copyGmToL1B(tensorL1TileB, tensorGmTileB);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EV_L1K);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EV_L1K);
        }
        // ② Wait for L0C to be free (first s2 block only: consumes the Init FIX_M prime).
        // Non-isInitC blocks accumulate in L0C across s2 (initC=false) and do not run
        //   FixPipe, so L0C is not released. A WaitFlag<FIX_M> here would block forever
        //   because no matching SetFlag exists.
        if constexpr (!NEW_UF) {
            if (isInitC) {
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EV_L0C);
            }
        }
        // H<=128: L0C ordering is handled by the unitFlag chain (mmad 3 + Fixpipe 3),
        //   with scalar FIX_M/M_FIX gates removed (the instruction carries the handshake).
        auto layoutInL0C = tla::MakeLayoutL0C(blockM, blockN);
        auto tensorL0C = tla::MakeTensor(l0CTensor_, layoutInL0C, Catlass::Arch::PositionL0C{});
        // ③ dS L1->L0A (reuses QK's physical L0A space; serialization avoids conflict)
        auto layoutAInL0 = tla::MakeLayout<ElementA, LayoutTagL0A>(blockM, blockK);
        auto tensorL0A = tla::MakeTensor(l0ATensor_[l0S], layoutAInL0, Catlass::Arch::PositionL0A{});
        auto tensorL1TileA = tla::GetTile(tensorL1DS, tla::MakeCoord(0, 0), tla::MakeShape(blockM, blockK));
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(evSlotA);
        copyL1ToL0A(tensorL0A, tensorL1TileA);
        // ④ K L1->L0B
        auto layoutBInL0 = tla::MakeLayout<ElementB, LayoutTagL0B>(blockK, blockN);
        auto tensorL0B = tla::MakeTensor(l0BTensor_[l0S], layoutBInL0, Catlass::Arch::PositionL0B{});
        auto tensorL1TileB = tla::GetTile(tensorL1B, tla::MakeCoord(0, 0), tla::MakeShape(blockK, blockN));
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(evSlotB);
        copyL1ToL0B(tensorL0B, tensorL1TileB);
        // ⑤ Mmad (initC accumulates across s2)
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EV_L0C);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EV_L0C);
        uint32_t tileM = (blockM == 1 ? M_ALIGN : blockM);
        uint32_t tileN = blockN;
        uint32_t tileK = blockK;
        // Every DQ block is a chain tail (written per block) -> always EN_OUTER_LAST;
        constexpr uint8_t MM_UNIT_FLAG = NEW_UF ? 3 : 0;
        tileMmad(tensorL0C, tensorL0A, tensorL0B, tileM, tileN, tileK, isInitC, MM_UNIT_FLAG);
        // ⑥ Release L0A/L0B/L1K (EV_L1K re-arm only when copyK; L0 tokens are slot tokens)
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(evSlotA);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(evSlotB);
        if (copyK) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EV_L1K);
        }
        // ⑦ Last s2: write dQ from L0C to GM (single writer)
        if (isLastS2) {
            if constexpr (NEW_UF) {
                // Fixpipe instruction path: unitFlag=3 handshakes with mmad(3); atomic
                //   accumulation is wrapped by SetAtomicAdd. No FPC interaction and no
                //   scalar M_FIX/PIPE_M/MTE3 gates.
                if (atomicAdd) {
                    AscendC::SetAtomicAdd<ElementC>();
                }
                using CopyL0CToDst = typename TileCopy::template CopyL0CToDst<TensorGmDQ>;
                CopyL0CToDst copyL0CToDst;
                copyL0CToDst(tensorGmDQ, tensorL0C, MM_UNIT_FLAG, Catlass::Gemm::Tile::FixpipeInstr{});
                if (atomicAdd) {
                    AscendC::SetAtomicNone();
                }
            } else {
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EV_L0C);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EV_L0C);
                using CopyL0CToDst = typename TileCopy::template CopyL0CToDst<TensorGmDQ>;
                CopyL0CToDst copyL0CToDst;
                if (atomicAdd) {
                    AscendC::SetAtomicAdd<ElementC>();
                }
                copyL0CToDst(tensorGmDQ, tensorL0C);
                if (atomicAdd) {
                    AscendC::SetAtomicNone();
                }
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EV_L0C);
            }
        }
    }

private:
    bool inited_ = false; // Init executed (dtor guard; some paths never call Init)
    AscendC::LocalTensor<ElementB> l1BTensor_;
    AscendC::LocalTensor<ElementA> l0ATensor_[2]; //  slot list
    AscendC::LocalTensor<ElementB> l0BTensor_[2];
    AscendC::LocalTensor<ElementAccumulator> l0CTensor_;
    CopyL1ToL0A copyL1ToL0A;
    CopyL1ToL0B copyL1ToL0B;
    TileMmad tileMmad;
};

} // namespace Catlass::Gemm::Block

#endif // CATLASS_GEMM_BLOCK_BLOCK_MMAD_FAG_DQ_ASCEND950_HPP
