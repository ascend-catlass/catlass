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
 * @file block_mmad_fag_qk_sched_ascend950.hpp
 * @brief BlockMmadFAGQKSched950: four-step QK scheduler for the H64 MM2.
 *
 * Event ids, L0 slots and L1 ownership come from fag_ascend950_events.hpp;
 * this header includes no other FAG block component.
 */

#ifndef CATLASS_GEMM_BLOCK_BLOCK_MMAD_FAG_QK_SCHED_ASCEND950_HPP
#define CATLASS_GEMM_BLOCK_BLOCK_MMAD_FAG_QK_SCHED_ASCEND950_HPP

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

// ---- BlockMmadFAGQKSched950: four-step QK scheduler for H64 MM2 ----
template <
    class DispatchPolicy_, class L1TileShape_, class L0TileShape_, class ElementA_, class ElementB_, class ElementC_,
    class TileCopy_, class TileMmad_>
struct BlockMmadFAGQKSched950 {
public:
    using DispatchPolicy = DispatchPolicy_;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using L1TileShape = L1TileShape_;
    using L0TileShape = L0TileShape_;
    using ElementA = ElementA_;
    using ElementB = ElementB_;
    using ElementC = ElementC_;
    using TileCopy = TileCopy_;
    using TileMmad = TileMmad_;
    using ElementAccumulator = typename TileCopy::ElementAccumulator;
    using CopyL1ToL0A = typename TileCopy::CopyL1ToL0A;
    using CopyL1ToL0B = typename TileCopy::CopyL1ToL0B;
    using LayoutTagA = typename TileCopy::LayoutTagA;
    using LayoutTagB = typename TileCopy::LayoutTagB;
    using LayoutTagC = typename TileCopy::LayoutTagC;
    using LayoutTagL1A = typename TileCopy::LayoutTagL1A;
    using LayoutTagL1B = typename TileCopy::LayoutTagL1B;
    using LayoutTagL0A = typename TileCopy::LayoutTagL0A;
    using LayoutTagL0B = typename TileCopy::LayoutTagL0B;

    static constexpr uint32_t STAGES = DispatchPolicy::STAGES;
    static constexpr bool PAGED_CACHE_FLAG_ = DispatchPolicy::PAGED_CACHE_FLAG;
    static constexpr uint32_t kL0Slots = 2; // number of L0A/L0B physical slots
    static constexpr uint32_t L1_TILE_M = tla::get<0>(L1TileShape{});
    static constexpr uint32_t L1_TILE_N = tla::get<1>(L1TileShape{});
    static constexpr uint32_t L1_TILE_K = tla::get<2>(L1TileShape{});
    static constexpr uint32_t L0_TILE_M = tla::get<0>(L0TileShape{});
    static constexpr uint32_t L0_TILE_N = tla::get<1>(L0TileShape{});
    static constexpr uint32_t L0_TILE_K = tla::get<2>(L0TileShape{});
    static constexpr uint32_t L1A_TILE_SIZE = L1_TILE_M * L1_TILE_K * sizeof(ElementA);
    static constexpr uint32_t L1B_TILE_SIZE = L1_TILE_N * L1_TILE_K * sizeof(ElementB);
    // L0 tile size (L0A/L0B: 32KB x 2 slots = 64KB, same address and size as BlockMmadFAGQK950)
    static constexpr uint32_t L0A_TILE_SIZE = L0_TILE_M * L0_TILE_K * sizeof(ElementA);
    static constexpr uint32_t L0B_TILE_SIZE = L0_TILE_K * L0_TILE_N * sizeof(ElementB);
    static constexpr uint32_t L0C_TILE_SIZE = L0_TILE_M * L0_TILE_N * sizeof(ElementAccumulator);
    static constexpr uint32_t BLOCK_L1_SIZE = (L1A_TILE_SIZE + L1B_TILE_SIZE) * STAGES;
    static constexpr uint32_t BLOCK_L0C_SIZE = L0C_TILE_SIZE * STAGES;

    static_assert(
        L1_TILE_M == L0_TILE_M && L1_TILE_N == L0_TILE_N,
        "L1/L0 m,n must match (same constraint as BlockMmadFAGQK950)");
    static_assert(L0A_TILE_SIZE * kL0Slots <= ArchTag::L0A_SIZE, "L0A slots exceed L0A space!");
    static_assert(L0B_TILE_SIZE * kL0Slots <= ArchTag::L0B_SIZE, "L0B slots exceed L0B space!");

public:
    /// Constructor: same signature as BlockMmadFAGQK950 (advances the l1/l0C allocation
    ///        cursors by reference), so the kernel only swaps the type alias and the
    ///        downstream (dO/PV/MM345) L1/L0C addresses stay unchanged.
    CATLASS_DEVICE
    BlockMmadFAGQKSched950(Arch::Resource<ArchTag>& resource, uint32_t& l1BufAddrStart, uint32_t& l0CBufAddrStart)
    {
        uint32_t l1AOffset = l1BufAddrStart;
        uint32_t l1BOffset = l1AOffset + L1A_TILE_SIZE * STAGES;
        uint32_t l0COffset = l0CBufAddrStart;
        for (uint32_t i = 0; i < STAGES; i++) {
            l1ATensorList_[i] = resource.l1Buf.template GetBufferByByte<ElementA>(l1AOffset + L1A_TILE_SIZE * i);
            l1BTensorList_[i] = resource.l1Buf.template GetBufferByByte<ElementB>(l1BOffset + L1B_TILE_SIZE * i);
            l0CTensorList_[i] =
                resource.l0CBuf.template GetBufferByByte<ElementAccumulator>(l0COffset + L0C_TILE_SIZE * i);
            // Event ids are anchored to the FAG950 table (identical to BlockMmadFAGQK950)
            l1AEventList_[i] = Catlass::Gemm::Block::FAG950::L1Q_QK_A + i;          // MTE1_MTE2 domain
            l1BEventList_[i] = Catlass::Gemm::Block::FAG950::L1Q_QK_A + i + STAGES; // MTE1_MTE2 domain
            l0CEventList_[i] = Catlass::Gemm::Block::FAG950::FIX_QK_L0C + i;        // FIX_M domain
            if ASCEND_IS_NOT_AIV {
                AscendC::SetMMLayoutTransform(true); //  NZ2ND requires N priority
            }
            // Same prime as the component constructor (Set before any Wait, 1:1 per token)
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList_[i]);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList_[i]);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CEventList_[i]);
        }
        if ASCEND_IS_NOT_AIV { //  L0C unit-flag state is unknown at start; reset it
            auto tUf0 = resource.l0CBuf.template GetBufferByByte<ElementAccumulator>(l0COffset);
            AscendC::SetFixPipeConfig(tUf0, true);
        }
        // L0A/L0B double slots + token prime (CELL_L0A0/1, CELL_L0B0/1, shared with PV)
        for (uint32_t i = 0; i < kL0Slots; i++) {
            l0ATensorList_[i] = resource.l0ABuf.template GetBufferByByte<ElementA>(L0A_TILE_SIZE * i);
            l0BTensorList_[i] = resource.l0BBuf.template GetBufferByByte<ElementB>(L0B_TILE_SIZE * i);
            l0AEventList_[i] = Catlass::Gemm::Block::FAG950::CELL_L0A0 + i;
            l0BEventList_[i] = Catlass::Gemm::Block::FAG950::CELL_L0B0 + i;
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEventList_[i]);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEventList_[i]);
        }
        l1BufAddrStart += BLOCK_L1_SIZE;   // same as the component constructor: 32KB (H64)
        l0CBufAddrStart += BLOCK_L0C_SIZE; // same as the component constructor: 64KB
    }

    CATLASS_DEVICE
    ~BlockMmadFAGQKSched950()
    {
        if ASCEND_IS_NOT_AIV {
            AscendC::SetMMLayoutTransform(false);
        }
        for (uint32_t i = 0; i < STAGES; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList_[i]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList_[i]);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CEventList_[i]);
        }
        for (uint32_t i = 0; i < kL0Slots; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventList_[i]);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEventList_[i]);
        }
    }

public:
    // ======================= Four fine-grained steps (ordered by the kernel) =======================
    // [Step 1] LoadA: L1 -> L0A. Issue only (wait slot token + copy + PIPE_ALL); on return
    //   the L1A slot may be reloaded.
    //   slot       : L0A physical slot 0/1 (kernel passes the block parity, matching l0ListId_)
    //   shape      : (blockM, blockN, blockK)
    //   fillEvent  : L1A fill flag (pool path MTE2_MTE1); 0xFF = no L1 gate (operator() form)
    template <class Shape>
    CATLASS_DEVICE void LoadA(uint32_t slot, Shape const& shape, uint32_t fillEvent = 0xFFu)
    {
        int32_t blockM = tla::get<0>(shape);
        int32_t blockK = tla::get<2>(shape);
        // Entry L0C slot gate; must precede copyA (same as Mm2CopyA).
        //   With STAGES=1, l0CListId_ is always 0, so this maps to l0cSlot 0.
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CEventList_[l0CListId_]);
        auto layoutAInL1 = tla::MakeLayout<ElementA, LayoutTagL1A>(blockM, blockK);
        auto layoutAInL0 = tla::MakeLayout<ElementA, LayoutTagL0A>(blockM, blockK);
        auto tensorL1A = tla::MakeTensor(l1ATensorList_[l1AListId_], layoutAInL1, Arch::PositionL1{});
        auto tensorL0A = tla::MakeTensor(l0ATensorList_[slot], layoutAInL0, Arch::PositionL0A{});
        if (fillEvent != 0xFFu) { // wait for the L1 tile landing (pool MarkFilled)
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(fillEvent);
        }
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventList_[slot]);
        copyL1ToL0A(tensorL0A, tla::GetTile(tensorL1A, tla::MakeCoord(0, 0), tla::MakeShape(blockM, blockK)));
        //  Slot-free Wait + A-B barrier (PIPE_ALL is preserved in this stage).
        // Both PIPE_ALL barriers currently act as pacing and deadlock prevention, not
        //   merely as in-core drains. Removing them (or downgrading to a single-pipe
        //   barrier) causes H128 hangs / H192 wrong results / H64 batch timeouts.
        //   Replacing them with pure nop delays works, so the active ingredient is
        //   time, not ordering. Propagating the H>128 S-slot distance-2 backpressure
        //   to H<=128 is not a substitute either.
        //   The real dependency is still open; the target is a releasable, bounded
        //   cross-core token. Do not remove either barrier without full validation,
        //   including timing perturbation and nop substitution.
    }

    // [Step 2] LoadB: L1 -> L0B + load-complete gate (MTE1_M). Issue only.
    template <class Shape>
    CATLASS_DEVICE void LoadB(uint32_t slot, Shape const& shape, uint32_t fillEvent = 0xFFu)
    {
        int32_t blockN = tla::get<1>(shape);
        int32_t blockK = tla::get<2>(shape);
        auto layoutBInL1 = tla::MakeLayout<ElementB, LayoutTagL1B>(blockK, blockN);
        auto layoutBInL0 = tla::MakeLayout<ElementB, LayoutTagL0B>(blockK, blockN);
        auto tensorL1B = tla::MakeTensor(l1BTensorList_[l1BListId_], layoutBInL1, Arch::PositionL1{});
        auto tensorL0B = tla::MakeTensor(l0BTensorList_[slot], layoutBInL0, Arch::PositionL0B{});
        if (fillEvent != 0xFFu) { // wait for the L1 tile landing
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(fillEvent);
        }
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEventList_[slot]);
        copyL1ToL0B(tensorL0B, tla::GetTile(tensorL1B, tla::MakeCoord(0, 0), tla::MakeShape(blockK, blockN)));
        AscendC::PipeBarrier<PIPE_ALL>();
        // Load-complete gate: wait for all L1->L0 copies before the mmad (the depth-0
        //   serializer; preserved in this stage).
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0CEventList_[l0CListId_]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0CEventList_[l0CListId_]);
    }

    // [Step 3] Compute: one mmad (initC=1, unitFlag=3; single K block, matching H64 kLoops==1)
    template <class Shape>
    CATLASS_DEVICE void Compute(uint32_t slot, uint32_t l0cSlot, Shape const& shape)
    {
        int32_t blockM = tla::get<0>(shape);
        int32_t blockN = tla::get<1>(shape);
        int32_t blockK = tla::get<2>(shape);
        uint32_t tileM = (blockM == 1 ? M_ALIGN : blockM);
        auto layoutInL0C = tla::MakeLayoutL0C(blockM, blockN);
        auto tensorL0C = tla::MakeTensor(l0CTensorList_[l0cSlot], layoutInL0C, Arch::PositionL0C{});
        auto tensorL0A = tla::MakeTensor(
            l0ATensorList_[slot], tla::MakeLayout<ElementA, LayoutTagL0A>(blockM, blockK), Arch::PositionL0A{});
        auto tensorL0B = tla::MakeTensor(
            l0BTensorList_[slot], tla::MakeLayout<ElementB, LayoutTagL0B>(blockK, blockN), Arch::PositionL0B{});
        tileMmad(tensorL0C, tensorL0A, tensorL0B, tileM, blockN, blockK, true, 3);
        // mmad consumed the operands -> return the L0A/L0B slots
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEventList_[slot]);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEventList_[slot]);
    }

    // [Step 4] Store: fixpipe (L0C -> dst).
    //   All fixpipe parameters (nSize / mSize / srcStride / dstStride / dualDstCtl) come
    //   from TileCopy's CopyL0CToUBTla<SPLIT_M>, the same functor and destination tensor
    //   used by operator() (SPLIT_M: nSize=RoundUp(N,16), mSize=RoundUp(M,2),
    //   dstStride=dst.stride(0), dualDstCtl=1); nothing is overridden here.
    template <class TensorDst, class Shape>
    CATLASS_DEVICE void Store(uint32_t l0cSlot, TensorDst& dst, Shape const& shape)
    {
        int32_t blockM = tla::get<0>(shape);
        int32_t blockN = tla::get<1>(shape);
        auto layoutInL0C = tla::MakeLayoutL0C(blockM, blockN);
        auto tensorL0C = tla::MakeTensor(l0CTensorList_[l0cSlot], layoutInL0C, Arch::PositionL0C{});
        using CopyL0CToDst = typename TileCopy::template CopyL0CToDst<TensorDst>;
        CopyL0CToDst copyL0CToDst;
        // unit-flag chain EN_OUTER_LAST
        copyL0CToDst(dst, tensorL0C, 3);
        // dual-dst fixpipe and mmad unit-flag accounting diverges -> reset
        if ASCEND_IS_NOT_AIV {
            AscendC::SetFixPipeConfig(l0CTensorList_[l0cSlot], true);
        }
        // L0C slot return + rotation (STAGES=1 means always 0; the kernel passes the slot)
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CEventList_[l0cSlot]);
        l0CListId_ = (l0CListId_ + 1 < STAGES) ? (l0CListId_ + 1) : 0;
    }

    // ======================= Kernel queries (for cross-block pipelining) =======================

    // L1 slot handles (the kernel pool loader writes these tiles directly)
    CATLASS_DEVICE AscendC::LocalTensor<ElementA>& L1ATensor()
    {
        return l1ATensorList_[l1AListId_];
    }
    CATLASS_DEVICE AscendC::LocalTensor<ElementB>& L1BTensor()
    {
        return l1BTensorList_[l1BListId_];
    }

    // ----  Preload the next Q (A) tile: same semantics as the component (H128 only) ----
    template <class TensorA, class Shape>
    CATLASS_DEVICE void PreloadNextA(TensorA& tensorA, Shape& actualShape)
    {
        int32_t blockM = tla::get<0>(actualShape);
        int32_t blockK = tla::get<2>(actualShape);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList_[l1AListId_]);
        auto layoutAInL1 = tla::MakeLayout<ElementA, LayoutTagL1A>(blockM, blockK);
        auto tensorL1A = tla::MakeTensor(l1ATensorList_[l1AListId_], layoutAInL1, Arch::PositionL1{});
        using CopyGmToL1A = typename TileCopy::template CopyGmToL1A<TensorA>;
        CopyGmToL1A copyGmToL1A;
        auto tensorTileA = tla::GetTile(tensorA, tla::MakeCoord(0, 0), tla::MakeShape(blockM, blockK));
        auto tensorL1TileA = tla::GetTile(tensorL1A, tla::MakeCoord(0, 0), tla::MakeShape(blockM, blockK));
        copyGmToL1A(tensorL1TileA, tensorTileA);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList_[l1AListId_]);
    }

private:
    static constexpr uint16_t M_ALIGN = 16;
    AscendC::LocalTensor<ElementA> l1ATensorList_[STAGES];
    AscendC::LocalTensor<ElementB> l1BTensorList_[STAGES];
    AscendC::LocalTensor<ElementA> l0ATensorList_[kL0Slots];
    AscendC::LocalTensor<ElementB> l0BTensorList_[kL0Slots];
    AscendC::LocalTensor<ElementAccumulator> l0CTensorList_[STAGES];
    int32_t l1AEventList_[STAGES];
    int32_t l1BEventList_[STAGES];
    int32_t l0AEventList_[kL0Slots];
    int32_t l0BEventList_[kL0Slots];
    int32_t l0CEventList_[STAGES];
    uint32_t l1AListId_{0};
    uint32_t l1BListId_{0};
    uint32_t l0CListId_{0};
    CopyL1ToL0A copyL1ToL0A;
    CopyL1ToL0B copyL1ToL0B;
    TileMmad tileMmad;
};

} // namespace Catlass::Gemm::Block

#endif // CATLASS_GEMM_BLOCK_BLOCK_MMAD_FAG_QK_SCHED_ASCEND950_HPP
