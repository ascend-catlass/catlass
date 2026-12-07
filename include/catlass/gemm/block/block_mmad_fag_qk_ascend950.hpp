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
 * @file block_mmad_fag_qk_ascend950.hpp
 * @brief BlockMmadFAGQK950: S = Q @ K^T (MM2).
 *
 * Event ids, L0 slots and L1 ownership come from fag_ascend950_events.hpp;
 * this header includes no other FAG block component.
 */

#ifndef CATLASS_GEMM_BLOCK_BLOCK_MMAD_FAG_QK_ASCEND950_HPP
#define CATLASS_GEMM_BLOCK_BLOCK_MMAD_FAG_QK_ASCEND950_HPP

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

// ---- BlockMmadFAGQK950: S = Q @ K^T (MM2) ----
template <
    class DispatchPolicy_, class L1TileShape_, class L0TileShape_, class ElementA_, class ElementB_, class ElementC_,
    class ElementBias_, class TileCopy_, class TileMmad_>
struct BlockMmadFAGQK950 {
public:
    using DispatchPolicy = DispatchPolicy_;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using L1TileShape = L1TileShape_;
    using L0TileShape = L0TileShape_;
    using TileCopy = TileCopy_;
    using TileMmad = TileMmad_;
    using ElementA = ElementA_;
    using ElementB = ElementB_;
    using ElementC = ElementC_;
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
    static constexpr uint32_t L1_TILE_M = tla::get<0>(L1TileShape{});
    static constexpr uint32_t L1_TILE_N = tla::get<1>(L1TileShape{});
    static constexpr uint32_t L1_TILE_K = tla::get<2>(L1TileShape{});
    static constexpr uint32_t L0_TILE_M = tla::get<0>(L0TileShape{});
    static constexpr uint32_t L0_TILE_N = tla::get<1>(L0TileShape{});
    static constexpr uint32_t L0_TILE_K = tla::get<2>(L0TileShape{});
    static constexpr uint32_t L1A_TILE_SIZE = L1_TILE_M * L1_TILE_K * sizeof(ElementA);
    static constexpr uint32_t L1B_TILE_SIZE = L1_TILE_N * L1_TILE_K * sizeof(ElementB);
    static constexpr uint32_t L0A_TILE_SIZE = L0_TILE_M * L0_TILE_K * sizeof(ElementA);
    static constexpr uint32_t L0B_TILE_SIZE = L0_TILE_K * L0_TILE_N * sizeof(ElementB);
    //  L0A/L0B double buffering (same as the reference BuffsDb): the kIdx=1 L1->L0 copy
    //   writes slot1 while the kIdx=0 mmad reads slot0, so there is no structural race.
    //   2*32KB = 64KB fills L0A/L0B exactly; events {0,1}/{2,3} are in the valid domain.
    static constexpr uint32_t L0AB_STAGES = 2;
    static constexpr uint32_t L0C_TILE_SIZE = L0_TILE_M * L0_TILE_N * sizeof(ElementAccumulator);
    static constexpr uint32_t BLOCK_L1_SIZE = (L1A_TILE_SIZE + L1B_TILE_SIZE) * STAGES;
    static constexpr uint32_t BLOCK_L0C_SIZE = L0C_TILE_SIZE * STAGES;
    // L1_TILE_K (full-K L1 layout) may differ from L0_TILE_K (L0 tile K, max 128).
    //   Large heads (192/256) use L0_TILE_K=128 (kLoops>=2) to avoid a single
    //   tileK=192 mmad, which faults on the device.
    static_assert(
        L1_TILE_M == L0_TILE_M && L1_TILE_N == L0_TILE_N,
        "The situation where the basic blocks of L1 and L0 differ on the m, n axes is not supported yet");
    static_assert(L0A_TILE_SIZE * STAGES <= ArchTag::L0A_SIZE, "L0TileShape exceeding the L0A space!");
    static_assert(L0B_TILE_SIZE * STAGES <= ArchTag::L0B_SIZE, "L0TileShape exceeding the L0B space!");
    // H<=128 implies L1_TILE_K(=HDIM) <= 128 == L0_TILE_K, so kLoops==1 and kIdx is
    //   always 0. The kIdx==0 gate below is therefore taken by every H<=128 block.
    static_assert(L1_TILE_K > 128 || L1_TILE_K <= L0_TILE_K, "H<=128 must fit in one L0 K-tile (kLoops==1)");

public:
    CATLASS_DEVICE
    BlockMmadFAGQK950(Arch::Resource<ArchTag>& resource, uint32_t& l1BufAddrStart, uint32_t& l0CBufAddrStart)
    {
        uint32_t l1AOffset = l1BufAddrStart;
        uint32_t l1BOffset = l1AOffset + L1A_TILE_SIZE * STAGES;
        uint32_t l0COffset = l0CBufAddrStart;
        for (uint32_t i = 0; i < STAGES; i++) {
            l1ATensorList_[i] = resource.l1Buf.template GetBufferByByte<ElementA>(l1AOffset + L1A_TILE_SIZE * i);
            l1BTensorList_[i] = resource.l1Buf.template GetBufferByByte<ElementB>(l1BOffset + L1B_TILE_SIZE * i);
            l0CTensorList_[i] =
                resource.l0CBuf.template GetBufferByByte<ElementAccumulator>(l0COffset + L0C_TILE_SIZE * i);
            l1AEventList_[i] = Catlass::Gemm::Block::FAG950::L1Q_QK_A + i;          // MTE1_MTE2 domain
            l1BEventList_[i] = Catlass::Gemm::Block::FAG950::L1Q_QK_A + i + STAGES; // MTE1_MTE2 domain (STAGES=1 -> 3)
            l0CEventList_[i] = Catlass::Gemm::Block::FAG950::FIX_QK_L0C + i;        // FIX_M domain
            //  Reference: with Fixpipe NZ2ND (ROW_MAJOR) enabled, Mmad must prioritize N.
            //   SetMMRowMajor/SetMMLayoutTransform(true) sets a global CTRL bit, as the reference does.
            if ASCEND_IS_NOT_AIV {
                AscendC::SetMMLayoutTransform(true);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList_[i]);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList_[i]);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CEventList_[i]);
        }
        //  The L0C unit-flag state is unknown at kernel start; reset it (AIC).
        if ASCEND_IS_NOT_AIV {
            auto tUf0 = resource.l0CBuf.template GetBufferByByte<ElementAccumulator>(l0COffset);
            AscendC::SetFixPipeConfig(tUf0, true);
        }
        //  L0A/L0B double-slot allocation + prime (global tokens CELL_L0A0/1, CELL_L0B0/1, shared with PV)
        for (uint32_t i = 0; i < L0AB_STAGES; i++) {
            l0ATensorList_[i] = resource.l0ABuf.template GetBufferByByte<ElementA>(L0A_TILE_SIZE * i);
            l0BTensorList_[i] = resource.l0BBuf.template GetBufferByByte<ElementB>(L0B_TILE_SIZE * i);
            l0AEventList_[i] = Catlass::Gemm::Block::FAG950::CELL_L0A0 + i;
            l0BEventList_[i] = Catlass::Gemm::Block::FAG950::CELL_L0B0 + i;
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEventList_[i]);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEventList_[i]);
        }
        l1BufAddrStart += BLOCK_L1_SIZE; //  L1 double buffer doubles the previous reservation
        l0CBufAddrStart += BLOCK_L0C_SIZE;
    }
    CATLASS_DEVICE
    ~BlockMmadFAGQK950()
    {
        if ASCEND_IS_NOT_AIV {
            AscendC::SetMMLayoutTransform(false); //  restore the default
        }
        for (uint32_t i = 0; i < STAGES; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList_[i]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList_[i]);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CEventList_[i]);
        }
        for (uint32_t i = 0; i < L0AB_STAGES; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventList_[i]);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEventList_[i]);
        }
    }

public:
    //  Preload the next Q (A) tile: the caller invokes this after operator() when another
    //  block follows in the same f (kLoops==1 convention, H128). Wait for the free slot,
    //  copy the full K slice, then set the landing token without waiting.
    bool aPreloaded_ = false;
    template <class TensorA, class Shape>
    CATLASS_DEVICE void PreloadNextA(TensorA& tensorA, Shape& actualShape)
    {
        int32_t blockM = tla::get<0>(actualShape);
        int32_t blockK = tla::get<2>(actualShape);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList_[l1AListId_]);
        auto layoutAInL1 = tla::MakeLayout<ElementA, LayoutTagL1A>(blockM, blockK);
        auto tensorL1A = tla::MakeTensor(l1ATensorList_[l1AListId_], layoutAInL1, Arch::PositionL1{});
        CopyInL1A(tensorL1A, tensorA, blockM, blockK, 0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList_[l1AListId_]);
        aPreloaded_ = true;
    }
    template <class TensorA, class TensorB, class TensorC, class Shape>
    CATLASS_DEVICE void operator()(
        TensorA& tensorA, TensorB& tensorB, TensorC& tensorC, AscendC::GlobalTensor<int32_t>& blockTable,
        Shape& actualShape, int64_t taskId, int32_t blockSize, bool isFirstLoop = false, bool isLastLoop = false,
        bool copyB = true) //  K is constant within f: non-first blocks skip the GM->L1 reload
    {
        int32_t blockM = tla::get<0>(actualShape);
        int32_t blockN = tla::get<1>(actualShape);
        int32_t blockK = tla::get<2>(actualShape);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CEventList_[l0CListId_]);
        auto layoutInL0C = tla::MakeLayoutL0C(blockM, blockN);
        auto tensorL0C = tla::MakeTensor(l0CTensorList_[l0CListId_], layoutInL0C, Arch::PositionL0C{});
        if (unlikely(isFirstLoop) && !aPreloaded_) { //  PreloadNextA already consumed the slot token
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList_[l1AListId_]);
        }
        int32_t kLoops = (blockK + L0_TILE_K - 1) / L0_TILE_K;
        for (int32_t kIdx = 0; kIdx < kLoops; ++kIdx) {
            int32_t tileK;
            if (kIdx == kLoops - 1) {
                int32_t tailSize = blockK % L0_TILE_K;
                tileK = tailSize ? tailSize : L0_TILE_K;
            } else {
                tileK = L0_TILE_K;
            }
            // L1A layout uses tileK; large heads load the K dimension in 128/64 chunks.
            auto layoutAInL1 = tla::MakeLayout<ElementA, LayoutTagL1A>(blockM, tileK);
            auto tensorL1A = tla::MakeTensor(l1ATensorList_[l1AListId_], layoutAInL1, Arch::PositionL1{});
            if (unlikely(isFirstLoop)) {
                if (aPreloaded_) { //  consume PreloadNextA: wait only for the landing token
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList_[l1AListId_]);
                    aPreloaded_ = false;
                } else {
                    CopyInL1A(tensorL1A, tensorA, blockM, tileK, kIdx * L0_TILE_K);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList_[l1AListId_]);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList_[l1AListId_]);
                }
            }
            // H>128 keeps the full K tile resident: L1B is always [blockK, blockN], loaded
            //   only at kIdx==0, then read by row slices. This saves a GM->L1 copy for kIdx>0.
            //   Load into full-tile slices per kIdx: Nd2Nz dValue must match the K chunk.
            //   A full 192 tile faults; per-block dValue fixes it (128/64 are powers of two).
            constexpr bool K_FULL_L1 = (L1_TILE_K >= 192); // H256/H192 full-tile residency
            auto layoutBInL1 = tla::MakeLayout<ElementB, LayoutTagL1B>(K_FULL_L1 ? blockK : tileK, blockN);
            auto tensorL1B = tla::MakeTensor(l1BTensorList_[l1BListId_], layoutBInL1, Arch::PositionL1{});
            if (copyB && (!K_FULL_L1 || kIdx == 0)) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList_[l1BListId_]);
                if constexpr (K_FULL_L1) {
                    using CopyGmToL1BOp = typename TileCopy::template CopyGmToL1B<TensorB>;
                    CopyGmToL1BOp copyGmToL1BFull;
                    for (int32_t kIdx2 = 0; kIdx2 < kLoops; ++kIdx2) {
                        const int32_t tileK2 =
                            (kIdx2 == kLoops - 1) && (blockK % L0_TILE_K) ? (blockK % L0_TILE_K) : L0_TILE_K;
                        auto dstSlice =
                            GetTile(tensorL1B, tla::MakeCoord(kIdx2 * L0_TILE_K, 0), tla::MakeShape(tileK2, blockN));
                        auto srcSlice =
                            GetTile(tensorB, tla::MakeCoord(kIdx2 * L0_TILE_K, 0), tla::MakeShape(tileK2, blockN));
                        copyGmToL1BFull(dstSlice, srcSlice);
                    }
                } else {
                    CopyInL1B(tensorL1B, tensorB, blockTable, tileK, blockN, kIdx * L0_TILE_K, blockSize);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList_[l1BListId_]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList_[l1BListId_]);
            }
            auto layoutAInL0 = tla::MakeLayout<ElementA, LayoutTagL0A>(blockM, tileK);
            auto tensorL0A = tla::MakeTensor(l0ATensorList_[l0ListId_], layoutAInL0, Arch::PositionL0A{});
            // L1A layout is per tileK; the coordinate is always (0,0).
            auto tensorL1TileA = GetTile(tensorL1A, tla::MakeCoord(0, 0), tla::MakeShape(blockM, tileK));
            //  Slot-free Wait (the following PIPE_ALL cannot be downgraded).
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventList_[l0ListId_]);
            copyL1ToL0A(tensorL0A, tensorL1TileA);
            // H64 takes the qk_sched path; for H<=128 kLoops==1 (see the kIdx==0 gate below).
            auto layoutBInL0 = tla::MakeLayout<ElementB, LayoutTagL0B>(tileK, blockN);
            auto tensorL0B = tla::MakeTensor(l0BTensorList_[l0ListId_], layoutBInL0, Arch::PositionL0B{});
            //  With a resident full tile, read row slices by kIdx (layout is [blockK, blockN]).
            auto tensorL1TileB =
                GetTile(tensorL1B, tla::MakeCoord(K_FULL_L1 ? kIdx * L0_TILE_K : 0, 0), tla::MakeShape(tileK, blockN));
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEventList_[l0ListId_]);
            copyL1ToL0B(tensorL0B, tensorL1TileB);
            // kIdx==0: full drain after BOTH L0 copies, before the mmad.
            //   Semantically correct position: wait for the current block's L1->L0A+L0B
            //   copies to complete; the old between-copies B3 could only drain L0A.
            //   H>128: kIdx==1 does NOT need this gate: it never had a mid barrier, and the
            //   post-copy drain at kIdx==0 already covers the cross-block L0A hazard.
            //   Keeping it for kIdx==1 costs an extra full drain (+~5% total) for no gain.
            //   H<=128: kLoops==1, so kIdx is always 0 and shares the H>128 path.
            if (kIdx == 0) {
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            // Load-complete gate: wait for all L1->L0 copies before issuing the mmad.
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0CEventList_[l0CListId_]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0CEventList_[l0CListId_]);
            if (copyB && (!K_FULL_L1 || kIdx == 0)) { //  re-arm together with the load (only kIdx=0 for a full tile)
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList_[l1BListId_]);
            }
            l1BListId_ = (l1BListId_ + 1 < STAGES) ? (l1BListId_ + 1) : 0;
            bool initC = kIdx == 0;
            uint32_t tileM = (blockM == 1 ? M_ALIGN : blockM);
            uint32_t tileN = blockN;
            //  Reference unit-flag chain (matmul.h MatmulK): 0b10(2) for non-final rounds,
            //   0b11(3) for the final round; the hardware chain orders the last mmad and fixpipe.
            tileMmad(tensorL0C, tensorL0A, tensorL0B, tileM, tileN, tileK, initC, (kIdx == kLoops - 1) ? 3 : 2);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEventList_[l0ListId_]);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEventList_[l0ListId_]);
            l0ListId_ = (l0ListId_ + 1 < L0AB_STAGES) ? (l0ListId_ + 1) : 0;
        }
        if (unlikely(isLastLoop)) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList_[l1AListId_]);
            l1AListId_ = (l1AListId_ + 1 < STAGES) ? (l1AListId_ + 1) : 0;
        }
        //  In the reference unitFlag mode, mmad->fixpipe is empty, but its instruction
        //  density is about twice ours; the extra pipeline-management instructions
        //  provide natural spacing. Our lower density would expose cross-pipe latency,
        //  so PipeBarrier<PIPE_ALL> forces every pipe to complete as a deterministic probe.
        // There is no scalar wait between fixpipe and mmad: the unitFlag chain
        //   (EN_OUTER_LAST) orders them and both tileMmad/copyL0CToDst pass 3.
        //   A scalar sleep would only serialize the scalar stream.
        using CopyL0CToDst = typename TileCopy::template CopyL0CToDst<TensorC>;
        CopyL0CToDst copyL0CToDst;
        //  fixpipe uses the unit-flag chain (same as the reference IterateMmQK/DyV: EN_OUTER_LAST)
        copyL0CToDst(tensorC, tensorL0C, 3);
        //  The unit-flag accounting of dual-dst fixpipe (each sub moves M/2) and mmad
        //   (writes the full block) may diverge; the reference documents this as
        //   "may cause an execution exception". Reset all L0C unit flags to 0 after
        //   fixpipe so the next mmad(2) write-wait passes immediately.
        if ASCEND_IS_NOT_AIV {
            AscendC::SetFixPipeConfig(l0CTensorList_[l0CListId_], true);
        }
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CEventList_[l0CListId_]);
        l0CListId_ = (l0CListId_ + 1 < STAGES) ? (l0CListId_ + 1) : 0;
    }

private:
    template <class TensorL1A, class TensorA>
    CATLASS_DEVICE void CopyInL1A(TensorL1A& tensorL1A, TensorA& tensorA, int32_t tileM, int32_t tileK, int32_t kOffset)
    {
        using CopyGmToL1A = typename TileCopy::template CopyGmToL1A<TensorA>;
        CopyGmToL1A copyGmToL1A;
        auto tensorTileA = GetTile(tensorA, tla::MakeCoord(0, kOffset), tla::MakeShape(tileM, tileK));
        // L1A layout uses tileK; the destination coordinate is always (0,0).
        auto tensorL1TileA = GetTile(tensorL1A, tla::MakeCoord(0, 0), tla::MakeShape(tileM, tileK));
        copyGmToL1A(tensorL1TileA, tensorTileA);
    }
    template <class TensorL1B, class TensorB>
    CATLASS_DEVICE void CopyInL1B(
        TensorL1B& tensorL1B, TensorB& tensorB, AscendC::GlobalTensor<int32_t>& blockTable, int32_t tileK,
        int32_t tileN, int32_t kOffset, int32_t blockSize)
    {
        using CopyGmToL1B = typename TileCopy::template CopyGmToL1B<TensorB>;
        CopyGmToL1B copyGmToL1B;
        if constexpr (PAGED_CACHE_FLAG_) {
            int32_t copyColCnt = 0;
            int32_t blockLoops = (tileN + blockSize - 1) / blockSize;
            for (int32_t blockIdx = 0; blockIdx < blockLoops; ++blockIdx) {
                int32_t curCopyCol = blockIdx == blockLoops - 1 ? tileN - copyColCnt : blockSize;
                int32_t idInBlockTable = blockTable.GetValue(blockIdx);
                auto tensorL1TileB =
                    GetTile(tensorL1B, tla::MakeCoord(0, copyColCnt), tla::MakeShape(tileK, curCopyCol));
                auto tensorTileB = GetTile(
                    tensorB, tla::MakeCoord(kOffset, idInBlockTable * blockSize), tla::MakeShape(tileK, curCopyCol));
                copyGmToL1B(tensorL1TileB, tensorTileB);
                copyColCnt += curCopyCol;
            }
        } else {
            auto tensorTileB = GetTile(tensorB, tla::MakeCoord(kOffset, 0), tla::MakeShape(tileK, tileN));
            //  The B L1 destination is a tileK GetTile: for a tail tile with tileK=64,
            //   Nd2Nz must use dValue=64 (a full-tile dValue=128 corrupts the second K chunk).
            auto tensorL1TileB = GetTile(tensorL1B, tla::MakeCoord(0, 0), tla::MakeShape(tileK, tileN));
            copyGmToL1B(tensorL1TileB, tensorTileB);
        }
    }

public:
    CATLASS_DEVICE AscendC::LocalTensor<ElementA>& L1ATensor()
    {
        return l1ATensorList_[0];
    }
    CATLASS_DEVICE AscendC::LocalTensor<ElementB>& L1BTensor()
    {
        return l1BTensorList_[0];
    }

private:
    static constexpr uint16_t M_ALIGN = 16;
    //  All event ids come from the FAG950 table above:
    //   l1A=L1Q_QK_A(2), l1B=L1Q_QK_B(3) [MTE1_MTE2]; l0C=FIX_QK_L0C(2) [FIX_M];
    //   l0A=CELL_L0A0/1, l0B=CELL_L0B0/1 [M_MTE1 global slot tokens, shared with PV].
    AscendC::LocalTensor<ElementA> l1ATensorList_[STAGES];
    AscendC::LocalTensor<ElementB> l1BTensorList_[STAGES];
    AscendC::LocalTensor<ElementA> l0ATensorList_[L0AB_STAGES];
    AscendC::LocalTensor<ElementB> l0BTensorList_[L0AB_STAGES];
    AscendC::LocalTensor<ElementAccumulator> l0CTensorList_[STAGES];
    int32_t l1AEventList_[STAGES];
    int32_t l1BEventList_[STAGES];
    int32_t l0AEventList_[L0AB_STAGES];
    int32_t l0BEventList_[L0AB_STAGES];
    int32_t l0CEventList_[STAGES];
    uint32_t l1AListId_{0};
    uint32_t l1BListId_{0};
    uint32_t l0ListId_{0};
    uint32_t l0CListId_{0};
    CopyL1ToL0A copyL1ToL0A;
    CopyL1ToL0B copyL1ToL0B;
    TileMmad tileMmad;
};

} // namespace Catlass::Gemm::Block

#endif // CATLASS_GEMM_BLOCK_BLOCK_MMAD_FAG_QK_ASCEND950_HPP
