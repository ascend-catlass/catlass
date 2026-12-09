/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_GEMM_BLOCK_BLOCK_MMAD_ASCEND950_MLA_PV_HPP
#define CATLASS_GEMM_BLOCK_BLOCK_MMAD_ASCEND950_MLA_PV_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/helper.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/gemm/tile/ascend950/copy_l0c_to_ub.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

namespace Catlass::Gemm::Block {

template <
    class L1TileShape_, class L0TileShape_, class AType_, class BType_, class CType_, class BiasType_, class TileCopy_,
    class TileMmad_>
struct BlockMmad<
    MmadAscend950MLAPV, L1TileShape_, L0TileShape_, AType_, BType_, CType_, BiasType_, TileCopy_, TileMmad_> {
public:
    using DispatchPolicy = MmadAscend950MLAPV;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using L1TileShape = L1TileShape_;
    using L0TileShape = L0TileShape_;
    using ElementA = typename AType_::Element;
    using LayoutA = typename AType_::Layout;
    using ElementB = typename BType_::Element;
    using LayoutB = typename BType_::Layout;
    using ElementC = typename CType_::Element;
    using LayoutC = typename CType_::Layout;
    using TileMmad = TileMmad_;
    using CopyL1ToL0A = typename TileCopy_::CopyL1ToL0A;
    using CopyL1ToL0B = typename TileCopy_::CopyL1ToL0B;
    using ElementAccumulator =
        typename Gemm::helper::ElementAccumulatorSelector<ElementA, ElementB>::ElementAccumulator;
    using LayoutAInL1 = typename CopyL1ToL0A::LayoutSrc;
    using LayoutBInL1 = typename CopyL1ToL0B::LayoutSrc;
    using LayoutAInL0 = typename CopyL1ToL0A::LayoutDst;
    using LayoutBInL0 = typename CopyL1ToL0B::LayoutDst;
    using L1AAlignHelper = Gemm::helper::L1AlignHelper<ElementA, LayoutA>;
    using L1BAlignHelper = Gemm::helper::L1AlignHelper<ElementB, LayoutB>;

    static constexpr uint32_t STAGES = DispatchPolicy::STAGES;
    static constexpr uint32_t L1A_SIZE = L1TileShape::M * L1TileShape::K * sizeof(ElementA);
    static constexpr uint32_t L1B_SIZE = L1TileShape::N * L1TileShape::K * sizeof(ElementB);
    static constexpr uint32_t L0A_PINGPONG_BUF_SIZE = ArchTag::L0A_SIZE / STAGES;
    static constexpr uint32_t L0B_PINGPONG_BUF_SIZE = ArchTag::L0B_SIZE / STAGES;
    static constexpr uint32_t L0C_PINGPONG_BUF_SIZE = ArchTag::L0C_SIZE / STAGES;
    static constexpr uint32_t OTMP_STAGES = 2;
    static constexpr uint32_t EMBED_SPLIT_SIZE = 128;
    static constexpr uint32_t EMBED_SPLIT_LOOP = 4;
    static constexpr uint32_t P_L1_SIZE = L1TileShape::M * L1TileShape::N * sizeof(ElementA);
    static constexpr uint32_t P_RESIDUAL_L0A_BYTES = 128 * 128 * sizeof(ElementA);
    static constexpr uint32_t P_L1_PAIR_FREE_EVENT = 11;
    static_assert(
        STAGES == 2 && P_RESIDUAL_L0A_BYTES <= L0A_PINGPONG_BUF_SIZE,
        "Compensated PV requires two L0A stages, one each for P_hi and P_lo");

    static_assert(std::is_same_v<LayoutC, layout::RowMajor>, "LayoutC only support RowMajor yet!");

    CATLASS_DEVICE
    BlockMmad(
        Arch::Resource<ArchTag>& resource, uint32_t l1BufAddrStart = 0, uint32_t pL1BufAddrStart = 0,
        uint32_t oTmpUbBufAddrStart = 0, uint32_t oTmpUbBufAddrStart1 = 0)
    {
        for (uint32_t i = 0; i < STAGES; i++) {
            l1ATensor[i] = resource.l1Buf.template GetBufferByByte<ElementA>(pL1BufAddrStart + P_L1_SIZE * i);
            l1BTensor[i] = resource.l1Buf.template GetBufferByByte<ElementB>(l1BufAddrStart + L1A_SIZE + L1B_SIZE * i);
            l0ATensor[i] = resource.l0ABuf.template GetBufferByByte<ElementA>(L0A_PINGPONG_BUF_SIZE * i);
            l0AResidualTensor[i] = resource.l0ABuf.template GetBufferByByte<ElementA>(L0A_PINGPONG_BUF_SIZE * (1 - i));
            l0BTensor[i] = resource.l0BBuf.template GetBufferByByte<ElementB>(L0B_PINGPONG_BUF_SIZE * i);
            l0CTensor[i] = resource.l0CBuf.template GetBufferByByte<ElementAccumulator>(L0C_PINGPONG_BUF_SIZE * i);
        }
        // two OTmp slots: AIC fills one while the AIVs drain the other
        oTmpUbTensor[0] = resource.ubBuf.template GetBufferByByte<ElementC>(oTmpUbBufAddrStart);
        oTmpUbTensor[1] = resource.ubBuf.template GetBufferByByte<ElementC>(oTmpUbBufAddrStart1);
    }

    CATLASS_DEVICE
    ~BlockMmad()
    {}

    /// Perform a block-scoped matrix multiply-accumulate
    CATLASS_DEVICE
    void operator()(
        GemmCoord actualShape, uint32_t& pingpongIdx, uint32_t& locPingPongIdx, uint32_t embedSplitIdx,
        uint32_t pReadyEvent, uint32_t oTmpReadyEvent, uint32_t oTmpFreeEvent)
    {
        uint32_t rowNum = actualShape.m();
        uint32_t vSeqTile = actualShape.k();
        uint32_t embed = actualShape.n();
        uint32_t rowNumRound = RoundUp<L1AAlignHelper::M_ALIGNED>(rowNum);
        uint32_t vSeqTileRound = RoundUp<L1BAlignHelper::K_ALIGNED>(vSeqTile);
        uint32_t l1BPingPongFlag = (pingpongIdx - 1) % STAGES;
        uint32_t l0APingPongFlag = (pingpongIdx - 1) % STAGES;
        uint32_t l0CPingPongFlag = locPingPongIdx % STAGES;
        uint32_t l0BPingPongFlag = (embedSplitIdx + 1) % STAGES;

        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BPingPongFlag + 2);
        LayoutBInL1 layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(vSeqTile, embed);
        LayoutBInL0 layoutBInL0 = LayoutBInL0::template MakeLayout<ElementB>(vSeqTile, EMBED_SPLIT_SIZE);
        copyL1ToL0B(
            l0BTensor[l0BPingPongFlag], l1BTensor[l1BPingPongFlag][embedSplitIdx * vSeqTileRound * EMBED_SPLIT_SIZE],
            layoutBInL0, layoutBInL1);
        if (embedSplitIdx == EMBED_SPLIT_LOOP - 1) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BPingPongFlag);
        }

        if (embedSplitIdx == 0) {
            LayoutAInL1 layoutAInL1 = LayoutAInL1::template MakeLayout<ElementA>(rowNum, vSeqTile);
            AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(pReadyEvent);
            AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(pReadyEvent + 16);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0APingPongFlag);
            // QK has completed before PV is issued. Reserve both 32KB L0A
            // stages until all four PV embed slices have consumed hi and lo.
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(1 - l0APingPongFlag);
            LayoutAInL0 layoutAInL0 = LayoutAInL0::template MakeLayout<ElementA>(rowNum, vSeqTile);
            copyL1ToL0A(l0ATensor[l0APingPongFlag], l1ATensor[0], layoutAInL0, layoutAInL1);
            copyL1ToL0A(l0AResidualTensor[l0APingPongFlag], l1ATensor[1], layoutAInL0, layoutAInL1);
            // The pair is no longer read by this PV. Release it before any
            // OTmp wait so the AIVs can finish the next Softmax and drain OTmp.
            AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(P_L1_PAIR_FREE_EVENT);
            AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(P_L1_PAIR_FREE_EVENT + 16);
        }

        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0BPingPongFlag);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0BPingPongFlag);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CPingPongFlag);
        tileMmad(
            l0CTensor[l0CPingPongFlag], l0ATensor[l0APingPongFlag], l0BTensor[l0BPingPongFlag], rowNumRound,
            EMBED_SPLIT_SIZE, vSeqTile);
        tileMmad(
            l0CTensor[l0CPingPongFlag], l0AResidualTensor[l0APingPongFlag], l0BTensor[l0BPingPongFlag], rowNumRound,
            EMBED_SPLIT_SIZE, vSeqTile, false);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BPingPongFlag + 2);
        if (embedSplitIdx == EMBED_SPLIT_LOOP - 1) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0APingPongFlag);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(1 - l0APingPongFlag);
        }

        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(l0CPingPongFlag);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(l0CPingPongFlag);
        AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(oTmpFreeEvent);
        AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(oTmpFreeEvent + 16);
        auto l0CLayout = tla::MakeLayoutL0C(rowNumRound, EMBED_SPLIT_SIZE);
        auto l0CTensorTla = tla::MakeTensor(l0CTensor[l0CPingPongFlag], l0CLayout, Arch::PositionL0C{});
        auto oTmpUbLayout = tla::MakeLayout<ElementC, layout::RowMajor>(rowNumRound, EMBED_SPLIT_SIZE);
        auto oTmpUbTensorTla =
            tla::MakeTensor(oTmpUbTensor[embedSplitIdx % OTMP_STAGES], oTmpUbLayout, Arch::PositionUB{});
        using CopyL0CToUb = Gemm::Tile::CopyL0CToUBTla<
            ArchTag, decltype(l0CTensorTla), decltype(oTmpUbTensorTla), Gemm::Tile::CopyL0CToUBMode::SPLIT_M>;
        CopyL0CToUb copyL0CToUb;
        copyL0CToUb(oTmpUbTensorTla, l0CTensorTla);
        AscendC::CrossCoreSetFlag<4, PIPE_FIX>(oTmpReadyEvent);
        AscendC::CrossCoreSetFlag<4, PIPE_FIX>(oTmpReadyEvent + 16);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CPingPongFlag);
        locPingPongIdx++;
    }

protected:
    AscendC::LocalTensor<ElementA> l1ATensor[STAGES];
    AscendC::LocalTensor<ElementB> l1BTensor[STAGES];
    AscendC::LocalTensor<ElementA> l0ATensor[STAGES];
    AscendC::LocalTensor<ElementA> l0AResidualTensor[STAGES];
    AscendC::LocalTensor<ElementB> l0BTensor[STAGES];
    AscendC::LocalTensor<ElementAccumulator> l0CTensor[STAGES];
    AscendC::LocalTensor<ElementC> oTmpUbTensor[OTMP_STAGES];

    TileMmad tileMmad;
    CopyL1ToL0A copyL1ToL0A;
    CopyL1ToL0B copyL1ToL0B;
};

} // namespace Catlass::Gemm::Block

#endif // CATLASS_GEMM_BLOCK_BLOCK_MMAD_ASCEND950_MLA_PV_HPP
