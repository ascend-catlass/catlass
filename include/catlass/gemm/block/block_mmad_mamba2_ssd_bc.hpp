/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_GEMM_BLOCK_BLOCK_MMAD_MAMBA2_SSD_BC_HPP
#define CATLASS_GEMM_BLOCK_BLOCK_MMAD_MAMBA2_SSD_BC_HPP

#include "catlass/arch/resource.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_mmad_mamba2_ssd_common.hpp"
#include "catlass/gemm/tile/copy_gm_to_l1.hpp"

namespace Catlass::Gemm::Block {

// M = Ccoef^T * Bcoef；FP32 结果按行写入两个 AIV，L1 C 保留给 StateC。
template <
    class ArchTag_, class L1TileShape_, class L0TileShape_, class ElementA_, class ElementB_, class ElementC_,
    class ElementBias_, class TileCopy_, class TileMmad_>
struct BlockMmadTla<
    MmadAscend950Mamba2SsdBC<ArchTag_>, L1TileShape_, L0TileShape_, ElementA_, ElementB_, ElementC_, ElementBias_,
    TileCopy_, TileMmad_> {
    using DispatchPolicy = MmadAscend950Mamba2SsdBC<ArchTag_>;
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

    // L0 槽与 L1 预取槽独立，L0A/B 分别使用 0/1 和 2/3 号事件。
    static constexpr uint32_t M = tla::get<0>(L0TileShape{});
    static constexpr uint32_t N = tla::get<1>(L0TileShape{});
    static constexpr uint32_t K = tla::get<2>(L0TileShape{});
    static constexpr uint32_t L0_STAGE_ID = DispatchPolicy::L0_STAGE_ID;
    static constexpr uint32_t L0A_EVENT_ID = L0_STAGE_ID;
    static constexpr uint32_t L0B_EVENT_ID = 2 + L0_STAGE_ID;
    static_assert(std::is_same_v<ArchTag, Arch::Ascend950>);
    static_assert(
        M > 0 && N > 0 && K > 0 && M % 32 == 0 && N % 16 == 0 && K % 16 == 0 && tla::get<0>(L1TileShape{}) == M &&
            tla::get<1>(L1TileShape{}) == N && tla::get<2>(L1TileShape{}) == K,
        "BC requires one complete tile");
    static_assert(
        std::is_same_v<ElementA, ElementB> &&
        (std::is_same_v<ElementA, half> || std::is_same_v<ElementA, bfloat16_t>) && std::is_same_v<ElementC, float> &&
        std::is_same_v<ElementBias_, void>);
    static_assert(TileCopy::CopyMode == Tile::CopyL0CToUBMode::SPLIT_M);
    static_assert(M * K * sizeof(ElementA) <= MAMBA2_SSD_L0A_STAGE_BYTES);
    static_assert(K * N * sizeof(ElementB) <= MAMBA2_SSD_L0B_STAGE_BYTES);
    static_assert(M * N * sizeof(ElementAccumulator) <= MAMBA2_SSD_L0C_STAGE_BYTES);

    CATLASS_DEVICE BlockMmadTla(Arch::Resource<ArchTag>& resource)
    {
        l0CTensor =
            resource.l0CBuf.template GetBufferByByte<ElementAccumulator>(L0_STAGE_ID * MAMBA2_SSD_L0C_STAGE_BYTES);
        l0ATensor = resource.l0ABuf.template GetBufferByByte<ElementA>(L0_STAGE_ID * MAMBA2_SSD_L0A_STAGE_BYTES);
        l0BTensor = resource.l0BBuf.template GetBufferByByte<ElementB>(L0_STAGE_ID * MAMBA2_SSD_L0B_STAGE_BYTES);
    }

    // 首块加载当前 C/B，后续使用上一轮预取；末块跳过下一块加载。
    template <class TensorC, class TensorB, class TensorCList, class TensorBList, class TensorM>
    CATLASS_DEVICE void operator()(
        TensorC const& gCTrans, TensorB const& gBTrans, TensorC const& gNextCTrans, TensorB const& gNextBTrans,
        TensorCList const& l1CTensorList, TensorBList const& l1BTensorList, TensorM const& ubMTensorFull,
        uint32_t chunkIdx, bool isFirstChunk, bool isLastChunk, Arch::CrossCoreFlag resultFlag)
    {
        const uint32_t currentStage = chunkIdx % MAMBA2_SSD_L1_STAGES;
        const uint32_t nextStage = (currentStage + 1) % MAMBA2_SSD_L1_STAGES;
        if (isFirstChunk) {
            LoadOperands(gCTrans, gBTrans, l1CTensorList, l1BTensorList, currentStage);
        }
        if (!isLastChunk) {
            LoadOperands(gNextCTrans, gNextBTrans, l1CTensorList, l1BTensorList, nextStage);
        }

        auto l1C = tla::MakeTensor(
            l1CTensorList[currentStage], tla::MakeLayout<ElementA, typename TileCopy::LayoutTagL1A>(M, K),
            Arch::PositionL1{});
        auto l1B = tla::MakeTensor(
            l1BTensorList[currentStage], tla::MakeLayout<ElementB, typename TileCopy::LayoutTagL1B>(K, N),
            Arch::PositionL1{});
        auto l0A = tla::MakeTensor(
            l0ATensor, tla::MakeLayout<ElementA, typename TileCopy::LayoutTagL0A>(M, K), Arch::PositionL0A{});
        auto l0B = tla::MakeTensor(
            l0BTensor, tla::MakeLayout<ElementB, typename TileCopy::LayoutTagL0B>(K, N), Arch::PositionL0B{});
        auto l0C =
            tla::MakeTensor(l0CTensor, tla::MakeLayout<ElementAccumulator, layout::L0C>(M, N), Arch::PositionL0C{});
        // 整数坐标适配现有 L1 Copy 的 CeilDiv。
        auto l1CTile = GetTile(l1C, tla::MakeCoord(0u, 0u), tla::MakeShape(M, K));
        auto l1BTile = GetTile(l1B, tla::MakeCoord(0u, 0u), tla::MakeShape(K, N));

        // 只等待当前槽 Ready，下一槽搬运可与计算重叠。
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(L0A_EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(currentStage);
        CopyL1ToL0A{}(l0A, l1CTile);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(L0A_EVENT_ID);

        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(L0B_EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(2 + currentStage);
        CopyL1ToL0B{}(l0B, l1BTile);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(L0B_EVENT_ID);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(2 + currentStage);

        // C 还要供 StateC 使用，由 StateC 归还 L1 C 槽。
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(L0A_EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(L0B_EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(L0_STAGE_ID);
        TileMmad{}(l0C, l0A, l0B, M, N, K, true);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(L0A_EVENT_ID);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(L0B_EVENT_ID);

        // 等待两个 AIV 的 Free 后，Fixpipe 以 SPLIT_M 写入结果。
        Arch::CrossCoreFlag resultFlagV1(resultFlag.id + 16);
        Arch::CrossCoreWaitFlag<4, PIPE_FIX>(resultFlag);
        Arch::CrossCoreWaitFlag<4, PIPE_FIX>(resultFlagV1);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(L0_STAGE_ID);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(L0_STAGE_ID);
        using CopyResult = typename TileCopy::template CopyL0CToDst<TensorM>;
        CopyResult{}(ubMTensorFull, l0C);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(L0_STAGE_ID);
        Arch::CrossCoreSetFlag<4, PIPE_FIX>(resultFlag);
        Arch::CrossCoreSetFlag<4, PIPE_FIX>(resultFlagV1);
    }

private:
    template <class TensorC, class TensorB, class TensorCList, class TensorBList>
    CATLASS_DEVICE void LoadOperands(
        TensorC const& gCTrans, TensorB const& gBTrans, TensorCList const& l1CTensorList,
        TensorBList const& l1BTensorList, uint32_t stage)
    {
        auto l1C = tla::MakeTensor(
            l1CTensorList[stage], tla::MakeLayout<ElementA, typename TileCopy::LayoutTagL1A>(M, K), Arch::PositionL1{});
        auto l1B = tla::MakeTensor(
            l1BTensorList[stage], tla::MakeLayout<ElementB, typename TileCopy::LayoutTagL1B>(K, N), Arch::PositionL1{});

        auto gB = tla::MakeTensor(
            gBTrans.data()[gBTrans.layout()(gBTrans.coord())],
            tla::MakeLayout(tla::MakeShape(K, N), tla::MakeStride(tla::get<1>(gBTrans.stride()), tla::Int<1>{})),
            Arch::PositionGM{});
        using CopyC = typename TileCopy::template CopyGmToL1A<TensorC>;
        using CopyB = typename TileCopy::template CopyGmToL1B<decltype(gB)>;
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(stage);
        CopyMamba2SsdOperand<CopyC>(l1C, gCTrans);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(stage);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(2 + stage);
        CopyMamba2SsdOperand<CopyB>(l1B, gB);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(2 + stage);
    }

    AscendC::LocalTensor<ElementA> l0ATensor;
    AscendC::LocalTensor<ElementB> l0BTensor;
    AscendC::LocalTensor<ElementAccumulator> l0CTensor;
};

} // namespace Catlass::Gemm::Block
#endif
