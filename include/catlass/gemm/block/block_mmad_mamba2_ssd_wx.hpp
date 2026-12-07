/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_GEMM_BLOCK_BLOCK_MMAD_MAMBA2_SSD_WX_HPP
#define CATLASS_GEMM_BLOCK_BLOCK_MMAD_MAMBA2_SSD_WX_HPP

#include "catlass/arch/resource.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/block/block_mmad.hpp"

namespace Catlass::Gemm::Block {

// YIntra = X * W^T；读取 XB 保留的 L1 X 和 Intra 生成的 L1 W。
template <
    class ArchTag_, class L1TileShape_, class L0TileShape_, class ElementA_, class ElementB_, class ElementC_,
    class ElementBias_, class TileCopy_, class TileMmad_>
struct BlockMmadTla<
    MmadAscend950Mamba2SsdWX<ArchTag_>, L1TileShape_, L0TileShape_, ElementA_, ElementB_, ElementC_, ElementBias_,
    TileCopy_, TileMmad_> {
    using DispatchPolicy = MmadAscend950Mamba2SsdWX<ArchTag_>;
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
    static constexpr uint32_t M = tla::get<0>(L0TileShape{});
    static constexpr uint32_t N = tla::get<1>(L0TileShape{});
    static constexpr uint32_t K = tla::get<2>(L0TileShape{});
    static constexpr uint32_t L0_STAGE_ID = DispatchPolicy::L0_STAGE_ID;
    static constexpr uint32_t L0A_EVENT_ID = L0_STAGE_ID;
    static constexpr uint32_t L0B_EVENT_ID = 2 + L0_STAGE_ID;
    static_assert(std::is_same_v<ArchTag, Arch::Ascend950>);
    static_assert(
        M > 0 && N > 0 && K > 0 && M % 32 == 0 && N % 16 == 0 && K % 16 == 0 && tla::get<0>(L1TileShape{}) == M &&
        tla::get<1>(L1TileShape{}) == N && tla::get<2>(L1TileShape{}) == K);
    static_assert(
        std::is_same_v<ElementA, ElementB> &&
        (std::is_same_v<ElementA, half> || std::is_same_v<ElementA, bfloat16_t>) && std::is_same_v<ElementC, float> &&
        std::is_same_v<ElementBias_, void>);
    static_assert(TileCopy::CopyMode == Tile::CopyL0CToUBMode::SPLIT_M);
    static_assert(M * K * sizeof(ElementA) <= MAMBA2_SSD_L0A_STAGE_BYTES);
    static_assert(K * N * sizeof(ElementB) <= MAMBA2_SSD_L0B_STAGE_BYTES);
    static_assert(M * N * sizeof(ElementAccumulator) <= MAMBA2_SSD_L0C_STAGE_BYTES);
    static_assert(
        std::is_same_v<typename TileCopy::LayoutTagL1A, layout::zN> &&
        std::is_same_v<typename TileCopy::LayoutTagL1B, layout::nZ>);

    CATLASS_DEVICE BlockMmadTla(Arch::Resource<ArchTag>& resource)
    {
        l0ATensor = resource.l0ABuf.template GetBufferByByte<ElementA>(L0_STAGE_ID * MAMBA2_SSD_L0A_STAGE_BYTES);
        l0BTensor = resource.l0BBuf.template GetBufferByByte<ElementB>(L0_STAGE_ID * MAMBA2_SSD_L0B_STAGE_BYTES);
        l0CTensor =
            resource.l0CBuf.template GetBufferByByte<ElementAccumulator>(L0_STAGE_ID * MAMBA2_SSD_L0C_STAGE_BYTES);
    }

    // WX 是当前 L1 X 的最后消费者，YIntra 使用独立 UB 结果槽。
    template <class TensorX, class TensorW, class TensorY>
    CATLASS_DEVICE void operator()(
        TensorX const& l1XTensor, TensorW const& l1WTensor, TensorY const& ubYIntraTensorFull, uint32_t currentStage,
        Arch::CrossCoreFlag wFlag, Arch::CrossCoreFlag yIntraFlag)
    {
        auto l0A = tla::MakeTensor(
            l0ATensor, tla::MakeLayout<ElementA, typename TileCopy::LayoutTagL0A>(M, K), Arch::PositionL0A{});
        auto l0B = tla::MakeTensor(
            l0BTensor, tla::MakeLayout<ElementB, typename TileCopy::LayoutTagL0B>(K, N), Arch::PositionL0B{});
        auto l0C =
            tla::MakeTensor(l0CTensor, tla::MakeLayout<ElementAccumulator, layout::L0C>(M, N), Arch::PositionL0C{});
        auto xTile = GetTile(l1XTensor, tla::MakeCoord(0u, 0u), tla::MakeShape(M, K));
        auto bTile = GetTile(l1WTensor, tla::MakeCoord(0u, 0u), tla::MakeShape(K, N));
        // XB 已消费 X Ready，同一 MTE1 流无需重复等待。
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(L0A_EVENT_ID);
        CopyL1ToL0A{}(l0A, xTile);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(L0A_EVENT_ID);
        // 归还 L1 X 槽供后续 XB 预取。
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(4 + currentStage);

        // 等待两个 AIV 的 W Ready，搬入 L0 后归还 L1 覆盖权。
        Arch::CrossCoreFlag operandFlagV1(wFlag.id + 16);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(L0B_EVENT_ID);
        Arch::CrossCoreWaitFlag<4, PIPE_MTE1>(wFlag);
        Arch::CrossCoreWaitFlag<4, PIPE_MTE1>(operandFlagV1);
        CopyL1ToL0B{}(l0B, bTile);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(L0B_EVENT_ID);
        Arch::CrossCoreSetFlag<4, PIPE_MTE1>(wFlag);
        Arch::CrossCoreSetFlag<4, PIPE_MTE1>(operandFlagV1);

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(L0A_EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(L0B_EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(L0_STAGE_ID);
        TileMmad{}(l0C, l0A, l0B, M, N, K, true);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(L0A_EVENT_ID);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(L0B_EVENT_ID);

        // Output 读完上一份 YIntra 后，才允许 Fixpipe 覆盖。
        Arch::CrossCoreFlag outputFlagV1(yIntraFlag.id + 16);
        Arch::CrossCoreWaitFlag<4, PIPE_FIX>(yIntraFlag);
        Arch::CrossCoreWaitFlag<4, PIPE_FIX>(outputFlagV1);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(L0_STAGE_ID);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(L0_STAGE_ID);
        using CopyResult = typename TileCopy::template CopyL0CToDst<TensorY>;
        CopyResult{}(ubYIntraTensorFull, l0C);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(L0_STAGE_ID);
        Arch::CrossCoreSetFlag<4, PIPE_FIX>(yIntraFlag);
        Arch::CrossCoreSetFlag<4, PIPE_FIX>(outputFlagV1);
    }

private:
    AscendC::LocalTensor<ElementA> l0ATensor;
    AscendC::LocalTensor<ElementB> l0BTensor;
    AscendC::LocalTensor<ElementAccumulator> l0CTensor;
};
} // namespace Catlass::Gemm::Block
#endif
