/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_GEMM_BLOCK_BLOCK_MMAD_MAMBA2_SSD_STATE_C_HPP
#define CATLASS_GEMM_BLOCK_BLOCK_MMAD_MAMBA2_SSD_STATE_C_HPP

#include "catlass/arch/resource.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/block/block_mmad.hpp"

namespace Catlass::Gemm::Block {

// YStateRaw = StateIn * Ccoef；读取低精度 L1 快照，FP32 递推状态由 AIV 维护。
template <
    class ArchTag_, class L1TileShape_, class L0TileShape_, class ElementA_, class ElementB_, class ElementC_,
    class ElementBias_, class TileCopy_, class TileMmad_>
struct BlockMmadTla<
    MmadAscend950Mamba2SsdStateC<ArchTag_>, L1TileShape_, L0TileShape_, ElementA_, ElementB_, ElementC_, ElementBias_,
    TileCopy_, TileMmad_> {
    using DispatchPolicy = MmadAscend950Mamba2SsdStateC<ArchTag_>;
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
        std::is_same_v<typename TileCopy::LayoutTagL1B, layout::zN>);

    CATLASS_DEVICE BlockMmadTla(Arch::Resource<ArchTag>& resource)
    {
        l0ATensor = resource.l0ABuf.template GetBufferByByte<ElementA>(L0_STAGE_ID * MAMBA2_SSD_L0A_STAGE_BYTES);
        l0BTensor = resource.l0BBuf.template GetBufferByByte<ElementB>(L0_STAGE_ID * MAMBA2_SSD_L0B_STAGE_BYTES);
        l0CTensor =
            resource.l0CBuf.template GetBufferByByte<ElementAccumulator>(L0_STAGE_ID * MAMBA2_SSD_L0C_STAGE_BYTES);
    }

    // 同一 chunk 的 BC 已消费 C Ready，currentStage 仅用于归还 L1 C 槽。
    template <class TensorState, class TensorC, class TensorY>
    CATLASS_DEVICE void operator()(
        TensorState const& l1StateTensor, TensorC const& l1CTensor, TensorY const& ubYStateRawTensorFull,
        uint32_t currentStage, Arch::CrossCoreFlag stateMmadFlag, Arch::CrossCoreFlag resultFlag)
    {
        auto a0 = tla::MakeTensor(
            l0ATensor, tla::MakeLayout<ElementA, typename TileCopy::LayoutTagL0A>(M, K), Arch::PositionL0A{});
        auto b0 = tla::MakeTensor(
            l0BTensor, tla::MakeLayout<ElementB, typename TileCopy::LayoutTagL0B>(K, N), Arch::PositionL0B{});
        auto c0 =
            tla::MakeTensor(l0CTensor, tla::MakeLayout<ElementAccumulator, layout::L0C>(M, N), Arch::PositionL0C{});
        auto cTile = GetTile(l1CTensor, tla::MakeCoord(0u, 0u), tla::MakeShape(K, N));
        auto stateTile = GetTile(l1StateTensor, tla::MakeCoord(0u, 0u), tla::MakeShape(M, K));

        // 先搬 C，再等待两个 AIV 的状态 Ready。
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(L0B_EVENT_ID);
        CopyL1ToL0B{}(b0, cTile);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(L0B_EVENT_ID);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(currentStage);

        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(L0A_EVENT_ID);
        Arch::CrossCoreFlag stateV1(stateMmadFlag.id + 16);
        Arch::CrossCoreWaitFlag<4, PIPE_MTE1>(stateMmadFlag);
        Arch::CrossCoreWaitFlag<4, PIPE_MTE1>(stateV1);
        CopyL1ToL0A{}(a0, stateTile);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(L0A_EVENT_ID);
        // 状态已搬入 L0，允许 AIV 覆盖共享 L1 快照。
        Arch::CrossCoreSetFlag<4, PIPE_MTE1>(stateMmadFlag);
        Arch::CrossCoreSetFlag<4, PIPE_MTE1>(stateV1);

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(L0A_EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(L0B_EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(L0_STAGE_ID);
        TileMmad{}(c0, a0, b0, M, N, K, true);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(L0A_EVENT_ID);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(L0B_EVENT_ID);

        // StateOutput 读完后归还结果槽，随后 XB 在同一槽写 StateChunk。
        Arch::CrossCoreFlag resultV1(resultFlag.id + 16);
        Arch::CrossCoreWaitFlag<4, PIPE_FIX>(resultFlag);
        Arch::CrossCoreWaitFlag<4, PIPE_FIX>(resultV1);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(L0_STAGE_ID);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(L0_STAGE_ID);
        using CopyResult = typename TileCopy::template CopyL0CToDst<TensorY>;
        CopyResult{}(ubYStateRawTensorFull, c0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(L0_STAGE_ID);
        Arch::CrossCoreSetFlag<4, PIPE_FIX>(resultFlag);
        Arch::CrossCoreSetFlag<4, PIPE_FIX>(resultV1);
    }

private:
    AscendC::LocalTensor<ElementA> l0ATensor;
    AscendC::LocalTensor<ElementB> l0BTensor;
    AscendC::LocalTensor<ElementAccumulator> l0CTensor;
};
} // namespace Catlass::Gemm::Block
#endif
