/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_MAMBA2_SSD_STATE_UPDATE_HPP
#define CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_MAMBA2_SSD_STATE_UPDATE_HPP

#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/epilogue/block/block_epilogue.hpp"
#include "catlass/epilogue/tile/copy_ub_to_l1_tla.hpp"
#include "catlass/epilogue/tile/copy_ub_to_gm_tla.hpp"

namespace Catlass::Epilogue::Block {

// FP32 StateOut = StateIn * stateDecay + StateChunk。
// 非末 chunk 生成低精度 L1 快照，末 chunk 输出 Fstate；可选输出每个 chunk 的状态。
template <bool STORE_INTERMEDIATE_STATE, class StateType_, class TileShape_>
class BlockEpilogue<EpilogueAscend950Mamba2SsdStateUpdate<STORE_INTERMEDIATE_STATE>, StateType_, TileShape_> {
public:
    using DispatchPolicy = EpilogueAscend950Mamba2SsdStateUpdate<STORE_INTERMEDIATE_STATE>;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using ElementState = typename StateType_::Element;
    using TileShape = TileShape_;
    static constexpr uint32_t ROWS = tla::get<0>(TileShape{});
    static constexpr uint32_t COLS = tla::get<1>(TileShape{});
    static constexpr uint32_t STATE_IO_EVENT_ID = 3;
    static_assert(
        std::is_same_v<ElementState, float> && std::is_same_v<typename StateType_::Layout, layout::RowMajor> &&
        ROWS > 0 && ROWS % 16 == 0 && COLS > 0 && COLS % 16 == 0);

    CATLASS_DEVICE BlockEpilogue() : subBlockIdx_(AscendC::GetSubBlockIdx())
    {}

    // NZ 快照与 RowMajor 状态输出共用 UB；STATE_IO_EVENT_ID 保护覆盖权。
    template <
        class TensorState, class TensorStateL1, class TensorStateMmad, class TensorIntermediateStateUb,
        class TensorFStateUb, class TensorIntermediateStateGm, class TensorFStateGm, class TensorStateChunk,
        class TensorStateDecay>
    CATLASS_DEVICE void operator()(
        TensorState const& ubStateTensor, TensorStateL1 const& l1StateTensor, TensorStateMmad const& ubStateMmadTensor,
        TensorIntermediateStateUb const& ubIntermediateStateTensor, TensorFStateUb const& ubFStateTensor,
        TensorIntermediateStateGm const& gIntermediateStateLocal, TensorFStateGm const& gFStateLocal,
        TensorStateChunk const& ubStateChunkTensor, TensorStateDecay const& ubStateDecayTensor, uint32_t chunkIdx,
        uint32_t chunkCount, Arch::CrossCoreFlag resultFlag, Arch::CrossCoreFlag stateMmadFlag)
    {
        using ElementInput = typename TensorStateMmad::Element;
        using ElementIntermediate = typename TensorIntermediateStateUb::Element;
        using ElementFinal = typename TensorFStateUb::Element;
        static_assert(
            (std::is_same_v<ElementInput, half> || std::is_same_v<ElementInput, bfloat16_t>) &&
            (std::is_same_v<ElementIntermediate, half> || std::is_same_v<ElementIntermediate, bfloat16_t>) &&
            (std::is_same_v<ElementFinal, half> || std::is_same_v<ElementFinal, bfloat16_t>));
        static_assert(
            std::is_same_v<typename TensorStateL1::Element, ElementInput> &&
            std::is_same_v<typename TensorIntermediateStateGm::Element, ElementIntermediate> &&
            std::is_same_v<typename TensorFStateGm::Element, ElementFinal>);
        static_assert(tla::detail::iszN<ElementInput, typename TensorStateMmad::Layout>::value);
        using NzStride = std::decay_t<decltype(ubStateMmadTensor.stride())>;
        constexpr uint32_t NZ_BLOCK_STRIDE = tla::get<1, 1>(NzStride{}) / (BYTE_PER_BLK / sizeof(ElementInput));
        static_assert(NZ_BLOCK_STRIDE >= ROWS, "NZ column-block stride must be static and cover all rows");
        // 等待 XB Ready 和上轮状态搬运完成。
        Arch::CrossCoreWaitFlag<4, PIPE_V>(resultFlag);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(STATE_IO_EVENT_ID);
        auto state = ubStateTensor.data()[ubStateTensor.layout()(ubStateTensor.coord())];
        auto chunk = ubStateChunkTensor.data()[ubStateChunkTensor.layout()(ubStateChunkTensor.coord())];
        auto decay = ubStateDecayTensor.data()[ubStateDecayTensor.layout()(ubStateDecayTensor.coord())];
        if (chunkIdx + 1 < chunkCount) {
            auto low = ubStateMmadTensor.data()[ubStateMmadTensor.layout()(ubStateMmadTensor.coord())];
            UpdateAndCastNz<ElementInput, NZ_BLOCK_STRIDE>(
                (__ubuf__ float*)state.GetPhyAddr(), (__ubuf__ float*)chunk.GetPhyAddr(),
                (__ubuf__ float*)decay.GetPhyAddr(), (__ubuf__ ElementInput*)low.GetPhyAddr());
            // StateChunk 已消费，归还共享结果槽；递推状态保持 FP32。
            Arch::CrossCoreSetFlag<4, PIPE_V>(resultFlag);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(STATE_IO_EVENT_ID);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(STATE_IO_EVENT_ID);
            Arch::CrossCoreWaitFlag<4, PIPE_MTE3>(stateMmadFlag);
            auto local = GetTile(l1StateTensor, tla::MakeCoord(subBlockIdx_ * ROWS, 0u), tla::MakeShape(ROWS, COLS));
            Tile::CopyUb2L1Tla<ArchTag, TensorStateMmad, decltype(local)>{}(local, ubStateMmadTensor);
            // 先发布 L1 Ready，使下一 chunk 可与 GM 状态写回重叠。
            Arch::CrossCoreSetFlag<4, PIPE_MTE3>(stateMmadFlag);
            if constexpr (STORE_INTERMEDIATE_STATE) {
                if constexpr (std::is_same_v<ElementIntermediate, ElementInput>) {
                    // L1 与 GM 搬运只读同一 NZ 槽；srcNStride 以低精度 C0 块为单位。
                    AscendC::Nz2NdParamsFull params{};
                    params.ndNum = 1;
                    params.nValue = ROWS;
                    params.dValue = COLS;
                    params.srcNStride = NZ_BLOCK_STRIDE;
                    params.dstDStride = tla::get<0>(gIntermediateStateLocal.stride());
                    auto dst = gIntermediateStateLocal
                                   .data()[gIntermediateStateLocal.layout()(gIntermediateStateLocal.coord())];
                    AscendC::DataCopy(dst, low, params);
                } else {
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(STATE_IO_EVENT_ID);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(STATE_IO_EVENT_ID);
                    CastState(ubIntermediateStateTensor, ubStateTensor);
                    Tile::CopyUb2GmTla<ArchTag, TensorIntermediateStateUb, TensorIntermediateStateGm>{}(
                        gIntermediateStateLocal, ubIntermediateStateTensor);
                }
            }
        } else {
            auto low = ubFStateTensor.data()[ubFStateTensor.layout()(ubFStateTensor.coord())];
            UpdateAndCast<ElementFinal>(
                (__ubuf__ float*)state.GetPhyAddr(), (__ubuf__ float*)chunk.GetPhyAddr(),
                (__ubuf__ float*)decay.GetPhyAddr(), (__ubuf__ ElementFinal*)low.GetPhyAddr());
            Arch::CrossCoreSetFlag<4, PIPE_V>(resultFlag);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(STATE_IO_EVENT_ID);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(STATE_IO_EVENT_ID);
            Tile::CopyUb2GmTla<ArchTag, TensorFStateUb, TensorFStateGm>{}(gFStateLocal, ubFStateTensor);
            // 中间状态与 Fstate 同类型时复用量化结果，异类型时等待搬运后重新转换。
            if constexpr (STORE_INTERMEDIATE_STATE) {
                if constexpr (std::is_same_v<ElementIntermediate, ElementFinal>) {
                    Tile::CopyUb2GmTla<ArchTag, TensorFStateUb, TensorIntermediateStateGm>{}(
                        gIntermediateStateLocal, ubFStateTensor);
                } else {
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(STATE_IO_EVENT_ID);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(STATE_IO_EVENT_ID);
                    CastState(ubIntermediateStateTensor, ubStateTensor);
                    Tile::CopyUb2GmTla<ArchTag, TensorIntermediateStateUb, TensorIntermediateStateGm>{}(
                        gIntermediateStateLocal, ubIntermediateStateTensor);
                }
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(STATE_IO_EVENT_ID);
    }

private:
    // 递推保持 Mul 后 Add，低精度快照直接写入带 padding 的 NZ。
    template <class ElementLow, uint32_t NZ_BLOCK_STRIDE>
    __simd_vf__ static inline void UpdateAndCastNz(
        __ubuf__ float* state, __ubuf__ float* chunk, __ubuf__ float* decay, __ubuf__ ElementLow* low)
    {
        using namespace AscendC::MicroAPI;
        constexpr uint32_t VL = AscendC::GetVecLen() / sizeof(float);
        constexpr uint32_t WIDTH = 2 * VL;
        constexpr uint32_t C0 = BYTE_PER_BLK / sizeof(ElementLow);
        static constexpr CastTrait toEven = {
            RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
        static constexpr CastTrait toOdd = {
            RegLayout::ONE, SatMode::NO_SAT, MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
        MaskReg full = CreateMask<float, MaskPattern::ALL>();
        MaskReg lowMask = CreateMask<ElementLow, MaskPattern::ALL>();
        RegTensor<float> state0, state1, chunk0, chunk1, factor, result0, result1, even, odd;
        RegTensor<ElementLow> lowEven, lowOdd, packed;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(factor, decay);
        for (uint16_t col = 0; col < COLS; col += WIDTH) {
            MaskReg mask0 = full, mask1 = full;
            if constexpr (COLS % WIDTH != 0) {
                uint32_t valid = COLS - col < WIDTH ? COLS - col : WIDTH;
                uint32_t n0 = valid < VL ? valid : VL;
                uint32_t n1 = valid > VL ? valid - VL : 0;
                mask0 = UpdateMask<float>(n0);
                mask1 = UpdateMask<float>(n1);
                lowMask = UpdateMask<ElementLow>(valid);
            }
            auto lowCol = low + col / C0 * NZ_BLOCK_STRIDE * C0;
            for (uint16_t row = 0; row < ROWS; ++row) {
                uint32_t offset = row * COLS + col;
                if constexpr (COLS % WIDTH != 0) {
                    LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(state0, state + offset, 1, mask0);
                    LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(state1, state + offset + VL, 1, mask1);
                    LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(chunk0, chunk + offset, 1, mask0);
                    LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(chunk1, chunk + offset + VL, 1, mask1);
                } else {
                    LoadAlign(state0, state + offset);
                    LoadAlign(state1, state + offset + VL);
                    LoadAlign(chunk0, chunk + offset);
                    LoadAlign(chunk1, chunk + offset + VL);
                }
                Mul(result0, state0, factor, full);
                Mul(result1, state1, factor, full);
                Add(result0, result0, chunk0, full);
                Add(result1, result1, chunk1, full);
                // 下一 chunk 从未量化的 FP32 state 继续递推。
                StoreAlign<float, StoreDist::DIST_NORM_B32>(state + offset, result0, mask0);
                StoreAlign<float, StoreDist::DIST_NORM_B32>(state + offset + VL, result1, mask1);
                DeInterleave(even, odd, result0, result1);
                Cast<ElementLow, float, toEven>(lowEven, even, full);
                Cast<ElementLow, float, toOdd>(lowOdd, odd, full);
                Or((RegTensor<uint16_t>&)packed, (RegTensor<uint16_t>&)lowEven, (RegTensor<uint16_t>&)lowOdd, lowMask);
                StoreAlign<ElementLow, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                    lowCol, packed, NZ_BLOCK_STRIDE, 1, lowMask);
            }
        }
    }

    template <class TensorLow, class TensorState>
    CATLASS_DEVICE void CastState(TensorLow const& low, TensorState const& state)
    {
        auto dst = low.data()[low.layout()(low.coord())];
        auto src = state.data()[state.layout()(state.coord())];
        AscendC::Cast(dst, src, AscendC::RoundMode::CAST_RINT, ROWS * COLS);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(STATE_IO_EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(STATE_IO_EVENT_ID);
    }

    // 末块融合递推和 Cast，使用 PACK_B32 紧密写出低精度状态。
    template <class ElementLow>
    __simd_vf__ static inline void UpdateAndCast(
        __ubuf__ float* state, __ubuf__ float* chunk, __ubuf__ float* decay, __ubuf__ ElementLow* low)
    {
        using namespace AscendC::MicroAPI;
        constexpr uint32_t VL = AscendC::GetVecLen() / sizeof(float);
        static constexpr CastTrait toLow = {
            RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
        MaskReg full = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> oldState, contribution, factor, scaled, result;
        RegTensor<ElementLow> resultLow;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(factor, decay);
        for (uint32_t offset = 0; offset < ROWS * COLS; offset += VL) {
            LoadAlign(oldState, state + offset);
            LoadAlign(contribution, chunk + offset);
            Mul(scaled, oldState, factor, full);
            Add(result, scaled, contribution, full);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(state + offset, result, full);
            Cast<ElementLow, float, toLow>(resultLow, result, full);
            StoreAlign<ElementLow, StoreDist::DIST_PACK_B32>(low + offset, resultLow, full);
        }
    }
    uint32_t subBlockIdx_;
};
} // namespace Catlass::Epilogue::Block
#endif
