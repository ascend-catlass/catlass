/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_GEMM_BLOCK_BLOCK_PROLOGUE_MAMBA2_SSD_STATE_HPP
#define CATLASS_GEMM_BLOCK_BLOCK_PROLOGUE_MAMBA2_SSD_STATE_HPP

#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/epilogue/tile/copy_gm_to_ub_tla.hpp"
#include "catlass/epilogue/tile/copy_ub_to_l1_tla.hpp"

namespace Catlass::Gemm::Block {

// BTilde[n,j] = B[n,j] * exp(prefix[last]-prefix[j]) * delta[j]。
// 同时生成 stateScale = exp(prefix) 和 stateDecay = exp(prefix[last])。
template <class InType_, class OutType_, class TileShapeL1_>
struct BlockPrologue<PrologueAscend950Mamba2SsdState, InType_, OutType_, TileShapeL1_, void> {
    using DispatchPolicy = PrologueAscend950Mamba2SsdState;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using ElementIn = typename InType_::Element;
    using ElementOut = typename OutType_::Element;
    using TileShapeL1 = TileShapeL1_;
    static constexpr uint32_t ROWS = tla::get<0>(TileShapeL1{}) / MAMBA2_SSD_AIV_NUM;
    static constexpr uint32_t COLS = tla::get<1>(TileShapeL1{});
    static_assert(tla::get<0>(TileShapeL1{}) % 32 == 0 && ROWS > 0 && COLS > 0 && COLS % 16 == 0);
    static_assert(
        std::is_same_v<ElementIn, ElementOut> &&
        (std::is_same_v<ElementIn, half> || std::is_same_v<ElementIn, bfloat16_t>));
    static_assert(
        std::is_same_v<typename InType_::Layout, layout::RowMajor> &&
        std::is_same_v<typename OutType_::Layout, layout::zN>);

    CATLASS_DEVICE BlockPrologue() : subBlockIdx_(AscendC::GetSubBlockIdx())
    {}

    template <
        class TensorBTildeL1, class TensorBTildeMmad, class TensorB, class TensorStateScale, class TensorStateDecay,
        class TensorDeltaFloat, class TensorCumsumDelta, class TensorBGm, class TensorDelta, class TensorDeltaGm,
        class TensorCumsumDeltaGm>
    CATLASS_DEVICE void operator()(
        TensorBTildeL1 const& l1TildeBTensor, TensorBTildeMmad const& ubTildeBMmadTensor, TensorB const& ubBTensor,
        TensorStateScale const& ubStateScaleTensor, TensorStateDecay const& ubStateDecayTensor,
        TensorDeltaFloat const& ubDeltaFloatTensor, TensorCumsumDelta const& ubCumsumDeltaTensor,
        TensorBGm const& gBLocal, TensorDelta const& ubDeltaTensor, TensorDeltaGm const& gDelta,
        TensorCumsumDeltaGm const& gCumsumDelta, Arch::CrossCoreFlag bTildeFlag)
    {
        static_assert(tla::detail::iszN<ElementOut, typename TensorBTildeMmad::Layout>::value);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID7);
        Epilogue::Tile::CopyGm2UbTla<ArchTag, TensorDeltaGm, TensorDelta>{}(ubDeltaTensor, gDelta);
        Epilogue::Tile::CopyGm2UbTla<ArchTag, TensorCumsumDeltaGm, TensorCumsumDelta>{}(
            ubCumsumDeltaTensor, gCumsumDelta);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID7);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        Epilogue::Tile::CopyGm2UbTla<ArchTag, TensorBGm, TensorB>{}(ubBTensor, gBLocal);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID7);
        auto deltaLow = ubDeltaTensor.data()[ubDeltaTensor.layout()(ubDeltaTensor.coord())];
        auto delta = ubDeltaFloatTensor.data()[ubDeltaFloatTensor.layout()(ubDeltaFloatTensor.coord())];
        AscendC::Cast(delta, deltaLow, AscendC::RoundMode::CAST_NONE, COLS);
        AscendC::PipeBarrier<PIPE_V>();
        auto prefix = ubCumsumDeltaTensor.data()[ubCumsumDeltaTensor.layout()(ubCumsumDeltaTensor.coord())];
        auto scale = ubStateScaleTensor.data()[ubStateScaleTensor.layout()(ubStateScaleTensor.coord())];
        auto decay = ubStateDecayTensor.data()[ubStateDecayTensor.layout()(ubStateDecayTensor.coord())];
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        auto b = ubBTensor.data()[ubBTensor.layout()(ubBTensor.coord())];
        // 覆盖 BTilde 暂存前等待上一 chunk 的 MTE3 读取完成。
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
        auto low = ubTildeBMmadTensor.data()[ubTildeBMmadTensor.layout()(ubTildeBMmadTensor.coord())];
        using NzStride = std::decay_t<decltype(ubTildeBMmadTensor.stride())>;
        constexpr uint32_t NZ_BLOCK_STRIDE = tla::get<1, 1>(NzStride{}) / (BYTE_PER_BLK / sizeof(ElementOut));
        static_assert(NZ_BLOCK_STRIDE >= ROWS, "NZ column-block stride must be static and cover all rows");
        MultiplyCastNz<NZ_BLOCK_STRIDE>(
            (__ubuf__ ElementOut*)low.GetPhyAddr(), (__ubuf__ ElementIn*)b.GetPhyAddr(),
            (__ubuf__ float*)scale.GetPhyAddr(), (__ubuf__ float*)decay.GetPhyAddr(),
            (__ubuf__ float*)prefix.GetPhyAddr(), (__ubuf__ float*)delta.GetPhyAddr());
        // prefix/delta 留给 Intra，B 在本次 VF 结束后即可覆盖。
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
        Arch::CrossCoreWaitFlag<4, PIPE_MTE3>(bTildeFlag);
        auto local = GetTile(l1TildeBTensor, tla::MakeCoord(subBlockIdx_ * ROWS, 0u), tla::MakeShape(ROWS, COLS));
        Epilogue::Tile::CopyUb2L1Tla<ArchTag, TensorBTildeMmad, decltype(local)>{}(local, ubTildeBMmadTensor);
        Arch::CrossCoreSetFlag<4, PIPE_MTE3>(bTildeFlag);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
    }

private:
    uint32_t subBlockIdx_;

    // 保持 Sub、Exp 和两次 Mul 的顺序，beta 在全部 B 行之间复用。
    template <uint32_t NZ_BLOCK_STRIDE>
    __simd_vf__ static inline void MultiplyCastNz(
        __ubuf__ ElementOut* out, __ubuf__ ElementIn* b, __ubuf__ float* scale, __ubuf__ float* decay,
        __ubuf__ float* prefix, __ubuf__ float* delta)
    {
        using namespace AscendC::MicroAPI;
        // 升精度无损，降精度使用最近偶数舍入。
        static constexpr CastTrait toFloatEven = {
            RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
        static constexpr CastTrait toFloatOdd = {
            RegLayout::ONE, SatMode::UNKNOWN, MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
        static constexpr CastTrait toLowEven = {
            RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
        static constexpr CastTrait toLowOdd = {
            RegLayout::ONE, SatMode::NO_SAT, MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
        MaskReg full = CreateMask<float, MaskPattern::ALL>();
        MaskReg lowMask = CreateMask<ElementIn, MaskPattern::ALL>();
        RegTensor<ElementIn> input;
        RegTensor<ElementOut> lowEven, lowOdd, packed;
        RegTensor<float> even, odd, betaEven, betaOdd, resultEven, resultOdd;
        constexpr uint32_t VL = AscendC::GetVecLen() / sizeof(float);
        constexpr uint32_t WIDTH = 2 * VL;
        constexpr uint32_t C0 = BYTE_PER_BLK / sizeof(ElementOut);
        RegTensor<float> last, prefix0, prefix1, delta0, delta1, gamma0, gamma1;
        RegTensor<float> scale0, scale1, decayReg, beta0, beta1;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(last, prefix + COLS - 1);
        Exp<float, MaskMergeMode::ZEROING>(decayReg, last, full);
        StoreAlign<uint32_t, StoreDist::DIST_FIRST_ELEMENT_B32>(
            reinterpret_cast<__ubuf__ uint32_t*>(decay), (RegTensor<uint32_t>&)decayReg, full);
        for (uint16_t col = 0; col < COLS; col += WIDTH) {
            uint32_t valid = COLS - col < WIDTH ? COLS - col : WIDTH;
            MaskReg mask0 = full, mask1 = full;
            if constexpr (COLS % WIDTH != 0) {
                uint32_t n0 = valid < VL ? valid : VL;
                uint32_t n1 = valid > VL ? valid - VL : 0;
                mask0 = UpdateMask<float>(n0);
                mask1 = UpdateMask<float>(n1);
                lowMask = UpdateMask<ElementIn>(valid);
                LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(prefix0, prefix + col, 1, mask0);
                LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(prefix1, prefix + col + VL, 1, mask1);
                LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(delta0, delta + col, 1, mask0);
                LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(delta1, delta + col + VL, 1, mask1);
            } else {
                LoadAlign(prefix0, prefix + col);
                LoadAlign(prefix1, prefix + col + VL);
                LoadAlign(delta0, delta + col);
                LoadAlign(delta1, delta + col + VL);
            }
            Sub(gamma0, last, prefix0, full);
            Sub(gamma1, last, prefix1, full);
            Exp<float, MaskMergeMode::ZEROING>(gamma0, gamma0, full);
            Exp<float, MaskMergeMode::ZEROING>(gamma1, gamma1, full);
            Mul(beta0, gamma0, delta0, full);
            Mul(beta1, gamma1, delta1, full);
            Exp<float, MaskMergeMode::ZEROING>(scale0, prefix0, full);
            Exp<float, MaskMergeMode::ZEROING>(scale1, prefix1, full);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(scale + col, scale0, mask0);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(scale + col + VL, scale1, mask1);
            DeInterleave(betaEven, betaOdd, beta0, beta1);
            auto outCol = out + col / C0 * NZ_BLOCK_STRIDE * C0;
            for (uint16_t row = 0; row < ROWS; ++row) {
                if constexpr (COLS % WIDTH != 0) {
                    LoadAlign<ElementIn, DataCopyMode::DATA_BLOCK_COPY>(input, b + row * COLS + col, 1, lowMask);
                } else {
                    LoadAlign(input, b + row * COLS + col);
                }
                Cast<float, ElementIn, toFloatEven>(even, input, lowMask);
                Cast<float, ElementIn, toFloatOdd>(odd, input, lowMask);
                Mul(resultEven, even, betaEven, full);
                Mul(resultOdd, odd, betaOdd, full);
                Cast<ElementOut, float, toLowEven>(lowEven, resultEven, full);
                Cast<ElementOut, float, toLowOdd>(lowOdd, resultOdd, full);
                Or((RegTensor<uint16_t>&)packed, (RegTensor<uint16_t>&)lowEven, (RegTensor<uint16_t>&)lowOdd, lowMask);
                // NZ_BLOCK_STRIDE 包含 padding；每行起点推进 32B。
                StoreAlign<ElementOut, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                    outCol, packed, NZ_BLOCK_STRIDE, 1, lowMask);
            }
        }
    }
};
} // namespace Catlass::Gemm::Block
#endif
