/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_MAMBA2_SSD_INTRA_HPP
#define CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_MAMBA2_SSD_INTRA_HPP

#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/epilogue/block/block_epilogue.hpp"
#include "catlass/epilogue/tile/copy_ub_to_l1_tla.hpp"

namespace Catlass::Epilogue::Block {

// W = [S * delta] * M，S[i,j] = exp(prefix[i]-prefix[j])，j>i 时为零。
template <class ElementInput_, class ElementCompute_, class TileShape_>
class BlockEpilogue<EpilogueAscend950Mamba2SsdIntra, ElementInput_, ElementCompute_, TileShape_> {
public:
    using DispatchPolicy = EpilogueAscend950Mamba2SsdIntra;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using ElementInput = ElementInput_;
    using ElementCompute = ElementCompute_;
    using TileShape = TileShape_;
    static constexpr uint32_t ROWS = tla::get<0>(TileShape{});
    static constexpr uint32_t COLS = tla::get<1>(TileShape{});
    static_assert(
        (std::is_same_v<ElementInput, half> || std::is_same_v<ElementInput, bfloat16_t>) &&
        std::is_same_v<ElementCompute, float>);
    static_assert(ROWS > 0 && COLS > 0 && ROWS % 16 == 0 && COLS % 16 == 0);

    CATLASS_DEVICE BlockEpilogue() : subBlockIdx_(AscendC::GetSubBlockIdx())
    {}

    // M 为紧密 RowMajor，量化 W 为 padded zN；每个 AIV 写完整 L1 W 的一半行。
    template <class TensorW, class TensorM, class TensorWMmad, class TensorDeltaFloat, class TensorCumsumDelta>
    CATLASS_DEVICE void operator()(
        TensorW const& l1WTensor, TensorM const& ubMTensor, TensorWMmad const& ubWMmadTensor,
        TensorDeltaFloat const& ubDeltaFloatTensor, TensorCumsumDelta const& ubCumsumDeltaTensor,
        Arch::CrossCoreFlag resultFlag, Arch::CrossCoreFlag wFlag)
    {
        static_assert(tla::detail::iszN<ElementInput, typename TensorWMmad::Layout>::value);
        // Intra 是 delta/prefix 的最后消费者，完成后归还 ID 7。
        auto deltaFloat = ubDeltaFloatTensor.data()[ubDeltaFloatTensor.layout()(ubDeltaFloatTensor.coord())];

        Arch::CrossCoreWaitFlag<4, PIPE_V>(resultFlag);
        auto prefix = ubCumsumDeltaTensor.data()[ubCumsumDeltaTensor.layout()(ubCumsumDeltaTensor.coord())];
        auto m = ubMTensor.data()[ubMTensor.layout()(ubMTensor.coord())];
        // 写低精度 W 前等待上轮 MTE3 读取完成。
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        auto wMmad = ubWMmadTensor.data()[ubWMmadTensor.layout()(ubWMmadTensor.coord())];
        using NzStride = std::decay_t<decltype(ubWMmadTensor.stride())>;
        constexpr uint32_t NZ_BLOCK_STRIDE = tla::get<1, 1>(NzStride{}) / (BYTE_PER_BLK / sizeof(ElementInput));
        static_assert(NZ_BLOCK_STRIDE >= ROWS, "NZ column-block stride must be static and cover all rows");
        SegsumMultiplyCastNz<NZ_BLOCK_STRIDE>(
            (__ubuf__ ElementInput*)wMmad.GetPhyAddr(), (__ubuf__ float*)prefix.GetPhyAddr(),
            (__ubuf__ float*)m.GetPhyAddr(), (__ubuf__ float*)deltaFloat.GetPhyAddr(), subBlockIdx_ * ROWS);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID7);
        Arch::CrossCoreSetFlag<4, PIPE_V>(resultFlag);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
        Arch::CrossCoreWaitFlag<4, PIPE_MTE3>(wFlag);
        auto l1WLocal = GetTile(l1WTensor, tla::MakeCoord(subBlockIdx_ * ROWS, 0u), tla::MakeShape(ROWS, COLS));
        Tile::CopyUb2L1Tla<ArchTag, TensorWMmad, decltype(l1WLocal)>{}(l1WLocal, ubWMmadTensor);
        Arch::CrossCoreSetFlag<4, PIPE_MTE3>(wFlag);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
    }

private:
    // 奇偶 lane 分开计算，ZERO/ONE Cast 后合并，直接写 NZ。
    template <uint32_t NZ_BLOCK_STRIDE>
    __simd_vf__ static inline void SegsumMultiplyCastNz(
        __ubuf__ ElementInput* w, __ubuf__ float* prefix, __ubuf__ float* m, __ubuf__ float* delta, uint32_t rowOffset)
    {
        using namespace AscendC::MicroAPI;
        static constexpr CastTrait toLowEven = {
            RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
        static constexpr CastTrait toLowOdd = {
            RegLayout::ONE, SatMode::NO_SAT, MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
        constexpr uint32_t VL = AscendC::GetVecLen() / sizeof(float);
        constexpr uint32_t WIDTH = 2 * VL;
        constexpr uint32_t C0 = BYTE_PER_BLK / sizeof(ElementInput);
        MaskReg pairMask = CreateMask<float, MaskPattern::ALL>();
        MaskReg lowMask = CreateMask<ElementInput, MaskPattern::ALL>();
        RegTensor<float> prefixEven, prefixOdd, deltaEven, deltaOdd;
        RegTensor<float> rowPrefix0, rowPrefix1, difference0, difference1;
        RegTensor<float> sEven0, sOdd0, sEven1, sOdd1;
        RegTensor<float> mEven0, mOdd0, mEven1, mOdd1;
        RegTensor<ElementInput> lowEven, lowOdd, packed;
        // 同一份 prefix/delta 在全部行之间复用。
        for (uint16_t col = 0; col < COLS; col += WIDTH) {
            uint32_t valid = COLS - col < WIDTH ? COLS - col : WIDTH;
            MaskReg loadMask0 = pairMask, loadMask1 = pairMask;
            if constexpr (COLS % WIDTH != 0) {
                uint32_t lanes = valid / 2;
                pairMask = UpdateMask<float>(lanes);
                uint32_t lowCount = valid;
                lowMask = UpdateMask<ElementInput>(lowCount);
                RegTensor<float> p0, p1, d0, d1;
                uint32_t n0 = valid < VL ? valid : VL;
                uint32_t n1 = valid > VL ? valid - VL : 0;
                loadMask0 = UpdateMask<float>(n0);
                loadMask1 = UpdateMask<float>(n1);
                LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(p0, prefix + col, 1, loadMask0);
                LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(d0, delta + col, 1, loadMask0);
                LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(p1, prefix + col + VL, 1, loadMask1);
                LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(d1, delta + col + VL, 1, loadMask1);
                DeInterleave(prefixEven, prefixOdd, p0, p1);
                DeInterleave(deltaEven, deltaOdd, d0, d1);
            } else {
                LoadAlign<float, LoadDist::DIST_DINTLV_B32>(prefixEven, prefixOdd, prefix + col);
                LoadAlign<float, LoadDist::DIST_DINTLV_B32>(deltaEven, deltaOdd, delta + col);
            }
            auto out = w + col / C0 * NZ_BLOCK_STRIDE * C0;
            // 相邻两行交错执行，保留各行的掩码和乘法顺序。
            for (uint16_t row = 0; row < ROWS; row += 2) {
                uint32_t globalRow = rowOffset + row;
                LoadAlign<float, LoadDist::DIST_BRC_B32>(rowPrefix0, prefix + globalRow);
                LoadAlign<float, LoadDist::DIST_BRC_B32>(rowPrefix1, prefix + globalRow + 1);
                // 因果掩码按全局行列号生成。
                uint32_t causal0 = globalRow >= col ? globalRow - col + 1 : 0;
                uint32_t causal1 = globalRow + 1 >= col ? globalRow + 2 - col : 0;
                causal0 = causal0 < valid ? causal0 : valid;
                causal1 = causal1 < valid ? causal1 : valid;
                uint32_t evenCount0 = (causal0 + 1) / 2, oddCount0 = causal0 / 2;
                uint32_t evenCount1 = (causal1 + 1) / 2, oddCount1 = causal1 / 2;
                MaskReg evenCausal0 = UpdateMask<float>(evenCount0);
                MaskReg oddCausal0 = UpdateMask<float>(oddCount0);
                MaskReg evenCausal1 = UpdateMask<float>(evenCount1);
                MaskReg oddCausal1 = UpdateMask<float>(oddCount1);
                if constexpr (COLS % WIDTH != 0) {
                    RegTensor<float> m0, m1;
                    LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(m0, m + row * COLS + col, 1, loadMask0);
                    LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(m1, m + row * COLS + col + VL, 1, loadMask1);
                    DeInterleave(mEven0, mOdd0, m0, m1);
                    LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(m0, m + (row + 1) * COLS + col, 1, loadMask0);
                    LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(m1, m + (row + 1) * COLS + col + VL, 1, loadMask1);
                    DeInterleave(mEven1, mOdd1, m0, m1);
                } else {
                    LoadAlign<float, LoadDist::DIST_DINTLV_B32>(mEven0, mOdd0, m + row * COLS + col);
                    LoadAlign<float, LoadDist::DIST_DINTLV_B32>(mEven1, mOdd1, m + (row + 1) * COLS + col);
                }
                Sub(difference0, rowPrefix0, prefixEven, evenCausal0);
                Sub(difference1, rowPrefix1, prefixEven, evenCausal1);
                Exp<float, MaskMergeMode::ZEROING>(sEven0, difference0, evenCausal0);
                Exp<float, MaskMergeMode::ZEROING>(sEven1, difference1, evenCausal1);
                Sub(difference0, rowPrefix0, prefixOdd, oddCausal0);
                Sub(difference1, rowPrefix1, prefixOdd, oddCausal1);
                Exp<float, MaskMergeMode::ZEROING>(sOdd0, difference0, oddCausal0);
                Exp<float, MaskMergeMode::ZEROING>(sOdd1, difference1, oddCausal1);
                Mul(sEven0, sEven0, deltaEven, pairMask);
                Mul(sEven1, sEven1, deltaEven, pairMask);
                Mul(sOdd0, sOdd0, deltaOdd, pairMask);
                Mul(sOdd1, sOdd1, deltaOdd, pairMask);
                Mul(sEven0, sEven0, mEven0, pairMask);
                Mul(sEven1, sEven1, mEven1, pairMask);
                Mul(sOdd0, sOdd0, mOdd0, pairMask);
                Mul(sOdd1, sOdd1, mOdd1, pairMask);
                Cast<ElementInput, float, toLowEven>(lowEven, sEven0, pairMask);
                Cast<ElementInput, float, toLowOdd>(lowOdd, sOdd0, pairMask);
                Or((RegTensor<uint16_t>&)packed, (RegTensor<uint16_t>&)lowEven, (RegTensor<uint16_t>&)lowOdd, lowMask);
                // NZ 列块步长含 padding；每次 Store 将行起点推进一个 32B 块。
                StoreAlign<ElementInput, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                    out, packed, NZ_BLOCK_STRIDE, 1, lowMask);
                Cast<ElementInput, float, toLowEven>(lowEven, sEven1, pairMask);
                Cast<ElementInput, float, toLowOdd>(lowOdd, sOdd1, pairMask);
                Or((RegTensor<uint16_t>&)packed, (RegTensor<uint16_t>&)lowEven, (RegTensor<uint16_t>&)lowOdd, lowMask);
                StoreAlign<ElementInput, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                    out, packed, NZ_BLOCK_STRIDE, 1, lowMask);
            }
        }
    }

    uint32_t subBlockIdx_;
};
} // namespace Catlass::Epilogue::Block
#endif
