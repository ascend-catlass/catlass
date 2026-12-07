/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_MAMBA2_SSD_STATE_OUTPUT_HPP
#define CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_MAMBA2_SSD_STATE_OUTPUT_HPP

#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/epilogue/block/block_epilogue.hpp"

namespace Catlass::Epilogue::Block {

// YState[d,j] = YStateRaw[d,j] * stateScale[j]。
template <class OutputType_, class InputType_, class TileShape_>
class BlockEpilogue<EpilogueAscend950Mamba2SsdStateOutput, OutputType_, InputType_, TileShape_> {
public:
    using DispatchPolicy = EpilogueAscend950Mamba2SsdStateOutput;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using ElementOutput = typename OutputType_::Element;
    using ElementInput = typename InputType_::Element;
    using TileShape = TileShape_;
    static constexpr uint32_t ROWS = tla::get<0>(TileShape{});
    static constexpr uint32_t COLS = tla::get<1>(TileShape{});
    static_assert(std::is_same_v<ElementOutput, float> && std::is_same_v<ElementInput, float>);
    static_assert(
        std::is_same_v<typename OutputType_::Layout, layout::RowMajor> &&
        std::is_same_v<typename InputType_::Layout, layout::RowMajor> && ROWS > 0 && COLS > 0 && COLS % 16 == 0);

    template <class TensorYState, class TensorYStateRaw, class TensorStateScale>
    CATLASS_DEVICE void operator()(
        TensorYState const& ubYStateTensor, TensorYStateRaw const& ubYStateRawTensor,
        TensorStateScale const& ubStateScaleTensor, Arch::CrossCoreFlag resultFlag)
    {
        Arch::CrossCoreWaitFlag<4, PIPE_V>(resultFlag);
        auto dst = ubYStateTensor.data()[ubYStateTensor.layout()(ubYStateTensor.coord())];
        auto src = ubYStateRawTensor.data()[ubYStateRawTensor.layout()(ubYStateRawTensor.coord())];
        auto scale = ubStateScaleTensor.data()[ubStateScaleTensor.layout()(ubStateScaleTensor.coord())];
        Multiply(
            (__ubuf__ float*)dst.GetPhyAddr(), (__ubuf__ float*)src.GetPhyAddr(), (__ubuf__ float*)scale.GetPhyAddr());
        // YState 保留在独立 UB，原始结果槽归还给 XB。
        Arch::CrossCoreSetFlag<4, PIPE_V>(resultFlag);
        AscendC::PipeBarrier<PIPE_V>();
    }

private:
    // 列片在外层，同一份 scale 在全部行之间复用。
    __simd_vf__ static inline void Multiply(__ubuf__ float* dst, __ubuf__ float* src, __ubuf__ float* scale)
    {
        using namespace AscendC::MicroAPI;
        constexpr uint32_t VL = AscendC::GetVecLen() / sizeof(float);
        MaskReg columnMask = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> value, factor, result;
        for (uint32_t col = 0; col < COLS; col += VL) {
            if constexpr (COLS % VL != 0) {
                uint32_t count = COLS - col < VL ? COLS - col : VL;
                columnMask = UpdateMask<float>(count);
                LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(factor, scale + col, 1, columnMask);
            } else {
                LoadAlign(factor, scale + col);
            }
            for (uint32_t row = 0; row < ROWS; ++row) {
                if constexpr (COLS % VL != 0) {
                    LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(value, src + row * COLS + col, 1, columnMask);
                } else {
                    LoadAlign(value, src + row * COLS + col);
                }
                Mul(result, value, factor, columnMask);
                StoreAlign<float, StoreDist::DIST_NORM_B32>(dst + row * COLS + col, result, columnMask);
            }
        }
    }
};
} // namespace Catlass::Epilogue::Block
#endif
