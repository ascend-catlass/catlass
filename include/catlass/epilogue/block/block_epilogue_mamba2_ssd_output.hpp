/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_MAMBA2_SSD_OUTPUT_HPP
#define CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_MAMBA2_SSD_OUTPUT_HPP

#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/epilogue/block/block_epilogue.hpp"
#include "catlass/epilogue/tile/copy_gm_to_ub_tla.hpp"
#include "catlass/epilogue/tile/copy_ub_to_gm_tla.hpp"

namespace Catlass::Epilogue::Block {

// 合并 YState/YIntra，应用可选 X*D 残差和 SiLU 门控，最后转换为低精度输出。
template <bool HAS_D, bool D_HAS_HDIM, bool HAS_Z, class OutputType_, class InputType_, class TileShape_>
class BlockEpilogue<EpilogueAscend950Mamba2SsdOutput<HAS_D, D_HAS_HDIM, HAS_Z>, OutputType_, InputType_, TileShape_> {
public:
    using DispatchPolicy = EpilogueAscend950Mamba2SsdOutput<HAS_D, D_HAS_HDIM, HAS_Z>;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using ElementInput = typename InputType_::Element;
    using ElementOutput = typename OutputType_::Element;
    using TileShape = TileShape_;
    static constexpr uint32_t ROWS = tla::get<0>(TileShape{});
    static constexpr uint32_t COLS = tla::get<1>(TileShape{});
    static constexpr uint32_t X_EVENT_ID = 1, Z_EVENT_ID = 2, OUTPUT_EVENT_ID = 6;
    static_assert(
        (std::is_same_v<ElementInput, half> || std::is_same_v<ElementInput, bfloat16_t>) &&
        (std::is_same_v<ElementOutput, half> || std::is_same_v<ElementOutput, bfloat16_t>));
    static_assert(
        std::is_same_v<typename InputType_::Layout, layout::RowMajor> &&
        std::is_same_v<typename OutputType_::Layout, layout::RowMajor> && ROWS > 0 && COLS > 0 && COLS % 16 == 0);
    static_assert(HAS_D || !D_HAS_HDIM, "D_HAS_HDIM requires HAS_D");

    template <
        class TensorY, class TensorYState, class TensorYIntra, class TensorX, class TensorD, class TensorZ,
        class TensorYOutput, class TensorXGm, class TensorZGm>
    CATLASS_DEVICE void operator()(
        TensorY const& gYLocal, TensorYState const& ubYStateTensor, TensorYIntra const& ubYIntraTensor,
        TensorX const& ubXTensor, TensorD const& ubDTensor, TensorZ const& ubZTensor,
        TensorYOutput const& ubYOutputTensor, TensorXGm const& gXLocal, TensorZGm const& gZLocal,
        Arch::CrossCoreFlag yIntraFlag)
    {
        // 先加载单缓冲 X/Z，再等待 YIntra；D 已在 head 开始时加载。
        if constexpr (HAS_D) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(X_EVENT_ID);
            Tile::CopyGm2UbTla<ArchTag, TensorXGm, TensorX>{}(ubXTensor, gXLocal);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(X_EVENT_ID);
        }
        if constexpr (HAS_Z) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(Z_EVENT_ID);
            Tile::CopyGm2UbTla<ArchTag, TensorZGm, TensorZ>{}(ubZTensor, gZLocal);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(Z_EVENT_ID);
        }
        auto state = ubYStateTensor.data()[ubYStateTensor.layout()(ubYStateTensor.coord())];
        auto intra = ubYIntraTensor.data()[ubYIntraTensor.layout()(ubYIntraTensor.coord())];
        Arch::CrossCoreWaitFlag<4, PIPE_V>(yIntraFlag);
        __ubuf__ ElementInput* xPtr = nullptr;
        __ubuf__ ElementInput* dPtr = nullptr;
        __ubuf__ ElementInput* zPtr = nullptr;
        if constexpr (HAS_D) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(X_EVENT_ID);
            auto x = ubXTensor.data()[ubXTensor.layout()(ubXTensor.coord())];
            auto d = ubDTensor.data()[ubDTensor.layout()(ubDTensor.coord())];
            xPtr = (__ubuf__ ElementInput*)x.GetPhyAddr();
            dPtr = (__ubuf__ ElementInput*)d.GetPhyAddr();
        }
        if constexpr (HAS_Z) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(Z_EVENT_ID);
            auto z = ubZTensor.data()[ubZTensor.layout()(ubZTensor.coord())];
            zPtr = (__ubuf__ ElementInput*)z.GetPhyAddr();
        }
        // VF 写输出前等待上一 chunk 的 MTE3 读取完成。
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(OUTPUT_EVENT_ID);
        auto out = ubYOutputTensor.data()[ubYOutputTensor.layout()(ubYOutputTensor.coord())];
        ComputeOutput(
            (__ubuf__ ElementOutput*)out.GetPhyAddr(), (__ubuf__ float*)state.GetPhyAddr(),
            (__ubuf__ float*)intra.GetPhyAddr(), xPtr, dPtr, zPtr);
        // 全部输入消费完后，才能允许 AIC 或 MTE2 覆盖。
        Arch::CrossCoreSetFlag<4, PIPE_V>(yIntraFlag);
        if constexpr (HAS_D) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(X_EVENT_ID);
        }
        if constexpr (HAS_Z) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(Z_EVENT_ID);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(OUTPUT_EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(OUTPUT_EVENT_ID);
        Tile::CopyUb2GmTla<ArchTag, TensorYOutput, TensorY>{}(gYLocal, ubYOutputTensor);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(OUTPUT_EVENT_ID);
    }

private:
    __simd_vf__ static inline void ComputeOutput(
        __ubuf__ ElementOutput* out, __ubuf__ float* state, __ubuf__ float* intra, __ubuf__ ElementInput* x,
        __ubuf__ ElementInput* d, __ubuf__ ElementInput* z)
    {
        using namespace AscendC::MicroAPI;
        constexpr uint32_t VL = AscendC::GetVecLen() / sizeof(float);
        constexpr uint32_t WIDTH = 2 * VL;
        static constexpr CastTrait toFloatEven = {
            RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
        static constexpr CastTrait toFloatOdd = {
            RegLayout::ONE, SatMode::UNKNOWN, MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
        static constexpr CastTrait toLowEven = {
            RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
        static constexpr CastTrait toLowOdd = {
            RegLayout::ONE, SatMode::NO_SAT, MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
        MaskReg pairMask = CreateMask<float, MaskPattern::ALL>();
        MaskReg inputMask = CreateMask<ElementInput, MaskPattern::ALL>();
        MaskReg outputMask = CreateMask<ElementOutput, MaskPattern::ALL>();
        RegTensor<ElementInput> input, dLow;
        RegTensor<ElementOutput> lowEven, lowOdd, packed;
        RegTensor<float> dFloat, even, odd, yEven, yOdd, tempEven, tempOdd;
        RegTensor<float> zEven, zOdd, gateEven, gateOdd;
        if constexpr (HAS_D && !D_HAS_HDIM) {
            LoadAlign<ElementInput, LoadDist::DIST_BRC_B16>(dLow, d);
            Cast<float, ElementInput, toFloatEven>(dFloat, dLow, inputMask);
        }
        for (uint16_t col = 0; col < COLS; col += WIDTH) {
            MaskReg loadMask0 = pairMask, loadMask1 = pairMask;
            if constexpr (COLS % WIDTH != 0) {
                const uint32_t valid = COLS - col < WIDTH ? COLS - col : WIDTH;
                uint32_t n0 = valid < VL ? valid : VL;
                uint32_t n1 = valid > VL ? valid - VL : 0;
                uint32_t lanes = valid / 2;
                uint32_t inputCount = valid, outputCount = valid;
                loadMask0 = UpdateMask<float>(n0);
                loadMask1 = UpdateMask<float>(n1);
                pairMask = UpdateMask<float>(lanes);
                inputMask = UpdateMask<ElementInput>(inputCount);
                outputMask = UpdateMask<ElementOutput>(outputCount);
            }
            for (uint16_t row = 0; row < ROWS; ++row) {
                uint32_t offset = row * COLS + col;
                // 先发出独立的 Exp，再穿插 Y 的加载和相加。
                if constexpr (HAS_Z) {
                    if constexpr (COLS % WIDTH != 0) {
                        LoadAlign<ElementInput, DataCopyMode::DATA_BLOCK_COPY>(input, z + offset, 1, inputMask);
                    } else {
                        LoadAlign(input, z + offset);
                    }
                    Cast<float, ElementInput, toFloatEven>(zEven, input, inputMask);
                    Cast<float, ElementInput, toFloatOdd>(zOdd, input, inputMask);
                    Muls(gateEven, zEven, -1.0f, pairMask);
                    Muls(gateOdd, zOdd, -1.0f, pairMask);
                    Exp(gateEven, gateEven, pairMask);
                    Exp(gateOdd, gateOdd, pairMask);
                }
                if constexpr (COLS % WIDTH != 0) {
                    RegTensor<float> v0, v1;
                    LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(v0, state + offset, 1, loadMask0);
                    LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(v1, state + offset + VL, 1, loadMask1);
                    DeInterleave(yEven, yOdd, v0, v1);
                    LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(v0, intra + offset, 1, loadMask0);
                    LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(v1, intra + offset + VL, 1, loadMask1);
                    DeInterleave(tempEven, tempOdd, v0, v1);
                } else {
                    LoadAlign<float, LoadDist::DIST_DINTLV_B32>(yEven, yOdd, state + offset);
                    LoadAlign<float, LoadDist::DIST_DINTLV_B32>(tempEven, tempOdd, intra + offset);
                }
                Add(yEven, yEven, tempEven, pairMask);
                Add(yOdd, yOdd, tempOdd, pairMask);
                if constexpr (HAS_Z) {
                    Adds(gateEven, gateEven, 1.0f, pairMask);
                    Adds(gateOdd, gateOdd, 1.0f, pairMask);
                    Div(gateEven, zEven, gateEven, pairMask);
                    Div(gateOdd, zOdd, gateOdd, pairMask);
                }
                if constexpr (HAS_D) {
                    if constexpr (D_HAS_HDIM) {
                        LoadAlign<ElementInput, LoadDist::DIST_BRC_B16>(dLow, d + row);
                        Cast<float, ElementInput, toFloatEven>(dFloat, dLow, inputMask);
                    }
                    if constexpr (COLS % WIDTH != 0) {
                        LoadAlign<ElementInput, DataCopyMode::DATA_BLOCK_COPY>(input, x + offset, 1, inputMask);
                    } else {
                        LoadAlign(input, x + offset);
                    }
                    Cast<float, ElementInput, toFloatEven>(even, input, inputMask);
                    Cast<float, ElementInput, toFloatOdd>(odd, input, inputMask);
                    // Mul、Add 分开以保留 FP32 舍入点。
                    Mul(tempEven, even, dFloat, pairMask);
                    Mul(tempOdd, odd, dFloat, pairMask);
                    Add(yEven, yEven, tempEven, pairMask);
                    Add(yOdd, yOdd, tempOdd, pairMask);
                }
                if constexpr (HAS_Z) {
                    Mul(yEven, yEven, gateEven, pairMask);
                    Mul(yOdd, yOdd, gateOdd, pairMask);
                }
                Cast<ElementOutput, float, toLowEven>(lowEven, yEven, pairMask);
                Cast<ElementOutput, float, toLowOdd>(lowOdd, yOdd, pairMask);
                Or((RegTensor<uint16_t>&)packed, (RegTensor<uint16_t>&)lowEven, (RegTensor<uint16_t>&)lowOdd,
                   outputMask);
                StoreAlign(out + offset, packed, outputMask);
            }
        }
    }
};
} // namespace Catlass::Epilogue::Block
#endif
