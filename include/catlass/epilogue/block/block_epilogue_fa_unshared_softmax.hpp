/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_FA_UNSHARED_SOFTMAX_HPP
#define CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_FA_UNSHARED_SOFTMAX_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/epilogue/tile/tile_copy.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include <limits>
#include <climits>

namespace Catlass::Epilogue::Block {

template <class OutputType_, class InputType_, class MaskType_>
class BlockEpilogue<EpilogueAtlasA2FAUnsharedSoftmax, OutputType_, InputType_, MaskType_> {
public:
    // Type aliases
    using DispatchPolicy = EpilogueAtlasA2FAUnsharedSoftmax;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using ElementOutput = typename OutputType_::Element;
    using ElementInput = typename InputType_::Element;
    using ElementMask = typename MaskType_::Element;

    using LayoutOutput = typename OutputType_::Layout;
    using LayoutInput = typename InputType_::Layout;
    using LayoutMask = typename MaskType_::Layout;

    using CopyGmToUbInput = Tile::CopyGm2Ub<ArchTag, InputType_>;
    using CopyGmToUbMask = Tile::CopyGm2Ub<ArchTag, MaskType_>;
    using CopyUbToGmOutput = Tile::CopyUb2Gm<ArchTag, OutputType_>;

    static constexpr uint32_t HALF_ELENUM_PER_BLK = 16;
    static constexpr uint32_t FLOAT_BLOCK_SIZE = 8;
    static constexpr uint32_t BRCB_REPEAT_SIZE = 8;
    static constexpr uint32_t HALF_ELENUM_PER_VECCALC = 128;
    static constexpr uint32_t FLOAT_VECTOR_SIZE = 64;
    static constexpr uint32_t UB_TILE_SIZE = 16384;        // 64 * 128 * 2B
    static constexpr uint32_t UB_LINE_SIZE = 512;          // 128 * 2 * 2B
    static constexpr uint32_t HALF_ELENUM_PER_LINE = 256;  // 128 * 2
    static constexpr uint32_t FLOAT_ELENUM_PER_LINE = 128; // 128
    static constexpr uint32_t MULTIPLIER = 2;
    static constexpr uint32_t HALF_VECTOR_SIZE = 128;
    static constexpr uint32_t BLOCK_SIZE = 16;
    static constexpr uint32_t T_BLOCK_SIZE = 32 / 2;
    static constexpr uint32_t UB_UINT8_LINE_SIZE = 512;
    static constexpr uint32_t UB_UINT8_BLOCK_SIZE_UNSHARED = 32768; // 64 * 256 * 2B
    static constexpr uint32_t HALF_DM_UB_SIZE = 128;
    static constexpr uint32_t VECTOR_SIZE = 128;
    static constexpr uint32_t HALF_LL_UB_SIZE = 256;
    static constexpr uint32_t SEQ_TILE_SIZE = 8;

    // S has two regions, P one. The broadcast temp holds one FP32 block per row.
    CATLASS_HOST_DEVICE static constexpr bool FitsTile(uint64_t rows, uint64_t pitch)
    {
        return rows <= 4 * UB_UINT8_LINE_SIZE / BYTE_PER_BLK && pitch > 0 && pitch % FLOAT_BLOCK_SIZE == 0 &&
               pitch / FLOAT_BLOCK_SIZE <= UINT8_MAX &&
               rows * pitch <= 2 * UB_UINT8_BLOCK_SIZE_UNSHARED / sizeof(float) &&
               rows * pitch <= UB_UINT8_BLOCK_SIZE_UNSHARED / sizeof(ElementOutput);
    }

    CATLASS_HOST_DEVICE static constexpr uint32_t SplitRows(uint32_t rows, uint32_t subBlockNum)
    {
        // An even row offset keeps the half-precision P write aligned to 32 bytes.
        return RoundUp<2>(rows / subBlockNum);
    }

    CATLASS_HOST_DEVICE static constexpr bool CanImplement(uint32_t decodeStep, uint32_t maxDecodeStep)
    {
        return decodeStep > 0 && decodeStep <= maxDecodeStep;
    }

    CATLASS_HOST_DEVICE static constexpr bool CanImplement(uint32_t maxDecodeStep, uint32_t headNum, uint32_t groupSize)
    {
        uint64_t rows = static_cast<uint64_t>(headNum) * groupSize;
        uint64_t width = static_cast<uint64_t>(maxDecodeStep) * headNum;
        if (rows == 0 || rows > UINT32_MAX || width == 0 || width > UINT32_MAX) {
            return false;
        }
        // KERNEL_TYPE_MIX_AIC_1_2 assigns two vector cores to each cube core.
        uint32_t split = SplitRows(static_cast<uint32_t>(rows), 2);
        uint64_t pitch = RoundUp<SEQ_TILE_SIZE>(width);
        return FitsTile(split, pitch) && FitsTile(rows - split, pitch);
    }

    CATLASS_DEVICE
    BlockEpilogue(
        Arch::Resource<ArchTag>& resource, float tor_, uint32_t unsharedKvSeqLen, uint32_t maxDecodeStep,
        uint32_t headNum, uint32_t groupSize)
    {
        // Allocate UB space
        constexpr uint32_t LS_UB_TENSOR_OFFSET = 0;
        constexpr uint32_t LP_UB_TENSOR_OFFSET = 2 * UB_UINT8_BLOCK_SIZE_UNSHARED;
        constexpr uint32_t LM_UB_TENSOR_OFFSET = 3 * UB_UINT8_BLOCK_SIZE_UNSHARED;
        constexpr uint32_t LL_UB_TENSOR_OFFSET = 3 * UB_UINT8_BLOCK_SIZE_UNSHARED + 4 * UB_UINT8_LINE_SIZE;
        constexpr uint32_t TV_UB_TENSOR_OFFSET = 3 * UB_UINT8_BLOCK_SIZE_UNSHARED + 8 * UB_UINT8_LINE_SIZE;
        ;
        constexpr uint32_t MASK_UB_TENSOR_OFFSET = 3 * UB_UINT8_BLOCK_SIZE_UNSHARED + 12 * UB_UINT8_LINE_SIZE;

        tor = tor_;
        tvUbTensor16 = resource.ubBuf.template GetBufferByByte<ElementOutput>(LP_UB_TENSOR_OFFSET);
        lpUbTensor32 = resource.ubBuf.template GetBufferByByte<float>(LP_UB_TENSOR_OFFSET);
        lsUbTensor = resource.ubBuf.template GetBufferByByte<float>(LS_UB_TENSOR_OFFSET);
        lmUbTensor = resource.ubBuf.template GetBufferByByte<float>(LM_UB_TENSOR_OFFSET);
        llUbTensor = resource.ubBuf.template GetBufferByByte<float>(LL_UB_TENSOR_OFFSET);
        tvUbTensor = resource.ubBuf.template GetBufferByByte<float>(TV_UB_TENSOR_OFFSET);

        // init unsharedMask: check could generate mask on host
        unsharedMaskUbTensor = resource.ubBuf.template GetBufferByByte<float>(MASK_UB_TENSOR_OFFSET);
        InitUnsharedMaskV2(unsharedKvSeqLen, maxDecodeStep, headNum, groupSize);
        AscendC::PipeBarrier<PIPE_V>();
    }

    CATLASS_DEVICE
    ~BlockEpilogue()
    {}

    CATLASS_DEVICE
    void InitUnsharedMaskV2(uint32_t unsharedKvSeqLen, uint32_t maxDecodeStep, uint32_t headNum, uint32_t groupSize)
    {
        uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        uint32_t rowNum = headNum * groupSize;
        uint32_t rowSplitSubBlock = SplitRows(rowNum, AscendC::GetSubBlockNum());
        uint32_t rowOffsetSubBlock = subBlockIdx * rowSplitSubBlock;
        uint32_t rowNumThisSubBlock = (subBlockIdx == 0) ? rowSplitSubBlock : (rowNum - rowSplitSubBlock);
        if (rowNumThisSubBlock == 0) {
            return;
        }

        uint32_t kSeqTileRound = RoundUp<SEQ_TILE_SIZE>(maxDecodeStep * headNum);
        AscendC::Duplicate(
            unsharedMaskUbTensor, std::numeric_limits<float>::lowest(), kSeqTileRound * rowNumThisSubBlock);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t rowStart = 0; rowStart < rowNumThisSubBlock;) {
            uint32_t globalRow = rowOffsetSubBlock + rowStart;
            uint32_t rowsThisHead = AscendC::Std::min(groupSize - globalRow % groupSize, rowNumThisSubBlock - rowStart);
            uint8_t repeatStride = kSeqTileRound * sizeof(ElementInput) / 32;
            uint32_t colOffset = (globalRow / groupSize) * maxDecodeStep;
            uint32_t colOffsetFloor = colOffset / FLOAT_BLOCK_SIZE * FLOAT_BLOCK_SIZE;
            uint32_t floorSub = colOffset - colOffsetFloor;
            uint64_t rowOffset = rowStart * kSeqTileRound;
            uint64_t totalOffset = rowOffset + colOffsetFloor;
            auto totalDupLen = unsharedKvSeqLen + floorSub;
            if (totalDupLen > FLOAT_VECTOR_SIZE) {
                for (uint32_t loopIdx = 0; loopIdx < rowsThisHead; ++loopIdx) {
                    AscendC::Duplicate(
                        unsharedMaskUbTensor[totalOffset + loopIdx * kSeqTileRound], float(0.f),
                        static_cast<int32_t>(totalDupLen));
                }
            } else {
                AscendC::Duplicate(
                    unsharedMaskUbTensor[totalOffset], float(0.f), static_cast<uint64_t>(totalDupLen), rowsThisHead, 1,
                    repeatStride);
            }
            AscendC::PipeBarrier<PIPE_V>();

            if (floorSub > 0) {
                if (floorSub > FLOAT_VECTOR_SIZE) {
                    for (uint32_t loopIdx = 0; loopIdx < rowsThisHead; ++loopIdx) {
                        AscendC::Duplicate(
                            unsharedMaskUbTensor[totalOffset + loopIdx * kSeqTileRound],
                            std::numeric_limits<float>::lowest(), static_cast<int32_t>(floorSub));
                    }
                } else {
                    AscendC::Duplicate(
                        unsharedMaskUbTensor[totalOffset], std::numeric_limits<float>::lowest(),
                        static_cast<uint64_t>(floorSub), rowsThisHead, 1, repeatStride);
                }
                AscendC::PipeBarrier<PIPE_V>();
            }
            rowStart += rowsThisHead;
        }
        AscendC::ResetMask();
    }

    CATLASS_DEVICE
    void SetMask(int32_t len)
    {
        uint64_t mask = 0;
        uint64_t one = 1;
        uint64_t temp = len % FLOAT_VECTOR_SIZE;
        for (int64_t i = 0; i < temp; i++) {
            mask |= one << i;
        }
        if (len == VECTOR_SIZE) {
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        } else if (len >= FLOAT_VECTOR_SIZE) {
            AscendC::SetVectorMask<int8_t>(mask, (uint64_t)-1);
        } else {
            AscendC::SetVectorMask<int8_t>(0x0, mask);
        }
    }

    CATLASS_DEVICE
    void ReduceSumRepeatM(
        const AscendC::LocalTensor<float>& dst, const AscendC::LocalTensor<float>& src, uint32_t curRowNum,
        uint32_t kSeqTile, uint32_t kSeqTileRound)
    {
        if (kSeqTile <= FLOAT_VECTOR_SIZE) {
            AscendC::WholeReduceSum(dst, src, kSeqTile, curRowNum, 1, 1, kSeqTileRound / FLOAT_BLOCK_SIZE);
        } else {
            auto repeatTimes = kSeqTile / FLOAT_VECTOR_SIZE;
            auto tailLen = kSeqTile % FLOAT_VECTOR_SIZE;
            for (uint32_t rowsum_idx = 1; rowsum_idx < repeatTimes; ++rowsum_idx) {
                AscendC::Add(
                    src, src, src[rowsum_idx * FLOAT_VECTOR_SIZE], FLOAT_VECTOR_SIZE, curRowNum,
                    AscendC::BinaryRepeatParams(
                        1, 1, 1, kSeqTileRound / FLOAT_BLOCK_SIZE, kSeqTileRound / FLOAT_BLOCK_SIZE,
                        kSeqTileRound / FLOAT_BLOCK_SIZE));
                AscendC::PipeBarrier<PIPE_V>();
            }
            if (tailLen > 0) {
                AscendC::Add(
                    src, src, src[kSeqTile / FLOAT_VECTOR_SIZE * FLOAT_VECTOR_SIZE], tailLen, curRowNum,
                    AscendC::BinaryRepeatParams(
                        1, 1, 1, kSeqTileRound / FLOAT_BLOCK_SIZE, kSeqTileRound / FLOAT_BLOCK_SIZE,
                        kSeqTileRound / FLOAT_BLOCK_SIZE));
            }
            AscendC::PipeBarrier<PIPE_V>();
            uint32_t mask = repeatTimes > 0 ? FLOAT_VECTOR_SIZE : tailLen;
            AscendC::WholeReduceSum(dst, src, mask, curRowNum, 1, 1, kSeqTileRound / FLOAT_BLOCK_SIZE);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    CATLASS_DEVICE
    void TensorSubValueRepeatM(
        const AscendC::LocalTensor<float>& dst, const AscendC::LocalTensor<float>& src,
        const AscendC::LocalTensor<float>& MaxTensor, const AscendC::LocalTensor<float>& tempMaxTensor,
        uint32_t curRowNum, uint32_t subMRound, uint32_t kSeqTile, uint32_t kSeqTileRound)
    {
        uint8_t brcbRepeatTimes = static_cast<uint8_t>((curRowNum + BRCB_REPEAT_SIZE - 1) / BRCB_REPEAT_SIZE);
        AscendC::Brcb(tempMaxTensor, MaxTensor, brcbRepeatTimes, AscendC::BrcbRepeatParams(1, 8));
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t subIdx = 0; subIdx < kSeqTile / FLOAT_VECTOR_SIZE; ++subIdx) {
            AscendC::Sub(
                dst[subIdx * FLOAT_VECTOR_SIZE], src[subIdx * FLOAT_VECTOR_SIZE], tempMaxTensor, FLOAT_VECTOR_SIZE,
                curRowNum,
                AscendC::BinaryRepeatParams(
                    1, 1, 0, kSeqTileRound / FLOAT_BLOCK_SIZE, kSeqTileRound / FLOAT_BLOCK_SIZE, 1));
        }

        if (kSeqTile % FLOAT_VECTOR_SIZE > 0) {
            AscendC::Sub(
                dst[kSeqTile / FLOAT_VECTOR_SIZE * FLOAT_VECTOR_SIZE],
                src[kSeqTile / FLOAT_VECTOR_SIZE * FLOAT_VECTOR_SIZE], tempMaxTensor, kSeqTile % FLOAT_VECTOR_SIZE,
                curRowNum,
                AscendC::BinaryRepeatParams(
                    1, 1, 0, kSeqTileRound / FLOAT_BLOCK_SIZE, kSeqTileRound / FLOAT_BLOCK_SIZE, 1));
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    CATLASS_DEVICE
    void ReduceMaxRepeatM(
        const AscendC::LocalTensor<float>& dst, const AscendC::LocalTensor<float>& src,
        const AscendC::LocalTensor<float>& tempTensor, uint32_t curRowNum, uint32_t kSeqTile, uint32_t kSeqTileRound)
    {
        if (kSeqTile <= FLOAT_VECTOR_SIZE) {
            AscendC::WholeReduceMax(
                dst, src, kSeqTile, curRowNum, 1, 1, kSeqTileRound / FLOAT_BLOCK_SIZE,
                AscendC::ReduceOrder::ORDER_ONLY_VALUE);
        } else {
            AscendC::DataCopy(
                tempTensor, src,
                AscendC::DataCopyParams(
                    curRowNum, FLOAT_VECTOR_SIZE / FLOAT_BLOCK_SIZE,
                    (kSeqTileRound - FLOAT_VECTOR_SIZE) / FLOAT_BLOCK_SIZE, 0));
            AscendC::PipeBarrier<PIPE_V>();
            auto repeatTimes = kSeqTile / FLOAT_VECTOR_SIZE;
            auto tailLen = kSeqTile % FLOAT_VECTOR_SIZE;
            for (uint32_t rowmaxIdx = 1; rowmaxIdx < repeatTimes; ++rowmaxIdx) {
                AscendC::Max(
                    tempTensor, tempTensor, src[rowmaxIdx * FLOAT_VECTOR_SIZE], FLOAT_VECTOR_SIZE, curRowNum,
                    AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, kSeqTileRound / FLOAT_BLOCK_SIZE));
                AscendC::PipeBarrier<PIPE_V>();
            }
            if (tailLen > 0) {
                AscendC::Max(
                    tempTensor, tempTensor, src[kSeqTile / FLOAT_VECTOR_SIZE * FLOAT_VECTOR_SIZE], tailLen, curRowNum,
                    AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, kSeqTileRound / FLOAT_BLOCK_SIZE));
            }
            AscendC::PipeBarrier<PIPE_V>();
            uint32_t mask = repeatTimes > 0 ? FLOAT_VECTOR_SIZE : tailLen;
            AscendC::WholeReduceMax(dst, tempTensor, mask, curRowNum, 1, 1, 8, AscendC::ReduceOrder::ORDER_ONLY_VALUE);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    CATLASS_DEVICE
    void SubCoreCompute(
        AscendC::GlobalTensor<ElementOutput> gOutput, AscendC::GlobalTensor<ElementInput> gInput,
        AscendC::GlobalTensor<ElementInput> gmOutput, AscendC::GlobalTensor<ElementInput> glOutput,
        const LayoutOutput& layoutOutput, const LayoutInput& layoutInput, uint32_t rowOffset)
    {
        uint32_t curRowNum = layoutInput.shape(0);
        uint32_t kSeqTile = layoutInput.shape(1);
        uint32_t kSeqTileRound = layoutInput.stride(0);
        uint32_t subMRound = (curRowNum + 15) / 16 * 16;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
        AscendC::DataCopy(
            lsUbTensor, gInput, AscendC::DataCopyParams(1, curRowNum * kSeqTileRound / FLOAT_BLOCK_SIZE, 0, 0));

        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);

        // muls scale_value
        AscendC::Muls(lsUbTensor, lsUbTensor, tor, curRowNum * kSeqTileRound);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(lsUbTensor, lsUbTensor, unsharedMaskUbTensor, curRowNum * kSeqTileRound);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        // *** lm = rowmax(ls)
        ReduceMaxRepeatM(lmUbTensor, lsUbTensor, lpUbTensor32, curRowNum, kSeqTile, kSeqTileRound);

        // *** ls = ls - hm_block
        TensorSubValueRepeatM(
            lsUbTensor, lsUbTensor, lmUbTensor, tvUbTensor, curRowNum, subMRound, kSeqTile, kSeqTileRound);
        AscendC::Exp(lsUbTensor, lsUbTensor, curRowNum * kSeqTileRound);
        AscendC::PipeBarrier<PIPE_V>();
        // *** lp = castfp32to16(ls)
        if (std::is_same<ElementOutput, bfloat16_t>::value) {
            AscendC::Cast(tvUbTensor16, lsUbTensor, AscendC::RoundMode::CAST_RINT, curRowNum * kSeqTileRound);
        } else {
            AscendC::Cast(tvUbTensor16, lsUbTensor, AscendC::RoundMode::CAST_NONE, curRowNum * kSeqTileRound);
        }
        AscendC::PipeBarrier<PIPE_V>();
        // *** ll = rowsum(ls32)
        ReduceSumRepeatM(llUbTensor, lsUbTensor, curRowNum, kSeqTile, kSeqTileRound);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);

        // Do not truncate a final half-block (e.g. three rows with an eight-element stride).
        AscendC::DataCopyExtParams copyPParams{
            1, static_cast<uint32_t>(curRowNum * kSeqTileRound * sizeof(ElementOutput)), 0, 0, 0};
        AscendC::DataCopyPad(gOutput, tvUbTensor16, copyPParams);

        auto copyLen = curRowNum;
        if (copyLen % FLOAT_BLOCK_SIZE == 0) {
            AscendC::DataCopy(gmOutput[rowOffset], lmUbTensor, copyLen);
            AscendC::DataCopy(glOutput[rowOffset], llUbTensor, copyLen);
        } else {
            AscendC::DataCopyExtParams copyOutParams;
            copyOutParams.blockCount = 1;
            copyOutParams.blockLen = static_cast<uint32_t>(copyLen * sizeof(float));
            copyOutParams.srcStride = 0;
            copyOutParams.dstStride = 0;
            copyOutParams.rsv = 0;
            AscendC::DataCopyPad(gmOutput[rowOffset], lmUbTensor, copyOutParams);
            AscendC::DataCopyPad(glOutput[rowOffset], llUbTensor, copyOutParams);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
    }

    CATLASS_DEVICE
    void operator()(
        AscendC::GlobalTensor<ElementOutput> gOutput, AscendC::GlobalTensor<ElementInput> gInput,
        AscendC::GlobalTensor<ElementInput> gmOutput, AscendC::GlobalTensor<ElementInput> glOutput,
        const LayoutOutput& layoutOutput, const LayoutInput& layoutInput, GemmCoord actualBlockShape,
        uint32_t curHeadNum)
    {
        uint32_t rowActual = actualBlockShape.m();
        uint32_t nActual = actualBlockShape.n();

        uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        uint32_t rowSplitSubBlock = SplitRows(rowActual, AscendC::GetSubBlockNum());
        uint32_t rowActualThisSubBlock = (subBlockIdx == 0) ? rowSplitSubBlock : (rowActual - rowSplitSubBlock);
        uint32_t rowOffsetSubBlock = subBlockIdx * rowSplitSubBlock;

        if (rowActualThisSubBlock > 0) {
            int64_t offsetInput = layoutInput.GetOffset(MatrixCoord(rowOffsetSubBlock, 0));
            auto gInputThisSubBlock = gInput[offsetInput];
            auto layoutInputThisSubBlock = layoutInput.GetTileLayout(MatrixCoord(rowActualThisSubBlock, nActual));
            int64_t offsetOutput = layoutOutput.GetOffset(MatrixCoord(rowOffsetSubBlock, 0));
            auto gOutputThisSubBlock = gOutput[offsetOutput];
            auto layoutOutputThisSubBlock = layoutOutput.GetTileLayout(MatrixCoord(rowActualThisSubBlock, nActual));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
            SubCoreCompute(
                gOutputThisSubBlock, gInputThisSubBlock, gmOutput, glOutput, layoutOutputThisSubBlock,
                layoutInputThisSubBlock, rowOffsetSubBlock);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        }
    }

private:
    float tor;
    uint32_t pingpongFlag = 0;
    uint32_t kvSplitCoreNum = 1;
    AscendC::LocalTensor<ElementOutput> tvUbTensor16;
    AscendC::LocalTensor<float> lpUbTensor32;
    AscendC::LocalTensor<float> lsUbTensor;
    AscendC::LocalTensor<float> lmUbTensor;
    AscendC::LocalTensor<float> llUbTensor;
    AscendC::LocalTensor<float> tvUbTensor;
    AscendC::LocalTensor<float> unsharedMaskUbTensor;

    CopyGmToUbInput copyGmToUbInput;
    CopyGmToUbMask copyGmToUbMask;
    CopyUbToGmOutput copyUbToGmOutput;
};

// Ascend950 specialization - same implementation as AtlasA2 since Ascend C APIs are compatible
template <class OutputType_, class InputType_, class MaskType_>
class BlockEpilogue<EpilogueAscend950FAUnsharedSoftmax, OutputType_, InputType_, MaskType_>
    : public BlockEpilogue<EpilogueAtlasA2FAUnsharedSoftmax, OutputType_, InputType_, MaskType_> {
public:
    using Base = BlockEpilogue<EpilogueAtlasA2FAUnsharedSoftmax, OutputType_, InputType_, MaskType_>;
    using DispatchPolicy = EpilogueAscend950FAUnsharedSoftmax;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using Base::Base;
};

} // namespace Catlass::Epilogue::Block

#endif // CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_FA_UNSHARED_SOFTMAX_HPP
