/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_ASCEND950_MLA_SOFTMAX_HPP
#define CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_ASCEND950_MLA_SOFTMAX_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/epilogue/tile/tile_copy.hpp"
#include "catlass/epilogue/tile/copy_ub_to_l1_tla.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

namespace Catlass::Epilogue::Block {

template <class OutputType_, class InputType_, class MaskType_>
class BlockEpilogue<EpilogueAscend950MLASoftmax, OutputType_, InputType_, MaskType_> {
public:
    // Type aliases
    using DispatchPolicy = EpilogueAscend950MLASoftmax;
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
    static constexpr uint32_t UB_UINT8_BLOCK_SIZE_MLA = 16384;
    static constexpr uint32_t HALF_DM_UB_SIZE = 128;
    static constexpr uint32_t VECTOR_SIZE = 128;
    static constexpr uint32_t HALF_LL_UB_SIZE = 256;
    static constexpr uint32_t REDUCE_UB_SIZE = 1024;
    // A single L1 pair holds P_hi in slot 0 and P_lo in slot 1. PV releases
    // it after both components reach L0A (event 11, and event 27 for AIV1).
    static constexpr uint32_t P_L1_PAIR_FREE_EVENT = 11;

    CATLASS_DEVICE
    BlockEpilogue(Arch::Resource<ArchTag>& resource, float tor_, uint32_t maxKvSplitCoreNum_, uint32_t pL1BufAddrStart)
    {
        // Allocate UB space
        constexpr uint32_t LS_UB_TENSOR_OFFSET = 0;
        constexpr uint32_t LP_UB_TENSOR_OFFSET = 0;
        // constexpr uint32_t LP_UB_TENSOR_OFFSET = 2 * UB_UINT8_BLOCK_SIZE_MLA;
        constexpr uint32_t LM_UB_TENSOR_OFFSET = 6 * UB_UINT8_BLOCK_SIZE_MLA;
        constexpr uint32_t HM_UB_TENSOR_OFFSET = 6 * UB_UINT8_BLOCK_SIZE_MLA + 1 * UB_UINT8_LINE_SIZE;
        constexpr uint32_t DM_UB_TENSOR_OFFSET = 6 * UB_UINT8_BLOCK_SIZE_MLA + 6 * UB_UINT8_LINE_SIZE;
        constexpr uint32_t LL_UB_TENSOR_OFFSET = 6 * UB_UINT8_BLOCK_SIZE_MLA + 9 * UB_UINT8_LINE_SIZE;
        constexpr uint32_t GM_UB_TENSOR_OFFSET = 6 * UB_UINT8_BLOCK_SIZE_MLA + 13 * UB_UINT8_LINE_SIZE;
        // Relocated from block 10 to block 7, which was unreferenced. tv only needs
        // REDUCE_UB_SIZE * 2 floats (8KB), so reserving blocks 10-11 wasted 24KB.
        // Freeing 160-192KB lets goUbTensor32 grow to 64KB and keep the O
        // accumulator resident, which removes the OUpdate GM round trip.
        constexpr uint32_t TV_UB_TENSOR_OFFSET = 7 * UB_UINT8_BLOCK_SIZE_MLA;
        // Block 14 is free since the rescale-o output cast became in place.
        // Holds P already ordered as the L1 zN strips: 8 fractal columns x
        // subMRound rows x 16 elements = 16KB at subMRound 64.
        constexpr uint32_t PACKED_P_UB_TENSOR_OFFSET = 14 * UB_UINT8_BLOCK_SIZE_MLA;

        tor = tor_;
        maxKvSplitCoreNum = maxKvSplitCoreNum_;
        tvUbTensor16 = resource.ubBuf.template GetBufferByByte<ElementOutput>(LP_UB_TENSOR_OFFSET);
        lpUbTensor32 = resource.ubBuf.template GetBufferByByte<float>(LP_UB_TENSOR_OFFSET);
        lsUbTensor = resource.ubBuf.template GetBufferByByte<float>(LS_UB_TENSOR_OFFSET);
        lmUbTensor = resource.ubBuf.template GetBufferByByte<float>(LM_UB_TENSOR_OFFSET);
        hmUbTensor = resource.ubBuf.template GetBufferByByte<float>(HM_UB_TENSOR_OFFSET);
        gmUbTensor[0] = resource.ubBuf.template GetBufferByByte<float>(GM_UB_TENSOR_OFFSET);
        gmUbTensor[1] = resource.ubBuf.template GetBufferByByte<float>(GM_UB_TENSOR_OFFSET + UB_UINT8_LINE_SIZE);
        dmUbTensor = resource.ubBuf.template GetBufferByByte<float>(DM_UB_TENSOR_OFFSET);
        llUbTensor = resource.ubBuf.template GetBufferByByte<float>(LL_UB_TENSOR_OFFSET);
        tvUbTensor = resource.ubBuf.template GetBufferByByte<float>(TV_UB_TENSOR_OFFSET);
        residualPUbTensor = resource.ubBuf.template GetBufferByByte<ElementOutput>(TV_UB_TENSOR_OFFSET);
        packedPUbTensor = resource.ubBuf.template GetBufferByByte<ElementOutput>(PACKED_P_UB_TENSOR_OFFSET);
        for (uint32_t i = 0; i < 2; ++i) {
            l1PTensor[i] = resource.l1Buf.template GetBufferByByte<ElementOutput>(
                pL1BufAddrStart + i * 128 * 128 * sizeof(ElementOutput));
        }
    }

    CATLASS_DEVICE
    ~BlockEpilogue()
    {}

    // ---------------------------------------------------------------------
    // regbase (AscendC::MicroAPI) vector path.
    // Mirrors block_epilogue_fa_softmax_ascend950.hpp (49_fai), adapted for
    // MLA's runtime row stride kSeqTileRound = RoundUp<16>(kSeqTile).
    // ---------------------------------------------------------------------
    static constexpr uint32_t REG_VL_F32 = 64;     // FP32 lanes per vector register
    static constexpr float REG_MIN_VALUE = -3e38f; // stands in for -inf on padding lanes

    // pass 1: S *= tor, force padding to -inf, reduce the per-row max.
    // nValid  = kSeqTile       (real KV columns)
    // stride  = kSeqTileRound  (UB row pitch; only these lanes may be written)
    __simd_vf__ inline void ScaleAndRowMaxRegbase(
        __ubuf__ float* srcUb, __ubuf__ float* rowMaxUb, uint16_t m, uint32_t stride, uint32_t nValid, float dScale)
    {
        using namespace AscendC::MicroAPI;
        RegTensor<float> minVreg;
        RegTensor<float> srcVreg0;
        RegTensor<float> srcVreg1;
        RegTensor<float> maxTmpVreg;
        RegTensor<float> maxVreg;
        UnalignReg maxUreg;

        const bool twoReg = (stride > REG_VL_F32);
        // UpdateMask takes uint32_t&, so the lane counts have to be real lvalues.
        uint32_t lanesStore0 = twoReg ? REG_VL_F32 : stride;
        uint32_t lanesStore1 = twoReg ? (stride - REG_VL_F32) : 1u;
        uint32_t lanesValid0 = (nValid < REG_VL_F32) ? nValid : REG_VL_F32;
        uint32_t lanesValid1 = (nValid > REG_VL_F32) ? (nValid - REG_VL_F32) : 1u;

        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        // store masks: never write past this row
        MaskReg pregStore0 = UpdateMask<uint32_t>(lanesStore0);
        MaskReg pregStore1 = UpdateMask<uint32_t>(lanesStore1);
        // valid masks: everything else in the register is padding or foreign data
        MaskReg pregValid0 = UpdateMask<uint32_t>(lanesValid0);
        MaskReg pregValid1 = UpdateMask<uint32_t>(lanesValid1);

        Duplicate(minVreg, REG_MIN_VALUE);

        for (uint16_t i = 0; i < m; ++i) {
            LoadAlign(srcVreg0, srcUb + i * stride);
            Muls(srcVreg0, srcVreg0, dScale, pregStore0);
            Select(srcVreg0, srcVreg0, minVreg, pregValid0);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(srcUb + i * stride, srcVreg0, pregStore0);
            if (twoReg) {
                LoadAlign(srcVreg1, srcUb + i * stride + REG_VL_F32);
                Muls(srcVreg1, srcVreg1, dScale, pregStore1);
                Select(srcVreg1, srcVreg1, minVreg, pregValid1);
                StoreAlign<float, StoreDist::DIST_NORM_B32>(srcUb + i * stride + REG_VL_F32, srcVreg1, pregStore1);
                Max(maxTmpVreg, srcVreg0, srcVreg1, pregFull);
                ReduceMax(maxVreg, maxTmpVreg, pregFull);
            } else {
                ReduceMax(maxVreg, srcVreg0, pregFull);
            }
            StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(rowMaxUb, maxVreg, maxUreg, 1);
        }
        StoreUnAlignPost(rowMaxUb, maxUreg, 0);
    }

    // pass 2: P = cast(exp(S - hm)) and ll = rowsum(exp(S - hm)).
    // The FP32 exp result stays in registers and is never spilled back to UB.
    __simd_vf__ inline void ExpSumCastRegbase(
        __ubuf__ ElementOutput* pUb, __ubuf__ ElementOutput* pResidualUb, __ubuf__ float* srcUb,
        __ubuf__ float* rowMaxUb, __ubuf__ float* rowSumUb, uint16_t m, uint32_t stride, uint32_t nValid)
    {
        using namespace AscendC::MicroAPI;
        constexpr static CastTrait castTraitZero = {
            RegLayout::ZERO,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::IsSameType<ElementOutput, bfloat16_t>::value ? AscendC::RoundMode::CAST_RINT :
                                                                    AscendC::RoundMode::CAST_ROUND,
        };
        constexpr static CastTrait castBackZero = {
            RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

        RegTensor<float> zeroVreg;
        RegTensor<float> maxVreg;
        RegTensor<float> srcVreg0;
        RegTensor<float> srcVreg1;
        RegTensor<float> expVreg0;
        RegTensor<float> expVreg1;
        RegTensor<float> expSumVreg;
        RegTensor<float> sumVreg;
        RegTensor<float> decodedVreg;
        RegTensor<float> residualVreg;
        RegTensor<ElementOutput> castVreg;
        RegTensor<ElementOutput> residualCastVreg;
        RegTensor<ElementOutput> packLoVreg;
        RegTensor<ElementOutput> packHiVreg;
        UnalignReg sumUreg;

        const bool twoReg = (stride > REG_VL_F32);
        // UpdateMask takes uint32_t&, so the lane counts have to be real lvalues.
        uint32_t lanesValid0 = (nValid < REG_VL_F32) ? nValid : REG_VL_F32;
        uint32_t lanesValid1 = (nValid > REG_VL_F32) ? (nValid - REG_VL_F32) : 1u;
        uint32_t lanesB16Lo = twoReg ? REG_VL_F32 : stride;
        uint32_t lanesB16Hi = twoReg ? (stride - REG_VL_F32) : 1u;

        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregFull16 = CreateMask<uint16_t, MaskPattern::ALL>();
        MaskReg pregValid0 = UpdateMask<uint32_t>(lanesValid0);
        MaskReg pregValid1 = UpdateMask<uint32_t>(lanesValid1);
        // b16 store masks, again clamped to the real row stride
        MaskReg pregB16Lo = UpdateMask<uint16_t>(lanesB16Lo);
        MaskReg pregB16Hi = UpdateMask<uint16_t>(lanesB16Hi);

        Duplicate(zeroVreg, 0.0f);

        for (uint16_t i = 0; i < m; ++i) {
            // DIST_BRC_B32 broadcasts the row max straight into every lane,
            // which is what the classic path needed an explicit Brcb for.
            LoadAlign<float, LoadDist::DIST_BRC_B32>(maxVreg, rowMaxUb + i);

            LoadAlign(srcVreg0, srcUb + i * stride);
            ExpSub(expVreg0, srcVreg0, maxVreg, pregFull);
            Select(expVreg0, expVreg0, zeroVreg, pregValid0);
            Cast<ElementOutput, float, castTraitZero>(castVreg, expVreg0, pregFull);
            Cast<float, ElementOutput, castBackZero>(decodedVreg, castVreg, pregFull16);
            Sub(residualVreg, expVreg0, decodedVreg, pregFull);
            Cast<ElementOutput, float, castTraitZero>(residualCastVreg, residualVreg, pregFull);
            DeInterleave(packLoVreg, packHiVreg, castVreg, castVreg);
            StoreAlign<ElementOutput, StoreDist::DIST_NORM_B16>(pUb + i * stride, packLoVreg, pregB16Lo);
            DeInterleave(packLoVreg, packHiVreg, residualCastVreg, residualCastVreg);
            StoreAlign<ElementOutput, StoreDist::DIST_NORM_B16>(pResidualUb + i * stride, packLoVreg, pregB16Lo);

            if (twoReg) {
                LoadAlign(srcVreg1, srcUb + i * stride + REG_VL_F32);
                ExpSub(expVreg1, srcVreg1, maxVreg, pregFull);
                Select(expVreg1, expVreg1, zeroVreg, pregValid1);
                Cast<ElementOutput, float, castTraitZero>(castVreg, expVreg1, pregFull);
                Cast<float, ElementOutput, castBackZero>(decodedVreg, castVreg, pregFull16);
                Sub(residualVreg, expVreg1, decodedVreg, pregFull);
                Cast<ElementOutput, float, castTraitZero>(residualCastVreg, residualVreg, pregFull);
                DeInterleave(packLoVreg, packHiVreg, castVreg, castVreg);
                StoreAlign<ElementOutput, StoreDist::DIST_NORM_B16>(
                    pUb + i * stride + REG_VL_F32, packLoVreg, pregB16Hi);
                DeInterleave(packLoVreg, packHiVreg, residualCastVreg, residualCastVreg);
                StoreAlign<ElementOutput, StoreDist::DIST_NORM_B16>(
                    pResidualUb + i * stride + REG_VL_F32, packLoVreg, pregB16Hi);
                Add(expSumVreg, expVreg0, expVreg1, pregFull);
                ReduceSum(sumVreg, expSumVreg, pregFull);
            } else {
                ReduceSum(sumVreg, expVreg0, pregFull);
            }
            StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(rowSumUb, sumVreg, sumUreg, 1);
        }
        StoreUnAlignPost(rowSumUb, sumUreg, 0);
    }

    // zN geometry for the P element type.
    static constexpr uint32_t ZN_C0_ELEMS = 32 / sizeof(ElementOutput); // 16 for fp16/bf16
    static constexpr uint32_t ZN_FULL_TILE = 128;                       // full KV tile width
    static constexpr uint32_t ZN_REPEAT_STRIDE = 1;                     // next row = +1 block
    static constexpr uint32_t ZN_MAX_ROWS = 64;                         // 8 * 64 * 16 * 2B = 16KB

    // Full-tile pass 2 that emits P directly in L1 fractal (zN) order.
    // blockStride is the distance between fractal-column strips, in 32B blocks,
    // i.e. RoundUp<16>(curRowNum) -- one block per row per strip.
    __simd_vf__ inline void ExpSumPackZnRegbase(
        __ubuf__ ElementOutput* pUb, __ubuf__ float* srcUb, __ubuf__ float* rowMaxUb, __ubuf__ float* rowSumUb,
        uint16_t m, uint32_t stride, uint32_t blockStride)
    {
        using namespace AscendC::MicroAPI;
        constexpr static CastTrait castTraitZero = {
            RegLayout::ZERO,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::IsSameType<ElementOutput, bfloat16_t>::value ? AscendC::RoundMode::CAST_RINT :
                                                                    AscendC::RoundMode::CAST_ROUND,
        };
        constexpr static CastTrait castTraitOne = {
            RegLayout::ONE,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::IsSameType<ElementOutput, bfloat16_t>::value ? AscendC::RoundMode::CAST_RINT :
                                                                    AscendC::RoundMode::CAST_ROUND,
        };

        RegTensor<float> maxVreg;
        RegTensor<float> srcVreg0;
        RegTensor<float> srcVreg1;
        RegTensor<float> expVreg0;
        RegTensor<float> expVreg1;
        RegTensor<float> expVreg;
        RegTensor<float> sumVreg;
        RegTensor<ElementOutput> dstVreg0;
        RegTensor<ElementOutput> dstVreg1;
        RegTensor<ElementOutput> dstVreg;
        UnalignReg sumUreg;

        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregFull16 = CreateMask<uint16_t, MaskPattern::ALL>();

        for (uint16_t i = 0; i < m; ++i) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(maxVreg, rowMaxUb + i);
            // De-interleaved dual load: srcVreg0 gets the even lanes of the row,
            // srcVreg1 the odd ones. Cast ZERO / ONE + Or puts them back in order.
            LoadAlign<float, LoadDist::DIST_DINTLV_B32>(srcVreg0, srcVreg1, srcUb + i * stride);
            ExpSub(expVreg0, srcVreg0, maxVreg, pregFull);
            ExpSub(expVreg1, srcVreg1, maxVreg, pregFull);
            // The two halves partition the row, so their sum is the row sum.
            Add(expVreg, expVreg0, expVreg1, pregFull);
            Cast<ElementOutput, float, castTraitZero>(dstVreg0, expVreg0, pregFull);
            Cast<ElementOutput, float, castTraitOne>(dstVreg1, expVreg1, pregFull);
            Or((RegTensor<uint16_t>&)dstVreg, (RegTensor<uint16_t>&)dstVreg0, (RegTensor<uint16_t>&)dstVreg1,
               pregFull16);
            // 8 blocks of 16 elements, one per fractal column.
            StoreAlign<ElementOutput, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                pUb, dstVreg, blockStride, ZN_REPEAT_STRIDE, pregFull16);
            ReduceSum(sumVreg, expVreg, pregFull);
            StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(rowSumUb, sumVreg, sumUreg, 1);
        }
        StoreUnAlignPost(rowSumUb, sumUreg, 0);
    }

    CATLASS_DEVICE
    void SetVecMask(int32_t len)
    {
        uint64_t mask = 0;
        uint64_t one = 1;
        uint64_t temp = len % FLOAT_VECTOR_SIZE;
        for (int64_t i = 0; i < temp; i++) {
            mask |= one << i;
        }

        if (len == VECTOR_SIZE || len == 0) {
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        } else if (len >= FLOAT_VECTOR_SIZE) {
            AscendC::SetVectorMask<int8_t>(mask, (uint64_t)-1);
        } else {
            AscendC::SetVectorMask<int8_t>(0x0, mask);
        }
    }

    CATLASS_DEVICE
    void SetBlockReduceMask(int32_t len)
    {
        if (len > 8 || len < 1) {
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
            return;
        }
        uint64_t subMask = ((uint64_t)1 << len) - 1;
        uint64_t maskValue = (subMask << 48) + (subMask << 32) + (subMask << 16) + subMask + (subMask << 56) +
                             (subMask << 40) + (subMask << 24) + (subMask << 8);
        AscendC::SetVectorMask<int8_t>(maskValue, maskValue);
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
            SetMask(kSeqTile);
            AscendC::RepeatReduceSum<float, false>(dst, src, curRowNum, 0, 0, 1, 1, kSeqTileRound / FLOAT_BLOCK_SIZE);
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        } else {
            for (uint32_t rowsum_idx = 1; rowsum_idx < kSeqTile / FLOAT_VECTOR_SIZE; ++rowsum_idx) {
                AscendC::Add<float, false>(
                    src, src, src[rowsum_idx * FLOAT_VECTOR_SIZE], (uint64_t)0, curRowNum,
                    AscendC::BinaryRepeatParams(
                        1, 1, 1, kSeqTileRound / FLOAT_BLOCK_SIZE, kSeqTileRound / FLOAT_BLOCK_SIZE,
                        kSeqTileRound / FLOAT_BLOCK_SIZE));
                AscendC::PipeBarrier<PIPE_V>();
            }
            if (kSeqTile % FLOAT_VECTOR_SIZE > 0) {
                SetMask(kSeqTile % FLOAT_VECTOR_SIZE);
                AscendC::Add<float, false>(
                    src, src, src[kSeqTile / FLOAT_VECTOR_SIZE * FLOAT_VECTOR_SIZE], (uint64_t)0, curRowNum,
                    AscendC::BinaryRepeatParams(
                        1, 1, 1, kSeqTileRound / FLOAT_BLOCK_SIZE, kSeqTileRound / FLOAT_BLOCK_SIZE,
                        kSeqTileRound / FLOAT_BLOCK_SIZE));
                AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::RepeatReduceSum<float, false>(dst, src, curRowNum, 0, 0, 1, 1, kSeqTileRound / FLOAT_BLOCK_SIZE);
        }
    }

    CATLASS_DEVICE
    void TensorSubValueRepeatM(
        const AscendC::LocalTensor<float>& dst, const AscendC::LocalTensor<float>& src,
        const AscendC::LocalTensor<float>& MaxTensor, const AscendC::LocalTensor<float>& tempMaxTensor,
        uint32_t curRowNum, uint32_t subMRound, uint32_t kSeqTile, uint32_t kSeqTileRound)
    {
        AscendC::Brcb(
            tempMaxTensor.ReinterpretCast<uint32_t>(), MaxTensor.ReinterpretCast<uint32_t>(),
            subMRound / FLOAT_BLOCK_SIZE, AscendC::BrcbRepeatParams(1, 8));
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t subIdx = 0; subIdx < kSeqTile / FLOAT_VECTOR_SIZE; ++subIdx) {
            AscendC::Sub<float, false>(
                dst[subIdx * FLOAT_VECTOR_SIZE], src[subIdx * FLOAT_VECTOR_SIZE], tempMaxTensor, (uint64_t)0, curRowNum,
                AscendC::BinaryRepeatParams(
                    1, 1, 0, kSeqTileRound / FLOAT_BLOCK_SIZE, kSeqTileRound / FLOAT_BLOCK_SIZE, 1));
        }
        if (kSeqTile % FLOAT_VECTOR_SIZE > 0) {
            SetMask(kSeqTile % FLOAT_VECTOR_SIZE);
            AscendC::Sub<float, false>(
                dst[kSeqTile / FLOAT_VECTOR_SIZE * FLOAT_VECTOR_SIZE],
                src[kSeqTile / FLOAT_VECTOR_SIZE * FLOAT_VECTOR_SIZE], tempMaxTensor, (uint64_t)0, curRowNum,
                AscendC::BinaryRepeatParams(
                    1, 1, 0, kSeqTileRound / FLOAT_BLOCK_SIZE, kSeqTileRound / FLOAT_BLOCK_SIZE, 1));
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    CATLASS_DEVICE
    void RowsumTAILTILE(
        const AscendC::LocalTensor<float>& srcUb, const AscendC::LocalTensor<float>& rowsumUb,
        const AscendC::LocalTensor<float>& tvUbTensor, uint32_t numRowsRound, uint32_t numElems,
        uint32_t numElemsAligned)
    {
        if (numElems >= FLOAT_VECTOR_SIZE) {
            AscendC::BlockReduceSum<float, false>(
                tvUbTensor, srcUb, numRowsRound, 0, 1, 1, numElemsAligned / FLOAT_BLOCK_SIZE);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceSum<float, false>(
                rowsumUb, tvUbTensor, (numRowsRound * FLOAT_BLOCK_SIZE + FLOAT_VECTOR_SIZE - 1) / FLOAT_VECTOR_SIZE, 0,
                1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint64_t rowSumIdx = 1; rowSumIdx < (uint64_t)numElems / FLOAT_VECTOR_SIZE; ++rowSumIdx) {
                AscendC::BlockReduceSum<float, false>(
                    tvUbTensor, srcUb[rowSumIdx * FLOAT_VECTOR_SIZE], numRowsRound, 0, 1, 1,
                    numElemsAligned / FLOAT_BLOCK_SIZE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::BlockReduceSum<float, false>(
                    tvUbTensor[REDUCE_UB_SIZE], tvUbTensor,
                    (numRowsRound * FLOAT_BLOCK_SIZE + FLOAT_VECTOR_SIZE - 1) / FLOAT_VECTOR_SIZE, 0, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                SetVecMask(numRowsRound);
                AscendC::Add<float, false>(
                    rowsumUb, rowsumUb, tvUbTensor[REDUCE_UB_SIZE], (uint64_t)0, 1,
                    AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
            }
        }
        if (numElems % FLOAT_VECTOR_SIZE > 0) {
            SetVecMask(numElems % FLOAT_VECTOR_SIZE);
            AscendC::BlockReduceSum<float, false>(
                tvUbTensor, srcUb[numElems / FLOAT_VECTOR_SIZE * FLOAT_VECTOR_SIZE], numRowsRound, 0, 1, 1,
                numElemsAligned / FLOAT_BLOCK_SIZE);
            AscendC::PipeBarrier<PIPE_V>();
            SetBlockReduceMask((numElems % FLOAT_VECTOR_SIZE + FLOAT_BLOCK_SIZE - 1) / FLOAT_BLOCK_SIZE);
            if (numElems < FLOAT_VECTOR_SIZE) {
                AscendC::BlockReduceSum<float, false>(
                    rowsumUb, tvUbTensor, (numRowsRound * FLOAT_BLOCK_SIZE + FLOAT_VECTOR_SIZE - 1) / FLOAT_VECTOR_SIZE,
                    0, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                AscendC::BlockReduceSum<float, false>(
                    tvUbTensor[REDUCE_UB_SIZE], tvUbTensor,
                    (numRowsRound * FLOAT_BLOCK_SIZE + FLOAT_VECTOR_SIZE - 1) / FLOAT_VECTOR_SIZE, 0, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                SetVecMask(numRowsRound);
                AscendC::Add<float, false>(
                    rowsumUb, rowsumUb, tvUbTensor[REDUCE_UB_SIZE], (uint64_t)0, 1,
                    AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        }
    }

    CATLASS_DEVICE
    void ReduceMaxRepeatM(
        const AscendC::LocalTensor<float>& dst, const AscendC::LocalTensor<float>& src,
        const AscendC::LocalTensor<float>& tempTensor, uint32_t curRowNum, uint32_t kSeqTile, uint32_t kSeqTileRound)
    {
        if (kSeqTile <= FLOAT_VECTOR_SIZE) {
            SetMask(kSeqTile);
            AscendC::WholeReduceMax<float, false>(
                dst, src, (int32_t)0, curRowNum, 1, 1, kSeqTileRound / FLOAT_BLOCK_SIZE,
                AscendC::ReduceOrder::ORDER_ONLY_VALUE);
        } else {
            AscendC::DataCopy(
                tempTensor, src,
                AscendC::DataCopyParams(
                    curRowNum, HALF_VECTOR_SIZE / BLOCK_SIZE, (kSeqTileRound - FLOAT_VECTOR_SIZE) / FLOAT_BLOCK_SIZE,
                    0));
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t rowmaxIdx = 1; rowmaxIdx < kSeqTile / FLOAT_VECTOR_SIZE; ++rowmaxIdx) {
                AscendC::Max<float, false>(
                    tempTensor, tempTensor, src[rowmaxIdx * FLOAT_VECTOR_SIZE], (uint64_t)0, curRowNum,
                    AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, kSeqTileRound / FLOAT_BLOCK_SIZE));
                AscendC::PipeBarrier<PIPE_V>();
            }
            if (kSeqTile % FLOAT_VECTOR_SIZE > 0) {
                SetMask(kSeqTile % FLOAT_VECTOR_SIZE);
                AscendC::Max<float, false>(
                    tempTensor, tempTensor, src[kSeqTile / FLOAT_VECTOR_SIZE * FLOAT_VECTOR_SIZE], (uint64_t)0,
                    curRowNum, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, kSeqTileRound / FLOAT_BLOCK_SIZE));
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
            AscendC::WholeReduceMax<float, false>(
                dst, tempTensor, (int32_t)0, curRowNum, 1, 1, 8, AscendC::ReduceOrder::ORDER_ONLY_VALUE);
        }
        AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        AscendC::PipeBarrier<PIPE_V>();
    }

    // Full 128-column tile: S never spills after scaling. Reduction, online
    // row-max update, exp, sum and ZN output packing share one register loop.
    template <bool UPDATE>
    __simd_vf__ inline void FusedSoftmax128(
        __ubuf__ ElementOutput* pUb, __ubuf__ ElementOutput* pResidualUb, __ubuf__ float* sUb, __ubuf__ float* gmUb,
        __ubuf__ float* dmUb, __ubuf__ float* llUb, uint16_t m, uint32_t blockStride, float scale)
    {
        using namespace AscendC::MicroAPI;
        constexpr static CastTrait cz = {
            RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING,
            AscendC::IsSameType<ElementOutput, bfloat16_t>::value ? AscendC::RoundMode::CAST_RINT :
                                                                    AscendC::RoundMode::CAST_ROUND};
        constexpr static CastTrait co = {
            RegLayout::ONE, SatMode::SAT, MaskMergeMode::ZEROING,
            AscendC::IsSameType<ElementOutput, bfloat16_t>::value ? AscendC::RoundMode::CAST_RINT :
                                                                    AscendC::RoundMode::CAST_ROUND};
        constexpr static CastTrait backZero = {
            RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
        constexpr static CastTrait backOne = {
            RegLayout::ONE, SatMode::UNKNOWN, MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
        RegTensor<float> s0, s1, mx, tmp, old, delta, sum;
        RegTensor<float> decoded0, decoded1, residual0, residual1;
        RegTensor<ElementOutput> p0, p1, p;
        RegTensor<ElementOutput> residualP0, residualP1, residualP;
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
        UnalignReg gmStore, dmStore, llStore;
        __ubuf__ float* gmOut = gmUb;
        for (uint16_t i = 0; i < m; ++i) {
            LoadAlign<float, LoadDist::DIST_DINTLV_B32>(s0, s1, sUb + i * 128);
            Muls(s0, s0, scale, all);
            Muls(s1, s1, scale, all);
            Max(tmp, s0, s1, all);
            ReduceMax(mx, tmp, all);
            Duplicate<float, HighLowPart::LOWEST>(mx, mx, all);
            if constexpr (UPDATE) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(old, gmUb + i);
                Max(mx, mx, old, all);
                Sub(delta, old, mx, all);
                StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(dmUb, delta, dmStore, 1);
            }
            StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(gmOut, mx, gmStore, 1);
            ExpSub(s0, s0, mx, all);
            ExpSub(s1, s1, mx, all);
            Add(tmp, s0, s1, all);
            ReduceSum(sum, tmp, all);
            StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(llUb, sum, llStore, 1);
            Cast<ElementOutput, float, cz>(p0, s0, all);
            Cast<ElementOutput, float, co>(p1, s1, all);
            Cast<float, ElementOutput, backZero>(decoded0, p0, all16);
            Cast<float, ElementOutput, backOne>(decoded1, p1, all16);
            Sub(residual0, s0, decoded0, all);
            Sub(residual1, s1, decoded1, all);
            Cast<ElementOutput, float, cz>(residualP0, residual0, all);
            Cast<ElementOutput, float, co>(residualP1, residual1, all);
            Or((RegTensor<uint16_t>&)p, (RegTensor<uint16_t>&)p0, (RegTensor<uint16_t>&)p1, all16);
            StoreAlign<ElementOutput, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                pUb, p, blockStride, 1, all16);
            Or((RegTensor<uint16_t>&)residualP, (RegTensor<uint16_t>&)residualP0, (RegTensor<uint16_t>&)residualP1,
               all16);
            StoreAlign<ElementOutput, StoreDist::DIST_NORM_B16>(pResidualUb + i * 128, residualP, all16);
        }
        StoreUnAlignPost(gmOut, gmStore, 0);
        if constexpr (UPDATE) {
            StoreUnAlignPost(dmUb, dmStore, 0);
        }
        StoreUnAlignPost(llUb, llStore, 0);
    }

    CATLASS_DEVICE
    void SubCoreCompute(
        const LayoutOutput& layoutOutput, const LayoutInput& layoutInput, uint32_t rowOffset, uint32_t totalRows,
        uint32_t nIdx, uint32_t softmaxPingPongFlag, uint32_t* glFlag, uint32_t taskPingPongFlag, uint32_t sUbOffset,
        uint32_t pReadyEvent)
    {
        uint32_t curRowNum = layoutInput.shape(0);
        uint32_t kSeqTile = layoutInput.shape(1);
        uint32_t kSeqTileRound = layoutInput.stride(0);
        uint32_t subMRound = (curRowNum + 16 - 1) / 16 * 16;
        uint32_t sub_m_d64 = (curRowNum + 63) / 64; // up aligned to 128
        uint64_t dmUbOffsetCurCycle = (uint64_t)(softmaxPingPongFlag * HALF_DM_UB_SIZE);
        uint64_t llUbOffsetCurCycle = (uint64_t)(softmaxPingPongFlag * HALF_LL_UB_SIZE);
        const bool znFast = (kSeqTile == ZN_FULL_TILE) && (kSeqTileRound == ZN_FULL_TILE) && (subMRound <= ZN_MAX_ROWS);
        if (znFast) {
            if (maxKvSplitCoreNum != 1 && nIdx == 0 && glFlag[taskPingPongFlag] == 1) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(taskPingPongFlag + 2);
                glFlag[taskPingPongFlag] = 0;
            }
            if (nIdx == 0) {
                FusedSoftmax128<false>(
                    (__ubuf__ ElementOutput*)packedPUbTensor.GetPhyAddr(),
                    (__ubuf__ ElementOutput*)residualPUbTensor.GetPhyAddr(),
                    (__ubuf__ float*)lsUbTensor[sUbOffset].GetPhyAddr(),
                    (__ubuf__ float*)gmUbTensor[taskPingPongFlag].GetPhyAddr(),
                    (__ubuf__ float*)dmUbTensor[dmUbOffsetCurCycle].GetPhyAddr(),
                    (__ubuf__ float*)llUbTensor[llUbOffsetCurCycle].GetPhyAddr(), (uint16_t)curRowNum, subMRound, tor);
            } else {
                FusedSoftmax128<true>(
                    (__ubuf__ ElementOutput*)packedPUbTensor.GetPhyAddr(),
                    (__ubuf__ ElementOutput*)residualPUbTensor.GetPhyAddr(),
                    (__ubuf__ float*)lsUbTensor[sUbOffset].GetPhyAddr(),
                    (__ubuf__ float*)gmUbTensor[taskPingPongFlag].GetPhyAddr(),
                    (__ubuf__ float*)dmUbTensor[dmUbOffsetCurCycle].GetPhyAddr(),
                    (__ubuf__ float*)llUbTensor[llUbOffsetCurCycle].GetPhyAddr(), (uint16_t)curRowNum, subMRound, tor);
            }
        } else {
            // regbase pass 1: ls *= tor and lm = rowmax(ls) in a single pass.
            ScaleAndRowMaxRegbase(
                (__ubuf__ float*)lsUbTensor[sUbOffset].GetPhyAddr(), (__ubuf__ float*)lmUbTensor.GetPhyAddr(),
                (uint16_t)curRowNum, kSeqTileRound, kSeqTile, tor);
            AscendC::PipeBarrier<PIPE_V>();

            if (nIdx != 0) {
                AscendC::Max<float, false>(
                    hmUbTensor, lmUbTensor, gmUbTensor[taskPingPongFlag], (uint64_t)0, sub_m_d64,
                    AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Sub<float, false>(
                    dmUbTensor[dmUbOffsetCurCycle], gmUbTensor[taskPingPongFlag], hmUbTensor, (uint64_t)0, sub_m_d64,
                    AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                AscendC::DataCopy(
                    hmUbTensor, lmUbTensor, AscendC::DataCopyParams(1, subMRound / FLOAT_BLOCK_SIZE, 0, 0));
                AscendC::PipeBarrier<PIPE_V>();
            }
            // *** gm = hm
            AscendC::DataCopy(
                gmUbTensor[taskPingPongFlag], hmUbTensor,
                AscendC::DataCopyParams(1, subMRound / FLOAT_BLOCK_SIZE, 0, 0));
            AscendC::PipeBarrier<PIPE_V>();

            if (maxKvSplitCoreNum != 1) {
                if (nIdx == 0) {
                    if (glFlag[taskPingPongFlag] == 1) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(taskPingPongFlag + 2);
                        glFlag[taskPingPongFlag] = 0;
                    }
                }
            }

            // Tail tiles retain row-major P_hi and P_lo; the FP32 sum is
            // computed from exp itself, before either half-precision cast.
            ExpSumCastRegbase(
                (__ubuf__ ElementOutput*)tvUbTensor16[sUbOffset * 2].GetPhyAddr(),
                (__ubuf__ ElementOutput*)residualPUbTensor.GetPhyAddr(),
                (__ubuf__ float*)lsUbTensor[sUbOffset].GetPhyAddr(), (__ubuf__ float*)hmUbTensor.GetPhyAddr(),
                (__ubuf__ float*)llUbTensor[llUbOffsetCurCycle].GetPhyAddr(), (uint16_t)curRowNum, kSeqTileRound,
                kSeqTile);
        }
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

        // The previous PV releases the pair before producing OTmp. Waiting
        // here therefore permits Softmax(n+1) to precede RescaleO(n).
        AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(P_L1_PAIR_FREE_EVENT);

        if (znFast) {
            // Strips are already in zN order; one descriptor moves all of them.
            // L1 offset of (rowOffset, fractal col 0) is rowOffset * C0.
            uint32_t rowsRound = (totalRows + ZN_C0_ELEMS - 1) / ZN_C0_ELEMS * ZN_C0_ELEMS;
            uint32_t nFractalCols = kSeqTileRound / ZN_C0_ELEMS;
            AscendC::DataCopy(
                l1PTensor[0][rowOffset * ZN_C0_ELEMS], packedPUbTensor,
                AscendC::DataCopyParams(
                    (uint16_t)nFractalCols, (uint16_t)curRowNum, (uint16_t)(subMRound - curRowNum),
                    (uint16_t)(rowsRound - curRowNum)));
        } else {
            auto ubLayout =
                tla::MakeLayout(tla::MakeShape(curRowNum, kSeqTile), tla::MakeStride(kSeqTileRound, tla::Int<1>{}));
            auto ubPTensor = tla::MakeTensor(tvUbTensor16[sUbOffset * 2], ubLayout, Arch::PositionUB{});
            auto l1Layout = tla::MakeLayout<ElementOutput, layout::zN>(totalRows, kSeqTileRound);
            auto l1PFull = tla::MakeTensor(l1PTensor[0], l1Layout, Arch::PositionL1{});
            auto l1PTile = GetTile(l1PFull, tla::MakeCoord(rowOffset, 0), tla::MakeShape(curRowNum, kSeqTile));
            using CopyUbToL1P = Tile::CopyUb2L1Tla<ArchTag, decltype(ubPTensor), decltype(l1PTile)>;
            CopyUbToL1P copyUbToL1P;
            copyUbToL1P(l1PTile, ubPTensor);
        }
        auto residualUbLayout =
            tla::MakeLayout(tla::MakeShape(curRowNum, kSeqTile), tla::MakeStride(kSeqTileRound, tla::Int<1>{}));
        auto residualUbTensor = tla::MakeTensor(residualPUbTensor, residualUbLayout, Arch::PositionUB{});
        auto residualL1Layout = tla::MakeLayout<ElementOutput, layout::zN>(totalRows, kSeqTileRound);
        auto residualL1Full = tla::MakeTensor(l1PTensor[1], residualL1Layout, Arch::PositionL1{});
        auto residualL1Tile =
            GetTile(residualL1Full, tla::MakeCoord(rowOffset, 0), tla::MakeShape(curRowNum, kSeqTile));
        using CopyResidualUbToL1 = Tile::CopyUb2L1Tla<ArchTag, decltype(residualUbTensor), decltype(residualL1Tile)>;
        CopyResidualUbToL1 copyResidualUbToL1;
        copyResidualUbToL1(residualL1Tile, residualUbTensor);
        AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(pReadyEvent);
        // The 16KB residual allocation is shared by both ping-pong stages and
        // later vector epilogues. Retire its MTE3 reader before returning.
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
    }

    CATLASS_DEVICE
    void operator()(
        const LayoutOutput& layoutOutput, const LayoutInput& layoutInput, GemmCoord actualBlockShape, uint32_t nIdx,
        uint32_t curHeadNum, uint32_t softmaxPingPongFlag, uint32_t* glFlag, uint32_t taskPingPongFlag,
        uint32_t sReadyEvent, uint32_t pReadyEvent)
    {
        uint32_t rowActual = actualBlockShape.m();
        uint32_t nActual = actualBlockShape.n();
        uint32_t tokenNumPerHead = rowActual / curHeadNum;

        uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        uint32_t subBlockNum = AscendC::GetSubBlockNum();
        uint32_t sUbOffset = softmaxPingPongFlag * 8192;

        uint32_t curHeadSplitSubBlock = curHeadNum / subBlockNum;
        uint32_t curHeadThisSubBlock = (subBlockIdx == 0) ? curHeadSplitSubBlock : (curHeadNum - curHeadSplitSubBlock);

        uint32_t rowActualThisSubBlock = curHeadThisSubBlock * tokenNumPerHead;
        uint32_t rowOffsetSubBlock = subBlockIdx * curHeadSplitSubBlock * tokenNumPerHead;

        if (rowActualThisSubBlock > 0) {
            AscendC::CrossCoreWaitFlag<4, PIPE_V>(sReadyEvent);
            auto layoutInputThisSubBlock = layoutInput.GetTileLayout(MatrixCoord(rowActualThisSubBlock, nActual));
            auto layoutOutputThisSubBlock = layoutOutput.GetTileLayout(MatrixCoord(rowActualThisSubBlock, nActual));
            SubCoreCompute(
                layoutOutputThisSubBlock, layoutInputThisSubBlock, rowOffsetSubBlock, rowActual, nIdx,
                softmaxPingPongFlag, glFlag, taskPingPongFlag, sUbOffset, pReadyEvent);
        }
    }

private:
    float tor;
    uint32_t pingpongFlag = 0;
    uint32_t maxKvSplitCoreNum = 1;
    AscendC::LocalTensor<ElementOutput> tvUbTensor16;
    AscendC::LocalTensor<float> lpUbTensor32;
    AscendC::LocalTensor<float> lsUbTensor;
    AscendC::LocalTensor<float> lmUbTensor;
    AscendC::LocalTensor<float> hmUbTensor;
    AscendC::LocalTensor<float> gmUbTensor[2];
    AscendC::LocalTensor<float> dmUbTensor;
    AscendC::LocalTensor<float> llUbTensor;
    AscendC::LocalTensor<float> tvUbTensor;
    AscendC::LocalTensor<ElementOutput> residualPUbTensor;
    AscendC::LocalTensor<ElementOutput> packedPUbTensor;
    AscendC::LocalTensor<ElementOutput> l1PTensor[2];

    CopyGmToUbInput copyGmToUbInput;
    CopyGmToUbMask copyGmToUbMask;
    CopyUbToGmOutput copyUbToGmOutput;
};

} // namespace Catlass::Epilogue::Block

#endif // CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_ASCEND950_MLA_SOFTMAX_HPP
