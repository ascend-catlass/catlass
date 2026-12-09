/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_ASCEND950_MLA_RESCALE_O_HPP
#define CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_ASCEND950_MLA_RESCALE_O_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/epilogue/tile/tile_copy.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

namespace Catlass::Epilogue::Block {

template <class OutputType_, class UpdateType_, class InputType_>
class BlockEpilogue<EpilogueAscend950MLARescaleO, OutputType_, UpdateType_, InputType_> {
public:
    // Type aliases
    using DispatchPolicy = EpilogueAscend950MLARescaleO;
    using ArchTag = typename DispatchPolicy::ArchTag;

    using ElementOutput = typename OutputType_::Element;
    using ElementUpdate = typename UpdateType_::Element;
    using ElementInput = typename InputType_::Element;

    using LayoutOutput = typename OutputType_::Layout;
    using LayoutUpdate = typename UpdateType_::Layout;
    using LayoutInput = typename InputType_::Layout;

    static constexpr uint32_t HALF_ELENUM_PER_BLK = 16;
    static constexpr uint32_t HALF_ELENUM_PER_VECCALC = 128;
    static constexpr uint32_t FLOAT_ELENUM_PER_VECCALC = 64;
    static constexpr uint32_t HALF_ELENUM_PER_LINE = 256;
    static constexpr uint32_t FLOAT_ELENUM_PER_LINE = 128;
    static constexpr uint32_t MULTIPLIER = 2;
    static constexpr uint32_t FLOAT_BLOCK_SIZE = 8;
    static constexpr uint32_t FLOAT_VECTOR_SIZE = 64;
    static constexpr uint32_t UB_UINT8_LINE_SIZE = 512;
    static constexpr uint32_t UB_UINT8_BLOCK_SIZE_MLA = 16384;
    // Enlarged from 8 to 16 so that goUbTensor32's two stages span 32
    // accumulator rows (2 * 16 * embedRound(512) * 4B = 64KB, blocks 8-11).
    // A sub-block whose row count fits in those stages keeps O resident in UB
    // for the whole n loop instead of spilling it to GM every cycle.
    static constexpr uint32_t ROW_WISE_CYCLE_TILE = 16;
    static constexpr uint32_t GO_UB_STAGES = 2;
    static constexpr uint32_t HALF_DM_UB_SIZE = 128;
    static constexpr uint32_t HALF_LL_UB_SIZE = 256;
    static constexpr uint32_t VECTOR_SIZE = 128;
    static constexpr uint32_t EMBED_SPLIT_SIZE = 128;
    static constexpr uint32_t EMBED_SPLIT_LOOP = 4;
    static constexpr uint32_t OTMP_STAGES = 2;

    CATLASS_DEVICE
    void SetPartialResidency(bool enabled)
    {
        partialResidentEnabled = enabled;
    }

    CATLASS_DEVICE
    BlockEpilogue(
        Arch::Resource<ArchTag>& resource, uint32_t maxKvSplitCoreNum_, uint32_t oTmpUbBufAddrStart,
        uint32_t oTmpUbBufAddrStart1)
    {
        // Allocate UB space
        // The fp16/bf16 output is now cast in place on top of the accumulator
        // (see the isLastNTile branch), mirroring 49_fai. UB block 14, which used
        // to hold oTmpOutputUbTensor16, is free.
        constexpr uint32_t DM_UB_TENSOR_OFFSET = 6 * UB_UINT8_BLOCK_SIZE_MLA + 6 * UB_UINT8_LINE_SIZE;
        constexpr uint32_t LL_UB_TENSOR_OFFSET = 6 * UB_UINT8_BLOCK_SIZE_MLA + 9 * UB_UINT8_LINE_SIZE;
        constexpr uint32_t GL_UB_TENSOR_OFFSET = 6 * UB_UINT8_BLOCK_SIZE_MLA + 15 * UB_UINT8_LINE_SIZE;
        constexpr uint32_t GO_UB_TENSOR_OFFSET = 8 * UB_UINT8_BLOCK_SIZE_MLA;
        // Relocated from block 10 to block 7, which was unreferenced. tv only needs
        // REDUCE_UB_SIZE * 2 floats (8KB), so reserving blocks 10-11 wasted 24KB.
        // Freeing 160-192KB lets goUbTensor32 grow to 64KB and keep the O
        // accumulator resident, which removes the OUpdate GM round trip.
        constexpr uint32_t TV_UB_TENSOR_OFFSET = 7 * UB_UINT8_BLOCK_SIZE_MLA;
        constexpr uint32_t HM_UB_TENSOR_OFFSET = 6 * UB_UINT8_BLOCK_SIZE_MLA + 1 * UB_UINT8_LINE_SIZE;
        constexpr uint32_t GM_UB_TENSOR_OFFSET = 6 * UB_UINT8_BLOCK_SIZE_MLA + 13 * UB_UINT8_LINE_SIZE;

        maxKvSplitCoreNum = maxKvSplitCoreNum_;
        dmUbTensor = resource.ubBuf.template GetBufferByByte<float>(DM_UB_TENSOR_OFFSET);
        llUbTensor = resource.ubBuf.template GetBufferByByte<float>(LL_UB_TENSOR_OFFSET);
        glUbTensor = resource.ubBuf.template GetBufferByByte<float>(GL_UB_TENSOR_OFFSET);
        tvUbTensor = resource.ubBuf.template GetBufferByByte<float>(TV_UB_TENSOR_OFFSET);
        goUbTensor32 = resource.ubBuf.template GetBufferByByte<float>(GO_UB_TENSOR_OFFSET);
        hmUbTensor = resource.ubBuf.template GetBufferByByte<float>(HM_UB_TENSOR_OFFSET);
        gmUbTensor[0] = resource.ubBuf.template GetBufferByByte<float>(GM_UB_TENSOR_OFFSET);
        gmUbTensor[1] = resource.ubBuf.template GetBufferByByte<float>(GM_UB_TENSOR_OFFSET + UB_UINT8_LINE_SIZE);
        oTmpUbTensor[0] = resource.ubBuf.template GetBufferByByte<ElementInput>(oTmpUbBufAddrStart);
        oTmpUbTensor[1] = resource.ubBuf.template GetBufferByByte<ElementInput>(oTmpUbBufAddrStart1);
    }

    CATLASS_DEVICE
    ~BlockEpilogue()
    {}

    // ---------------------------------------------------------------------
    // regbase (AscendC::MicroAPI) vector path.
    // Mirrors block_epilogue_fa_rescale_o_ascend950.hpp (49_fai), adapted for
    // MLA's split accumulator layout: `go` is strided by embedRound and offset
    // by embedSplitOffset, while `lo` (the PV result) is strided by
    // EMBED_SPLIT_SIZE. The column count is always exactly EMBED_SPLIT_SIZE,
    // so there is no column tail to mask.
    // ---------------------------------------------------------------------
    static constexpr uint32_t REG_VL_F32 = 64;                             // FP32 lanes per register
    static constexpr uint32_t REG_N_LOOPS = EMBED_SPLIT_SIZE / REG_VL_F32; // == 2

    // go = go * dm + lo, with dm broadcast per row straight out of UB.
    __simd_vf__ inline void FlashUpdateRegbase(
        __ubuf__ float* goUb, __ubuf__ float* loUb, __ubuf__ float* dmUb, uint16_t m, uint32_t goStride,
        uint32_t loStride)
    {
        using namespace AscendC::MicroAPI;
        RegTensor<float> dmVreg;
        RegTensor<float> preVreg;
        RegTensor<float> curVreg;
        RegTensor<float> mulVreg;
        RegTensor<float> addVreg;
        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();

        for (uint16_t i = 0; i < m; ++i) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(dmVreg, dmUb + i);
            for (uint16_t j = 0; j < REG_N_LOOPS; ++j) {
                LoadAlign(preVreg, goUb + i * goStride + j * REG_VL_F32);
                LoadAlign(curVreg, loUb + i * loStride + j * REG_VL_F32);
                Mul(mulVreg, dmVreg, preVreg, pregFull);
                Add(addVreg, mulVreg, curVreg, pregFull);
                StoreAlign<float, StoreDist::DIST_NORM_B32>(goUb + i * goStride + j * REG_VL_F32, addVreg, pregFull);
            }
        }
    }

    // go = (go * dm + lo) / gl in one pass, mirroring 49_fai FlashUpdateLastNew.
    // Saves the separate LastDivRegbase sweep on the final n tile.
    __simd_vf__ inline void FlashUpdateLastRegbase(
        __ubuf__ float* goUb, __ubuf__ float* loUb, __ubuf__ float* dmUb, __ubuf__ float* glUb, uint16_t m,
        uint32_t goStride, uint32_t loStride)
    {
        using namespace AscendC::MicroAPI;
        RegTensor<float> dmVreg;
        RegTensor<float> glVreg;
        RegTensor<float> preVreg;
        RegTensor<float> curVreg;
        RegTensor<float> mulVreg;
        RegTensor<float> addVreg;
        RegTensor<float> divVreg;
        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();

        for (uint16_t i = 0; i < m; ++i) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(dmVreg, dmUb + i);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(glVreg, glUb + i);
            for (uint16_t j = 0; j < REG_N_LOOPS; ++j) {
                LoadAlign(preVreg, goUb + i * goStride + j * REG_VL_F32);
                LoadAlign(curVreg, loUb + i * loStride + j * REG_VL_F32);
                Mul(mulVreg, dmVreg, preVreg, pregFull);
                Add(addVreg, mulVreg, curVreg, pregFull);
                Div(divVreg, addVreg, glVreg, pregFull);
                StoreAlign<float, StoreDist::DIST_NORM_B32>(goUb + i * goStride + j * REG_VL_F32, divVreg, pregFull);
            }
        }
    }

    // go = go / gl, with gl broadcast per row straight out of UB.
    __simd_vf__ inline void LastDivRegbase(__ubuf__ float* goUb, __ubuf__ float* glUb, uint16_t m, uint32_t goStride)
    {
        using namespace AscendC::MicroAPI;
        RegTensor<float> glVreg;
        RegTensor<float> curVreg;
        RegTensor<float> divVreg;
        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();

        for (uint16_t i = 0; i < m; ++i) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(glVreg, glUb + i);
            for (uint16_t j = 0; j < REG_N_LOOPS; ++j) {
                LoadAlign(curVreg, goUb + i * goStride + j * REG_VL_F32);
                Div(divVreg, curVreg, glVreg, pregFull);
                StoreAlign<float, StoreDist::DIST_NORM_B32>(goUb + i * goStride + j * REG_VL_F32, divVreg, pregFull);
            }
        }
    }

    // out = cast(go), packed in-register instead of a separate full-tile pass.
    __simd_vf__ inline void CastOutRegbase(
        __ubuf__ ElementOutput* outUb, __ubuf__ float* goUb, uint16_t m, uint32_t goStride, uint32_t outStride)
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
        RegTensor<float> x0, x1;
        RegTensor<ElementOutput> y0, y1, packed;
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
        for (uint16_t i = 0; i < m; ++i) {
            LoadAlign<float, LoadDist::DIST_DINTLV_B32>(x0, x1, goUb + i * goStride);
            Cast<ElementOutput, float, cz>(y0, x0, all);
            Cast<ElementOutput, float, co>(y1, x1, all);
            Or((RegTensor<uint16_t>&)packed, (RegTensor<uint16_t>&)y0, (RegTensor<uint16_t>&)y1, all16);
            StoreAlign<ElementOutput, StoreDist::DIST_NORM_B16>(outUb + i * outStride, packed, all16);
        }
    }

    // Keep non-fused Mul + Add rounding identical to the existing path.
    __simd_vf__ inline void UpdateRowStatsRegbase(__ubuf__ float* dmUb, __ubuf__ float* glUb, __ubuf__ float* llUb)
    {
        using namespace AscendC::MicroAPI;
        RegTensor<float> dm, gl, ll;
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        LoadAlign(dm, dmUb);
        LoadAlign(gl, glUb);
        LoadAlign(ll, llUb);
        Exp(dm, dm, all);
        Mul(gl, dm, gl, all);
        Add(gl, gl, ll, all);
        StoreAlign(dmUb, dm, all);
        StoreAlign(glUb, gl, all);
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
    void CopyUpdateGmToUb(
        const AscendC::LocalTensor<ElementUpdate>& dst, AscendC::GlobalTensor<ElementUpdate> src, uint32_t rowNum,
        uint32_t embedRound, uint32_t embedSplitOffset)
    {
        auto fullLayout =
            tla::MakeLayout(tla::MakeShape(rowNum, embedRound), tla::MakeStride(embedRound, tla::Int<1>{}));
        auto sliceShape = tla::MakeShape(rowNum, EMBED_SPLIT_SIZE);
        auto gmFull = tla::MakeTensor(src, fullLayout, Arch::PositionGM{});
        auto ubFull = tla::MakeTensor(
            dst,
            tla::MakeLayout(tla::MakeShape(rowNum, EMBED_SPLIT_SIZE), tla::MakeStride(EMBED_SPLIT_SIZE, tla::Int<1>{})),
            Arch::PositionUB{});
        auto gmSlice = GetTile(gmFull, tla::MakeCoord(0, embedSplitOffset), sliceShape);
        auto ubSlice = GetTile(ubFull, tla::MakeCoord(0, 0), sliceShape);
        using CopyGmToUb = Tile::CopyGm2UbTla<ArchTag, decltype(gmSlice), decltype(ubSlice)>;
        CopyGmToUb copyGmToUb;
        copyGmToUb(ubSlice, gmSlice);
    }

    CATLASS_DEVICE
    void CopyUpdateUbToGm(
        AscendC::GlobalTensor<ElementUpdate> dst, const AscendC::LocalTensor<ElementUpdate>& src, uint32_t rowNum,
        uint32_t embedRound, uint32_t embedSplitOffset)
    {
        auto fullLayout =
            tla::MakeLayout(tla::MakeShape(rowNum, embedRound), tla::MakeStride(embedRound, tla::Int<1>{}));
        auto sliceShape = tla::MakeShape(rowNum, EMBED_SPLIT_SIZE);
        auto gmFull = tla::MakeTensor(dst, fullLayout, Arch::PositionGM{});
        auto ubFull = tla::MakeTensor(
            src,
            tla::MakeLayout(tla::MakeShape(rowNum, EMBED_SPLIT_SIZE), tla::MakeStride(EMBED_SPLIT_SIZE, tla::Int<1>{})),
            Arch::PositionUB{});
        auto gmSlice = GetTile(gmFull, tla::MakeCoord(0, embedSplitOffset), sliceShape);
        auto ubSlice = GetTile(ubFull, tla::MakeCoord(0, 0), sliceShape);
        using CopyUbToGm = Tile::CopyUb2GmTla<ArchTag, decltype(ubSlice), decltype(gmSlice)>;
        CopyUbToGm copyUbToGm;
        copyUbToGm(gmSlice, ubSlice);
    }

    CATLASS_DEVICE
    void SubCoreCompute(
        const AscendC::LocalTensor<ElementInput>& input, AscendC::GlobalTensor<ElementUpdate> gUpdate,
        AscendC::GlobalTensor<ElementOutput> gOutput, AscendC::GlobalTensor<ElementUpdate> gOCoreTmp,
        AscendC::GlobalTensor<ElementUpdate> gl, const LayoutInput& layoutInput, const LayoutOutput& layoutOutput,
        const LayoutUpdate& layoutUpdate, uint32_t nIdx, uint32_t isLastNTile, uint32_t needRowLoop,
        uint32_t rowLoopIdx, uint32_t proTokenIdx, uint32_t proTokenNum, uint32_t epiTokenNum, uint32_t integralHeadNum,
        uint32_t rescaleOPingPongFlag, uint32_t* glFlag, uint32_t taskPingPongFlag, uint32_t embedSplitIdx,
        uint32_t goResident, uint32_t rowCycleTile, uint32_t oTmpFreeEvent, bool releaseOTmp)
    {
        uint32_t curRowNum = layoutInput.shape(0);
        uint32_t embed = layoutInput.shape(1);
        uint32_t embedRound = layoutInput.stride(0);
        uint32_t embedSplitOffset = embedSplitIdx * EMBED_SPLIT_SIZE;
        // Non-resident OUpdate only needs the current 128-column slice in UB.
        // Each ping-pong stage stays within the existing 32 KB allocation.
        // Reserve stage 0 for one live 128-column slice across n tiles.
        // Other slices share stage 1; existing acquire/release fences protect it.
        // Small-row full residency and multi-row-cycle fallback are unchanged.
        const bool partialResident = partialResidentEnabled && !goResident && !needRowLoop;
        const bool cachedSlice = partialResident && embedSplitIdx == 0;
        if (partialResident) {
            oPingPangFlag = cachedSlice ? 0 : 1;
        }
        uint32_t goStride = goResident ? embedRound : EMBED_SPLIT_SIZE;
        uint32_t goSplitOffset = goResident ? embedSplitOffset : 0;
        uint32_t strideQO = layoutOutput.stride(0);
        uint32_t tokenNumPerHead = layoutOutput.shape(0);
        uint32_t curRowNumAligned64 = (curRowNum + FLOAT_ELENUM_PER_VECCALC - 1) / FLOAT_ELENUM_PER_VECCALC;
        uint32_t curRowNumRound = (curRowNum + HALF_ELENUM_PER_BLK - 1) / HALF_ELENUM_PER_BLK * HALF_ELENUM_PER_BLK;
        uint64_t dmUbOffsetCurCycle = (uint64_t)(rescaleOPingPongFlag * HALF_DM_UB_SIZE + rowLoopIdx * rowCycleTile);
        uint64_t llUbOffsetCurCycle = (uint64_t)(rescaleOPingPongFlag * HALF_LL_UB_SIZE + rowLoopIdx * rowCycleTile);
        // Resident: address by row-loop position so every cycle owns its own
        // rows across the entire n loop and never needs GM. Non-resident:
        // keep the original ping-pong stage backed by gUpdate in GM.
        uint32_t oUbOffset = (goResident ? rowLoopIdx : oPingPangFlag) * ROW_WISE_CYCLE_TILE * embedRound;
        uint32_t qHeads = strideQO / embed;

        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(oPingPangFlag);
        AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(oPingPangFlag + 4);
        if ((nIdx - 1) != 0) {
            // *** dm = exp(dm)
            if (embedSplitIdx == 0 && rowLoopIdx == 0) {
                UpdateRowStatsRegbase(
                    (__ubuf__ float*)dmUbTensor[dmUbOffsetCurCycle].GetPhyAddr(),
                    (__ubuf__ float*)glUbTensor.GetPhyAddr(),
                    (__ubuf__ float*)llUbTensor[llUbOffsetCurCycle].GetPhyAddr());
                AscendC::PipeBarrier<PIPE_V>();
            }
            // dm needs no explicit Brcb any more: FlashUpdateRegbase broadcasts it
            // out of UB with LoadAlign<DIST_BRC_B32>.
            if (!goResident && !cachedSlice) {
                CopyUpdateGmToUb(goUbTensor32[oUbOffset], gUpdate, curRowNum, embedRound, embedSplitOffset);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            }
            // regbase: go = go * dm + lo in one register-resident pass. On the
            // final n tile the divide by gl is folded into the same pass, so the
            // accumulator is not swept twice.
            if (isLastNTile) {
                FlashUpdateLastRegbase(
                    (__ubuf__ float*)goUbTensor32[oUbOffset + goSplitOffset].GetPhyAddr(),
                    (__ubuf__ float*)input.GetPhyAddr(), (__ubuf__ float*)dmUbTensor[dmUbOffsetCurCycle].GetPhyAddr(),
                    (__ubuf__ float*)glUbTensor[rowLoopIdx * rowCycleTile].GetPhyAddr(), (uint16_t)curRowNum, goStride,
                    EMBED_SPLIT_SIZE);
            } else {
                FlashUpdateRegbase(
                    (__ubuf__ float*)goUbTensor32[oUbOffset + goSplitOffset].GetPhyAddr(),
                    (__ubuf__ float*)input.GetPhyAddr(), (__ubuf__ float*)dmUbTensor[dmUbOffsetCurCycle].GetPhyAddr(),
                    (uint16_t)curRowNum, goStride, EMBED_SPLIT_SIZE);
            }
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            // *** gl = ll
            if (embedSplitIdx == 0 && rowLoopIdx == 0) {
                AscendC::DataCopy(
                    glUbTensor, llUbTensor[llUbOffsetCurCycle],
                    AscendC::DataCopyParams(1, 64 / FLOAT_BLOCK_SIZE, 0, 0));
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::DataCopy(
                goUbTensor32[oUbOffset + goSplitOffset], input,
                AscendC::DataCopyParams(
                    curRowNum, EMBED_SPLIT_SIZE / FLOAT_BLOCK_SIZE, 0,
                    (goStride - EMBED_SPLIT_SIZE) / FLOAT_BLOCK_SIZE));
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(oPingPangFlag);
        // OTmp is dead after the last row slice. Like 49-FAI, release it
        // before output normalization/cast and GM writeback complete.
        if (releaseOTmp) {
            AscendC::CrossCoreSetFlag<4, PIPE_V>(oTmpFreeEvent);
        }

        if (isLastNTile) {
            // The split-KV branch below still consumes the broadcast gl from
            // tvUbTensor (it runs Ln on it), so the Brcb is kept there and only
            // there. LastDivRegbase broadcasts gl itself, so the common
            // single-core path no longer needs it at all.
            if (maxKvSplitCoreNum != 1) {
                AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
                AscendC::Brcb(
                    tvUbTensor.ReinterpretCast<uint32_t>(),
                    glUbTensor.ReinterpretCast<uint32_t>()[rowLoopIdx * rowCycleTile],
                    curRowNumRound / FLOAT_BLOCK_SIZE, AscendC::BrcbRepeatParams(1, 8));
                AscendC::PipeBarrier<PIPE_V>();
            }
            // Already folded into FlashUpdateLastRegbase above unless this task
            // has a single n tile, in which case no update ran at all.
            if ((nIdx - 1) == 0) {
                LastDivRegbase(
                    (__ubuf__ float*)goUbTensor32[oUbOffset + goSplitOffset].GetPhyAddr(),
                    (__ubuf__ float*)glUbTensor[rowLoopIdx * rowCycleTile].GetPhyAddr(), (uint16_t)curRowNum, goStride);
                AscendC::PipeBarrier<PIPE_V>();
            }

            if (maxKvSplitCoreNum != 1) {
                if (embedSplitIdx == EMBED_SPLIT_LOOP - 1) {
                    AscendC::Ln<float, false>(
                        tvUbTensor, tvUbTensor, (uint64_t)0, curRowNum, AscendC::UnaryRepeatParams(1, 1, 8, 8));
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Brcb(
                        hmUbTensor.ReinterpretCast<uint32_t>(),
                        gmUbTensor[taskPingPongFlag].ReinterpretCast<uint32_t>()[rowLoopIdx * rowCycleTile],
                        curRowNumRound / FLOAT_BLOCK_SIZE, AscendC::BrcbRepeatParams(1, 8));
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add<float, false>(
                        tvUbTensor, tvUbTensor, hmUbTensor, (uint64_t)0, curRowNum,
                        AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                    if (tokenNumPerHead == 1) {
                        AscendC::DataCopyPad(
                            gl, tvUbTensor,
                            AscendC::DataCopyExtParams(curRowNum, 4, 0, (maxKvSplitCoreNum - 1) * 4, 0));
                    } else {
                        uint32_t innerOGmOffset = 0;
                        uint32_t innerGoUbOffset = 0;
                        if (proTokenNum != 0) {
                            AscendC::DataCopyPad(
                                gl[innerOGmOffset + proTokenIdx * maxKvSplitCoreNum * qHeads],
                                tvUbTensor[innerGoUbOffset],
                                AscendC::DataCopyExtParams(proTokenNum, 4, 0, (maxKvSplitCoreNum * qHeads - 1) * 4, 0));
                            innerOGmOffset += maxKvSplitCoreNum;
                            innerGoUbOffset += proTokenNum * FLOAT_BLOCK_SIZE;
                        }
                        for (uint32_t qNIdx = 0; qNIdx < integralHeadNum; qNIdx++) {
                            AscendC::DataCopyPad(
                                gl[innerOGmOffset], tvUbTensor[innerGoUbOffset],
                                AscendC::DataCopyExtParams(
                                    tokenNumPerHead, 4, 0, (maxKvSplitCoreNum * qHeads - 1) * 4, 0));
                            innerOGmOffset += maxKvSplitCoreNum;
                            innerGoUbOffset += tokenNumPerHead * FLOAT_BLOCK_SIZE;
                        }
                        if (epiTokenNum != 0) {
                            AscendC::DataCopyPad(
                                gl[innerOGmOffset], tvUbTensor[innerGoUbOffset],
                                AscendC::DataCopyExtParams(epiTokenNum, 4, 0, (maxKvSplitCoreNum * qHeads - 1) * 4, 0));
                        }
                    }

                    if (glFlag[taskPingPongFlag] == 0) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(taskPingPongFlag + 2);
                        glFlag[taskPingPongFlag] = 1;
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                uint32_t srcStride = (goStride - EMBED_SPLIT_SIZE) / FLOAT_BLOCK_SIZE;

                if (tokenNumPerHead == 1) {
                    AscendC::DataCopyPad(
                        gOCoreTmp[embedSplitOffset], goUbTensor32[oUbOffset + goSplitOffset],
                        AscendC::DataCopyExtParams(
                            curRowNum, EMBED_SPLIT_SIZE * sizeof(ElementUpdate), srcStride,
                            (maxKvSplitCoreNum * embed - EMBED_SPLIT_SIZE) * sizeof(ElementUpdate), 0));
                } else {
                    uint32_t innerOGmOffset = 0;
                    uint32_t innerGoUbOffset = oUbOffset + goSplitOffset;
                    if (proTokenNum != 0) {
                        AscendC::DataCopyPad(
                            gOCoreTmp[innerOGmOffset + proTokenIdx * maxKvSplitCoreNum * strideQO + embedSplitOffset],
                            goUbTensor32[innerGoUbOffset],
                            AscendC::DataCopyExtParams(
                                proTokenNum, EMBED_SPLIT_SIZE * sizeof(ElementUpdate), srcStride,
                                (maxKvSplitCoreNum * strideQO - EMBED_SPLIT_SIZE) * sizeof(ElementUpdate), 0));
                        innerOGmOffset += embed * maxKvSplitCoreNum;
                        innerGoUbOffset += proTokenNum * goStride;
                    }
                    for (uint32_t qNIdx = 0; qNIdx < integralHeadNum; qNIdx++) {
                        AscendC::DataCopyPad(
                            gOCoreTmp[innerOGmOffset + embedSplitOffset], goUbTensor32[innerGoUbOffset],
                            AscendC::DataCopyExtParams(
                                tokenNumPerHead, EMBED_SPLIT_SIZE * sizeof(ElementUpdate), srcStride,
                                (maxKvSplitCoreNum * strideQO - EMBED_SPLIT_SIZE) * sizeof(ElementUpdate), 0));
                        innerOGmOffset += embed * maxKvSplitCoreNum;
                        innerGoUbOffset += tokenNumPerHead * goStride;
                    }

                    if (epiTokenNum != 0) {
                        AscendC::DataCopyPad(
                            gOCoreTmp[innerOGmOffset + embedSplitOffset], goUbTensor32[innerGoUbOffset],
                            AscendC::DataCopyExtParams(
                                epiTokenNum, EMBED_SPLIT_SIZE * sizeof(ElementUpdate), srcStride,
                                (maxKvSplitCoreNum * strideQO - EMBED_SPLIT_SIZE) * sizeof(ElementUpdate), 0));
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
            } else {
                // regbase: fp32 -> fp16/bf16 packed in-register, written on top of
                // the accumulator slice itself. Row i lands in
                // [i * embedRound * 4B, + EMBED_SPLIT_SIZE * 2B), i.e. the first
                // quarter of its own 512B column window, so nothing else is hit.
                auto outUbTensor = goUbTensor32[oUbOffset + goSplitOffset].ReinterpretCast<ElementOutput>();
                uint32_t outStrideElems = goStride * MULTIPLIER;
                CastOutRegbase(
                    (__ubuf__ ElementOutput*)outUbTensor.GetPhyAddr(),
                    (__ubuf__ float*)goUbTensor32[oUbOffset + goSplitOffset].GetPhyAddr(), (uint16_t)curRowNum,
                    goStride, outStrideElems);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                // The source is no longer compact: skip the rest of the fp32 row.
                uint32_t srcStride = (outStrideElems - EMBED_SPLIT_SIZE) * sizeof(ElementOutput) / 32;
                if (tokenNumPerHead == 1) {
                    AscendC::DataCopyPad(
                        gOutput[embedSplitOffset], outUbTensor,
                        AscendC::DataCopyExtParams(
                            curRowNum, EMBED_SPLIT_SIZE * sizeof(ElementOutput), srcStride,
                            (embed - EMBED_SPLIT_SIZE) * sizeof(ElementOutput), 0));
                } else {
                    uint32_t innerOGmOffset = 0;
                    uint32_t innerGoUbOffset = 0;
                    if (proTokenNum != 0) {
                        AscendC::DataCopyPad(
                            gOutput[innerOGmOffset + proTokenIdx * strideQO + embedSplitOffset],
                            outUbTensor[innerGoUbOffset],
                            AscendC::DataCopyExtParams(
                                proTokenNum, EMBED_SPLIT_SIZE * sizeof(ElementOutput), srcStride,
                                (strideQO - EMBED_SPLIT_SIZE) * sizeof(ElementOutput), 0));
                        innerOGmOffset += embed;
                        innerGoUbOffset += proTokenNum * outStrideElems;
                    }
                    for (uint32_t qNIdx = 0; qNIdx < integralHeadNum; qNIdx++) {
                        AscendC::DataCopyPad(
                            gOutput[innerOGmOffset + embedSplitOffset], outUbTensor[innerGoUbOffset],
                            AscendC::DataCopyExtParams(
                                tokenNumPerHead, EMBED_SPLIT_SIZE * sizeof(ElementOutput), srcStride,
                                (strideQO - EMBED_SPLIT_SIZE) * sizeof(ElementOutput), 0));
                        innerOGmOffset += embed;
                        innerGoUbOffset += tokenNumPerHead * outStrideElems;
                    }
                    if (epiTokenNum != 0) {
                        AscendC::DataCopyPad(
                            gOutput[innerOGmOffset + embedSplitOffset], outUbTensor[innerGoUbOffset],
                            AscendC::DataCopyExtParams(
                                epiTokenNum, EMBED_SPLIT_SIZE * sizeof(ElementOutput), srcStride,
                                (strideQO - EMBED_SPLIT_SIZE) * sizeof(ElementOutput), 0));
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
            }
        } else if (!goResident && !cachedSlice) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
            CopyUpdateUbToGm(gUpdate, goUbTensor32[oUbOffset], curRowNum, embedRound, embedSplitOffset);
            // Later n tiles reload the stage through MTE2 before vector use.
            // The existing MTE3_MTE2 fence below plus MTE2_V on reload protects
            // that reuse without blocking V on each intermediate GM store.
            // Keep initialization and multi-row-cycle behavior conservative.
            if (nIdx == 1 || needRowLoop) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(oPingPangFlag + 4);
        if (needRowLoop || !goResident) {
            oPingPangFlag = 1 - oPingPangFlag;
        }
    }

    CATLASS_DEVICE
    void operator()(
        AscendC::GlobalTensor<ElementUpdate> gUpdate, AscendC::GlobalTensor<ElementOutput> gOutput,
        AscendC::GlobalTensor<ElementUpdate> gOCoreTmp, AscendC::GlobalTensor<ElementUpdate> gl,
        const LayoutInput& layoutInput, const LayoutOutput& layoutOutput, const LayoutUpdate& layoutUpdate,
        GemmCoord actualBlockShape, uint32_t nIdx, uint32_t isLastNTile, uint32_t curHeadNum,
        uint32_t rescaleOPingPongFlag, uint32_t* glFlag, uint32_t taskPingPongFlag, uint32_t embedSplitIdx,
        uint32_t oTmpReadyEvent, uint32_t oTmpFreeEvent)
    {
        uint32_t tokenNumPerHead = layoutOutput.shape(0);
        uint32_t embed = layoutInput.shape(1);
        uint32_t rowActual = actualBlockShape.m();    // curHeadNum * tokenNumPerHead
        uint32_t columnActual = actualBlockShape.n(); // embed

        uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        uint32_t subBlockNum = AscendC::GetSubBlockNum();

        uint32_t curHeadSplitSubBlock = curHeadNum / subBlockNum;
        uint32_t curHeadThisSubBlock = (subBlockIdx == 0) ? curHeadSplitSubBlock : (curHeadNum - curHeadSplitSubBlock);

        uint32_t rowActualThisSubBlock = curHeadThisSubBlock * tokenNumPerHead;
        uint32_t rowOffsetSubBlock = subBlockIdx * curHeadSplitSubBlock * tokenNumPerHead;
        uint32_t outOffsetSubBlock = subBlockIdx * curHeadSplitSubBlock * embed;

        if (rowActualThisSubBlock > 0) {
            AscendC::CrossCoreWaitFlag<4, PIPE_V>(oTmpReadyEvent);
            uint32_t goResident = rowActualThisSubBlock <= ROW_WISE_CYCLE_TILE * GO_UB_STAGES;
            uint32_t rowCycleTile = goResident ? ROW_WISE_CYCLE_TILE : 64;
            uint32_t rowLoop = (rowActualThisSubBlock + rowCycleTile - 1) / rowCycleTile;
            uint32_t needRowLoop = rowLoop > 1;
            // The rows of each cycle consist of multiple heads with several tokens.
            // There are several integral heads, one prologue head, one epilogue head.
            uint32_t proTokenIdx = 0;     // the token idx of the start token of the prologue part
            uint32_t proTokenNum = 0;     // the token num of the prologue part
            uint32_t epiTokenNum = 0;     // the token num of the epilogue part
            uint32_t integralHeadNum = 0; // the number of integral heads within a cycle
            for (uint32_t rowLoopIdx = 0; rowLoopIdx < rowLoop; rowLoopIdx++) {
                uint32_t rowOffsetLoop = rowLoopIdx * rowCycleTile;
                uint32_t rowOffsetCurCycle = rowOffsetSubBlock + rowOffsetLoop;
                uint32_t rowActualCurCycle =
                    (rowLoopIdx == (rowLoop - 1)) ? rowActualThisSubBlock - rowLoopIdx * rowCycleTile : rowCycleTile;
                auto inputThisCurCycle = oTmpUbTensor[embedSplitIdx % OTMP_STAGES][rowOffsetLoop * EMBED_SPLIT_SIZE];
                auto layoutInputCurCycle = layoutInput.GetTileLayout(MatrixCoord(rowActualCurCycle, columnActual));
                int64_t offsetOutput = rowLoopIdx * rowCycleTile / tokenNumPerHead * embed + outOffsetSubBlock;
                auto gOutputCurCycle = gOutput[offsetOutput];
                auto layoutOutputCurCycle = layoutOutput;
                int64_t offsetUpdate = layoutUpdate.GetOffset(MatrixCoord(rowOffsetCurCycle, 0));
                auto gUpdateCurCycle = gUpdate[offsetUpdate];
                auto layoutUpdateCurCycle = layoutUpdate.GetTileLayout(MatrixCoord(rowActualCurCycle, columnActual));
                proTokenIdx = epiTokenNum;
                proTokenNum = (tokenNumPerHead - epiTokenNum) % tokenNumPerHead;
                integralHeadNum = (rowActualCurCycle - proTokenNum) / tokenNumPerHead;
                epiTokenNum = rowActualCurCycle - proTokenNum - integralHeadNum * tokenNumPerHead;
                int64_t headIdx = rowOffsetLoop / tokenNumPerHead;
                SubCoreCompute(
                    inputThisCurCycle, gUpdateCurCycle, gOutputCurCycle, gOCoreTmp[headIdx * maxKvSplitCoreNum * embed],
                    gl[headIdx * maxKvSplitCoreNum], layoutInputCurCycle, layoutOutputCurCycle, layoutUpdateCurCycle,
                    nIdx, isLastNTile, needRowLoop, rowLoopIdx, proTokenIdx, proTokenNum, epiTokenNum, integralHeadNum,
                    rescaleOPingPongFlag, glFlag, taskPingPongFlag, embedSplitIdx, goResident, rowCycleTile,
                    oTmpFreeEvent, rowLoopIdx + 1 == rowLoop);
            }
        }
    }

private:
    uint32_t maxKvSplitCoreNum = 1;
    uint32_t oPingPangFlag = 0;
    bool partialResidentEnabled = false;
    AscendC::LocalTensor<float> dmUbTensor;
    AscendC::LocalTensor<float> llUbTensor;
    AscendC::LocalTensor<float> glUbTensor;
    AscendC::LocalTensor<float> tvUbTensor;
    AscendC::LocalTensor<float> goUbTensor32;
    AscendC::LocalTensor<float> hmUbTensor;
    AscendC::LocalTensor<float> gmUbTensor[2];
    AscendC::LocalTensor<ElementInput> oTmpUbTensor[OTMP_STAGES];
};

} // namespace Catlass::Epilogue::Block

#endif // CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_ASCEND950_MLA_RESCALE_O_HPP
