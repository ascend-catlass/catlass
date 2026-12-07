/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_HSTU_BACKWARD_SCORE_HPP
#define CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_HSTU_BACKWARD_SCORE_HPP

#if !defined(CATLASS_ARCH) || (CATLASS_ARCH == 3510)

#include <type_traits>

#include "catlass/catlass.hpp"
#include "catlass/epilogue/block/block_epilogue_hstu_backward_mask.hpp"

#if defined(__CCE__)
#include "catlass/epilogue/tile/tile_copy.hpp"
#include "catlass/layout/layout.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"
#endif

namespace Catlass::Epilogue::Block {

CATLASS_HOST_DEVICE
constexpr uint32_t HstuBackwardScoreAlignUp(uint32_t value, uint32_t alignment)
{
    return (value + alignment - 1) / alignment * alignment;
}

struct HstuBackwardRabCopyLayout {
    uint32_t blockBytes;
    uint64_t gmGapBytes;
    uint32_t ubGapBlocks;

    CATLASS_HOST_DEVICE
    static constexpr HstuBackwardRabCopyLayout Make(uint32_t n, uint32_t nk, uint32_t maxK)
    {
        return {n * 2, static_cast<uint64_t>(maxK - n) * 2, (nk * 2 - HstuBackwardScoreAlignUp(n * 2, 32)) / 32};
    }
};

template <class Element_, uint32_t Ma_, uint32_t Nk_>
struct HstuBackwardScoreArenaLayout {
    using Element = Element_;

    static_assert(sizeof(Element) == 2);

    static constexpr uint32_t ALIGNMENT = 512;
    static constexpr uint32_t TILE_ELEMENTS = Ma_ * Nk_;
    static constexpr uint32_t SCORE_BYTES = TILE_ELEMENTS * sizeof(float);
    static constexpr uint32_t GV_BYTES = TILE_ELEMENTS * sizeof(float);
    static constexpr uint32_t ACTIVATION_BYTES = TILE_ELEMENTS * sizeof(Element);
    static constexpr uint32_t DP_BYTES = TILE_ELEMENTS * sizeof(Element);
    static constexpr uint32_t SCORE_OFFSET = 0;
    static constexpr uint32_t GV_OFFSET = HstuBackwardScoreAlignUp(SCORE_OFFSET + SCORE_BYTES, ALIGNMENT);
    static constexpr uint32_t ACTIVATION_OFFSET = HstuBackwardScoreAlignUp(GV_OFFSET + GV_BYTES, ALIGNMENT);
    static constexpr uint32_t DP_OFFSET = HstuBackwardScoreAlignUp(ACTIVATION_OFFSET + ACTIVATION_BYTES, ALIGNMENT);
    static constexpr uint32_t ARENA_BYTES = HstuBackwardScoreAlignUp(DP_OFFSET + DP_BYTES, ALIGNMENT);
};

template <class DispatchPolicy_, class Element_, uint32_t Ma_, uint32_t Nk_>
class BlockEpilogueHstuBackwardScore {
public:
    using DispatchPolicy = DispatchPolicy_;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using ArenaLayout = HstuBackwardScoreArenaLayout<Element_, Ma_, Nk_>;
    using Element = Element_;

    static constexpr uint32_t SCORE_ARENA_COUNT = DispatchPolicy::SCORE_ARENA_COUNT;
    static constexpr uint32_t SCORE_TILE_M = Ma_ * 2;
    static constexpr uint32_t SCORE_TILE_N = Nk_;

    static_assert(SCORE_ARENA_COUNT == 2);
    static_assert(ArenaLayout::ARENA_BYTES * SCORE_ARENA_COUNT <= ArchTag::UB_SIZE);
    static constexpr uint32_t RAB_INPUT_OFFSET = ArenaLayout::ARENA_BYTES * SCORE_ARENA_COUNT;
    static constexpr uint32_t RAB_INPUT_BYTES = ArenaLayout::ACTIVATION_BYTES;
    static constexpr uint32_t DRAB_SCRATCH_OFFSET = RAB_INPUT_OFFSET + 2 * RAB_INPUT_BYTES;
    static constexpr uint32_t DRAB_SCRATCH_EVENT = 4;
    static_assert(DRAB_SCRATCH_OFFSET + RAB_INPUT_BYTES <= ArchTag::UB_SIZE);

    CATLASS_HOST_DEVICE
    static constexpr uint32_t LocalRowBegin(uint32_t mEffective, uint32_t subBlock)
    {
        uint32_t rowCapacity = Nk_ == 64 ? Ma_ : (mEffective + 1) / 2;
        return subBlock * rowCapacity;
    }

    CATLASS_HOST_DEVICE
    static constexpr uint32_t LocalRowCount(uint32_t mEffective, uint32_t subBlock)
    {
        uint32_t begin = LocalRowBegin(mEffective, subBlock);
        uint32_t capacity = LocalRowBegin(mEffective, 1);
        uint32_t remaining = mEffective > begin ? mEffective - begin : 0;
        return remaining < capacity ? remaining : capacity;
    }

#if defined(__CCE__)
    static constexpr AscendC::RoundMode FP32_TO_ELEMENT_ROUND_MODE =
        std::is_same_v<Element_, bfloat16_t> ? AscendC::RoundMode::CAST_RINT : AscendC::RoundMode::CAST_NONE;
#endif

    template <class Resource>
#if defined(__CCE__)
    CATLASS_DEVICE
#endif
        explicit BlockEpilogueHstuBackwardScore(Resource& resource)
    {
        for (uint32_t arenaStage = 0; arenaStage < SCORE_ARENA_COUNT; ++arenaStage) {
            uint32_t arenaOffset = arenaStage * ArenaLayout::ARENA_BYTES;
            score_[arenaStage] =
                resource.ubBuf.template GetBufferByByte<float>(arenaOffset + ArenaLayout::SCORE_OFFSET);
            gv_[arenaStage] = resource.ubBuf.template GetBufferByByte<float>(arenaOffset + ArenaLayout::GV_OFFSET);
            activation_[arenaStage] =
                resource.ubBuf.template GetBufferByByte<Element_>(arenaOffset + ArenaLayout::ACTIVATION_OFFSET);
            dp_[arenaStage] = resource.ubBuf.template GetBufferByByte<Element_>(arenaOffset + ArenaLayout::DP_OFFSET);
            rabInput_[arenaStage] =
                resource.ubBuf.template GetBufferByByte<Element_>(RAB_INPUT_OFFSET + arenaStage * RAB_INPUT_BYTES);
        }
        drabScratch_ = resource.ubBuf.template GetBufferByByte<Element_>(DRAB_SCRATCH_OFFSET);
    }

#if defined(__CCE__)
    template <bool NzInput = false>
    CATLASS_DEVICE auto GetScoreMmadTensor(uint32_t arenaStage, uint32_t mEffective, uint32_t nEffective)
    {
        return MakeMmadTensor<NzInput>(score_[arenaStage], mEffective, nEffective);
    }

    template <bool NzInput = false>
    CATLASS_DEVICE auto GetGvMmadTensor(uint32_t arenaStage, uint32_t mEffective, uint32_t nEffective)
    {
        return MakeMmadTensor<NzInput>(gv_[arenaStage], mEffective, nEffective);
    }

    template <bool HasRab, bool FullTile = false, bool NzInput = false, bool ApplyCausalMask = false>
    __simd_vf__ static void ComputeScoreVf(
        __ubuf__ Element_* activation, __ubuf__ Element_* dp, __ubuf__ float* score, __ubuf__ float* gv,
        __ubuf__ Element_* rab, uint32_t localRows, uint32_t nEffective, float alpha, float siluScale,
        int32_t firstValidWidth = 0, __ubuf__ Element_* drab = nullptr)
    {
        using namespace AscendC::MicroAPI;

        const float alphaSiluScale = alpha * siluScale;

        static constexpr CastTrait castB16ToB32Zero = {
            RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
        static constexpr CastTrait castB16ToB32One = {
            RegLayout::ONE, SatMode::UNKNOWN, MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
        static constexpr CastTrait castTrait = {
            RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, FP32_TO_ELEMENT_ROUND_MODE};
        static constexpr uint16_t VL_SIZE = AscendC::GetVecLen() / sizeof(float);
        static_assert(!FullTile || (Ma_ == 64 && (Nk_ == 64 || Nk_ == 128)));
        static_assert(!NzInput || (FullTile && !HasRab && !ApplyCausalMask));
        uint16_t loops = NzInput ? Ma_ * Nk_ / VL_SIZE : (FullTile ? Ma_ : AscendC::CeilDivision(nEffective, VL_SIZE));

        RegTensor<float> scoreReg;
        RegTensor<float> gvReg;
        RegTensor<Element_> rabElementReg;
        RegTensor<float> rabRegZero;
        RegTensor<float> rabReg;
        RegTensor<float> rabRegOne;
        RegTensor<float> xReg;
        RegTensor<float> sigmoidReg;
        RegTensor<float> workReg;
        RegTensor<float> oneReg;
        RegTensor<float> zeroReg;
        RegTensor<Element_> outputReg;
        RegTensor<uint16_t> packedOutputReg;
        Duplicate(oneReg, 1.0f);
        Duplicate(zeroReg, 0.0f);
        MaskReg maskB16 = CreateMask<Element_, MaskPattern::ALL>();
        MaskReg rabMaskB16 = CreateMask<Element_, MaskPattern::ALL>();

        MaskReg mask;
        MaskReg validMask;
        if constexpr (FullTile) {
            mask = CreateMask<float, MaskPattern::ALL>();
            maskB16 = CreateMask<Element_, MaskPattern::VL64>();
        }
        // NZ input already matches the activation/dP order, so each vector can be stored contiguously.
        for (uint32_t row = 0; row < (NzInput ? 1 : (FullTile ? Nk_ / VL_SIZE : localRows)); ++row) {
            uint32_t nzRowOffset = FullTile ? row * Ma_ * VL_SIZE : 0;
            __ubuf__ uint16_t* activationRow = (__ubuf__ uint16_t*)activation + nzRowOffset;
            __ubuf__ uint16_t* dpRow = (__ubuf__ uint16_t*)dp + nzRowOffset;
            uint32_t remElements = nEffective;
            int32_t rowValidBase = firstValidWidth + static_cast<int32_t>(row);
            uint32_t remValid = rowValidBase > 0 ? (static_cast<uint32_t>(rowValidBase) < nEffective ?
                                                        static_cast<uint32_t>(rowValidBase) :
                                                        nEffective) :
                                                   0;
            for (uint16_t loop = 0; loop < loops; ++loop) {
                uint32_t offset =
                    NzInput ? loop * VL_SIZE :
                              (FullTile ? loop * SCORE_TILE_N + row * VL_SIZE : row * SCORE_TILE_N + loop * VL_SIZE);
                if constexpr (!FullTile) {
                    mask = UpdateMask<float>(remElements);
                }
                if constexpr (ApplyCausalMask) {
                    if constexpr (FullTile) {
                        int32_t validNum =
                            firstValidWidth + static_cast<int32_t>(loop) - static_cast<int32_t>(row * VL_SIZE);
                        uint32_t clampedValidNum = validNum > 0 ? (static_cast<uint32_t>(validNum) < VL_SIZE ?
                                                                       static_cast<uint32_t>(validNum) :
                                                                       VL_SIZE) :
                                                                  0;
                        validMask = UpdateMask<float>(clampedValidNum);
                    } else {
                        validMask = UpdateMask<float>(remValid);
                    }
                }

                LoadAlign(scoreReg, score + offset);
                if constexpr (HasRab) {
                    LoadAlign(rabElementReg, rab + offset);
                    Cast<float, Element_, castB16ToB32Zero>(rabRegZero, rabElementReg, mask);
                    Cast<float, Element_, castB16ToB32One>(rabRegOne, rabElementReg, rabMaskB16);
                    Interleave(rabReg, rabRegOne, rabRegZero, rabRegOne);
                    Add(xReg, scoreReg, rabReg, mask);
                    Muls(xReg, xReg, alpha, mask);
                } else {
                    Muls(xReg, scoreReg, alpha, mask);
                }
                ExpSub(sigmoidReg, zeroReg, xReg, mask);
                Adds(sigmoidReg, sigmoidReg, 1.0f, mask);
                Div(sigmoidReg, oneReg, sigmoidReg, mask);

                Mul(workReg, xReg, sigmoidReg, mask);
                Muls(xReg, workReg, siluScale, mask);
                if constexpr (ApplyCausalMask) {
                    Select(xReg, xReg, zeroReg, validMask);
                }
                Cast<Element_, float, castTrait>(outputReg, xReg, mask);
                if constexpr (FullTile && !NzInput) {
                    // Pack 64 half elements into four C0 blocks, laid out as [N/16, M, 16].
                    Pack(packedOutputReg, (RegTensor<uint32_t>&)outputReg);
                    StoreAlign<uint16_t, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                        activationRow, packedOutputReg, Ma_, 1, maskB16);
                } else {
                    StoreAlign<Element_, StoreDist::DIST_PACK_B32>(activation + offset, outputReg, mask);
                }

                // Reuse x * sigmoid(x) from activation for the SiLU derivative.
                Sub(xReg, oneReg, sigmoidReg, mask);
                MulAddDst(sigmoidReg, workReg, xReg, mask);
                Muls(workReg, sigmoidReg, alphaSiluScale, mask);
                LoadAlign(gvReg, gv + offset);
                Mul(workReg, gvReg, workReg, mask);
                if constexpr (ApplyCausalMask) {
                    Select(workReg, workReg, zeroReg, validMask);
                }
                Cast<Element_, float, castTrait>(outputReg, workReg, mask);
                if constexpr (HasRab && FullTile) {
                    StoreAlign<Element_, StoreDist::DIST_PACK_B32>(drab + offset, outputReg, mask);
                }
                if constexpr (FullTile && !NzInput) {
                    // Pack 64 half elements into four C0 blocks, laid out as [N/16, M, 16].
                    Pack(packedOutputReg, (RegTensor<uint32_t>&)outputReg);
                    StoreAlign<uint16_t, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                        dpRow, packedOutputReg, Ma_, 1, maskB16);
                } else {
                    StoreAlign<Element_, StoreDist::DIST_PACK_B32>(dp + offset, outputReg, mask);
                }
            }
        }
    }

    template <bool NzInput = false>
    CATLASS_DEVICE void ComputeNoRab(
        uint32_t arenaStage, uint32_t mEffective, uint32_t nEffective, float alpha, float siluScale)
    {
        uint32_t localRows = LocalRowCount(mEffective, AscendC::GetSubBlockIdx());
        if constexpr (Ma_ == 64 && (Nk_ == 64 || Nk_ == 128)) {
            if (IsFullTile(mEffective, nEffective)) {
                InvokeComputeVf<false, true, NzInput>(arenaStage, 0, localRows, nEffective, alpha, siluScale);
                return;
            }
        }
        InvokeComputeVf<false>(arenaStage, 0, localRows, nEffective, alpha, siluScale);
    }

    // Local event IDs 2/3 do not overlap the finalize phase's 0/1.
    CATLASS_DEVICE void InitRabPipeline()
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(DRAB_SCRATCH_EVENT);
        for (uint32_t stage = 0; stage < 2; ++stage) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(stage + 2);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(stage + 2);
        }
    }

    CATLASS_DEVICE void DrainRabPipeline()
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(DRAB_SCRATCH_EVENT);
        for (uint32_t stage = 0; stage < 2; ++stage) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(stage + 2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(stage + 2);
        }
    }

    CATLASS_DEVICE void AcquireDrabOutput(uint32_t arenaStage)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(arenaStage + 2);
    }

    CATLASS_DEVICE void ReleaseDrabOutput(uint32_t arenaStage)
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(arenaStage + 2);
    }

    template <class TensorRab>
    CATLASS_DEVICE void PrefetchRab(
        TensorRab& tensorRab, uint32_t inputStage, uint32_t qBegin, uint32_t kBegin, uint32_t mEffective,
        uint32_t nEffective, uint32_t maxSeqLenK)
    {
        uint32_t subBlock = AscendC::GetSubBlockIdx();
        uint32_t rowBegin = LocalRowBegin(mEffective, subBlock);
        uint32_t localRows = LocalRowCount(mEffective, subBlock);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(inputStage + 2);
        if (localRows != 0) {
            int64_t rabOffset = static_cast<int64_t>(qBegin + rowBegin) * maxSeqLenK + kBegin;
            auto copy = HstuBackwardRabCopyLayout::Make(nEffective, SCORE_TILE_N, maxSeqLenK);
            AscendC::DataCopyExtParams params{
                static_cast<uint16_t>(localRows), copy.blockBytes, static_cast<int64_t>(copy.gmGapBytes),
                static_cast<int64_t>(copy.ubGapBlocks), 0};
            AscendC::DataCopyPadExtParams<Element_> padParams{false, 0, 0, 0};
            AscendC::DataCopyPad(rabInput_[inputStage], tensorRab.data()[rabOffset], params, padParams);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(inputStage + 2);
    }

    CATLASS_DEVICE void ComputeRab(
        uint32_t arenaStage, uint32_t inputStage, uint32_t mEffective, uint32_t nEffective, float alpha,
        float siluScale)
    {
        uint32_t localRows = LocalRowCount(mEffective, AscendC::GetSubBlockIdx());
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(inputStage + 2);
        if (localRows != 0) {
            if (IsFullTile(mEffective, nEffective)) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(DRAB_SCRATCH_EVENT);
                InvokeComputeVf<true, true>(arenaStage, inputStage, localRows, nEffective, alpha, siluScale);
            } else {
                InvokeComputeVf<true>(arenaStage, inputStage, localRows, nEffective, alpha, siluScale);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(inputStage + 2);
    }

    CATLASS_DEVICE void ComputeNoRabCausal(
        uint32_t arenaStage, uint32_t qBegin, uint32_t kBegin, uint32_t mEffective, uint32_t nEffective,
        uint32_t queryLength, uint32_t keyLength, float alpha, float siluScale)
    {
        uint32_t subBlock = AscendC::GetSubBlockIdx();
        uint32_t rowBegin = LocalRowBegin(mEffective, subBlock);
        uint32_t localRows = LocalRowCount(mEffective, subBlock);
        if (localRows == 0) {
            return;
        }

        int32_t firstValidWidth = CalcFirstValidWidth(queryLength, keyLength, qBegin + rowBegin, kBegin);
        if constexpr (Ma_ == 64 && (Nk_ == 64 || Nk_ == 128)) {
            if (IsFullTile(mEffective, nEffective)) {
                InvokeComputeVf<false, true, false, true>(
                    arenaStage, 0, localRows, nEffective, alpha, siluScale, firstValidWidth);
                return;
            }
        }
        InvokeComputeVf<false, false, false, true>(
            arenaStage, 0, localRows, nEffective, alpha, siluScale, firstValidWidth);
    }

    CATLASS_DEVICE void ComputeRabCausal(
        uint32_t arenaStage, uint32_t inputStage, uint32_t qBegin, uint32_t kBegin, uint32_t mEffective,
        uint32_t nEffective, uint32_t queryLength, uint32_t keyLength, float alpha, float siluScale)
    {
        uint32_t subBlock = AscendC::GetSubBlockIdx();
        uint32_t rowBegin = LocalRowBegin(mEffective, subBlock);
        uint32_t localRows = LocalRowCount(mEffective, subBlock);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(inputStage + 2);
        if (localRows != 0) {
            int32_t firstValidWidth = CalcFirstValidWidth(queryLength, keyLength, qBegin + rowBegin, kBegin);
            if (IsFullTile(mEffective, nEffective)) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(DRAB_SCRATCH_EVENT);
                InvokeComputeVf<true, true, false, true>(
                    arenaStage, inputStage, localRows, nEffective, alpha, siluScale, firstValidWidth);
            } else {
                InvokeComputeVf<true, false, false, true>(
                    arenaStage, inputStage, localRows, nEffective, alpha, siluScale, firstValidWidth);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(inputStage + 2);
    }

    template <class TensorDRab>
    CATLASS_DEVICE void StoreDrabToGm(
        TensorDRab& tensorDRab, uint32_t arenaStage, uint32_t qBegin, uint32_t kBegin, uint32_t mEffective,
        uint32_t nEffective, uint32_t maxSeqLenK)
    {
        uint32_t subBlock = AscendC::GetSubBlockIdx();
        uint32_t rowBegin = LocalRowBegin(mEffective, subBlock);
        uint32_t localRows = LocalRowCount(mEffective, subBlock);
        if (localRows == 0) {
            return;
        }
        int64_t rabOffset = static_cast<int64_t>(qBegin + rowBegin) * maxSeqLenK + kBegin;
        auto copy = HstuBackwardRabCopyLayout::Make(nEffective, SCORE_TILE_N, maxSeqLenK);
        AscendC::DataCopyExtParams params{
            static_cast<uint16_t>(localRows), copy.blockBytes, static_cast<int64_t>(copy.ubGapBlocks),
            static_cast<int64_t>(copy.gmGapBytes), 0};
        if (IsFullTile(mEffective, nEffective)) {
            AscendC::DataCopyPad(tensorDRab.data()[rabOffset], drabScratch_, params);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(DRAB_SCRATCH_EVENT);
        } else {
            AscendC::DataCopyPad(tensorDRab.data()[rabOffset], dp_[arenaStage], params);
        }
    }

    template <class L1StorageLayout, class Resource>
    CATLASS_DEVICE void StoreActivationAndDpToL1(
        Resource& resource, uint32_t arenaStage, uint32_t mEffective, uint32_t nEffective, uint32_t l1Stage)
    {
        static_assert(
            L1StorageLayout::ACTIVATION_OFFSET + L1StorageLayout::SCORE_STAGE_STRIDE +
                SCORE_TILE_M * SCORE_TILE_N * sizeof(Element_) <=
            ArchTag::L1_SIZE);
        static_assert(
            L1StorageLayout::DP_OFFSET + L1StorageLayout::SCORE_STAGE_STRIDE +
                SCORE_TILE_M * SCORE_TILE_N * sizeof(Element_) <=
            ArchTag::L1_SIZE);

        uint32_t subBlock = AscendC::GetSubBlockIdx();
        uint32_t rowBegin = LocalRowBegin(mEffective, subBlock);
        uint32_t localRows = LocalRowCount(mEffective, subBlock);
        if (localRows == 0) {
            return;
        }

        auto l1Layout = tla::MakeLayout<Element_, layout::zN>(SCORE_TILE_M, SCORE_TILE_N);
        auto activationL1 = resource.l1Buf.template GetBufferByByte<Element_>(
            L1StorageLayout::ACTIVATION_OFFSET + l1Stage * L1StorageLayout::SCORE_STAGE_STRIDE);
        auto dpL1 = resource.l1Buf.template GetBufferByByte<Element_>(
            L1StorageLayout::DP_OFFSET + l1Stage * L1StorageLayout::SCORE_STAGE_STRIDE);
        auto activationL1Tensor = tla::MakeTensor(activationL1, l1Layout, Arch::PositionL1{});
        auto dpL1Tensor = tla::MakeTensor(dpL1, l1Layout, Arch::PositionL1{});
        auto activationL1Tile =
            GetTile(activationL1Tensor, tla::MakeCoord(rowBegin, 0), tla::MakeShape(localRows, nEffective));
        auto dpL1Tile = GetTile(dpL1Tensor, tla::MakeCoord(rowBegin, 0), tla::MakeShape(localRows, nEffective));

        if constexpr (Ma_ == 64 && (Nk_ == 64 || Nk_ == 128)) {
            if (IsFullTile(mEffective, nEffective)) {
                auto nzLayout = tla::MakeLayout(
                    tla::MakeShape(tla::MakeShape(Ma_, tla::Int<1>{}), tla::MakeShape(tla::Int<16>{}, Nk_ / 16)),
                    tla::MakeStride(
                        tla::MakeStride(tla::Int<16>{}, Ma_ * 16), tla::MakeStride(tla::Int<1>{}, Ma_ * 16)));
                auto activationNz = tla::MakeTensor(activation_[arenaStage], nzLayout, Arch::PositionUB{});
                auto dpNz = tla::MakeTensor(dp_[arenaStage], nzLayout, Arch::PositionUB{});
                Epilogue::Tile::CopyUb2L1Tla<ArchTag, decltype(activationNz), decltype(activationL1Tile)>{}(
                    activationL1Tile, activationNz);
                Epilogue::Tile::CopyUb2L1Tla<ArchTag, decltype(dpNz), decltype(dpL1Tile)>{}(dpL1Tile, dpNz);
                return;
            }
        }

        auto ubLayout = tla::MakeLayout(
            tla::MakeShape(localRows, nEffective), tla::MakeStride(SCORE_TILE_N, tla::Int<1>{}),
            tla::MakeShape(localRows, nEffective));
        auto activationUbTensor = tla::MakeTensor(activation_[arenaStage], ubLayout, Arch::PositionUB{});
        auto dpUbTensor = tla::MakeTensor(dp_[arenaStage], ubLayout, Arch::PositionUB{});
        using CopyActivation =
            Epilogue::Tile::CopyUb2L1Tla<ArchTag, decltype(activationUbTensor), decltype(activationL1Tile)>;
        using CopyDp = Epilogue::Tile::CopyUb2L1Tla<ArchTag, decltype(dpUbTensor), decltype(dpL1Tile)>;
        CopyActivation{}(activationL1Tile, activationUbTensor);
        CopyDp{}(dpL1Tile, dpUbTensor);
    }
#endif

private:
    CATLASS_HOST_DEVICE
    static constexpr bool IsFullTile(uint32_t mEffective, uint32_t nEffective)
    {
        return mEffective == SCORE_TILE_M && nEffective == SCORE_TILE_N;
    }

    CATLASS_HOST_DEVICE
    static constexpr int32_t CalcFirstValidWidth(
        uint32_t queryLength, uint32_t keyLength, uint32_t qRowBegin, uint32_t kBegin)
    {
        return static_cast<int32_t>(keyLength) - static_cast<int32_t>(queryLength) + static_cast<int32_t>(qRowBegin) -
               static_cast<int32_t>(kBegin) + 1;
    }

#if defined(__CCE__)
    template <bool NzInput>
    CATLASS_DEVICE auto MakeMmadTensor(AscendC::LocalTensor<float>& tensor, uint32_t mEffective, uint32_t nEffective)
    {
        if constexpr (NzInput) {
            auto layout = tla::MakeLayoutL0C(mEffective, nEffective);
            return tla::MakeTensor(tensor, layout, Arch::PositionUB{});
        } else {
            auto layout = tla::MakeLayout(
                tla::MakeShape(mEffective, nEffective), tla::MakeStride(SCORE_TILE_N, tla::Int<1>{}),
                tla::MakeShape(mEffective, nEffective));
            return tla::MakeTensor(tensor, layout, Arch::PositionUB{});
        }
    }

    template <bool HasRab, bool FullTile = false, bool NzInput = false, bool ApplyCausalMask = false>
    CATLASS_DEVICE void InvokeComputeVf(
        uint32_t arenaStage, uint32_t inputStage, uint32_t localRows, uint32_t nEffective, float alpha, float siluScale,
        int32_t firstValidWidth = 0)
    {
        auto activation = (__ubuf__ Element_*)activation_[arenaStage].GetPhyAddr();
        auto rab = activation;
        __ubuf__ Element_* drab = nullptr;
        if constexpr (HasRab) {
            rab = (__ubuf__ Element_*)rabInput_[inputStage].GetPhyAddr();
            if constexpr (FullTile) {
                drab = (__ubuf__ Element_*)drabScratch_.GetPhyAddr();
            }
        }
        ComputeScoreVf<HasRab, FullTile, NzInput, ApplyCausalMask>(
            activation, (__ubuf__ Element_*)dp_[arenaStage].GetPhyAddr(),
            (__ubuf__ float*)score_[arenaStage].GetPhyAddr(), (__ubuf__ float*)gv_[arenaStage].GetPhyAddr(), rab,
            localRows, nEffective, alpha, siluScale, firstValidWidth, drab);
    }

    AscendC::LocalTensor<float> score_[SCORE_ARENA_COUNT];
    AscendC::LocalTensor<float> gv_[SCORE_ARENA_COUNT];
    AscendC::LocalTensor<Element_> activation_[SCORE_ARENA_COUNT];
    AscendC::LocalTensor<Element_> dp_[SCORE_ARENA_COUNT];
    AscendC::LocalTensor<Element_> rabInput_[2];
    // One row-major output preserves wide GM DMA without exceeding the 248 KiB UB budget.
    AscendC::LocalTensor<Element_> drabScratch_;
#else
    float* score_[SCORE_ARENA_COUNT];
    float* gv_[SCORE_ARENA_COUNT];
    Element_* activation_[SCORE_ARENA_COUNT];
    Element_* dp_[SCORE_ARENA_COUNT];
    Element_* rabInput_[2];
    Element_* drabScratch_;
#endif
};

} // namespace Catlass::Epilogue::Block

#endif // !defined(CATLASS_ARCH) || (CATLASS_ARCH == 3510)

#endif // CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_HSTU_BACKWARD_SCORE_HPP
