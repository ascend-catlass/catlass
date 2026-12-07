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

#ifndef CATLASS_GEMM_KERNEL_HSTU_BACKWARD_HPP
#define CATLASS_GEMM_KERNEL_HSTU_BACKWARD_HPP

#if !defined(CATLASS_ARCH) || (CATLASS_ARCH == 3510)

// Host compilation exposes only POD types and tiling metadata.
// Device implementations are guarded by __CCE__.
#include <type_traits>

#include "catlass/catlass.hpp"
#include "catlass/epilogue/block/block_epilogue_hstu_backward_mask.hpp"

#if defined(__CCE__)
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/block/block_mmad_hstu_backward.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/layout/layout.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"
#endif

namespace Catlass::Gemm::Kernel {

#if defined(__CCE__)
using HstuBackwardGmAddress = GM_ADDR;
#else
using HstuBackwardGmAddress = uint8_t*;
#endif

struct HstuBackwardTiling {
    uint32_t batch;
    uint32_t heads;
    uint32_t totalQTokens;
    uint32_t totalKTokens;
    uint32_t headDimQk;
    uint32_t headDimV;
    uint32_t maxSeqLenQ;
    uint32_t maxSeqLenK;
    uint32_t mq;
    uint32_t nk;
    uint32_t totalKBlocks;
    uint32_t totalQBlocks;
    uint64_t totalWork;
    uint32_t activeCoreCount;
    uint32_t hasRab;
    uint32_t maskPolicy;
    float alpha;
    float siluScale;
};

struct HstuBackwardParams : HstuBackwardTiling {
    CATLASS_HOST_DEVICE
    constexpr HstuBackwardParams() : HstuBackwardTiling{}
    {}

    static constexpr uint32_t NO_MASK_POLICY = 1;
    static constexpr uint32_t CAUSAL_POLICY = 2;

    HstuBackwardGmAddress grad = nullptr;
    HstuBackwardGmAddress q = nullptr;
    HstuBackwardGmAddress k = nullptr;
    HstuBackwardGmAddress v = nullptr;
    HstuBackwardGmAddress seqOffsetsQ = nullptr;
    HstuBackwardGmAddress seqOffsetsK = nullptr;
    HstuBackwardGmAddress dqAccum = nullptr;
    HstuBackwardGmAddress qGrad = nullptr;
    HstuBackwardGmAddress kGrad = nullptr;
    HstuBackwardGmAddress vGrad = nullptr;
    HstuBackwardGmAddress rab = nullptr;
    HstuBackwardGmAddress dRab = nullptr;
};

CATLASS_HOST_DEVICE
constexpr bool CanUseHstuBackwardNzScore(
    HstuBackwardParams const& params, uint32_t mEffective, uint32_t nEffective, uint32_t qBegin, uint32_t kBegin,
    uint32_t queryLength, uint32_t keyLength)
{
    if (!((params.headDimQk > 0 && params.headDimQk <= 128 && params.headDimQk % 16 == 0) &&
          (params.headDimV > 0 && params.headDimV <= 128 && params.headDimV % 16 == 0) && params.mq == 128 &&
          params.nk == 128 && !params.hasRab && mEffective == 128 && nEffective == 128)) {
        return false;
    }
    // AIC and both AIVs must choose the layout from the same complete tile.
    return params.maskPolicy == HstuBackwardParams::NO_MASK_POLICY ||
           (params.maskPolicy == HstuBackwardParams::CAUSAL_POLICY &&
            Catlass::Epilogue::Block::BottomRightCausalMask::Classify(
                static_cast<int32_t>(qBegin), static_cast<int32_t>(kBegin), static_cast<int32_t>(mEffective),
                static_cast<int32_t>(nEffective), static_cast<int32_t>(queryLength),
                static_cast<int32_t>(keyLength)) == Catlass::Epilogue::Block::HstuBackwardMaskCoverage::AllValid);
}

struct HstuBackwardTileRange {
    uint32_t offset = 0;
    uint32_t count = 0;

    CATLASS_HOST_DEVICE
    static HstuBackwardTileRange Split(uint32_t total, uint32_t workerId, uint32_t workerCount)
    {
        uint32_t base = total / workerCount;
        uint32_t extra = total % workerCount;
        return {workerId * base + (workerId < extra ? workerId : extra), base + (workerId < extra)};
    }
};
#if defined(__CCE__)
class HstuBackwardKBlockScheduler {
public:
    CATLASS_DEVICE
    explicit HstuBackwardKBlockScheduler(HstuBackwardParams const& params) : params_(params)
    {
        seqQ_.SetGlobalBuffer((__gm__ int32_t*)params.seqOffsetsQ);
        seqK_.SetGlobalBuffer((__gm__ int32_t*)params.seqOffsetsK);
        RefreshBatch(0);
        // The two AIVs in MIX_AIC_1_2 share their AIC's scheduler range.
        uint32_t coreId = AscendC::GetBlockIdx();
        if ASCEND_IS_AIV {
            coreId >>= 1;
        }
        if (params.batch == 1) {
            auto range = HstuBackwardTileRange::Split(params.totalKBlocks, coreId, params.activeCoreCount);
            workCount_ = range.count;
            uint32_t start = range.offset;
            head_ = start / kTiles_;
            kTile_ = start % kTiles_;
        } else {
            PersistentSplit(coreId);
        }
    }

    CATLASS_DEVICE bool IsValid() const
    {
        return visited_ < workCount_;
    }
    CATLASS_DEVICE uint32_t GetBatch() const
    {
        return batch_;
    }
    CATLASS_DEVICE uint32_t GetHead() const
    {
        return head_;
    }
    CATLASS_DEVICE uint32_t GetKTile() const
    {
        return kTile_;
    }
    CATLASS_DEVICE uint32_t GetQOffset() const
    {
        return qOffset_;
    }
    CATLASS_DEVICE uint32_t GetKOffset() const
    {
        return kOffset_;
    }
    CATLASS_DEVICE uint32_t GetLq() const
    {
        return lq_;
    }
    CATLASS_DEVICE uint32_t GetLk() const
    {
        return lk_;
    }
    CATLASS_DEVICE uint32_t GetQTiles() const
    {
        return qTiles_;
    }
    // Reverse Q traversal on odd K tiles to reuse Q and grad at the tile boundary.
    CATLASS_DEVICE bool ReverseQ() const
    {
        return (kTile_ & 1U) != 0;
    }
    CATLASS_DEVICE uint32_t GetQTile(uint32_t step, uint32_t first, uint32_t last) const
    {
        return ReverseQ() ? last - step : first + step;
    }

    CATLASS_DEVICE HstuBackwardKBlockScheduler& operator++()
    {
        ++visited_;
        if (IsValid()) {
            uint32_t steps = pairedWork_ && (visited_ & 1U) == 0 ? 3 : 1;
            for (uint32_t step = 0; step < steps; ++step) {
                Advance(batch_, head_, kTile_);
            }
        }
        return *this;
    }

private:
    CATLASS_DEVICE
    void RefreshBatch(uint32_t batch)
    {
        qOffset_ = static_cast<uint32_t>(seqQ_.GetValue(batch));
        lq_ = static_cast<uint32_t>(seqQ_.GetValue(batch + 1)) - qOffset_;
        kOffset_ = static_cast<uint32_t>(seqK_.GetValue(batch));
        lk_ = static_cast<uint32_t>(seqK_.GetValue(batch + 1)) - kOffset_;
        qTiles_ = (lq_ + params_.mq - 1) / params_.mq;
        kTiles_ = (lk_ + params_.nk - 1) / params_.nk;
    }
    CATLASS_DEVICE
    void Advance(uint32_t& batch, uint32_t& head, uint32_t& kTile)
    {
        ++kTile;
        if (kTile < kTiles_) {
            return;
        }
        kTile = 0;
        ++head;
        if (head < params_.heads) {
            return;
        }
        head = 0;
        ++batch;
        if (batch < params_.batch) {
            RefreshBatch(batch);
        }
    }
    CATLASS_DEVICE
    uint32_t WorkWeight(uint32_t kTile)
    {
        uint32_t kBegin = kTile * params_.nk;
        if (params_.maskPolicy == HstuBackwardParams::NO_MASK_POLICY) {
            return qTiles_;
        }
        return qTiles_ -
               Catlass::Epilogue::Block::BottomRightCausalMask::FirstValidQueryTile(kBegin, lq_, lk_, params_.mq);
    }
    CATLASS_DEVICE
    void PersistentSplit(uint32_t coreId)
    {
        if (params_.maskPolicy == HstuBackwardParams::NO_MASK_POLICY) {
            uint32_t maxQTiles = 1 + (params_.maxSeqLenQ - 1) / params_.mq;
            uint32_t maxKTiles = 1 + (params_.maxSeqLenK - 1) / params_.nk;
            uint64_t batchHeads = static_cast<uint64_t>(params_.batch) * params_.heads;
            // Actual tile counts cannot exceed these maxima. Equality proves uniform counts.
            if (params_.totalQBlocks == batchHeads * maxQTiles && params_.totalKBlocks == batchHeads * maxKTiles) {
                // Pair cores on nearby K tiles to share the dqAccum cache working set.
                // Each lane owns two consecutive works per four-work group, preserving Q reversal.
                pairedWork_ = params_.activeCoreCount >= 2 && (params_.activeCoreCount & 1U) == 0 &&
                              batchHeads >= params_.activeCoreCount && maxKTiles >= 4;
                uint32_t splitCount = pairedWork_ ? params_.activeCoreCount / 2 : params_.activeCoreCount;
                uint32_t splitId = pairedWork_ ? coreId / 2 : coreId;
                auto range = HstuBackwardTileRange::Split(params_.totalKBlocks, splitId, splitCount);
                workCount_ = range.count;
                uint32_t start = range.offset;
                if (pairedWork_) {
                    uint32_t lane = coreId & 1U;
                    uint32_t remainder = workCount_ % 4;
                    uint32_t tail = lane == 0 ? (remainder < 2 ? remainder : 2) : (remainder > 2 ? remainder - 2 : 0);
                    workCount_ = 2 * (workCount_ / 4) + tail;
                    start += 2 * lane;
                }
                uint32_t batchHead = start / maxKTiles;
                batch_ = batchHead / params_.heads;
                head_ = batchHead % params_.heads;
                kTile_ = start % maxKTiles;
                if (batch_ != 0) {
                    RefreshBatch(batch_);
                }
                return;
            }
        }
        uint64_t remainingWork = params_.totalWork;
        uint64_t assigned = 0;
        uint64_t target = (remainingWork + params_.activeCoreCount - 1) / params_.activeCoreCount;
        uint32_t currentCore = 0;
        uint32_t count = 0;
        uint32_t batch = 0;
        uint32_t head = 0;
        uint32_t kTile = 0;
        uint32_t startBatch = 0;
        uint32_t startHead = 0;
        uint32_t startKTile = 0;
        for (uint32_t workId = 0; workId < params_.totalKBlocks; ++workId) {
            uint32_t weight = WorkWeight(kTile);
            assigned += weight;
            remainingWork -= weight;
            ++count;
            uint32_t remainingBlocks = params_.totalKBlocks - workId - 1;
            uint32_t remainingCores = params_.activeCoreCount - currentCore - 1;
            // Reserve at least one K tile for every remaining core.
            bool close = remainingBlocks == remainingCores || (assigned >= target && remainingBlocks >= remainingCores);
            if (close && coreId == currentCore) {
                batch_ = startBatch;
                head_ = startHead;
                kTile_ = startKTile;
                if (startBatch != batch) {
                    RefreshBatch(startBatch);
                }
                workCount_ = count;
                return;
            }
            Advance(batch, head, kTile);
            if (!close) {
                continue;
            }
            ++currentCore;
            startBatch = batch;
            startHead = head;
            startKTile = kTile;
            count = 0;
            assigned = 0;
            target = (remainingWork + remainingCores - 1) / remainingCores;
        }
    }

    HstuBackwardParams const& params_;
    AscendC::GlobalTensor<int32_t> seqQ_;
    AscendC::GlobalTensor<int32_t> seqK_;
    bool pairedWork_ = false;
    uint32_t workCount_ = 0;
    uint32_t visited_ = 0;
    uint32_t batch_ = 0;
    uint32_t head_ = 0;
    uint32_t kTile_ = 0;
    uint32_t qOffset_ = 0;
    uint32_t kOffset_ = 0;
    uint32_t lq_ = 0;
    uint32_t lk_ = 0;
    uint32_t qTiles_ = 0;
    uint32_t kTiles_ = 0;
};

template <
    class BlockMmad_, class BlockScore_, class BlockFinalize_,
    class Resource_ = Arch::Resource<typename BlockMmad_::ArchTag>>
class HstuBackwardKernel {
public:
    using BlockMmad = BlockMmad_;
    using BlockScore = BlockScore_;
    using BlockFinalize = BlockFinalize_;
    using ArchTag = typename BlockMmad::ArchTag;
    using Resource = Resource_;
#if defined(__CCE__)
    using Element = typename BlockMmad::ElementA;
    using TileShape = typename BlockMmad::TileShape;
#endif

    static constexpr uint32_t MMAD_ROLE_COUNT = BlockMmad::MMAD_ROLE_COUNT;
    static constexpr uint32_t SCORE_ARENA_COUNT = BlockScore::SCORE_ARENA_COUNT;

    static_assert(std::is_same_v<ArchTag, typename BlockScore::ArchTag>);
    static_assert(std::is_same_v<ArchTag, typename BlockFinalize::ArchTag>);
    static_assert(MMAD_ROLE_COUNT == 5);
    static_assert(SCORE_ARENA_COUNT == 2);

    // Callers pass the beginning of a valid tile, so begin < length.
    CATLASS_HOST_DEVICE
    static constexpr uint32_t EffectiveExtent(uint32_t length, uint32_t begin, uint32_t tileSize)
    {
        return length - begin < tileSize ? length - begin : tileSize;
    }

    class Assembly {
    public:
#if defined(__CCE__)
        CATLASS_DEVICE
#endif
        Assembly() : resource_(), blockMmad_(resource_), blockScore_(resource_), blockFinalize_(resource_)
        {}

#if defined(__CCE__)
        CATLASS_DEVICE BlockMmad& Mmad()
        {
            return blockMmad_;
        }

        CATLASS_DEVICE BlockScore& Score()
        {
            return blockScore_;
        }

        CATLASS_DEVICE BlockFinalize& Finalize()
        {
            return blockFinalize_;
        }

        template <bool NzScore>
        CATLASS_DEVICE void ComputeFrontMmad(
            uint32_t arenaStage, uint32_t l1Stage, uint32_t mEffective, uint32_t nEffective, uint32_t headDimQk,
            uint32_t headDimV)
        {
            auto tensorScore = blockScore_.template GetScoreMmadTensor<NzScore>(arenaStage, mEffective, nEffective);
            auto tensorGv = blockScore_.template GetGvMmadTensor<NzScore>(arenaStage, mEffective, nEffective);
            blockMmad_.ComputeQKFromL1(tensorScore, mEffective, nEffective, headDimQk, l1Stage);
            blockMmad_.ComputeGVFromL1(tensorGv, mEffective, nEffective, headDimV, l1Stage);
        }

        template <class L1StorageLayout>
        CATLASS_DEVICE void StoreActivationAndDpToL1(
            uint32_t arenaStage, uint32_t mEffective, uint32_t nEffective, uint32_t l1Stage)
        {
            blockScore_.template StoreActivationAndDpToL1<L1StorageLayout>(
                resource_, arenaStage, mEffective, nEffective, l1Stage);
        }
#endif

    private:
        Resource resource_;
        BlockMmad blockMmad_;
        BlockScore blockScore_;
        BlockFinalize blockFinalize_;
    };

#if defined(__CCE__)
    CATLASS_DEVICE void operator()(HstuBackwardParams const& params)
    {
        Assembly assembly;
        if ASCEND_IS_AIV {
            for (uint32_t arenaStage = 0; arenaStage < SCORE_ARENA_COUNT; ++arenaStage) {
                AscendC::CrossCoreSetFlag<0x4, PIPE_V>(AIV_INIT_READY_FLAG + arenaStage);
            }
        }

        if ASCEND_IS_AIC {
            for (uint32_t arenaStage = 0; arenaStage < SCORE_ARENA_COUNT; ++arenaStage) {
                AscendC::CrossCoreWaitFlag<0x4, PIPE_FIX>(AIV_INIT_READY_FLAG + arenaStage);
                AscendC::CrossCoreWaitFlag<0x4, PIPE_FIX>(AIV_INIT_READY_FLAG + arenaStage + AIV_FLAG_OFFSET);
            }

            HstuBackwardKBlockScheduler scheduler(params);
            constexpr uint32_t INVALID_Q_TILE = 0xFFFFFFFFU;
            uint32_t reusableBatch = INVALID_Q_TILE;
            uint32_t reusableHead = INVALID_Q_TILE;
            uint32_t reusableQTile[2] = {INVALID_Q_TILE, INVALID_Q_TILE};
            for (; scheduler.IsValid(); ++scheduler) {
                uint32_t headIndex = scheduler.GetHead();
                uint32_t batchIndex = scheduler.GetBatch();
                uint32_t kTile = scheduler.GetKTile();

                uint32_t qOffset = scheduler.GetQOffset();
                uint32_t lq = scheduler.GetLq();
                uint32_t kOffset = scheduler.GetKOffset();
                uint32_t lk = scheduler.GetLk();

                AscendC::GlobalTensor<Element> gmQ;
                AscendC::GlobalTensor<Element> gmK;
                AscendC::GlobalTensor<Element> gmV;
                AscendC::GlobalTensor<Element> gmGrad;
                gmQ.SetGlobalBuffer(
                    (__gm__ Element*)params.q +
                    (static_cast<uint64_t>(qOffset) * params.heads + headIndex) * params.headDimQk);
                gmK.SetGlobalBuffer(
                    (__gm__ Element*)params.k +
                    (static_cast<uint64_t>(kOffset) * params.heads + headIndex) * params.headDimQk);
                gmV.SetGlobalBuffer(
                    (__gm__ Element*)params.v +
                    (static_cast<uint64_t>(kOffset) * params.heads + headIndex) * params.headDimV);
                gmGrad.SetGlobalBuffer(
                    (__gm__ Element*)params.grad +
                    (static_cast<uint64_t>(qOffset) * params.heads + headIndex) * params.headDimV);
                if constexpr (BlockMmad::PROFILE == Catlass::Gemm::Block::HstuBackwardTileProfile::D256) {
                    if (lq >= 4096) {
                        gmQ.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                        gmGrad.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                    }
                }

                auto qLayout = tla::MakeLayout(
                    tla::MakeShape(lq, params.headDimQk),
                    tla::MakeStride(static_cast<int64_t>(params.heads) * params.headDimQk, tla::Int<1>{}),
                    tla::MakeShape(lq, params.headDimQk));
                auto kLayout = tla::MakeLayout(
                    tla::MakeShape(params.headDimQk, lk),
                    tla::MakeStride(tla::Int<1>{}, static_cast<int64_t>(params.heads) * params.headDimQk),
                    tla::MakeShape(params.headDimQk, lk));
                auto vLayout = tla::MakeLayout(
                    tla::MakeShape(params.headDimV, lk),
                    tla::MakeStride(tla::Int<1>{}, static_cast<int64_t>(params.heads) * params.headDimV),
                    tla::MakeShape(params.headDimV, lk));
                auto gradLayout = tla::MakeLayout(
                    tla::MakeShape(lq, params.headDimV),
                    tla::MakeStride(static_cast<int64_t>(params.heads) * params.headDimV, tla::Int<1>{}),
                    tla::MakeShape(lq, params.headDimV));
                auto tensorQ = tla::MakeTensor(gmQ, qLayout, Arch::PositionGM{});
                auto tensorK = tla::MakeTensor(gmK, kLayout, Arch::PositionGM{});
                auto tensorV = tla::MakeTensor(gmV, vLayout, Arch::PositionGM{});
                auto tensorGrad = tla::MakeTensor(gmGrad, gradLayout, Arch::PositionGM{});
                // The FP32 dQ workspace is head-major; the final output uses packed TND.
                AscendC::GlobalTensor<float> gmDqAccum;
                gmDqAccum.SetGlobalBuffer(
                    (__gm__ float*)params.dqAccum +
                    (static_cast<uint64_t>(headIndex) * params.totalQTokens + qOffset) * params.headDimQk);
                auto dqAccumLayout = tla::MakeLayout<float, layout::RowMajor>(lq, params.headDimQk);
                auto tensorDqAccum = tla::MakeTensor(gmDqAccum, dqAccumLayout, Arch::PositionGM{});

                uint32_t kBegin = kTile * TileShape::NK;
                uint32_t nkEffective = EffectiveExtent(lk, kBegin, TileShape::NK);

                auto tensorKTile =
                    GetTile(tensorK, tla::MakeCoord(0, kBegin), tla::MakeShape(params.headDimQk, nkEffective));
                auto tensorVTile =
                    GetTile(tensorV, tla::MakeCoord(0, kBegin), tla::MakeShape(params.headDimV, nkEffective));

                AscendC::GlobalTensor<Element> gmKGradTile;
                AscendC::GlobalTensor<Element> gmVGradTile;
                gmKGradTile.SetGlobalBuffer(
                    (__gm__ Element*)params.kGrad +
                    ((static_cast<uint64_t>(kOffset) + kBegin) * params.heads + headIndex) * params.headDimQk);
                gmVGradTile.SetGlobalBuffer(
                    (__gm__ Element*)params.vGrad +
                    ((static_cast<uint64_t>(kOffset) + kBegin) * params.heads + headIndex) * params.headDimV);

                auto [firstValidQTile, lastValidQTile, validQTileCount] =
                    GetValidQTileRange(params.maskPolicy, scheduler, kBegin);
                if (reusableBatch != batchIndex || reusableHead != headIndex) {
                    reusableBatch = batchIndex;
                    reusableHead = headIndex;
                    reusableQTile[0] = INVALID_Q_TILE;
                    reusableQTile[1] = INVALID_Q_TILE;
                }
                assembly.Mmad().LoadKVToL1(tensorKTile, tensorVTile, params.headDimQk, params.headDimV);
                for (uint32_t pipelineStep = 0; pipelineStep <= validQTileCount; ++pipelineStep) {
                    if (pipelineStep < validQTileCount) {
                        uint32_t qTile = scheduler.GetQTile(pipelineStep, firstValidQTile, lastValidQTile);
                        uint32_t qBegin = qTile * TileShape::MQ;
                        uint32_t mEffective = EffectiveExtent(lq, qBegin, TileShape::MQ);
                        uint32_t arenaStage = qTile & 1U;
                        uint32_t l1Stage = arenaStage;
                        auto tensorQTile =
                            GetTile(tensorQ, tla::MakeCoord(qBegin, 0), tla::MakeShape(mEffective, params.headDimQk));
                        auto tensorGradTile =
                            GetTile(tensorGrad, tla::MakeCoord(qBegin, 0), tla::MakeShape(mEffective, params.headDimV));
                        if (pipelineStep < 2) {
                            bool reuseL1 = reusableQTile[l1Stage] == qTile;
                            assembly.Mmad().LoadQGradToL1(
                                tensorQTile, tensorGradTile, params.headDimQk, params.headDimV, reuseL1, l1Stage);
                            reusableQTile[l1Stage] = qTile;
                        }
                        bool useNzScore = false;
                        if constexpr (BlockMmad::PROFILE == Catlass::Gemm::Block::HstuBackwardTileProfile::D128) {
                            useNzScore =
                                CanUseHstuBackwardNzScore(params, mEffective, nkEffective, qBegin, kBegin, lq, lk);
                            if (useNzScore) {
                                assembly.template ComputeFrontMmad<true>(
                                    arenaStage, l1Stage, mEffective, nkEffective, params.headDimQk, params.headDimV);
                            }
                        }
                        if (!useNzScore) {
                            assembly.template ComputeFrontMmad<false>(
                                arenaStage, l1Stage, mEffective, nkEffective, params.headDimQk, params.headDimV);
                        }
                        AscendC::CrossCoreSetFlag<0x4, PIPE_FIX>(SCORE_UB_READY_FLAG + arenaStage);
                        AscendC::CrossCoreSetFlag<0x4, PIPE_FIX>(SCORE_UB_READY_FLAG + arenaStage + AIV_FLAG_OFFSET);
                    }
                    if (pipelineStep == 0) {
                        continue;
                    }

                    uint32_t qStep = pipelineStep - 1;
                    uint32_t qTile = scheduler.GetQTile(qStep, firstValidQTile, lastValidQTile);
                    uint32_t qBegin = qTile * TileShape::MQ;
                    uint32_t mEffective = EffectiveExtent(lq, qBegin, TileShape::MQ);
                    uint32_t arenaStage = qTile & 1U;
                    uint32_t l1Stage = arenaStage;
                    AscendC::CrossCoreWaitFlag<0x4, PIPE_MTE1>(SCORE_L1_READY_FLAG + arenaStage);
                    AscendC::CrossCoreWaitFlag<0x4, PIPE_MTE1>(SCORE_L1_READY_FLAG + arenaStage + AIV_FLAG_OFFSET);
                    bool isFirstIteration = qStep == 0;
                    bool isLastIteration = qStep + 1 == validQTileCount;

                    if (isFirstIteration && isLastIteration) {
                        assembly.Mmad().template ComputeResidentGradients<true, true>(
                            gmVGradTile, gmKGradTile, mEffective, nkEffective, params.headDimV, params.headDimQk,
                            params.heads, l1Stage);
                    } else if (isFirstIteration) {
                        assembly.Mmad().template ComputeResidentGradients<true, false>(
                            gmVGradTile, gmKGradTile, mEffective, nkEffective, params.headDimV, params.headDimQk,
                            params.heads, l1Stage);
                    } else if (isLastIteration) {
                        assembly.Mmad().template ComputeResidentGradients<false, true>(
                            gmVGradTile, gmKGradTile, mEffective, nkEffective, params.headDimV, params.headDimQk,
                            params.heads, l1Stage);
                    } else {
                        assembly.Mmad().template ComputeResidentGradients<false, false>(
                            gmVGradTile, gmKGradTile, mEffective, nkEffective, params.headDimV, params.headDimQk,
                            params.heads, l1Stage);
                    }

                    // dV/dK released this Q/dO stage; overlap its refill with the current dQ.
                    if (pipelineStep + 1 < validQTileCount) {
                        uint32_t nextQTile = scheduler.GetQTile(pipelineStep + 1, firstValidQTile, lastValidQTile);
                        uint32_t nextQBegin = nextQTile * TileShape::MQ;
                        uint32_t nextM = EffectiveExtent(lq, nextQBegin, TileShape::MQ);
                        uint32_t nextStage = nextQTile & 1U;
                        auto tensorNextQ =
                            GetTile(tensorQ, tla::MakeCoord(nextQBegin, 0), tla::MakeShape(nextM, params.headDimQk));
                        auto tensorNextGrad =
                            GetTile(tensorGrad, tla::MakeCoord(nextQBegin, 0), tla::MakeShape(nextM, params.headDimV));
                        assembly.Mmad().LoadQGradToL1(
                            tensorNextQ, tensorNextGrad, params.headDimQk, params.headDimV, false, nextStage);
                        reusableQTile[nextStage] = nextQTile;
                    }

                    auto tensorDqAccumTile =
                        GetTile(tensorDqAccum, tla::MakeCoord(qBegin, 0), tla::MakeShape(mEffective, params.headDimQk));
                    assembly.Mmad().ComputeDQ(tensorDqAccumTile, mEffective, nkEffective, params.headDimQk, l1Stage);
                }
                assembly.Mmad().ReleaseKV();
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(DQ_ACCUM_READY_FLAG);
        } else if ASCEND_IS_AIV {
            if (params.hasRab) {
                assembly.Score().InitRabPipeline();
            }
            HstuBackwardKBlockScheduler scheduler(params);
            for (; scheduler.IsValid(); ++scheduler) {
                uint32_t headIndex = scheduler.GetHead();
                uint32_t batchIndex = scheduler.GetBatch();
                uint32_t kTile = scheduler.GetKTile();

                uint32_t lq = scheduler.GetLq();
                uint32_t lk = scheduler.GetLk();

                AscendC::GlobalTensor<Element> gmRab;
                AscendC::GlobalTensor<Element> gmDRab;
                gmRab.SetGlobalBuffer(
                    (__gm__ Element*)params.rab + (static_cast<uint64_t>(batchIndex) * params.heads + headIndex) *
                                                      params.maxSeqLenQ * params.maxSeqLenK);
                gmDRab.SetGlobalBuffer(
                    (__gm__ Element*)params.dRab + (static_cast<uint64_t>(batchIndex) * params.heads + headIndex) *
                                                       params.maxSeqLenQ * params.maxSeqLenK);
                auto rabLayout = tla::MakeLayout<Element, layout::RowMajor>(params.maxSeqLenQ, params.maxSeqLenK);
                auto tensorRab = tla::MakeTensor(gmRab, rabLayout, Arch::PositionGM{});
                auto tensorDRab = tla::MakeTensor(gmDRab, rabLayout, Arch::PositionGM{});

                uint32_t kBegin = kTile * TileShape::NK;
                uint32_t nkEffective = EffectiveExtent(lk, kBegin, TileShape::NK);

                auto [firstValidQTile, lastValidQTile, validQTileCount] =
                    GetValidQTileRange(params.maskPolicy, scheduler, kBegin);

                if (params.hasRab) {
                    uint32_t firstBegin = scheduler.GetQTile(0, firstValidQTile, lastValidQTile) * TileShape::MQ;
                    uint32_t firstRows = EffectiveExtent(lq, firstBegin, TileShape::MQ);
                    assembly.Score().PrefetchRab(
                        tensorRab, 0, firstBegin, kBegin, firstRows, nkEffective, params.maxSeqLenK);
                }
                for (uint32_t qStep = 0; qStep < validQTileCount; ++qStep) {
                    uint32_t qTile = scheduler.GetQTile(qStep, firstValidQTile, lastValidQTile);
                    uint32_t qBegin = qTile * TileShape::MQ;
                    uint32_t mEffective = EffectiveExtent(lq, qBegin, TileShape::MQ);
                    uint32_t arenaStage = qTile & 1U;
                    uint32_t inputStage = qStep & 1U;
                    if (params.hasRab && qStep + 1 < validQTileCount) {
                        uint32_t nextBegin =
                            scheduler.GetQTile(qStep + 1, firstValidQTile, lastValidQTile) * TileShape::MQ;
                        uint32_t nextRows = EffectiveExtent(lq, nextBegin, TileShape::MQ);
                        assembly.Score().PrefetchRab(
                            tensorRab, inputStage ^ 1U, nextBegin, kBegin, nextRows, nkEffective, params.maxSeqLenK);
                    }
                    Catlass::Epilogue::Block::HstuBackwardMaskCoverage tileClass =
                        Catlass::Epilogue::Block::HstuBackwardMaskCoverage::AllValid;
                    if (params.maskPolicy == HstuBackwardParams::CAUSAL_POLICY) {
                        tileClass = Catlass::Epilogue::Block::BottomRightCausalMask::Classify(
                            static_cast<int32_t>(qBegin), static_cast<int32_t>(kBegin),
                            static_cast<int32_t>(mEffective), static_cast<int32_t>(nkEffective),
                            static_cast<int32_t>(lq), static_cast<int32_t>(lk));
                    }
                    bool isBoundary = tileClass == Catlass::Epilogue::Block::HstuBackwardMaskCoverage::Boundary;
                    AscendC::CrossCoreWaitFlag<0x4, PIPE_V>(SCORE_UB_READY_FLAG + arenaStage);
                    if (params.hasRab) {
                        assembly.Score().AcquireDrabOutput(arenaStage);
                        if (isBoundary) {
                            assembly.Score().ComputeRabCausal(
                                arenaStage, inputStage, qBegin, kBegin, mEffective, nkEffective, lq, lk, params.alpha,
                                params.siluScale);
                        } else {
                            assembly.Score().ComputeRab(
                                arenaStage, inputStage, mEffective, nkEffective, params.alpha, params.siluScale);
                        }
                    } else {
                        if (isBoundary) {
                            assembly.Score().ComputeNoRabCausal(
                                arenaStage, qBegin, kBegin, mEffective, nkEffective, lq, lk, params.alpha,
                                params.siluScale);
                        } else {
                            bool useNzScore = false;
                            if constexpr (BlockMmad::PROFILE == Catlass::Gemm::Block::HstuBackwardTileProfile::D128) {
                                useNzScore =
                                    CanUseHstuBackwardNzScore(params, mEffective, nkEffective, qBegin, kBegin, lq, lk);
                                if (useNzScore) {
                                    assembly.Score().template ComputeNoRab<true>(
                                        arenaStage, mEffective, nkEffective, params.alpha, params.siluScale);
                                }
                            }
                            if (!useNzScore) {
                                assembly.Score().ComputeNoRab(
                                    arenaStage, mEffective, nkEffective, params.alpha, params.siluScale);
                            }
                        }
                    }
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    assembly.template StoreActivationAndDpToL1<typename BlockMmad::QkMmad::L1StorageLayout>(
                        arenaStage, mEffective, nkEffective, arenaStage);
                    AscendC::CrossCoreSetFlag<0x4, PIPE_MTE3>(SCORE_L1_READY_FLAG + arenaStage);
                    if (params.hasRab) {
                        assembly.Score().StoreDrabToGm(
                            tensorDRab, arenaStage, qBegin, kBegin, mEffective, nkEffective, params.maxSeqLenK);
                        assembly.Score().ReleaseDrabOutput(arenaStage);
                    }
                }
            }
            if (params.hasRab) {
                assembly.Score().DrainRabPipeline();
            }
            AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(DQ_ACCUM_READY_FLAG);
            AscendC::SyncAll();

            uint32_t aivId = AscendC::GetBlockIdx();
            uint32_t aivCount = AscendC::GetBlockNum() * AscendC::GetTaskRatio();
            auto qGradTile = HstuBackwardTileRange::Split(params.totalQTokens, aivId, aivCount);
            if (qGradTile.count > 0) {
                AscendC::GlobalTensor<float> gmDqAccum;
                AscendC::GlobalTensor<Element> gmQGrad;
                gmDqAccum.SetGlobalBuffer(
                    (__gm__ float*)params.dqAccum + static_cast<uint64_t>(qGradTile.offset) * params.headDimQk);
                gmQGrad.SetGlobalBuffer(
                    (__gm__ Element*)params.qGrad +
                    static_cast<uint64_t>(qGradTile.offset) * params.heads * params.headDimQk);

                auto dqAccumLayout = tla::MakeLayout<float, layout::RowMajor>(qGradTile.count, params.headDimQk);
                auto tensorDqAccum = tla::MakeTensor(gmDqAccum, dqAccumLayout, Arch::PositionGM{});
                auto qGradLayout = tla::MakeLayout(
                    tla::MakeShape(
                        static_cast<int64_t>(qGradTile.count), static_cast<int64_t>(params.heads),
                        static_cast<int64_t>(params.headDimQk)),
                    tla::MakeStride(
                        static_cast<int64_t>(params.heads) * params.headDimQk, params.headDimQk, tla::Int<1>{}));
                auto tensorQGrad = tla::MakeTensor(gmQGrad, qGradLayout, Arch::PositionGM{});

                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1);
                assembly.Finalize()(tensorQGrad, tensorDqAccum, params.heads, params.totalQTokens);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
#endif

private:
    struct ValidQTileRange {
        uint32_t first;
        uint32_t last;
        uint32_t count;
    };

    CATLASS_DEVICE
    static ValidQTileRange GetValidQTileRange(
        uint32_t maskPolicy, HstuBackwardKBlockScheduler const& scheduler, uint32_t kBegin)
    {
        // AIC and AIV must traverse the same nonempty Q range to pair their score events.
        uint32_t first = 0;
        if (maskPolicy == HstuBackwardParams::CAUSAL_POLICY) {
            first = Catlass::Epilogue::Block::BottomRightCausalMask::FirstValidQueryTile(
                kBegin, scheduler.GetLq(), scheduler.GetLk(), TileShape::MQ);
        }
        uint32_t qTileCount = scheduler.GetQTiles();
        return {first, qTileCount - 1, qTileCount - first};
    }

    static constexpr uint16_t SCORE_UB_READY_FLAG = 0;
    static constexpr uint16_t DQ_ACCUM_READY_FLAG = 2;
    static constexpr uint16_t SCORE_L1_READY_FLAG = 4;
    // Keep FIX initialization waits independent of MTE1 data-ready waits.
    static constexpr uint16_t AIV_INIT_READY_FLAG = 6;
    static constexpr uint16_t AIV_FLAG_OFFSET = 16;
};
#endif // defined(__CCE__)

} // namespace Catlass::Gemm::Kernel

#endif // !defined(CATLASS_ARCH) || (CATLASS_ARCH == 3510)

#endif // CATLASS_GEMM_KERNEL_HSTU_BACKWARD_HPP
