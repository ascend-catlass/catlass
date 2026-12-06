/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_CONV_BLOCK_BLOCK_SWIZZLE_HPP
#define CATLASS_CONV_BLOCK_BLOCK_SWIZZLE_HPP

#include "catlass/catlass.hpp"
#include "catlass/detail/alignment.hpp"
#include "catlass/conv_coord.hpp"
#include "catlass/matrix_coord.hpp"

namespace Catlass::Conv::Block {
/////////////////////////////////////////////////////////////////////////////////////////////////////////
// Block swizzling function for conv3d
template <uint32_t SwizzleOffset = 1, uint32_t SwizzleDirection = 0>
struct Conv3dIdentityBlockSwizzle {
    /// Data members
    Conv3d6HdCoord outShape;
    Conv3d6HdCoord coreTileShape;
    MatrixCoord loopsMN;
    Conv3d6HdCoord loops;
    uint64_t nStart, doStart, co1Start, howoStart;

    // Methods
    CATLASS_DEVICE
    Conv3dIdentityBlockSwizzle()
    {}

    CATLASS_DEVICE
    Conv3dIdentityBlockSwizzle(Conv3d6HdCoord const& outShape_, Conv3d6HdCoord const& loops_)
        : outShape(outShape_), loops(loops_)
    {
        loops = Conv3d6HdCoord{
            min(outShape.n(), loops.n()), min(outShape.d(), loops.d()), min(outShape.c1(), loops.c1()),
            min(outShape.hw(), loops.hw())};
        coreTileShape = Conv3d6HdCoord{
            CeilDiv(outShape.n(), loops.n()), CeilDiv(outShape.d(), loops.d()), CeilDiv(outShape.c1(), loops.c1()),
            CeilDiv(outShape.hw(), loops.hw())};
        loopsMN = MatrixCoord{loops.hw(), loops.n() * loops.d() * loops.c1()};
    }

    CATLASS_DEVICE
    uint32_t GetCoreLoops() const
    {
        return loopsMN.row() * loopsMN.column();
    }

    CATLASS_DEVICE
    Conv3d6HdCoord GetBlockCoord(uint32_t taskIdx)
    {
        uint32_t innerIdx = taskIdx % GetCoreLoops();
        if constexpr (SwizzleDirection == 0) {
            uint32_t tileBlockLoop = CeilDiv(loopsMN.row(), SwizzleOffset);
            uint32_t tileBlockIdx = innerIdx / (SwizzleOffset * loopsMN.column());
            uint32_t inTileBlockIdx = innerIdx % (SwizzleOffset * loopsMN.column());

            uint32_t nRow = SwizzleOffset;
            if (tileBlockIdx == tileBlockLoop - 1) {
                nRow = loopsMN.row() - SwizzleOffset * tileBlockIdx;
            }
            uint32_t mIdx = tileBlockIdx * SwizzleOffset + inTileBlockIdx % nRow;
            uint32_t nIdx = inTileBlockIdx / nRow;
            if (tileBlockIdx % 2 == 1) {
                nIdx = loopsMN.column() - nIdx - 1;
            }

            uint32_t howoIdx = mIdx;

            uint32_t noIdx = nIdx / (loops[1] * loops[2]);
            uint32_t doIdx = nIdx / loops[2] % loops[1];
            uint32_t c1Idx = nIdx % loops[2];
            return Conv3d6HdCoord{noIdx, doIdx, c1Idx, howoIdx};
        } else if constexpr (SwizzleDirection == 1) {
            uint32_t tileBlockLoop = CeilDiv(loopsMN.column(), SwizzleOffset);
            uint32_t tileBlockIdx = innerIdx / (SwizzleOffset * loopsMN.row());
            uint32_t inTileBlockIdx = innerIdx % (SwizzleOffset * loopsMN.row());

            uint32_t nCol = SwizzleOffset;
            if (tileBlockIdx == tileBlockLoop - 1) {
                nCol = loopsMN.column() - SwizzleOffset * tileBlockIdx;
            }
            uint32_t mIdx = inTileBlockIdx / nCol;
            uint32_t nIdx = tileBlockIdx * SwizzleOffset + inTileBlockIdx % nCol;
            if (tileBlockIdx % 2 == 1) {
                mIdx = loopsMN.row() - mIdx - 1;
            }

            uint32_t howoIdx = mIdx;

            uint32_t noIdx = nIdx / (loops[1] * loops[2]);
            uint32_t doIdx = nIdx / loops[2] % loops[1];
            uint32_t c1Idx = nIdx % loops[2];
            return Conv3d6HdCoord{noIdx, doIdx, c1Idx, howoIdx};
        }
    }

    CATLASS_DEVICE
    Conv3d6HdCoord GetDimStartIdx(Conv3d6HdCoord blockCoord)
    {
        uint32_t nStart = blockCoord.n() * coreTileShape.n();
        uint32_t doStart = blockCoord.d() * coreTileShape.d();
        uint32_t c1Start = blockCoord.c1() * coreTileShape.c1();
        uint32_t howoStart = blockCoord.hw() * coreTileShape.hw();
        return Conv3d6HdCoord{nStart, doStart, c1Start, howoStart};
    }

    CATLASS_DEVICE
    Conv3d6HdCoord GetActualBlockShape(Conv3d6HdCoord blockCoord, Conv3d6HdCoord dimStartIdx)
    {
        uint32_t nActual = (blockCoord.n() == loops.n() - 1) ? (outShape[0] - dimStartIdx.n()) : coreTileShape.n();

        uint32_t doActual = (blockCoord.d() == loops.d() - 1) ? (outShape[1] - dimStartIdx.d()) : coreTileShape.d();

        uint32_t c1Actual = (blockCoord.c1() == loops.c1() - 1) ? (outShape[2] - dimStartIdx.c1()) : coreTileShape.c1();

        uint32_t hwActual = (blockCoord.hw() == loops.hw() - 1) ? (outShape[3] - dimStartIdx.hw()) : coreTileShape.hw();
        return Conv3d6HdCoord{nActual, doActual, c1Actual, hwActual};
    }
};

/////////////////////////////////////////////////////////////////////////////////////////////////////////
/// Fixed output-tile scheduler for Conv3D. Spatial tasks are split independently on Ho and Wo.
template <
    uint32_t SwizzleOffset = 1, uint32_t SwizzleDirection = 0, uint32_t MaxMGroup = 1, uint32_t MinCoreWaves = 2,
    uint32_t MaxDGroup = 4>
struct Conv3dTileBlockSwizzle {
    static constexpr bool USE_FIXED_OUTPUT_TILE = true;
    static constexpr uint32_t MAX_M_GROUP = MaxMGroup;
    static constexpr uint32_t MAX_D_GROUP = MaxDGroup;
    static_assert(MaxMGroup > 0, "Conv3D maximum M group must be positive");
    static_assert(MaxDGroup > 0, "Conv3D maximum D group must be positive");
    static_assert(MinCoreWaves > 0, "Conv3D minimum core waves must be positive");

    Conv3dOutputCoord outShape;
    Conv3dOutputCoord tileShape;
    Conv3dOutputCoord loops;
    MatrixCoord loopsMN;
    uint32_t spatialLoops;
    uint32_t mGroup;
    uint32_t dGroup;
    uint32_t dRegions;

    CATLASS_DEVICE
    Conv3dTileBlockSwizzle()
    {}

    CATLASS_DEVICE
    Conv3dTileBlockSwizzle(
        Conv3dOutputCoord const& outShape_, Conv3dOutputCoord const& tileShape_, bool enableMGrouping = true)
        : outShape(outShape_), tileShape(tileShape_)
    {
        loops = Conv3dOutputCoord{
            CeilDiv(outShape.n(), tileShape.n()), CeilDiv(outShape.d(), tileShape.d()),
            CeilDiv(outShape.c1(), tileShape.c1()), CeilDiv(outShape.h(), tileShape.h()),
            CeilDiv(outShape.w(), tileShape.w())};
        spatialLoops = loops.h() * loops.w();
        mGroup = 1;
        dGroup = 1;
        if (enableMGrouping && (MaxMGroup > 1 || MaxDGroup > 1)) {
            uint32_t targetTasks = AscendC::GetBlockNum() * MinCoreWaves;
            uint32_t bestReuse = 1;
            uint32_t bestWaste = 0;
            uint32_t maxD = Min(MaxDGroup, loops.d());
            uint32_t maxM = Min(MaxMGroup, spatialLoops);
            for (uint32_t candidateD = 1; candidateD <= maxD; ++candidateD) {
                for (uint32_t candidateM = 1; candidateM <= maxM; ++candidateM) {
                    uint32_t candidateDRegions = CeilDiv(loops.d(), candidateD);
                    uint32_t candidateMRegions = CeilDiv(spatialLoops, candidateM);
                    uint32_t physicalTasks = loops.n() * loops.c1() * candidateDRegions * candidateMRegions;
                    if (physicalTasks < targetTasks) {
                        continue;
                    }
                    uint32_t reuse = candidateD * candidateM;
                    uint32_t waste =
                        candidateDRegions * candidateD - loops.d() + candidateMRegions * candidateM - spatialLoops;
                    if (reuse > bestReuse || (reuse == bestReuse && waste < bestWaste)) {
                        bestReuse = reuse;
                        bestWaste = waste;
                        dGroup = candidateD;
                        mGroup = candidateM;
                    }
                }
            }
        }
        dRegions = CeilDiv(loops.d(), dGroup);
        loopsMN = MatrixCoord{CeilDiv(spatialLoops, mGroup), loops.n() * dRegions * loops.c1()};
    }

    /// Runtime-plan constructor. Host owns the group search; the scheduler is
    /// a reusable coordinate mapping component and performs no policy choice.
    CATLASS_DEVICE
    Conv3dTileBlockSwizzle(
        Conv3dOutputCoord const& outShape_, Conv3dOutputCoord const& tileShape_, uint32_t dWork, uint32_t mWork)
        : outShape(outShape_), tileShape(tileShape_)
    {
        loops = Conv3dOutputCoord{
            CeilDiv(outShape.n(), tileShape.n()), CeilDiv(outShape.d(), tileShape.d()),
            CeilDiv(outShape.c1(), tileShape.c1()), CeilDiv(outShape.h(), tileShape.h()),
            CeilDiv(outShape.w(), tileShape.w())};
        spatialLoops = loops.h() * loops.w();
        dGroup = Min(Max(1U, dWork), loops.d());
        mGroup = Min(Max(1U, mWork), spatialLoops);
        dRegions = CeilDiv(loops.d(), dGroup);
        loopsMN = MatrixCoord{CeilDiv(spatialLoops, mGroup), loops.n() * dRegions * loops.c1()};
    }

    CATLASS_DEVICE
    uint32_t GetCoreLoops() const
    {
        return loopsMN.row() * loopsMN.column();
    }

    CATLASS_DEVICE
    Conv3dOutputCoord GetBlockCoord(uint32_t taskIdx, uint32_t dGroupIdx = 0, uint32_t mGroupIdx = 0) const
    {
        uint32_t innerIdx = taskIdx % GetCoreLoops();
        uint32_t spatialIdx = 0;
        uint32_t ndcIdx = 0;
        if constexpr (SwizzleDirection == 0) {
            uint32_t tileBlockIdx = innerIdx / (SwizzleOffset * loopsMN.column());
            uint32_t inTileBlockIdx = innerIdx % (SwizzleOffset * loopsMN.column());
            uint32_t remainingRows = loopsMN.row() - tileBlockIdx * SwizzleOffset;
            uint32_t spatialRows = SwizzleOffset < remainingRows ? SwizzleOffset : remainingRows;
            spatialIdx = tileBlockIdx * SwizzleOffset + inTileBlockIdx % spatialRows;
            ndcIdx = inTileBlockIdx / spatialRows;
            if (tileBlockIdx % 2 == 1) {
                ndcIdx = loopsMN.column() - ndcIdx - 1;
            }
        } else {
            uint32_t tileBlockIdx = innerIdx / (SwizzleOffset * loopsMN.row());
            uint32_t inTileBlockIdx = innerIdx % (SwizzleOffset * loopsMN.row());
            uint32_t remainingColumns = loopsMN.column() - tileBlockIdx * SwizzleOffset;
            uint32_t ndcColumns = SwizzleOffset < remainingColumns ? SwizzleOffset : remainingColumns;
            spatialIdx = inTileBlockIdx / ndcColumns;
            ndcIdx = tileBlockIdx * SwizzleOffset + inTileBlockIdx % ndcColumns;
            if (tileBlockIdx % 2 == 1) {
                spatialIdx = loopsMN.row() - spatialIdx - 1;
            }
        }

        uint32_t nIdx = ndcIdx / (dRegions * loops.c1());
        uint32_t dIdx = (ndcIdx / loops.c1() % dRegions) * dGroup + dGroupIdx;
        uint32_t c1Idx = ndcIdx % loops.c1();
        spatialIdx = spatialIdx * mGroup + mGroupIdx;
        uint32_t hIdx = spatialIdx / loops.w();
        uint32_t wIdx = spatialIdx % loops.w();
        return Conv3dOutputCoord{nIdx, dIdx, c1Idx, hIdx, wIdx};
    }

    CATLASS_DEVICE
    uint32_t GetMGroupSize(uint32_t taskIdx) const
    {
        auto firstBlockCoord = GetBlockCoord(taskIdx);
        uint32_t firstSpatialIdx = firstBlockCoord.h() * loops.w() + firstBlockCoord.w();
        uint32_t remainingM = spatialLoops - firstSpatialIdx;
        return mGroup < remainingM ? mGroup : remainingM;
    }

    CATLASS_DEVICE
    uint32_t GetDGroupSize(uint32_t taskIdx) const
    {
        auto firstBlockCoord = GetBlockCoord(taskIdx);
        uint32_t remainingD = loops.d() - firstBlockCoord.d();
        return dGroup < remainingD ? dGroup : remainingD;
    }

    CATLASS_DEVICE
    uint32_t GetWorkRegionSize(uint32_t taskIdx) const
    {
        return GetDGroupSize(taskIdx) * GetMGroupSize(taskIdx);
    }

    CATLASS_DEVICE
    Conv3dOutputCoord GetWorkItemCoord(uint32_t taskIdx, uint32_t workItemIdx) const
    {
        uint32_t currentMGroup = GetMGroupSize(taskIdx);
        uint32_t dGroupIdx = workItemIdx / currentMGroup;
        uint32_t mGroupIdx = workItemIdx % currentMGroup;
        return GetBlockCoord(taskIdx, dGroupIdx, mGroupIdx);
    }

    CATLASS_DEVICE
    Conv3dOutputCoord GetDimStartIdx(Conv3dOutputCoord const& blockCoord) const
    {
        return Conv3dOutputCoord{
            blockCoord.n() * tileShape.n(), blockCoord.d() * tileShape.d(), blockCoord.c1() * tileShape.c1(),
            blockCoord.h() * tileShape.h(), blockCoord.w() * tileShape.w()};
    }

    CATLASS_DEVICE
    Conv3dOutputCoord GetActualBlockShape(
        Conv3dOutputCoord const& blockCoord, Conv3dOutputCoord const& dimStartIdx) const
    {
        uint32_t remainingN = outShape.n() - dimStartIdx.n();
        uint32_t remainingD = outShape.d() - dimStartIdx.d();
        uint32_t remainingC1 = outShape.c1() - dimStartIdx.c1();
        uint32_t remainingH = outShape.h() - dimStartIdx.h();
        uint32_t remainingW = outShape.w() - dimStartIdx.w();
        return Conv3dOutputCoord{
            tileShape.n() < remainingN ? tileShape.n() : remainingN,
            tileShape.d() < remainingD ? tileShape.d() : remainingD,
            tileShape.c1() < remainingC1 ? tileShape.c1() : remainingC1,
            tileShape.h() < remainingH ? tileShape.h() : remainingH,
            tileShape.w() < remainingW ? tileShape.w() : remainingW};
    }
};

/////////////////////////////////////////////////////////////////////////////////////////////////////////
/// Partitions the output depth and flattened H/W into work items.
/// The Block processes each spatial range in AL1-sized chunks.
template <uint32_t ReservedCores = 4>
struct Conv3dMModeBlockSwizzle {
    static constexpr bool USE_FIXED_OUTPUT_TILE = true;
    static constexpr uint32_t MAX_M_GROUP = 1;

    Conv3dOutputCoord outShape;
    Conv3dOutputCoord tileShape;
    uint32_t dGroups;
    uint32_t dTile;
    uint32_t cGroups;
    uint32_t mGroups;
    uint32_t baseM;
    uint32_t extraMGroups;
    uint32_t spatialSize;

    CATLASS_DEVICE
    Conv3dMModeBlockSwizzle()
    {}

    CATLASS_DEVICE
    Conv3dMModeBlockSwizzle(Conv3dOutputCoord const& outShape_, Conv3dOutputCoord const& tileShape_, bool = true)
        : outShape(outShape_), tileShape(tileShape_)
    {
        spatialSize = outShape.h() * outShape.w();
        cGroups = CeilDiv(outShape.c1(), tileShape.c1());

        uint32_t blockNum = AscendC::GetBlockNum();
        uint32_t targetCores = blockNum > ReservedCores ? blockNum - ReservedCores : blockNum;
        uint32_t baseGroups = outShape.n() * cGroups;
        uint32_t maxDGroups = Min(CeilDiv(outShape.d(), tileShape.d()), 8U);
        uint32_t maxMGroups = Max(1U, CeilDiv(spatialSize, 16U));
        uint32_t bestScore = ~0U;
        dGroups = 1;
        mGroups = 1;

        // Jointly choose D/M partitions. For each inexpensive D candidate,
        // inspect the M partition immediately below/above the target core
        // count. This avoids a shape table and avoids a large device-side
        // nested search in every AIC.
        for (uint32_t candidateD = 1; candidateD <= maxDGroups; ++candidateD) {
            uint32_t nonMGroups = baseGroups * candidateD;
            uint32_t targetM = Max(1U, targetCores / Max(1U, nonMGroups));
            for (uint32_t delta = 0; delta < 2; ++delta) {
                uint32_t candidateM = Min(maxMGroups, targetM + delta);
                uint32_t tasks = nonMGroups * candidateM;
                uint32_t scheduled = CeilDiv(tasks, blockNum) * blockNum;
                uint32_t idleSlots = scheduled - tasks;
                uint32_t dPadding = candidateD * CeilDiv(outShape.d(), candidateD) - outShape.d();
                uint32_t mPadding = candidateM * CeilDiv(spatialSize, candidateM) - spatialSize;
                uint32_t score = idleSlots * 1024 + dPadding * CeilDiv(spatialSize, candidateM) + mPadding;
                if (tasks < targetCores) {
                    score += (targetCores - tasks) * 2048;
                }
                if (score < bestScore) {
                    bestScore = score;
                    dGroups = candidateD;
                    mGroups = candidateM;
                }
            }
        }
        dTile = CeilDiv(outShape.d(), dGroups);
        baseM = spatialSize / mGroups;
        extraMGroups = spatialSize % mGroups;
    }

    /// Runtime-plan constructor. D/M partition counts are selected by Host.
    CATLASS_DEVICE
    Conv3dMModeBlockSwizzle(
        Conv3dOutputCoord const& outShape_, Conv3dOutputCoord const& tileShape_, uint32_t dWork, uint32_t mWork)
        : outShape(outShape_), tileShape(tileShape_)
    {
        spatialSize = outShape.h() * outShape.w();
        cGroups = CeilDiv(outShape.c1(), tileShape.c1());
        dGroups = Min(Max(1U, dWork), CeilDiv(outShape.d(), tileShape.d()));
        mGroups = Min(Max(1U, mWork), Max(1U, CeilDiv(spatialSize, 16U)));
        dTile = CeilDiv(outShape.d(), dGroups);
        baseM = spatialSize / mGroups;
        extraMGroups = spatialSize % mGroups;
    }

    CATLASS_DEVICE
    uint32_t GetCoreLoops() const
    {
        return outShape.n() * dGroups * cGroups * mGroups;
    }

    CATLASS_DEVICE
    Conv3dOutputCoord GetBlockCoord(uint32_t taskIdx, uint32_t = 0) const
    {
        uint32_t mIdx = taskIdx % mGroups;
        uint32_t outer = taskIdx / mGroups;
        uint32_t cIdx = outer % cGroups;
        outer /= cGroups;
        uint32_t dIdx = outer % dGroups;
        uint32_t nIdx = outer / dGroups;
        return Conv3dOutputCoord{nIdx, dIdx, cIdx, mIdx, 0};
    }

    CATLASS_DEVICE
    uint32_t GetMGroupSize(uint32_t) const
    {
        return 1;
    }

    CATLASS_DEVICE
    uint32_t GetWorkRegionSize(uint32_t) const
    {
        return 1;
    }

    CATLASS_DEVICE
    Conv3dOutputCoord GetWorkItemCoord(uint32_t taskIdx, uint32_t) const
    {
        return GetBlockCoord(taskIdx);
    }

    CATLASS_DEVICE
    Conv3dOutputCoord GetDimStartIdx(Conv3dOutputCoord const& blockCoord) const
    {
        // 将有效 M 空间均分，前 extraMGroups 组各多一个元素。
        const uint32_t mRegion = blockCoord.h();
        const uint32_t flatM = mRegion * baseM + (mRegion < extraMGroups ? mRegion : extraMGroups);
        // Distribute a non-divisible Dout over non-empty, disjoint regions.
        // Using dIdx * CeilDiv(Dout, dGroups) creates a start beyond Dout for
        // cases such as 5/4 and makes the unsigned tail extent underflow.
        const uint32_t dRegion = blockCoord.d();
        const uint32_t baseD = outShape.d() / dGroups;
        const uint32_t largerDRegions = outShape.d() % dGroups;
        const uint32_t dStart = dRegion * baseD + Min(dRegion, largerDRegions);
        return Conv3dOutputCoord{
            blockCoord.n(), dStart, blockCoord.c1() * tileShape.c1(), flatM / outShape.w(), flatM % outShape.w()};
    }

    CATLASS_DEVICE
    Conv3dOutputCoord GetActualBlockShape(
        Conv3dOutputCoord const& blockCoord, Conv3dOutputCoord const& dimStartIdx) const
    {
        const uint32_t currentM = baseM + (blockCoord.h() < extraMGroups ? 1U : 0U);
        const uint32_t dRegion = blockCoord.d();
        const uint32_t baseD = outShape.d() / dGroups;
        const uint32_t currentD = baseD + static_cast<uint32_t>(dRegion < outShape.d() % dGroups);
        return Conv3dOutputCoord{1, currentD, Min(tileShape.c1(), outShape.c1() - dimStartIdx.c1()), 1, currentM};
    }
};

/////////////////////////////////////////////////////////////////////////////////////////////////
/// Block swizzling function for Conv2ds
template <uint32_t SwizzleOffset = 1, uint32_t SwizzleDirection = 0>
struct Conv2dIdentityBlockSwizzle {
    /// Data members
    Conv2dCoord problemShape; // {Batch, Ho, Wo, Cout, Cin1}
    Conv2dHoWoCoCoord tiles;
    Conv2dHoWoCoCoord loops;

    /// Methods
    CATLASS_DEVICE
    Conv2dIdentityBlockSwizzle()
    {}

    CATLASS_DEVICE
    Conv2dIdentityBlockSwizzle(Conv2dCoord const& problemShape_, Conv2dHoWoCoCoord const& tiles_)
        : problemShape(problemShape_), tiles(tiles_)
    {
        loops = CeilDiv(Conv2dHoWoCoCoord(problemShape.GetHoWoCoCoord()), tiles);
    }

    CATLASS_DEVICE
    Conv2dIdentityBlockSwizzle(
        Conv2dCoord const& problemShape_, Conv2dHoWoCoCoord const& tiles_, Conv2dHoWoCoCoord const& loops_)
        : problemShape(problemShape_), tiles(tiles_), loops(loops_)
    {}

    CATLASS_DEVICE
    void Update(Conv2dCoord const& problemShape_, Conv2dHoWoCoCoord const& tiles_)
    {
        problemShape = problemShape_;
        tiles = tiles_;
        loops = CeilDiv(Conv2dHoWoCoCoord(problemShape.GetHoWoCoCoord()), tiles);
    }

    CATLASS_DEVICE
    void Update(Conv2dCoord const& problemShape_, Conv2dHoWoCoCoord const& tiles_, Conv2dHoWoCoCoord const& loops_)
    {
        problemShape = problemShape_;
        tiles = tiles_;
        loops = loops_;
    }

    CATLASS_DEVICE
    uint32_t GetCoreLoops() const
    {
        return loops.ho() * loops.wo() * loops.cout();
    }

    CATLASS_DEVICE
    uint32_t GetLoops() const
    {
        return problemShape.batch() * this->GetCoreLoops();
    }

    CATLASS_DEVICE
    uint32_t GetBatchIdx(uint32_t taskIdx)
    {
        return taskIdx / (GetCoreLoops());
    }

    CATLASS_DEVICE
    Conv2dCoord GetBlockCoord(uint32_t taskIdx)
    {
        uint32_t outerIdx = this->GetBatchIdx(taskIdx);
        uint32_t innerIdx = taskIdx % GetCoreLoops();
        if constexpr (SwizzleDirection == 0) { // HoWoCo
            uint32_t tileBlockLoop = CeilDiv(loops.howo(), SwizzleOffset);
            uint32_t tileBlockIdx = innerIdx / (SwizzleOffset * loops.cout());
            uint32_t inTileBlockIdx = innerIdx % (SwizzleOffset * loops.cout());

            uint32_t nHoWo = SwizzleOffset;
            if (tileBlockIdx == tileBlockLoop - 1) {
                nHoWo = loops.howo() - SwizzleOffset * tileBlockIdx;
            }
            uint32_t howoIdx = tileBlockIdx * SwizzleOffset + inTileBlockIdx % nHoWo;
            uint32_t coutIdx = inTileBlockIdx / nHoWo;
            if (tileBlockIdx % 2 == 1) {
                coutIdx = loops.cout() - coutIdx - 1;
            }
            uint32_t hoIdx = howoIdx / loops.wo();
            uint32_t woIdx = howoIdx % loops.wo();
            return Conv2dCoord{outerIdx, hoIdx, woIdx, coutIdx, 0};
        } else if constexpr (SwizzleDirection == 1) { // CoHoWo
            uint32_t tileBlockLoop = CeilDiv(loops.cout(), SwizzleOffset);
            uint32_t tileBlockIdx = innerIdx / (SwizzleOffset * loops.howo());
            uint32_t inTileBlockIdx = innerIdx % (SwizzleOffset * loops.howo());

            uint32_t nCout = SwizzleOffset;
            if (tileBlockIdx == tileBlockLoop - 1) {
                nCout = loops.cout() - SwizzleOffset * tileBlockIdx;
            }
            uint32_t howoIdx = inTileBlockIdx / nCout;
            uint32_t coutIdx = tileBlockIdx * SwizzleOffset + inTileBlockIdx % nCout;
            if (tileBlockIdx % 2 == 1) {
                howoIdx = loops.howo() - howoIdx - 1;
            }
            uint32_t hoIdx = howoIdx / loops.wo();
            uint32_t woIdx = howoIdx % loops.wo();
            return Conv2dCoord{outerIdx, hoIdx, woIdx, coutIdx, 0};
        }
    }

    CATLASS_DEVICE
    Conv2dCoord GetActualBlockShape(Conv2dCoord blockCoord)
    {
        uint32_t hoActual =
            (blockCoord.h() == loops.ho() - 1) ? (problemShape.h() - blockCoord.h() * tiles.ho()) : tiles.ho();
        uint32_t woActual =
            (blockCoord.w() == loops.wo() - 1) ? (problemShape.w() - blockCoord.w() * tiles.wo()) : tiles.wo();
        uint32_t coutActual = (blockCoord.cout() == loops.cout() - 1) ?
                                  (problemShape.cout() - blockCoord.cout() * tiles.cout()) :
                                  tiles.cout();
        uint32_t cin1Actual = problemShape.cin1();
        return Conv2dCoord{1, hoActual, woActual, coutActual, cin1Actual};
    }
};
} // namespace Catlass::Conv::Block

#include "catlass/catlass.hpp"
#include "catlass/detail/alignment.hpp"
#include "catlass/conv_coord.hpp"
#include "catlass/matrix_coord.hpp"

namespace Catlass::Conv::Block {
/////////////////////////////////////////////////////////////////////////////////////////////////////////
// Block swizzling function for conv3d
template <uint32_t SwizzleOffset = 1, uint32_t SwizzleDirection = 0>
struct Conv3dDgradBlockScheduler : Conv::Block::Conv3dIdentityBlockSwizzle<SwizzleOffset, SwizzleDirection> {
    using Base = Conv::Block::Conv3dIdentityBlockSwizzle<SwizzleOffset, SwizzleDirection>;
    using Base::coreTileShape;
    using Base::loops;
    using Base::loopsMN;
    using Base::outShape;

    static_assert(SwizzleOffset > 0, "Conv3d swizzle offset must be positive.");
    static_assert(SwizzleDirection <= 1, "Conv3d swizzle direction must be 0 or 1.");

    struct Partition1D {
        uint32_t tileExtent;
        uint32_t loopCount;
    };

    CATLASS_HOST_DEVICE
    static Partition1D MakePartition1D(uint32_t extent, uint32_t requestedLoops)
    {
        if (extent == 0 || requestedLoops == 0) {
            return Partition1D{0, 0};
        }

        const uint32_t initialLoops = extent < requestedLoops ? extent : requestedLoops;
        const uint32_t tileExtent = 1 + (extent - 1) / initialLoops;
        uint32_t effectiveLoops = initialLoops;

        // Ceil-sized tiles can make the last requested block start beyond
        // the extent (for example, extent=7 and requestedLoops=6). Recompute
        // the number of physical blocks while preserving every previously
        // safe partition unchanged.
        if (static_cast<uint64_t>(initialLoops - 1) * tileExtent >= extent) {
            effectiveLoops = 1 + (extent - 1) / tileExtent;
        }
        return Partition1D{tileExtent, effectiveLoops};
    }

    CATLASS_HOST_DEVICE
    static bool CanPartition(Conv3d6HdCoord const& outShape_, Conv3d6HdCoord const& requestedLoops)
    {
        const Partition1D n = MakePartition1D(outShape_.n(), requestedLoops.n());
        const Partition1D d = MakePartition1D(outShape_.d(), requestedLoops.d());
        const Partition1D c1 = MakePartition1D(outShape_.c1(), requestedLoops.c1());
        const Partition1D hw = MakePartition1D(outShape_.hw(), requestedLoops.hw());
        if (n.loopCount == 0 || d.loopCount == 0 || c1.loopCount == 0 || hw.loopCount == 0) {
            return false;
        }
        const uint64_t columnLoops = static_cast<uint64_t>(n.loopCount) * d.loopCount * c1.loopCount;
        const uint64_t totalLoops = columnLoops * hw.loopCount;
        if (totalLoops > 0xffffffffULL) {
            return false;
        }
        if constexpr (SwizzleDirection == 0) {
            return columnLoops * SwizzleOffset <= 0xffffffffULL;
        } else {
            return static_cast<uint64_t>(hw.loopCount) * SwizzleOffset <= 0xffffffffULL;
        }
    }

    CATLASS_DEVICE
    Conv3dDgradBlockScheduler()
    {}

    CATLASS_DEVICE
    Conv3dDgradBlockScheduler(Conv3d6HdCoord const& outShape_, Conv3d6HdCoord const& loops_)
    {
        outShape = outShape_;
        loops = loops_;
        const Partition1D n = MakePartition1D(outShape.n(), loops.n());
        const Partition1D d = MakePartition1D(outShape.d(), loops.d());
        const Partition1D c1 = MakePartition1D(outShape.c1(), loops.c1());
        const Partition1D hw = MakePartition1D(outShape.hw(), loops.hw());
        loops = Conv3d6HdCoord{n.loopCount, d.loopCount, c1.loopCount, hw.loopCount};
        coreTileShape = Conv3d6HdCoord{n.tileExtent, d.tileExtent, c1.tileExtent, hw.tileExtent};
        loopsMN = MatrixCoord{loops.hw(), loops.n() * loops.d() * loops.c1()};
    }
};
} // namespace Catlass::Conv::Block

#endif // CATLASS_CONV_BLOCK_BLOCK_SWIZZLE_HPP
