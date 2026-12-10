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

#ifndef CATLASS_EXAMPLES_105_ASCEND950_FAG_BACKWARD_TILING_H
#define CATLASS_EXAMPLES_105_ASCEND950_FAG_BACKWARD_TILING_H

#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <vector>

#include "fab_tiling_data.h"

using namespace Catlass::Gemm::Kernel;

namespace FABTiling {

struct FABInfo {
    int64_t batch = 0;
    int64_t qHeads = 0;
    int64_t kvHeads = 0;
    int64_t totalQ = 0;
    int64_t totalKv = 0;
    int64_t headSize = 128;
    float scaleValue = 0.0f;
    float maskMinValue = -40000.0f;
    uint32_t maskType = FAB_NO_MASK;
    const int64_t* cuSeqlensQ = nullptr;
    const int64_t* cuSeqlensKv = nullptr;
    bool deterministic = false;
    bool detDkv = false;
};

template <typename T>
inline T CeilDiv(T a, T b)
{
    return b == 0 ? 0 : (a + b - 1) / b;
}

inline int64_t S1oCount(const FABInfo& info, int64_t b)
{
    int64_t slen = info.cuSeqlensQ[b + 1] - info.cuSeqlensQ[b];
    return CeilDiv(slen, FAB_BLOCK_SIZE);
}

inline int64_t S2oCount(const FABInfo& info, int64_t b)
{
    int64_t slen = info.cuSeqlensKv[b + 1] - info.cuSeqlensKv[b];
    return CeilDiv(slen, FAB_OUTER_BLOCK);
}

inline int64_t ValidS2Count(const FABInfo& info, int64_t b, int64_t s1o)
{
    int64_t s2oTotal = S2oCount(info, b);
    if (info.maskType == FAB_NO_MASK) {
        return s2oTotal;
    }
    return std::min(s1o / FAB_OUTER_RATIO + 1, s2oTotal);
}

inline void ChunkRange(const FABInfo& info, int64_t b, int64_t s2o, int64_t chunkW, int64_t c, int64_t& cb, int64_t& ce)
{
    const int64_t s1oCnt = S1oCount(info, b);
    const bool align = info.deterministic && (info.maskType != FAB_NO_MASK);
    const int64_t beg = (info.maskType == FAB_NO_MASK || align) ? 0 : s2o * FAB_OUTER_RATIO;
    if (chunkW > 0) {
        cb = beg + c * chunkW;
        ce = std::min(cb + chunkW, s1oCnt);
    } else {
        cb = beg;
        ce = s1oCnt;
    }
    if (align) {
        const int64_t lo = s2o * FAB_OUTER_RATIO;
        if (cb < lo) {
            cb = lo;
        }
    }
    if (cb < beg) {
        cb = beg;
    }
    if (ce < cb) {
        ce = cb;
    }
}

inline int64_t ChunkOrderFor(const FABInfo& info, int64_t chunkW)
{
    if (chunkW <= 0) {
        return 0;
    }
    if (info.maskType == FAB_NO_MASK) {
        return 0;
    }
    return (info.qHeads == 1) ? 1 : 0;
}

inline void DecodeTask(
    const FABInfo& info, const std::vector<int64_t>& taskPrefix, const std::vector<int64_t>& chunkCntB, int64_t chunkW,
    int64_t chunkOrder, int64_t t, int64_t& b, int64_t& n, int64_t& ck, int64_t& s2o)
{
    int64_t lo = 0;
    int64_t hi = static_cast<int64_t>(taskPrefix.size()) - 1;
    while (lo + 1 < hi) {
        int64_t mid = (lo + hi) / 2;
        if (taskPrefix[mid] <= t) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    b = lo;
    const int64_t rem = t - taskPrefix[b];
    const int64_t s2oCnt = S2oCount(info, b);
    int64_t nCh = (chunkW > 0) ? std::max<int64_t>(1, chunkCntB[static_cast<size_t>(b)]) : 1;
    const int64_t perN = s2oCnt * nCh;
    n = (perN > 0) ? (rem / perN) : 0;
    const int64_t r2 = (perN > 0) ? (rem % perN) : 0;
    if (chunkOrder != 0) {
        s2o = r2 / nCh;
        ck = r2 % nCh;
    } else {
        ck = r2 / s2oCnt;
        s2o = r2 % s2oCnt;
    }
}

inline uint64_t AlignUp(uint64_t v, uint64_t align)
{
    return (v + align - 1) & ~(align - 1);
}

inline uint64_t GetWorkspaceLayout(const FABInfo& info, uint64_t& dqOffset, uint64_t& dkOffset, uint64_t& dvOffset)
{
    uint64_t dqBytes = static_cast<uint64_t>(info.totalQ) * info.qHeads * info.headSize * sizeof(float);
    uint64_t dkBytes = static_cast<uint64_t>(info.totalKv) * info.kvHeads * info.headSize * sizeof(float);
    uint64_t dvBytes = static_cast<uint64_t>(info.totalKv) * info.kvHeads * info.headSize * sizeof(float);
    dqOffset = 0;
    dkOffset = AlignUp(dqBytes, FAB_GM_ALIGN);
    dvOffset = AlignUp(dkOffset + dkBytes, FAB_GM_ALIGN);
    return AlignUp(dvOffset + dvBytes, FAB_GM_ALIGN);
}

inline void BuildDetKvPart(
    const FABInfo& info, FABTilingData& tiling, const std::vector<int64_t>& bnS2Prefix,
    const std::vector<int64_t>& nChB, std::vector<int64_t>& partOff)
{
    auto& mc = tiling.multiCoreParams;
    auto& input = tiling.inputParams;
    const int64_t batch = info.batch;
    const int64_t coreNum = static_cast<int64_t>(mc.coreNum);
    const int64_t W = mc.chunkW;
    const int64_t order = mc.chunkOrder;
    const int64_t qh = info.qHeads;
    input.dkPartRows = 0;
    if (!info.detDkv || coreNum <= 0 || batch <= 0 || qh <= 0) {
        partOff.clear();
        return;
    }
    partOff.assign(static_cast<size_t>(coreNum * (batch + 1)), 0);
    std::vector<int64_t> maxS2(static_cast<size_t>(coreNum * batch), -1);
    for (int64_t k = 0; k < coreNum; ++k) {
        const int64_t beg = mc.blockStartIdx[k];
        const int64_t end = mc.blockEndIdx[k];
        int64_t b = 0;
        for (int64_t t = beg; t < end; ++t) {
            while (b + 1 < batch && t >= bnS2Prefix[static_cast<size_t>(b) + 1]) {
                ++b;
            }
            const int64_t s2c = std::max<int64_t>(1, S2oCount(info, b));
            const int64_t nCh = (W > 0) ? std::max<int64_t>(1, nChB[static_cast<size_t>(b)]) : 1;
            const int64_t perN = s2c * nCh;
            const int64_t r2 = (t - bnS2Prefix[static_cast<size_t>(b)]) % perN;
            int64_t s2o = 0, ck = 0;
            if (order != 0) {
                s2o = r2 / nCh;
                ck = r2 % nCh;
            } else {
                ck = r2 / s2c;
                s2o = r2 % s2c;
            }
            int64_t cb = 0, ce = 0;
            ChunkRange(info, b, s2o, W, ck, cb, ce);
            if (ce <= cb) {
                continue;
            }
            int64_t& m = maxS2[static_cast<size_t>(k * batch + b)];
            if (s2o > m) {
                m = s2o;
            }
        }
    }
    int64_t acc = 0;
    for (int64_t k = 0; k < coreNum; ++k) {
        for (int64_t b = 0; b < batch; ++b) {
            partOff[static_cast<size_t>(k * (batch + 1) + b)] = acc;
            const int64_t m = maxS2[static_cast<size_t>(k * batch + b)];
            if (m >= 0) {
                acc += std::min<int64_t>(S2oCount(info, b), m + 1) * FAB_OUTER_BLOCK;
            }
        }
        partOff[static_cast<size_t>(k * (batch + 1) + batch)] = acc;
    }
    const uint64_t rowBytes =
        static_cast<uint64_t>(info.kvHeads) * static_cast<uint64_t>(info.headSize) * sizeof(float);
    const uint64_t dqBytes = static_cast<uint64_t>(info.totalQ) * static_cast<uint64_t>(info.qHeads) *
                             static_cast<uint64_t>(info.headSize) * sizeof(float);
    const uint64_t partBytes = static_cast<uint64_t>(acc) * rowBytes;
    input.dqWorkSpaceOffset = 0;
    input.dkWorkSpaceOffset = AlignUp(dqBytes, FAB_GM_ALIGN);
    input.dvWorkSpaceOffset = input.dkWorkSpaceOffset + partBytes;
    input.workSpaceSize = AlignUp(input.dvWorkSpaceOffset + partBytes, FAB_GM_ALIGN);
    input.dkPartRows = static_cast<uint64_t>(acc);
}

inline int32_t GetDetTiling(
    const FABInfo& info, uint32_t blockDim, FABTilingData& tiling, std::vector<int64_t>& bnS2Prefix,
    std::vector<int64_t>* partOff = nullptr)
{
    auto& mc = tiling.multiCoreParams;
    const int32_t maxCore = static_cast<int32_t>(std::min<uint64_t>(blockDim, FAB_MAX_CORE_NUM));
    const int32_t minB = 2;
    const bool fullMask = (info.maskType == FAB_NO_MASK);
    const int64_t batch = info.batch;
    const int64_t qh = info.qHeads;

    std::vector<int64_t> cand;
    static const int64_t kC[] = {64, 48, 32, 24, 16, 12, 10, 8, 6, 4, 3, 2, 1};
    for (size_t i = 0; i < sizeof(kC) / sizeof(kC[0]); ++i) {
        if (fullMask && info.headSize <= 128 && kC[i] < 8) {
            continue;
        }
        cand.push_back(kC[i]);
    }

    struct DetGrp {
        int64_t beg;
        int64_t tasks;
        int64_t w;
    };
    struct DetSeg {
        int64_t beg;
        int64_t w;
        int64_t tasks;
    };
    struct DetCand {
        int64_t W;
        int64_t load;
        int64_t tasks;
        std::vector<DetSeg> segs;
    };

    std::vector<DetGrp> gs;
    std::vector<int64_t> nChB, pref;
    std::vector<DetCand> res;

    for (size_t ci = 0; ci < cand.size(); ++ci) {
        const int64_t W = cand[ci];
        nChB.assign(static_cast<size_t>(batch), 1);
        if (W > 0) {
            for (int64_t b = 0; b < batch; ++b) {
                nChB[static_cast<size_t>(b)] = std::max<int64_t>(1, CeilDiv(S1oCount(info, b), W));
            }
        }
        pref.assign(static_cast<size_t>(batch) + 1, 0);
        for (int64_t b = 0; b < batch; ++b) {
            pref[static_cast<size_t>(b) + 1] =
                pref[static_cast<size_t>(b)] + S2oCount(info, b) * qh * nChB[static_cast<size_t>(b)];
        }
        const int64_t nTasks = pref[static_cast<size_t>(batch)];
        if (nTasks <= 0) {
            continue;
        }
        gs.clear();
        for (int64_t b = 0; b < batch; ++b) {
            const int64_t s2c = S2oCount(info, b);
            const int64_t nC = nChB[static_cast<size_t>(b)];
            for (int64_t n = 0; n < qh; ++n) {
                if (fullMask) {
                    for (int64_t ck = 0; ck < nC; ++ck) {
                        DetGrp g;
                        g.beg = pref[static_cast<size_t>(b)] + (n * nC + ck) * s2c;
                        g.tasks = s2c;
                        int64_t cb = 0, ce = 0;
                        ChunkRange(info, b, 0, W, ck, cb, ce);
                        g.w = (ce - cb) * s2c;
                        gs.push_back(g);
                    }
                } else {
                    for (int64_t ck = 0; ck < nC; ++ck) {
                        DetGrp g;
                        g.beg = pref[static_cast<size_t>(b)] + (n * nC + ck) * s2c;
                        int64_t w = 0, live = 0;
                        for (int64_t s2o = 0; s2o < s2c; ++s2o) {
                            int64_t cb = 0, ce = 0;
                            ChunkRange(info, b, s2o, W, ck, cb, ce);
                            if (ce > cb) {
                                w += (ce - cb);
                                live++;
                            }
                        }
                        g.tasks = live;
                        g.w = w;
                        gs.push_back(g);
                    }
                }
            }
        }
        if (gs.empty()) {
            continue;
        }
        int32_t nCores = static_cast<int32_t>(std::min<int64_t>(maxCore, static_cast<int64_t>(gs.size())));
        nCores = static_cast<int32_t>(std::min<int64_t>(nCores, std::max<int64_t>(1, nTasks / minB)));
        nCores = std::max<int32_t>(nCores, 1);

        int64_t l = 0, h = 0;
        for (size_t i = 0; i < gs.size(); ++i) {
            l = std::max(l, gs[i].w);
            h += gs[i].w;
        }
        if (h <= l) {
            h = l + 1;
        }
        while (l < h) {
            const int64_t mid = l + (h - l) / 2;
            int32_t segs = 1;
            int64_t cur = 0, curT = 0;
            for (size_t i = 0; i < gs.size(); ++i) {
                if (curT > 0 && cur + gs[i].w > mid && curT >= minB) {
                    segs++;
                    cur = 0;
                    curT = 0;
                }
                cur += gs[i].w;
                curT += gs[i].tasks;
            }
            if (segs <= nCores) {
                h = mid;
            } else {
                l = mid + 1;
            }
        }
        DetCand dc;
        dc.W = W;
        {
            int64_t cur = 0, curT = 0, beg = gs[0].beg;
            for (size_t i = 0; i < gs.size(); ++i) {
                if (curT > 0 && cur + gs[i].w > l && curT >= minB) {
                    DetSeg s;
                    s.beg = beg;
                    s.w = cur;
                    s.tasks = curT;
                    dc.segs.push_back(s);
                    beg = gs[i].beg;
                    cur = 0;
                    curT = 0;
                }
                cur += gs[i].w;
                curT += gs[i].tasks;
            }
            DetSeg s;
            s.beg = beg;
            s.w = cur;
            s.tasks = curT;
            dc.segs.push_back(s);
        }
        while (dc.segs.size() > 1) {
            int32_t bad = -1;
            for (size_t k = 0; k < dc.segs.size(); ++k) {
                if (dc.segs[k].tasks < minB) {
                    bad = static_cast<int32_t>(k);
                    break;
                }
            }
            if (bad < 0) {
                break;
            }
            const size_t j = (bad > 0) ? static_cast<size_t>(bad) : 1u;
            DetSeg& a = dc.segs[j - 1];
            DetSeg& bb = dc.segs[j];
            a.w += bb.w;
            a.tasks += bb.tasks;
            dc.segs.erase(dc.segs.begin() + static_cast<long>(j));
        }
        dc.load = 0;
        dc.tasks = 0;
        for (size_t k = 0; k < dc.segs.size(); ++k) {
            dc.load = std::max(dc.load, dc.segs[k].w);
            dc.tasks += dc.segs[k].tasks;
        }
        res.push_back(dc);
    }

    if (res.empty()) {
        mc.chunkW = 0;
        mc.chunkOrder = 0;
        mc.chunkAlign = 0;
        mc.totalTasks = 0;
        mc.totalS2Blocks = 0;
        mc.totalValidBlocks = 0;
        nChB.assign(static_cast<size_t>(batch), 1);
        bnS2Prefix.assign(static_cast<size_t>(batch) + 1, 0);
        mc.coreNum = 2;
        mc.flatStride = 0;
        mc.blockStartIdx[0] = 0;
        mc.blockEndIdx[0] = 0;
        mc.bnAxisStartIdx[0] = 0;
        mc.sparseStartIdx[0] = 0;
        mc.blockStartIdx[1] = 0;
        mc.blockEndIdx[1] = 0;
        mc.bnAxisStartIdx[1] = 0;
        mc.sparseStartIdx[1] = 0;
        mc.blockStartIdx[2] = 0;
        mc.bnAxisStartIdx[2] = info.batch * info.qHeads;
        mc.sparseStartIdx[2] = 0;
        if (partOff != nullptr) {
            BuildDetKvPart(info, tiling, bnS2Prefix, nChB, *partOff);
        }
        return mc.coreNum;
    }

    size_t pick = 0;
    if (!fullMask) {
        constexpr double kTask = 0.3;
        double bestCost = -1.0;
        for (size_t i = 0; i < res.size(); ++i) {
            const double perCoreTasks =
                static_cast<double>(res[i].tasks) / static_cast<double>(std::max<size_t>(1, res[i].segs.size()));
            const double cost = static_cast<double>(res[i].load) + kTask * perCoreTasks;
            if (bestCost < 0.0 || cost < bestCost) {
                bestCost = cost;
                pick = i;
            }
        }
    } else {
        int64_t bestLoad = INT64_MAX;
        for (size_t i = 0; i < res.size(); ++i) {
            bestLoad = std::min(bestLoad, res[i].load);
        }
        for (size_t i = 0; i < res.size(); ++i) {
            if (bestLoad <= 0 || res[i].load <= bestLoad + bestLoad / 50) {
                pick = i;
                break;
            }
        }
    }

    const int64_t W = res[pick].W;
    nChB.assign(static_cast<size_t>(batch), 1);
    if (W > 0) {
        for (int64_t b = 0; b < batch; ++b) {
            nChB[static_cast<size_t>(b)] = std::max<int64_t>(1, CeilDiv(S1oCount(info, b), W));
        }
    }
    bnS2Prefix.assign(static_cast<size_t>(batch) + 1, 0);
    for (int64_t b = 0; b < batch; ++b) {
        bnS2Prefix[static_cast<size_t>(b) + 1] =
            bnS2Prefix[static_cast<size_t>(b)] + S2oCount(info, b) * qh * nChB[static_cast<size_t>(b)];
    }
    const int64_t nTasks = bnS2Prefix[static_cast<size_t>(batch)];
    int64_t totalF = 0, totalValid = 0;
    for (int64_t b = 0; b < batch; ++b) {
        totalF += S2oCount(info, b) * qh;
        const int64_t s1c = S1oCount(info, b);
        for (int64_t s1o = 0; s1o < s1c; ++s1o) {
            totalValid += ValidS2Count(info, b, s1o);
        }
    }
    totalValid *= qh;
    mc.chunkW = W;
    mc.chunkOrder = fullMask ? ChunkOrderFor(info, W) : 0;
    mc.chunkAlign = fullMask ? 0 : 1;
    mc.totalTasks = nTasks;
    mc.totalS2Blocks = totalF;
    mc.totalValidBlocks = totalValid;

    const int32_t used = static_cast<int32_t>(res[pick].segs.size());
    if (used <= 1) {
        mc.coreNum = 2;
        mc.flatStride = 0;
        mc.blockStartIdx[0] = 0;
        mc.blockEndIdx[0] = 0;
        mc.bnAxisStartIdx[0] = 0;
        mc.sparseStartIdx[0] = 0;
        mc.blockStartIdx[1] = 0;
        mc.blockEndIdx[1] = nTasks;
        mc.bnAxisStartIdx[1] = 0;
        mc.sparseStartIdx[1] = 0;
        mc.blockStartIdx[2] = nTasks;
        mc.bnAxisStartIdx[2] = info.batch * info.qHeads;
        mc.sparseStartIdx[2] = 0;
        if (partOff != nullptr) {
            BuildDetKvPart(info, tiling, bnS2Prefix, nChB, *partOff);
        }
        return 2;
    }
    mc.flatStride = 0;
    for (int32_t k = 0; k < used; ++k) {
        mc.blockStartIdx[k] = res[pick].segs[static_cast<size_t>(k)].beg;
        mc.blockEndIdx[k] = (k + 1 < used) ? res[pick].segs[static_cast<size_t>(k) + 1].beg : nTasks;
        mc.bnAxisStartIdx[k] = 0;
        mc.sparseStartIdx[k] = 0;
    }
    mc.coreNum = used;
    mc.blockStartIdx[used] = nTasks;
    mc.bnAxisStartIdx[used] = info.batch * info.qHeads;
    mc.sparseStartIdx[used] = 0;
    if (partOff != nullptr) {
        BuildDetKvPart(info, tiling, bnS2Prefix, nChB, *partOff);
    }
    return used;
}

inline int32_t GetTilingParam(
    const FABInfo& info, uint32_t blockDim, FABTilingData& tiling, std::vector<int64_t>& bnS2Prefix,
    std::vector<int64_t>* partOff = nullptr)
{
    auto& input = tiling.inputParams;
    input.batch = info.batch;
    input.qHeads = info.qHeads;
    input.kvHeads = info.kvHeads;
    input.gqa = info.qHeads / info.kvHeads;
    input.totalQ = info.totalQ;
    input.totalKv = info.totalKv;
    input.headSize = info.headSize;
    input.scaleValue = info.scaleValue;
    input.maskMinValue = info.maskMinValue;
    input.maskType = info.maskType;
    input.headSizeGroup = (info.headSize > 128) ? 1 : 0;
    input.dqWorkSpaceOffset = 0;
    input.dkWorkSpaceOffset = 0;
    input.dvWorkSpaceOffset = 0;
    input.dkPartRows = 0;
    input.workSpaceSize =
        GetWorkspaceLayout(info, input.dqWorkSpaceOffset, input.dkWorkSpaceOffset, input.dvWorkSpaceOffset);

    auto& mc = tiling.multiCoreParams;

    mc.chunkW = 0;
    mc.chunkOrder = 0;
    mc.chunkAlign = 0;

    if (info.deterministic) {
        return GetDetTiling(info, blockDim, tiling, bnS2Prefix, partOff);
    }

    int64_t chunkW = FAB_CHUNK_W_DEFAULT;
    if (info.headSize > 128) {
        chunkW = 0;
    }
    mc.chunkW = chunkW;
    mc.chunkOrder = ChunkOrderFor(info, chunkW);
    mc.chunkAlign = 0;
    std::vector<int64_t> chunkCntB(static_cast<size_t>(info.batch), 1);
    if (chunkW > 0) {
        for (int64_t b = 0; b < info.batch; ++b) {
            chunkCntB[static_cast<size_t>(b)] = std::max<int64_t>(1, CeilDiv(S1oCount(info, b), chunkW));
        }
    }

    bnS2Prefix.resize(info.batch + 1);
    bnS2Prefix[0] = 0;
    for (int64_t b = 0; b < info.batch; ++b) {
        bnS2Prefix[b + 1] = bnS2Prefix[b] + S2oCount(info, b) * info.qHeads * chunkCntB[static_cast<size_t>(b)];
    }
    int64_t totalOuterS2 = bnS2Prefix[info.batch];

    int64_t totalValid = 0;
    for (int64_t b = 0; b < info.batch; ++b) {
        int64_t s1oCnt = S1oCount(info, b);
        for (int64_t s1o = 0; s1o < s1oCnt; ++s1o) {
            totalValid += ValidS2Count(info, b, s1o);
        }
    }
    totalValid *= info.qHeads;

    const int64_t totalWeight = totalValid;

    int64_t totalF = 0;
    for (int64_t b = 0; b < info.batch; ++b) {
        totalF += S2oCount(info, b) * info.qHeads;
    }
    mc.totalS2Blocks = totalF;
    mc.totalValidBlocks = totalValid;
    mc.totalTasks = totalOuterS2;

    if (totalOuterS2 == 0) {
        mc.coreNum = 2;
        mc.flatStride = 0;
        mc.blockStartIdx[0] = 0;
        mc.blockEndIdx[0] = 0;
        mc.bnAxisStartIdx[0] = 0;
        mc.sparseStartIdx[0] = 0;
        mc.blockStartIdx[1] = 0;
        mc.blockEndIdx[1] = 0;
        mc.bnAxisStartIdx[1] = 0;
        mc.sparseStartIdx[1] = 0;
        mc.blockStartIdx[2] = 0;
        mc.bnAxisStartIdx[2] = info.batch * info.qHeads;
        mc.sparseStartIdx[2] = 0;
        return mc.coreNum;
    }
    int32_t maxCore = static_cast<int32_t>(std::min<uint64_t>(blockDim, FAB_MAX_CORE_NUM));
    int32_t minBlocksPerCore = 2;
    int32_t coreNum = static_cast<int32_t>(std::min<int64_t>(maxCore, totalOuterS2 / minBlocksPerCore));
    coreNum = std::max<int32_t>(coreNum, 1);

    if (coreNum == 1) {
        mc.coreNum = 2;
        mc.flatStride = 0;
        mc.blockStartIdx[0] = 0;
        mc.blockEndIdx[0] = 0;
        mc.bnAxisStartIdx[0] = 0;
        mc.sparseStartIdx[0] = 0;
        mc.blockStartIdx[1] = 0;
        mc.blockEndIdx[1] = totalOuterS2;
        mc.bnAxisStartIdx[1] = 0;
        mc.sparseStartIdx[1] = 0;
        mc.blockStartIdx[2] = totalOuterS2;
        mc.bnAxisStartIdx[2] = info.batch * info.qHeads;
        mc.sparseStartIdx[2] = 0;
        return 2;
    }

    std::vector<int64_t> fw;
    fw.reserve(static_cast<size_t>(totalOuterS2));
    int64_t wLo = 0;
    for (int64_t t = 0; t < totalOuterS2; ++t) {
        int64_t tb = 0, tn = 0, tc = 0, ts2o = 0;
        DecodeTask(info, bnS2Prefix, chunkCntB, chunkW, mc.chunkOrder, t, tb, tn, tc, ts2o);
        int64_t cb = 0, ce = 0;
        ChunkRange(info, tb, ts2o, chunkW, tc, cb, ce);
        const int64_t x = ce - cb;
        fw.push_back(x);
        wLo = std::max(wLo, x);
    }
    {
        int64_t wHi = totalWeight;
        while (wLo < wHi) {
            const int64_t mid = wLo + (wHi - wLo) / 2;
            int32_t segs = 1;
            int64_t cur = 0;
            bool ok = true;
            for (int64_t x : fw) {
                if (cur + x <= mid) {
                    cur += x;
                } else {
                    segs++;
                    cur = x;
                    if (segs > coreNum) {
                        ok = false;
                        break;
                    }
                }
            }
            if (ok) {
                wHi = mid;
            } else {
                wLo = mid + 1;
            }
        }
    }
    bool greedyBetter = false;
    const bool cutEligible =
        (info.qHeads == 1) && (info.maskType == FAB_NO_MASK || info.maskType == FAB_BAND_LEFT_UP_CAUSAL);
    if (cutEligible && totalWeight > 0 && coreNum > 1 && totalOuterS2 >= static_cast<int64_t>(coreNum) * 2) {
        std::vector<int64_t> cycW(static_cast<size_t>(coreNum), 0);
        int64_t flatSim = 0;
        for (int64_t x : fw) {
            cycW[static_cast<size_t>(flatSim % coreNum)] += x;
            flatSim++;
        }
        const int64_t cycMax = *std::max_element(cycW.begin(), cycW.end());
        const double delta = 0.01 * (static_cast<double>(totalWeight) / coreNum);
        greedyBetter = static_cast<double>(wLo) < static_cast<double>(cycMax) - delta;
    }
    std::vector<int64_t> cutEnd;
    {
        int64_t cur = 0;
        int32_t seg = 1;
        const int64_t nF = static_cast<int64_t>(fw.size());
        for (int64_t i = 0; i < nF; ++i) {
            if (cur + fw[i] > wLo && seg < coreNum) {
                cutEnd.push_back(i);
                cur = fw[i];
                seg++;
            } else {
                cur += fw[i];
            }
        }
        if (!cutEnd.empty() && nF - cutEnd.back() < 2) {
            cutEnd.pop_back();
        }
        for (int64_t i = static_cast<int64_t>(cutEnd.size()) - 1; i >= 1; --i) {
            const int64_t beg = cutEnd[i - 1];
            if (cutEnd[i] - beg < 2) {
                cutEnd.erase(cutEnd.begin() + static_cast<long>(i));
            }
        }
        if (!cutEnd.empty() && cutEnd[0] < 2) {
            cutEnd.erase(cutEnd.begin());
        }
    }
    const bool cutDropsCore = (static_cast<int32_t>(cutEnd.size()) + 1) < coreNum;
    const bool kStrideAssign = (!greedyBetter || cutDropsCore);
    if (kStrideAssign && totalOuterS2 >= static_cast<int64_t>(coreNum) * 2) {
        mc.flatStride = coreNum;
        for (int32_t k = 0; k < coreNum; ++k) {
            mc.blockStartIdx[k] = k;
            mc.blockEndIdx[k] = totalOuterS2;
            mc.bnAxisStartIdx[k] = 0;
            mc.sparseStartIdx[k] = 0;
        }
        mc.bnAxisStartIdx[coreNum] = info.batch * info.qHeads;
        mc.sparseStartIdx[coreNum] = 0;
        mc.blockStartIdx[coreNum] = totalOuterS2;
        mc.coreNum = coreNum;
        return mc.coreNum;
    }
    mc.flatStride = 0;

    int32_t curCore = 0;
    int64_t curWeight = 0;

    mc.blockStartIdx[0] = 0;
    mc.bnAxisStartIdx[0] = 0;
    mc.sparseStartIdx[0] = 0;

    for (int64_t flat = 0; flat < totalOuterS2; ++flat) {
        int64_t tb = 0, tn = 0, tc = 0, ts2o = 0;
        DecodeTask(info, bnS2Prefix, chunkCntB, chunkW, mc.chunkOrder, flat, tb, tn, tc, ts2o);
        if (curWeight > 0 && static_cast<int32_t>(cutEnd.size()) > curCore &&
            flat >= cutEnd[static_cast<size_t>(curCore)]) {
            mc.blockEndIdx[curCore] = flat;
            curCore++;
            mc.blockStartIdx[curCore] = flat;
            mc.bnAxisStartIdx[curCore] = tb * info.qHeads + tn;
            mc.sparseStartIdx[curCore] = ts2o;
            curWeight = 0;
        }
        curWeight += fw[static_cast<size_t>(flat)];
    }
    mc.blockEndIdx[curCore] = totalOuterS2;
    mc.coreNum = curCore + 1;
    mc.bnAxisStartIdx[mc.coreNum] = info.batch * info.qHeads;
    mc.sparseStartIdx[mc.coreNum] = 0;
    mc.blockStartIdx[mc.coreNum] = totalOuterS2;

    return mc.coreNum;
}

} // namespace FABTiling

#endif
