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

#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "fab_kernel.hpp"

#include "helper.hpp"

#include "fab_data_io.h"
#include "fab_tiling.h"

using namespace std;
using namespace Catlass::Gemm::Kernel;

static inline uint64_t FabFileSizeOf(const std::string& path)
{
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) {
        return UINT64_MAX;
    }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fclose(f);
    return (n < 0) ? UINT64_MAX : (uint64_t)n;
}

struct FabCaseInputs {
    fab_data_io::CaseMeta meta;
    std::vector<uint8_t> q, k, v, o, dO, lse, cuQ, cuKv;
};

static inline bool FabReadExact(
    const std::string& dataPath, const char* fname, std::vector<uint8_t>& buf, uint64_t size)
{
    buf.resize(size);
    const std::string p = dataPath + "/" + fname;
    if (!ReadFile(p, buf.data(), size)) {
        fprintf(stderr, "[FAB] read %s failed.\n", fname);
        return false;
    }
    const uint64_t actual = FabFileSizeOf(p);
    if (actual != size) {
        fprintf(
            stderr, "[FAB] read %s failed (size mismatch: file=%llu expect=%llu).\n", fname, (unsigned long long)actual,
            (unsigned long long)size);
        return false;
    }
    return true;
}

struct FabPaddedCase {
    fab_data_io::CaseMeta meta;
    std::vector<uint8_t> q, k, v, o, dO, lse;
    std::vector<int64_t> cuQ, cuKv;
    std::vector<uint8_t> cuQOrig, cuKvOrig;
    std::vector<int64_t> bnS2Prefix;
    std::vector<int64_t> partOff;
    FABTilingData tilingData{};
    int32_t usedCores = 0;
    int64_t tQ = 0, tKv = 0;
    uint64_t qSize = 0, kvSize = 0, lseSize = 0, cuSize = 0, prefixSize = 0, tilingSize = 0, wsSize = 0;
    uint64_t partOffSize = 0;
};

static inline void FabRejectQneqK(const fab_data_io::CaseMeta& meta, const char* detail)
{
    fflush(stdout);
    fprintf(
        stderr,
        "[FAB] ERROR: q != k detected (%s; totalQ=%lld totalKv=%lld)\n"
        "q != k (cross-attention / non-self-attention) is not supported by this sample;\n"
        "CUTLASS 77_blackwell_fmha supports it; see README known limitations\n",
        detail, (long long)meta.totalQ, (long long)meta.totalKv);
    fflush(stderr);
    exit(EXIT_FAILURE);
}

static inline void FabRejectBadGqa(const fab_data_io::CaseMeta& meta, const char* detail, const char* rule)
{
    fflush(stdout);
    fprintf(
        stderr,
        "[FAB] ERROR: %s (qHeads=%lld kvHeads=%lld);\n"
        "grouped-query attention requires %s.\n"
        "Use a divisible combination (e.g. kvHeads=1 or 2) or see README known limitations\n",
        detail, (long long)meta.qHeads, (long long)meta.kvHeads, rule);
    fflush(stderr);
    exit(EXIT_FAILURE);
}

static inline void FabRejectBadDtype(const fab_data_io::CaseMeta& meta)
{
    fflush(stdout);
    fprintf(
        stderr,
        "[FAB] ERROR: unsupported dtype '%s' (dtype field of shape_info.json);\n"
        "this sample only supports 'half' and 'bf16' (host elemSize is fixed at 2 bytes, any other\n"
        "dtype would be sized 2 bytes/elem and read out of bounds).\n"
        "Rejected before any device allocation and before any kernel launch\n",
        meta.dtype.empty() ? "<missing>" : meta.dtype.c_str());
    fflush(stderr);
    exit(EXIT_FAILURE);
}

static inline void FabRejectBadHeadSize(const fab_data_io::CaseMeta& meta)
{
    fflush(stdout);
    fprintf(
        stderr,
        "[FAB] ERROR: unsupported headSize %lld (headsize field of shape_info.json);\n"
        "this sample only instantiates headSize 64/128/192/256 (other values would fall through to\n"
        "the 256 template and read out of bounds).\n"
        "Rejected before any device allocation and before any kernel launch\n",
        (long long)meta.headSize);
    fflush(stderr);
    exit(EXIT_FAILURE);
}

static inline void FabRejectBadCuSeqlens(const fab_data_io::CaseMeta& meta, const char* detail)
{
    fflush(stdout);
    fprintf(
        stderr,
        "[FAB] ERROR: invalid cu_seqlens (%s); batch=%lld total_q=%lld total_kv=%lld\n"
        "requires: len(cu) == batch+1, cu[0] == 0, cu[batch] == total_{q,kv}, and cu[b] < cu[b+1]\n"
        "(strictly increasing / non-negative; empty segments are not supported).\n"
        "Rejected before any device allocation and before any kernel launch\n",
        detail, (long long)meta.batch, (long long)meta.totalQ, (long long)meta.totalKv);
    fflush(stderr);
    exit(EXIT_FAILURE);
}

static inline std::vector<int64_t> FabCuFromBytes(const std::vector<uint8_t>& raw)
{
    std::vector<int64_t> cu(raw.size() / sizeof(int64_t));
    if (!cu.empty()) {
        memcpy(cu.data(), raw.data(), cu.size() * sizeof(int64_t));
    }
    return cu;
}

static inline void FabCheckCuSeqlens(
    const fab_data_io::CaseMeta& meta, const std::vector<int64_t>& cuQ, const std::vector<int64_t>& cuKv)
{
    if (meta.batch <= 0 || meta.totalQ <= 0 || meta.totalKv <= 0) {
        FabRejectBadCuSeqlens(meta, "batch/total_q/total_kv must be positive");
    }
    if (cuQ.size() != (size_t)(meta.batch + 1) || cuKv.size() != (size_t)(meta.batch + 1)) {
        FabRejectBadCuSeqlens(meta, "len(cu_seqlens) != batch+1 (shape_info.json batch vs *_bin size)");
    }
    if (cuQ != meta.cuQ) {
        FabRejectBadCuSeqlens(meta, "cu_seqlens_q.bin != shape_info.json cu_seqlens (q)");
    }
    if (cuKv != meta.cuKv) {
        FabRejectBadCuSeqlens(meta, "cu_seqlens_kv.bin != shape_info.json cu_seqlens (kv)");
    }
    const int64_t total[2] = {meta.totalQ, meta.totalKv};
    const std::vector<int64_t>* cus[2] = {&cuQ, &cuKv};
    const char* names[2] = {"cu_seqlens_q", "cu_seqlens_kv"};
    for (int t = 0; t < 2; ++t) {
        const std::vector<int64_t>& cu = *cus[t];
        if (cu[0] != 0) {
            char why[128];
            snprintf(why, sizeof(why), "%s[0]=%lld != 0", names[t], (long long)cu[0]);
            FabRejectBadCuSeqlens(meta, why);
        }
        if (cu[meta.batch] != total[t]) {
            char why[160];
            snprintf(
                why, sizeof(why), "%s[batch]=%lld != total=%lld", names[t], (long long)cu[meta.batch],
                (long long)total[t]);
            FabRejectBadCuSeqlens(meta, why);
        }
        for (int64_t b = 0; b < meta.batch; ++b) {
            if (cu[b + 1] <= cu[b]) {
                char why[192];
                snprintf(
                    why, sizeof(why), "%s[%lld]=%lld <= %s[%lld]=%lld", names[t], (long long)(b + 1),
                    (long long)cu[b + 1], names[t], (long long)b, (long long)cu[b]);
                FabRejectBadCuSeqlens(meta, why);
            }
        }
    }
}

static inline bool LoadCaseInputs(const std::string& dataPath, FabCaseInputs& in)
{
    fab_data_io::CaseMeta& meta = in.meta;
    if (!fab_data_io::LoadMeta(dataPath, meta)) {
        fprintf(stderr, "[FAB] load meta from %s failed.\n", dataPath.c_str());
        return false;
    }
    if (meta.dtype != "half" && meta.dtype != "bf16") {
        FabRejectBadDtype(meta);
    }
    if (meta.headSize != HEAD_DIM_64 && meta.headSize != HEAD_DIM_128 && meta.headSize != HEAD_DIM_192 &&
        meta.headSize != HEAD_DIM_256) {
        FabRejectBadHeadSize(meta);
    }
    if (meta.batch <= 0 || meta.totalQ <= 0 || meta.totalKv <= 0) {
        FabRejectBadCuSeqlens(meta, "batch/total_q/total_kv must be positive");
    }
    if (meta.totalQ != meta.totalKv) {
        FabRejectQneqK(meta, "total_q != total_kv");
    }
    if (meta.qHeads <= 0) {
        FabRejectBadGqa(meta, "qHeads <= 0", "qHeads > 0 and 0 < kvHeads <= qHeads");
    }
    if (meta.kvHeads <= 0) {
        FabRejectBadGqa(meta, "kvHeads <= 0", "0 < kvHeads <= qHeads");
    }
    if (meta.kvHeads > meta.qHeads) {
        FabRejectBadGqa(meta, "kvHeads > qHeads", "0 < kvHeads <= qHeads");
    }
    if (meta.qHeads % meta.kvHeads != 0) {
        FabRejectBadGqa(meta, "qHeads % kvHeads != 0", "qHeads divisible by kvHeads");
    }
    printf(
        "[FAB] data=%s batch=%lld totalQ=%lld H=%lld qHeads=%lld kvHeads=%lld dtype=%s mask=%s scale=%.6f\n",
        dataPath.c_str(), (long long)meta.batch, (long long)meta.totalQ, (long long)meta.headSize,
        (long long)meta.qHeads, (long long)meta.kvHeads, meta.isBf16 ? "bf16" : "half", meta.causal ? "causal" : "none",
        meta.scale);

    const uint64_t elemSize = kElemBytes;
    const uint64_t qSizeOri = (uint64_t)meta.totalQ * meta.qHeads * meta.headSize * elemSize;
    const uint64_t kvSizeOri = (uint64_t)meta.totalKv * meta.kvHeads * meta.headSize * elemSize;
    const uint64_t lseSizeOri = (uint64_t)meta.totalQ * meta.qHeads * sizeof(float);
    const uint64_t cuSize = (uint64_t)(meta.batch + 1) * sizeof(int64_t);

    if (!FabReadExact(dataPath, "cu_seqlens_q.bin", in.cuQ, cuSize) ||
        !FabReadExact(dataPath, "cu_seqlens_kv.bin", in.cuKv, cuSize)) {
        return false;
    }
    if (in.cuQ.size() != in.cuKv.size() || memcmp(in.cuQ.data(), in.cuKv.data(), in.cuQ.size()) != 0) {
        FabRejectQneqK(meta, "cu_seqlens_q != cu_seqlens_kv");
    }
    const std::vector<int64_t> binCuQ = FabCuFromBytes(in.cuQ);
    const std::vector<int64_t> binCuKv = FabCuFromBytes(in.cuKv);
    FabCheckCuSeqlens(meta, binCuQ, binCuKv);

    const bool readOk =
        FabReadExact(dataPath, "q.bin", in.q, qSizeOri) && FabReadExact(dataPath, "k.bin", in.k, kvSizeOri) &&
        FabReadExact(dataPath, "v.bin", in.v, kvSizeOri) && FabReadExact(dataPath, "o.bin", in.o, qSizeOri) &&
        FabReadExact(dataPath, "d_o.bin", in.dO, qSizeOri) && FabReadExact(dataPath, "lse.bin", in.lse, lseSizeOri);
    if (!readOk) {
        return false;
    }
    return true;
}

static inline void BuildPaddedCase(
    const FabCaseInputs& in, uint32_t blockDim, FabPaddedCase& pc, bool deterministic = false)
{
    const fab_data_io::CaseMeta& meta = in.meta;
    const uint64_t elemSize = kElemBytes;
    pc.meta = meta;

    std::vector<int64_t> cuQP(meta.batch + 1, 0), cuKvP(meta.batch + 1, 0);
    bool needPad = false;
    for (int64_t b = 0; b < meta.batch; b++) {
        const int64_t lenQ = meta.cuQ[b + 1] - meta.cuQ[b];
        const int64_t lenKv = meta.cuKv[b + 1] - meta.cuKv[b];
        const int64_t lenQP = (lenQ + FAB_BLOCK_SIZE - 1) / FAB_BLOCK_SIZE * FAB_BLOCK_SIZE;
        const int64_t lenKvP = (lenKv + FAB_OUTER_BLOCK - 1) / FAB_OUTER_BLOCK * FAB_OUTER_BLOCK;
        if (lenQP != lenQ || lenKvP != lenKv) {
            needPad = true;
        }
        cuQP[b + 1] = cuQP[b] + lenQP;
        cuKvP[b + 1] = cuKvP[b] + lenKvP;
    }
    pc.tQ = cuQP[meta.batch];
    pc.tKv = cuKvP[meta.batch];

    FABTiling::FABInfo info{meta.batch,  meta.qHeads,  meta.kvHeads,
                            pc.tQ,       pc.tKv,       meta.headSize,
                            meta.scale,  meta.maskMin, meta.causal ? FAB_BAND_LEFT_UP_CAUSAL : FAB_NO_MASK,
                            cuQP.data(), cuKvP.data()};
    info.deterministic = deterministic;
    info.detDkv = deterministic;
    pc.usedCores =
        FABTiling::GetTilingParam(info, blockDim, pc.tilingData, pc.bnS2Prefix, info.detDkv ? &pc.partOff : nullptr);
    pc.partOffSize = (uint64_t)pc.partOff.size() * sizeof(int64_t);
    printf(
        "[tiling] pre-clamp blockDim=%u usedCores=%d totalOuterS2=%lld coreNum=%d tasks=%lld chunkW=%lld "
        "chunkOrder=%lld flatStride=%lld maskType=%u det=%d\n",
        blockDim, pc.usedCores, (long long)pc.tilingData.multiCoreParams.totalS2Blocks,
        pc.tilingData.multiCoreParams.coreNum, (long long)pc.tilingData.multiCoreParams.totalTasks,
        (long long)pc.tilingData.multiCoreParams.chunkW, (long long)pc.tilingData.multiCoreParams.chunkOrder,
        (long long)pc.tilingData.multiCoreParams.flatStride, (unsigned)pc.tilingData.inputParams.maskType,
        (int)deterministic);

    pc.qSize = (uint64_t)pc.tQ * meta.qHeads * meta.headSize * elemSize;
    pc.kvSize = (uint64_t)pc.tKv * meta.kvHeads * meta.headSize * elemSize;
    pc.lseSize = (uint64_t)pc.tQ * meta.qHeads * sizeof(float);
    pc.cuSize = (uint64_t)(meta.batch + 1) * sizeof(int64_t);
    pc.prefixSize = pc.cuSize;
    pc.tilingSize = sizeof(FABTilingData);
    pc.wsSize = pc.tilingData.inputParams.workSpaceSize;

    if (!needPad) {
        pc.q = in.q;
        pc.k = in.k;
        pc.v = in.v;
        pc.o = in.o;
        pc.dO = in.dO;
        pc.lse = in.lse;
        pc.cuQ = cuQP;
        pc.cuKv = cuKvP;
    } else {
        const uint64_t rowQ = (uint64_t)meta.qHeads * meta.headSize * elemSize;
        const uint64_t rowK = (uint64_t)meta.kvHeads * meta.headSize * elemSize;
        pc.q.assign(pc.qSize, 0);
        pc.o.assign(pc.qSize, 0);
        pc.dO.assign(pc.qSize, 0);
        pc.lse.assign(pc.lseSize, 0);
        pc.k.assign(pc.kvSize, 0);
        pc.v.assign(pc.kvSize, 0);
        const uint64_t lseRow = (uint64_t)meta.qHeads * sizeof(float);
        const auto padLseRow = [&](int64_t row) {
            for (int64_t h = 0; h < meta.qHeads; h++) {
                ((float*)pc.lse.data())[row * meta.qHeads + h] = 1e30f;
            }
        };
        for (int64_t b = 0; b < meta.batch; b++) {
            const int64_t len = meta.cuQ[b + 1] - meta.cuQ[b];
            for (int64_t t = 0; t < len; t++) {
                const int64_t src = meta.cuQ[b] + t, dst = cuQP[b] + t;
                fab_data_io::CopyBytes(&pc.q[dst * rowQ], rowQ, &in.q[src * rowQ], rowQ);
                fab_data_io::CopyBytes(&pc.o[dst * rowQ], rowQ, &in.o[src * rowQ], rowQ);
                fab_data_io::CopyBytes(&pc.dO[dst * rowQ], rowQ, &in.dO[src * rowQ], rowQ);
                fab_data_io::CopyBytes(&pc.lse[dst * lseRow], lseRow, &in.lse[src * lseRow], lseRow);
            }
            for (int64_t t = len; t < (cuQP[b + 1] - cuQP[b]); t++) {
                padLseRow(cuQP[b] + t);
            }
            const int64_t lenKv = meta.cuKv[b + 1] - meta.cuKv[b];
            for (int64_t t = 0; t < lenKv; t++) {
                const int64_t src = meta.cuKv[b] + t, dst = cuKvP[b] + t;
                fab_data_io::CopyBytes(&pc.k[dst * rowK], rowK, &in.k[src * rowK], rowK);
                fab_data_io::CopyBytes(&pc.v[dst * rowK], rowK, &in.v[src * rowK], rowK);
            }
        }
        pc.cuQ = cuQP;
        pc.cuKv = cuKvP;
    }
    pc.cuQOrig = in.cuQ;
    pc.cuKvOrig = in.cuKv;
}

inline void FabAllocMem(uint8_t** host, uint8_t** device, size_t size)
{
    ACL_CHECK(aclrtMallocHost(reinterpret_cast<void**>(host), size));
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(device), size, ACL_MEM_MALLOC_HUGE_FIRST));
}

inline void FabFreeMem(uint8_t* host, uint8_t* device)
{
    ACL_CHECK(aclrtFreeHost(host));
    ACL_CHECK(aclrtFree(device));
}

constexpr uint32_t kSyncMaxCores = FAB_MAX_CORE_NUM;
constexpr uint32_t kSyncMailboxOffset = 0x10000;
constexpr uint32_t kSyncMbVStride = 128;
constexpr uint32_t kSyncAivProgOffset = kSyncMailboxOffset + kSyncMaxCores * kSyncMbVStride;
constexpr uint32_t kSyncMbExitOffset = kSyncAivProgOffset + kSyncMaxCores * 64;
constexpr uint32_t kSyncSentinelOffset = kSyncMbExitOffset + kSyncMaxCores * 64;
constexpr uint32_t kSyncClearBytes = 0x5000;
constexpr uint32_t FAB_SYNC_BUF_BYTES = kSyncMailboxOffset + kSyncClearBytes;
constexpr uint32_t kSyncSentinelBytes = 4 * 0x40;
constexpr uint32_t kSyncSentinelLineBytes = 0x40;
constexpr uint32_t kDsMidBytesPerCore = 64 * 1024;
static_assert(kSyncMaxCores == FAB_MAX_CORE_NUM, "sync region is sized for the tiling core bound");
static_assert(
    kSyncAivProgOffset == 0x12000 && kSyncMbExitOffset == 0x13000 && kSyncSentinelOffset == 0x14000,
    "64-core sync layout must match fab_kernel.hpp (mbV @0x10000 / prog @0x12000 / mbExit @0x13000 / "
    "sentinel @0x14000)");
static_assert(kSyncMailboxOffset + kSyncClearBytes == FAB_SYNC_BUF_BYTES, "clear range must end at buffer end");
static_assert(kSyncSentinelOffset + kSyncSentinelBytes <= FAB_SYNC_BUF_BYTES, "sentinel must fit in sync buffer");
static_assert(
    kSyncMailboxOffset < kSyncAivProgOffset && kSyncAivProgOffset < kSyncMbExitOffset &&
        kSyncMbExitOffset < kSyncSentinelOffset,
    "sync slot order mbV < aivProg < mbExit < sentinel must match fab_kernel.hpp");

struct FabDeviceCase {
    uint8_t* q = nullptr;
    uint8_t* k = nullptr;
    uint8_t* v = nullptr;
    uint8_t* o = nullptr;
    uint8_t* dO = nullptr;
    uint8_t* lse = nullptr;
    uint8_t* cuQ = nullptr;
    uint8_t* cuKv = nullptr;
    uint8_t* cuQOrig = nullptr;
    uint8_t* cuKvOrig = nullptr;
    uint8_t* prefixHost = nullptr;
    uint8_t* prefix = nullptr;
    uint8_t* tilingHost = nullptr;
    uint8_t* tiling = nullptr;
    uint8_t* partOff = nullptr;
    uint8_t* workspace = nullptr;
    uint8_t* sync = nullptr;
    uint8_t* dq = nullptr;
    uint8_t* dk = nullptr;
    uint8_t* dv = nullptr;
    uint8_t* lseT = nullptr;
    uint8_t* dRowT = nullptr;
    bool lseTIsAlias = false;
    uint64_t syncSize = 0;

    ~FabDeviceCase()
    {
        Release();
    }

    void Release()
    {
        auto freeRaw = [](uint8_t*& p) {
            if (p != nullptr) {
                ACL_CHECK(aclrtFree(p));
                p = nullptr;
            }
        };
        freeRaw(q);
        freeRaw(k);
        freeRaw(v);
        freeRaw(o);
        freeRaw(dO);
        freeRaw(lse);
        freeRaw(cuQ);
        freeRaw(cuKv);
        freeRaw(cuQOrig);
        freeRaw(cuKvOrig);
        freeRaw(workspace);
        freeRaw(dq);
        freeRaw(dk);
        freeRaw(dv);
        freeRaw(sync);
        if (lseT != nullptr && !lseTIsAlias) {
            aclrtFree(lseT);
        }
        lseT = nullptr;
        freeRaw(dRowT);
        if (prefix != nullptr) {
            FabFreeMem(prefixHost, prefix);
            prefixHost = nullptr;
            prefix = nullptr;
        }
        if (tiling != nullptr) {
            FabFreeMem(tilingHost, tiling);
            tilingHost = nullptr;
            tiling = nullptr;
        }
        freeRaw(partOff);
    }

    static bool DevUp(const uint8_t* h, uint8_t*& d, uint64_t size, const char* tag)
    {
        if (aclrtMalloc((void**)&d, size, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            fprintf(stderr, "[FAB] malloc %s failed.\n", tag);
            return false;
        }
        ACL_CHECK(aclrtMemcpy(d, size, h, size, ACL_MEMCPY_HOST_TO_DEVICE));
        return true;
    }

    bool Upload(const FabPaddedCase& pc)
    {
        const fab_data_io::CaseMeta& meta = pc.meta;
        if (!DevUp(pc.q.data(), q, pc.qSize, "q") || !DevUp(pc.k.data(), k, pc.kvSize, "k") ||
            !DevUp(pc.v.data(), v, pc.kvSize, "v") || !DevUp(pc.o.data(), o, pc.qSize, "o") ||
            !DevUp(pc.dO.data(), dO, pc.qSize, "dO") || !DevUp(pc.lse.data(), lse, pc.lseSize, "lse") ||
            !DevUp((const uint8_t*)pc.cuQ.data(), cuQ, pc.cuSize, "cuQ") ||
            !DevUp((const uint8_t*)pc.cuKv.data(), cuKv, pc.cuSize, "cuKv")) {
            return false;
        }
        if (!DevUp(pc.cuQOrig.data(), cuQOrig, pc.cuSize, "cuQOrig") ||
            !DevUp(pc.cuKvOrig.data(), cuKvOrig, pc.cuSize, "cuKvOrig")) {
            return false;
        }

        FabAllocMem(&prefixHost, &prefix, pc.prefixSize);
        fab_data_io::CopyBytes(prefixHost, pc.prefixSize, pc.bnS2Prefix.data(), pc.prefixSize);
        ACL_CHECK(aclrtMemcpy(prefix, pc.prefixSize, prefixHost, pc.prefixSize, ACL_MEMCPY_HOST_TO_DEVICE));
        FabAllocMem(&tilingHost, &tiling, pc.tilingSize);
        fab_data_io::CopyBytes(tilingHost, pc.tilingSize, &pc.tilingData, pc.tilingSize);
        ACL_CHECK(aclrtMemcpy(tiling, pc.tilingSize, tilingHost, pc.tilingSize, ACL_MEMCPY_HOST_TO_DEVICE));
        if (pc.partOffSize > 0) {
            if (!DevUp((const uint8_t*)pc.partOff.data(), partOff, pc.partOffSize, "partOff")) {
                return false;
            }
        }

        if (aclrtMalloc((void**)(&workspace), pc.wsSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            fprintf(stderr, "[FAB] malloc workspace failed.\n");
            return false;
        }

        syncSize = FAB_SYNC_BUF_BYTES;
        if (aclrtMalloc((void**)(&sync), syncSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            fprintf(stderr, "[FAB] malloc sync buffer failed.\n");
            return false;
        }
        ACL_CHECK(aclrtMemset(sync, syncSize, 0, syncSize));
        if (aclrtMalloc((void**)(&dq), pc.qSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
            aclrtMalloc((void**)(&dk), pc.kvSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
            aclrtMalloc((void**)(&dv), pc.kvSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            fprintf(stderr, "[FAB] malloc outputs failed.\n");
            return false;
        }

        if (meta.qHeads != 1) {
            const uint64_t lseTSize = (uint64_t)pc.tQ * meta.qHeads * sizeof(float);
            if (aclrtMalloc((void**)&lseT, lseTSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
                fprintf(stderr, "[FAB] malloc lseT failed.\n");
                return false;
            }
        } else if (meta.qHeads == 1) {
            lseT = lse;
            lseTIsAlias = true;
        }

        {
            const uint64_t dRowSize = (uint64_t)pc.tQ * meta.qHeads * sizeof(float);
            if (aclrtMalloc((void**)&dRowT, dRowSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
                fprintf(stderr, "[FAB] malloc dRowT failed.\n");
                return false;
            }
        }
        return true;
    }
};

struct FabParamsBuf {
    uint8_t* host = nullptr;
    uint8_t* device = nullptr;
    size_t size = 0;
};
static FabParamsBuf g_paramsPreD, g_paramsPreLse, g_paramsFAB;
static FabParamsBuf g_dsMid;
static std::vector<FabParamsBuf> g_retiredParams;

static void EnsureParamsBuf(FabParamsBuf& buf, size_t size)
{
    if (buf.size >= size) {
        return;
    }
    if (buf.host != nullptr) {
        g_retiredParams.push_back(buf);
    }
    FabAllocMem(&buf.host, &buf.device, size);
    buf.size = size;
}

static void ReleaseParamsBufs()
{
    for (auto& p : g_retiredParams) {
        FabFreeMem(p.host, p.device);
    }
    g_retiredParams.clear();
    for (FabParamsBuf* p : {&g_paramsPreD, &g_paramsPreLse, &g_paramsFAB, &g_dsMid}) {
        if (p->host != nullptr) {
            FabFreeMem(p->host, p->device);
            p->host = nullptr;
            p->device = nullptr;
            p->size = 0;
        }
    }
}

static void LaunchPreLse(
    uint32_t blockDim, aclrtStream stream, void* lse, void* tiling, void* lseT, void* workspace, uint64_t wsSize)
{
    uint64_t hParams[20] = {0};
    hParams[5] = (uint64_t)lse;
    hParams[8] = (uint64_t)tiling;
    hParams[19] = (uint64_t)lseT;
    hParams[9] = (uint64_t)workspace;
    hParams[17] = wsSize;
    EnsureParamsBuf(g_paramsPreLse, sizeof(hParams));
    uint8_t* paramsHost = g_paramsPreLse.host;
    uint8_t* paramsDevice = g_paramsPreLse.device;
    fab_data_io::CopyBytes(paramsHost, sizeof(hParams), hParams, sizeof(hParams));
    ACL_CHECK(aclrtMemcpy(paramsDevice, sizeof(hParams), paramsHost, sizeof(hParams), ACL_MEMCPY_HOST_TO_DEVICE));
    FA950PreLse<<<blockDim, nullptr, stream>>>((GM_ADDR)paramsDevice);
}

template <class Dtype>
static void LaunchPreD(
    uint32_t blockDim, aclrtStream stream, void* o, void* dO, void* tiling, void* dRowT, uint32_t headDim)
{
    uint64_t hParams[20] = {0};
    hParams[3] = (uint64_t)o;
    hParams[4] = (uint64_t)dO;
    hParams[8] = (uint64_t)tiling;
    hParams[16] = (uint64_t)dRowT;
    EnsureParamsBuf(g_paramsPreD, sizeof(hParams));
    uint8_t* paramsHost = g_paramsPreD.host;
    uint8_t* paramsDevice = g_paramsPreD.device;
    fab_data_io::CopyBytes(paramsHost, sizeof(hParams), hParams, sizeof(hParams));
    ACL_CHECK(aclrtMemcpy(paramsDevice, sizeof(hParams), paramsHost, sizeof(hParams), ACL_MEMCPY_HOST_TO_DEVICE));
    if (headDim == HEAD_DIM_64) {
        FA950PreD<Dtype, HEAD_DIM_64><<<blockDim, nullptr, stream>>>((GM_ADDR)paramsDevice);
    } else if (headDim == HEAD_DIM_128) {
        FA950PreD<Dtype, HEAD_DIM_128><<<blockDim, nullptr, stream>>>((GM_ADDR)paramsDevice);
    } else if (headDim == HEAD_DIM_192) {
        FA950PreD<Dtype, HEAD_DIM_192><<<blockDim, nullptr, stream>>>((GM_ADDR)paramsDevice);
    } else {
        FA950PreD<Dtype, HEAD_DIM_256><<<blockDim, nullptr, stream>>>((GM_ADDR)paramsDevice);
    }
}

template <class Dtype>
static void LaunchMain(
    uint32_t headDim, bool mask, uint32_t blockDim, aclrtStream stream, void* q, void* k, void* v, void* o, void* dO,
    void* lse, void* cuQ, void* cuKv, void* tiling, void* bnS2Prefix, void* workspace, void* dq, void* dk, void* dv,
    void* sync, void* cuQOrig, void* cuKvOrig, void* lseT, void* dRowT, void* partOff = nullptr)
{
    uint32_t dsMidBytes = (uint32_t)blockDim * kDsMidBytesPerCore;
    EnsureParamsBuf(g_dsMid, dsMidBytes);
    uint8_t* dsMidDev = g_dsMid.device;
    uint64_t hParams[24];
    hParams[0] = (uint64_t)q;
    hParams[1] = (uint64_t)k;
    hParams[2] = (uint64_t)v;
    hParams[3] = (uint64_t)o;
    hParams[4] = (uint64_t)dO;
    hParams[5] = (uint64_t)lse;
    hParams[6] = (uint64_t)cuQ;
    hParams[7] = (uint64_t)cuKv;
    hParams[8] = (uint64_t)tiling;
    hParams[9] = (uint64_t)bnS2Prefix;
    hParams[10] = (uint64_t)workspace;
    hParams[11] = (uint64_t)dq;
    hParams[12] = (uint64_t)dk;
    hParams[13] = (uint64_t)dv;
    hParams[14] = (uint64_t)sync;
    hParams[15] = (uint64_t)dsMidDev;
    hParams[16] = (uint64_t)dRowT;
    hParams[17] = (uint64_t)cuQOrig;
    hParams[18] = (uint64_t)cuKvOrig;
    hParams[19] = (uint64_t)lseT;
    hParams[20] = (uint64_t)partOff;
    EnsureParamsBuf(g_paramsFAB, sizeof(hParams));
    uint8_t* paramsHost = g_paramsFAB.host;
    uint8_t* paramsDevice = g_paramsFAB.device;
    fab_data_io::CopyBytes(paramsHost, sizeof(hParams), hParams, sizeof(hParams));
    ACL_CHECK(aclrtMemcpy(paramsDevice, sizeof(hParams), paramsHost, sizeof(hParams), ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(
        aclrtMemsetAsync((void*)((uint8_t*)sync + kSyncMailboxOffset), kSyncClearBytes, 0, kSyncClearBytes, stream));
    ACL_CHECK(aclrtMemsetAsync((void*)dsMidDev, dsMidBytes, 0, dsMidBytes, stream));
#define FAB_LAUNCH(H, M) FA950Backward<Dtype, H, M><<<blockDim, nullptr, stream>>>((GM_ADDR)paramsDevice)

    if (headDim == HEAD_DIM_64) {
        if (mask) {
            FAB_LAUNCH(HEAD_DIM_64, true);
        } else {
            FAB_LAUNCH(HEAD_DIM_64, false);
        }
    } else if (headDim == HEAD_DIM_128) {
        if (mask) {
            FAB_LAUNCH(HEAD_DIM_128, true);
        } else {
            FAB_LAUNCH(HEAD_DIM_128, false);
        }
    } else if (headDim == HEAD_DIM_192) {
        if (mask) {
            FAB_LAUNCH(HEAD_DIM_192, true);
        } else {
            FAB_LAUNCH(HEAD_DIM_192, false);
        }
    } else {
        if (mask) {
            FAB_LAUNCH(HEAD_DIM_256, true);
        } else {
            FAB_LAUNCH(HEAD_DIM_256, false);
        }
    }
#undef FAB_LAUNCH
}

static inline void VerifyOutputs(
    const std::string& dataPath, const fab_data_io::CaseMeta& meta, uint8_t* dqDevice, uint8_t* dkDevice,
    uint8_t* dvDevice)
{
    const uint64_t dqB = (uint64_t)meta.totalQ * meta.qHeads * meta.headSize * kElemBytes;
    const uint64_t dkvB = (uint64_t)meta.totalKv * meta.kvHeads * meta.headSize * kElemBytes;
    std::vector<uint8_t> dqOut(dqB), dkOut(dkvB), dvOut(dkvB);
    ACL_CHECK(aclrtMemcpy(dqOut.data(), dqB, dqDevice, dqB, ACL_MEMCPY_DEVICE_TO_HOST));
    ACL_CHECK(aclrtMemcpy(dkOut.data(), dkvB, dkDevice, dkvB, ACL_MEMCPY_DEVICE_TO_HOST));
    ACL_CHECK(aclrtMemcpy(dvOut.data(), dkvB, dvDevice, dkvB, ACL_MEMCPY_DEVICE_TO_HOST));
    std::vector<uint8_t> gDq(dqB), gDk(dkvB), gDv(dkvB);
    const uint64_t gDqSize = FabFileSizeOf(dataPath + "/golden_dq.bin");
    const uint64_t gDkSize = FabFileSizeOf(dataPath + "/golden_dk.bin");
    const uint64_t gDvSize = FabFileSizeOf(dataPath + "/golden_dv.bin");
    bool okDq = (gDqSize == dqB) && ReadFile(dataPath + "/golden_dq.bin", gDq.data(), dqB);
    bool okDk = (gDkSize == dkvB) && ReadFile(dataPath + "/golden_dk.bin", gDk.data(), dkvB);
    bool okDv = (gDvSize == dkvB) && ReadFile(dataPath + "/golden_dv.bin", gDv.data(), dkvB);
    int badPost = 0;
    double maxPost = 0.0;
    auto cmpHalf = [&](const std::vector<uint8_t>& dev, const std::vector<uint8_t>& gold, const char* tag) {
        int64_t n = (int64_t)dev.size() / kElemBytes;
        int64_t badC = 0;
        double mare = 0.0, mereSum = 0.0, rmseSum = 0.0;
        int64_t smallErrCnt = 0;
        const double tol = meta.isBf16 ? 0.05 : 0.01;
        const double smallThr = meta.isBf16 ? 0.00390625 : 0.00048828125;
        const double smallErr = smallThr * tol;
        for (int64_t i = 0; i < n; ++i) {
            float d = meta.isBf16 ? (float)fab_data_io::Bf16ToFloat(((const uint16_t*)dev.data())[i]) :
                                    (float)fab_data_io::HalfToFloat(((const uint16_t*)dev.data())[i]);
            float g = meta.isBf16 ? (float)fab_data_io::Bf16ToFloat(((const uint16_t*)gold.data())[i]) :
                                    (float)fab_data_io::HalfToFloat(((const uint16_t*)gold.data())[i]);
            double a = std::fabs((double)d - g);
            maxPost = std::max(maxPost, a);
            if (a > tol + tol * std::fabs(g)) {
                badC++;
                if (badC <= 3) {
                    const bool isDq = (tag[0] == 'd' && tag[1] == 'q');
                    const int64_t rowSpan = meta.headSize * (isDq ? meta.qHeads : meta.kvHeads);
                    printf(
                        "    [bad-sample] %s bad#%lld idx=%lld (row=%lld col=%lld) got=%.5f ref=%.5f got/ref=%.4f\n",
                        tag, (long long)badC, (long long)i, (long long)(i / rowSpan), (long long)(i % rowSpan),
                        (double)d, (double)g, (double)d / ((double)g + 1e-9));
                }
            }
            double r = a / (std::fabs(g) + 1e-7);
            mare = std::max(mare, r);
            mereSum += r;
            rmseSum += a * a;
            if (std::fabs(g) < smallThr && a > smallErr) {
                smallErrCnt++;
            }
        }
        badPost += (int)badC;
        double mere = mereSum / (double)n;
        double rmse = std::sqrt(rmseSum / (double)n);
        printf(
            "  [verify] %s: max_abs_err=%.3e bad=%lld/%lld MARE=%.3e MERE=%.3e RMSE=%.3e smallValErrCnt=%lld\n", tag,
            maxPost, (long long)badC, (long long)n, mare, mere, rmse, (long long)smallErrCnt);
    };
    if (okDq) {
        cmpHalf(dqOut, gDq, "dq");
    }
    if (okDk) {
        cmpHalf(dkOut, gDk, "dk");
    }
    if (okDv) {
        cmpHalf(dvOut, gDv, "dv");
    }
    if (!(okDq && okDk && okDv)) {
        printf("[verify] RESULT: SKIP (golden incomplete:");
        auto miss = [&](const char* tag, bool ok, uint64_t sz, uint64_t expect) {
            if (ok) {
                return;
            }
            if (sz == UINT64_MAX) {
                printf(" %s=missing", tag);
            } else if (sz == expect) {
                printf(" %s=read-failed", tag);
            } else {
                printf(" %s=size %llu!=%llu", tag, (unsigned long long)sz, (unsigned long long)expect);
            }
        };
        miss("dq", okDq, gDqSize, dqB);
        miss("dk", okDk, gDkSize, dkvB);
        miss("dv", okDv, gDvSize, dkvB);
        printf(" - verify NOT performed)\n");
    } else {
        printf("[verify] RESULT: %s\n", badPost == 0 ? "PASS" : "FAIL");
    }
}

struct Options {
    string dataPath;
    int32_t deviceId = 0;
    int32_t coreNum = 0;
    bool noVerify = false;
    string casesFile;
    bool deterministic = false;

    static constexpr auto HELPER =
        "Usage: fab <data_dir> [--device N] [--core-num N] [--no-verify] [--cases-file LIST] "
        "[--deterministic]\n";

    int Parse(int argc, const char** argv)
    {
        if (argc < 2) {
            fprintf(stderr, HELPER);
            return -1;
        }
        dataPath = argv[1];
        int i = 2;
        while (i < argc) {
            string flag = argv[i];
            if (flag == "--device" && i + 1 < argc) {
                deviceId = atoi(argv[++i]);
            } else if (flag == "--core-num" && i + 1 < argc) {
                coreNum = atoi(argv[++i]);
                if (coreNum <= 0) {
                    fprintf(stderr, "[FAB] --core-num expects a positive integer, got %s\n", argv[i]);
                    return -1;
                }
            } else if (flag == "--no-verify") {
                noVerify = true;
            } else if (flag == "--cases-file" && i + 1 < argc) {
                casesFile = string(argv[++i]);
            } else if (flag == "--deterministic") {
                deterministic = true;
            } else {
                fprintf(stderr, "[FAB] unknown option: %s\n", flag.c_str());
                fprintf(stderr, HELPER);
                return -1;
            }
            ++i;
        }
        return 0;
    }
};

static inline bool FabCheckSpinFail(void* sync)
{
    if (sync == nullptr) {
        return true;
    }
    uint8_t mark[kSyncSentinelBytes] = {0};
    const aclError e =
        aclrtMemcpy(mark, sizeof(mark), (uint8_t*)sync + kSyncSentinelOffset, sizeof(mark), ACL_MEMCPY_DEVICE_TO_HOST);
    if (e != ACL_SUCCESS) {
        fprintf(stderr, "  [spin] marker read failed acl=0x%x\n", (unsigned)e);
        return true;
    }
    const int32_t exitCode = *reinterpret_cast<const int32_t*>(mark);
    const int32_t aicErr = *reinterpret_cast<const int32_t*>(mark + kSyncSentinelLineBytes);
    const int32_t aivErr = *reinterpret_cast<const int32_t*>(mark + 2 * kSyncSentinelLineBytes);
    const int32_t diag = *reinterpret_cast<const int32_t*>(mark + 3 * kSyncSentinelLineBytes);
    if (exitCode == 0 && aicErr == 0 && aivErr == 0) {
        if (diag != 0) {
            printf("  [spin] diag=%d\n", diag);
        }
        return true;
    }
    fprintf(
        stderr, "  [spin] FAIL-FAST exit=0x%x aic=0x%x aiv=0x%x diag=%d\n", (unsigned)exitCode, (unsigned)aicErr,
        (unsigned)aivErr, diag);
    return false;
}

static bool gSyncFailed = false;
static constexpr int kSyncFailureExitCode = 3;

static inline bool SyncStreamOrFail(aclrtStream stream, const char* where)
{
    const aclError se = aclrtSynchronizeStream(stream);
    if (se == ACL_SUCCESS) {
        return true;
    }
    fprintf(
        stderr, "[FATAL] %s: aclrtSynchronizeStream failed (acl=0x%x/%d), aborting stream\n", where, (unsigned)se,
        (int)se);
    const aclError ae = aclrtStreamAbort(stream);
    if (ae != ACL_SUCCESS) {
        fprintf(stderr, "[FATAL] aclrtStreamAbort(stream) failed (acl=0x%x/%d)\n", (unsigned)ae, (int)ae);
    }
    gSyncFailed = true;
    return false;
}

static bool RunOne(
    const Options& options, const string& dataPath, uint32_t blockDim, aclrtStream stream, uint32_t aicCoreNum)
{
    FabCaseInputs in;
    if (!LoadCaseInputs(dataPath, in)) {
        return false;
    }

    FabPaddedCase pc;
    BuildPaddedCase(in, blockDim, pc, options.deterministic);
    if (pc.usedCores > 0) {
        const uint32_t target = (uint32_t)pc.usedCores > 2u ? (uint32_t)pc.usedCores : 2u;
        blockDim = target;
    }
    if (pc.usedCores <= 0 || blockDim != (uint32_t)pc.usedCores) {
        fprintf(
            stderr, "[FAB] ERROR: launch blockDim=%u != tiling usedCores=%d; full-core SyncAll needs one wave\n",
            blockDim, pc.usedCores);
        return false;
    }

    FabDeviceCase dev;
    if (!dev.Upload(pc)) {
        return false;
    }
    printf(
        "[FAB] blockDim=%u (aic=%u) workspace=%llu bytes dkPartRows=%llu partOff=%llu B\n", blockDim, aicCoreNum,
        (unsigned long long)pc.wsSize, (unsigned long long)pc.tilingData.inputParams.dkPartRows,
        (unsigned long long)pc.partOffSize);
    const uint32_t headDim = (uint32_t)in.meta.headSize;
    if (in.meta.isBf16) {
        LaunchPreD<bfloat16_t>(blockDim, stream, dev.o, dev.dO, dev.tiling, dev.dRowT, headDim);
    } else {
        LaunchPreD<half>(blockDim, stream, dev.o, dev.dO, dev.tiling, dev.dRowT, headDim);
    }
    LaunchPreLse(blockDim, stream, dev.lse, dev.tiling, dev.lseT, dev.workspace, pc.wsSize);

    auto t0 = chrono::steady_clock::now();
    if (in.meta.isBf16) {
        LaunchMain<bfloat16_t>(
            headDim, in.meta.causal, blockDim, stream, dev.q, dev.k, dev.v, dev.o, dev.dO, dev.lse, dev.cuQ, dev.cuKv,
            dev.tiling, dev.prefix, dev.workspace, dev.dq, dev.dk, dev.dv, dev.sync, dev.cuQOrig, dev.cuKvOrig,
            dev.lseT, dev.dRowT, dev.partOff);
    } else {
        LaunchMain<half>(
            headDim, in.meta.causal, blockDim, stream, dev.q, dev.k, dev.v, dev.o, dev.dO, dev.lse, dev.cuQ, dev.cuKv,
            dev.tiling, dev.prefix, dev.workspace, dev.dq, dev.dk, dev.dv, dev.sync, dev.cuQOrig, dev.cuKvOrig,
            dev.lseT, dev.dRowT, dev.partOff);
    }
    {
        if (!SyncStreamOrFail(stream, "single-run")) {
            return false;
        }
        auto t1 = chrono::steady_clock::now();
        printf("  [timing] kernel time = %.3f ms\n", chrono::duration<double, milli>(t1 - t0).count());
        if (!FabCheckSpinFail(dev.sync)) {
            return false;
        }
    }

    if (options.noVerify) {
        printf("  [verify] SKIPPED (--no-verify)\n");
    } else {
        VerifyOutputs(dataPath, in.meta, dev.dq, dev.dk, dev.dv);
    }
    return true;
}

int Run(const Options& options)
{
    aclrtStream stream{nullptr};
    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(options.deviceId));
    ACL_CHECK(aclrtCreateStream(&stream));

    int64_t aicFromAcl = 0;
    const aclError aicErr = aclrtGetDeviceInfo(options.deviceId, ACL_DEV_ATTR_AICORE_CORE_NUM, &aicFromAcl);
    uint32_t aicCoreNum = 0;
    if (aicErr == ACL_SUCCESS && aicFromAcl > 0) {
        aicCoreNum = (uint32_t)aicFromAcl;
    } else {
        aicCoreNum = (uint32_t)platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
        fprintf(
            stderr, "[FAB] warn: aclrtGetDeviceInfo(AICORE_CORE_NUM) failed (acl=0x%x/%d), fallback platform AIC=%u\n",
            (unsigned)aicErr, (int)aicErr, aicCoreNum);
    }
    if (aicCoreNum == 0) {
        fprintf(stderr, "[FAB] ERROR: cannot determine the physical AIC core number; refusing an unbounded launch\n");
        return EXIT_FAILURE;
    }
    const uint32_t requestedCores = (options.coreNum > 0) ? (uint32_t)options.coreNum : aicCoreNum;
    uint32_t blockDim = min(requestedCores, aicCoreNum);
    blockDim = min(blockDim, FAB_MAX_CORE_NUM);
    blockDim = max(blockDim, 1u);
    printf(
        "[FAB] core-num: requested=%u physical_aic=%u -> blockDim=%u (tiling cap=%u)\n", requestedCores, aicCoreNum,
        blockDim, FAB_MAX_CORE_NUM);

    int caseExitCode = 0;
    if (options.casesFile.empty()) {
        if (!RunOne(options, options.dataPath, blockDim, stream, (uint32_t)aicCoreNum)) {
            fflush(stdout);
            fprintf(stderr, "[FAB] single-case run failed: %s\n", options.dataPath.c_str());
            fflush(stderr);
            caseExitCode = EXIT_FAILURE;
        }
    } else {
        ifstream cf(options.casesFile.c_str());
        if (!cf) {
            fprintf(stderr, "[batch] cannot open cases file: %s\n", options.casesFile.c_str());
        } else {
            string line;
            int n = 0, nOk = 0;
            while (getline(cf, line)) {
                if (line.empty() || line[0] == '#') {
                    continue;
                }
                string dp = line;
                const size_t sp = dp.find_first_of(" \t");
                if (sp != string::npos) {
                    dp.resize(sp);
                }
                if (dp.empty()) {
                    continue;
                }
                const bool ok = RunOne(options, dp, blockDim, stream, (uint32_t)aicCoreNum);
                ++n;
                nOk += ok ? 1 : 0;
                printf("[batch] %d %s res=%s\n", n, dp.c_str(), ok ? "OK" : "FAIL");
                fflush(stdout);
                if (gSyncFailed) {
                    fprintf(stderr, "[batch] aborting: stream sync failed\n");
                    break;
                }
            }
            printf("[batch] done: %d/%d OK\n", nOk, n);
        }
    }

    if (gSyncFailed) {
        fprintf(stderr, "[FATAL] stream sync failed, skip destroy/reset to keep the exit bounded\n");
        fflush(stderr);
        return kSyncFailureExitCode;
    }
    ACL_CHECK(aclrtDestroyStream(stream));
    ReleaseParamsBufs();
    ACL_CHECK(aclrtResetDevice(options.deviceId));
    ACL_CHECK(aclFinalize());
    return caseExitCode;
}

int main(int argc, const char** argv)
{
    Options options;
    if (options.Parse(argc, argv) != 0) {
        return -1;
    }
    return Run(options);
}
