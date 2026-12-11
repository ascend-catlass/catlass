/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file ascend950_fmha_backward.cpp
 * @brief tests/optest prebuilt entry for example 105_ascend950_fmha_backward.
 *
 * The example kernel (fab_kernel.hpp) and its host tiling (fab_tiling.h) are
 * compiled into a single ASC translation unit and exposed through
 * CatlassKernel::Ascend950FmhaBackward (declared in
 * include/catlass_kernel_prebuilt.h). Both headers are included straight from
 * examples/105_ascend950_fmha_backward (see CMakeLists.txt), so there is no
 * local copy that could drift from the example.
 *
 * Launch sequence, identical to the example host (examples/105/fab.cpp):
 *   FA950PreD     -- D = rowsum(dO * O), once per call (D is loop invariant)
 *   FA950PreLse   -- zero the fp32 workspace and transpose LSE
 *   FA950Backward -- main kernel with merged Post (dQ/dK/dV)
 *
 * Host padding is performed here, exactly like the example host
 * (examples/105_ascend950_fmha_backward/fab.cpp, BuildPaddedCase): every
 * per-batch Q/KV length is rounded up to FAB_BLOCK_SIZE (128), the Q/K/V/O/dO
 * tail rows are zero-filled and the LSE tail rows are set to 1e30 (so the
 * kernel's padding columns evaluate to P_pad = exp(0 - 1e30) = 0). The padded
 * prefix sums drive the host tiling. The caller's unpadded prefix sums are still
 * handed to the main kernel (kp[17]/kp[18] = cuSeqlens*Orig): the merged Post
 * maps dQ/dK/dV back to the original token layout with them, and the tail-block
 * padding-column zeroing reads the real per-block s2 length from them.
 */
#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#include <acl/acl.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "catlass_kernel_prebuilt.h"

// fab_kernel.hpp must precede the host tiling helper: it pulls in kernel_operator.h
// (AscendC device API) that the launch code below depends on.
#include "fab_kernel.hpp"
#include "fab_tiling.h"

using namespace Catlass::Gemm::Kernel;

namespace CatlassKernel {
namespace {

// Cross-core synchronisation buffer (example 105 fab.cpp): V counter mailbox at
// 0x10000, AIV progress at 0x12000, exit mailbox at 0x13000, sentinels at 0x14000.
// The whole [0x10000, 0x15000) region is cleared before every launch.
constexpr uint32_t FAB_SYNC_BUF_BYTES = 0x15000; // must cover the kernel's 64-core sync region [0x10000, 0x15000)
// Per-core dS/P staging buffer consumed by the main kernel.
constexpr uint32_t FAB_DSMID_BYTES_PER_CORE = 64 * 1024;

// Every ACL call of this entry goes through this macro: print the raw aclError,
// record which stage failed in *failPtr and return false. The void ABI has no
// other way to report a failure, so a printf-only form used to let the entry
// return "successfully" after a failed upload or memset. The failure sink is an
// argument, so the macro body never names a variable of the caller.
#define FAB_ENTRY_ACL_CHECK(status, stage, failPtr)                                      \
    do {                                                                                 \
        aclError _fabEntryError = (status);                                              \
        if (_fabEntryError != ACL_ERROR_NONE) {                                          \
            std::cerr << "[105_ascend950_fmha_backward] " << __FILE__ << ":" << __LINE__ \
                      << " aclError:" << _fabEntryError << std::endl;                    \
            *(failPtr) = (stage);                                                        \
            return false;                                                                \
        }                                                                                \
    } while (0)

/**
 * @brief Device/host buffers owned by one Ascend950FmhaBackward call.
 */
struct FabEntryBuffers {
    uint8_t* tilingHost = nullptr;
    uint8_t* tiling = nullptr;
    uint8_t* prefixHost = nullptr; // bnS2Prefix staging (pinned)
    uint8_t* prefix = nullptr;
    // One parameter pack per launch kind: reusing a single staging buffer would let
    // the host overwrite a pack while an earlier H2D copy / kernel still reads it.
    struct ParamPack {
        uint8_t* host = nullptr;
        uint8_t* device = nullptr;
        size_t size = 0;
    };
    ParamPack preD;
    ParamPack preLse;
    ParamPack main;
    uint8_t* partOff = nullptr;
    uint8_t* workspace = nullptr;
    uint8_t* sync = nullptr;
    uint8_t* lseT = nullptr;
    uint8_t* dRowT = nullptr;
    uint8_t* dsMid = nullptr;
    // Host-padded copies of the TND inputs (see BuildPaddedInputs). Every one of
    // them stays nullptr when the caller's tensors are already 128-aligned, and
    // the kernel then reads the caller's memory in place.
    uint8_t* qPad = nullptr;
    uint8_t* kPad = nullptr;
    uint8_t* vPad = nullptr;
    uint8_t* oPad = nullptr;
    uint8_t* doPad = nullptr;
    uint8_t* lsePad = nullptr;
    uint8_t* cuQPad = nullptr;
    uint8_t* cuKvPad = nullptr;
    uint8_t* cuQOrig = nullptr;
    uint8_t* cuKvOrig = nullptr;
    uint8_t* lsePadHost = nullptr; // pinned staging, [maxPadRows][qHeads] = 1e30

    ~FabEntryBuffers()
    {
        Release();
    }

    void Release()
    {
        auto freeDevice = [](uint8_t*& p) {
            if (p != nullptr) {
                (void)aclrtFree(p);
                p = nullptr;
            }
        };
        ReleasePack(preD);
        ReleasePack(preLse);
        ReleasePack(main);
        freeDevice(tiling);
        freeDevice(prefix);
        freeDevice(partOff);
        freeDevice(workspace);
        freeDevice(sync);
        freeDevice(lseT);
        freeDevice(dRowT);
        freeDevice(dsMid);
        freeDevice(qPad);
        freeDevice(kPad);
        freeDevice(vPad);
        freeDevice(oPad);
        freeDevice(doPad);
        freeDevice(lsePad);
        freeDevice(cuQPad);
        freeDevice(cuKvPad);
        freeDevice(cuQOrig);
        freeDevice(cuKvOrig);
        if (lsePadHost != nullptr) {
            (void)aclrtFreeHost(lsePadHost);
            lsePadHost = nullptr;
        }
        if (tilingHost != nullptr) {
            (void)aclrtFreeHost(tilingHost);
            tilingHost = nullptr;
        }
        if (prefixHost != nullptr) {
            (void)aclrtFreeHost(prefixHost);
            prefixHost = nullptr;
        }
    }

    static void ReleasePack(ParamPack& pack)
    {
        if (pack.device != nullptr) {
            (void)aclrtFree(pack.device);
            pack.device = nullptr;
        }
        if (pack.host != nullptr) {
            (void)aclrtFreeHost(pack.host);
            pack.host = nullptr;
        }
        pack.size = 0;
    }

    bool AllocHostDevice(uint8_t** host, uint8_t** device, size_t size)
    {
        if (size == 0) {
            size = sizeof(uint64_t);
        }
        if (aclrtMallocHost(reinterpret_cast<void**>(host), size) != ACL_SUCCESS) {
            return false;
        }
        if (aclrtMalloc(reinterpret_cast<void**>(device), size, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            (void)aclrtFreeHost(*host);
            *host = nullptr;
            return false;
        }
        return true;
    }

    bool AllocDevice(uint8_t** device, size_t size)
    {
        if (size == 0) {
            size = sizeof(uint64_t);
        }
        return aclrtMalloc(reinterpret_cast<void**>(device), size, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS;
    }

    // Allocate one parameter pack exactly once, before any launch of that kind.
    bool PreparePack(ParamPack& pack, size_t size)
    {
        if (pack.size >= size) {
            return true;
        }
        ReleasePack(pack);
        if (!AllocHostDevice(&pack.host, &pack.device, size)) {
            return false;
        }
        pack.size = size;
        return true;
    }

    // Pack the kernel parameter array on the host and stage it to GM. A pack that
    // is too small or an H2D copy that fails makes the caller return false: the
    // launch must not proceed with a stale parameter block.
    bool UploadParams(
        ParamPack& pack, const uint64_t* hParams, size_t size, aclrtStream stream, const char* stage,
        std::string* failStage)
    {
        if (pack.size < size) {
            std::cerr << "[105_ascend950_fmha_backward] " << stage << ": parameter pack holds " << pack.size
                      << " bytes, needs " << size << std::endl;
            *failStage = stage;
            return false;
        }
        std::memcpy(pack.host, hParams, size);
        FAB_ENTRY_ACL_CHECK(
            aclrtMemcpyAsync(pack.device, size, pack.host, size, ACL_MEMCPY_HOST_TO_DEVICE, stream), stage, failStage);
        return true;
    }

    // Materialise the host-padded TND inputs, mirroring example 105's
    // BuildPaddedCase (examples/105_ascend950_fmha_backward/fab.cpp):
    //   * Q/K/V/O/dO rows outside every batch's real range stay zero (the zero
    //     K/V tail rows are what makes the kernel's P/dS padding columns
    //     harmless),
    //   * LSE tail rows are 1e30, so the kernel evaluates
    //     P_pad = exp(0 - 1e30) = 0 instead of exp(0) = 1,
    //   * the padded prefix sums feed the host tiling and the main kernel, the
    //     caller's original ones are staged as well (merged Post output mapping
    //     + tail-block padding-column detection).
    // Every buffer is owned by this object and released by Release(), so all the
    // failure paths below are leak-free.
    bool BuildPaddedInputs(
        const FmhaBackwardParams& params, const std::vector<int64_t>& cuQ, const std::vector<int64_t>& cuKv,
        const std::vector<int64_t>& cuQP, const std::vector<int64_t>& cuKvP, int64_t batch, int64_t qHeads,
        int64_t kvHeads, int64_t headDim, aclrtStream stream, std::string* failStage)
    {
        const size_t elemSize = sizeof(uint16_t); //  half and bf16 are both 2 bytes
        const size_t rowQ = static_cast<size_t>(qHeads * headDim) * elemSize;
        const size_t rowKv = static_cast<size_t>(kvHeads * headDim) * elemSize;
        const size_t lseRow = static_cast<size_t>(qHeads) * sizeof(float);
        const size_t bLast = static_cast<size_t>(batch);
        const size_t qBytes = static_cast<size_t>(cuQP[bLast]) * rowQ;
        const size_t kvBytes = static_cast<size_t>(cuKvP[bLast]) * rowKv;
        const size_t lseBytes = static_cast<size_t>(cuQP[bLast]) * lseRow;
        const size_t cuBytes = static_cast<size_t>(batch + 1) * sizeof(int64_t);

        if (!AllocDevice(&qPad, qBytes) || !AllocDevice(&oPad, qBytes) || !AllocDevice(&doPad, qBytes) ||
            !AllocDevice(&kPad, kvBytes) || !AllocDevice(&vPad, kvBytes) || !AllocDevice(&lsePad, lseBytes) ||
            !AllocDevice(&cuQPad, cuBytes) || !AllocDevice(&cuKvPad, cuBytes) || !AllocDevice(&cuQOrig, cuBytes) ||
            !AllocDevice(&cuKvOrig, cuBytes)) {
            *failStage = "host padding buffer allocation";
            return false;
        }
        // Zero the padded buffers first: their tail rows are the kernel's padding
        // rows and must be exactly 0.
        if (aclrtMemsetAsync(qPad, qBytes, 0, qBytes, stream) != ACL_SUCCESS ||
            aclrtMemsetAsync(oPad, qBytes, 0, qBytes, stream) != ACL_SUCCESS ||
            aclrtMemsetAsync(doPad, qBytes, 0, qBytes, stream) != ACL_SUCCESS ||
            aclrtMemsetAsync(kPad, kvBytes, 0, kvBytes, stream) != ACL_SUCCESS ||
            aclrtMemsetAsync(vPad, kvBytes, 0, kvBytes, stream) != ACL_SUCCESS ||
            aclrtMemsetAsync(lsePad, lseBytes, 0, lseBytes, stream) != ACL_SUCCESS) {
            *failStage = "host padding zero-fill";
            return false;
        }
        // One batch's real rows, copied in place on the caller's stream: stream
        // order already serialises them with the memset above and the launches
        // below, so no extra synchronisation is needed.
        const auto copyRows = [&](uint8_t* dst, const uint8_t* src, int64_t srcRow, int64_t dstRow, int64_t rows,
                                  size_t rowBytes) {
            if (rows <= 0) {
                return true;
            }
            const size_t bytes = static_cast<size_t>(rows) * rowBytes;
            return aclrtMemcpyAsync(
                       dst + static_cast<size_t>(dstRow) * rowBytes, bytes,
                       src + static_cast<size_t>(srcRow) * rowBytes, bytes, ACL_MEMCPY_DEVICE_TO_DEVICE,
                       stream) == ACL_SUCCESS;
        };
        for (int64_t b = 0; b < batch; b++) {
            const size_t bi = static_cast<size_t>(b);
            const int64_t lenQ = cuQ[bi + 1] - cuQ[bi];
            const int64_t lenKv = cuKv[bi + 1] - cuKv[bi];
            if (!copyRows(qPad, params.inputAddr.at(3), cuQ[bi], cuQP[bi], lenQ, rowQ) ||
                !copyRows(oPad, params.inputAddr.at(6), cuQ[bi], cuQP[bi], lenQ, rowQ) ||
                !copyRows(doPad, params.inputAddr.at(2), cuQ[bi], cuQP[bi], lenQ, rowQ) ||
                !copyRows(kPad, params.inputAddr.at(4), cuKv[bi], cuKvP[bi], lenKv, rowKv) ||
                !copyRows(vPad, params.inputAddr.at(5), cuKv[bi], cuKvP[bi], lenKv, rowKv) ||
                !copyRows(lsePad, params.inputAddr.at(7), cuQ[bi], cuQP[bi], lenQ, lseRow)) {
                *failStage = "host padding row copy";
                return false;
            }
        }
        // LSE padding rows = 1e30 (P_pad = exp(0 - 1e30) = 0). The staging buffer
        // is pinned and reused for every batch, which the stream serialises.
        int64_t maxPadRows = 0;
        for (int64_t b = 0; b < batch; b++) {
            const size_t bi = static_cast<size_t>(b);
            const int64_t padRows = (cuQP[bi + 1] - cuQP[bi]) - (cuQ[bi + 1] - cuQ[bi]);
            maxPadRows = (padRows > maxPadRows) ? padRows : maxPadRows;
        }
        if (maxPadRows > 0) {
            const size_t padBytes = static_cast<size_t>(maxPadRows) * lseRow;
            if (aclrtMallocHost(reinterpret_cast<void**>(&lsePadHost), padBytes) != ACL_SUCCESS) {
                *failStage = "host padding lse tail allocation";
                return false;
            }
            float* stage = reinterpret_cast<float*>(lsePadHost);
            for (size_t i = 0; i < padBytes / sizeof(float); i++) {
                stage[i] = 1e30f;
            }
            for (int64_t b = 0; b < batch; b++) {
                const size_t bi = static_cast<size_t>(b);
                const int64_t lenQ = cuQ[bi + 1] - cuQ[bi];
                const int64_t padRows = (cuQP[bi + 1] - cuQP[bi]) - lenQ;
                if (padRows <= 0) {
                    continue;
                }
                const size_t bytes = static_cast<size_t>(padRows) * lseRow;
                const size_t off = static_cast<size_t>(cuQP[bi] + lenQ) * lseRow;
                if (aclrtMemcpyAsync(lsePad + off, bytes, lsePadHost, bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream) !=
                    ACL_SUCCESS) {
                    *failStage = "host padding lse tail fill";
                    return false;
                }
            }
        }
        // Prefix sums: padded (tiling + main kernel) and original (Post output
        // mapping + R314 tail-block padding-column zeroing, cuSeqlens*Orig).
        const auto stagePrefix = [&](uint8_t* dst, const std::vector<int64_t>& src) {
            return aclrtMemcpy(dst, cuBytes, src.data(), cuBytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
        };
        if (!stagePrefix(cuQPad, cuQP) || !stagePrefix(cuKvPad, cuKvP) || !stagePrefix(cuQOrig, cuQ) ||
            !stagePrefix(cuKvOrig, cuKv)) {
            *failStage = "host padding prefix upload";
            return false;
        }
        return true;
    }
};

// PreD: D = rowsum(dO * O) for every Q token (fp32, [qHeads][totalQ]).
// Each launch returns false (with *failStage set) when its parameter upload fails.
template <class Dtype>
bool LaunchPreD(
    uint32_t blockDim, aclrtStream stream, FabEntryBuffers& buf, void* o, void* dO, void* tiling, void* dRowT,
    uint32_t headDim, std::string* failStage)
{
    uint64_t hParams[20] = {0};
    hParams[3] = reinterpret_cast<uint64_t>(o);
    hParams[4] = reinterpret_cast<uint64_t>(dO);
    hParams[8] = reinterpret_cast<uint64_t>(tiling);
    hParams[16] = reinterpret_cast<uint64_t>(dRowT);
    if (!buf.UploadParams(buf.preD, hParams, sizeof(hParams), stream, "PreD kernel parameter H2D copy", failStage)) {
        return false;
    }
    if (headDim == 64) {
        FA950PreD<Dtype, 64><<<blockDim, nullptr, stream>>>((GM_ADDR)buf.preD.device);
    } else if (headDim == 128) {
        FA950PreD<Dtype, 128><<<blockDim, nullptr, stream>>>((GM_ADDR)buf.preD.device);
    } else if (headDim == 192) {
        FA950PreD<Dtype, 192><<<blockDim, nullptr, stream>>>((GM_ADDR)buf.preD.device);
    } else {
        FA950PreD<Dtype, 256><<<blockDim, nullptr, stream>>>((GM_ADDR)buf.preD.device);
    }
    return true;
}

// PreLse: zero the fp32 workspace and transpose LSE ([totalQ][qHeads] -> [qHeads][totalQ]).
bool LaunchPreLse(
    uint32_t blockDim, aclrtStream stream, FabEntryBuffers& buf, void* lse, void* tiling, void* lseT, void* workspace,
    uint64_t wsSize, std::string* failStage)
{
    uint64_t hParams[20] = {0};
    hParams[5] = reinterpret_cast<uint64_t>(lse);
    hParams[8] = reinterpret_cast<uint64_t>(tiling);
    hParams[9] = reinterpret_cast<uint64_t>(workspace);
    hParams[17] = wsSize;
    hParams[19] = reinterpret_cast<uint64_t>(lseT);
    if (!buf.UploadParams(
            buf.preLse, hParams, sizeof(hParams), stream, "PreLse kernel parameter H2D copy", failStage)) {
        return false;
    }
    FA950PreLse<<<blockDim, nullptr, stream>>>((GM_ADDR)buf.preLse.device);
    return true;
}

// Main kernel (with merged Post). cuQ/cuKv are the *padded* prefix sums the host
// tiling was built from; cuQOrig/cuKvOrig are the caller's unpadded ones. The
// merged Post maps dQ/dK/dV back to the original token layout with the latter,
// and the tail-block padding-column zeroing recovers the real per-block s2
// length from them (both are the caller's pointers when no padding is needed).
template <class Dtype>
bool LaunchMain(
    uint32_t headDim, bool mask, uint32_t blockDim, aclrtStream stream, FabEntryBuffers& buf, void* q, void* k, void* v,
    void* o, void* dO, void* lse, void* cuQ, void* cuKv, void* cuQOrig, void* cuKvOrig, void* tiling, void* bnS2Prefix,
    void* workspace, void* dq, void* dk, void* dv, void* sync, void* lseT, void* dRowT, void* partOff,
    std::string* failStage)
{
    const uint32_t dsMidBytes = blockDim * FAB_DSMID_BYTES_PER_CORE; // per-core dS/P staging
    uint64_t hParams[24] = {0};
    hParams[0] = reinterpret_cast<uint64_t>(q);
    hParams[1] = reinterpret_cast<uint64_t>(k);
    hParams[2] = reinterpret_cast<uint64_t>(v);
    hParams[3] = reinterpret_cast<uint64_t>(o);
    hParams[4] = reinterpret_cast<uint64_t>(dO);
    hParams[5] = reinterpret_cast<uint64_t>(lse);
    hParams[6] = reinterpret_cast<uint64_t>(cuQ);
    hParams[7] = reinterpret_cast<uint64_t>(cuKv);
    hParams[8] = reinterpret_cast<uint64_t>(tiling);
    hParams[9] = reinterpret_cast<uint64_t>(bnS2Prefix);
    hParams[10] = reinterpret_cast<uint64_t>(workspace);
    hParams[11] = reinterpret_cast<uint64_t>(dq);
    hParams[12] = reinterpret_cast<uint64_t>(dk);
    hParams[13] = reinterpret_cast<uint64_t>(dv);
    hParams[14] = reinterpret_cast<uint64_t>(sync);
    hParams[15] = reinterpret_cast<uint64_t>(buf.dsMid);
    hParams[16] = reinterpret_cast<uint64_t>(dRowT);
    hParams[17] = reinterpret_cast<uint64_t>(cuQOrig); //  原始 cu (Post 输出映射)
    hParams[18] = reinterpret_cast<uint64_t>(cuKvOrig);
    hParams[19] = reinterpret_cast<uint64_t>(lseT);
    hParams[20] = reinterpret_cast<uint64_t>(partOff);
    if (!buf.UploadParams(buf.main, hParams, sizeof(hParams), stream, "main kernel parameter H2D copy", failStage)) {
        return false;
    }

    // The mailboxes and the reused dS/P buffer are cleared before every launch.
    FAB_ENTRY_ACL_CHECK(
        aclrtMemsetAsync(static_cast<uint8_t*>(sync) + 0x10000, 0x5000, 0, 0x5000, stream), "sync mailbox zero-fill",
        failStage);
    FAB_ENTRY_ACL_CHECK(
        aclrtMemsetAsync(buf.dsMid, dsMidBytes, 0, dsMidBytes, stream), "ds/P staging zero-fill", failStage);

#define FAB_ENTRY_LAUNCH(H, M) FA950Backward<Dtype, H, M><<<blockDim, nullptr, stream>>>((GM_ADDR)buf.main.device)
    if (headDim == 64) {
        if (mask) {
            FAB_ENTRY_LAUNCH(64, true);
        } else {
            FAB_ENTRY_LAUNCH(64, false);
        }
    } else if (headDim == 128) {
        if (mask) {
            FAB_ENTRY_LAUNCH(128, true);
        } else {
            FAB_ENTRY_LAUNCH(128, false);
        }
    } else if (headDim == 192) {
        if (mask) {
            FAB_ENTRY_LAUNCH(192, true);
        } else {
            FAB_ENTRY_LAUNCH(192, false);
        }
    } else {
        if (mask) {
            FAB_ENTRY_LAUNCH(256, true);
        } else {
            FAB_ENTRY_LAUNCH(256, false);
        }
    }
#undef FAB_ENTRY_LAUNCH
    return true;
}

// ---- bounded stream synchronisation (mirrors example 105 SyncStreamOrFail) ----
//
// The optest entry is driven by the torch adapter, so there is no CLI to pass
// example 105's --sync-timeout. The budget therefore comes from the environment
// (FAB_ENTRY_SYNC_TIMEOUT_MS, default 120000 ms); an invalid value is reported
// and the default is used. A timeout -- or any other aclError -- aborts the
// stream and returns false with the stage and the elapsed time, so a device-side
// hang becomes a diagnosable exception instead of an unbounded host wait.
constexpr int32_t FAB_SYNC_TIMEOUT_DEFAULT_MS = 120000;
constexpr const char* FAB_SYNC_TIMEOUT_ENV = "FAB_ENTRY_SYNC_TIMEOUT_MS";

int32_t SyncTimeoutMs()
{
    const char* raw = std::getenv(FAB_SYNC_TIMEOUT_ENV);
    if (raw == nullptr || *raw == '\0') {
        return FAB_SYNC_TIMEOUT_DEFAULT_MS;
    }
    errno = 0;
    char* end = nullptr;
    const long parsed = std::strtol(raw, &end, 10);
    if (errno != 0 || end == raw || *end != '\0' || parsed <= 0 || parsed > std::numeric_limits<int32_t>::max()) {
        std::cerr << "[105_ascend950_fmha_backward] ignoring invalid " << FAB_SYNC_TIMEOUT_ENV << "=\"" << raw
                  << "\" (want a positive millisecond value), using " << FAB_SYNC_TIMEOUT_DEFAULT_MS << " ms"
                  << std::endl;
        return FAB_SYNC_TIMEOUT_DEFAULT_MS;
    }
    return static_cast<int32_t>(parsed);
}

bool SyncStreamOrFail(aclrtStream stream, std::string* failStage)
{
    const int32_t timeoutMs = SyncTimeoutMs();
    const auto started = std::chrono::steady_clock::now();
    const aclError syncError = aclrtSynchronizeStreamWithTimeout(stream, timeoutMs);
    const auto elapsedMs =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - started).count();
    if (syncError == ACL_SUCCESS) {
        return true;
    }
    const bool timedOut = (syncError == ACL_ERROR_RT_STREAM_SYNC_TIMEOUT);
    std::cerr << "[105_ascend950_fmha_backward] "
              << (timedOut ? "stream sync timeout after " : "stream sync error after ") << elapsedMs << " ms (limit "
              << timeoutMs << " ms, aclError:" << syncError << "), aborting stream" << std::endl;
    const aclError abortError = aclrtStreamAbort(stream);
    if (abortError != ACL_SUCCESS) {
        std::cerr << "[105_ascend950_fmha_backward] aclrtStreamAbort failed, aclError:" << abortError << std::endl;
    }
    *failStage = timedOut ? "stream synchronisation timeout" : "stream synchronisation";
    *failStage += " (" + std::to_string(elapsedMs) + " ms of " + std::to_string(timeoutMs) + " ms";
    *failStage += timedOut ? ", stream aborted)" : ")";
    return false;
}

/**
 * @brief Shared host wrapper: validates the ABI payload, runs host tiling and
 *        launches PreD -> PreLse -> main on p stream.
 */
template <class Dtype>
bool FmhaBackwardImpl(uint32_t blockNum, aclrtStream stream, const FmhaBackwardParams& params, std::string* failStage)
{
    if (params.inputAddr.size() < 8 || params.outputAddr.size() < 3) {
        std::cerr << "[105_ascend950_fmha_backward] inputAddr needs 8 and outputAddr 3 entries" << std::endl;
        *failStage = "ABI payload validation";
        return false;
    }
    const int64_t batch = static_cast<int64_t>(params.batch);
    const int64_t qHeads = static_cast<int64_t>(params.numHeads);
    const int64_t kvHeads = static_cast<int64_t>(params.kvHeads);
    const int64_t headDim = static_cast<int64_t>(params.qkHeadDim);
    if (batch <= 0 || qHeads <= 0 || kvHeads <= 0 || qHeads % kvHeads != 0) {
        std::cerr << "[105_ascend950_fmha_backward] invalid head configuration" << std::endl;
        *failStage = "head configuration validation";
        return false;
    }
    if (headDim != 64 && headDim != 128 && headDim != 192 && headDim != 256) {
        std::cerr << "[105_ascend950_fmha_backward] headDim must be 64/128/192/256, got " << headDim << std::endl;
        *failStage = "head_dim validation";
        return false;
    }
    if (static_cast<int64_t>(params.vHeadDim) != headDim) {
        std::cerr << "[105_ascend950_fmha_backward] qkHeadDim must equal vHeadDim" << std::endl;
        *failStage = "vHeadDim validation";
        return false;
    }

    // TND: pull the prefix sums to the host for tiling (same as example 105 host).
    const size_t cuBytes = static_cast<size_t>(batch + 1) * sizeof(int64_t);
    std::vector<int64_t> cuQ(static_cast<size_t>(batch + 1), 0);
    std::vector<int64_t> cuKv(static_cast<size_t>(batch + 1), 0);
    FAB_ENTRY_ACL_CHECK(
        aclrtMemcpy(cuQ.data(), cuBytes, params.inputAddr.at(0), cuBytes, ACL_MEMCPY_DEVICE_TO_HOST),
        "prefix-sum host copy", failStage);
    FAB_ENTRY_ACL_CHECK(
        aclrtMemcpy(cuKv.data(), cuBytes, params.inputAddr.at(1), cuBytes, ACL_MEMCPY_DEVICE_TO_HOST),
        "prefix-sum host copy", failStage);
    if (std::memcmp(cuQ.data(), cuKv.data(), cuBytes) != 0) {
        // Self-attention only: the example rejects q != k instead of computing wrong results.
        std::cerr << "[105_ascend950_fmha_backward] cu_seqlens_q != cu_seqlens_kv is not supported" << std::endl;
        *failStage = "self-attention prefix check";
        return false;
    }
    for (int64_t b = 0; b < batch; b++) {
        const int64_t lenQ = cuQ[static_cast<size_t>(b + 1)] - cuQ[static_cast<size_t>(b)];
        const int64_t lenKv = cuKv[static_cast<size_t>(b + 1)] - cuKv[static_cast<size_t>(b)];
        //  Only non-empty per-batch segments are required (the tiling derives a
        //  >0 block grid per batch). The former "% 128 == 0" requirement is gone:
        //  the padding below rounds each segment up exactly like the example host.
        if (lenQ <= 0 || lenKv <= 0) {
            std::cerr << "[105_ascend950_fmha_backward] per-batch seq len must be positive, got q=" << lenQ
                      << " kv=" << lenKv << std::endl;
            *failStage = "per-batch sequence length validation";
            return false;
        }
    }

    // ---- per-batch host padding (same policy/values as example 105 BuildPaddedCase) ----
    std::vector<int64_t> cuQP(static_cast<size_t>(batch + 1), 0);
    std::vector<int64_t> cuKvP(static_cast<size_t>(batch + 1), 0);
    bool needPad = false;
    for (int64_t b = 0; b < batch; b++) {
        const size_t bi = static_cast<size_t>(b);
        const int64_t lenQ = cuQ[bi + 1] - cuQ[bi];
        const int64_t lenKv = cuKv[bi + 1] - cuKv[bi];
        const int64_t lenQP = (lenQ + FAB_BLOCK_SIZE - 1) / FAB_BLOCK_SIZE * FAB_BLOCK_SIZE;
        const int64_t lenKvP = (lenKv + FAB_OUTER_BLOCK - 1) / FAB_OUTER_BLOCK * FAB_OUTER_BLOCK;
        needPad = needPad || lenQP != lenQ || lenKvP != lenKv;
        cuQP[bi + 1] = cuQP[bi] + lenQP;
        cuKvP[bi + 1] = cuKvP[bi] + lenKvP;
    }
    //  The padded totals drive tiling/workspace/PreD/PreLse. The caller's tensors
    //  keep their original layout; the merged Post writes dQ/dK/dV back into them
    //  using the original prefix sums.
    const int64_t totalQ = cuQP[static_cast<size_t>(batch)];
    const int64_t totalKv = cuKvP[static_cast<size_t>(batch)];

    // ---- host tiling ----
    FABTiling::FABInfo info{};
    info.batch = batch;
    info.qHeads = qHeads;
    info.kvHeads = kvHeads;
    info.totalQ = totalQ;
    info.totalKv = totalKv;
    info.headSize = headDim;
    info.scaleValue = (params.scaleValue > 0.0f) ? params.scaleValue :
                                                   static_cast<float>(1.0 / std::sqrt(static_cast<double>(headDim)));
    info.maskType = params.maskType;
    info.cuSeqlensQ = needPad ? cuQP.data() : cuQ.data();
    info.cuSeqlensKv = needPad ? cuKvP.data() : cuKv.data();
    info.deterministic = params.isDeterministic;
    info.detDkv = params.isDeterministic;

    FABTilingData tilingData{};
    std::vector<int64_t> bnS2Prefix;
    std::vector<int64_t> partOff;
    const int32_t usedCores =
        FABTiling::GetTilingParam(info, blockNum, tilingData, bnS2Prefix, info.detDkv ? &partOff : nullptr);
    // Empty cores are not allowed to participate (missing cross-core flags hang), so the
    // grid is clamped to the cores the tiling actually used; 2 is the composite floor.
    uint32_t blockDim = (usedCores > 2) ? static_cast<uint32_t>(usedCores) : 2u;
    blockDim = std::min<uint32_t>(blockDim, static_cast<uint32_t>(FAB_MAX_CORE_NUM));

    // ---- buffers ----
    FabEntryBuffers buf;
    //  Padding staging hangs off `buf`: every early return from here on releases
    //  the padded device copies through ~FabEntryBuffers().
    void* qPtr = params.inputAddr.at(3);
    void* kPtr = params.inputAddr.at(4);
    void* vPtr = params.inputAddr.at(5);
    void* oPtr = params.inputAddr.at(6);
    void* doPtr = params.inputAddr.at(2);
    void* lsePtr = params.inputAddr.at(7);
    void* cuQPtr = params.inputAddr.at(0);
    void* cuKvPtr = params.inputAddr.at(1);
    void* cuQOrigPtr = params.inputAddr.at(0);
    void* cuKvOrigPtr = params.inputAddr.at(1);
    if (needPad) {
        if (!buf.BuildPaddedInputs(
                params, cuQ, cuKv, cuQP, cuKvP, batch, qHeads, kvHeads, headDim, stream, failStage)) {
            std::cerr << "[105_ascend950_fmha_backward] host padding stage failed" << std::endl;
            return false;
        }
        qPtr = buf.qPad;
        kPtr = buf.kPad;
        vPtr = buf.vPad;
        oPtr = buf.oPad;
        doPtr = buf.doPad;
        lsePtr = buf.lsePad;
        cuQPtr = buf.cuQPad;
        cuKvPtr = buf.cuKvPad;
        cuQOrigPtr = buf.cuQOrig;
        cuKvOrigPtr = buf.cuKvOrig;
    }
    const size_t tilingSize = sizeof(FABTilingData);
    const size_t prefixSize = cuBytes;
    const uint64_t wsSize = tilingData.inputParams.workSpaceSize;
    const size_t lseTSize = static_cast<size_t>(totalQ) * static_cast<size_t>(qHeads) * sizeof(float);
    const size_t dRowSize = lseTSize;
    const uint32_t dsMidBytes = blockDim * FAB_DSMID_BYTES_PER_CORE;

    if (!buf.AllocHostDevice(&buf.tilingHost, &buf.tiling, tilingSize)) {
        std::cerr << "[105_ascend950_fmha_backward] tiling alloc failed" << std::endl;
        *failStage = "tiling host/device allocation";
        return false;
    }
    std::memcpy(buf.tilingHost, &tilingData, tilingSize);
    FAB_ENTRY_ACL_CHECK(
        aclrtMemcpy(buf.tiling, tilingSize, buf.tilingHost, tilingSize, ACL_MEMCPY_HOST_TO_DEVICE), "tiling upload",
        failStage);

    if (!buf.AllocHostDevice(&buf.prefixHost, &buf.prefix, prefixSize)) {
        std::cerr << "[105_ascend950_fmha_backward] prefix alloc failed" << std::endl;
        *failStage = "bnS2 prefix buffer allocation";
        return false;
    }
    std::memcpy(buf.prefixHost, bnS2Prefix.data(), prefixSize);
    FAB_ENTRY_ACL_CHECK(
        aclrtMemcpy(buf.prefix, prefixSize, buf.prefixHost, prefixSize, ACL_MEMCPY_HOST_TO_DEVICE),
        "bnS2 prefix upload", failStage);

    if (!partOff.empty()) {
        const size_t partOffBytes = partOff.size() * sizeof(int64_t);
        if (!buf.AllocDevice(&buf.partOff, partOffBytes)) {
            std::cerr << "[105_ascend950_fmha_backward] partOff alloc failed" << std::endl;
            *failStage = "partOff allocation";
            return false;
        }
        FAB_ENTRY_ACL_CHECK(
            aclrtMemcpy(buf.partOff, partOffBytes, partOff.data(), partOffBytes, ACL_MEMCPY_HOST_TO_DEVICE),
            "partOff upload", failStage);
    }

    if (!buf.AllocDevice(&buf.workspace, static_cast<size_t>(wsSize))) {
        std::cerr << "[105_ascend950_fmha_backward] workspace alloc failed" << std::endl;
        *failStage = "workspace allocation";
        return false;
    }
    if (!buf.AllocDevice(&buf.sync, FAB_SYNC_BUF_BYTES)) {
        std::cerr << "[105_ascend950_fmha_backward] sync alloc failed" << std::endl;
        *failStage = "sync buffer allocation";
        return false;
    }
    FAB_ENTRY_ACL_CHECK(
        aclrtMemset(buf.sync, FAB_SYNC_BUF_BYTES, 0, FAB_SYNC_BUF_BYTES), "sync buffer zero-fill", failStage);

    if (!buf.AllocDevice(&buf.dsMid, dsMidBytes)) {
        std::cerr << "[105_ascend950_fmha_backward] dsMid alloc failed" << std::endl;
        *failStage = "dsMid buffer allocation";
        return false;
    }
    FAB_ENTRY_ACL_CHECK(aclrtMemset(buf.dsMid, dsMidBytes, 0, dsMidBytes), "dsMid zero-fill", failStage);

    if (!buf.AllocDevice(&buf.dRowT, dRowSize)) {
        std::cerr << "[105_ascend950_fmha_backward] dRowT alloc failed" << std::endl;
        *failStage = "dRowT allocation";
        return false;
    }

    // lseT (PreLse product): qHeads!=1 均走转置 + BRC 快路径, qHeads 1 aliases the input.
    // (旧条件 qHeads==8||16 源自 PreLse 输入 DataCopy 的 32B 粒度截断, 已在 fab_kernel.hpp 修掉)
    void* lseT = nullptr;
    if (qHeads != 1) {
        if (!buf.AllocDevice(&buf.lseT, lseTSize)) {
            std::cerr << "[105_ascend950_fmha_backward] lseT alloc failed" << std::endl;
            *failStage = "lseT allocation";
            return false;
        }
        lseT = buf.lseT;
    } else if (qHeads == 1) {
        lseT = lsePtr; //  lseT aliases lse (padded copy when the call needs padding)
    }

    void* lse = lsePtr;
    uint8_t* dq = params.outputAddr.at(0);
    uint8_t* dk = params.outputAddr.at(1);
    uint8_t* dv = params.outputAddr.at(2);

    // ---- launch ----
    if (!buf.PreparePack(buf.preD, sizeof(uint64_t) * 20) || !buf.PreparePack(buf.preLse, sizeof(uint64_t) * 20) ||
        !buf.PreparePack(buf.main, sizeof(uint64_t) * 24)) {
        std::cerr << "[105_ascend950_fmha_backward] kernel parameter pack alloc failed" << std::endl;
        *failStage = "kernel parameter pack allocation";
        return false;
    }
    if (!LaunchPreD<Dtype>(
            blockDim, stream, buf, oPtr, doPtr, buf.tiling, buf.dRowT, static_cast<uint32_t>(headDim), failStage)) {
        return false;
    }
    if (!LaunchPreLse(blockDim, stream, buf, lse, buf.tiling, lseT, buf.workspace, wsSize, failStage)) {
        return false;
    }
    if (!LaunchMain<Dtype>(
            static_cast<uint32_t>(headDim), params.maskType != 0, blockDim, stream, buf, qPtr, kPtr, vPtr, oPtr, doPtr,
            lse, cuQPtr, cuKvPtr, cuQOrigPtr, cuKvOrigPtr, buf.tiling, buf.prefix, buf.workspace, dq, dk, dv, buf.sync,
            lseT, buf.dRowT, buf.partOff, failStage)) {
        return false;
    }
    // 有界同步: 这个 optest 入口由 torch 适配器调用, 没有 CLI 可传 --sync-timeout,
    // 预算来自环境变量 FAB_ENTRY_SYNC_TIMEOUT_MS (默认 120000 ms, 与 example 105 的
    // --sync-timeout 同值)。设备侧不返回时 abort 流并返回失败 (阶段 + 耗时), 不再
    // 让 host 无限等待。失败会连同阶段一起抛回 Ascend950FmhaBackward。
    return SyncStreamOrFail(stream, failStage);
}

} // namespace

void Ascend950FmhaBackward(uint32_t blockNum, aclrtStream stream, const FmhaBackwardParams& params)
{
    // The ABI is void, so a failed host stage must not fall through: throwing is
    // the only way to stop the caller from consuming uninitialised or partially
    // written dq/dk/dv (RUN_NPU_FUNC turns the exception into an ACL error).
    std::string failStage;
    bool ok = false;
    if (params.dataType == ACL_FLOAT16) {
        ok = FmhaBackwardImpl<half>(blockNum, stream, params, &failStage);
    } else if (params.dataType == ACL_BF16) {
        ok = FmhaBackwardImpl<bfloat16_t>(blockNum, stream, params, &failStage);
    } else {
        throw std::runtime_error(
            "example 105 kernel launch failed at dtype dispatch: unsupported data type " +
            std::to_string(static_cast<int64_t>(params.dataType)) + " (expected ACL_FLOAT16 or ACL_BF16)");
    }
    if (!ok) {
        if (failStage.empty()) {
            failStage = "unknown stage";
        }
        std::cerr << "[105_ascend950_fmha_backward] " << failStage << " failed" << std::endl;
        throw std::runtime_error("example 105 kernel launch failed at " + failStage);
    }
}

} // namespace CatlassKernel
