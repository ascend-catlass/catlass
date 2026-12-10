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

#ifndef CATLASS_EXAMPLES_105_ASCEND950_FAG_BACKWARD_KERNEL_COMMON_HPP
#define CATLASS_EXAMPLES_105_ASCEND950_FAG_BACKWARD_KERNEL_COMMON_HPP

#include "catlass/catlass.hpp"

#include "fab_tiling_data.h"

namespace Catlass::Gemm::Kernel {

constexpr uint32_t HEAD_DIM_64 = 64;
constexpr uint32_t HEAD_DIM_128 = 128;
constexpr uint32_t HEAD_DIM_192 = 192;
constexpr uint32_t HEAD_DIM_256 = 256;

constexpr uint32_t kBlockSize = static_cast<uint32_t>(FAB_BLOCK_SIZE);
constexpr uint32_t kElemBytes = 2;
constexpr uint32_t kKib = 1024;
constexpr uint32_t kQkTensors = 2;
constexpr uint32_t kPvPanels = 2;
constexpr uint32_t kStagesSingle = 1;
constexpr uint32_t kStagesDouble = 2;
constexpr uint32_t kTileBytes = kBlockSize * kBlockSize * kElemBytes;
constexpr uint32_t kSlotBytes = 64 * kKib;
constexpr uint32_t kSlotPairBytes = 2 * kSlotBytes;

constexpr uint32_t kL1DsOff = 288 * kKib;
constexpr uint32_t kL1POff = 320 * kKib;
constexpr uint32_t kL1Ds2Off = 352 * kKib;
constexpr uint32_t kL1P2OffH192 = 384 * kKib;
constexpr uint32_t kL1P2OffH256 = 128 * kKib;
constexpr uint32_t kL1KOffH192 = 48 * kKib;
constexpr uint32_t kL1KOffH256 = 64 * kKib;
constexpr uint32_t kL1QOffH192 = 448 * kKib;
constexpr uint32_t kL1QOffH256 = 160 * kKib;
constexpr uint32_t kL1Do5OffH192 = 96 * kKib;
constexpr uint32_t kL1Do5OffH256 = 448 * kKib;

constexpr uint32_t kUbDpOff = 128 * kKib;
constexpr uint32_t kUbVtmpAOff = 160 * kKib;
constexpr uint32_t kUbVtmpBOff = 192 * kKib;
constexpr uint32_t kUbDOInOff = 224 * kKib;
constexpr uint32_t kUbOInOff = 240 * kKib;

namespace fab {

constexpr uint32_t VECTOR_BASEM = 64;

}

struct FABKernelParams {
    GM_ADDR q;
    GM_ADDR k;
    GM_ADDR v;
    GM_ADDR o;
    GM_ADDR dO;
    GM_ADDR lse;
    GM_ADDR cuSeqlensQ;
    GM_ADDR cuSeqlensKv;
    GM_ADDR tiling;
    GM_ADDR bnS2Prefix;
    GM_ADDR workspace;
    GM_ADDR dq;
    GM_ADDR dk;
    GM_ADDR dv;
    GM_ADDR sync = nullptr;
    GM_ADDR dsMid = nullptr;
    GM_ADDR dRow = nullptr;
    GM_ADDR cuSeqlensQOrig = nullptr;
    GM_ADDR cuSeqlensKvOrig = nullptr;
    GM_ADDR lseT = nullptr;
    GM_ADDR partOff = nullptr;

    CATLASS_DEVICE
    FABKernelParams()
    {}

    CATLASS_DEVICE
    FABKernelParams(
        GM_ADDR q_, GM_ADDR k_, GM_ADDR v_, GM_ADDR o_, GM_ADDR dO_, GM_ADDR lse_, GM_ADDR cuSeqlensQ_,
        GM_ADDR cuSeqlensKv_, GM_ADDR tiling_, GM_ADDR bnS2Prefix_, GM_ADDR workspace_, GM_ADDR dq_, GM_ADDR dk_,
        GM_ADDR dv_)
        : q(q_),
          k(k_),
          v(v_),
          o(o_),
          dO(dO_),
          lse(lse_),
          cuSeqlensQ(cuSeqlensQ_),
          cuSeqlensKv(cuSeqlensKv_),
          tiling(tiling_),
          bnS2Prefix(bnS2Prefix_),
          workspace(workspace_),
          dq(dq_),
          dk(dk_),
          dv(dv_)
    {}
};

struct FABConstInfo {
    const __gm__ FABTilingData* tilingData = nullptr;
    int64_t blockStartIdx = 0;
    int64_t blockEndIdx = 0;
    GM_ADDR q = nullptr;
    GM_ADDR k = nullptr;
    GM_ADDR v = nullptr;
    GM_ADDR o = nullptr;
    GM_ADDR dO = nullptr;
    GM_ADDR lse = nullptr;
    GM_ADDR lseT = nullptr;
    GM_ADDR cuSeqlensQ = nullptr;
    GM_ADDR cuSeqlensKv = nullptr;
    GM_ADDR bnS2Prefix = nullptr;
    GM_ADDR workspace = nullptr;
    GM_ADDR dq = nullptr;
    GM_ADDR dk = nullptr;
    GM_ADDR dv = nullptr;
    GM_ADDR sync = nullptr;
    GM_ADDR dsMid = nullptr;
    GM_ADDR dRow = nullptr;
    GM_ADDR cuSeqlensQOrig = nullptr;
    GM_ADDR cuSeqlensKvOrig = nullptr;
    GM_ADDR partOff = nullptr;
};

namespace fab {

struct FabL1Layout6A {
    uint32_t dS, k, q, p, do5;
    uint32_t dS2 = 0, p2 = 0;
    uint32_t dS3 = 0, p3 = 0;
};
CATLASS_DEVICE FabL1Layout6A GetFabL1Layout6A(uint32_t headSize, bool assembled = false)
{
    const uint32_t stages = (headSize == HEAD_DIM_128) ? kStagesSingle : kStagesDouble;
    const uint32_t qkL1 = kQkTensors * kBlockSize * headSize * kElemBytes * stages;
    const uint32_t doL1 = kBlockSize * headSize * kElemBytes;
    const uint32_t pvL1 = kPvPanels * kBlockSize * headSize * kElemBytes * stages;
    const uint32_t base = qkL1 + doL1 + pvL1;
    FabL1Layout6A r;
    const uint32_t dSBase = (headSize > HEAD_DIM_128) ? (qkL1 + doL1) : base;
    r.dS = dSBase;
    if (headSize > HEAD_DIM_128) {
        r.dS = kL1DsOff;
        r.p = kL1POff;
        r.dS2 = kL1Ds2Off;
        r.p2 = (headSize >= HEAD_DIM_256) ? kL1P2OffH256 : kL1P2OffH192;
        if (headSize >= HEAD_DIM_256) {
            r.k = kL1KOffH256;
            r.q = kL1QOffH256;
            r.do5 = kL1Do5OffH256;
        } else {
            r.k = kL1KOffH192;
            r.q = kL1QOffH192;
            r.do5 = kL1Do5OffH192;
        }
    } else {
        if (assembled && headSize <= HEAD_DIM_64) {
            r.k = r.dS + kSlotPairBytes;
            r.q = r.k + kBlockSize * headSize * kElemBytes;
            r.p = r.q + kBlockSize * headSize * kElemBytes;
            r.do5 = r.p + kSlotPairBytes;
            return r;
        }
        r.k = r.dS + kTileBytes;
        r.q = r.k + kBlockSize * headSize * kElemBytes;
        r.p = r.q + kBlockSize * headSize * kElemBytes;
        r.do5 = r.p + kTileBytes;
        r.dS2 = r.do5 + kTileBytes;
        r.p2 = r.dS2 + kTileBytes;
        r.dS3 = r.p2 + kTileBytes;
        r.p3 = r.dS3 + kTileBytes;
    }
    return r;
}

constexpr uint32_t kZnPanelRows = 8;
constexpr uint32_t kZnBlockStride = 65;
constexpr uint32_t kZnBlockBytes = 32;
constexpr uint32_t FAB_ZN_PANEL_BYTES = kZnPanelRows * kZnBlockStride * kZnBlockBytes;

struct FabAivUbLayout {
    uint32_t sUb, dpUb, vtmpA, vtmpB, dOIn, OIn, dBuf;
};
CATLASS_DEVICE FabAivUbLayout GetFabAivUbLayout(uint32_t headSize)
{
    (void)headSize;
    FabAivUbLayout r;
    r.sUb = 0;
    r.dpUb = kUbDpOff;
    r.vtmpA = kUbVtmpAOff;
    r.vtmpB = kUbVtmpBOff;
    r.dOIn = kUbDOInOff;
    r.OIn = kUbOInOff;
    constexpr uint32_t kSlot1TailOff = 96 * kKib;
    constexpr uint32_t kDBufDataBytes = 8 * kKib;
    constexpr uint32_t kDBufTailBytes = 256;
    constexpr uint32_t kDBufBytes = kDBufDataBytes + kDBufTailBytes;
    constexpr uint32_t kDBufOff = kSlot1TailOff + FAB_ZN_PANEL_BYTES;
    static_assert(kDBufOff + kDBufBytes <= kUbDpOff, "dBuf block must fit in the free S slot 1 tail");
    static_assert(
        kDBufOff + kDBufBytes <= Catlass::Arch::Ascend950::UB_SIZE,
        "dBuf block must stay inside the arch's declared UB size");
    r.dBuf = kDBufOff;
    return r;
}

} // namespace fab

} // namespace Catlass::Gemm::Kernel

#endif
