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

#ifndef CATLASS_EXAMPLES_105_ASCEND950_FAG_BACKWARD_KERNEL_HPP
#define CATLASS_EXAMPLES_105_ASCEND950_FAG_BACKWARD_KERNEL_HPP

#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/detail/macros.hpp"
#include "catlass/epilogue/block/block_epilogue.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/epilogue/tile/copy_ub_to_l1_tla.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/status.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"
#include "fab_kernel_common.hpp"
#include "fab_tiling_data.h"
#include "catlass/coord.hpp"
#include "catlass/gemm/helper.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#define FAB_V2_HAVE_EV 1
#include "fab_kernel_pool.hpp"

namespace Catlass::Gemm::Kernel {

namespace fab {
constexpr uint64_t SYNC_MODE = Catlass::Gemm::Block::FAG950::SYNC_MODE;
constexpr uint8_t FLAG_C1[2] = {
    Catlass::Gemm::Block::FAG950::CC_C1_SLOT[0], Catlass::Gemm::Block::FAG950::CC_C1_SLOT[1]};
constexpr uint8_t FLAG_C2[2] = {
    Catlass::Gemm::Block::FAG950::CC_C2_SLOT[0], Catlass::Gemm::Block::FAG950::CC_C2_SLOT[1]};
constexpr uint32_t EV_DO_SLOT0 = Catlass::Gemm::Block::FAG950::L1Q_DO_SLOT0;
constexpr uint32_t EV_DO_SLOT1 = Catlass::Gemm::Block::FAG950::L1Q_DO_SLOT1;
constexpr uint8_t EVENT_S_V_LSE = 0;

CATLASS_DEVICE void MbBarrier()
{
    __asm__ __volatile__("" ::: "memory");
}

CATLASS_DEVICE void MbPost(AscendC::GlobalTensor<int32_t>& slot, int32_t seq)
{
    slot.SetValue(0, seq);
    MbBarrier();
    AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(
        slot);
}

CATLASS_DEVICE int32_t MbRead(AscendC::GlobalTensor<int32_t>& slot)
{
    MbBarrier();
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ int32_t*>(slot.GetPhyAddr())), int64_t(0));
    return slot.GetValue(0);
}

CATLASS_DEVICE int32_t MbReadSlow(AscendC::GlobalTensor<int32_t>& slot)
{
    MbBarrier();
    AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(
        slot);
    MbBarrier();
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ int32_t*>(slot.GetPhyAddr())), int64_t(0));
    return slot.GetValue(0);
}

constexpr uint32_t SYNC_MAX_CORES = FAB_MAX_CORE_NUM;
constexpr uint32_t SYNC_MB_V_OFF = 0x10000;
constexpr uint32_t SYNC_MB_V_STRIDE = 128;
constexpr uint32_t SYNC_AIV_PROG_OFF = SYNC_MB_V_OFF + SYNC_MAX_CORES * SYNC_MB_V_STRIDE;
constexpr uint32_t SYNC_AIV_PROG_STRIDE = 64;
constexpr uint32_t SYNC_MB_EXIT_OFF = SYNC_AIV_PROG_OFF + SYNC_MAX_CORES * SYNC_AIV_PROG_STRIDE;
constexpr uint32_t SYNC_MB_EXIT_STRIDE = 64;
constexpr uint32_t SYNC_EXIT_OFF = SYNC_MB_EXIT_OFF + SYNC_MAX_CORES * SYNC_MB_EXIT_STRIDE;
constexpr uint32_t SYNC_ERR_AIC_OFF = SYNC_EXIT_OFF + 0x40;
constexpr uint32_t SYNC_ERR_AIV_OFF = SYNC_EXIT_OFF + 0x80;
constexpr uint32_t SYNC_REGION_BYTES = 0x15000;
static_assert(SYNC_MAX_CORES == FAB_MAX_CORE_NUM, "sync region is sized for the tiling core bound");
static_assert(SYNC_MB_V_OFF >= 0x10000, "mailboxes must stay in the host-cleared window");
static_assert(
    SYNC_AIV_PROG_OFF + SYNC_MAX_CORES * SYNC_AIV_PROG_STRIDE <= SYNC_MB_EXIT_OFF,
    "AIV progress region must not overlap mbExit");
static_assert(
    SYNC_MB_EXIT_OFF + SYNC_MAX_CORES * SYNC_MB_EXIT_STRIDE <= SYNC_EXIT_OFF,
    "mbExit must not overlap the failure sentinels");
static_assert(SYNC_EXIT_OFF + 0x100 <= SYNC_REGION_BYTES, "sentinel/error lines must fit in the sync buffer");

constexpr int32_t FAB_ERR_AIC_V3_STALL = 0x235001;
constexpr int32_t FAB_ERR_AIC_DS_STALL = 0x235002;

constexpr int32_t FAB_SPIN_MAX = 1 << 20;

constexpr int32_t FAB_ERR_EXIT_SEEN = 0x221001;
constexpr int32_t FAB_ERR_SPIN_BOUND = 0x221002;

CATLASS_DEVICE int32_t MbSpinGuard(AscendC::GlobalTensor<int32_t>& exitSlot, int32_t& n, int32_t maxSpin)
{
    if (MbReadSlow(exitSlot) != 0) {
        return FAB_ERR_EXIT_SEEN;
    }
    if (++n >= maxSpin) {
        return FAB_ERR_SPIN_BOUND;
    }
    return 0;
}

CATLASS_DEVICE void MbFail(__gm__ uint8_t* syncBase, uint32_t errOff, int32_t code)
{
    AscendC::GlobalTensor<int32_t> errSlot, exitSlot;
    errSlot.SetGlobalBuffer((__gm__ int32_t*)(syncBase + errOff));
    exitSlot.SetGlobalBuffer((__gm__ int32_t*)(syncBase + SYNC_EXIT_OFF));
    if (MbReadSlow(errSlot) == 0) {
        MbPost(errSlot, code);
    }
    if ((code == FAB_ERR_SPIN_BOUND || code == FAB_ERR_AIC_V3_STALL || code == FAB_ERR_AIC_DS_STALL) &&
        MbReadSlow(exitSlot) == 0) {
        MbPost(exitSlot, code);
    }
    AscendC::Trap();
}

CATLASS_DEVICE int32_t MbWait2(
    AscendC::GlobalTensor<int32_t>& v0, AscendC::GlobalTensor<int32_t>& v1, __gm__ uint8_t* syncBase, int32_t target,
    int32_t maxSpin)
{
    AscendC::GlobalTensor<int32_t> exitSlot;
    exitSlot.SetGlobalBuffer((__gm__ int32_t*)(syncBase + SYNC_EXIT_OFF));
    int32_t a = 0, b = 0, n = 0;
    for (;;) {
        a = MbRead(v0);
        b = MbRead(v1);
        if (a >= target && b >= target) {
            return 0;
        }
        MbBarrier();
        AscendC::DataCacheCleanAndInvalid<
            int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(v0);
        AscendC::DataCacheCleanAndInvalid<
            int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(v1);
        MbBarrier();
        dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ int32_t*>(v0.GetPhyAddr())), int64_t(0));
        dc_preload(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ int32_t*>(v1.GetPhyAddr())), int64_t(0));
        a = v0.GetValue(0);
        b = v1.GetValue(0);
        if (a >= target && b >= target) {
            return 0;
        }
        const int32_t rc = MbSpinGuard(exitSlot, n, maxSpin);
        if (rc != 0) {
            return rc;
        }
    }
}

constexpr int32_t FAB_GATE_STRIDE = 8;

CATLASS_DEVICE int32_t MbWaitProg(
    AscendC::GlobalTensor<int32_t>& prog, __gm__ uint8_t* syncBase, int32_t target, int32_t maxSpin, int32_t& seen)
{
    if (seen >= target) {
        return 0;
    }
    AscendC::GlobalTensor<int32_t> exitSlot;
    exitSlot.SetGlobalBuffer((__gm__ int32_t*)(syncBase + SYNC_EXIT_OFF));
    int32_t n = 0;
    for (;;) {
        int32_t v = MbRead(prog);
        if (v >= target) {
            seen = v;
            return 0;
        }
        v = MbReadSlow(prog);
        if (v >= target) {
            seen = v;
            return 0;
        }
        const int32_t rc = MbSpinGuard(exitSlot, n, maxSpin);
        if (rc != 0) {
            return rc;
        }
    }
}

CATLASS_DEVICE bool MbGateProg(
    AscendC::GlobalTensor<int32_t>& prog, __gm__ uint8_t* syncBase, int32_t target, int32_t& seen, int32_t stallCode)
{
    const int32_t rc = MbWaitProg(prog, syncBase, target, FAB_SPIN_MAX, seen);
    if (rc != 0) {
        MbFail(syncBase, SYNC_ERR_AIC_OFF, (rc == FAB_ERR_EXIT_SEEN) ? rc : stallCode);
        return false;
    }
    return true;
}

} // namespace fab

template <int32_t LSE_STRIDE = 8>
__simd_vf__ inline void FabV2SoftmaxExp(
    uint64_t sAddr, uint64_t lseAddr, uint64_t pAddr, int64_t rowBase, int64_t s2G, float scale, int32_t rowCnt,
    bool isCausal, int32_t rowStride = 128)
{
    using namespace AscendC;
    using namespace AscendC::Reg;
    RegTensor<float> vregLse, vregSrc, vregMuls, vregSub, vregExp, vregP, vregZero;
    MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
    if (!isCausal) {
        for (int32_t m = 0; m < rowCnt; ++m) {
            LoadAlign<float, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_BRC_B32>(
                vregLse, ((__ubuf__ float*&)lseAddr), (uint32_t)LSE_STRIDE);
            for (int32_t half = 0; half < 2; ++half) {
                LoadAlign<float, PostLiteral::POST_MODE_UPDATE>(vregSrc, ((__ubuf__ float*&)sAddr), 64);
                Muls(vregMuls, vregSrc, scale, pregFull);
                Sub(vregSub, vregMuls, vregLse, pregFull);
                Exp(vregP, vregSub, pregFull);
                StoreAlign<float, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_NORM_B32>(
                    ((__ubuf__ float*&)pAddr), vregP, 64, pregFull);
            }
            if (rowStride > 128) {
                sAddr += (uint64_t)(rowStride - 128) * sizeof(float);
                pAddr += (uint64_t)(rowStride - 128) * sizeof(float);
            }
        }
        return;
    }
    Duplicate(vregZero, 0.0f);
    const int32_t a = (int32_t)(s2G - rowBase);
    const int32_t z0 = (a < 0) ? 0 : ((a > rowCnt) ? rowCnt : a);
    const int32_t a63 = a + 63, a127 = a + 127;
    const int32_t z1 = (a63 < 0) ? 0 : ((a63 > rowCnt) ? rowCnt : a63);
    const int32_t z2 = (a127 < 0) ? 0 : ((a127 > rowCnt) ? rowCnt : a127);
    for (int32_t m = 0; m < z0; ++m) {
        StoreAlign<float, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_NORM_B32>(
            ((__ubuf__ float*&)pAddr), vregZero, 64, pregFull);
        StoreAlign<float, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_NORM_B32>(
            ((__ubuf__ float*&)pAddr), vregZero, 64, pregFull);
        lseAddr += (uint64_t)LSE_STRIDE * sizeof(float);
        sAddr += 64 * sizeof(float) * 2;
    }
    for (int32_t m = z0; m < z1; ++m) {
        LoadAlign<float, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_BRC_B32>(
            vregLse, ((__ubuf__ float*&)lseAddr), (uint32_t)LSE_STRIDE);
        LoadAlign<float, PostLiteral::POST_MODE_UPDATE>(vregSrc, ((__ubuf__ float*&)sAddr), 64);
        Muls(vregMuls, vregSrc, scale, pregFull);
        Sub(vregSub, vregMuls, vregLse, pregFull);
        uint32_t validU32 = (uint32_t)(m - a + 1);
        MaskReg pregV = UpdateMask<float>(validU32);
        Exp(vregExp, vregSub, pregFull);
        Select(vregP, vregExp, vregZero, pregV);
        StoreAlign<float, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_NORM_B32>(
            ((__ubuf__ float*&)pAddr), vregP, 64, pregFull);
        StoreAlign<float, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_NORM_B32>(
            ((__ubuf__ float*&)pAddr), vregZero, 64, pregFull);
        sAddr += 64 * sizeof(float);
    }
    for (int32_t m = z1; m < z2; ++m) {
        LoadAlign<float, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_BRC_B32>(
            vregLse, ((__ubuf__ float*&)lseAddr), (uint32_t)LSE_STRIDE);
        LoadAlign<float, PostLiteral::POST_MODE_UPDATE>(vregSrc, ((__ubuf__ float*&)sAddr), 64);
        Muls(vregMuls, vregSrc, scale, pregFull);
        Sub(vregSub, vregMuls, vregLse, pregFull);
        Exp(vregP, vregSub, pregFull);
        StoreAlign<float, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_NORM_B32>(
            ((__ubuf__ float*&)pAddr), vregP, 64, pregFull);
        LoadAlign<float, PostLiteral::POST_MODE_UPDATE>(vregSrc, ((__ubuf__ float*&)sAddr), 64);
        Muls(vregMuls, vregSrc, scale, pregFull);
        Sub(vregSub, vregMuls, vregLse, pregFull);
        uint32_t validU32 = (uint32_t)(m - a + 1 - 64);
        MaskReg pregV = UpdateMask<float>(validU32);
        Exp(vregExp, vregSub, pregFull);
        Select(vregP, vregExp, vregZero, pregV);
        StoreAlign<float, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_NORM_B32>(
            ((__ubuf__ float*&)pAddr), vregP, 64, pregFull);
    }
    for (int32_t m = z2; m < rowCnt; ++m) {
        LoadAlign<float, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_BRC_B32>(
            vregLse, ((__ubuf__ float*&)lseAddr), (uint32_t)LSE_STRIDE);
        for (int32_t half = 0; half < 2; ++half) {
            LoadAlign<float, PostLiteral::POST_MODE_UPDATE>(vregSrc, ((__ubuf__ float*&)sAddr), 64);
            Muls(vregMuls, vregSrc, scale, pregFull);
            Sub(vregSub, vregMuls, vregLse, pregFull);
            Exp(vregP, vregSub, pregFull);
            StoreAlign<float, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_NORM_B32>(
                ((__ubuf__ float*&)pAddr), vregP, 64, pregFull);
        }
    }
}

template <class ElementP>
__simd_vf__ inline void FabZnHalfFromRowMajor(uint64_t srcAddr, uint64_t dstAddr, int32_t rowCnt, uint32_t blockStride)
{
    using namespace AscendC;
    using namespace AscendC::Reg;
    constexpr static CastTrait castZero = {
        RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING,
        std::is_same_v<ElementP, half> ? RoundMode::CAST_RINT : RoundMode::CAST_ROUND};
    constexpr static CastTrait castOne = {
        RegLayout::ONE, SatMode::SAT, MaskMergeMode::ZEROING,
        std::is_same_v<ElementP, half> ? RoundMode::CAST_RINT : RoundMode::CAST_ROUND};
    RegTensor<float> vregEven, vregOdd;
    RegTensor<ElementP> vregLo, vregHi, vregP;
    MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregFull16 = CreateMask<uint16_t, MaskPattern::ALL>();
    __ubuf__ float* src = (__ubuf__ float*)srcAddr;
    __ubuf__ ElementP* dst = (__ubuf__ ElementP*)dstAddr;
    for (int32_t m = 0; m < rowCnt; ++m) {
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(vregEven, vregOdd, src + (int64_t)m * 128);
        Cast<ElementP, float, castZero>(vregLo, vregEven, pregFull);
        Cast<ElementP, float, castOne>(vregHi, vregOdd, pregFull);
        Or((RegTensor<uint16_t>&)vregP, (RegTensor<uint16_t>&)vregLo, (RegTensor<uint16_t>&)vregHi, pregFull16);
        StoreAlign<ElementP, DataCopyMode::DATA_BLOCK_COPY>(dst + (int64_t)m * 16, vregP, blockStride, pregFull16);
    }
}

__simd_vf__ inline void FabV3BroadcastSubMul(
    uint64_t dAddr, uint64_t dpAddr, uint64_t pAddr, uint64_t dsAddr, int32_t rowCnt, float scaleF,
    int32_t rowStride = 128)
{
    using namespace AscendC;
    using namespace AscendC::Reg;
    RegTensor<float> vregGrad, vregSrc, vregSub, vregSfm, vregMul;
    MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
    for (int32_t m = 0; m < rowCnt; ++m) {
        LoadAlign<float, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_BRC_B32>(vregGrad, ((__ubuf__ float*&)dAddr), 1);
        LoadAlign<float, PostLiteral::POST_MODE_UPDATE>(vregSrc, ((__ubuf__ float*&)dpAddr), 64);
        Sub(vregSub, vregSrc, vregGrad, pregFull);
        LoadAlign<float, PostLiteral::POST_MODE_UPDATE>(vregSfm, ((__ubuf__ float*&)pAddr), 64);
        Mul(vregMul, vregSub, vregSfm, pregFull);
        (void)scaleF;
        StoreAlign<float, PostLiteral::POST_MODE_UPDATE>(((__ubuf__ float*&)dsAddr), vregMul, 64, pregFull);

        LoadAlign<float, PostLiteral::POST_MODE_UPDATE>(vregSrc, ((__ubuf__ float*&)dpAddr), 64);
        Sub(vregSub, vregSrc, vregGrad, pregFull);
        LoadAlign<float, PostLiteral::POST_MODE_UPDATE>(vregSfm, ((__ubuf__ float*&)pAddr), 64);
        Mul(vregMul, vregSub, vregSfm, pregFull);
        StoreAlign<float, PostLiteral::POST_MODE_UPDATE>(((__ubuf__ float*&)dsAddr), vregMul, 64, pregFull);
        if (rowStride > 128) {
            dpAddr += (uint64_t)(rowStride - 128) * sizeof(float);
            pAddr += (uint64_t)(rowStride - 128) * sizeof(float);
            dsAddr += (uint64_t)(rowStride - 128) * sizeof(float);
        }
    }
}

__simd_vf__ inline void FabTruncPadCols(uint64_t addr, int32_t rowCnt, int32_t s2Valid, int32_t rowStride = 128)
{
    using namespace AscendC;
    using namespace AscendC::Reg;
    RegTensor<float> vregVal, vregZero;
    Duplicate(vregZero, 0.0f);
    MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
    __ubuf__ float* p = (__ubuf__ float*)addr;
    if (s2Valid > 64) {
        uint32_t nValid = (uint32_t)(s2Valid - 64);
        MaskReg pregValid = UpdateMask<float>(nValid);
        for (int32_t m = 0; m < rowCnt; ++m) {
            LoadAlign<float, LoadDist::DIST_NORM>(vregVal, p + 64);
            Select(vregVal, vregVal, vregZero, pregValid);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(p + 64, vregVal, pregFull);
            p += rowStride;
        }
    } else if (s2Valid <= 0) {
        for (int32_t m = 0; m < rowCnt; ++m) {
            StoreAlign<float, StoreDist::DIST_NORM_B32>(p, vregZero, pregFull);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(p + 64, vregZero, pregFull);
            p += rowStride;
        }
    } else {
        uint32_t nValid = (uint32_t)s2Valid;
        MaskReg pregValid = UpdateMask<float>(nValid);
        for (int32_t m = 0; m < rowCnt; ++m) {
            LoadAlign<float, LoadDist::DIST_NORM>(vregVal, p);
            Select(vregVal, vregVal, vregZero, pregValid);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(p, vregVal, pregFull);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(p + 64, vregZero, pregFull);
            p += rowStride;
        }
    }
}

template <class Dtype, uint32_t HDIM>
CATLASS_DEVICE void FA950Post6AImpl(
    Catlass::Arch::Resource<Catlass::Arch::Ascend950>& res, GM_ADDR cuSeqlensQ, GM_ADDR cuSeqlensKv, GM_ADDR tiling,
    GM_ADDR workspace, GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, GM_ADDR partOff = nullptr);

template <
    class Dtype, uint32_t HEAD_DIM, bool IS_ATTEN_MASK, class BlockMmadQK_, class BlockMmadPV_, class BlockMmadDQ_,
    class BlockMmadKV_>
class Ascend950FAGBackward {
public:
    using ArchTag = Arch::Ascend950;
    using ConstInfo = FABConstInfo;

    CATLASS_DEVICE Ascend950FAGBackward()
    {}

    CATLASS_DEVICE void Init(FABKernelParams const& params)
    {
        constInfo_.tilingData = (__gm__ FABTilingData*)params.tiling;
        constInfo_.q = params.q;
        constInfo_.k = params.k;
        constInfo_.v = params.v;
        constInfo_.o = params.o;
        constInfo_.dO = params.dO;
        constInfo_.lse = params.lse;
        constInfo_.lseT = params.lseT;
        constInfo_.cuSeqlensQ = params.cuSeqlensQ;
        constInfo_.cuSeqlensKv = params.cuSeqlensKv;
        constInfo_.bnS2Prefix = params.bnS2Prefix;
        constInfo_.workspace = params.workspace;
        constInfo_.dq = params.dq;
        constInfo_.dk = params.dk;
        constInfo_.dv = params.dv;
        constInfo_.sync = params.sync;
        constInfo_.dRow = params.dRow;
        constInfo_.cuSeqlensQOrig = params.cuSeqlensQOrig;
        constInfo_.cuSeqlensKvOrig = params.cuSeqlensKvOrig;
        constInfo_.partOff = params.partOff;

        int64_t blockIdx = AscendC::GetBlockIdx();
        const auto& mc = constInfo_.tilingData->multiCoreParams;
        if ASCEND_IS_AIC {
            const int64_t aicIdx = blockIdx;
            if (aicIdx >= 0 && aicIdx < mc.coreNum) {
                constInfo_.blockStartIdx = mc.blockStartIdx[aicIdx];
                constInfo_.blockEndIdx = mc.blockEndIdx[aicIdx];
            } else {
                constInfo_.blockStartIdx = 0;
                constInfo_.blockEndIdx = 0;
            }
        } else {
            if ((blockIdx >> 1) < mc.coreNum) {
                constInfo_.blockStartIdx = mc.blockStartIdx[blockIdx >> 1];
                constInfo_.blockEndIdx = mc.blockEndIdx[blockIdx >> 1];
            } else {
                constInfo_.blockStartIdx = 0;
                constInfo_.blockEndIdx = 0;
            }
        }
    }

    CATLASS_DEVICE void operator()(FABKernelParams const& params)
    {
        Init(params);
        if ASCEND_IS_AIC {
            ProcessCube();
        } else {
            ProcessVector();
        }
        ExitChain();
    }

private:
    bool dqNoAtomic_ = true;
    __gm__ uint8_t* aicSyncBase_ = nullptr;
    AscendC::GlobalTensor<int32_t> aicMbProg_;
    int32_t aicProgSeen_ = 0;
    CATLASS_DEVICE void ExitChain()
    {
        __gm__ uint8_t* exitMb = (__gm__ uint8_t*)constInfo_.sync + fab::SYNC_MB_EXIT_OFF;
        if ASCEND_IS_AIC {
            AscendC::GlobalTensor<int32_t> mbExit;
            mbExit.SetGlobalBuffer((__gm__ int32_t*)(exitMb + AscendC::GetBlockIdx() * fab::SYNC_MB_EXIT_STRIDE));
            fab::MbPost(mbExit, 1);
            AscendC::SyncAll<false>();
        }
        if ASCEND_IS_AIV {
            AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
            AscendC::SyncAll<false>();
            FA950Post6AImpl<Dtype, HEAD_DIM>(
                resource_, constInfo_.cuSeqlensQOrig, constInfo_.cuSeqlensKvOrig, (GM_ADDR)constInfo_.tilingData,
                constInfo_.workspace, constInfo_.dq, constInfo_.dk, constInfo_.dv, constInfo_.partOff);
        }
    }

    CATLASS_DEVICE static void DecodeTask(
        const __gm__ int64_t* bnS2Prefix, int64_t batch, int64_t qHeads, const __gm__ int64_t* cuQ,
        const __gm__ int64_t* cuKv, int64_t t, int64_t chunkW, int64_t chunkOrder, int64_t& b, int64_t& n, int64_t& s2o,
        int64_t& ck)
    {
        int64_t lo = 0, hi = batch;
        while (lo + 1 < hi) {
            int64_t mid = (lo + hi) / 2;
            if (bnS2Prefix[mid] <= t) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        b = lo;
        const int64_t rem = t - bnS2Prefix[b];
        int64_t s2oCnt = (cuKv[b + 1] - cuKv[b] + FAB_OUTER_BLOCK - 1) / FAB_OUTER_BLOCK;
        if (s2oCnt < 1) {
            s2oCnt = 1;
        }
        int64_t nCh = 1;
        if (chunkW > 0) {
            const int64_t s1oCnt = (cuQ[b + 1] - cuQ[b] + FAB_BLOCK_SIZE - 1) / FAB_BLOCK_SIZE;
            nCh = (s1oCnt + chunkW - 1) / chunkW;
            if (nCh < 1) {
                nCh = 1;
            }
        }
        const int64_t perN = s2oCnt * nCh;
        n = rem / perN;
        const int64_t r2 = rem % perN;
        if (chunkOrder != 0) {
            s2o = r2 / nCh;
            ck = r2 % nCh;
        } else {
            ck = r2 / s2oCnt;
            s2o = r2 % s2oCnt;
        }
    }

    struct DpGate {
        bool active;
        CATLASS_DEVICE void operator()()
        {
            if (!active) {
                return;
            }
            AscendC::CrossCoreWaitFlag<fab::SYNC_MODE, PIPE_MTE1>(Catlass::Gemm::Block::FAG950::CC_V3D_FLAG);
            AscendC::CrossCoreWaitFlag<fab::SYNC_MODE, PIPE_MTE1>(16 + Catlass::Gemm::Block::FAG950::CC_V3D_FLAG);
        }
    };
    CATLASS_DEVICE void ProcessCube()
    {
        const __gm__ FABTilingData* td = constInfo_.tilingData;
        auto& ip = td->inputParams;
        const int64_t totalQ = ip.totalQ;
        const int64_t qHeads = ip.qHeads;
        const int64_t kvHeads = ip.kvHeads;
        const int64_t headSize = ip.headSize;
        const int64_t totalKv = ip.totalKv;
        const int64_t gqa = qHeads / kvHeads;
        const int32_t s1 = FAB_BLOCK_SIZE;
        const int32_t s2 = FAB_BLOCK_SIZE;
        const uint64_t wsDQ = ip.dqWorkSpaceOffset;
        const uint64_t wsDK = ip.dkWorkSpaceOffset;
        const uint64_t wsDV = ip.dvWorkSpaceOffset;
        const __gm__ int64_t* bnS2Prefix = (const __gm__ int64_t*)constInfo_.bnS2Prefix;
        const __gm__ int64_t* cuQ = (const __gm__ int64_t*)constInfo_.cuSeqlensQ;
        const __gm__ int64_t* cuKv = (const __gm__ int64_t*)constInfo_.cuSeqlensKv;

        AscendC::GlobalTensor<Dtype> gmQ, gmK, gmV, gmDo;
        gmQ.SetGlobalBuffer((__gm__ Dtype*)constInfo_.q);
        gmK.SetGlobalBuffer((__gm__ Dtype*)constInfo_.k);
        gmV.SetGlobalBuffer((__gm__ Dtype*)constInfo_.v);
        gmDo.SetGlobalBuffer((__gm__ Dtype*)constInfo_.dO);
        auto layoutQ = tla::MakeLayout<Dtype, layout::RowMajor>(totalQ, qHeads * headSize);
        auto layoutK = tla::MakeLayout<Dtype, layout::ColumnMajor>(kvHeads * headSize, totalQ);
        auto layoutV = tla::MakeLayout<Dtype, layout::ColumnMajor>(kvHeads * headSize, totalQ);
        auto layoutDo = tla::MakeLayout<Dtype, layout::RowMajor>(totalQ, qHeads * headSize);
        auto tensorQ = tla::MakeTensor(gmQ, layoutQ, Arch::PositionGM{});
        auto tensorK = tla::MakeTensor(gmK, layoutK, Arch::PositionGM{});
        auto tensorV = tla::MakeTensor(gmV, layoutV, Arch::PositionGM{});
        auto tensorDo = tla::MakeTensor(gmDo, layoutDo, Arch::PositionGM{});
        auto tensorKRM = tla::MakeTensor(
            gmK, tla::MakeLayout<Dtype, layout::RowMajor>(totalKv, kvHeads * headSize), Arch::PositionGM{});

        AscendC::GlobalTensor<float> gmWsDQ, gmWsDK, gmWsDV;
        gmWsDQ.SetGlobalBuffer((__gm__ float*)((__gm__ uint8_t*)constInfo_.workspace + wsDQ));
        gmWsDK.SetGlobalBuffer((__gm__ float*)((__gm__ uint8_t*)constInfo_.workspace + wsDK));
        gmWsDV.SetGlobalBuffer((__gm__ float*)((__gm__ uint8_t*)constInfo_.workspace + wsDV));
        auto tensorWsDQ = tla::MakeTensor(
            gmWsDQ, tla::MakeLayout<float, layout::RowMajor>(totalQ, qHeads * headSize), Arch::PositionGM{});
        const int64_t wsRowsPart =
            (static_cast<int64_t>(ip.dkPartRows) > totalKv) ? static_cast<int64_t>(ip.dkPartRows) : totalKv;
        auto tensorWsDK = tla::MakeTensor(
            gmWsDK, tla::MakeLayout<float, layout::RowMajor>(wsRowsPart, kvHeads * headSize), Arch::PositionGM{});
        auto tensorWsDV = tla::MakeTensor(
            gmWsDV, tla::MakeLayout<float, layout::RowMajor>(wsRowsPart, kvHeads * headSize), Arch::PositionGM{});

        AscendC::GlobalTensor<int32_t> blockTable;
        blockTable.SetGlobalBuffer((__gm__ int32_t*)constInfo_.workspace);

        constexpr bool defer2 = (HEAD_DIM == 64);
        const uint32_t dsSlots = defer2 ? 3u : ((HEAD_DIM == 128) ? 3u : 2u);
        __gm__ uint8_t* syncBase = (__gm__ uint8_t*)constInfo_.sync;
        __gm__ uint8_t* mbBase = syncBase + fab::SYNC_MB_V_OFF;
        AscendC::GlobalTensor<int32_t> mbV0, mbV1;
        mbV0.SetGlobalBuffer((__gm__ int32_t*)(mbBase + AscendC::GetBlockIdx() * fab::SYNC_MB_V_STRIDE));
        mbV1.SetGlobalBuffer((__gm__ int32_t*)(mbBase + AscendC::GetBlockIdx() * fab::SYNC_MB_V_STRIDE + 64));
        aicSyncBase_ = syncBase;
        aicMbProg_.SetGlobalBuffer(
            (__gm__ int32_t*)(syncBase + fab::SYNC_AIV_PROG_OFF + AscendC::GetBlockIdx() * fab::SYNC_AIV_PROG_STRIDE));
        aicProgSeen_ = 0;

        auto sUb = resource_.ubBuf.template GetBufferByByte<float>(0);
        auto layoutS = tla::MakeLayout<float, layout::RowMajor>(s1, s2);
        auto dpUb = resource_.ubBuf.template GetBufferByByte<float>(128 * 1024);
        auto dpUb2 = resource_.ubBuf.template GetBufferByByte<float>(64 * 1024);
        auto layoutDp = tla::MakeLayout<float, layout::RowMajor>(s1, s2);

        uint32_t l1BufAddrStart = 0;
        uint32_t l0CBufAddrStart = (headSize > 128) ? (uint32_t)(128 * 1024) : 0u;
        BlockMmadQK_ blockMmadQK(resource_, l1BufAddrStart, l0CBufAddrStart);
        const auto l1l = fab::GetFabL1Layout6A((uint32_t)headSize);
        const uint32_t doL1Base = (headSize > 128) ? (224 * 1024) : l1BufAddrStart;
        const uint32_t doL1SlotBase[2] = {doL1Base, (uint32_t)l1l.do5};
        auto dOL1 = resource_.l1Buf.template GetBufferByByte<Dtype>(doL1Base);
        l1BufAddrStart += s1 * headSize * sizeof(Dtype);
        uint32_t pvL1Start = (headSize >= 256) ? (384 * 1024) : ((headSize > 128) ? (160 * 1024) : l1BufAddrStart);
        BlockMmadPV_ blockMmadPV(resource_, pvL1Start, l0CBufAddrStart);

        const int64_t fStep = td->multiCoreParams.flatStride;
        const int64_t chunkW = td->multiCoreParams.chunkW;
        const int64_t chunkOrder = td->multiCoreParams.chunkOrder;
        const int64_t chunkAlign = td->multiCoreParams.chunkAlign;
        const __gm__ int64_t* partTbl = (const __gm__ int64_t*)constInfo_.partOff;
        const bool dkvPart = (partTbl != nullptr) && (ip.dkPartRows > 0);
        dqNoAtomic_ = true;
        for (int64_t bb_ = 0; bb_ < ip.batch; ++bb_) {
            if (cuKv[bb_ + 1] - cuKv[bb_] > (int64_t)FAB_OUTER_BLOCK) {
                dqNoAtomic_ = false;
                break;
            }
        }
        const int32_t aicCoreIdx = (int32_t)AscendC::GetBlockIdx();
        int64_t partB = -1, partRowBase = 0;
        if (headSize < 128) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(Catlass::Gemm::Block::FAG950::FIX_DK_L0C);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(Catlass::Gemm::Block::FAG950::FIX_DV_L0C);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(Catlass::Gemm::Block::FAG950::FIX_DQ_L0C);
        }
        {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(fab::EV_DO_SLOT0);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(fab::EV_DO_SLOT1);
        }
        int64_t blkCnt = 0;
        int64_t pS1G = 0, pS2G = 0, pS1Real = 0, pS2Real = 0, pQHead = 0, pKvHead = 0;
        int64_t pS2Row = 0;
        uint32_t pSlot = 0;
        uint32_t pDslot = 0;
        bool pPend = false, pInitC = false, pLastS1 = false;
        int64_t qS1G = 0, qS2G = 0, qS1Real = 0, qS2Real = 0, qQHead = 0, qKvHead = 0;
        int64_t qS2Row = 0;
        uint32_t qSlot = 0, qDslot = 0;
        bool qPend = false, qInitC = false, qLastS1 = false;
        int64_t k3S2GLoaded = -1, k3KvHLoaded = -1, k3S2RLoaded = -1;
        int64_t k2S2GLoaded = -1, k2KvHLoaded = -1, k2S2RLoaded = -1;
        uint32_t qkSlotGen = 0;
        for (int64_t f = constInfo_.blockStartIdx; f < constInfo_.blockEndIdx; f += fStep ? fStep : 1) {
            int64_t b, n, s2o, ck;
            DecodeTask(bnS2Prefix, ip.batch, qHeads, cuQ, cuKv, f, chunkW, chunkOrder, b, n, s2o, ck);
            const int64_t qHead = n;
            const int64_t kvHead = n / gqa;
            const int64_t s2Start = s2o * FAB_OUTER_BLOCK;
            const int64_t s2G = cuKv[b] + s2Start;
            const int64_t s2Real =
                ((FAB_OUTER_BLOCK < (cuKv[b + 1] - cuKv[b] - s2Start)) ? FAB_OUTER_BLOCK :
                                                                         (cuKv[b + 1] - cuKv[b] - s2Start));
            const int64_t s1oCnt = (cuQ[b + 1] - cuQ[b] + FAB_BLOCK_SIZE - 1) / FAB_BLOCK_SIZE;
            const int64_t s1oBegin = (IS_ATTEN_MASK ? s2o * FAB_OUTER_RATIO : 0);
            int64_t cBegin = s1oBegin, cEnd = s1oCnt;
            if (chunkW > 0) {
                cBegin = (chunkAlign != 0) ? (ck * chunkW) : (s1oBegin + ck * chunkW);
                cEnd = ((cBegin + chunkW < s1oCnt) ? (cBegin + chunkW) : s1oCnt);
                if (chunkAlign != 0 && cBegin < s1oBegin) {
                    cBegin = s1oBegin;
                }
                if (cBegin >= cEnd) {
                    continue;
                }
            }
            int64_t s2Row = s2G;
            if (dkvPart) {
                if (b != partB) {
                    partB = b;
                    partRowBase = partTbl[(int64_t)aicCoreIdx * (ip.batch + 1) + b];
                }
                s2Row = partRowBase + s2Start;
            }
            for (int64_t s1o = cBegin; s1o < cEnd; s1o++) {
                blkCnt++;
                const int64_t s1Start = s1o * FAB_BLOCK_SIZE;
                const int64_t s1G = cuQ[b] + s1Start;
                const int64_t s1Real =
                    ((FAB_BLOCK_SIZE < (cuQ[b + 1] - cuQ[b] - s1Start)) ? FAB_BLOCK_SIZE :
                                                                          (cuQ[b + 1] - cuQ[b] - s1Start));
                const uint32_t slot = (uint32_t)(blkCnt & 1);
                const int64_t sSlot =
                    ((HEAD_DIM <= 128) ? ((int64_t)slot * 2 * fab::VECTOR_BASEM * FAB_BLOCK_SIZE) :
                                         ((int64_t)slot * fab::VECTOR_BASEM * FAB_BLOCK_SIZE));

                if (headSize > 128 && pPend) {
                    const int32_t rc = fab::MbWait2(mbV0, mbV1, syncBase, (int32_t)(blkCnt - 2), fab::FAB_SPIN_MAX);
                    if (rc != 0) {
                        fab::MbFail(syncBase, fab::SYNC_ERR_AIC_OFF, rc);
                        return;
                    }
                }

                auto tensorInQ = tla::GetTile(
                    tensorQ, tla::MakeCoord((int32_t)s1G, (int32_t)(qHead * headSize)),
                    tla::MakeShape((int32_t)s1Real, (int32_t)headSize));
                auto tensorInK = tla::GetTile(
                    tensorK, tla::MakeCoord((int32_t)(kvHead * headSize), (int32_t)s2G),
                    tla::MakeShape((int32_t)headSize, (int32_t)s2Real));
                auto actualShapeQK = tla::MakeShape((int32_t)s1Real, (int32_t)s2Real, (int32_t)headSize);
                auto tensorSCur = tla::MakeTensor(sUb[sSlot], layoutS, Arch::PositionUB{});
                const bool copyK2 = (s2G != k2S2GLoaded) || (kvHead != k2KvHLoaded) || (s2Real != k2S2RLoaded);
                if constexpr (HEAD_DIM == 64) {
                    using TC = typename BlockMmadQK_::TileCopy;
                    const uint32_t fillQ = fab::v2::Pool<fab::v2::Buf::L1_Q>::FillId(0);
                    auto layQ0 = tla::MakeLayout<Dtype, typename TC::LayoutTagL1A>((int32_t)s1Real, (int32_t)headSize);
                    auto qL10 = tla::MakeTensor(blockMmadQK.L1ATensor(), layQ0, Arch::PositionL1{});
                    using CpQ0 = typename TC::template CopyGmToL1A<decltype(tensorInQ)>;
                    CpQ0 cpQ0;
                    cpQ0(
                        tla::GetTile(qL10, tla::MakeCoord(0, 0), tla::MakeShape((int32_t)s1Real, (int32_t)headSize)),
                        tensorInQ);
                    fab::v2::Pool<fab::v2::Buf::L1_Q>::MarkFilled(0);
                    if (copyK2) {
                        auto layK =
                            tla::MakeLayout<Dtype, typename TC::LayoutTagL1B>((int32_t)headSize, (int32_t)s2Real);
                        auto kL1 = tla::MakeTensor(blockMmadQK.L1BTensor(), layK, Arch::PositionL1{});
                        using CpK = typename TC::template CopyGmToL1B<decltype(tensorInK)>;
                        CpK cpK;
                        cpK(tla::GetTile(kL1, tla::MakeCoord(0, 0), tla::MakeShape((int32_t)headSize, (int32_t)s2Real)),
                            tensorInK);
                        fab::v2::Pool<fab::v2::Buf::L1_K>::MarkFilled(0);
                    }
                    const uint32_t qkSlot = qkSlotGen;
                    qkSlotGen ^= 1u;
                    blockMmadQK.LoadA(qkSlot, actualShapeQK, fillQ);
                    blockMmadQK.LoadB(
                        qkSlot, actualShapeQK, copyK2 ? fab::v2::Pool<fab::v2::Buf::L1_K>::FillId(0) : 0xFFu);
                    blockMmadQK.Compute(qkSlot, 0u, actualShapeQK);
                    blockMmadQK.Store(0u, tensorSCur, actualShapeQK);
                } else {
                    blockMmadQK(
                        tensorInQ, tensorInK, tensorSCur, blockTable, actualShapeQK, 0, FAB_BLOCK_SIZE, true, true,
                        copyK2);
                }
                if (copyK2) {
                    k2S2GLoaded = s2G;
                    k2KvHLoaded = kvHead;
                    k2S2RLoaded = s2Real;
                }
                if (!defer2) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>((slot & 1) ? fab::EV_DO_SLOT1 : fab::EV_DO_SLOT0);
                }
                auto dOL1Cur = resource_.l1Buf.template GetBufferByByte<Dtype>(doL1SlotBase[slot & 1]);
                auto layoutDoL1 = tla::MakeLayout<Dtype, typename BlockMmadPV_::TileCopy::LayoutTagL1A>(
                    (int32_t)s1Real, (int32_t)headSize);
                auto tensorDoL1 = tla::MakeTensor(dOL1Cur, layoutDoL1, Arch::PositionL1{});
                auto tensorDoTile = tla::GetTile(
                    tensorDo, tla::MakeCoord((int32_t)s1G, (int32_t)(qHead * headSize)),
                    tla::MakeShape((int32_t)s1Real, (int32_t)headSize));
                using CopyGmToL1Do = typename BlockMmadQK_::TileCopy::template CopyGmToL1A<decltype(tensorDoTile)>;
                CopyGmToL1Do copyGmToL1Do;
                copyGmToL1Do(
                    tla::GetTile(tensorDoL1, tla::MakeCoord(0, 0), tla::MakeShape((int32_t)s1Real, (int32_t)headSize)),
                    tensorDoTile);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(Catlass::Gemm::Block::FAG950::L1Q_DO_SELFPAIR);
                AscendC::CrossCoreSetFlag<fab::SYNC_MODE, PIPE_FIX>(fab::FLAG_C2[slot]);
                AscendC::CrossCoreSetFlag<fab::SYNC_MODE, PIPE_FIX>(16 + fab::FLAG_C2[slot]);
                if (pPend && headSize <= 128) {
                }

                auto dpCur = (HEAD_DIM > 128) ? ((slot & 1) ? dpUb2 : dpUb[0]) : dpUb[0];
                {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(Catlass::Gemm::Block::FAG950::L1Q_DO_SELFPAIR);
                }
                auto tensorInV = tla::GetTile(
                    tensorV, tla::MakeCoord((int32_t)(kvHead * headSize), (int32_t)s2G),
                    tla::MakeShape((int32_t)headSize, (int32_t)s2Real));
                auto actualShapePV = tla::MakeShape((int32_t)s1Real, (int32_t)s2Real, (int32_t)headSize);
                auto tensorDpCur = tla::MakeTensor(dpCur, layoutDp, Arch::PositionUB{});
                {
                    auto dOL1Cur = resource_.l1Buf.template GetBufferByByte<Dtype>(doL1SlotBase[slot & 1]);
                    auto layoutDoL1 = tla::MakeLayout<Dtype, typename BlockMmadPV_::TileCopy::LayoutTagL1A>(
                        (int32_t)s1Real, (int32_t)headSize);
                    auto tensorDoL1 = tla::MakeTensor(dOL1Cur, layoutDoL1, Arch::PositionL1{});
                    {
                        if (pPend && headSize <= 128 && (blkCnt % fab::FAB_GATE_STRIDE) == 0 &&
                            !fab::MbGateProg(
                                aicMbProg_, aicSyncBase_, (int32_t)(blkCnt - 1), aicProgSeen_,
                                fab::FAB_ERR_AIC_V3_STALL)) {
                            return;
                        }
                        DpGate dpGate{(pPend && headSize <= 128)};
                        blockMmadPV(
                            tensorDoL1, tensorInV, tensorDpCur, blockTable, actualShapePV, 0, FAB_BLOCK_SIZE, true,
                            dpGate);
                    }
                }
                {
                    const bool issueNow = defer2 ? qPend : pPend;
                    if (issueNow) {
                        const int64_t iS1G = defer2 ? qS1G : pS1G;
                        const int64_t iS2G = defer2 ? qS2G : pS2G;
                        const int64_t iS1Real = defer2 ? qS1Real : pS1Real;
                        const int64_t iS2Real = defer2 ? qS2Real : pS2Real;
                        const int64_t iS2Row = defer2 ? qS2Row : pS2Row;
                        const int64_t iQHead = defer2 ? qQHead : pQHead;
                        const int64_t iKvHead = defer2 ? qKvHead : pKvHead;
                        const uint32_t iSlot = defer2 ? qSlot : pSlot;
                        const bool iInitC = defer2 ? qInitC : pInitC;
                        const bool iLastS1 = defer2 ? qLastS1 : pLastS1;
                        const uint32_t iDslot = defer2 ? qDslot : pDslot;
                        const bool copyK3 = (headSize != 192) && (headSize < 256) &&
                                            ((headSize > 128) || (iS2G != k3S2GLoaded) || (iKvHead != k3KvHLoaded) ||
                                             (iS2Real != k3S2RLoaded));
                        const uint32_t pSlotL0 = (headSize <= 128) ? (iSlot ^ 1) : 0;
                        if ((blkCnt % fab::FAB_GATE_STRIDE) == 0 &&
                            !fab::MbGateProg(
                                aicMbProg_, aicSyncBase_, (int32_t)(defer2 ? (blkCnt - 2) : (blkCnt - 1)), aicProgSeen_,
                                fab::FAB_ERR_AIC_DS_STALL)) {
                            return;
                        }
                        IssueMm345(
                            tensorQ, tensorKRM, tensorDo, tensorWsDQ, tensorWsDK, tensorWsDV, iS1G, iS1Real, iS2G,
                            iS2Row, iS2Real, iQHead, iKvHead, headSize, totalKv, iSlot, iInitC, iLastS1, l1l, copyK3,
                            pSlotL0, doL1Base, iDslot, defer2);
                        if (copyK3) {
                            k3S2GLoaded = iS2G;
                            k3KvHLoaded = iKvHead;
                            k3S2RLoaded = iS2Real;
                        }
                    }
                    if (defer2) {
                        qS1G = pS1G;
                        qS2G = pS2G;
                        qS1Real = pS1Real;
                        qS2Real = pS2Real;
                        qS2Row = pS2Row;
                        qQHead = pQHead;
                        qKvHead = pKvHead;
                        qSlot = pSlot;
                        qDslot = pDslot;
                        qPend = pPend;
                        qInitC = pInitC;
                        qLastS1 = pLastS1;
                    }
                    pS1G = s1G;
                    pS2G = s2G;
                    pS1Real = s1Real;
                    pS2Real = s2Real;
                    pS2Row = s2Row;
                    pQHead = qHead;
                    pKvHead = kvHead;
                    pSlot = slot;
                    pDslot = (uint32_t)(blkCnt % dsSlots);
                    pInitC = (s1o == cBegin);
                    pLastS1 = (s1o == cEnd - 1);
                    pPend = true;
                }
                AscendC::CrossCoreSetFlag<fab::SYNC_MODE, PIPE_FIX>(fab::FLAG_C1[slot]);
                AscendC::CrossCoreSetFlag<fab::SYNC_MODE, PIPE_FIX>(16 + fab::FLAG_C1[slot]);
                if (headSize == 128 && s1o + 1 < cEnd) {
                    const int64_t s1StartN = (s1o + 1) * FAB_BLOCK_SIZE;
                    const int64_t s1GN = cuQ[b] + s1StartN;
                    const int64_t s1RealN =
                        ((FAB_BLOCK_SIZE < (cuQ[b + 1] - cuQ[b] - s1StartN)) ? FAB_BLOCK_SIZE :
                                                                               (cuQ[b + 1] - cuQ[b] - s1StartN));
                    auto tensorQNext = tla::GetTile(
                        tensorQ, tla::MakeCoord((int32_t)s1GN, (int32_t)(qHead * headSize)),
                        tla::MakeShape((int32_t)s1RealN, (int32_t)headSize));
                    auto shapeQNext = tla::MakeShape((int32_t)s1RealN, (int32_t)s2Real, (int32_t)headSize);
                    blockMmadQK.PreloadNextA(tensorQNext, shapeQNext);
                }
            }
            if (headSize > 128 && pPend) {
                if (!fab::MbGateProg(
                        aicMbProg_, aicSyncBase_, (int32_t)blkCnt, aicProgSeen_, fab::FAB_ERR_AIC_DS_STALL)) {
                    return;
                }
                IssueMm345(
                    tensorQ, tensorKRM, tensorDo, tensorWsDQ, tensorWsDK, tensorWsDV, pS1G, pS1Real, pS2G, pS2Row,
                    pS2Real, pQHead, pKvHead, headSize, totalKv, pSlot, pInitC, pLastS1, l1l, false, 0, doL1Base,
                    pDslot);
                pPend = false;
            }
        }
        if (pPend) {
            const int32_t rc = fab::MbWait2(mbV0, mbV1, syncBase, (int32_t)blkCnt, fab::FAB_SPIN_MAX);
            if (rc != 0) {
                fab::MbFail(syncBase, fab::SYNC_ERR_AIC_OFF, rc);
                return;
            }
            if (defer2 && qPend) {
                if (!fab::MbGateProg(
                        aicMbProg_, aicSyncBase_, (int32_t)(blkCnt - 1), aicProgSeen_, fab::FAB_ERR_AIC_DS_STALL)) {
                    return;
                }
                IssueMm345(
                    tensorQ, tensorKRM, tensorDo, tensorWsDQ, tensorWsDK, tensorWsDV, qS1G, qS1Real, qS2G, qS2Row,
                    qS2Real, qQHead, qKvHead, headSize, totalKv, qSlot, qInitC, qLastS1, l1l, true, 0, doL1Base, qDslot,
                    true);
            }
            if (!fab::MbGateProg(aicMbProg_, aicSyncBase_, (int32_t)blkCnt, aicProgSeen_, fab::FAB_ERR_AIC_DS_STALL)) {
                return;
            }
            IssueMm345(
                tensorQ, tensorKRM, tensorDo, tensorWsDQ, tensorWsDK, tensorWsDV, pS1G, pS1Real, pS2G, pS2Row, pS2Real,
                pQHead, pKvHead, headSize, totalKv, pSlot, pInitC, pLastS1, l1l, (headSize != 192), 0, doL1Base, pDslot,
                defer2);
        }
    }

    template <class TensorQ, class TensorK, class TensorDo, class TensorWsDQ, class TensorWsDK, class TensorWsDV>
    CATLASS_DEVICE void IssueMm345(
        TensorQ& tensorQ, TensorK& tensorK, TensorDo& tensorDo, TensorWsDQ& tensorWsDQ, TensorWsDK& tensorWsDK,
        TensorWsDV& tensorWsDV, int64_t s1G, int64_t s1Real, int64_t s2G, int64_t s2Row, int64_t s2Real, int64_t qHead,
        int64_t kvHead, int64_t headSize, int64_t totalKv, uint32_t slot, bool isInitC, bool isLastS1,
        const decltype(fab::GetFabL1Layout6A(0))& l1l, bool copyK = true, uint32_t l0Slot = 0, uint32_t doSlot0 = 0,
        uint32_t dSlot = 0, bool freshDo = false)
    {
        AscendC::CrossCoreWaitFlag<fab::SYNC_MODE, PIPE_MTE1>(Catlass::Gemm::Block::FAG950::FLAG_V1_L1[dSlot]);
        AscendC::CrossCoreWaitFlag<fab::SYNC_MODE, PIPE_MTE1>(16 + Catlass::Gemm::Block::FAG950::FLAG_V1_L1[dSlot]);
        const bool smallD = (headSize <= 128);
        if ((HEAD_DIM == 128) && smallD) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(3);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(3);
        }
        const uint32_t mm3L0COff = (headSize == 64) ? (uint32_t)0 : (smallD ? (64 * 1024) : (128 * 1024));
        const uint32_t mm4L0COff = 128 * 1024;
        const uint32_t mm5L0COff = smallD ? (192 * 1024) : (uint32_t)0;
        auto dSL1 =
            resource_.l1Buf.template GetBufferByByte<Dtype>((dSlot == 1) ? l1l.dS2 : ((dSlot == 2) ? l1l.dS3 : l1l.dS));
        auto pL1 =
            resource_.l1Buf.template GetBufferByByte<Dtype>((dSlot == 1) ? l1l.p2 : ((dSlot == 2) ? l1l.p3 : l1l.p));

        {
            BlockMmadDQ_ blockMmadDq;
            uint32_t mm3L1Start = l1l.k;
            blockMmadDq.Init(resource_, mm3L1Start, mm3L0COff);
            auto layoutDSL1 = tla::MakeLayout<Dtype, typename BlockMmadDQ_::TileCopy::LayoutTagL1A>(
                (int32_t)FAB_BLOCK_SIZE, (int32_t)s2Real);
            auto tensorDSL1 = tla::MakeTensor(dSL1, layoutDSL1, Arch::PositionL1{});
            auto tensorGmK = tla::GetTile(
                tensorK, tla::MakeCoord((int32_t)s2G, (int32_t)(kvHead * headSize)),
                tla::MakeShape((int32_t)s2Real, (int32_t)headSize));
            const int32_t mmStep3 = smallD ? (int32_t)s1Real : 128;
            for (int32_t mOff = 0; mOff < s1Real; mOff += mmStep3) {
                int32_t curM = (s1Real - mOff < mmStep3) ? (int32_t)(s1Real - mOff) : mmStep3;
                auto dSSub = tla::GetTile(tensorDSL1, tla::MakeCoord(mOff, 0), tla::MakeShape(curM, (int32_t)s2Real));
                auto dQSub = tla::GetTile(
                    tensorWsDQ, tla::MakeCoord((int32_t)(s1G + mOff), (int32_t)(qHead * headSize)),
                    tla::MakeShape(curM, (int32_t)headSize));
                auto shapeMM3 = tla::MakeShape(curM, (int32_t)headSize, (int32_t)s2Real);
                blockMmadDq(dSSub, tensorGmK, dQSub, shapeMM3, true, true, !dqNoAtomic_, copyK, l0Slot);
            }
        }
        {
            BlockMmadKV_ blockMmadDk;
            uint32_t mm4L1Start = l1l.q;
            blockMmadDk.Init(resource_, mm4L1Start, mm4L0COff, Catlass::Gemm::Block::FAG950::KV_DK_EVBASE);
            auto layoutDSL1NZ = tla::MakeLayout<Dtype, layout::nZ>((int32_t)s2Real, (int32_t)s1Real);
            auto tensorDSL1NZ = tla::MakeTensor(dSL1, layoutDSL1NZ, Arch::PositionL1{});
            auto tensorGmQ4 = tla::GetTile(
                tensorQ, tla::MakeCoord((int32_t)s1G, (int32_t)(qHead * headSize)),
                tla::MakeShape((int32_t)s1Real, (int32_t)headSize));
            const int32_t mmStep4 = smallD ? (int32_t)s2Real : 128;
            for (int32_t mOff = 0; mOff < s2Real; mOff += mmStep4) {
                int32_t curM = (s2Real - mOff < mmStep4) ? (int32_t)(s2Real - mOff) : mmStep4;
                auto dSNZSub =
                    tla::GetTile(tensorDSL1NZ, tla::MakeCoord(mOff, 0), tla::MakeShape(curM, (int32_t)s1Real));
                auto dKSub = tla::GetTile(
                    tensorWsDK, tla::MakeCoord((int32_t)(s2Row + mOff), (int32_t)(kvHead * headSize)),
                    tla::MakeShape(curM, (int32_t)headSize));
                auto shapeMM4 = tla::MakeShape(curM, (int32_t)headSize, (int32_t)s1Real);
                blockMmadDk(
                    dSNZSub, tensorGmQ4, dKSub, shapeMM4, smallD ? isInitC : true, smallD ? isLastS1 : true, true,
                    false, l0Slot);
            }
        }
        {
            BlockMmadKV_ blockMmadDv;
            const bool doReuse = (smallD || (headSize >= 192)) && !freshDo;
            uint32_t mm5L1Start = doReuse ? (((slot & 1) ? (uint32_t)l1l.do5 : doSlot0)) : (uint32_t)l1l.do5;
            blockMmadDv.Init(
                resource_, mm5L1Start, mm5L0COff, Catlass::Gemm::Block::FAG950::KV_DV_EVBASE, doReuse, doReuse,
                smallD ? (Catlass::Gemm::Block::FAG950::KV_DV_EVBASE + 1) :
                         Catlass::Gemm::Block::FAG950::CELL_DV_L0A_H128,
                smallD ? (Catlass::Gemm::Block::FAG950::KV_DV_EVBASE + 2) :
                         Catlass::Gemm::Block::FAG950::CELL_DV_L0B_H128);
            auto layoutPL1NZ = tla::MakeLayout<Dtype, layout::nZ>((int32_t)s2Real, (int32_t)s1Real);
            auto tensorPL1NZ = tla::MakeTensor(pL1, layoutPL1NZ, Arch::PositionL1{});
            auto tensorGmDo5 = tla::GetTile(
                tensorDo, tla::MakeCoord((int32_t)s1G, (int32_t)(qHead * headSize)),
                tla::MakeShape((int32_t)s1Real, (int32_t)headSize));
            const int32_t mmStep5 = smallD ? (int32_t)s2Real : 128;
            for (int32_t mOff = 0; mOff < s2Real; mOff += mmStep5) {
                int32_t curM = (s2Real - mOff < mmStep5) ? (int32_t)(s2Real - mOff) : mmStep5;
                auto pSub = tla::GetTile(tensorPL1NZ, tla::MakeCoord(mOff, 0), tla::MakeShape(curM, (int32_t)s1Real));
                auto dVSub = tla::GetTile(
                    tensorWsDV, tla::MakeCoord((int32_t)(s2Row + mOff), (int32_t)(kvHead * headSize)),
                    tla::MakeShape(curM, (int32_t)headSize));
                auto shapeMM5 = tla::MakeShape(curM, (int32_t)headSize, (int32_t)s1Real);
                blockMmadDv(pSub, tensorGmDo5, dVSub, shapeMM5, isInitC, isLastS1, true, doReuse, l0Slot);
            }
            if (doReuse) {
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>((slot & 1) ? fab::EV_DO_SLOT1 : fab::EV_DO_SLOT0);
            }
        }
    }

    CATLASS_DEVICE void ProcessVector()
    {
        const int32_t sub = AscendC::GetSubBlockIdx();
        const __gm__ FABTilingData* td = constInfo_.tilingData;
        auto& ip = td->inputParams;
        const int64_t qHeads = ip.qHeads;
        const int64_t headSize = ip.headSize;
        const int32_t s2 = FAB_BLOCK_SIZE;
        const int32_t rows = fab::VECTOR_BASEM;
        const int32_t rowBase = sub * rows;
        const auto l1l = fab::GetFabL1Layout6A((uint32_t)headSize);
        const auto ubL = fab::GetFabAivUbLayout((uint32_t)headSize);
        auto sUb = resource_.ubBuf.template GetBufferByByte<float>(ubL.sUb);
        auto dpUb = resource_.ubBuf.template GetBufferByByte<float>(ubL.dpUb);
        auto dpUb2 = resource_.ubBuf.template GetBufferByByte<float>(64 * 1024);
        auto vtmpA = resource_.ubBuf.template GetBufferByByte<float>(ubL.vtmpA);
        auto vtmpB = resource_.ubBuf.template GetBufferByByte<float>(ubL.vtmpB);
        auto dOIn = resource_.ubBuf.template GetBufferByByte<Dtype>(ubL.dOIn);
        auto OIn = resource_.ubBuf.template GetBufferByByte<Dtype>(ubL.OIn);
        auto dBuf = resource_.ubBuf.template GetBufferByByte<float>(ubL.dBuf);
        auto reduceTmp = resource_.ubBuf.template GetBufferByByte<uint8_t>(ubL.dBuf + rows * sizeof(float));
        static_assert(fab::FAB_ZN_PANEL_BYTES <= 32u * 1024u, "zn panel slot must fit in sUb tail");
        auto dSHalfUbVf = resource_.ubBuf.template GetBufferByByte<Dtype>(ubL.sUb + 96u * 1024u);
        auto pHalfUb = resource_.ubBuf.template GetBufferByByte<Dtype>(ubL.vtmpB);

        AscendC::GlobalTensor<Dtype> gmDo, gmO;
        gmDo.SetGlobalBuffer((__gm__ Dtype*)constInfo_.dO);
        gmO.SetGlobalBuffer((__gm__ Dtype*)constInfo_.o);
        AscendC::GlobalTensor<float> gmLseT;
        gmLseT.SetGlobalBuffer((__gm__ float*)constInfo_.lseT);
        AscendC::DataCopyParams dcp;
        dcp.blockCount = rows;
        dcp.blockLen = (uint16_t)(headSize / 16);
        dcp.srcGap = (uint16_t)((qHeads * headSize - headSize) / 16);
        dcp.dstGap = 0;
        AscendC::DataCopyParams dcpD;
        dcpD.blockCount = 1;
        dcpD.blockLen = 8;
        dcpD.srcGap = 0;
        dcpD.dstGap = 0;
        AscendC::DataCopyParams dcpLse;
        dcpLse.blockCount = 1;
        dcpLse.blockLen = (uint16_t)(rows * sizeof(float) / 32);
        dcpLse.srcGap = 0;
        dcpLse.dstGap = 0;

        const float scale = ip.scaleValue;
        const int64_t totalQ = ip.totalQ;
        const bool usePreD = (constInfo_.dRow != nullptr);
        AscendC::GlobalTensor<float> gmDRowT;
        if (usePreD) {
            gmDRowT.SetGlobalBuffer((__gm__ float*)constInfo_.dRow);
        }

        const __gm__ int64_t* bnS2Prefix = (const __gm__ int64_t*)constInfo_.bnS2Prefix;
        const __gm__ int64_t* cuQ = (const __gm__ int64_t*)constInfo_.cuSeqlensQ;
        const __gm__ int64_t* cuKv = (const __gm__ int64_t*)constInfo_.cuSeqlensKv;
        const __gm__ int64_t* cuKvOrig = (const __gm__ int64_t*)constInfo_.cuSeqlensKvOrig;
        const int64_t aivCore = AscendC::GetBlockIdx() >> 1;
        __gm__ uint8_t* mbBase = (__gm__ uint8_t*)constInfo_.sync + fab::SYNC_MB_V_OFF;
        AscendC::GlobalTensor<int32_t> mbV;
        mbV.SetGlobalBuffer(
            (__gm__ int32_t*)(mbBase + aivCore * fab::SYNC_MB_V_STRIDE + (AscendC::GetBlockIdx() & 1) * 64));
        __gm__ uint8_t* aivSyncBase = (__gm__ uint8_t*)constInfo_.sync;
        AscendC::GlobalTensor<int32_t> mbProg;
        mbProg.SetGlobalBuffer(
            (__gm__ int32_t*)(aivSyncBase + fab::SYNC_AIV_PROG_OFF + aivCore * fab::SYNC_AIV_PROG_STRIDE));
        constexpr uint32_t dsSlotsVConst_ = (HEAD_DIM <= 128) ? 3u : 2u;

        int64_t fStart = td->multiCoreParams.blockStartIdx[aivCore];
        int64_t fEnd = td->multiCoreParams.blockEndIdx[aivCore];
        const int64_t fStep = td->multiCoreParams.flatStride;
        const int64_t chunkW = td->multiCoreParams.chunkW;
        const int64_t chunkOrder = td->multiCoreParams.chunkOrder;
        const int64_t chunkAlign = td->multiCoreParams.chunkAlign;
        constexpr bool flagRel = (HEAD_DIM <= 128);

        int64_t blkCnt = 0;
        for (int64_t f = fStart; f < fEnd; f += fStep ? fStep : 1) {
            int64_t b, n, s2o, ck;
            DecodeTask(bnS2Prefix, ip.batch, qHeads, cuQ, cuKv, f, chunkW, chunkOrder, b, n, s2o, ck);
            const int64_t qh = n;
            const int64_t s1oCnt = (cuQ[b + 1] - cuQ[b] + FAB_BLOCK_SIZE - 1) / FAB_BLOCK_SIZE;
            const int64_t s2G = cuKv[b] + s2o * FAB_OUTER_BLOCK;
            const int64_t s2LenOrig = cuKvOrig[b + 1] - cuKvOrig[b] - s2o * FAB_OUTER_BLOCK;
            const int64_t s2Real = (s2LenOrig > FAB_BLOCK_SIZE) ? FAB_BLOCK_SIZE : ((s2LenOrig > 0) ? s2LenOrig : 0);
            const int64_t s1oBegin = (IS_ATTEN_MASK ? s2o * FAB_OUTER_RATIO : 0);
            int64_t cBegin = s1oBegin, cEnd = s1oCnt;
            if (chunkW > 0) {
                cBegin = (chunkAlign != 0) ? (ck * chunkW) : (s1oBegin + ck * chunkW);
                cEnd = ((cBegin + chunkW < s1oCnt) ? (cBegin + chunkW) : s1oCnt);
                if (chunkAlign != 0 && cBegin < s1oBegin) {
                    cBegin = s1oBegin;
                }
                if (cBegin >= cEnd) {
                    continue;
                }
            }
            bool dNextReady = false;
            for (int64_t s1o = cBegin; s1o < cEnd; s1o++) {
                const int64_t s1Start = s1o * FAB_BLOCK_SIZE;
                const int64_t s1Real =
                    ((FAB_BLOCK_SIZE < (cuQ[b + 1] - cuQ[b] - s1Start)) ? FAB_BLOCK_SIZE :
                                                                          (cuQ[b + 1] - cuQ[b] - s1Start));
                blkCnt++;
                const uint32_t slot = (uint32_t)(blkCnt & 1);
                const uint32_t dsSlotsV = dsSlotsVConst_;
                const uint32_t dslot = (uint32_t)(blkCnt % dsSlotsV);
                const int64_t vSlot =
                    ((HEAD_DIM <= 128) ? ((int64_t)slot * 2 * fab::VECTOR_BASEM * FAB_BLOCK_SIZE) :
                                         ((int64_t)slot * fab::VECTOR_BASEM * FAB_BLOCK_SIZE));
                auto sUbCur = sUb[vSlot];
                auto dpUbCur = (HEAD_DIM > 128) ? ((slot & 1) ? dpUb2 : dpUb[0]) : dpUb[0];

                {
                    AscendC::CrossCoreWaitFlag<fab::SYNC_MODE, PIPE_V>(fab::FLAG_C2[slot]);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(Catlass::Gemm::Block::FAG950::AIV_V_MTE3_L1WR);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(Catlass::Gemm::Block::FAG950::AIV_V_MTE3_L1WR);
                volatile float sSync = sUbCur.GetValue(0);
                (void)sSync;

                const int64_t s1RowG = cuQ[b] + s1Start + rowBase;
                if (usePreD) {
                    AscendC::DataCopy(dBuf, gmDRowT[qh * totalQ + s1RowG], dcpD);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(Catlass::Gemm::Block::FAG950::AIV_MTE2_V_LOAD);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(Catlass::Gemm::Block::FAG950::AIV_MTE2_V_LOAD);
                } else {
                    const uint32_t seg = (uint32_t)(rows * 64);
                    const uint32_t rsSeg[2] = {(uint32_t)rows, 64};
                    auto reduceTmpS1 = resource_.ubBuf.template GetBufferByByte<uint8_t>(ubL.dOIn);
                    auto reduceTmpS2 = resource_.ubBuf.template GetBufferByByte<uint8_t>(ubL.dOIn);
                    for (int32_t dOff = 0; dOff < (int32_t)headSize; dOff += 64) {
                        if (dOff > 0) {
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(Catlass::Gemm::Block::FAG950::AIV_V_MTE2_UB1);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(Catlass::Gemm::Block::FAG950::AIV_V_MTE2_UB1);
                        }
                        AscendC::DataCopyParams dcpSeg;
                        dcpSeg.blockCount = rows;
                        dcpSeg.blockLen = 4;
                        dcpSeg.srcGap = (uint16_t)((qHeads * headSize - 64) / 16);
                        dcpSeg.dstGap = 0;
                        AscendC::DataCopy(
                            dOIn, gmDo[(int64_t)s1RowG * qHeads * headSize + qh * headSize + dOff], dcpSeg);
                        AscendC::DataCopy(OIn, gmO[(int64_t)s1RowG * qHeads * headSize + qh * headSize + dOff], dcpSeg);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(Catlass::Gemm::Block::FAG950::AIV_MTE2_V_LOAD);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(Catlass::Gemm::Block::FAG950::AIV_MTE2_V_LOAD);
                        AscendC::Cast(vtmpA, dOIn, AscendC::RoundMode::CAST_NONE, seg);
                        AscendC::Cast(vtmpB, OIn, AscendC::RoundMode::CAST_NONE, seg);
                        AscendC::Mul(vtmpA, vtmpA, vtmpB, seg);
                        if (dOff == 0) {
                            AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR>(
                                dBuf, vtmpA, reduceTmpS1, rsSeg, false);
                        } else {
                            AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR>(
                                vtmpB, vtmpA, reduceTmpS2, rsSeg, false);
                            AscendC::Add(dBuf, dBuf, vtmpB, (uint32_t)rows);
                        }
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(Catlass::Gemm::Block::FAG950::AIV_V_MTE3_L1WR);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(Catlass::Gemm::Block::FAG950::AIV_V_MTE3_L1WR);

                {
                    AscendC::CrossCoreWaitFlag<fab::SYNC_MODE, PIPE_V>(fab::FLAG_C1[slot]);
                }
                const bool diagBlock = IS_ATTEN_MASK && (s1RowG < s2G + FAB_BLOCK_SIZE);
                if constexpr (HEAD_DIM <= 128) {
                    if (constInfo_.lseT != nullptr) {
                        auto lseStage = resource_.ubBuf.template GetBufferByByte<float>(ubL.dBuf + 4 * 1024);
                        auto lseB = resource_.ubBuf.template GetBufferByByte<float>(ubL.dBuf + 5 * 1024);
                        AscendC::DataCopy(lseStage, gmLseT[qh * totalQ + s1RowG], dcpLse);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(Catlass::Gemm::Block::FAG950::AIV_MTE2_V_LOAD);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(Catlass::Gemm::Block::FAG950::AIV_MTE2_V_LOAD);
                        AscendC::Adds(lseB, lseStage, 0.0f, rows);
                        FabV2SoftmaxExp<1>(
                            sUbCur.GetPhyAddr(), lseB.GetPhyAddr(), vtmpA.GetPhyAddr(), s1RowG, s2G, scale, rows,
                            diagBlock);
                    } else {
                        AscendC::GlobalTensor<float> gmLse;
                        gmLse.SetGlobalBuffer((__gm__ float*)constInfo_.lse);
                        for (int32_t i = 0; i < rows; i++) {
                            float lseVal = gmLse.GetValue((int64_t)(s1RowG + i) * qHeads + qh);
                            vtmpB[(int64_t)i * 8].SetValue(0, lseVal);
                        }
                        FabV2SoftmaxExp(
                            sUbCur.GetPhyAddr(), vtmpB.GetPhyAddr(), vtmpA.GetPhyAddr(), s1RowG, s2G, scale, rows,
                            diagBlock);
                    }
                } else {
                    if (constInfo_.lseT != nullptr) {
                        auto lseStage = resource_.ubBuf.template GetBufferByByte<float>(ubL.dBuf + 4 * 1024);
                        auto lseB = resource_.ubBuf.template GetBufferByByte<float>(ubL.dBuf + 5 * 1024);
                        AscendC::DataCopy(lseStage, gmLseT[qh * totalQ + s1RowG], dcpLse);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(Catlass::Gemm::Block::FAG950::AIV_MTE2_V_LOAD);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(Catlass::Gemm::Block::FAG950::AIV_MTE2_V_LOAD);
                        AscendC::Adds(lseB, lseStage, 0.0f, rows);
                        FabV2SoftmaxExp<1>(
                            sUbCur.GetPhyAddr(), lseB.GetPhyAddr(), vtmpA.GetPhyAddr(), s1RowG, s2G, scale, rows,
                            diagBlock);
                    } else {
                        AscendC::GlobalTensor<float> gmLse;
                        gmLse.SetGlobalBuffer((__gm__ float*)constInfo_.lse);
                        for (int32_t i = 0; i < rows; i++) {
                            float lseVal = gmLse.GetValue((int64_t)(s1RowG + i) * qHeads + qh);
                            AscendC::Duplicate(vtmpB[i * s2], lseVal, s2);
                        }
                        const uint32_t vecCount = (uint32_t)(rows * s2);
                        AscendC::Muls(vtmpA, sUbCur, scale, vecCount);
                        if constexpr (IS_ATTEN_MASK) {
                            const float minVal = (float)ip.maskMinValue;
                            const int32_t aH = (int32_t)(s2G - s1RowG);
                            const int32_t z0 = (aH < 0) ? 0 : ((aH > rows) ? rows : aH);
                            const int32_t aT = aH + (int32_t)s2 - 1;
                            const int32_t z1 = (aT < 0) ? 0 : ((aT > rows) ? rows : aT);
                            for (int32_t i = 0; i < z0; i++) {
                                AscendC::Duplicate(vtmpA[i * s2], minVal, (uint32_t)s2);
                            }
                            for (int32_t i = z0; i < z1; i++) {
                                int64_t gq = s1RowG + i;
                                int64_t valid64 = gq - s2G + 1;
                                int64_t valid = ((valid64 < 0) ? 0 : ((valid64 > s2) ? s2 : valid64));
                                int32_t nFull8 = (int32_t)(((valid + 7) / 8) * 8);
                                if (nFull8 < s2) {
                                    AscendC::Duplicate(vtmpA[i * s2 + nFull8], minVal, (uint32_t)(s2 - nFull8));
                                }
                                for (int32_t c = (int32_t)valid; c < nFull8; ++c) {
                                    vtmpA[i * s2 + c].SetValue(0, minVal);
                                }
                            }
                        }
                        AscendC::Sub(vtmpA, vtmpA, vtmpB, vecCount);
                        AscendC::Exp(vtmpA, vtmpA, vecCount);
                    }
                }
                if (s2Real < (int64_t)s2) {
                    FabTruncPadCols(vtmpA.GetPhyAddr(), rows, (int32_t)s2Real);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(Catlass::Gemm::Block::FAG950::AIV_V_MTE3_L1WR);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(Catlass::Gemm::Block::FAG950::AIV_V_MTE3_L1WR);

                {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(Catlass::Gemm::Block::FAG950::AIV_V_MTE2_UB0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(Catlass::Gemm::Block::FAG950::AIV_V_MTE2_UB0);
                }
                FabV3BroadcastSubMul(
                    dBuf.GetPhyAddr(), dpUbCur.GetPhyAddr(), vtmpA.GetPhyAddr(), vtmpB.GetPhyAddr(), rows, scale);
                if (s2Real < (int64_t)s2) {
                    FabTruncPadCols(vtmpB.GetPhyAddr(), rows, (int32_t)s2Real);
                }
                if constexpr (HEAD_DIM <= 128) {
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(Catlass::Gemm::Block::FAG950::AIV_V_S_DPREAD);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(Catlass::Gemm::Block::FAG950::AIV_V_S_DPREAD);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(Catlass::Gemm::Block::FAG950::AIV_V_MTE3_L1WR);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(Catlass::Gemm::Block::FAG950::AIV_V_MTE3_L1WR);

                {
                    FabZnHalfFromRowMajor<Dtype>(vtmpB.GetPhyAddr(), dSHalfUbVf.GetPhyAddr(), rows, 65u);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(Catlass::Gemm::Block::FAG950::AIV_V_MTE3_L1WR);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(Catlass::Gemm::Block::FAG950::AIV_V_MTE3_L1WR);
                    auto dSL1 = resource_.l1Buf.template GetBufferByByte<Dtype>(
                        (dslot == 1) ? l1l.dS2 : ((dslot == 2) ? l1l.dS3 : l1l.dS));
                    auto pL1 = resource_.l1Buf.template GetBufferByByte<Dtype>(
                        (dslot == 1) ? l1l.p2 : ((dslot == 2) ? l1l.p3 : l1l.p));
                    auto layoutDSL1Write =
                        tla::MakeLayout<Dtype, typename BlockMmadDQ_::TileCopy::LayoutTagL1A>(FAB_BLOCK_SIZE, s2);
                    auto tensorDSL1Write = tla::MakeTensor(dSL1, layoutDSL1Write, Arch::PositionL1{});
                    auto tensorDSL1Tile =
                        tla::GetTile(tensorDSL1Write, tla::MakeCoord((int32_t)rowBase, 0), tla::MakeShape(rows, s2));
                    auto layoutPL1Write =
                        tla::MakeLayout<Dtype, typename BlockMmadKV_::TileCopy::LayoutTagL1A>(FAB_BLOCK_SIZE, s2);
                    auto tensorPL1Write = tla::MakeTensor(pL1, layoutPL1Write, Arch::PositionL1{});
                    auto tensorPL1Tile =
                        tla::GetTile(tensorPL1Write, tla::MakeCoord((int32_t)rowBase, 0), tla::MakeShape(rows, s2));
                    FabZnHalfFromRowMajor<Dtype>(vtmpA.GetPhyAddr(), pHalfUb.GetPhyAddr(), rows, 65u);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(Catlass::Gemm::Block::FAG950::AIV_V_MTE3_L1WR);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(Catlass::Gemm::Block::FAG950::AIV_V_MTE3_L1WR);
                    AscendC::DataCopy(
                        dSL1[tensorDSL1Write.layout()(tensorDSL1Tile.coord())], dSHalfUbVf[0],
                        AscendC::DataCopyParams(8, 64, 1, 64));
                    AscendC::DataCopy(
                        pL1[tensorPL1Write.layout()(tensorPL1Tile.coord())], pHalfUb[0],
                        AscendC::DataCopyParams(8, 64, 1, 64));
                }

                AscendC::CrossCoreSetFlag<fab::SYNC_MODE, PIPE_MTE3>(Catlass::Gemm::Block::FAG950::FLAG_V1_L1[dslot]);
                AscendC::CrossCoreSetFlag<fab::SYNC_MODE, PIPE_MTE3>(Catlass::Gemm::Block::FAG950::CC_V3D_FLAG);
                fab::MbPost(mbProg, (int32_t)blkCnt);

                fab::MbPost(mbV, (int32_t)blkCnt);
                {
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(Catlass::Gemm::Block::FAG950::AIV_MTE3_V_REAP);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(Catlass::Gemm::Block::FAG950::AIV_MTE3_V_REAP);
                }
            }
        }
    }

    Arch::Resource<ArchTag> resource_;
    FABConstInfo constInfo_;
};

template <class InDtype, uint32_t HDIM, bool MASK>
CATLASS_GLOBAL void FA950Backward(GM_ADDR kernelParams)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    using ArchTag = Arch::Ascend950;
    using ElementIn = InDtype;
    using ElementS = float;
    using LayoutTagRM = layout::RowMajor;
    using LayoutTagCM = layout::ColumnMajor;

    using L1TileShape = tla::Shape<_128, _128, tla::Int<HDIM>>;
    using L0TileShape = tla::Shape<_128, _128, _128>;

    using DispatchPolicyQK = Gemm::MmadFAGQK950<ArchTag, false, 1>;
    using TileCopyQK = Gemm::Tile::PackedTileCopyTlaToUB<
        ArchTag, ElementIn, LayoutTagRM, ElementIn, LayoutTagCM, ElementS, LayoutTagRM, void,
        Gemm::Tile::CopyL0CToUBMode::SPLIT_M>;
    using TileMmadQK = Gemm::Tile::TileMmadTla<ArchTag, ElementIn, typename TileCopyQK::LayoutTagL1A>;
    using BlockMmadQKRef = Gemm::Block::BlockMmadFAGQK950<
        DispatchPolicyQK, L1TileShape, L0TileShape, ElementIn, ElementIn, ElementS, void, TileCopyQK, TileMmadQK>;
    using BlockMmadQK = std::conditional_t<
        (HDIM == 64),
        Gemm::Block::BlockMmadFAGQKSched950<
            DispatchPolicyQK, L1TileShape, L0TileShape, ElementIn, ElementIn, ElementS, TileCopyQK, TileMmadQK>,
        BlockMmadQKRef>;

    using BlockMmadPVReal = std::conditional_t<
        (HDIM <= 256),
        Gemm::Block::BlockMmadFAGPV950<
            Gemm::MmadFAGPV950<ArchTag, false, 1>, tla::Shape<_128, tla::Int<HDIM>, _128>,
            tla::Shape<_128, tla::Int<HDIM>, _128>, ElementIn, ElementIn, ElementS, void,
            Gemm::Tile::PackedTileCopyTlaToUB<
                ArchTag, ElementIn, LayoutTagRM, ElementIn, LayoutTagCM, ElementS, LayoutTagRM, void,
                Gemm::Tile::CopyL0CToUBMode::SPLIT_M>,
            Gemm::Tile::TileMmadTla<ArchTag, ElementIn, layout::zN>, (HDIM <= 128)>,
        void>;

    using TileCopyMM3 = Gemm::Tile::PackedTileCopyTla<
        ArchTag, ElementIn, LayoutTagRM, ElementIn, LayoutTagRM, ElementS, LayoutTagRM, void, false,
        Gemm::Tile::ScaleGranularity::NO_QUANT, Gemm::Tile::CopyToGM>;
    using TileMmadMM3 = Gemm::Tile::TileMmadTla<ArchTag, ElementIn, typename TileCopyMM3::LayoutTagL1A>;
    using DispatchPolicyDQ = Gemm::MmadFAGDQ950<ArchTag, HDIM>;
    using DispatchPolicyKV = Gemm::MmadFAGKV950<ArchTag, HDIM>;
    using BlockMmadDQ = Gemm::Block::BlockMmadFAGDQ950<DispatchPolicyDQ, TileCopyMM3, TileMmadMM3>;
    using BlockMmadKV = Gemm::Block::BlockMmadFAGKV950<DispatchPolicyKV, TileCopyMM3, TileMmadMM3>;

    using Kernel = Ascend950FAGBackward<InDtype, HDIM, MASK, BlockMmadQK, BlockMmadPVReal, BlockMmadDQ, BlockMmadKV>;

    const __gm__ uint64_t* kp = (const __gm__ uint64_t*)kernelParams;
    GM_ADDR q = (GM_ADDR)kp[0];
    GM_ADDR k = (GM_ADDR)kp[1];
    GM_ADDR v = (GM_ADDR)kp[2];
    GM_ADDR o = (GM_ADDR)kp[3];
    GM_ADDR dO = (GM_ADDR)kp[4];
    GM_ADDR lse = (GM_ADDR)kp[5];
    FABKernelParams params{
        q,
        k,
        v,
        o,
        dO,
        lse,
        (GM_ADDR)kp[6],
        (GM_ADDR)kp[7],
        (GM_ADDR)kp[8],
        (GM_ADDR)kp[9],
        (GM_ADDR)kp[10],
        (GM_ADDR)kp[11],
        (GM_ADDR)kp[12],
        (GM_ADDR)kp[13]};
    params.sync = (GM_ADDR)kp[14];
    params.dsMid = (GM_ADDR)kp[15];
    params.dRow = (GM_ADDR)kp[16];
    params.cuSeqlensQOrig = (GM_ADDR)kp[17];
    params.cuSeqlensKvOrig = (GM_ADDR)kp[18];
    params.lseT = (GM_ADDR)kp[19];
    params.partOff = (GM_ADDR)kp[20];

    Kernel kernel;
    kernel(params);
}

template <class InDtype, uint32_t HDIM>
CATLASS_GLOBAL void FA950PreD(GM_ADDR kernelParams)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    using ArchTag = Arch::Ascend950;
    constexpr uint32_t headSize = HDIM;
    constexpr int32_t rows = fab::VECTOR_BASEM;

    if ASCEND_IS_AIC {
        return;
    }
    const __gm__ uint64_t* kp = (const __gm__ uint64_t*)kernelParams;
    GM_ADDR o = (GM_ADDR)kp[3];
    GM_ADDR dO = (GM_ADDR)kp[4];
    GM_ADDR tiling = (GM_ADDR)kp[8];
    GM_ADDR dRow = (GM_ADDR)kp[16];
    const __gm__ FABTilingData* td = (const __gm__ FABTilingData*)tiling;
    const int64_t qHeads = td->inputParams.qHeads;
    const int64_t totalQ = td->inputParams.totalQ;
    const int64_t coreNum = td->multiCoreParams.coreNum;
    const int64_t w = AscendC::GetBlockIdx();
    const int64_t nw = coreNum * 2;
    if (w >= nw || dRow == nullptr) {
        return;
    }

    Catlass::Arch::Resource<ArchTag> preRes;
    auto dOIn = preRes.ubBuf.template GetBufferByByte<InDtype>(0);
    auto OIn = preRes.ubBuf.template GetBufferByByte<InDtype>(8 * 1024);
    auto vtmpA = preRes.ubBuf.template GetBufferByByte<float>(16 * 1024);
    auto vtmpB = preRes.ubBuf.template GetBufferByByte<float>(32 * 1024);
    auto dBuf = preRes.ubBuf.template GetBufferByByte<float>(48 * 1024);
    auto tmp0 = preRes.ubBuf.template GetBufferByByte<uint8_t>(48 * 1024 + 256);
    auto tmp1 = preRes.ubBuf.template GetBufferByByte<uint8_t>(56 * 1024 + 256);

    AscendC::GlobalTensor<InDtype> gmDo, gmO;
    gmDo.SetGlobalBuffer((__gm__ InDtype*)dO);
    gmO.SetGlobalBuffer((__gm__ InDtype*)o);
    AscendC::GlobalTensor<float> gmD;
    gmD.SetGlobalBuffer((__gm__ float*)dRow);

    AscendC::DataCopyParams dcpSeg;
    dcpSeg.blockCount = rows;
    dcpSeg.blockLen = 4;
    dcpSeg.srcGap = (uint16_t)((qHeads * headSize - 64) / 16);
    dcpSeg.dstGap = 0;
    AscendC::DataCopyParams dcpOut;
    dcpOut.blockCount = 1;
    dcpOut.blockLen = 8;
    dcpOut.srcGap = 0;
    dcpOut.dstGap = 0;

    constexpr uint32_t segElems = (uint32_t)rows * 64;
    const uint32_t rsSeg[2] = {(uint32_t)rows, 64};
    constexpr uint32_t SEG = (HDIM + 63) / 64;
    const int64_t nRowBlk = totalQ / rows;
    const int64_t totalBlk = qHeads * nRowBlk;
    const int64_t b0 = totalBlk * w / nw;
    const int64_t b1 = totalBlk * (w + 1) / nw;
    for (int64_t blk = b0; blk < b1; ++blk) {
        const int64_t qh = blk / nRowBlk;
        const int64_t rowG = (blk % nRowBlk) * rows;
        for (uint32_t s = 0; s < SEG; ++s) {
            {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(Catlass::Gemm::Block::FAG950::AIV_V_MTE2_UB1);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(Catlass::Gemm::Block::FAG950::AIV_V_MTE2_UB1);
            }
            const int64_t dOff = (int64_t)s * 64;
            AscendC::DataCopy(dOIn, gmDo[rowG * qHeads * headSize + qh * headSize + dOff], dcpSeg);
            AscendC::DataCopy(OIn, gmO[rowG * qHeads * headSize + qh * headSize + dOff], dcpSeg);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(Catlass::Gemm::Block::FAG950::AIV_MTE2_V_LOAD);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(Catlass::Gemm::Block::FAG950::AIV_MTE2_V_LOAD);
            AscendC::Cast(vtmpA, dOIn, AscendC::RoundMode::CAST_NONE, segElems);
            AscendC::Cast(vtmpB, OIn, AscendC::RoundMode::CAST_NONE, segElems);
            AscendC::Mul(vtmpA, vtmpA, vtmpB, segElems);
            if (s == 0) {
                AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR>(dBuf, vtmpA, tmp0, rsSeg, false);
            } else {
                AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR>(vtmpB, vtmpA, tmp1, rsSeg, false);
                AscendC::Add(dBuf, dBuf, vtmpB, (uint32_t)rows);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(Catlass::Gemm::Block::FAG950::AIV_V_MTE3_L1WR);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(Catlass::Gemm::Block::FAG950::AIV_V_MTE3_L1WR);
        AscendC::DataCopy(gmD[qh * totalQ + rowG], dBuf, dcpOut);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(Catlass::Gemm::Block::FAG950::AIV_V_MTE2_UB0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(Catlass::Gemm::Block::FAG950::AIV_V_MTE2_UB0);
    }
}

CATLASS_GLOBAL void FA950PreLse(GM_ADDR kernelParams)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC {
        return;
    }
    const __gm__ uint64_t* kp = (const __gm__ uint64_t*)kernelParams;
    GM_ADDR lse = (GM_ADDR)kp[5];
    GM_ADDR tiling = (GM_ADDR)kp[8];
    GM_ADDR lseT = (GM_ADDR)kp[19];
    GM_ADDR ws = (GM_ADDR)kp[9];
    const int64_t wsBytes = (int64_t)kp[17];
    const __gm__ FABTilingData* td = (const __gm__ FABTilingData*)tiling;
    const int64_t qHeads = td->inputParams.qHeads;
    const int64_t totalQ = td->inputParams.totalQ;
    const int64_t coreNum = td->multiCoreParams.coreNum;
    const int64_t w = AscendC::GetBlockIdx();
    const int64_t nw = coreNum * 2;
    if (w >= nw || ws == nullptr) {
        return;
    }

    Catlass::Arch::Resource<Arch::Ascend950> preRes;
    {
        constexpr int64_t zBytes = 64 * 1024;
        auto zbuf = preRes.ubBuf.template GetBufferByByte<float>(16 * 1024);
        for (int32_t part = 0; part < 8; ++part) {
            AscendC::Duplicate(zbuf[part * 2048], (float)0.0f, 2048);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(Catlass::Gemm::Block::FAG950::AIV_V_MTE3_L1WR);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(Catlass::Gemm::Block::FAG950::AIV_V_MTE3_L1WR);
        AscendC::GlobalTensor<float> gmWs;
        gmWs.SetGlobalBuffer((__gm__ float*)ws);
        const int64_t n64 = wsBytes / zBytes;
        const int64_t c0 = n64 * w / nw;
        const int64_t c1 = n64 * (w + 1) / nw;
        AscendC::DataCopyParams dcpZ;
        dcpZ.blockCount = 1;
        dcpZ.blockLen = (uint16_t)(zBytes / 32);
        dcpZ.srcGap = 0;
        dcpZ.dstGap = 0;
        for (int64_t c = c0; c < c1; ++c) {
            AscendC::DataCopy(gmWs[c * (zBytes / 4)], zbuf, dcpZ);
        }
        if (w == 0) {
            const int64_t tail = wsBytes % zBytes;
            if (tail > 0) {
                AscendC::DataCopyParams dcpT = dcpZ;
                dcpT.blockLen = (uint16_t)(tail / 32);
                AscendC::DataCopy(gmWs[n64 * (zBytes / 4)], zbuf, dcpT);
            }
        }
    }
    if (lseT == nullptr || qHeads == 1) {
        return;
    }

    constexpr int32_t rows = fab::VECTOR_BASEM;
    auto stage = preRes.ubBuf.template GetBufferByByte<float>(0);
    auto out = preRes.ubBuf.template GetBufferByByte<float>(8 * 1024);

    AscendC::GlobalTensor<float> gmLse, gmLseT;
    gmLse.SetGlobalBuffer((__gm__ float*)lse);
    gmLseT.SetGlobalBuffer((__gm__ float*)lseT);

    AscendC::DataCopyParams dcpIn;
    dcpIn.blockCount = (uint16_t)((int64_t)rows * qHeads * (int64_t)sizeof(float) / 32);
    dcpIn.blockLen = 1;
    dcpIn.srcGap = 0;
    dcpIn.dstGap = 0;
    AscendC::DataCopyParams dcpOut;
    dcpOut.blockCount = (uint16_t)qHeads;
    dcpOut.blockLen = (uint16_t)(rows * sizeof(float) / 32);
    dcpOut.srcGap = 0;
    dcpOut.dstGap = (uint16_t)((totalQ - rows) * sizeof(float) / 32);

    const int64_t nRowBlk = totalQ / rows;
    const int64_t b0 = nRowBlk * w / nw;
    const int64_t b1 = nRowBlk * (w + 1) / nw;
    for (int64_t blk = b0; blk < b1; ++blk) {
        const int64_t rowG = blk * rows;
        AscendC::DataCopy(stage, gmLse[rowG * qHeads], dcpIn);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(Catlass::Gemm::Block::FAG950::AIV_MTE2_V_LOAD);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(Catlass::Gemm::Block::FAG950::AIV_MTE2_V_LOAD);
        for (int32_t m = 0; m < rows; ++m) {
            const int64_t src = (int64_t)m * qHeads;
            for (int32_t q = 0; q < (int32_t)qHeads; ++q) {
                out[(int64_t)q * rows + m].SetValue(0, stage.GetValue(src + q));
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(Catlass::Gemm::Block::FAG950::AIV_V_MTE3_L1WR);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(Catlass::Gemm::Block::FAG950::AIV_V_MTE3_L1WR);
        AscendC::DataCopy(gmLseT[rowG], out, dcpOut);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(Catlass::Gemm::Block::FAG950::AIV_V_MTE2_UB0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(Catlass::Gemm::Block::FAG950::AIV_V_MTE2_UB0);
    }
}

template <class InDtype, uint32_t HDIM>
CATLASS_DEVICE void FA950Post6AImpl(
    Catlass::Arch::Resource<Catlass::Arch::Ascend950>& res, GM_ADDR cuSeqlensQ, GM_ADDR cuSeqlensKv, GM_ADDR tiling,
    GM_ADDR workspace, GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, GM_ADDR partOff)
{
    using ArchTag = Arch::Ascend950;
    constexpr uint32_t headSize = HDIM;
    constexpr int32_t blockM = FAB_BLOCK_SIZE;
    constexpr int32_t blockN = FAB_BLOCK_SIZE;
    const int64_t postAivCore = AscendC::GetBlockIdx() >> 1;
    const int64_t postSub = AscendC::GetSubBlockIdx();
    const event_t EV = (event_t)0;
    const __gm__ FABTilingData* td = (const __gm__ FABTilingData*)tiling;
    const auto& ip = td->inputParams;
    const int64_t qHeads = ip.qHeads;
    const int64_t kvHeads = ip.kvHeads;
    const int64_t gqa = qHeads / kvHeads;
    const int64_t batch = ip.batch;
    const float scale = ip.scaleValue;
    const uint64_t wsDQ = ip.dqWorkSpaceOffset;
    const uint64_t wsDK = ip.dkWorkSpaceOffset;
    const uint64_t wsDV = ip.dvWorkSpaceOffset;
    const __gm__ int64_t* cuQ = (const __gm__ int64_t*)cuSeqlensQ;
    const __gm__ int64_t* cuKv = (const __gm__ int64_t*)cuSeqlensKv;

    auto& postRes = res;
    constexpr uint32_t postRows = (headSize >= 256) ? 64 : 128;
    constexpr uint32_t postRowF32 = postRows * headSize * 4;
    constexpr uint32_t postRowOut = postRows * headSize * 2;
    auto accUb = postRes.ubBuf.template GetBufferByByte<float>(0);
    auto tmpUb = postRes.ubBuf.template GetBufferByByte<float>(postRowF32);
    auto outUb = postRes.ubBuf.template GetBufferByByte<InDtype>(postRowF32 * 2);

    AscendC::GlobalTensor<float> gmWS;
    AscendC::GlobalTensor<InDtype> gmOut;

    AscendC::DataCopyParams pRow;
    pRow.blockCount = 1;
    pRow.blockLen = (uint16_t)(headSize / 8);
    pRow.srcGap = 0;
    pRow.dstGap = 0;
    AscendC::DataCopyParams pRowOut;
    pRowOut.blockCount = 1;
    pRowOut.blockLen = (uint16_t)(headSize / 16);
    pRowOut.srcGap = 0;
    pRowOut.dstGap = 0;
    AscendC::DataCopyParams pBlockIn;
    pBlockIn.blockCount = 64;
    pBlockIn.blockLen = (uint16_t)(headSize / 8);
    pBlockIn.srcGap = (uint16_t)((qHeads * headSize - headSize) / 8);
    pBlockIn.dstGap = 0;
    {
        constexpr int64_t postStepM_ = (headSize >= 256) ? 64 : 128;
        const int64_t wId_ = postAivCore * 2 + postSub;
        const int64_t wStride_ = AscendC::GetBlockNum() * 2;
        int64_t totalQItems_ = 0;
        for (int64_t bb = 0; bb < batch; ++bb) {
            totalQItems_ += qHeads * ((cuQ[bb + 1] - cuQ[bb] + postStepM_ - 1) / postStepM_);
        }
        int64_t curAcc_ = 0, curBase_ = 0, curBaseP_ = 0, curB_ = 0;
        for (int64_t item_ = wId_; item_ < totalQItems_; item_ += wStride_) {
            for (;;) {
                const int64_t lq_ = cuQ[curB_ + 1] - cuQ[curB_];
                const int64_t cnt_ = qHeads * ((lq_ + postStepM_ - 1) / postStepM_);
                if (item_ < curAcc_ + cnt_) {
                    break;
                }
                curAcc_ += cnt_;
                curBase_ += lq_;
                curBaseP_ += (lq_ + blockM - 1) / blockM * blockM;
                ++curB_;
            }
            const int64_t b = curB_;
            const int64_t rem_ = item_ - curAcc_;
            const int64_t qLen = cuQ[b + 1] - cuQ[b];
            const int64_t s1oCnt = (qLen + postStepM_ - 1) / postStepM_;
            const int64_t n = rem_ / s1oCnt;
            const int64_t s1o = rem_ % s1oCnt;
            const int64_t qBase = curBase_;
            const int64_t qBaseP = curBaseP_;
            gmWS.SetGlobalBuffer((__gm__ float*)((__gm__ uint8_t*)workspace + wsDQ));
            gmOut.SetGlobalBuffer((__gm__ InDtype*)dq);
            {
                const int64_t s1Real = (s1o == s1oCnt - 1) ? (qLen - s1o * postStepM_) : postStepM_;
                gmWS.SetGlobalBuffer((__gm__ float*)((__gm__ uint8_t*)workspace + wsDQ));
                gmOut.SetGlobalBuffer((__gm__ InDtype*)dq);
                auto layoutWS =
                    tla::MakeLayout<float, layout::RowMajor>((int32_t)ip.totalQ, (int32_t)(qHeads * headSize));
                auto tensorWS = tla::MakeTensor(gmWS, layoutWS, Arch::PositionGM{});
                auto layoutOut =
                    tla::MakeLayout<InDtype, layout::RowMajor>((int32_t)ip.totalQ, (int32_t)(qHeads * headSize));
                auto tensorOut = tla::MakeTensor(gmOut, layoutOut, Arch::PositionGM{});
                const uint32_t elems = (uint32_t)(s1Real * headSize);
                {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>((event_t)(EV + 0));
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>((event_t)(EV + 0));
                    const int64_t fullBlk = s1Real / 64;
                    int64_t i = 0;
                    for (; i < fullBlk * 64; i += 64) {
                        pBlockIn.blockCount = 64;
                        AscendC::DataCopy(
                            tmpUb[i * headSize], gmWS[((qBaseP + s1o * postStepM_ + i) * qHeads + n) * headSize],
                            pBlockIn);
                    }
                    for (; i < s1Real; ++i) {
                        AscendC::DataCopy(
                            tmpUb[i * headSize], gmWS[((qBaseP + s1o * postStepM_ + i) * qHeads + n) * headSize], pRow);
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>((event_t)(EV + 0));
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>((event_t)(EV + 0));
                AscendC::Muls(tmpUb, tmpUb, scale, elems);
                if constexpr (std::is_same_v<InDtype, half>) {
                    AscendC::Cast(outUb, tmpUb, AscendC::RoundMode::CAST_NONE, elems);
                } else {
                    AscendC::Cast(outUb, tmpUb, AscendC::RoundMode::CAST_ROUND, elems);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>((event_t)(EV + 1));
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>((event_t)(EV + 1));
                for (int64_t i = 0; i < s1Real; ++i) {
                    AscendC::DataCopy(
                        gmOut[((qBase + s1o * postStepM_ + i) * qHeads + n) * headSize], outUb[i * headSize], pRowOut);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>((event_t)(EV + 2 + i % 6));
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>((event_t)(EV + 2 + i % 6));
                }
            }
        }
    }

    const int64_t coreNumKv = td->multiCoreParams.coreNum;
    const __gm__ int64_t* partTblP = (const __gm__ int64_t*)partOff;
    const bool dkvPart = (partTblP != nullptr) && (ip.dkPartRows > 0);
    {
        constexpr int64_t postStepN_ = (headSize >= 256) ? 64 : 128;
        const int64_t wIdKv_ = postAivCore * 2 + postSub;
        const int64_t wStrideKv_ = AscendC::GetBlockNum() * 2;
        int64_t totalKVItems_ = 0;
        for (int64_t bb = 0; bb < batch; ++bb) {
            totalKVItems_ += kvHeads * ((cuKv[bb + 1] - cuKv[bb] + postStepN_ - 1) / postStepN_);
        }
        int64_t kvAcc_ = 0, kvBaseC_ = 0, kvBaseP_ = 0, kvB_ = 0;
        for (int64_t item_ = wIdKv_; item_ < totalKVItems_; item_ += wStrideKv_) {
            for (;;) {
                const int64_t lk_ = cuKv[kvB_ + 1] - cuKv[kvB_];
                const int64_t cnt_ = kvHeads * ((lk_ + postStepN_ - 1) / postStepN_);
                if (item_ < kvAcc_ + cnt_) {
                    break;
                }
                kvAcc_ += cnt_;
                kvBaseC_ += lk_;
                kvBaseP_ += (lk_ + blockN - 1) / blockN * blockN;
                ++kvB_;
            }
            const int64_t b = kvB_;
            const int64_t rem_ = item_ - kvAcc_;
            const int64_t kvLen = cuKv[b + 1] - cuKv[b];
            const int64_t s2oCnt = (kvLen + postStepN_ - 1) / postStepN_;
            const int64_t kvh = rem_ / s2oCnt;
            const int64_t s2o = rem_ % s2oCnt;
            const int64_t kvBase = kvBaseC_;
            const int64_t kvBaseP = kvBaseP_;
            const int64_t s2Real = (s2o == s2oCnt - 1) ? (kvLen - s2o * postStepN_) : postStepN_;
            auto layoutWS = tla::MakeLayout<float, layout::RowMajor>((int32_t)ip.totalKv, (int32_t)(qHeads * headSize));
            auto layoutOut =
                tla::MakeLayout<InDtype, layout::RowMajor>((int32_t)ip.totalKv, (int32_t)(kvHeads * headSize));
            const uint32_t elems = (uint32_t)(s2Real * headSize);
            {
                AscendC::DataCopyParams pBlkKv;
                pBlkKv.blockCount = 64;
                pBlkKv.blockLen = (uint16_t)(headSize / 8);
                pBlkKv.srcGap = (uint16_t)((kvHeads * headSize - headSize) / 8);
                pBlkKv.dstGap = 0;
                const int64_t kIterK = dkvPart ? coreNumKv : 1;
                bool accFirstK = true;
                for (int64_t kk = 0; kk < kIterK; ++kk) {
                    int64_t rowBaseK = kvBaseP + s2o * postStepN_;
                    int64_t nRowsK = s2Real;
                    if (dkvPart) {
                        const int64_t rOff = partTblP[(int64_t)kk * (batch + 1) + b];
                        const int64_t rowsK = partTblP[(int64_t)kk * (batch + 1) + b + 1] - rOff;
                        const int64_t lo = s2o * postStepN_;
                        if (rowsK <= lo) {
                            continue;
                        }
                        nRowsK = rowsK - lo;
                        if (nRowsK > postStepN_) {
                            nRowsK = postStepN_;
                        }
                        if (nRowsK > s2Real) {
                            nRowsK = s2Real;
                        }
                        rowBaseK = rOff + lo;
                    }
                    const uint32_t eOp = (uint32_t)(nRowsK * headSize);
                    const int64_t fullBlkK = nRowsK / 64;
                    gmWS.SetGlobalBuffer(
                        (__gm__ float*)((__gm__ uint8_t*)workspace + wsDK) + rowBaseK * kvHeads * headSize);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>((event_t)(EV + 0));
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>((event_t)(EV + 0));
                    int64_t i = 0;
                    for (; i < fullBlkK * 64; i += 64) {
                        AscendC::DataCopy(tmpUb[i * headSize], gmWS[(i * kvHeads + kvh) * headSize], pBlkKv);
                    }
                    for (; i < nRowsK; ++i) {
                        AscendC::DataCopy(tmpUb[i * headSize], gmWS[(i * kvHeads + kvh) * headSize], pRow);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>((event_t)(EV + 0));
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>((event_t)(EV + 0));
                    if (accFirstK) {
                        AscendC::Muls(accUb, tmpUb, dkvPart ? 1.0f : scale, eOp);
                        accFirstK = false;
                    } else {
                        AscendC::Add(accUb, accUb, tmpUb, eOp);
                    }
                }
                if (dkvPart) {
                    AscendC::Muls(accUb, accUb, scale, elems);
                }
            }
            if constexpr (std::is_same_v<InDtype, half>) {
                AscendC::Cast(outUb, accUb, AscendC::RoundMode::CAST_NONE, elems);
            } else {
                AscendC::Cast(outUb, accUb, AscendC::RoundMode::CAST_ROUND, elems);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>((event_t)(EV + 5));
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>((event_t)(EV + 5));
            gmOut.SetGlobalBuffer((__gm__ InDtype*)dk);
            for (int64_t i = 0; i < s2Real; ++i) {
                AscendC::DataCopy(
                    gmOut[((kvBase + s2o * postStepN_ + i) * kvHeads + kvh) * headSize], outUb[i * headSize], pRowOut);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>((event_t)(EV + 6 + i % 4));
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>((event_t)(EV + 6 + i % 4));
            }
            {
                AscendC::DataCopyParams pBlkKv;
                pBlkKv.blockCount = 64;
                pBlkKv.blockLen = (uint16_t)(headSize / 8);
                pBlkKv.srcGap = (uint16_t)((kvHeads * headSize - headSize) / 8);
                pBlkKv.dstGap = 0;
                const int64_t kIterV = dkvPart ? coreNumKv : 1;
                bool accFirstV = true;
                for (int64_t kk = 0; kk < kIterV; ++kk) {
                    int64_t rowBaseK = kvBaseP + s2o * postStepN_;
                    int64_t nRowsK = s2Real;
                    if (dkvPart) {
                        const int64_t rOff = partTblP[(int64_t)kk * (batch + 1) + b];
                        const int64_t rowsK = partTblP[(int64_t)kk * (batch + 1) + b + 1] - rOff;
                        const int64_t lo = s2o * postStepN_;
                        if (rowsK <= lo) {
                            continue;
                        }
                        nRowsK = rowsK - lo;
                        if (nRowsK > postStepN_) {
                            nRowsK = postStepN_;
                        }
                        if (nRowsK > s2Real) {
                            nRowsK = s2Real;
                        }
                        rowBaseK = rOff + lo;
                    }
                    const uint32_t eOp = (uint32_t)(nRowsK * headSize);
                    const int64_t fullBlkK = nRowsK / 64;
                    gmWS.SetGlobalBuffer(
                        (__gm__ float*)((__gm__ uint8_t*)workspace + wsDV) + rowBaseK * kvHeads * headSize);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>((event_t)(EV + 2));
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>((event_t)(EV + 2));
                    int64_t i = 0;
                    for (; i < fullBlkK * 64; i += 64) {
                        AscendC::DataCopy(tmpUb[i * headSize], gmWS[(i * kvHeads + kvh) * headSize], pBlkKv);
                    }
                    for (; i < nRowsK; ++i) {
                        AscendC::DataCopy(tmpUb[i * headSize], gmWS[(i * kvHeads + kvh) * headSize], pRow);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>((event_t)(EV + 2));
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>((event_t)(EV + 2));
                    if (accFirstV) {
                        AscendC::Adds(accUb, tmpUb, 0.0f, eOp);
                        accFirstV = false;
                    } else {
                        AscendC::Add(accUb, accUb, tmpUb, eOp);
                    }
                }
            }
            if constexpr (std::is_same_v<InDtype, half>) {
                AscendC::Cast(outUb, accUb, AscendC::RoundMode::CAST_NONE, elems);
            } else {
                AscendC::Cast(outUb, accUb, AscendC::RoundMode::CAST_ROUND, elems);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>((event_t)(EV + 5));
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>((event_t)(EV + 5));
            gmOut.SetGlobalBuffer((__gm__ InDtype*)dv);
            for (int64_t i = 0; i < s2Real; ++i) {
                AscendC::DataCopy(
                    gmOut[((kvBase + s2o * postStepN_ + i) * kvHeads + kvh) * headSize], outUb[i * headSize], pRowOut);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>((event_t)(EV + 6 + i % 4));
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>((event_t)(EV + 6 + i % 4));
            }
        }
    }
}

} // namespace Catlass::Gemm::Kernel

#endif
