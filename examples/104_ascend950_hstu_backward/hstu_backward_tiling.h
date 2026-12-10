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

#ifndef CATLASS_EXAMPLES_104_ASCEND950_HSTU_BACKWARD_TILING_H
#define CATLASS_EXAMPLES_104_ASCEND950_HSTU_BACKWARD_TILING_H

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "catlass/catlass.hpp"
#include "catlass/status.hpp"
#include "catlass/gemm/block/block_mmad_hstu_backward.hpp"
#include "catlass/gemm/kernel/hstu_backward.hpp"

namespace HstuBackward {

using Catlass::C0_NUM_PER_FRACTAL;
using Catlass::Status;

using HstuBackwardProfile = Catlass::Gemm::Block::HstuBackwardTileProfile;

// Compile-time head dimensions. Each must be a multiple of 16 in [16, 256]; HEAD_DIM_QK and HEAD_DIM_V may differ.
#ifdef HSTU_BACKWARD_HEAD_DIM_QK
inline constexpr uint32_t HEAD_DIM_QK = HSTU_BACKWARD_HEAD_DIM_QK;
#else
inline constexpr uint32_t HEAD_DIM_QK = 64;
#endif
#ifdef HSTU_BACKWARD_HEAD_DIM_V
inline constexpr uint32_t HEAD_DIM_V = HSTU_BACKWARD_HEAD_DIM_V;
#else
inline constexpr uint32_t HEAD_DIM_V = 64;
#endif
static_assert(
    HEAD_DIM_QK > 0 && HEAD_DIM_QK <= 256 && HEAD_DIM_QK % C0_NUM_PER_FRACTAL == 0,
    "HEAD_DIM_QK must be a multiple of 16 in [16, 256]");
static_assert(
    HEAD_DIM_V > 0 && HEAD_DIM_V <= 256 && HEAD_DIM_V % C0_NUM_PER_FRACTAL == 0,
    "HEAD_DIM_V must be a multiple of 16 in [16, 256]");

inline constexpr HstuBackwardProfile COMPILED_PROFILE =
    (HEAD_DIM_QK > 128 || HEAD_DIM_V > 128) ? HstuBackwardProfile::D256 : HstuBackwardProfile::D128;
using CompiledTileShape = Catlass::Gemm::Block::HstuBackwardTileShape<COMPILED_PROFILE>;

// Host sequence offsets are consumed only during planning.
struct HstuBackwardHostArgs {
    uint32_t batch = 0;
    uint32_t heads = 0;
    uint32_t headDimQk = HEAD_DIM_QK;
    uint32_t headDimV = HEAD_DIM_V;
    uint32_t maxSeqLenQ = 0;
    uint32_t maxSeqLenK = 0;
    uint32_t aicCoreCount = 0; // queried from the active platform, never user-configured
    bool hasRab = false;
    int32_t windowSizeLeft = -1;
    int32_t windowSizeRight = -1;
    int32_t const* hostSeqOffsetsQ = nullptr; // [batch + 1]
    int32_t const* hostSeqOffsetsK = nullptr; // [batch + 1]
    float alpha = 0.5f;
    float siluScale = 0.25f;
};

struct HstuBackwardHostPlan {
    Catlass::Gemm::Kernel::HstuBackwardTiling tiling{};
    uint32_t blockDim = 0;
    size_t dqAccumBytes = 0;
    size_t dRabBytes = 0;
    bool clearDRab = false;
};

namespace detail {

inline bool CheckedMul(uint64_t a, uint64_t b, uint64_t& result)
{
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    result = a * b;
    return true;
}

inline bool MapWindow(int32_t windowSizeLeft, int32_t windowSizeRight, uint32_t& maskPolicy)
{
    if (windowSizeLeft == -1 && windowSizeRight == -1) {
        maskPolicy = Catlass::Gemm::Kernel::HstuBackwardParams::NO_MASK_POLICY;
        return true;
    }
    if (windowSizeLeft == -1 && windowSizeRight == 0) {
        maskPolicy = Catlass::Gemm::Kernel::HstuBackwardParams::CAUSAL_POLICY;
        return true;
    }
    return false;
}

} // namespace detail

// Plan the launch and workspace from the packed sequence offsets and the compiled tile shape.
inline Status PrepareHstuBackward(HstuBackwardHostArgs const& args, HstuBackwardHostPlan& plan)
{
    plan = HstuBackwardHostPlan{};

    if (args.batch == 0 || args.heads == 0) {
        return Status::kInvalid;
    }
    if (args.hostSeqOffsetsQ == nullptr || args.hostSeqOffsetsK == nullptr) {
        return Status::kInvalid;
    }
    if (args.hostSeqOffsetsQ[0] != 0 || args.hostSeqOffsetsK[0] != 0) {
        return Status::kInvalid;
    }
    if (args.headDimQk != HEAD_DIM_QK || args.headDimV != HEAD_DIM_V) {
        return Status::kInvalid;
    }
    constexpr uint64_t maxScatterGap = static_cast<uint64_t>(std::numeric_limits<uint16_t>::max()) * C0_NUM_PER_FRACTAL;
    if (static_cast<uint64_t>(args.heads - 1) * HEAD_DIM_QK > maxScatterGap) {
        return Status::kInvalid; // qGrad DataCopy dstStride is uint16_t
    }
    if (args.maxSeqLenQ == 0 || args.maxSeqLenK == 0) {
        return Status::kInvalid; // explicit max sequence length required
    }
    if (args.aicCoreCount == 0) {
        return Status::kInvalid;
    }
    if (!std::isfinite(args.alpha) || !std::isfinite(args.siluScale)) {
        return Status::kInvalid;
    }
    uint32_t maskPolicy = 0;
    if (!detail::MapWindow(args.windowSizeLeft, args.windowSizeRight, maskPolicy)) {
        return Status::kInvalid;
    }

    constexpr uint32_t mq = CompiledTileShape::MQ;
    constexpr uint32_t nk = CompiledTileShape::NK;

    uint64_t totalQ64 = 0;
    uint64_t totalK64 = 0;
    uint64_t totalKBlocks64 = 0;
    uint64_t totalQBlocks64 = 0;
    uint64_t totalWork64 = 0;
    for (uint32_t b = 0; b < args.batch; ++b) {
        if (args.hostSeqOffsetsQ[b + 1] < args.hostSeqOffsetsQ[b] ||
            args.hostSeqOffsetsK[b + 1] < args.hostSeqOffsetsK[b]) {
            return Status::kInvalid; // non-monotonic
        }
        uint32_t lq = static_cast<uint32_t>(args.hostSeqOffsetsQ[b + 1] - args.hostSeqOffsetsQ[b]);
        uint32_t lk = static_cast<uint32_t>(args.hostSeqOffsetsK[b + 1] - args.hostSeqOffsetsK[b]);
        if (lq == 0 || lk == 0) {
            return Status::kInvalid; // empty sequence
        }
        if (lq > args.maxSeqLenQ || lk > args.maxSeqLenK) {
            return Status::kInvalid; // actual length exceeds explicit max
        }
        uint32_t qTiles = 1 + (lq - 1) / mq;
        uint32_t kTiles = 1 + (lk - 1) / nk;
        uint64_t batchKBlocks = 0;
        uint64_t batchQBlocks = 0;
        if (!detail::CheckedMul(kTiles, args.heads, batchKBlocks) ||
            !detail::CheckedMul(qTiles, args.heads, batchQBlocks) ||
            totalKBlocks64 > std::numeric_limits<uint64_t>::max() - batchKBlocks ||
            totalQBlocks64 > std::numeric_limits<uint64_t>::max() - batchQBlocks) {
            return Status::kInvalid;
        }
        totalKBlocks64 += batchKBlocks;
        totalQBlocks64 += batchQBlocks;
        uint64_t batchWorkPerHead = 0;
        for (uint32_t kTile = 0; kTile < kTiles; ++kTile) {
            uint32_t kBegin = kTile * nk;
            uint32_t validQBlocks = qTiles;
            if (maskPolicy == Catlass::Gemm::Kernel::HstuBackwardParams::CAUSAL_POLICY) {
                validQBlocks -=
                    Catlass::Epilogue::Block::BottomRightCausalMask::FirstValidQueryTile(kBegin, lq, lk, mq);
            }
            batchWorkPerHead += validQBlocks;
        }
        uint64_t batchWork = 0;
        if (!detail::CheckedMul(batchWorkPerHead, args.heads, batchWork) ||
            totalWork64 > std::numeric_limits<uint64_t>::max() - batchWork) {
            return Status::kInvalid;
        }
        totalWork64 += batchWork;
        totalQ64 += lq;
        totalK64 += lk;
        if (totalQ64 > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
            totalK64 > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
            return Status::kInvalid; // int32 seq-offset range overflow
        }
    }

    if (totalKBlocks64 > std::numeric_limits<uint32_t>::max() ||
        totalQBlocks64 > std::numeric_limits<uint32_t>::max()) {
        return Status::kInvalid;
    }
    uint32_t blockDim = args.aicCoreCount < totalKBlocks64 ? args.aicCoreCount : totalKBlocks64;

    uint64_t dqAccumBytes = 0;
    if (!detail::CheckedMul(totalQ64, static_cast<uint64_t>(args.heads), dqAccumBytes) ||
        !detail::CheckedMul(dqAccumBytes, static_cast<uint64_t>(HEAD_DIM_QK), dqAccumBytes) ||
        !detail::CheckedMul(dqAccumBytes, static_cast<uint64_t>(sizeof(float)), dqAccumBytes)) {
        return Status::kInvalid; // workspace byte overflow
    }

    uint64_t dRabBytes = 0;
    if (args.hasRab) {
        if (!detail::CheckedMul(static_cast<uint64_t>(args.batch), static_cast<uint64_t>(args.heads), dRabBytes) ||
            !detail::CheckedMul(dRabBytes, static_cast<uint64_t>(args.maxSeqLenQ), dRabBytes) ||
            !detail::CheckedMul(dRabBytes, static_cast<uint64_t>(args.maxSeqLenK), dRabBytes) ||
            !detail::CheckedMul(dRabBytes, 2u, dRabBytes)) {
            return Status::kInvalid; // dRAB byte overflow
        }
    }

    auto& tiling = plan.tiling;
    tiling.batch = args.batch;
    tiling.heads = args.heads;
    tiling.totalQTokens = static_cast<uint32_t>(totalQ64);
    tiling.totalKTokens = static_cast<uint32_t>(totalK64);
    tiling.headDimQk = HEAD_DIM_QK;
    tiling.headDimV = HEAD_DIM_V;
    tiling.maxSeqLenQ = args.maxSeqLenQ;
    tiling.maxSeqLenK = args.maxSeqLenK;
    tiling.mq = mq;
    tiling.nk = nk;
    tiling.totalKBlocks = static_cast<uint32_t>(totalKBlocks64);
    tiling.totalQBlocks = static_cast<uint32_t>(totalQBlocks64);
    tiling.totalWork = totalWork64;
    tiling.activeCoreCount = blockDim;
    tiling.hasRab = args.hasRab ? 1 : 0;
    tiling.maskPolicy = maskPolicy;
    tiling.alpha = args.alpha;
    tiling.siluScale = args.siluScale;
    plan.blockDim = blockDim;
    plan.dqAccumBytes = static_cast<size_t>(dqAccumBytes);
    plan.dRabBytes = static_cast<size_t>(dRabBytes);
    // Without a mask or padding the kernel overwrites the entire dRab tensor.
    plan.clearDRab = args.hasRab && (maskPolicy == Catlass::Gemm::Kernel::HstuBackwardParams::CAUSAL_POLICY ||
                                     totalQ64 != static_cast<uint64_t>(args.batch) * args.maxSeqLenQ ||
                                     totalK64 != static_cast<uint64_t>(args.batch) * args.maxSeqLenK);
    return Status::kSuccess;
}

} // namespace HstuBackward

#if defined(HSTU_BACKWARD_ENABLE_KERNEL_LAUNCH)

#include <acl/acl.h>
#include "catlass/epilogue/block/block_epilogue_hstu_backward_dq_finalize.hpp"
#include "catlass/epilogue/block/block_epilogue_hstu_backward_score.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"

namespace HstuBackward {

template <class Element, uint32_t MaskPolicy>
CATLASS_DEVICE void RunHstuBackward(
    GM_ADDR grad, GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR seqOffsetsQ, GM_ADDR seqOffsetsK, GM_ADDR dqAccum,
    GM_ADDR qGrad, GM_ADDR kGrad, GM_ADDR vGrad, GM_ADDR rab, GM_ADDR dRab, GM_ADDR tiling)
{
    using ScorePolicy = Catlass::Epilogue::EpilogueAscend950HstuBackwardScore;
    using FinalizePolicy = Catlass::Epilogue::EpilogueAscend950HstuBackwardDqFinalize;
    using MmadBlock = Catlass::Gemm::Block::BlockMmadHstuBackwardAscend950<Element, COMPILED_PROFILE>;
    using TileShape = CompiledTileShape;
    using ScoreBlock =
        Catlass::Epilogue::Block::BlockEpilogueHstuBackwardScore<ScorePolicy, Element, TileShape::MA, TileShape::NK>;
    using FinalizeBlock = Catlass::Epilogue::Block::BlockEpilogueHstuBackwardDqFinalize<FinalizePolicy, Element>;
    using MainKernel = Catlass::Gemm::Kernel::HstuBackwardKernel<MmadBlock, ScoreBlock, FinalizeBlock>;
    auto tilingData = reinterpret_cast<__gm__ Catlass::Gemm::Kernel::HstuBackwardTiling*>(tiling);
    Catlass::Gemm::Kernel::HstuBackwardParams params{};
    params.grad = grad;
    params.q = q;
    params.k = k;
    params.v = v;
    params.seqOffsetsQ = seqOffsetsQ;
    params.seqOffsetsK = seqOffsetsK;
    params.dqAccum = dqAccum;
    params.qGrad = qGrad;
    params.kGrad = kGrad;
    params.vGrad = vGrad;
    params.batch = tilingData->batch;
    params.heads = tilingData->heads;
    params.totalQTokens = tilingData->totalQTokens;
    params.totalKTokens = tilingData->totalKTokens;
    params.headDimQk = HEAD_DIM_QK;
    params.headDimV = HEAD_DIM_V;
    params.maxSeqLenQ = tilingData->maxSeqLenQ;
    params.maxSeqLenK = tilingData->maxSeqLenK;
    params.rab = rab;
    params.dRab = dRab;
    params.mq = TileShape::MQ;
    params.nk = TileShape::NK;
    params.totalKBlocks = tilingData->totalKBlocks;
    params.totalQBlocks = tilingData->totalQBlocks;
    params.totalWork = tilingData->totalWork;
    params.activeCoreCount = tilingData->activeCoreCount;
    params.hasRab = tilingData->hasRab;
    params.maskPolicy = MaskPolicy;
    params.alpha = tilingData->alpha;
    params.siluScale = tilingData->siluScale;
    MainKernel kernel;
    kernel(params);
}

} // namespace HstuBackward

#define CATLASS_HSTU_BACKWARD_MAIN_ENTRY(SUFFIX, ELEMENT, MASK_POLICY)                                            \
    CATLASS_GLOBAL void HstuBackward_##SUFFIX(                                                                    \
        GM_ADDR grad, GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR seqOffsetsQ, GM_ADDR seqOffsetsK, GM_ADDR dqAccum, \
        GM_ADDR qGrad, GM_ADDR kGrad, GM_ADDR vGrad, GM_ADDR rab, GM_ADDR dRab, GM_ADDR tiling)                   \
    {                                                                                                             \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);                                                        \
        HstuBackward::RunHstuBackward<ELEMENT, MASK_POLICY>(                                                      \
            grad, q, k, v, seqOffsetsQ, seqOffsetsK, dqAccum, qGrad, kGrad, vGrad, rab, dRab, tiling);            \
    }

CATLASS_HSTU_BACKWARD_MAIN_ENTRY(Fp16NoMask, half, Catlass::Gemm::Kernel::HstuBackwardParams::NO_MASK_POLICY)
CATLASS_HSTU_BACKWARD_MAIN_ENTRY(Fp16Causal, half, Catlass::Gemm::Kernel::HstuBackwardParams::CAUSAL_POLICY)
CATLASS_HSTU_BACKWARD_MAIN_ENTRY(Bf16NoMask, bfloat16_t, Catlass::Gemm::Kernel::HstuBackwardParams::NO_MASK_POLICY)
CATLASS_HSTU_BACKWARD_MAIN_ENTRY(Bf16Causal, bfloat16_t, Catlass::Gemm::Kernel::HstuBackwardParams::CAUSAL_POLICY)

#undef CATLASS_HSTU_BACKWARD_MAIN_ENTRY

namespace HstuBackward {

template <class Element>
inline bool LaunchHstuBackward(
    HstuBackwardHostPlan const& plan, uint8_t* grad, uint8_t* q, uint8_t* k, uint8_t* v, uint8_t* seqOffsetsQ,
    uint8_t* seqOffsetsK, uint8_t* dqAccum, uint8_t* qGrad, uint8_t* kGrad, uint8_t* vGrad, uint8_t* rab, uint8_t* dRab,
    uint8_t* deviceTiling, aclrtStream stream)
{
    if (aclrtMemsetAsync(dqAccum, plan.dqAccumBytes, 0, plan.dqAccumBytes, stream) != ACL_ERROR_NONE) {
        return false;
    }
    if (plan.clearDRab && aclrtMemsetAsync(dRab, plan.dRabBytes, 0, plan.dRabBytes, stream) != ACL_ERROR_NONE) {
        (void)aclrtSynchronizeStream(stream);
        return false;
    }
    bool const isCausal = (plan.tiling.maskPolicy == Catlass::Gemm::Kernel::HstuBackwardParams::CAUSAL_POLICY);
    static_assert(
        std::is_same_v<Element, half> || std::is_same_v<Element, bfloat16_t>, "Unsupported kernel element type");
    if constexpr (std::is_same_v<Element, half>) {
        if (!isCausal) {
            HstuBackward_Fp16NoMask<<<plan.blockDim, nullptr, stream>>>(
                (GM_ADDR)grad, (GM_ADDR)q, (GM_ADDR)k, (GM_ADDR)v, (GM_ADDR)seqOffsetsQ, (GM_ADDR)seqOffsetsK,
                (GM_ADDR)dqAccum, (GM_ADDR)qGrad, (GM_ADDR)kGrad, (GM_ADDR)vGrad, (GM_ADDR)rab, (GM_ADDR)dRab,
                (GM_ADDR)deviceTiling);
        } else {
            HstuBackward_Fp16Causal<<<plan.blockDim, nullptr, stream>>>(
                (GM_ADDR)grad, (GM_ADDR)q, (GM_ADDR)k, (GM_ADDR)v, (GM_ADDR)seqOffsetsQ, (GM_ADDR)seqOffsetsK,
                (GM_ADDR)dqAccum, (GM_ADDR)qGrad, (GM_ADDR)kGrad, (GM_ADDR)vGrad, (GM_ADDR)rab, (GM_ADDR)dRab,
                (GM_ADDR)deviceTiling);
        }
    } else {
        if (!isCausal) {
            HstuBackward_Bf16NoMask<<<plan.blockDim, nullptr, stream>>>(
                (GM_ADDR)grad, (GM_ADDR)q, (GM_ADDR)k, (GM_ADDR)v, (GM_ADDR)seqOffsetsQ, (GM_ADDR)seqOffsetsK,
                (GM_ADDR)dqAccum, (GM_ADDR)qGrad, (GM_ADDR)kGrad, (GM_ADDR)vGrad, (GM_ADDR)rab, (GM_ADDR)dRab,
                (GM_ADDR)deviceTiling);
        } else {
            HstuBackward_Bf16Causal<<<plan.blockDim, nullptr, stream>>>(
                (GM_ADDR)grad, (GM_ADDR)q, (GM_ADDR)k, (GM_ADDR)v, (GM_ADDR)seqOffsetsQ, (GM_ADDR)seqOffsetsK,
                (GM_ADDR)dqAccum, (GM_ADDR)qGrad, (GM_ADDR)kGrad, (GM_ADDR)vGrad, (GM_ADDR)rab, (GM_ADDR)dRab,
                (GM_ADDR)deviceTiling);
        }
    }
    return true;
}

} // namespace HstuBackward

#endif // defined(HSTU_BACKWARD_ENABLE_KERNEL_LAUNCH)

#endif // CATLASS_EXAMPLES_104_ASCEND950_HSTU_BACKWARD_TILING_H
