/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#include <cstddef>
#include <stdexcept>
#include <string>

#include <acl/acl.h>

#define HSTU_BACKWARD_ENABLE_KERNEL_LAUNCH 1
#include "hstu_backward_tiling.h"

#include "catlass_kernel_prebuilt.h"
#include "../common/workspace_alloc.h"

// The optest input shapes must match the loaded prebuilt kernel.
extern "C" __attribute__((visibility("default"))) const uint32_t CatlassHstuBackwardHeadDims[] = {
    HstuBackward::HEAD_DIM_QK, HstuBackward::HEAD_DIM_V};

namespace CatlassKernel {

void Ascend950HstuBackward(const uint32_t blockNum, aclrtStream stream, const HstuBackwardParams& params)
{
    if (params.maskType > 1 || (params.dataType != ACL_FLOAT16 && params.dataType != ACL_BF16)) {
        throw std::runtime_error("Unsupported mask or data type for Ascend950HstuBackward");
    }
    const auto offsetCount = static_cast<std::size_t>(params.batch) + 1;
    if (params.seqOffsetsQHost.size() != offsetCount || params.seqOffsetsKHost.size() != offsetCount) {
        throw std::runtime_error("seqOffsetsQHost and seqOffsetsKHost must each have length batch + 1");
    }
    HstuBackward::HstuBackwardHostArgs args{};
    args.batch = params.batch;
    args.heads = params.numHeads;
    args.headDimQk = params.headDimQk;
    args.headDimV = params.headDimV;
    args.maxSeqLenQ = params.maxSeqLenQ;
    args.maxSeqLenK = params.maxSeqLenK;
    args.aicCoreCount = blockNum;
    args.hasRab = params.hasRab;
    args.windowSizeLeft = -1;
    args.windowSizeRight = params.maskType == 1 ? 0 : -1;
    args.hostSeqOffsetsQ = params.seqOffsetsQHost.data();
    args.hostSeqOffsetsK = params.seqOffsetsKHost.data();
    args.alpha = params.alpha;
    args.siluScale = params.siluScale;

    HstuBackward::HstuBackwardHostPlan plan{};
    if (HstuBackward::PrepareHstuBackward(args, plan) != Catlass::Status::kSuccess) {
        throw std::runtime_error("PrepareHstuBackward failed: unsupported or invalid HSTU backward parameters");
    }

    uint8_t* grad = params.inputAddr.at(0);
    uint8_t* q = params.inputAddr.at(1);
    uint8_t* k = params.inputAddr.at(2);
    uint8_t* v = params.inputAddr.at(3);
    uint8_t* seqOffsetsQ = params.inputAddr.at(4);
    uint8_t* seqOffsetsK = params.inputAddr.at(5);
    uint8_t* rab = params.hasRab ? params.inputAddr.at(6) : nullptr;

    uint8_t* qGrad = params.outputAddr.at(0);
    uint8_t* kGrad = params.outputAddr.at(1);
    uint8_t* vGrad = params.outputAddr.at(2);
    uint8_t* dRab = params.hasRab ? params.outputAddr.at(3) : nullptr;

    if (g_catlassWorkspaceAlloc == nullptr || g_catlassWorkspaceAllocFromHost == nullptr) {
        throw std::runtime_error("CATLASS workspace allocator is not initialized");
    }

    uint8_t* deviceTiling = g_catlassWorkspaceAllocFromHost(&plan.tiling, sizeof(plan.tiling));
    uint8_t* dqAccum = g_catlassWorkspaceAlloc(plan.dqAccumBytes);
    if (deviceTiling == nullptr || dqAccum == nullptr) {
        if (g_catlassWorkspaceFree != nullptr) {
            if (deviceTiling != nullptr) {
                g_catlassWorkspaceFree(deviceTiling, sizeof(plan.tiling));
            }
            if (dqAccum != nullptr) {
                g_catlassWorkspaceFree(dqAccum, plan.dqAccumBytes);
            }
        }
        throw std::runtime_error("Failed to allocate device workspace for Ascend950HstuBackward");
    }

    bool launched = false;
    if (params.dataType == ACL_FLOAT16) {
        launched = HstuBackward::LaunchHstuBackward<half>(
            plan, grad, q, k, v, seqOffsetsQ, seqOffsetsK, dqAccum, qGrad, kGrad, vGrad, rab, dRab, deviceTiling,
            stream);
    } else {
        launched = HstuBackward::LaunchHstuBackward<bfloat16_t>(
            plan, grad, q, k, v, seqOffsetsQ, seqOffsetsK, dqAccum, qGrad, kGrad, vGrad, rab, dRab, deviceTiling,
            stream);
    }

    const aclError syncErr = aclrtSynchronizeStream(stream);
    if (syncErr != ACL_ERROR_NONE) {
        // Keep the workspace alive while device completion is unknown.
        throw std::runtime_error("Ascend950HstuBackward stream sync failed: " + std::to_string(syncErr));
    }
    if (g_catlassWorkspaceFree != nullptr) {
        g_catlassWorkspaceFree(deviceTiling, sizeof(plan.tiling));
        g_catlassWorkspaceFree(dqAccum, plan.dqAccumBytes);
    }

    if (!launched) {
        throw std::runtime_error("Ascend950HstuBackward kernel launch failed");
    }
}

} // namespace CatlassKernel
