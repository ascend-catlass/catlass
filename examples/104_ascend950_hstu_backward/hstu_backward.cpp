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
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#define HSTU_BACKWARD_ENABLE_KERNEL_LAUNCH 1
#include "hstu_backward_tiling.h"
#include "opdev/bfloat16.h"
#include "opdev/fp16_t.h"
#include "tiling/platform/platform_ascendc.h"

using HstuBackward::HEAD_DIM_QK;
using HstuBackward::HEAD_DIM_V;
using HstuBackward::HstuBackwardHostArgs;
using HstuBackward::HstuBackwardHostPlan;
using HstuBackward::LaunchHstuBackward;
using HstuBackward::PrepareHstuBackward;

struct Options {
    int32_t deviceId = 0;
    bool hasRab = true;
    bool maskCausal = false;
    bool isBf16 = false;
};

static uint32_t ParseUint32(std::string const& text, uint32_t maximum)
{
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos) {
        throw std::invalid_argument("expected an unsigned integer: " + text);
    }
    uint64_t value = std::stoull(text);
    if (value > maximum) {
        throw std::out_of_range("integer out of range: " + text);
    }
    return static_cast<uint32_t>(value);
}

static bool ParseOptions(int argc, char** argv, Options& opt)
{
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) {
            return false;
        }
        std::string key = argv[i];
        std::string value = argv[i + 1];
        if (key == "--device") {
            opt.deviceId = static_cast<int32_t>(ParseUint32(value, INT32_MAX));
        } else if (key == "--dtype" && (value == "fp16" || value == "bf16")) {
            opt.isBf16 = value == "bf16";
        } else if (key == "--causal") {
            opt.maskCausal = ParseUint32(value, 1) != 0;
        } else if (key == "--rab") {
            opt.hasRab = ParseUint32(value, 1) != 0;
        } else {
            return false;
        }
    }
    return true;
}

namespace {

struct AclSession {
    bool aclReady = false;
    bool deviceReady = false;
    int32_t deviceId = 0;
    AclSession() = default;
    AclSession(AclSession const&) = delete;
    AclSession& operator=(AclSession const&) = delete;
    ~AclSession()
    {
        if (deviceReady) {
            aclrtResetDevice(deviceId);
        }
        if (aclReady) {
            aclFinalize();
        }
    }
    bool Init(int32_t id)
    {
        deviceId = id;
        if (aclInit(nullptr) != ACL_ERROR_NONE) {
            return false;
        }
        aclReady = true;
        if (aclrtSetDevice(deviceId) != ACL_ERROR_NONE) {
            return false;
        }
        deviceReady = true;
        return true;
    }
};

struct AclStreamGuard {
    aclrtStream stream = nullptr;
    AclStreamGuard() = default;
    AclStreamGuard(AclStreamGuard const&) = delete;
    AclStreamGuard& operator=(AclStreamGuard const&) = delete;
    ~AclStreamGuard()
    {
        if (stream != nullptr) {
            aclrtDestroyStream(stream);
        }
    }
    bool Create()
    {
        return aclrtCreateStream(&stream) == ACL_ERROR_NONE;
    }
};

struct AclBuffer {
    uint8_t* ptr = nullptr;
    AclBuffer() = default;
    AclBuffer(AclBuffer const&) = delete;
    AclBuffer& operator=(AclBuffer const&) = delete;
    ~AclBuffer()
    {
        if (ptr != nullptr) {
            aclrtFree(ptr);
        }
    }
    bool Alloc(size_t bytes)
    {
        return aclrtMalloc(reinterpret_cast<void**>(&ptr), bytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_ERROR_NONE;
    }
    bool CopyIn(void const* host, size_t bytes)
    {
        return Alloc(bytes) && aclrtMemcpy(ptr, bytes, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_ERROR_NONE;
    }
    bool CopyOut(void* host, size_t bytes)
    {
        return aclrtMemcpy(host, bytes, ptr, bytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_ERROR_NONE;
    }
};

} // namespace

template <class Element>
static int RunBackward(Options const& opt)
{
    // One head, one sequence pair. Each input row is the first basis vector.
    // Consequently Q*K^T and grad*V^T are both all ones.
    constexpr uint32_t batch = 1, heads = 1, maxSeqLenQ = 5, maxSeqLenK = 3;
    constexpr uint32_t headDimQk = HEAD_DIM_QK, headDimV = HEAD_DIM_V;
    constexpr float alpha = 0.5f, siluScale = 0.25f;
    bool const hasRab = opt.hasRab;
    bool const maskCausal = opt.maskCausal;
    std::vector<int32_t> seqOffsetsQ{0, maxSeqLenQ}, seqOffsetsK{0, maxSeqLenK};

    HstuBackwardHostArgs args;
    args.batch = batch;
    args.heads = heads;
    args.hostSeqOffsetsQ = seqOffsetsQ.data();
    args.hostSeqOffsetsK = seqOffsetsK.data();
    args.maxSeqLenQ = maxSeqLenQ;
    args.maxSeqLenK = maxSeqLenK;
    args.hasRab = hasRab;
    args.windowSizeLeft = -1;
    args.windowSizeRight = maskCausal ? 0 : -1;
    args.alpha = alpha;
    args.siluScale = siluScale;

    uint32_t totalQTokens = maxSeqLenQ;
    uint32_t totalKTokens = maxSeqLenK;

    AclSession acl;
    if (!acl.Init(opt.deviceId)) {
        std::cerr << "acl init failed" << std::endl;
        return 2;
    }
    args.aicCoreCount = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();

    HstuBackwardHostPlan plan;
    if (PrepareHstuBackward(args, plan) != Catlass::Status::kSuccess) {
        std::cerr << "unsupported parameters" << std::endl;
        return 1;
    }

    AclStreamGuard streamGuard;
    if (!streamGuard.Create()) {
        std::cerr << "aclrtCreateStream failed" << std::endl;
        return 2;
    }
    aclrtStream stream = streamGuard.stream;

    std::vector<Element> q(static_cast<size_t>(totalQTokens) * heads * headDimQk, static_cast<Element>(0.0f));
    std::vector<Element> k(static_cast<size_t>(totalKTokens) * heads * headDimQk, static_cast<Element>(0.0f));
    std::vector<Element> v(static_cast<size_t>(totalKTokens) * heads * headDimV, static_cast<Element>(0.0f));
    std::vector<Element> grad(static_cast<size_t>(totalQTokens) * heads * headDimV, static_cast<Element>(0.0f));
    std::vector<Element> rab;
    if (hasRab) {
        rab.resize(plan.dRabBytes / sizeof(Element));
    }

    for (size_t i = 0; i < totalQTokens; ++i) {
        q[i * headDimQk] = static_cast<Element>(1.0f);
        grad[i * headDimV] = static_cast<Element>(1.0f);
    }
    for (size_t j = 0; j < totalKTokens; ++j) {
        k[j * headDimQk] = static_cast<Element>(1.0f);
        v[j * headDimV] = static_cast<Element>(1.0f);
    }
    std::fill(rab.begin(), rab.end(), static_cast<Element>(1.0f));

    AclBuffer deviceQ, deviceK, deviceV, deviceGrad, deviceDqAccum, deviceKGrad, deviceVGrad, deviceQGrad;
    AclBuffer deviceRab, deviceDRab, deviceSeqQ, deviceSeqK, deviceTiling;
    if (!deviceQ.CopyIn(q.data(), q.size() * sizeof(Element)) ||
        !deviceK.CopyIn(k.data(), k.size() * sizeof(Element)) ||
        !deviceV.CopyIn(v.data(), v.size() * sizeof(Element)) ||
        !deviceGrad.CopyIn(grad.data(), grad.size() * sizeof(Element)) ||
        (hasRab && !deviceRab.CopyIn(rab.data(), plan.dRabBytes)) ||
        !deviceSeqQ.CopyIn(seqOffsetsQ.data(), seqOffsetsQ.size() * sizeof(int32_t)) ||
        !deviceSeqK.CopyIn(seqOffsetsK.data(), seqOffsetsK.size() * sizeof(int32_t)) ||
        !deviceKGrad.Alloc(static_cast<size_t>(totalKTokens) * heads * headDimQk * sizeof(Element)) ||
        !deviceVGrad.Alloc(static_cast<size_t>(totalKTokens) * heads * headDimV * sizeof(Element)) ||
        !deviceQGrad.Alloc(static_cast<size_t>(totalQTokens) * heads * headDimQk * sizeof(Element)) ||
        (hasRab && !deviceDRab.Alloc(plan.dRabBytes))) {
        std::cerr << "alloc failed" << std::endl;
        return 3;
    }

    if (!deviceDqAccum.Alloc(plan.dqAccumBytes) || !deviceTiling.CopyIn(&plan.tiling, sizeof(plan.tiling))) {
        std::cerr << "workspace or tiling initialization failed" << std::endl;
        return 3;
    }
    using KernelElement = typename std::conditional<std::is_same<Element, op::bfloat16>::value, bfloat16_t, half>::type;
    if (!LaunchHstuBackward<KernelElement>(
            plan, deviceGrad.ptr, deviceQ.ptr, deviceK.ptr, deviceV.ptr, deviceSeqQ.ptr, deviceSeqK.ptr,
            deviceDqAccum.ptr, deviceQGrad.ptr, deviceKGrad.ptr, deviceVGrad.ptr, hasRab ? deviceRab.ptr : nullptr,
            hasRab ? deviceDRab.ptr : nullptr, deviceTiling.ptr, stream)) {
        std::cerr << "run failed" << std::endl;
        return 3;
    }
    if (aclrtSynchronizeStream(stream) != ACL_ERROR_NONE) {
        std::cerr << "sync failed" << std::endl;
        return 4;
    }

    std::vector<Element> kGrad(static_cast<size_t>(totalKTokens) * heads * headDimQk, static_cast<Element>(0.0f));
    std::vector<Element> vGrad(static_cast<size_t>(totalKTokens) * heads * headDimV, static_cast<Element>(0.0f));
    std::vector<Element> qGrad(static_cast<size_t>(totalQTokens) * heads * headDimQk, static_cast<Element>(0.0f));
    std::vector<Element> dRab(rab.size(), static_cast<Element>(0.0f));
    if (!deviceKGrad.CopyOut(kGrad.data(), kGrad.size() * sizeof(Element)) ||
        !deviceVGrad.CopyOut(vGrad.data(), vGrad.size() * sizeof(Element)) ||
        !deviceQGrad.CopyOut(qGrad.data(), qGrad.size() * sizeof(Element)) ||
        (hasRab && !deviceDRab.CopyOut(dRab.data(), dRab.size() * sizeof(Element)))) {
        std::cerr << "copy out failed" << std::endl;
        return 5;
    }

    const float x = alpha * (hasRab ? 2.0f : 1.0f);
    const float sigmoid = 1.0f / (1.0f + std::exp(-x));
    const float a = static_cast<float>(static_cast<Element>(siluScale * x * sigmoid));
    const float dp = static_cast<float>(static_cast<Element>(alpha * siluScale * sigmoid * (1 + x * (1 - sigmoid))));
    std::vector<float> expectedQ(q.size()), expectedK(k.size()), expectedV(v.size()), expectedRab(rab.size());
    for (int i = 0; i < static_cast<int>(maxSeqLenQ); ++i) {
        for (int j = 0; j < static_cast<int>(maxSeqLenK); ++j) {
            if (maskCausal && j > i + static_cast<int>(maxSeqLenK) - static_cast<int>(maxSeqLenQ)) {
                continue;
            }
            expectedQ[i * headDimQk] += dp;
            expectedK[j * headDimQk] += dp;
            expectedV[j * headDimV] += a;
            if (hasRab) {
                expectedRab[i * maxSeqLenK + j] = dp;
            }
        }
    }
    auto check = [](char const* name, auto const& actual, auto const& expected) {
        for (size_t i = 0; i < expected.size(); ++i) {
            float ref = static_cast<float>(static_cast<Element>(expected[i]));
            float value = static_cast<float>(actual[i]);
            if (!std::isfinite(value) || std::abs(value - ref) > 0.01f * std::abs(ref)) {
                std::cerr << name << "[" << i << "] expected " << ref << ", got " << value << std::endl;
                return false;
            }
        }
        return true;
    };
    if (!check("qGrad", qGrad, expectedQ) || !check("kGrad", kGrad, expectedK) || !check("vGrad", vGrad, expectedV) ||
        (hasRab && !check("dRab", dRab, expectedRab))) {
        return 7;
    }
    std::cout << "Gradient check passed" << std::endl;
    return 0;
}

int main(int argc, char** argv)
{
    Options opt;
    try {
        if (!ParseOptions(argc, argv, opt)) {
            std::cerr << "Options: --device ID --dtype fp16|bf16 --causal 0|1 --rab 0|1" << std::endl;
            return 1;
        }
    } catch (std::exception const& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
    if (opt.isBf16) {
        return RunBackward<op::bfloat16>(opt);
    }
    return RunBackward<op::fp16_t>(opt);
}
