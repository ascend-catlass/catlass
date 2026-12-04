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

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnn_catlass_python_basic_matmul.h"

namespace {

constexpr size_t GUARD_BYTES = 512;
constexpr int ITERATIONS = 3;
constexpr float ATOL = 0.002f;
constexpr float RTOL = 0.002f;

#define ACL_CHECK(condition)                                             \
    do {                                                                 \
        const aclError aclStatus = (condition);                          \
        if (aclStatus != ACL_SUCCESS) {                                  \
            const char* detail = aclGetRecentErrMsg();                   \
            std::cerr << "ACL error " << aclStatus << " at " #condition; \
            if (detail != nullptr) {                                     \
                std::cerr << ": " << detail;                             \
            }                                                            \
            std::cerr << std::endl;                                      \
            std::exit(1);                                                \
        }                                                                \
    } while (0)

inline aclTensor* Create2DAclTensorFromDataPtr(uint8_t* dataPtr, int64_t m, int64_t n)
{
    const int64_t dims[2] = {m, n};
    const int64_t strides[2] = {n, 1};
    return aclCreateTensor(dims, 2, ACL_FLOAT16, strides, 0, ACL_FORMAT_ND, dims, 2, dataPtr);
}

inline aclTensor* CreateAclTensorFromShapeAndDataPtr(const std::vector<int64_t>& shape, uint8_t* dataPtr)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (size_t axis = shape.size() - 1; axis > 0; --axis) {
        strides[axis - 1] = strides[axis] * shape[axis];
    }
    return aclCreateTensor(
        shape.data(), shape.size(), ACL_FLOAT16, strides.data(), 0, ACL_FORMAT_ND, shape.data(), shape.size(), dataPtr);
}

void CheckGuards(const std::vector<uint8_t>& guarded)
{
    const size_t tail = guarded.size() - GUARD_BYTES;
    for (size_t i = 0; i < GUARD_BYTES; ++i) {
        if (guarded[i] != 0xFF || guarded[tail + i] != 0xFF) {
            std::cerr << "MatMul wrote outside the output buffer." << std::endl;
            std::exit(1);
        }
    }
}

void CompareData(
    const std::vector<float>& hostA, const std::vector<float>& hostB, const std::vector<aclFloat16>& hostC, int64_t m,
    int64_t n, int64_t k, int iteration)
{
    float maxError = 0.0f;
    for (int64_t row = 0; row < m; ++row) {
        for (int64_t column = 0; column < n; ++column) {
            float expected = 0.0f;
            for (int64_t inner = 0; inner < k; ++inner) {
                expected += hostA[row * k + inner] * hostB[inner * n + column];
            }
            expected = aclFloat16ToFloat(aclFloatToFloat16(expected));
            const float actual = aclFloat16ToFloat(hostC[row * n + column]);
            const float error = std::abs(actual - expected);
            if (!std::isfinite(actual) || error > ATOL + RTOL * std::abs(expected)) {
                std::cerr << "Compare failed at (" << row << "," << column << "): expected=" << expected
                          << ", actual=" << actual << std::endl;
                std::exit(1);
            }
            maxError = std::max(maxError, error);
        }
    }
    std::cout << "M=" << m << " N=" << n << " K=" << k << " iteration=" << iteration
              << ": Compare success, max error=" << maxError << std::endl;
}

void Run(aclrtStream stream, int64_t m, int64_t n, int64_t k)
{
    if (m <= 0 || n <= 0 || k <= 0 || m > std::numeric_limits<int32_t>::max() ||
        n > std::numeric_limits<int32_t>::max() || k > std::numeric_limits<int32_t>::max()) {
        std::cerr << "M, N, and K must be positive int32 values." << std::endl;
        std::exit(1);
    }

    const size_t lenA = static_cast<size_t>(m) * static_cast<size_t>(k);
    const size_t lenB = static_cast<size_t>(k) * static_cast<size_t>(n);
    const size_t lenC = static_cast<size_t>(m) * static_cast<size_t>(n);

    const size_t sizeA = lenA * sizeof(aclFloat16);
    const size_t sizeB = lenB * sizeof(aclFloat16);
    const size_t sizeC = lenC * sizeof(aclFloat16);
    const size_t sizeGuardedC = sizeC + 2 * GUARD_BYTES;

    std::vector<aclFloat16> hostA(lenA);
    std::vector<aclFloat16> hostB(lenB);
    std::vector<float> floatA(lenA);
    std::vector<float> floatB(lenB);
    std::vector<aclFloat16> hostC(lenC);
    std::vector<uint8_t> hostGuardedC(sizeGuardedC);

    uint8_t* deviceA{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceA), sizeA, ACL_MEM_MALLOC_HUGE_FIRST));

    uint8_t* deviceB{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceB), sizeB, ACL_MEM_MALLOC_HUGE_FIRST));

    uint8_t* deviceC{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceC), sizeGuardedC, ACL_MEM_MALLOC_HUGE_FIRST));
    uint8_t* output = deviceC + GUARD_BYTES;

    // aclnn interface needs aclTensor as params
    aclTensor* tensorA = Create2DAclTensorFromDataPtr(deviceA, m, k);
    aclTensor* tensorB = Create2DAclTensorFromDataPtr(deviceB, k, n);
    aclTensor* tensorC = Create2DAclTensorFromDataPtr(output, m, n);

    std::mt19937 generator(0);
    std::uniform_real_distribution<float> distribution(-5.0f, 5.0f);

    for (int iteration = 0; iteration < ITERATIONS; ++iteration) {
        for (size_t i = 0; i < lenA; ++i) {
            hostA[i] = aclFloatToFloat16(distribution(generator));
            floatA[i] = aclFloat16ToFloat(hostA[i]);
        }
        for (size_t i = 0; i < lenB; ++i) {
            hostB[i] = aclFloatToFloat16(distribution(generator));
            floatB[i] = aclFloat16ToFloat(hostB[i]);
        }
        ACL_CHECK(aclrtMemcpy(deviceA, sizeA, hostA.data(), sizeA, ACL_MEMCPY_HOST_TO_DEVICE));
        ACL_CHECK(aclrtMemcpy(deviceB, sizeB, hostB.data(), sizeB, ACL_MEMCPY_HOST_TO_DEVICE));
        ACL_CHECK(aclrtMemset(deviceC, sizeGuardedC, 0xFF, sizeGuardedC));

        // aclnn call
        size_t sizeWorkspace = 0;
        aclOpExecutor* executor;
        ACL_CHECK(aclnnCatlassPythonBasicMatmulGetWorkspaceSize(tensorA, tensorB, tensorC, &sizeWorkspace, &executor));
        uint8_t* deviceWorkspace = nullptr;
        if (sizeWorkspace > 0) {
            ACL_CHECK(
                aclrtMalloc(reinterpret_cast<void**>(&deviceWorkspace), sizeWorkspace, ACL_MEM_MALLOC_HUGE_FIRST));
        }
        ACL_CHECK(aclnnCatlassPythonBasicMatmul(deviceWorkspace, sizeWorkspace, executor, stream));
        ACL_CHECK(aclrtSynchronizeStream(stream));
        if (sizeWorkspace > 0) {
            ACL_CHECK(aclrtFree(deviceWorkspace));
        }

        ACL_CHECK(aclrtMemcpy(hostGuardedC.data(), sizeGuardedC, deviceC, sizeGuardedC, ACL_MEMCPY_DEVICE_TO_HOST));
        CheckGuards(hostGuardedC);
        std::memcpy(hostC.data(), hostGuardedC.data() + GUARD_BYTES, sizeC);

        CompareData(floatA, floatB, hostC, m, n, k, iteration);
    }

    ACL_CHECK(aclDestroyTensor(tensorA));
    ACL_CHECK(aclDestroyTensor(tensorB));
    ACL_CHECK(aclDestroyTensor(tensorC));
    ACL_CHECK(aclrtFree(deviceA));
    ACL_CHECK(aclrtFree(deviceB));
    ACL_CHECK(aclrtFree(deviceC));
}

void CheckRejected(
    const std::vector<int64_t>& shapeA, const std::vector<int64_t>& shapeB, const std::vector<int64_t>& shapeC,
    const char* description)
{
    auto elementCount = [](const std::vector<int64_t>& shape) {
        size_t elements = 1;
        for (auto dimension : shape) {
            elements *= static_cast<size_t>(dimension);
        }
        return elements;
    };
    const size_t bytesA = elementCount(shapeA) * sizeof(aclFloat16);
    const size_t bytesB = elementCount(shapeB) * sizeof(aclFloat16);
    const size_t bytesC = elementCount(shapeC) * sizeof(aclFloat16);

    uint8_t* deviceA{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceA), bytesA, ACL_MEM_MALLOC_HUGE_FIRST));
    uint8_t* deviceB{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceB), bytesB, ACL_MEM_MALLOC_HUGE_FIRST));
    uint8_t* deviceC{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceC), bytesC, ACL_MEM_MALLOC_HUGE_FIRST));

    aclTensor* tensorA = CreateAclTensorFromShapeAndDataPtr(shapeA, deviceA);
    aclTensor* tensorB = CreateAclTensorFromShapeAndDataPtr(shapeB, deviceB);
    aclTensor* tensorC = CreateAclTensorFromShapeAndDataPtr(shapeC, deviceC);

    size_t sizeWorkspace = 0;
    aclOpExecutor* executor = nullptr;
    const aclError status =
        aclnnCatlassPythonBasicMatmulGetWorkspaceSize(tensorA, tensorB, tensorC, &sizeWorkspace, &executor);
    if (status == ACL_SUCCESS) {
        std::cerr << "Invalid shape was accepted: " << description << std::endl;
        std::exit(1);
    }
    std::cout << "Rejected " << description << ": " << status << std::endl;

    ACL_CHECK(aclDestroyTensor(tensorA));
    ACL_CHECK(aclDestroyTensor(tensorB));
    ACL_CHECK(aclDestroyTensor(tensorC));
    ACL_CHECK(aclrtFree(deviceA));
    ACL_CHECK(aclrtFree(deviceB));
    ACL_CHECK(aclrtFree(deviceC));
}

} // namespace

int main(int argc, char** argv)
{
    if (!(argc == 1 || argc == 2 || argc == 5 || (argc == 3 && std::string(argv[2]) == "--reject-shape"))) {
        std::cerr << "Usage: run_catlass_python_basic_matmul [device_id] [M N K | --reject-shape]" << std::endl;
        return 1;
    }
    const int32_t deviceId = argc > 1 ? std::stoi(argv[1]) : 0;

    aclrtStream stream{nullptr};
    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(deviceId));
    ACL_CHECK(aclrtCreateStream(&stream));

    if (argc == 3) {
        CheckRejected({16, 24}, {25, 32}, {16, 32}, "mismatched K");
        CheckRejected({1, 16, 24}, {24, 32}, {16, 32}, "rank-3 A");
        CheckRejected({16, 24}, {24, 32}, {16, 31}, "wrong output shape");
    } else if (argc == 5) {
        Run(stream, std::stoll(argv[2]), std::stoll(argv[3]), std::stoll(argv[4]));
    } else {
        const std::array<std::array<int64_t, 3>, 8> cases = {{
            {32, 32, 32},
            {16, 16, 16},
            {1, 1, 1},
            {64, 96, 128},
            {17, 19, 23},
            {33, 65, 47},
            {37, 11, 67},
            {257, 193, 129},
        }};
        for (const auto& shape : cases) {
            Run(stream, shape[0], shape[1], shape[2]);
        }
    }

    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(deviceId));
    ACL_CHECK(aclFinalize());
    return 0;
}
