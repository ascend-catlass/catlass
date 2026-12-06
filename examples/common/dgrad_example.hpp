/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef EXAMPLES_COMMON_DGRAD_EXAMPLE_HPP
#define EXAMPLES_COMMON_DGRAD_EXAMPLE_HPP

#include <acl/acl.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>
#include "golden/compare_data.hpp"
#include "catlass/conv_coord.hpp"

namespace DgradExample {
inline void Check(int status, const char* operation)
{
    if (status != 0)
        throw std::runtime_error(std::string(operation) + ": " + std::to_string(status));
}
struct Geometry {
    int64_t n{}, cin{}, cout{}, groups{1};
    int64_t input[3]{1, 1, 1}, output[3]{1, 1, 1}, kernel[3]{1, 1, 1};
    int64_t stride[3]{1, 1, 1}, dilation[3]{1, 1, 1}, padding[3]{0, 0, 0};
    bool bf16{};
    int device{0}, warmup{5}, iterations{20};
};
inline int64_t Integer(const char* argument, int64_t minimum = 1)
{
    const std::string text(argument);
    size_t parsed{};
    const auto value = std::stoll(text, &parsed);
    if (parsed != text.size() || value < minimum || value > INT32_MAX)
        throw std::invalid_argument("Invalid integer: " + text);
    return value;
}
inline Geometry Parse(int argc, const char** argv, int dimensions)
{
    const int dtypeIndex = dimensions == 3 ? 19 : 14;
    if (argc < dtypeIndex + 1 || argc > dtypeIndex + 5) {
        throw std::invalid_argument(
            dimensions == 3 ?
                "N Cin Di Hi Wi Cout Kd Kh Kw sD sH sW dD dH dW pD pH pW {float16|bfloat16} [device] [warmup] "
                "[iterations] [groups]" :
                "N Cin Hi Wi Cout Kh Kw sH sW dH dW pH pW {float16|bfloat16} [device] [warmup] [iterations] [groups]");
    }
    Geometry g{};
    int index = 1;
    g.n = Integer(argv[index++]);
    g.cin = Integer(argv[index++]);
    for (int axis = 3 - dimensions; axis < 3; ++axis)
        g.input[axis] = Integer(argv[index++]);
    g.cout = Integer(argv[index++]);
    struct Attribute {
        int64_t (&values)[3];
        int64_t minimum;
    };
    Attribute attributes[] = {{g.kernel, 1}, {g.stride, 1}, {g.dilation, 1}, {g.padding, 0}};
    for (auto& attribute : attributes) {
        for (int axis = 3 - dimensions; axis < 3; ++axis)
            attribute.values[axis] = Integer(argv[index++], attribute.minimum);
    }
    const std::string dtype(argv[index++]);
    if (dtype != "float16" && dtype != "bfloat16")
        throw std::invalid_argument("Unsupported dtype");
    g.bf16 = dtype == "bfloat16";
    if (index < argc)
        g.device = Integer(argv[index++], 0);
    if (index < argc)
        g.warmup = Integer(argv[index++], 0);
    if (index < argc)
        g.iterations = Integer(argv[index++]);
    if (index < argc)
        g.groups = Integer(argv[index++]);
    if (g.device > 7 || g.cin % g.groups || g.cout % g.groups || g.warmup > INT32_MAX - g.iterations)
        throw std::invalid_argument("Invalid device, groups or iteration count");
    for (int axis = 0; axis < 3; ++axis) {
        const auto numerator = g.input[axis] + 2 * g.padding[axis] - g.dilation[axis] * (g.kernel[axis] - 1) - 1;
        if (numerator < 0)
            throw std::invalid_argument("Invalid convolution output");
        g.output[axis] = numerator / g.stride[axis] + 1;
    }
    return g;
}
inline size_t Bytes(std::initializer_list<int64_t> extents)
{
    size_t result = sizeof(uint16_t);
    for (const auto extent : extents) {
        if (extent <= 0 || static_cast<uint64_t>(extent) > std::numeric_limits<size_t>::max() / result)
            throw std::overflow_error("Tensor size overflow");
        result *= static_cast<size_t>(extent);
    }
    return result;
}
struct Sizes {
    size_t dy{}, weight{}, dx{}, workspace{};
};
inline Sizes Validate(const Catlass::Conv::DgradProblem& p)
{
    if (!Catlass::Conv::DgradProblem::CanImplement(p))
        throw std::invalid_argument("Invalid or unsupported dgrad geometry");
    const auto &d = p.axis[0], &h = p.axis[1], &w = p.axis[2];
    return {
        Bytes({int64_t(p.batch), int64_t(p.cout), int64_t(d.output), int64_t(h.output), int64_t(w.output)}),
        Bytes({int64_t(p.cout), int64_t(p.cin / p.groups), int64_t(d.kernel), int64_t(h.kernel), int64_t(w.kernel)}),
        Bytes({int64_t(p.batch), int64_t(p.cin), int64_t(d.input), int64_t(h.input), int64_t(w.input)}), 0};
}
inline Catlass::Conv::DgradProblem MakeProblem(const Geometry& g)
{
    Catlass::Conv::DgradProblem p;
    p.batch = g.n;
    p.cin = g.cin;
    p.cout = g.cout;
    p.groups = g.groups;
    for (int i = 0; i < 3; ++i)
        p.axis[i] = {uint32_t(g.input[i]),    uint32_t(g.output[i]),  uint32_t(g.kernel[i]), uint32_t(g.stride[i]),
                     uint32_t(g.dilation[i]), uint32_t(g.padding[i]), uint32_t(g.padding[i])};
    return p;
}
class Runtime {
public:
    explicit Runtime(int device)
    {
        Check(aclInit(nullptr), "aclInit");
        try {
            Check(aclrtSetDevice(device), "aclrtSetDevice");
            Check(aclrtCreateStream(&stream), "aclrtCreateStream");
        } catch (...) {
            aclFinalize();
            throw;
        }
    }
    ~Runtime()
    {
        if (stream)
            aclrtDestroyStream(stream);
        aclFinalize();
    }
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;
    aclrtStream stream{};
};
class Buffer {
public:
    explicit Buffer(size_t bytes) : bytes(bytes)
    {
        if (!bytes)
            return;
        if (bytes > std::numeric_limits<size_t>::max() - 511)
            throw std::overflow_error("Allocation size overflow");
        Check(aclrtMalloc(&base, bytes + 511, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
        data = reinterpret_cast<void*>((reinterpret_cast<uintptr_t>(base) + 511) / 512 * 512);
    }
    ~Buffer()
    {
        if (base)
            aclrtFree(base);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void* data{};
    size_t bytes{};

private:
    void* base{};
};
template <class T>
std::vector<T> Read(const std::string& path, size_t bytes)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() < 0 || static_cast<uint64_t>(file.tellg()) != bytes || bytes % sizeof(T))
        throw std::runtime_error("Invalid file size: " + path);
    std::vector<T> values(bytes / sizeof(T));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(values.data()), bytes))
        throw std::runtime_error("Read failed: " + path);
    return values;
}
inline float Decode(uint16_t bits, bool bf16)
{
    if (bf16) {
        uint32_t word = static_cast<uint32_t>(bits) << 16;
        float result;
        std::memcpy(&result, &word, 4);
        return result;
    }
    const int exponent = (bits >> 10) & 31;
    const float magnitude = exponent == 0  ? std::ldexp(static_cast<float>(bits & 1023), -24) :
                            exponent == 31 ? (bits & 1023 ? std::numeric_limits<float>::quiet_NaN() :
                                                            std::numeric_limits<float>::infinity()) :
                                             std::ldexp(1.0f + static_cast<float>(bits & 1023) / 1024, exponent - 15);
    return bits & 32768 ? -magnitude : magnitude;
}
template <class Query, class Launch>
int Run(const Geometry& g, Query query, Launch launch)
{
    Runtime runtime(g.device);
    const Sizes sizes = query();
    Buffer dy(sizes.dy), weight(sizes.weight), dx(sizes.dx), workspace(sizes.workspace);
    for (auto item : {std::make_pair(&dy, "dy.bin"), std::make_pair(&weight, "weight.bin")}) {
        const auto values = Read<uint16_t>(std::string("data/") + item.second, item.first->bytes);
        Check(
            aclrtMemcpy(
                item.first->data, item.first->bytes, values.data(), item.first->bytes, ACL_MEMCPY_HOST_TO_DEVICE),
            "input copy");
    }
    Check(aclrtMemset(dx.data, dx.bytes, 0, dx.bytes), "clear output");
    if (workspace.bytes)
        Check(aclrtMemset(workspace.data, workspace.bytes, 0, workspace.bytes), "clear workspace");
    const auto launchOnce = [&]() {
        Check(launch(dy.data, weight.data, dx.data, workspace.data, workspace.bytes, runtime.stream), "dgrad launch");
        Check(aclrtSynchronizeStream(runtime.stream), "synchronize");
    };
    for (int i = 0; i < g.warmup; ++i)
        launchOnce();
    const auto begin = std::chrono::steady_clock::now();
    for (int i = 0; i < g.iterations; ++i)
        launchOnce();
    const double us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count() / g.iterations;
    std::vector<uint16_t> raw(dx.bytes / 2);
    Check(aclrtMemcpy(raw.data(), dx.bytes, dx.data, dx.bytes, ACL_MEMCPY_DEVICE_TO_HOST), "output copy");
    std::vector<float> actual(raw.size());
    std::transform(raw.begin(), raw.end(), actual.begin(), [&](uint16_t bits) { return Decode(bits, g.bf16); });
    if (const char* path = std::getenv("CATLASS_DUMP_OUTPUT")) {
        std::ofstream dump(path, std::ios::binary);
        if (!dump.write(reinterpret_cast<const char*>(raw.data()), dx.bytes))
            throw std::runtime_error("Output dump failed");
    }
    std::cout << "CATLASS average time: " << us << " us\n";
    if (!std::all_of(actual.begin(), actual.end(), [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("Non-finite output");
    if (actual.size() > std::numeric_limits<size_t>::max() / sizeof(float))
        throw std::overflow_error("Golden size overflow");
    const auto golden = Read<float>("data/golden.bin", actual.size() * sizeof(float));
    if (!std::all_of(golden.begin(), golden.end(), [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("Non-finite golden");
    const uint64_t reduction = static_cast<uint64_t>(g.cout / g.groups) * g.kernel[0] * g.kernel[1] * g.kernel[2];
    const auto errors =
        Catlass::golden::CompareData(actual, golden, static_cast<uint32_t>(std::min<uint64_t>(reduction, UINT32_MAX)));
    std::cout << (errors.empty() ? "Compare success.\n" : "Compare failed.\n");
    return errors.empty() ? 0 : 1;
}
} // namespace DgradExample
#endif
