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

// By setting the K_MAX_SHAPE_DIM macro, the dimension of the AscendC Tensor's ShapeInfo is configured to 0,
// optimizing stack space. If you need to use the ShapeInfo of the AscendC Tensor, please undefine this macro.
#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#include <cstdint>
#include <cstddef>
#include <fstream>
#include <cstring>
#include <cerrno>
#include <limits>
#include <cstdio>
#include <chrono>
#include <type_traits>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include <acl/acl.h>

#include "catlass/arch/arch.hpp"
#include "catlass/catlass.hpp"
#include "catlass/conv_coord.hpp"
#include "catlass/status.hpp"

#include "golden.hpp"
#include "helper.hpp"
#include "catlass/conv/block/block_conv_wgrad.hpp"
#include "catlass/conv/device/device_conv.hpp"
#include "catlass/conv/kernel/basic_conv_wgrad_tla.hpp"
#include "catlass/conv/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"

using namespace Catlass;

/// Host-side data and ACL lifetime helpers, kept local so the example is
/// self-contained: one CMake target, one driver and no cross-example header.
namespace wgrad_host {

template <class Element>
bool ReadTensor(std::string const& path, std::vector<Element>& tensor)
{
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    auto const bytes = tensor.size() * sizeof(Element);
    if (!input || input.tellg() != static_cast<std::streamoff>(bytes)) {
        std::cerr << "Missing input or unexpected tensor size: " << path << std::endl;
        return false;
    }
    input.seekg(0);
    return static_cast<bool>(input.read(reinterpret_cast<char*>(tensor.data()), bytes));
}

template <class Element>
bool WriteTensor(std::string const& path, std::vector<Element> const& tensor)
{
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output || !output.write(reinterpret_cast<char const*>(tensor.data()), tensor.size() * sizeof(Element))) {
        std::cerr << "Failed to write output: " << path << std::endl;
        return false;
    }
    return true;
}

/// True for the BF16 element type; selects the matching precision comparison.
template <class Element>
struct IsBf16Type {
    static constexpr bool VALUE = false;
};

template <>
struct IsBf16Type<bfloat16_t> {
    static constexpr bool VALUE = true;
};

template <class Element>
constexpr bool IsBf16()
{
    return IsBf16Type<Element>::VALUE;
}

inline float HalfBitsToFloat(uint16_t bits)
{
    uint32_t const sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
    uint32_t exponent = (bits >> 10) & 0x1fu;
    uint32_t mantissa = bits & 0x3ffu;
    uint32_t wide = 0;
    if (exponent == 0u) {
        if (mantissa == 0u) {
            wide = sign;
        } else {
            int32_t shift = 0;
            while ((mantissa & 0x400u) == 0u) {
                mantissa <<= 1;
                ++shift;
            }
            mantissa &= 0x3ffu;
            // A half subnormal is mantissa * 2^-24, so once the 10-bit mantissa is
            // normalised (shift leading zeros spent) its float exponent is
            // -14 - shift, i.e. the biased value 127 - 14 - shift. Writing 15 here
            // returned every FP16 subnormal at half its true value.
            wide = sign | (static_cast<uint32_t>(127 - 14 - shift) << 23) | (mantissa << 13);
        }
    } else if (exponent == 0x1fu) {
        wide = sign | 0x7f800000u | (mantissa << 13);
    } else {
        wide = sign | ((exponent - 15u + 127u) << 23) | (mantissa << 13);
    }
    float converted = 0.0f;
    std::memcpy(&converted, &wide, sizeof(converted));
    return converted;
}

inline float Bf16BitsToFloat(uint16_t bits)
{
    uint32_t const wide = static_cast<uint32_t>(bits) << 16;
    float converted = 0.0f;
    std::memcpy(&converted, &wide, sizeof(converted));
    return converted;
}

template <class Element>
inline float NumericFloat(uint16_t bits);

template <>
inline float NumericFloat<half>(uint16_t bits)
{
    return HalfBitsToFloat(bits);
}

template <>
inline float NumericFloat<bfloat16_t>(uint16_t bits)
{
    return Bf16BitsToFloat(bits);
}

/// Owner of the context, the stream and every allocation one run makes.
///
/// The examples return from deep inside the driver on the error paths (a dump
/// file that cannot be opened, for instance), so the release must be tied to the
/// scope of the run rather than to a hand-written exit label: the destructor
/// frees the buffers, then the stream, then the
/// device context.
class DeviceScope {
public:
    explicit DeviceScope(int32_t deviceId) : deviceId_(deviceId)
    {}

    ~DeviceScope()
    {
        Release();
    }

    DeviceScope(DeviceScope const&) = delete;
    DeviceScope& operator=(DeviceScope const&) = delete;

    /// Take the context and create the stream the run executes on.
    void Initialize()
    {
        ACL_CHECK(aclInit(nullptr));
        ACL_CHECK(aclrtSetDevice(deviceId_));
        ACL_CHECK(aclrtCreateStream(&stream_));
        initialized_ = true;
    }

    /// Allocate `bytes` on the device and hand the pointer to the run.
    void* Alloc(size_t bytes)
    {
        void* raw{nullptr};
        ACL_CHECK(aclrtMalloc(&raw, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        buffers_.push_back(raw);
        return raw;
    }

    aclrtStream Stream() const
    {
        return stream_;
    }

    /// Release everything this scope owns.  Called by the destructor; an example
    /// with an explicit exit path may call it earlier, and the second call is a
    /// no-op.
    void Release()
    {
        if (released_) {
            return;
        }
        released_ = true;
        for (void* buffer : buffers_) {
            if (buffer != nullptr) {
                aclrtFree(buffer);
            }
        }
        buffers_.clear();
        if (stream_ != nullptr) {
            aclrtDestroyStream(stream_);
            stream_ = nullptr;
        }
        if (initialized_) {
            aclrtResetDevice(deviceId_);
            aclFinalize();
            initialized_ = false;
        }
    }

private:
    int32_t deviceId_{-1};
    aclrtStream stream_{nullptr};
    std::vector<void*> buffers_{};
    bool initialized_{false};
    bool released_{false};
};

} // namespace wgrad_host

/// Conv2d weight gradient, example driver.
///
/// The operator computes dW[cout][cin][kh][kw] from dY[N][cout][ho][wo] and
/// X[N][cin][hi][wi] in the layout the caller already has: NCHW inputs, OIHW
/// output, no host packing.  Internal accumulation is FP32 and the delivery
/// writes the input-dtype OIHW output on the device.
struct Options {
    const std::string HELPER =
        "110_ascend950_conv2d_wgrad batch cin hi wi cout ho wo kh kw strideH strideW dilationH dilationW "
        "padTop padLeft [dtype=float16|bfloat16] [splitk] [deviceId] [warmup] [iterations]";

    uint32_t batch{2};
    uint32_t cin{32};
    uint32_t hi{14};
    uint32_t wi{14};
    uint32_t cout{32};
    uint32_t ho{14};
    uint32_t wo{14};
    uint32_t kh{3};
    uint32_t kw{3};
    uint32_t strideH{1};
    uint32_t strideW{1};
    uint32_t dilationH{1};
    uint32_t dilationW{1};
    uint32_t padTop{1};
    uint32_t padLeft{1};
    uint32_t splitk{1};
    std::string dtype{"float16"};
    int32_t deviceId{0};
    uint32_t warmup{5};
    uint32_t iterations{20};

    template <typename T>
    static bool ParseUnsigned(const char* text, T& value)
    {
        if (text == nullptr || *text < '0' || *text > '9') {
            return false;
        }
        errno = 0;
        char* end = nullptr;
        unsigned long long const parsed = std::strtoull(text, &end, 10);
        if (errno != 0 || *end != '\0' || parsed > static_cast<unsigned long long>(std::numeric_limits<T>::max())) {
            return false;
        }
        value = static_cast<T>(parsed);
        return true;
    }

    int Parse(int argc, const char** argv)
    {
        if (argc < 16 || argc > 21) {
            std::cerr << HELPER << std::endl;
            return 0;
        }
        uint32_t* fields[] = {&batch, &cin,     &hi,      &wi,        &cout,      &ho,     &wo,     &kh,
                              &kw,    &strideH, &strideW, &dilationH, &dilationW, &padTop, &padLeft};
        for (size_t i = 0; i < sizeof(fields) / sizeof(fields[0]); ++i) {
            if (!ParseUnsigned(argv[i + 1], *fields[i])) {
                std::cerr << "Invalid integer argument " << (i + 1) << std::endl;
                return 0;
            }
        }
        if (argc > 16) {
            dtype = argv[16];
        }
        bool valid = dtype == "float16" || dtype == "half" || dtype == "bfloat16";
        if (argc > 17) {
            valid &= ParseUnsigned(argv[17], splitk);
        }
        if (argc > 18) {
            valid &= ParseUnsigned(argv[18], deviceId);
        }
        if (argc > 19) {
            valid &= ParseUnsigned(argv[19], warmup);
        }
        if (argc > 20) {
            valid &= ParseUnsigned(argv[20], iterations);
        }
        if (!valid || iterations == 0) {
            std::cerr << "Invalid dtype or optional argument.\n" << HELPER << std::endl;
            return 0;
        }
        return 1;
    }
};

struct StaticTiling {
    // Change these compile-time parameters and rebuild to try a different tile.
    static constexpr Conv::Conv2dWgradComputeMode MODE = Conv::Conv2dWgradComputeMode::WholeWindow;
    static constexpr bool IDENTITY = MODE == Conv::Conv2dWgradComputeMode::Identity1x1;
    using DyL1Tile = std::conditional_t<IDENTITY, Conv2dWgradDyL1Shape<128, 432>, Conv2dWgradDyL1Shape<64, 432>>;
    using XL1Tile = std::conditional_t<IDENTITY, Conv2dWgradXL1Shape<2, 216, 128>, Conv2dWgradXL1Shape<2, 216, 48>>;
    using L0Tile = std::conditional_t<IDENTITY, Conv2dWgradL0Shape<128, 128, 128>, Conv2dWgradL0Shape<64, 144, 64>>;
    static constexpr uint32_t L0B_STAGES = IDENTITY ? 2 : 3;
};

template <class Element>
static int Run(Options const& options)
{
    Conv2dWgradParams problem(
        options.batch, options.cin, options.cout, options.hi, options.wi, options.ho, options.wo, options.kh,
        options.kw, options.strideH, options.strideW, options.dilationH, options.dilationW, options.padTop,
        options.padTop, options.padLeft, options.padLeft);

    using DispatchPolicy = Conv::Conv2dWgradPingpong<
        Arch::Ascend950, StaticTiling::MODE, 2, 2, 2, StaticTiling::L0B_STAGES, 1, false, false>;
    using TileCopy = Conv::Tile::WgradTileCopyTla<Arch::Ascend950, Element>;
    using TileMmad = Gemm::Tile::TileMmadTla<Arch::Ascend950, Element, layout::nZ>;
    using BlockWgrad = Conv::Block::BlockConv2dWgradTla<
        DispatchPolicy, StaticTiling::DyL1Tile, StaticTiling::XL1Tile, StaticTiling::L0Tile, Element, Element, TileCopy,
        TileMmad>;
    using Kernel = Conv::Kernel::BasicConv2dWgradTla<BlockWgrad, Conv::Block::Wgrad2dBlockScheduler>;
    using Device = Conv::Device::DeviceConv<Kernel>;

    // Validate the fixed kernel before allocating device memory.  The problem-only
    // overload needs no device pointer.
    typename Kernel::Arguments arguments{};
    arguments.problem = problem;
    arguments.splitkFactor = options.splitk;
    if (!Kernel::CanImplement(problem, options.splitk)) {
        std::cerr << "This static configuration cannot implement the requested problem." << std::endl;
        return 2;
    }
    size_t const workspaceBytes = Device::GetWorkspaceSize(arguments);
    wgrad_host::DeviceScope scope(options.deviceId);
    scope.Initialize();
    auto stream = scope.Stream();
    uint32_t const cores = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    if (cores == 0) {
        std::cerr << "No AIC cores available." << std::endl;
        return 2;
    }
    size_t const lenDy = size_t(problem.batch) * problem.cout * problem.ho * problem.wo;
    size_t const lenX = size_t(problem.batch) * problem.cin * problem.hi * problem.wi;
    size_t const lenDw = size_t(problem.cout) * problem.cin * problem.kh * problem.kw;

    std::vector<float> reference(lenDw), actual(lenDw);
    std::vector<uint16_t> dyBits(lenDy), xBits(lenX), dwBits(lenDw);
    if (!wgrad_host::ReadTensor("./data/dy.bin", dyBits) || !wgrad_host::ReadTensor("./data/x.bin", xBits) ||
        !wgrad_host::ReadTensor("./data/golden.bin", reference)) {
        return 2;
    }
    auto deviceDy = static_cast<uint8_t*>(scope.Alloc(lenDy * sizeof(Element)));
    auto deviceX = static_cast<uint8_t*>(scope.Alloc(lenX * sizeof(Element)));
    arguments.ptrDy = deviceDy;
    arguments.ptrX = deviceX;
    // The reduction buffer is the kernel workspace, so it is exactly the size the
    // kernel reports.
    auto deviceAccum = static_cast<uint8_t*>(scope.Alloc(workspaceBytes));
    arguments.ptrDw = static_cast<uint8_t*>(scope.Alloc(lenDw * sizeof(Element)));
    ACL_CHECK(aclrtMemcpy(
        deviceDy, lenDy * sizeof(Element), dyBits.data(), lenDy * sizeof(Element), ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(
        aclrtMemcpy(deviceX, lenX * sizeof(Element), xBits.data(), lenX * sizeof(Element), ACL_MEMCPY_HOST_TO_DEVICE));
    Device op;
    if (op.Initialize(arguments, deviceAccum, stream) != Status::kSuccess) {
        std::cerr << "Workspace does not satisfy the kernel contract." << std::endl;
        return 2;
    }
    for (uint32_t i = 0; i < options.warmup; ++i) {
        op(stream, cores);
    }
    ACL_CHECK(aclrtSynchronizeStream(stream));
    auto const start = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < options.iterations; ++i) {
        op(stream, cores);
    }
    ACL_CHECK(aclrtSynchronizeStream(stream));
    auto const end = std::chrono::steady_clock::now();
    double const averageUs = std::chrono::duration<double, std::micro>(end - start).count() / options.iterations;
    // Host submission and stream completion, including the device output cast.
    std::cout << "CATLASS average time: " << averageUs << " us" << std::endl;
    ACL_CHECK(aclrtMemcpy(
        dwBits.data(), lenDw * sizeof(Element), arguments.ptrDw, lenDw * sizeof(Element), ACL_MEMCPY_DEVICE_TO_HOST));
    for (size_t i = 0; i < lenDw; ++i) {
        actual[i] = wgrad_host::NumericFloat<Element>(dwBits[i]);
    }
    if (!wgrad_host::WriteTensor("./data/dw.bin", dwBits)) {
        return 2;
    }
    uint64_t const reduction = uint64_t(problem.batch) * problem.ho * problem.wo;
    uint32_t const compareCount = static_cast<uint32_t>(std::min(reduction, uint64_t(UINT32_MAX)));
    auto const errors = wgrad_host::IsBf16<Element>() ? golden::CompareDataBfloat16(actual, reference, compareCount) :
                                                        golden::CompareData(actual, reference, compareCount);
    std::cout << (errors.empty() ? "Compare success." : "Compare failed.") << " errors=" << errors.size()
              << " output_elements=" << lenDw << std::endl;
    return errors.empty() ? 0 : 3;
}

int main(int argc, const char** argv)
{
    Options options;
    if (!options.Parse(argc, argv)) {
        return 1;
    }
    if (options.dtype == "bfloat16") {
        return Run<bfloat16_t>(options);
    }
    return Run<half>(options);
}
