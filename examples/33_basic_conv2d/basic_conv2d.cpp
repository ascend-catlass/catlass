/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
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

#include <iostream>
#include <cerrno>
#include <cstdlib>
#include "catlass/conv/kernel/basic_conv2d.hpp"

#include "catlass/arch/arch.hpp"
#include "catlass/catlass.hpp"
#include "catlass/conv/block/block_conv.hpp"
#include "catlass/conv/block/block_swizzle.hpp"
#include "catlass/conv/device/device_conv.hpp"
#include "catlass/conv/dispatch_policy.hpp"
#include "catlass/conv_coord.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/status.hpp"

#include "golden.hpp"
#include "helper.hpp"

using namespace Catlass;

struct Options {
    const std::string HELPER =
        "33_basic_conv2d batch, hi, wi, cin, cout, kh, kw, padLeft, padRight, padTop, "
        "padBottom, strideH, strideW, dilationH, dilationW [device_id]";

    uint32_t dataSizes[5] = {2, 33, 43, 112, 80}; // {batch, hi, wi, cin, cout}
    uint8_t filterSizes[2] = {3, 3};              // {kh, kw}
    uint8_t pads[4] = {2, 2, 2, 2};               // {padLeft, padRight, padTop, padBottom}
    uint8_t strides[2] = {2, 2};                  // {strideH, strideW}
    uint8_t dilations[2] = {1, 1};                // {dilationH, dilationW}
    int32_t deviceId{0};

    Catlass::Conv2dParams problemParams{};

    Options() = default;

    int Parse(int argc, const char** argv)
    {
        enum class ArgsIndex
        {
            BATCH_INDEX = 1,
            HI_INDEX,
            WI_INDEX,
            CIN_INDEX,
            COUT_INDEX,
            KH_INDEX,
            KW_INDEX,
            PADLEFT_INDEX,
            PADRIGHT_INDEX,
            PADTOP_INDEX,
            PADBOTTOM_INDEX,
            STRIDEH_INDEX,
            STRIDEW_INDEX,
            DILATIONH_INDEX,
            DILATIONW_INDEX,
            DEVICE_ID_INDEX,
            ARGS_MAX
        };

        if (argc > static_cast<uint32_t>(ArgsIndex::ARGS_MAX) ||
            argc <= static_cast<uint32_t>(ArgsIndex::DILATIONW_INDEX)) {
            std::cerr << HELPER << std::endl;
            return -1;
        }

        // Parse once before narrowing or deriving output dimensions.
        int index = static_cast<int>(ArgsIndex::BATCH_INDEX);
        auto parseValues = [&](auto& values, const char* name, long long minimum, long long maximum) {
            for (auto& item : values) {
                const char* arg = argv[index++];
                char* end = nullptr;
                errno = 0;
                const long long value = std::strtoll(arg, &end, 10);
                if (errno != 0 || end == arg || *end != '\0' || value < minimum || value > maximum) {
                    std::cerr << "Invalid " << name << " at argument " << index - 1 << ": expected [" << minimum << ", "
                              << maximum << "]" << std::endl;
                    return false;
                }
                item = value;
            }
            return true;
        };
        if (!parseValues(dataSizes, "dimension", 1, UINT32_MAX) ||
            !parseValues(filterSizes, "filter size", 1, UINT8_MAX) || !parseValues(pads, "padding", 0, UINT8_MAX) ||
            !parseValues(strides, "stride", 1, UINT8_MAX) || !parseValues(dilations, "dilation", 1, UINT8_MAX)) {
            return -1;
        }

        if (static_cast<uint64_t>(dataSizes[1]) + pads[2] + pads[3] <=
                uint64_t(dilations[0]) * (filterSizes[0] - 1) + 1 ||
            static_cast<uint64_t>(dataSizes[2]) + pads[0] + pads[1] <=
                uint64_t(dilations[1]) * (filterSizes[1] - 1) + 1) {
            std::cerr << "Dilated filter does not fit the padded input." << std::endl;
            return -1;
        }

        problemParams = Catlass::Conv2dParams::MakeConv2dParams(dataSizes, filterSizes, pads, strides, dilations);

        if (argc == static_cast<uint32_t>(ArgsIndex::ARGS_MAX)) {
            deviceId = std::atoi(argv[static_cast<uint32_t>(ArgsIndex::DEVICE_ID_INDEX)]);
        }
        return 0;
    }
};

template <typename T>
void NC1HWC0_to_NCHW(std::vector<T>& in, std::vector<T>& out, uint32_t N, uint32_t C, uint32_t HW, uint32_t C0)
{
    auto C1 = (C + C0 - 1) / C0;
    for (auto n = 0; n < N; n++) {
        for (auto c = 0; c < C; c++) {
            auto c1 = c / C0;
            auto c0 = c % C0;
            for (auto hw = 0; hw < HW; hw++) {
                out[n * C * HW + c * HW + hw] = in[n * C1 * HW * C0 + c1 * HW * C0 + hw * C0 + c0];
            }
        }
    }
}

static bool Run(Options const& options)
{
    aclrtStream stream{nullptr};

    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(options.deviceId));
    ACL_CHECK(aclrtCreateStream(&stream));

    const auto releaseAclEarly = [&]() {
        ACL_CHECK(aclrtDestroyStream(stream));
        ACL_CHECK(aclrtResetDevice(options.deviceId));
        ACL_CHECK(aclFinalize());
    };

    uint32_t c0 = options.problemParams.C0;
    uint32_t batch = options.problemParams.batch();
    uint32_t hi = options.problemParams.hi();
    uint32_t wi = options.problemParams.wi();
    uint32_t cin1 = options.problemParams.cin1();
    uint32_t ho = options.problemParams.ho();
    uint32_t wo = options.problemParams.wo();
    uint32_t cout1 = options.problemParams.cout1();
    uint32_t cout = options.problemParams.cout();
    uint32_t coutRound = options.problemParams.coutRound();
    uint32_t kh = options.problemParams.kh();
    uint32_t kw = options.problemParams.kw();

    size_t lenFmap = static_cast<size_t>(batch) * cin1 * hi * wi * c0;
    size_t lenFilter = static_cast<size_t>(cin1) * kh * kw * cout * c0;
    size_t lenOutput = static_cast<size_t>(batch) * ho * wo * coutRound;

    size_t sizeFmap = lenFmap * sizeof(fp16_t);
    size_t sizeFilter = lenFilter * sizeof(fp16_t);
    size_t sizeOutput = lenOutput * sizeof(fp16_t);

    using LayoutFmap = layout::NC1HWC0;
    using LayoutFilter = layout::CI1KHKWCOCI0;
    using LayoutOutput = layout::NC1HWC0;
    LayoutFmap layoutFmap{batch, cin1, hi, wi, c0};
    LayoutFilter layoutFilter{cin1, kh, kw, cout, c0};
    LayoutOutput layoutOutput{batch, cout1, ho, wo, c0};

    std::vector<fp16_t> hostFmap(lenFmap);
    std::vector<fp16_t> hostFilter(lenFilter);
    golden::FillRandomData<fp16_t>(hostFmap, -5.0f, 5.0f);
    golden::FillRandomData<fp16_t>(hostFilter, -5.0f, 5.0f);

    uint8_t* deviceFmap{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceFmap), sizeFmap, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(deviceFmap, sizeFmap, hostFmap.data(), sizeFmap, ACL_MEMCPY_HOST_TO_DEVICE));

    uint8_t* deviceFilter{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceFilter), sizeFilter, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(deviceFilter, sizeFilter, hostFilter.data(), sizeFilter, ACL_MEMCPY_HOST_TO_DEVICE));

    uint8_t* deviceOutput{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceOutput), sizeOutput, ACL_MEM_MALLOC_HUGE_FIRST));
    // The kernel skips tiles entirely in the padding region. Their output must be zero.
    if (options.pads[0] || options.pads[1] || options.pads[2] || options.pads[3]) {
        ACL_CHECK(aclrtMemset(deviceOutput, sizeOutput, 0, sizeOutput));
    }

    // Get the number of cube cores of the current hardware
    auto aicCoreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();

    using ArchTag = Arch::AtlasA2;
    constexpr uint32_t L1A_STAGES = 2;
    constexpr uint32_t L1B_STAGES = 2;
    constexpr uint32_t L0A_STAGES = 2;
    constexpr uint32_t L0B_STAGES = 2;
    constexpr uint32_t L0C_STAGES = 1;
    constexpr bool ENABLE_UNIT_FLAG = false;
    using DispatchPolicy =
        Conv::ConvAtlasA2Pingpong<L1A_STAGES, L1B_STAGES, L0A_STAGES, L0B_STAGES, L0C_STAGES, ENABLE_UNIT_FLAG>;
    using FmapL1TileShape = Catlass::Conv2dFmapL1Shape<8, 12, 8>;  // (hoBlock, woBlock, cin1BlockSmall)
    using FilterL1TileShape = Catlass::Conv2dFilterL1Shape<96, 8>; // (coutBlock, cin1BlockBig)
    using L0TileShape = Catlass::Conv2dL0Shape<16, 96, 16>;        // (mL0, nL0, kL0)

    using FmapType = Gemm::GemmType<half, LayoutFmap>;
    using FilterType = Gemm::GemmType<half, LayoutFilter>;
    using OutputType = Gemm::GemmType<half, LayoutOutput>;

    using BlockConv2d = Conv::Block::BlockConv2d<
        DispatchPolicy, FmapL1TileShape, FilterL1TileShape, L0TileShape, FmapType, FilterType, OutputType>;
    using BlockEpilogue = void;

    // Swizzle offset is 3 and direction is 0.
    using BlockScheduler = typename Conv::Block::Conv2dIdentityBlockSwizzle<3, 0>;

    // kernel level
    using Conv2dKernel = Conv::Kernel::BasicConv2d<BlockConv2d, BlockEpilogue, BlockScheduler>;

    using Conv2dAdapter = Conv::Device::DeviceConv<Conv2dKernel>;
    Conv2dKernel::Arguments arguments{options.problemParams, deviceFmap, deviceFilter, deviceOutput};
    Conv2dAdapter conv2d_op;
    if (conv2d_op.CanImplement(arguments) == Status::kInvalid) {
        std::cerr << "[ERROR]Conv2d op cannot be implemented: strideH/W or dilationH/W  should not be zero, or "
                     "L1TileShape/L0TileShape exceeds the L1/L0 space!"
                  << std::endl;

        ACL_CHECK(aclrtFree(deviceFmap));
        ACL_CHECK(aclrtFree(deviceFilter));
        ACL_CHECK(aclrtFree(deviceOutput));
        releaseAclEarly();
        return false;
    }
    size_t sizeWorkspace = conv2d_op.GetWorkspaceSize(arguments);
    uint8_t* deviceWorkspace = nullptr;
    if (sizeWorkspace > 0) {
        ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceWorkspace), sizeWorkspace, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    conv2d_op.Initialize(arguments, deviceWorkspace);
    conv2d_op(stream, aicCoreNum);
    ACL_CHECK(aclrtSynchronizeStream(stream));
    if (sizeWorkspace > 0) {
        ACL_CHECK(aclrtFree(deviceWorkspace));
    }

    std::vector<fp16_t> hostOutput(lenOutput);
    ACL_CHECK(aclrtMemcpy(hostOutput.data(), sizeOutput, deviceOutput, sizeOutput, ACL_MEMCPY_DEVICE_TO_HOST));

    std::vector<float> hostGolden(lenOutput);
    golden::ComputeConv2d(
        options.problemParams, hostFmap, layoutFmap, hostFilter, layoutFilter, hostGolden, layoutOutput);

    std::vector<fp16_t> hostOutputCut(batch * ho * wo * cout);
    std::vector<float> hostGoldenCut(batch * ho * wo * cout);
    NC1HWC0_to_NCHW(hostOutput, hostOutputCut, batch, cout, ho * wo, c0);
    NC1HWC0_to_NCHW(hostGolden, hostGoldenCut, batch, cout, ho * wo, c0);

    std::vector<uint64_t> errorIndices = golden::CompareData(hostOutputCut, hostGoldenCut, cin1 * kh * kw * c0);
    if (errorIndices.empty()) {
        std::cout << "Compare success." << std::endl;
    } else {
        std::cerr << "Compare failed. Error count: " << errorIndices.size() << std::endl;
    }

    ACL_CHECK(aclrtFree(deviceFmap));
    ACL_CHECK(aclrtFree(deviceFilter));
    ACL_CHECK(aclrtFree(deviceOutput));

    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(options.deviceId));
    ACL_CHECK(aclFinalize());
    return errorIndices.empty();
}

int main(int argc, const char** argv)
{
    Options options;
    if (options.Parse(argc, argv) != 0) {
        return -1;
    }
    return Run(options) ? 0 : -1;
}
