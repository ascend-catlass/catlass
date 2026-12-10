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

#ifndef OPTEST_ASCEND950_CONV3D_H
#define OPTEST_ASCEND950_CONV3D_H

#include <limits>
#include <torch/torch.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <tiling/platform/platform_ascendc.h>
#include "catlass/conv_coord.hpp"
#include "catlass_kernel_prebuilt.h"
#include "common/run_npu_func.h"
#include "torch_utils.h"

namespace CatlassKernelWrapper {
struct Ascend950Conv3dOp {
    static at::Tensor Run(
        const at::Tensor& fmap, const at::Tensor& weight, const at::Tensor& bias, const std::vector<int64_t>& stride,
        const std::vector<int64_t>& padding, const std::vector<int64_t>& dilation)
    {
        TORCH_CHECK(fmap.device().type() == c10::DeviceType::PrivateUse1, "fmap must be on NPU");
        TORCH_CHECK(
            fmap.device() == weight.device() && fmap.device() == bias.device(), "all tensors must be on the same NPU");
        TORCH_CHECK(
            fmap.is_contiguous() && weight.is_contiguous() && bias.is_contiguous(),
            "Conv3D requires contiguous tensors");
        for (const auto* tensor : {&fmap, &weight, &bias}) {
            const auto format = at_npu::native::get_npu_format(*tensor);
            TORCH_CHECK(
                format == ACL_FORMAT_ND || format == ACL_FORMAT_NCDHW, "Conv3D requires unblocked ND/NCDHW storage");
        }
        TORCH_CHECK(
            fmap.dim() == 5 && weight.dim() == 5 && bias.dim() == 1, "expected NCDHW fmap, OIDHW weight and 1-D bias");
        TORCH_CHECK(
            fmap.scalar_type() == at::kHalf || fmap.scalar_type() == at::kBFloat16,
            "Conv3D supports float16 and bfloat16 only");
        TORCH_CHECK(weight.scalar_type() == fmap.scalar_type(), "fmap and weight dtype must match");
        const auto biasType = fmap.scalar_type() == at::kHalf ? at::kHalf : at::kFloat;
        TORCH_CHECK(bias.scalar_type() == biasType, "bias must be float16 for fp16, float32 for bf16");
        TORCH_CHECK(
            weight.size(1) == fmap.size(1) && bias.size(0) == weight.size(0), "input channels or bias length mismatch");
        TORCH_CHECK(
            stride.size() == 3 && padding.size() == 3 && dilation.size() == 3,
            "stride, padding and dilation must contain D/H/W values");
        for (const auto* tensor : {&fmap, &weight}) {
            for (int64_t dim : tensor->sizes()) {
                TORCH_CHECK(dim > 0 && dim <= INT32_MAX, "dimensions must be positive and fit int32");
            }
        }
        using Load3dLimits = Catlass::Conv3dLoad3dLimits;
        constexpr int64_t C0 = Catlass::Conv3dNcdhwParams::N0;
        const int64_t alignedCin = (fmap.size(1) + C0 - 1) / C0 * C0;
        TORCH_CHECK(
            fmap.size(3) <= Load3dLimits::MAX_L1_SPATIAL && fmap.size(4) <= Load3dLimits::MAX_L1_SPATIAL &&
                alignedCin <= Load3dLimits::MAX_L1_CHANNELS,
            "input exceeds Load3D field width");
        TORCH_CHECK(
            weight.size(3) <= Load3dLimits::MAX_FILTER_HW && weight.size(4) <= Load3dLimits::MAX_FILTER_HW &&
                weight.size(3) * weight.size(4) * C0 <= Load3dLimits::MAX_K_PER_PLANE,
            "filter exceeds Load3D limits");
        std::vector<int64_t> outputShape{fmap.size(0), weight.size(0)};
        for (int i = 0; i < 3; ++i) {
            TORCH_CHECK(
                stride[i] > 0 && stride[i] <= INT32_MAX && dilation[i] > 0 && dilation[i] <= INT32_MAX &&
                    padding[i] >= 0 && padding[i] <= INT32_MAX,
                "invalid stride, dilation or padding");
            if (i > 0)
                TORCH_CHECK(
                    stride[i] <= Load3dLimits::MAX_STRIDE_HW && dilation[i] <= Load3dLimits::MAX_DILATION_HW &&
                        padding[i] <= Load3dLimits::MAX_PADDING_HW,
                    "attributes exceed Load3D limits");
            const int64_t padded = fmap.size(i + 2) + 2 * padding[i];
            const int64_t effective = dilation[i] * (weight.size(i + 2) - 1) + 1;
            TORCH_CHECK(padded <= INT32_MAX && effective <= padded, "invalid effective kernel or padded size");
            outputShape.push_back((padded - effective) / stride[i] + 1);
        }
        // 在分配输出前校验 32 位归约和空间索引。
        int64_t reduction = alignedCin;
        int64_t spatial = 1;
        for (int i = 2; i < 5; ++i) {
            TORCH_CHECK(reduction <= INT32_MAX / weight.size(i), "reduction exceeds int32");
            reduction *= weight.size(i);
            TORCH_CHECK(spatial <= INT32_MAX / outputShape[i], "output spatial size exceeds int32");
            spatial *= outputShape[i];
        }
        c10_npu::NPUGuard guard(fmap.device());
        auto output = at_npu::native::empty_with_format(outputShape, fmap.options(), ACL_FORMAT_ND);
        CatlassKernel::ConvParams params;
        params.inputDataType = TorchDtypeToAclDtype(fmap.scalar_type());
        params.outputDataType = params.inputDataType;
        params.biasDataType = TorchDtypeToAclDtype(bias.scalar_type());
        params.fmapRelated.assign(fmap.sizes().begin(), fmap.sizes().end());
        params.filterRelated.assign(weight.sizes().begin(), weight.sizes().end());
        params.strideList.assign(stride.begin(), stride.end());
        params.padList.assign(padding.begin(), padding.end());
        params.dilationList.assign(dilation.begin(), dilation.end());
        // data_ptr 包含 storage offset，支持连续切片而不错误指向存储起点。
        params.inputAddr = {
            static_cast<uint8_t*>(fmap.data_ptr()), static_cast<uint8_t*>(weight.data_ptr()),
            static_cast<uint8_t*>(bias.data_ptr())};
        params.outputAddr = {static_cast<uint8_t*>(output.data_ptr())};
        TORCH_CHECK(CatlassKernel::Ascend950Conv3d != nullptr, "Conv3D kernel is unavailable on this architecture");
        // 提交 TorchNPU 队列中的前序任务，再向同一条 ACL stream 直接提交内核。
        auto stream = c10_npu::getCurrentNPUStream().stream();
        auto cores = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
        CatlassKernel::Ascend950Conv3d(cores, stream, params);
        return output;
    }
};
} // namespace CatlassKernelWrapper
#endif
