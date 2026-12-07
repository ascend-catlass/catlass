/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPTEST_COMMON_CONV_DGRAD_H
#define OPTEST_COMMON_CONV_DGRAD_H

#include <limits>
#include <torch/torch.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include "catlass_kernel_prebuilt.h"
#include "torch_utils.h"

namespace CatlassKernelWrapper {
template <size_t Dimension, void (*Launch)(uint32_t, aclrtStream, const CatlassKernel::ConvDgradParams&)>
struct ConvDgradOp {
    static at::Tensor Run(
        const at::Tensor& gradOutput, const at::Tensor& weights, const std::vector<int64_t>& inputSize,
        const std::vector<int64_t>& stride, const std::vector<int64_t>& padding, const std::vector<int64_t>& dilation,
        int64_t groups)
    {
        TORCH_CHECK(
            gradOutput.device().type() == c10::DeviceType::PrivateUse1 && gradOutput.device() == weights.device(),
            "dgrad inputs must be on the same NPU");
        const c10_npu::NPUGuard deviceGuard(gradOutput.device());
        TORCH_CHECK(gradOutput.is_contiguous() && weights.is_contiguous(), "dgrad inputs must be contiguous ND");
        const auto isBaseFormat = [](const at::Tensor& tensor) {
            const auto format = at_npu::native::get_npu_format(tensor);
            return format == ACL_FORMAT_ND || format == ACL_FORMAT_NCHW || format == ACL_FORMAT_NCDHW;
        };
        TORCH_CHECK(isBaseFormat(gradOutput) && isBaseFormat(weights), "dgrad inputs require unblocked ND storage");
        const auto dtype = gradOutput.scalar_type();
        TORCH_CHECK(
            dtype == weights.scalar_type() && (dtype == at::kHalf || dtype == at::kBFloat16),
            "dgrad supports matching FP16 or BF16 inputs");
        TORCH_CHECK(
            gradOutput.dim() == Dimension + 2 && weights.dim() == Dimension + 2 && inputSize.size() == Dimension + 2,
            "dgrad tensor ranks do not match spatial dimension");
        TORCH_CHECK(
            stride.size() == Dimension && dilation.size() == Dimension && padding.size() == 2 * Dimension,
            "dgrad expects stride/dilation per axis and before/after padding pairs in spatial order");
        TORCH_CHECK(groups > 0, "dgrad groups must be positive");
        int64_t inputElements = 1;
        for (const auto extent : inputSize) {
            TORCH_CHECK(
                extent > 0 && inputElements <= std::numeric_limits<int64_t>::max() / extent,
                "dgrad input shape is empty or overflows");
            inputElements *= extent;
        }
        TORCH_CHECK(
            inputElements <= std::numeric_limits<int64_t>::max() / gradOutput.element_size(),
            "dgrad input byte count overflows");
        TORCH_CHECK(
            inputSize[0] == gradOutput.size(0) && weights.size(0) == gradOutput.size(1) && inputSize[1] % groups == 0 &&
                gradOutput.size(1) % groups == 0 && weights.size(1) == inputSize[1] / groups,
            "dgrad batch or grouped channels do not match");
        for (size_t axis = 0; axis < Dimension; ++axis) {
            const auto kernel = weights.size(axis + 2);
            const auto before = padding[2 * axis], after = padding[2 * axis + 1];
            TORCH_CHECK(
                kernel > 0 && stride[axis] > 0 && dilation[axis] > 0 && before >= 0 && after >= 0,
                "dgrad requires positive kernel/stride/dilation and nonnegative padding");
            const auto limit = std::numeric_limits<int64_t>::max();
            TORCH_CHECK(
                kernel - 1 <= (limit - 1) / dilation[axis] && before <= limit - inputSize[axis + 2] &&
                    after <= limit - inputSize[axis + 2] - before,
                "dgrad geometry overflows");
            const auto available = inputSize[axis + 2] + before + after - dilation[axis] * (kernel - 1) - 1;
            TORCH_CHECK(
                available >= 0 && available / stride[axis] + 1 == gradOutput.size(axis + 2),
                "dgrad grad_output shape does not match convolution geometry");
        }
        TORCH_CHECK(Launch != nullptr, "dgrad prebuilt kernel is unavailable for this architecture");
        CatlassKernel::ConvDgradParams params{};
        params.dataType = TorchDtypeToAclDtype(dtype);
        params.inputShape = inputSize;
        params.gradOutputShape = gradOutput.sizes().vec();
        params.weightShape = weights.sizes().vec();
        params.stride = stride;
        params.padding = padding;
        params.dilation = dilation;
        params.groups = groups;
        params.inputAddr = {static_cast<uint8_t*>(gradOutput.data_ptr()), static_cast<uint8_t*>(weights.data_ptr())};
        auto output = GetOutputTensor(inputSize, dtype);
        params.outputAddr = {static_cast<uint8_t*>(output.data_ptr())};
        // Flush queued Torch producers and allocate workspace on this same current stream.
        // The caching allocator can then recycle it asynchronously in stream order.
        Launch(0, c10_npu::getCurrentNPUStream().stream(), params);
        return output;
    }
};
} // namespace CatlassKernelWrapper
#endif
