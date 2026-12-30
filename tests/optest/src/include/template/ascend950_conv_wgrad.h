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
#ifndef OPTEST_ASCEND950_CONV_WGRAD_H
#define OPTEST_ASCEND950_CONV_WGRAD_H

#include <climits>
#include <torch/torch.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <tiling/platform/platform_ascendc.h>
#include "catlass/conv_coord.hpp"
#include "catlass_kernel_prebuilt.h"
#include "common/run_npu_func.h"
#include "torch_utils.h"

namespace CatlassKernelWrapper {
template <int Rank>
struct Ascend950ConvWgradOp {
    static at::Tensor Run(
        const at::Tensor& gradOutput, const at::Tensor& input, const std::vector<int64_t>& kernelSize,
        const std::vector<int64_t>& stride, const std::vector<int64_t>& padding, const std::vector<int64_t>& dilation,
        int64_t splitk, bool identity, bool enable_high_prec, const c10::ScalarType& outDType)
    {
        TORCH_CHECK(input.device().type() == c10::DeviceType::PrivateUse1, "input must be on NPU");
        TORCH_CHECK(gradOutput.device() == input.device(), "input and gradOutput must be on the same NPU");
        TORCH_CHECK(input.dim() == Rank + 2 && gradOutput.dim() == Rank + 2, "invalid Wgrad tensor rank");
        TORCH_CHECK(
            input.scalar_type() == at::kHalf || input.scalar_type() == at::kBFloat16,
            "Wgrad supports float16 and bfloat16 only");
        TORCH_CHECK(gradOutput.scalar_type() == input.scalar_type(), "input and gradOutput dtype must match");
        TORCH_CHECK(
            outDType == at::kFloat || outDType == input.scalar_type(),
            "Wgrad outDType must be float32 or the operand dtype");
        TORCH_CHECK(input.is_contiguous() && gradOutput.is_contiguous(), "Wgrad requires contiguous tensors");
        for (const auto* tensor : {&input, &gradOutput}) {
            auto format = at_npu::native::get_npu_format(*tensor);
            TORCH_CHECK(
                format == ACL_FORMAT_ND || format == (Rank == 2 ? ACL_FORMAT_NCHW : ACL_FORMAT_NCDHW),
                "Wgrad requires native unblocked storage");
            for (auto length : tensor->sizes()) {
                TORCH_CHECK(length > 0 && length <= INT32_MAX, "Wgrad dimensions must be positive int32");
            }
        }
        TORCH_CHECK(input.size(0) == gradOutput.size(0), "batch sizes must match");
        TORCH_CHECK(
            kernelSize.size() == Rank && stride.size() == Rank && padding.size() == Rank && dilation.size() == Rank,
            "spatial attributes must match the convolution rank");
        TORCH_CHECK(splitk > 0 && splitk <= UINT32_MAX, "splitk must be positive uint32");
        TORCH_CHECK(Rank == 2 || !identity, "3D Wgrad only supports the whole-window path");
        // The Load3D window descriptor packs H/W strides into six bits, so a larger
        // stride would be truncated by the device. Depth is walked in software and
        // stays unrestricted.
        constexpr int64_t kMaxLoad3dHwStride = Catlass::WGRAD_LOAD3D_MAX_STRIDE_HW;
        if constexpr (Rank == 2) {
            TORCH_CHECK(
                stride[0] <= kMaxLoad3dHwStride && stride[1] <= kMaxLoad3dHwStride, "Wgrad H/W stride must be at most ",
                kMaxLoad3dHwStride);
        } else {
            TORCH_CHECK(
                stride[1] <= kMaxLoad3dHwStride && stride[2] <= kMaxLoad3dHwStride, "Wgrad H/W stride must be at most ",
                kMaxLoad3dHwStride);
        }
        std::vector<int64_t> shape{gradOutput.size(1), input.size(1)};
        for (int axis = 0; axis < Rank; ++axis) {
            TORCH_CHECK(
                kernelSize[axis] > 0 && kernelSize[axis] <= INT32_MAX && stride[axis] > 0 &&
                    stride[axis] <= INT32_MAX && dilation[axis] > 0 && dilation[axis] <= INT32_MAX &&
                    padding[axis] >= 0 && padding[axis] <= INT32_MAX,
                "invalid Wgrad convolution attributes");
            int64_t effective = dilation[axis] * (kernelSize[axis] - 1) + 1;
            int64_t padded = input.size(axis + 2) + 2 * padding[axis];
            TORCH_CHECK(
                effective <= padded && (padded - effective) / stride[axis] + 1 == gradOutput.size(axis + 2),
                "gradOutput geometry does not match convolution attributes");
            shape.push_back(kernelSize[axis]);
        }
        c10_npu::NPUGuard guard(input.device());
        if (identity) {
            for (int axis = 0; axis < Rank; ++axis) {
                TORCH_CHECK(
                    kernelSize[axis] == 1 && stride[axis] == 1 && dilation[axis] == 1 && padding[axis] == 0,
                    "Identity Wgrad requires a dense 1x1 convolution");
            }
        }
        auto output = at_npu::native::empty_with_format(shape, input.options().dtype(outDType), ACL_FORMAT_ND);
        uint32_t const partials = enable_high_prec ? Catlass::WgradPartialCount(
                                                         gradOutput.numel() / gradOutput.size(1), output.numel(),
                                                         static_cast<uint32_t>(splitk)) :
                                                     1u;
        auto accumulator = at_npu::native::empty_with_format(
            {partials, output.numel()}, input.options().dtype(at::kFloat), ACL_FORMAT_ND);
        CatlassKernel::ConvWgradParams params;
        params.tparams.inputDataType = TorchDtypeToAclDtype(input.scalar_type());
        params.tparams.outputDataType = TorchDtypeToAclDtype(outDType);
        params.tparams.identity = identity;
        params.tparams.enableHighPrec = enable_high_prec;
        params.inputShape.assign(input.sizes().begin(), input.sizes().end());
        params.gradOutputShape.assign(gradOutput.sizes().begin(), gradOutput.sizes().end());
        params.kernelSize.assign(kernelSize.begin(), kernelSize.end());
        params.stride.assign(stride.begin(), stride.end());
        params.padding.assign(padding.begin(), padding.end());
        params.dilation.assign(dilation.begin(), dilation.end());
        params.splitk = static_cast<uint32_t>(splitk);
        params.inputAddr = {static_cast<uint8_t*>(gradOutput.data_ptr()), static_cast<uint8_t*>(input.data_ptr())};
        params.outputAddr = {static_cast<uint8_t*>(output.data_ptr())};
        params.accumulator = static_cast<uint8_t*>(accumulator.data_ptr());
        // The kernel treats this buffer as its split-K workspace; keep its byte
        // size so a mismatch with GetWorkspaceSize() is reported, not under-run.
        params.accumulatorBytes = static_cast<size_t>(accumulator.nbytes());
        auto stream = c10_npu::getCurrentNPUStream().stream(false);
        auto cores = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
        if constexpr (Rank == 2) {
            TORCH_CHECK(CatlassKernel::Ascend950Conv2dWgrad != nullptr, "2D Wgrad kernel is unavailable");
            TORCH_CHECK(CatlassKernel::CanImplementAscend950Conv2dWgrad != nullptr, "2D Wgrad query is unavailable");
        } else {
            TORCH_CHECK(CatlassKernel::Ascend950Conv3dWgrad != nullptr, "3D Wgrad kernel is unavailable");
            TORCH_CHECK(CatlassKernel::CanImplementAscend950Conv3dWgrad != nullptr, "3D Wgrad query is unavailable");
        }
        // The launch is queued, so its host-side refusal has to be asked for
        // separately: otherwise the error surfaces on the next operator call.
        bool const supported = Rank == 2 ? CatlassKernel::CanImplementAscend950Conv2dWgrad(params) :
                                           CatlassKernel::CanImplementAscend950Conv3dWgrad(params);
        TORCH_CHECK(supported, "Wgrad static configuration cannot implement the problem");
        // Join TorchNPU's task queue so preceding tensor writes are submitted
        // before this raw kernel launch. Keep all storage alive until submission.
        at_npu::native::OpCommand::RunOpApiV2(
            Rank == 2 ? "Ascend950Conv2dWgrad" : "Ascend950Conv3dWgrad",
            [params, cores, stream, input, gradOutput, output, accumulator]() -> aclError {
                try {
                    if constexpr (Rank == 2) {
                        CatlassKernel::Ascend950Conv2dWgrad(cores, stream, params);
                    } else {
                        CatlassKernel::Ascend950Conv3dWgrad(cores, stream, params);
                    }
                } catch (...) {
                    return ACL_ERROR_INTERNAL_ERROR;
                }
                return ACL_SUCCESS;
            });
        return output;
    }
};
} // namespace CatlassKernelWrapper
#endif
