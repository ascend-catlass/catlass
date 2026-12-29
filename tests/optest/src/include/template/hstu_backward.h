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

#ifndef OPTEST_HSTU_BACKWARD_H
#define OPTEST_HSTU_BACKWARD_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <dlfcn.h>
#include <limits>
#include <tuple>

#include <c10/core/DeviceGuard.h>
#include <torch/torch.h>
#include <torch_npu/csrc/core/npu/DeviceUtils.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <tiling/platform/platform_ascendc.h>

#include "catlass_kernel_prebuilt.h"
#include "common/run_npu_func.h"
#include "torch_utils.h"

namespace CatlassKernelWrapper {

struct Ascend950HstuBackwardOp {
    using OutputType = std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>;

    static void GetKernelInfo(
        const at::Tensor& grad, const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
        const at::Tensor& seq_offsets_q, const at::Tensor& seq_offsets_k, const c10::optional<at::Tensor>& rab,
        int64_t max_seqlen_q, int64_t max_seqlen_k, int64_t mask_type, double alpha, double silu_scale,
        CatlassKernel::HstuBackwardParams& params)
    {
        TORCH_CHECK(grad.is_contiguous(), "grad must be contiguous");
        TORCH_CHECK(q.is_contiguous(), "q must be contiguous");
        TORCH_CHECK(k.is_contiguous(), "k must be contiguous");
        TORCH_CHECK(v.is_contiguous(), "v must be contiguous");
        TORCH_CHECK(seq_offsets_q.is_contiguous(), "seq_offsets_q must be contiguous");
        TORCH_CHECK(seq_offsets_k.is_contiguous(), "seq_offsets_k must be contiguous");

        aclDataType dtype = TorchDtypeToAclDtype(q.scalar_type());
        TORCH_CHECK(dtype == ACL_FLOAT16 || dtype == ACL_BF16, "q must be float16 or bfloat16");
        TORCH_CHECK(TorchDtypeToAclDtype(k.scalar_type()) == dtype, "q and k must share dtype");
        TORCH_CHECK(TorchDtypeToAclDtype(v.scalar_type()) == dtype, "q and v must share dtype");
        TORCH_CHECK(TorchDtypeToAclDtype(grad.scalar_type()) == dtype, "q and grad must share dtype");

        TORCH_CHECK(seq_offsets_q.scalar_type() == at::kInt, "seq_offsets_q must be int32");
        TORCH_CHECK(seq_offsets_k.scalar_type() == at::kInt, "seq_offsets_k must be int32");
        TORCH_CHECK(seq_offsets_q.dim() == 1 && seq_offsets_k.dim() == 1, "seq_offsets_q/k must be 1-D tensors");
        TORCH_CHECK(seq_offsets_q.numel() >= 2, "seq_offsets_q must have at least 2 elements (batch >= 1)");
        constexpr int64_t maxUint32 = std::numeric_limits<uint32_t>::max();
        const bool hasRab = rab.has_value();
        TORCH_CHECK(!hasRab || rab->dim() == 4, "rab must be a 4-D tensor");
        const int64_t batch = hasRab ? rab->size(0) : seq_offsets_q.numel() - 1;
        TORCH_CHECK(batch <= maxUint32, "batch must fit in uint32");
        TORCH_CHECK(
            seq_offsets_q.numel() == batch + 1 && seq_offsets_k.numel() == batch + 1,
            "seq_offsets_q and seq_offsets_k must each have length batch + 1");

        TORCH_CHECK(
            q.dim() == 3 && k.dim() == 3 && v.dim() == 3 && grad.dim() == 3,
            "q, k, v, grad must be 3-D packed TND tensors");

        int64_t totalQ = q.size(0);
        int64_t numHeads = q.size(1);
        int64_t headDimQk = q.size(2);
        int64_t totalK = k.size(0);
        int64_t headDimV = v.size(2);

        TORCH_CHECK(
            k.size(1) == numHeads && k.size(2) == headDimQk, "k shape must be [total_k, num_heads, head_dim_qk]");
        TORCH_CHECK(v.size(0) == totalK && v.size(1) == numHeads, "v shape must be [total_k, num_heads, head_dim_v]");
        TORCH_CHECK(
            grad.size(0) == totalQ && grad.size(1) == numHeads && grad.size(2) == headDimV,
            "grad shape must be [total_q, num_heads, head_dim_v]");
        TORCH_CHECK(mask_type == 0 || mask_type == 1, "mask_type must be 0 (no-mask) or 1 (bottom-right causal)");
        constexpr double maxFloat = std::numeric_limits<float>::max();
        TORCH_CHECK(
            std::abs(alpha) <= maxFloat && std::abs(silu_scale) <= maxFloat,
            "alpha and silu_scale must fit in a finite float32");
        TORCH_CHECK(
            max_seqlen_q >= 0 && max_seqlen_q <= maxUint32 && max_seqlen_k >= 0 && max_seqlen_k <= maxUint32,
            "max_seqlen_q and max_seqlen_k must fit in uint32 (0 infers the maximum)");
        TORCH_CHECK(
            numHeads <= maxUint32 && headDimQk <= maxUint32 && headDimV <= maxUint32,
            "head count and head dimensions must fit in uint32");

        const uint32_t* kernelHeadDims =
            static_cast<const uint32_t*>(dlsym(RTLD_DEFAULT, "CatlassHstuBackwardHeadDims"));
        TORCH_CHECK(kernelHeadDims != nullptr, "prebuilt HSTU backward kernel is not loaded");
        TORCH_CHECK(
            headDimQk == static_cast<int64_t>(kernelHeadDims[0]) && headDimV == static_cast<int64_t>(kernelHeadDims[1]),
            "head_dim_qk and head_dim_v must match the prebuilt HSTU backward kernel (expected ",
            kernelHeadDims[0], "/", kernelHeadDims[1], ", got ", headDimQk, "/", headDimV, ")");

        auto seqQHost = seq_offsets_q.cpu().contiguous();
        auto seqKHost = seq_offsets_k.cpu().contiguous();
        const int32_t* qOff = seqQHost.data_ptr<int32_t>();
        const int32_t* kOff = seqKHost.data_ptr<int32_t>();
        TORCH_CHECK(qOff[0] == 0 && kOff[0] == 0, "seq_offsets_q[0] and seq_offsets_k[0] must be 0");

        int64_t actualMaxQ = 0;
        int64_t actualMaxK = 0;
        for (int64_t b = 0; b < batch; ++b) {
            int64_t lq = static_cast<int64_t>(qOff[b + 1]) - static_cast<int64_t>(qOff[b]);
            int64_t lk = static_cast<int64_t>(kOff[b + 1]) - static_cast<int64_t>(kOff[b]);
            TORCH_CHECK(lq > 0 && lk > 0, "per-batch sequence lengths must be positive");
            actualMaxQ = std::max(actualMaxQ, lq);
            actualMaxK = std::max(actualMaxK, lk);
        }
        TORCH_CHECK(qOff[batch] == totalQ, "seq_offsets_q[-1] must match q.size(0)");
        TORCH_CHECK(kOff[batch] == totalK, "seq_offsets_k[-1] must match k.size(0)");

        int64_t resolvedMaxQ = (max_seqlen_q > 0) ? max_seqlen_q : actualMaxQ;
        int64_t resolvedMaxK = (max_seqlen_k > 0) ? max_seqlen_k : actualMaxK;
        TORCH_CHECK(
            resolvedMaxQ >= actualMaxQ && resolvedMaxK >= actualMaxK,
            "max_seqlen_q/k must be >= actual max sequence lengths");

        if (hasRab) {
            const at::Tensor& rabTensor = rab.value();
            TORCH_CHECK(rabTensor.is_contiguous(), "rab must be contiguous");
            TORCH_CHECK(TorchDtypeToAclDtype(rabTensor.scalar_type()) == dtype, "rab and q must share dtype");
            TORCH_CHECK(
                rabTensor.size(1) == numHeads && rabTensor.size(2) == resolvedMaxQ && rabTensor.size(3) == resolvedMaxK,
                "rab shape must be [batch, num_heads, max_seqlen_q, max_seqlen_k]");
        }

        params.batch = static_cast<uint32_t>(batch);
        params.numHeads = static_cast<uint32_t>(numHeads);
        params.headDimQk = static_cast<uint32_t>(headDimQk);
        params.headDimV = static_cast<uint32_t>(headDimV);
        params.maxSeqLenQ = static_cast<uint32_t>(resolvedMaxQ);
        params.maxSeqLenK = static_cast<uint32_t>(resolvedMaxK);
        params.maskType = static_cast<uint32_t>(mask_type);
        params.hasRab = hasRab;
        params.alpha = static_cast<float>(alpha);
        params.siluScale = static_cast<float>(silu_scale);
        params.dataType = dtype;
        params.seqOffsetsQHost.assign(qOff, qOff + batch + 1);
        params.seqOffsetsKHost.assign(kOff, kOff + batch + 1);

        params.inputAddr = {
            static_cast<uint8_t*>(grad.data_ptr()),
            static_cast<uint8_t*>(q.data_ptr()),
            static_cast<uint8_t*>(k.data_ptr()),
            static_cast<uint8_t*>(v.data_ptr()),
            static_cast<uint8_t*>(seq_offsets_q.data_ptr()),
            static_cast<uint8_t*>(seq_offsets_k.data_ptr()),
            hasRab ? static_cast<uint8_t*>(rab->data_ptr()) : nullptr,
        };
    }

    static OutputType Run(
        const at::Tensor& grad, const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
        const at::Tensor& seq_offsets_q, const at::Tensor& seq_offsets_k, const c10::optional<at::Tensor>& rab,
        int64_t max_seqlen_q, int64_t max_seqlen_k, int64_t mask_type, double alpha, double silu_scale)
    {
        TORCH_CHECK(torch_npu::utils::is_npu(q), "q must be an NPU tensor");
        const c10::Device device = q.device();
        TORCH_CHECK(
            grad.device() == device && k.device() == device && v.device() == device &&
                seq_offsets_q.device() == device && seq_offsets_k.device() == device &&
                (!rab.has_value() || rab->device() == device),
            "all inputs must be on the same NPU as q");
        const c10::DeviceGuard guard(device);
        CatlassKernel::HstuBackwardParams params;
        GetKernelInfo(
            grad, q, k, v, seq_offsets_q, seq_offsets_k, rab, max_seqlen_q, max_seqlen_k, mask_type, alpha, silu_scale,
            params);

        auto outDtype = AclDtypeToTorchDtype(params.dataType);
        at::Tensor qGrad = GetOutputTensor(q.sizes().vec(), outDtype);
        at::Tensor kGrad = GetOutputTensor(k.sizes().vec(), outDtype);
        at::Tensor vGrad = GetOutputTensor(v.sizes().vec(), outDtype);
        at::Tensor dRab =
            params.hasRab ? GetOutputTensor(rab->sizes().vec(), outDtype) : GetOutputTensor({0}, outDtype);

        params.outputAddr = {
            static_cast<uint8_t*>(qGrad.data_ptr()),
            static_cast<uint8_t*>(kGrad.data_ptr()),
            static_cast<uint8_t*>(vGrad.data_ptr()),
            params.hasRab ? static_cast<uint8_t*>(dRab.data_ptr()) : nullptr,
        };

        aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
        uint32_t aicCoreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
        RUN_NPU_FUNC(CatlassKernel::Ascend950HstuBackward, aicCoreNum, stream, params);

        return std::make_tuple(qGrad, kGrad, vGrad, dRab);
    }
};

} // namespace CatlassKernelWrapper

#endif // OPTEST_HSTU_BACKWARD_H
