/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See the License
 * root for the full text of the License.
 */

#ifndef OPTEST_MAMBA_SSD_H
#define OPTEST_MAMBA_SSD_H

#include <algorithm>
#include <limits>
#include <torch/torch.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <tiling/platform/platform_ascendc.h>
#include "catlass_kernel_prebuilt.h"
#include "common/run_npu_func.h"
#include "torch_utils.h"

namespace CatlassKernelWrapper {

struct Ascend950MambaSsdOp {
    static void CheckTensor(
        const at::Tensor& tensor, const char* name, const at::Tensor& x, at::ScalarType dtype)
    {
        TORCH_CHECK(tensor.device() == x.device(), name, " must be on the same NPU as x");
        TORCH_CHECK(tensor.scalar_type() == dtype, name, " has an invalid dtype");
        TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
        auto format = at_npu::native::get_npu_format(tensor);
        TORCH_CHECK(
            format == ACL_FORMAT_ND || format == ACL_FORMAT_NCHW || format == ACL_FORMAT_NCDHW,
            name, " must use a base NPU format");
    }

    static std::vector<at::Tensor> Run(
        const at::Tensor& x, const at::Tensor& b, const at::Tensor& c, const at::Tensor& delta,
        const at::Tensor& prefix, const at::Tensor& d, const at::Tensor& z, const at::Tensor& initial,
        bool storeIntermediate)
    {
        using Params = CatlassKernel::Mamba2SsdParams;
        TORCH_CHECK(x.dim() == 5 && b.dim() == 5, "x and B must be rank-5 tensors");
        TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1, "x must be an NPU tensor");
        auto dtype = x.scalar_type();
        TORCH_CHECK(dtype == at::kHalf || dtype == at::kBFloat16, "SSD requires FP16 or BF16 inputs");
        int64_t batch = x.size(0);
        int64_t heads = x.size(1);
        int64_t groups = b.size(1);
        int64_t chunks = x.size(3);
        constexpr int64_t maxDimension = std::numeric_limits<uint32_t>::max();
        TORCH_CHECK(
            batch > 0 && batch <= maxDimension && heads > 0 && heads <= maxDimension &&
                groups > 0 && groups <= maxDimension && chunks > 0 && chunks <= maxDimension,
            "batch/EH/G/NC must be positive and fit uint32_t");
        TORCH_CHECK(heads % groups == 0, "EH must be divisible by G");
        TORCH_CHECK(
            x.size(2) == Params::HEAD_DIM && x.size(4) == Params::CHUNK_SIZE && b.size(2) == Params::STATE_DIM,
            "SSD requires L=", Params::CHUNK_SIZE, ", D=", Params::HEAD_DIM, ", N=", Params::STATE_DIM);
        TORCH_CHECK(
            b.sizes() == at::IntArrayRef({batch, groups, Params::STATE_DIM, chunks, Params::CHUNK_SIZE}),
            "B must have shape [batch,G,N,NC,L]");
        TORCH_CHECK(c.sizes() == b.sizes(), "C must have the same shape as B");
        TORCH_CHECK(
            delta.sizes() == at::IntArrayRef({batch, heads, chunks, Params::CHUNK_SIZE}),
            "delta must have shape [batch,EH,NC,L]");
        TORCH_CHECK(prefix.sizes() == delta.sizes(), "prefix must have the same shape as delta");
        CheckTensor(x, "x", x, dtype);
        CheckTensor(b, "B", x, dtype);
        CheckTensor(c, "C", x, dtype);
        CheckTensor(delta, "delta", x, dtype);
        CheckTensor(prefix, "prefix", x, at::kFloat);
        if (d.numel() != 0) {
            TORCH_CHECK(
                d.dim() == 2 && d.size(0) == heads && (d.size(1) == 1 || d.size(1) == Params::HEAD_DIM),
                "D must have shape [EH,1] or [EH,D]");
            CheckTensor(d, "D", x, dtype);
        }
        if (z.numel() != 0) {
            TORCH_CHECK(z.sizes() == x.sizes(), "Z must have the same shape as x");
            CheckTensor(z, "Z", x, dtype);
        }
        if (initial.numel() != 0) {
            TORCH_CHECK(
                initial.sizes() == at::IntArrayRef({batch, heads, Params::HEAD_DIM, Params::STATE_DIM}),
                "initial must have shape [batch,EH,D,N]");
            CheckTensor(initial, "initial", x, dtype);
        }
        c10_npu::NPUGuard guard(x.device());
        Params params;
        params.batch = batch;
        params.expandedHeads = heads;
        params.groupCount = groups;
        params.chunkCount = chunks;
        params.dataType = TorchDtypeToAclDtype(dtype);
        params.hasD = d.numel() != 0;
        params.dHasHdim = params.hasD && d.size(1) == Params::HEAD_DIM;
        params.hasZ = z.numel() != 0;
        params.hasInitial = initial.numel() != 0;
        params.storeIntermediate = storeIntermediate;
        for (const auto* tensor : {&x, &b, &c, &delta, &prefix, &d, &z, &initial}) {
            params.inputAddr.push_back(static_cast<uint8_t*>(tensor->data_ptr()));
        }
        std::vector<at::Tensor> output{
            at::empty(x.sizes(), x.options()), at::empty({x.size(0), x.size(1), x.size(2), b.size(2)}, x.options())};
        if (storeIntermediate) {
            output.push_back(at::empty({x.size(0), x.size(1), x.size(3), x.size(2), b.size(2)}, x.options()));
        }
        for (const auto& tensor : output) {
            params.outputAddr.push_back(static_cast<uint8_t*>(tensor.data_ptr()));
        }
        auto stream = c10_npu::getCurrentNPUStream().stream(false);
        auto cores = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
        uint32_t blockNum = std::min<uint64_t>(cores, uint64_t(params.batch) * params.expandedHeads);
        RUN_NPU_FUNC(CatlassKernel::Ascend950MambaSsd, blockNum, stream, params);
        return output;
    }
};

} // namespace CatlassKernelWrapper
#endif
