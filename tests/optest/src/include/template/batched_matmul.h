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

#ifndef OPTEST_BATCHED_MATMUL_H
#define OPTEST_BATCHED_MATMUL_H

#include <utility>

#include <torch/torch.h>
#include <tiling/platform/platform_ascendc.h>

#include "catlass_kernel_jit.h"
#include "common/run_npu_func.h"
#include "torch_utils.h"
#include "type_utils.hpp"

namespace CatlassKernelWrapper {

using BatchedKernelFn = void (*)(const uint32_t, aclrtStream, const CatlassKernel::TParams&, const CatlassKernel::MatmulParams&);

template <BatchedKernelFn KernelFunc>
struct BatchedMatmulLike {
    using OutputType = at::Tensor;

    // RUN_NPU_FUNC captures launch by value, keeping the tensors behind the raw addresses alive.
    struct Launch {
        CatlassKernel::MatmulParams params;
        at::Tensor mat1;
        at::Tensor mat2;
        OutputType output;
    };

    static void GetKernelInfo(
        const at::Tensor& mat1, const at::Tensor& mat2,
        const c10::ScalarType& outDType, bool transA, bool transB,
        bool formatA, bool formatB,
        CatlassKernel::TParams& tParams,
        CatlassKernel::MatmulParams& params)
    {
        tParams.element["A"] = TorchDtypeToAclDtype(mat1.scalar_type());
        tParams.element["B"] = TorchDtypeToAclDtype(mat2.scalar_type());
        tParams.element["C"] = TorchDtypeToAclDtype(outDType);
        tParams.transpose["A"] = transA;
        tParams.transpose["B"] = transB;
        tParams.transpose["C"] = false;
        tParams.useNz["A"] = formatA;
        tParams.useNz["B"] = formatB;
        tParams.useNz["C"] = false;

        params.inputAddr.resize(2);
        params.inputAddr[0] = static_cast<uint8_t*>(mat1.data_ptr());
        params.inputAddr[1] = static_cast<uint8_t*>(mat2.data_ptr());

        int64_t batch = mat1.dim() >= 3 ? mat1.size(0) : 1;
        int64_t m, k1, k2, n;
        int64_t dimA = mat1.dim() - 1;
        int64_t dimB = mat2.dim() - 1;
        if (transA) {
            m = mat1.size(dimA);  k1 = mat1.size(dimA - 1);
        } else {
            m = mat1.size(dimA - 1);  k1 = mat1.size(dimA);
        }
        if (transB) {
            k2 = mat2.size(dimB); n = mat2.size(dimB - 1);
        } else {
            k2 = mat2.size(dimB - 1); n = mat2.size(dimB);
        }
        TORCH_CHECK(k1 == k2, "mat1 and mat2 shapes cannot be multiplied (",
                    m, "x", k1, " and ", k2, "x", n, ")");
        params.m = static_cast<uint32_t>(m);
        params.k = static_cast<uint32_t>(k1);
        params.n = static_cast<uint32_t>(n);
        params.batch = static_cast<uint32_t>(batch);
    }

    static OutputType AllocOutput(
        const CatlassKernel::TParams& tParams, CatlassKernel::MatmulParams& params, bool hasBatchDim)
    {
        OutputType output;
        if (hasBatchDim || params.batch > 1) {
            output = GetOutputTensor(
                {params.batch, params.m, params.n}, AclDtypeToTorchDtype(tParams.elem("C")));
        } else {
            output = GetOutputTensor(
                {params.m, params.n}, AclDtypeToTorchDtype(tParams.elem("C")));
        }
        params.outputAddr.resize(1);
        params.outputAddr[0] = static_cast<uint8_t*>(const_cast<void*>(output.storage().data()));
        return output;
    }

    static OutputType Run(
        const at::Tensor& mat1, const at::Tensor& mat2,
        const c10::ScalarType& outDType, bool transA, bool transB,
        bool formatA, bool formatB)
    {
        CatlassKernel::TParams tParams;
        CatlassKernel::MatmulParams params;
        GetKernelInfo(mat1, mat2, outDType, transA, transB, formatA, formatB, tParams, params);
        // Both a matrix and a singleton batch use one device batch. Preserve the explicit axis.
        OutputType output = AllocOutput(tParams, params, mat1.dim() == 3);
        Launch launch{std::move(params), mat1, mat2, output};
        aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
        uint32_t aicCoreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
        RUN_NPU_FUNC(KernelFunc, aicCoreNum, stream, tParams, launch.params);
        return output;
    }
};

} // namespace CatlassKernelWrapper

#endif
