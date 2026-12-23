/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

#ifndef OPTEST_MATMUL_LAYER_NORM_MATMUL_H
#define OPTEST_MATMUL_LAYER_NORM_MATMUL_H

#include <torch/torch.h>
#include <tiling/platform/platform_ascendc.h>

#include "catlass_kernel_jit.h"
#include "common/run_npu_func.h"
#include "torch_utils.h"
#include "type_utils.hpp"

namespace CatlassKernelWrapper {

using MatmulLayerNormMatmulKernelFn = void (*)(
    const uint32_t, aclrtStream, const CatlassKernel::TParams&, const CatlassKernel::MatmulLayerNormMatmulParams&);

/**
 * @brief Torch adapter for C1 = LayerNorm(A0 @ B0, gamma, beta) @ B1 (matmul_layer_norm_matmul).
 *
 * The LayerNorm statistics and both intermediates stay inside one kernel launch, so the only
 * tensors visible here are the five inputs and C1. N0 is the LayerNorm row width and must be a
 * multiple of 64: the row loop is vector-granular, so a shorter row would be normalised against
 * statistics that leak in from the neighbouring vectors.
 */
template <MatmulLayerNormMatmulKernelFn KernelFunc>
struct MatmulLayerNormMatmulLike {
    using OutputType = at::Tensor;

    static OutputType Run(
        const at::Tensor& a0, const at::Tensor& b0, const at::Tensor& b1, const at::Tensor& gamma,
        const at::Tensor& beta, const c10::ScalarType& outDType)
    {
        auto checkFp16 = [](const at::Tensor& t, const char* name) {
            TORCH_CHECK(
                t.scalar_type() == at::kHalf, "matmul_layer_norm_matmul: ", name, " must be float16, got ",
                t.scalar_type());
        };
        checkFp16(a0, "A0");
        checkFp16(b0, "B0");
        checkFp16(b1, "B1");
        TORCH_CHECK(
            outDType == at::kHalf, "matmul_layer_norm_matmul currently returns float16 only, got ", outDType);
        TORCH_CHECK(
            gamma.scalar_type() == at::kFloat && beta.scalar_type() == at::kFloat,
            "matmul_layer_norm_matmul: gamma and beta must be float32");
        TORCH_CHECK(
            a0.dim() == 2 && b0.dim() == 2 && b1.dim() == 2 && gamma.dim() == 1 && beta.dim() == 1,
            "matmul_layer_norm_matmul expects A0 (M0, K0), B0 (K0, N0), B1 (N0, M1) and 1-D gamma / beta");

        uint32_t const m0 = static_cast<uint32_t>(a0.size(0));
        uint32_t const k0 = static_cast<uint32_t>(a0.size(1));
        uint32_t const n0 = static_cast<uint32_t>(b0.size(1));
        uint32_t const m1 = static_cast<uint32_t>(b1.size(1));
        TORCH_CHECK(
            m0 > 0 && k0 > 0 && n0 > 0 && m1 > 0,
            "matmul_layer_norm_matmul: M0 / K0 / N0 / M1 must be positive");
        TORCH_CHECK(
            b0.size(0) == k0 && b1.size(0) == n0 && gamma.size(0) == n0 && beta.size(0) == n0,
            "matmul_layer_norm_matmul: mismatched K0 / N0 between the operands");
        TORCH_CHECK(n0 % 64 == 0, "matmul_layer_norm_matmul: N0 must be a multiple of 64, got ", n0);
        // A0 and C1 are row-major, B0 and B1 column-major, and none of them may be padded views.
        TORCH_CHECK(
            a0.is_contiguous() && b0.stride(0) == 1 && b0.stride(1) == k0 && b1.stride(0) == 1 &&
                b1.stride(1) == n0 && gamma.is_contiguous() && beta.is_contiguous(),
            "matmul_layer_norm_matmul: A0 must be contiguous, B0 / B1 must be dense column-major");

        CatlassKernel::TParams tParams;
        CatlassKernel::MatmulLayerNormMatmulParams params;

        tParams.element["A"] = TorchDtypeToAclDtype(a0.scalar_type());
        tParams.element["B"] = TorchDtypeToAclDtype(b0.scalar_type());
        tParams.element["B1"] = TorchDtypeToAclDtype(b1.scalar_type());
        tParams.element["C"] = TorchDtypeToAclDtype(outDType);
        tParams.transpose["A"] = false;
        tParams.transpose["B"] = false;
        tParams.useNz["A"] = false;
        tParams.useNz["B"] = false;

        params.m = m0;
        params.n = m1;
        params.k = k0;
        params.n0 = n0;

        // data_ptr() is the address of the view's first element, so a legal view with a non-zero
        // storage_offset reads the data the caller meant; storage().data() would point at the
        // storage base and silently read what sits before the slice.
        params.inputAddr.resize(5);
        params.inputAddr[0] = static_cast<uint8_t*>(a0.data_ptr());
        params.inputAddr[1] = static_cast<uint8_t*>(b0.data_ptr());
        params.inputAddr[2] = static_cast<uint8_t*>(b1.data_ptr());
        params.inputAddr[3] = static_cast<uint8_t*>(gamma.data_ptr());
        params.inputAddr[4] = static_cast<uint8_t*>(beta.data_ptr());

        OutputType output = GetOutputTensor({m0, m1}, AclDtypeToTorchDtype(tParams.elem("C")));
        TORCH_CHECK(output.is_contiguous(), "matmul_layer_norm_matmul: the allocated output is not contiguous");
        params.outputAddr.resize(1);
        params.outputAddr[0] = static_cast<uint8_t*>(output.data_ptr());

        aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
        uint32_t aicCoreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
        RUN_NPU_FUNC(KernelFunc, aicCoreNum, stream, tParams, params);
        return output;
    }
};

} // namespace CatlassKernelWrapper

#endif // OPTEST_MATMUL_LAYER_NORM_MATMUL_H
