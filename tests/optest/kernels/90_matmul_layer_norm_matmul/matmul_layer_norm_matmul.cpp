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

#include <stdexcept>
#include <string>

#include "catlass_kernel.h"
#include "jit_compiler.h"
#include "jit_macro_generator.h"

namespace CatlassKernel {

/**
 * @brief C1 = LayerNorm(A0 @ B0, gamma, beta) @ B1 in a single Ascend 950 MIX kernel.
 *
 * Three phases inside one launch: AIC runs the first Matmul into a private fp32 workspace, the
 * AIV pair normalises it row by row across N0 into a second private buffer, then the AIC
 * runs the second Matmul. The two barriers are inside the kernel, so the wave quantisation of a
 * three-op sequence never shows up here. Runtime params: MatmulLayerNormMatmulParams.
 */
extern "C" void MatmulLayerNormMatmul(
    const uint32_t blockNum, aclrtStream stream, const TParams& tParams,
    const MatmulLayerNormMatmulParams& params)
{
    auto macros = JitMacroGenerator<TParams>::generate("matmul_layer_norm_matmul", tParams);
    auto* entry = JitCompiler::instance().getKernel("matmul_layer_norm_matmul_impl.cpp", macros, JitKernelType::MIX);
    if (!entry) {
        throw std::runtime_error("MatmulLayerNormMatmul: JIT compilation did not produce a kernel entry point");
    }
    entry(blockNum, stream, &params);
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) {
        throw std::runtime_error("MatmulLayerNormMatmul: stream synchronisation failed");
    }
}

} // namespace CatlassKernel
