// -----------------------------------------------------------------------------------------------------------
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "../common.h"

#include "kernel_operator.h"

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510

#include "simt_api/asc_bf16.h"
#include "simt_api/asc_fp16.h"
#include "simt_api/math_functions.h"

using namespace AscendC;

extern "C" {

__simt_callee__ __attribute__((always_inline)) half _mlir_ciface_tla_simt_log2_f16(half src)
{
    return hlog2(src);
}

__simt_callee__ __attribute__((always_inline)) bfloat16_t _mlir_ciface_tla_simt_log2_bf16(bfloat16_t src)
{
    return hlog2(src);
}

__simt_callee__ __attribute__((always_inline)) float _mlir_ciface_tla_simt_log2_f32(float src)
{
    return log2f(src);
}

__simt_callee__ __attribute__((always_inline)) half _mlir_ciface_tla_simt_log10_f16(half src)
{
    return hlog10(src);
}

__simt_callee__ __attribute__((always_inline)) bfloat16_t _mlir_ciface_tla_simt_log10_bf16(bfloat16_t src)
{
    return hlog10(src);
}

__simt_callee__ __attribute__((always_inline)) float _mlir_ciface_tla_simt_log10_f32(float src)
{
    return log10f(src);
}

} // extern "C"

#endif
