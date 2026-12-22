// -----------------------------------------------------------------------------------------------------------
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

/**
 * Per-thread (SIMT) scalar math functions lowered to AIV bitcode helpers on the
 * Ascend950PR (3510) vector core.
 *
 * The target has no instruction for these functions, so each operation calls
 * the SIMT math function for one thread. Keeping the call in this
 * wrapper means the kernel IR only carries the operation name; the math
 * implementation is resolved from the AIV bitcode at link time. The f32 ABI
 * covers f32 and bfloat16 operands (bfloat16 is promoted and rounded by
 * lowering), while float16 sin/cos use the matching half ABI hsin/hcos.
 */

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510

#include "simt_api/math_functions.h"
#if __has_include("simt_api/asc_fp16.h")
#include "simt_api/asc_fp16.h"
#define TLA_SIMT_HAS_FP16_MATH 1
#endif

extern "C" {

__simt_callee__ __attribute__((always_inline)) float _mlir_ciface_tla_simt_sin_f32(float x)
{
    return sinf(x);
}

__simt_callee__ __attribute__((always_inline)) float _mlir_ciface_tla_simt_cos_f32(float x)
{
    return cosf(x);
}

__simt_callee__ __attribute__((always_inline)) float _mlir_ciface_tla_simt_tan_f32(float x)
{
    return tanf(x);
}

__simt_callee__ __attribute__((always_inline)) float _mlir_ciface_tla_simt_erfc_f32(float x)
{
    return ::erfcf(x);
}

__simt_callee__ __attribute__((always_inline)) float _mlir_ciface_tla_simt_erfinv_f32(float x)
{
    return ::erfinvf(x);
}

__simt_callee__ __attribute__((always_inline)) float _mlir_ciface_tla_simt_expm1_f32(float x)
{
    return ::expm1f(x);
}

#ifdef TLA_SIMT_HAS_FP16_MATH

__simt_callee__ __attribute__((always_inline)) half _mlir_ciface_tla_simt_sin_f16(half x)
{
    return hsin(x);
}

__simt_callee__ __attribute__((always_inline)) half _mlir_ciface_tla_simt_cos_f16(half x)
{
    return hcos(x);
}

#endif

} // extern "C"

#endif
