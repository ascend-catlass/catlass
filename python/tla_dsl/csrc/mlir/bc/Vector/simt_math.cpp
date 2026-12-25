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
 * Trigonometric operations use the f32 ABI for f32 and promoted bfloat16
 * operands. Half sin/cos use hsin/hcos. Inverse trigonometric helpers are
 * f32-only. Classification helpers take the original input type and return a
 * predicate.
 */

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510

#include "simt_api/math_functions.h"
#include "simt_api/device_functions.h"
#if __has_include("simt_api/asc_fp16.h")
#include "simt_api/asc_fp16.h"
#define TLA_SIMT_HAS_FP16_MATH 1
#endif
#if __has_include("simt_api/asc_bf16.h")
#include "simt_api/asc_bf16.h"
#define TLA_SIMT_HAS_BF16_MATH 1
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

__simt_callee__ __attribute__((always_inline)) int _mlir_ciface_tla_simt_signbit_f32(float x)
{
    return ::signbit(x);
}

__simt_callee__ __attribute__((always_inline)) int _mlir_ciface_tla_simt_popc_u32(unsigned int x)
{
    return ::__popc(x);
}

__simt_callee__ __attribute__((always_inline)) int _mlir_ciface_tla_simt_popc_u64(unsigned long long x)
{
    return ::__popc(x);
}

__simt_callee__ __attribute__((always_inline)) float _mlir_ciface_tla_simt_sinh_f32(float x)
{
    return sinhf(x);
}

__simt_callee__ __attribute__((always_inline)) float _mlir_ciface_tla_simt_cosh_f32(float x)
{
    return coshf(x);
}

__simt_callee__ __attribute__((always_inline)) float _mlir_ciface_tla_simt_tanh_f32(float x)
{
    return tanhf(x);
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

__simt_callee__ __attribute__((always_inline)) bool _mlir_ciface_tla_simt_isnan_f16(half x)
{
    return __hisnan(x);
}

__simt_callee__ __attribute__((always_inline)) bool _mlir_ciface_tla_simt_isinf_f16(half x)
{
    return __hisinf(x);
}

#endif

__simt_callee__ __attribute__((always_inline)) float _mlir_ciface_tla_simt_asin_f32(float x)
{
    return asinf(x);
}

__simt_callee__ __attribute__((always_inline)) float _mlir_ciface_tla_simt_acos_f32(float x)
{
    return acosf(x);
}

__simt_callee__ __attribute__((always_inline)) float _mlir_ciface_tla_simt_atan_f32(float x)
{
    return atanf(x);
}

#ifdef TLA_SIMT_HAS_BF16_MATH

__simt_callee__ __attribute__((always_inline)) bool _mlir_ciface_tla_simt_isnan_bf16(bfloat16_t x)
{
    return __hisnan(x);
}

__simt_callee__ __attribute__((always_inline)) bool _mlir_ciface_tla_simt_isinf_bf16(bfloat16_t x)
{
    return __hisinf(x);
}

#endif

__simt_callee__ __attribute__((always_inline)) bool _mlir_ciface_tla_simt_isnan_f32(float x)
{
    return isnan(x);
}

__simt_callee__ __attribute__((always_inline)) bool _mlir_ciface_tla_simt_isinf_f32(float x)
{
    return isinf(x);
}

__simt_callee__ __attribute__((always_inline)) bool _mlir_ciface_tla_simt_isfinite_f32(float x)
{
    return isfinite(x);
}

} // extern "C"

#endif
