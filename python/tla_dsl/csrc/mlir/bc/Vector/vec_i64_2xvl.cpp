/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../common.h"
#include "catlass/catlass.hpp"

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510

#include "vector_reg_utils.h"

#include <cstdint>

// Slim AIV bc stubs for b64 2×VL (vector_2xvl_s64). ConvertHIVMAVEToStandard
// lowers VFLoad/VFAdd/VFStore on i64 2×VL to these _mlir_ciface_* symbols;
// CANN toolkit VecOpI64.cpp is not linked into the DSL aggregate.

extern "C" {

__aiv__ __attribute__((always_inline)) void _mlir_ciface_vload_NORM_int64_t_rank1(
    vector_2xvl_s64* sret, memref_t<__ubuf__ int64_t, 1>* base, int64_t offset)
{
    __ubuf__ int64_t* basePtr = base->aligned + base->offset;
    __ubuf__ int64_t* offsetPtr = basePtr + offset;
    vlds(*sret, offsetPtr, 0);
}

__aiv__ __attribute__((always_inline)) void _mlir_ciface_vadd_int64_t(
    vector_2xvl_s64* sret, vector_2xvl_s64* src0, vector_2xvl_s64* src1, ave_preg preg)
{
    vector_bool p = convertAVEPregToVecBool(preg);
    vadd(*sret, *src0, *src1, p, MODE_ZEROING);
}

__aiv__ __attribute__((always_inline)) void _mlir_ciface_masked_store_NORM_B64_int64_t_rank1(
    memref_t<__ubuf__ int64_t, 1>* base, int64_t offset, ave_preg preg, vector_2xvl_s64* src)
{
    __ubuf__ int64_t* basePtr = base->aligned + base->offset;
    __ubuf__ int64_t* offsetPtr = basePtr + offset;
    vector_bool p = convertAVEPregToVecBool(preg);
    vsts(*src, offsetPtr, 0, p);
}

} // extern "C"

#endif
