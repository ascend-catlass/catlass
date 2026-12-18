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

#include <cstdint>

#include "simt_api/device_functions.h"

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510

extern "C" {

__simt_callee__ __attribute__((always_inline)) int32_t _mlir_ciface_tla_simt_mul_hi_s32(int32_t lhs, int32_t rhs)
{
    return __mulhi(lhs, rhs);
}

__simt_callee__ __attribute__((always_inline)) uint32_t _mlir_ciface_tla_simt_mul_hi_u32(uint32_t lhs, uint32_t rhs)
{
    return __umulhi(lhs, rhs);
}

__simt_callee__ __attribute__((always_inline)) int64_t _mlir_ciface_tla_simt_mul_hi_s64(int64_t lhs, int64_t rhs)
{
    return __mul64hi(lhs, rhs);
}

__simt_callee__ __attribute__((always_inline)) uint64_t _mlir_ciface_tla_simt_mul_hi_u64(uint64_t lhs, uint64_t rhs)
{
    return __umul64hi(lhs, rhs);
}

} // extern "C"

#endif
