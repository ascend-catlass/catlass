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

#include "kernel_operator.h"

/**
 * Per-thread (SIMT) fast unsigned division and remainder on the Ascend950PR
 * (3510) vector core.
 *
 * Use the SIMT multiply-high cce intrinsics directly -- ``__umulhi`` for
 * 32-bit and ``__umul64hi`` for 64-bit.
 *
 * The fast div takes the "add" form:
 *
 *   quotient  = (dividend + umulhi(dividend, magic)) >> shift
 *   remainder = dividend - quotient * divisor
 *
 * A shift at or above the operand width is out of domain; it returns a defined
 * 0 rather than running an undefined ``>>`` whose result would depend on the
 * optimization level.
 */

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510

namespace {

constexpr uint32_t B32_BIT_LEN = 32;
constexpr uint64_t B64_BIT_LEN = 64;

} // namespace

extern "C" {

__simt_callee__ __attribute__((always_inline)) uint32_t
_mlir_ciface_tla_simt_fast_div_32(uint32_t dividend, uint32_t magic, uint32_t shift)
{
    if (shift >= B32_BIT_LEN) {
        return 0;
    }
    uint32_t quotient = __umulhi(dividend, magic);
    return (dividend + quotient) >> shift;
}

__simt_callee__ __attribute__((always_inline)) uint32_t
_mlir_ciface_tla_simt_fast_mod_32(uint32_t dividend, uint32_t divisor, uint32_t magic, uint32_t shift)
{
    if (shift >= B32_BIT_LEN) {
        return 0;
    }
    uint32_t quotient = __umulhi(dividend, magic);
    uint32_t quotientShifted = (dividend + quotient) >> shift;
    return dividend - quotientShifted * divisor;
}

__simt_callee__ __attribute__((always_inline)) uint64_t
_mlir_ciface_tla_simt_fast_div_64(uint64_t dividend, uint64_t magic, uint64_t shift)
{
    if (shift >= B64_BIT_LEN) {
        return 0;
    }
    uint64_t quotient = __umul64hi(dividend, magic);
    return (dividend + quotient) >> shift;
}

__simt_callee__ __attribute__((always_inline)) uint64_t
_mlir_ciface_tla_simt_fast_mod_64(uint64_t dividend, uint64_t divisor, uint64_t magic, uint64_t shift)
{
    if (shift >= B64_BIT_LEN) {
        return 0;
    }
    uint64_t quotient = __umul64hi(dividend, magic);
    uint64_t quotientShifted = (dividend + quotient) >> shift;
    return dividend - quotientShifted * divisor;
}

} // extern "C"

#endif
