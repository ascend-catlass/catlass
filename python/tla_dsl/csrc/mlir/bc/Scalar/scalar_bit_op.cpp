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
#include "kernel_operator.h"

/**
 * Scalar 64-bit integer queries on the Ascend 950 (3510) scalar unit.
 *
 * The CCE intrinsics behind them -- ``bcnt0`` / ``bcnt1`` (population count of
 * zeros / ones), ``clz`` / ``sflbits`` (leading counts) and ``sff0`` / ``sff1`` (first
 * zero / one from the least significant bit) -- are reachable ONLY through a
 * bitcode helper. The vector-side ``hivm.vbcnt.x`` / ``hivm.vcls.*`` ops are
 * 32-lane operations, not the 64-bit scalar entry points these APIs need, so
 * they cannot be used as a direct lowering.
 */

#if ((defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510) || (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510))

extern "C" {

// Number of 0 bits in the binary representation of valueIn.
[aicore] __attribute__((always_inline)) int64_t _mlir_ciface_bcnt0(uint64_t valueIn)
{
    return bcnt0(valueIn);
}

// Number of 1 bits in the binary representation of valueIn.
[aicore] __attribute__((always_inline)) int64_t _mlir_ciface_bcnt1(uint64_t valueIn)
{
    return bcnt1(valueIn);
}

// Number of leading 0 bits before the most significant 1; 64 when valueIn is 0.
[aicore] __attribute__((always_inline)) int64_t _mlir_ciface_clz(uint64_t valueIn)
{
    return clz(valueIn);
}

// Count the bits matching the sign below bit 63, returning -1 for 0 and -1.
[aicore] __attribute__((always_inline)) int64_t _mlir_ciface_sflbits(int64_t valueIn)
{
    return sflbits(valueIn);
}

// Position of the first 0 bit from the least significant bit; -1 if not found.
[aicore] __attribute__((always_inline)) int64_t _mlir_ciface_sff0(uint64_t valueIn)
{
    return sff0(valueIn);
}

// Position of the first 1 bit from the least significant bit; -1 if not found.
[aicore] __attribute__((always_inline)) int64_t _mlir_ciface_sff1(uint64_t valueIn)
{
    return sff1(valueIn);
}

} // extern "C"

#endif
