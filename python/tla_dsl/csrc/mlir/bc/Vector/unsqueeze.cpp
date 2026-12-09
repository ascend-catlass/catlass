/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "catlass/catlass.hpp"

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510

#include "vector_reg_utils.h"

namespace {

// VUSQZ merges into its destination register, so it must start at zero:
// "Vd need be initialized as all '0' before calling this VUSQZ".
template <typename T>
__aiv__ __attribute__((always_inline)) VectorReg<T> pregVunsqueeze(ave_preg preg)
{
    vector_bool mask = convertAVEPregToVecBool(preg);
    VectorReg<T> dst{};
    vusqz(dst, mask);
    return dst;
}

#define DECLARE_VUNSQUEEZE(dtype) \
    __aiv__ __attribute__((always_inline)) VectorReg<dtype> vunsqueeze_##dtype(ave_preg preg)

#define REGISTE_VUNSQUEEZE(dtype)           \
    DECLARE_VUNSQUEEZE(dtype)               \
    {                                       \
        return pregVunsqueeze<dtype>(preg); \
    }

} // namespace

extern "C" {
REGISTE_VUNSQUEEZE(int8_t);
REGISTE_VUNSQUEEZE(int16_t);
REGISTE_VUNSQUEEZE(int32_t);
REGISTE_VUNSQUEEZE(uint8_t);
REGISTE_VUNSQUEEZE(uint16_t);
REGISTE_VUNSQUEEZE(uint32_t);
}

#endif
