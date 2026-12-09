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

extern "C" {

__aiv__ __attribute__((always_inline)) ave_preg tla_mask_select(ave_preg src0, ave_preg src1, ave_preg selectMask)
{
    vector_bool dst;
    psel(dst, convertAVEPregToVecBool(src0), convertAVEPregToVecBool(src1), convertAVEPregToVecBool(selectMask));

    ave_preg result;
    *reinterpret_cast<vector_bool*>(&result) = dst;
    return result;
}

} // extern "C"

#endif
