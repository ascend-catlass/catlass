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
#include "../common.h"

#include <cstdint>

extern "C" {
__aicore__ __attribute__((always_inline)) void get_buf_s(uint8_t bufid)
{
    __builtin_cce_get_buf(PIPE_S, bufid, false);
}

__aicore__ __attribute__((always_inline)) void rls_buf_s(uint8_t bufid)
{
    __builtin_cce_rls_buf(PIPE_S, bufid, false);
}

__aicore__ __attribute__((always_inline)) void get_buf_m(uint8_t bufid)
{
    __builtin_cce_get_buf(PIPE_M, bufid, false);
}

__aicore__ __attribute__((always_inline)) void rls_buf_m(uint8_t bufid)
{
    __builtin_cce_rls_buf(PIPE_M, bufid, false);
}

__aicore__ __attribute__((always_inline)) void get_buf_mte1(uint8_t bufid)
{
    __builtin_cce_get_buf(PIPE_MTE1, bufid, false);
}

__aicore__ __attribute__((always_inline)) void rls_buf_mte1(uint8_t bufid)
{
    __builtin_cce_rls_buf(PIPE_MTE1, bufid, false);
}

__aicore__ __attribute__((always_inline)) void get_buf_mte2(uint8_t bufid)
{
    __builtin_cce_get_buf(PIPE_MTE2, bufid, false);
}

__aicore__ __attribute__((always_inline)) void rls_buf_mte2(uint8_t bufid)
{
    __builtin_cce_rls_buf(PIPE_MTE2, bufid, false);
}

__aicore__ __attribute__((always_inline)) void get_buf_mte3(uint8_t bufid)
{
    __builtin_cce_get_buf(PIPE_MTE3, bufid, false);
}

__aicore__ __attribute__((always_inline)) void rls_buf_mte3(uint8_t bufid)
{
    __builtin_cce_rls_buf(PIPE_MTE3, bufid, false);
}

__aicore__ __attribute__((always_inline)) void get_buf_fix(uint8_t bufid)
{
    __builtin_cce_get_buf(PIPE_FIX, bufid, false);
}

__aicore__ __attribute__((always_inline)) void rls_buf_fix(uint8_t bufid)
{
    __builtin_cce_rls_buf(PIPE_FIX, bufid, false);
}
}
