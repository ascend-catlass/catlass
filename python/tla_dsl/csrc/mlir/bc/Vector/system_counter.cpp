/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include "kernel_operator.h"

extern "C" __aicore__ uint64_t tla_get_system_cycle() __asm__("tla_get_system_cycle.vector");

extern "C" __aicore__ __attribute__((always_inline)) uint64_t tla_get_system_cycle()
{
    uint64_t ticks = 0;
    asm volatile("MOV %0, SYS_CNT" : "+l"(ticks));
    return ticks;
}
