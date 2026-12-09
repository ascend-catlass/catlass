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
#include "kernel_operator.h"

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
extern "C"[aicore] __attribute__((always_inline)) void _mlir_ciface_tla_dcache_prefetch_aic(
    uint64_t address, int64_t byteOffset)
{
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(address), byteOffset);
}
#endif
