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

#if (defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510) || (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510)
extern "C" {

#if defined(__DAV_VEC__)
#define TLA_GET_PC_HELPER _mlir_ciface_tla_get_program_counter_aiv
#else
#define TLA_GET_PC_HELPER _mlir_ciface_tla_get_program_counter_aic
#endif

// Read the issuing core's scalar program counter (low 48 bits valid, upper 16
// bits zeroed). Must stay always_inline so the sampled address reflects the
// caller's instruction rather than this helper's body.
[aicore] __attribute__((always_inline)) int64_t TLA_GET_PC_HELPER()
{
    return static_cast<int64_t>(static_cast<uint64_t>(get_pc()) & 0xFFFFFFFFFFFFULL);
}

#undef TLA_GET_PC_HELPER

} // extern "C"
#endif
