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
#if ((defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510) || (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510))
extern "C" {
// AIC-only symbol: hivmc links both meta_op.aic and meta_op.aiv into each
// subcore compile. A shared Scalar symbol would resolve to the cube body
// (with set_padding) on AIV and fault. Keep cube InitSoc under a distinct name.
[aicore] __attribute__((always_inline)) void _mlir_ciface_tla_init_soc_state_aic()
{
    AscendC::InitSocState();
}
} // extern "C"
#endif
