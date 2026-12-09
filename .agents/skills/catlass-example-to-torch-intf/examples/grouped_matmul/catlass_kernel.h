/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_EXAMPLE_TO_TORCH_INTF_EXAMPLES_GROUPED_MATMUL_CATLASS_KERNEL_H_
#define CATLASS_EXAMPLE_TO_TORCH_INTF_EXAMPLES_GROUPED_MATMUL_CATLASS_KERNEL_H_

#include <cstdint>

void grouped_matmul(
    uint32_t coreNum, void* stream, void* a, void* b, void* c, void* groupList, uint32_t problemCount, uint32_t M,
    uint32_t N, uint32_t K);

#endif // CATLASS_EXAMPLE_TO_TORCH_INTF_EXAMPLES_GROUPED_MATMUL_CATLASS_KERNEL_H_
