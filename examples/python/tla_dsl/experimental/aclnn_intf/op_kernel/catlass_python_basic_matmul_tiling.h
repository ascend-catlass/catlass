/* -------------------------------------------------------------------------
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ------------------------------------------------------------------------- */

#ifndef CATLASS_PYTHON_BASIC_MATMUL_TILING_H
#define CATLASS_PYTHON_BASIC_MATMUL_TILING_H
#include <cstdint>

// Device-side Int32 loads use these fields in exactly this order.
struct CatlassPythonBasicMatmulTilingData {
    int32_t m;
    int32_t n;
    int32_t k;
};

#endif // CATLASS_PYTHON_BASIC_MATMUL_TILING_H
