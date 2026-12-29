// -----------------------------------------------------------------------------------------------------------
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include <cstdint>

// Keep the native profiler independent of the ACL headers.
constexpr int32_t ACL_DT_UNDEFINED = -1;

constexpr uint32_t ACL_FORMAT_ND = 2;
constexpr uint32_t ACL_FORMAT_FRACTAL_Z = 4;
constexpr uint32_t ACL_FORMAT_FRACTAL_NZ = 29;
constexpr uint32_t ACL_FORMAT_FRACTAL_NZ_C0_2 = 52;
