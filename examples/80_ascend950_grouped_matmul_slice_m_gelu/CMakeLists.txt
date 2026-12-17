# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set_source_files_properties(ascend950_grouped_matmul_slice_m_gelu.cpp PROPERTIES LANGUAGE ASC)
catlass_example_add_executable(80_ascend950_grouped_matmul_slice_m_gelu mix ascend950_grouped_matmul_slice_m_gelu.cpp)
target_compile_definitions(80_ascend950_grouped_matmul_slice_m_gelu PRIVATE L2_CACHE_HINT)
