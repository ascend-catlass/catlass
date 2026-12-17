# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set_source_files_properties(fp8_mx_batch_matmul.cpp PROPERTIES LANGUAGE ASC)
catlass_example_add_executable(58_ascend950_fp8_mx_batch_matmul cube fp8_mx_batch_matmul.cpp)
target_compile_definitions(58_ascend950_fp8_mx_batch_matmul PRIVATE L2_CACHE_HINT)

set_source_files_properties(fp4_mx_batch_matmul.cpp PROPERTIES LANGUAGE ASC)
catlass_example_add_executable(58_ascend950_fp4_mx_batch_matmul cube fp4_mx_batch_matmul.cpp)
target_compile_definitions(58_ascend950_fp4_mx_batch_matmul PRIVATE L2_CACHE_HINT)
