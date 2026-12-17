# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set_source_files_properties(fp8_mx_grouped_matmul_finalize_routing.cpp PROPERTIES LANGUAGE ASC)
catlass_example_add_executable(71_ascend950_fp8_mx_grouped_matmul_finalize_routing mix fp8_mx_grouped_matmul_finalize_routing.cpp)
target_compile_definitions(71_ascend950_fp8_mx_grouped_matmul_finalize_routing PRIVATE L2_CACHE_HINT)

set_source_files_properties(fp8_mx_grouped_matmul_finalize_routing_no_deter.cpp PROPERTIES LANGUAGE ASC)
catlass_example_add_executable(71_ascend950_fp8_mx_grouped_matmul_finalize_routing_no_deter mix fp8_mx_grouped_matmul_finalize_routing_no_deter.cpp)
target_compile_definitions(71_ascend950_fp8_mx_grouped_matmul_finalize_routing_no_deter PRIVATE L2_CACHE_HINT)
