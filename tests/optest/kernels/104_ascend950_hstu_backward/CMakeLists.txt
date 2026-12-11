# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set_source_files_properties(ascend950_hstu_backward.cpp PROPERTIES LANGUAGE ASC)
add_kernel(
    NAME ascend950_hstu_backward
    KERNEL_TYPE prebuilt
    NPU_ARCH_LIST 3510
    SKIP_MS_BUILD
    ascend950_hstu_backward.cpp
)

if(TARGET catlass_kernel_3510_ascend950_hstu_backward)
    target_include_directories(catlass_kernel_3510_ascend950_hstu_backward PRIVATE
        ${CATLASS_DIR}/examples/104_ascend950_hstu_backward
    )
endif()
