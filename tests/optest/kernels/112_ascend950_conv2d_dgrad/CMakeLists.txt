# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set(DGRAD_SOURCE "${CATLASS_DIR}/examples/112_ascend950_conv2d_dgrad/conv2d_dgrad.cpp")
set_source_files_properties(${DGRAD_SOURCE} PROPERTIES LANGUAGE ASC)
add_kernel(NAME ascend950_conv2d_dgrad NPU_ARCH_LIST 3510 KERNEL_TYPE prebuilt conv2d_dgrad.cpp ${DGRAD_SOURCE})
foreach(TARGET_NAME IN ITEMS catlass_kernel_3510_ascend950_conv2d_dgrad catlass_kernel_3510_ascend950_conv2d_dgrad_ms)
    if(TARGET ${TARGET_NAME})
        target_compile_definitions(${TARGET_NAME} PRIVATE CATLASS_DGRAD_LIBRARY_ONLY=1)
        target_include_directories(${TARGET_NAME} PRIVATE "${CATLASS_DIR}/examples/common"
            "${CATLASS_DIR}/examples/112_ascend950_conv2d_dgrad" "${ASCEND_HOME_PATH}/include/aclnn")
    endif()
endforeach()
