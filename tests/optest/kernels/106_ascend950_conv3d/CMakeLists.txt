# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
# BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
# the software repository for the full text of the License.

set_source_files_properties(conv3d.cpp PROPERTIES LANGUAGE ASC)
add_kernel(NAME ascend950_conv3d NPU_ARCH_LIST 3510 KERNEL_TYPE prebuilt conv3d.cpp)
foreach(_SUFFIX "" "_ms")
    if(TARGET catlass_kernel_3510_ascend950_conv3d${_SUFFIX})
        target_compile_definitions(catlass_kernel_3510_ascend950_conv3d${_SUFFIX} PRIVATE TILING_KEY_VAR)
    endif()
endforeach()
