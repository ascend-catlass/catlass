# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
# BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See the License
# root for the full text of the License.

set_source_files_properties(ascend950_mamba_ssd.cpp PROPERTIES LANGUAGE ASC)
add_kernel(
    NAME ascend950_mamba_ssd
    NPU_ARCH_LIST 3510
    KERNEL_TYPE prebuilt
    ascend950_mamba_ssd.cpp
)
foreach(_SUFFIX "" "_ms")
    set(_TARGET catlass_kernel_3510_ascend950_mamba_ssd${_SUFFIX})
    if(TARGET ${_TARGET})
        target_include_directories(${_TARGET} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/../../include
            ${CATLASS_DIR}/examples/108_ascend950_mamba_ssd
        )
        target_compile_options(${_TARGET} PRIVATE
            "SHELL:$<$<COMPILE_LANGUAGE:ASC>:-mllvm -cce-aicore-record-overflow=true>"
            "SHELL:$<$<COMPILE_LANGUAGE:ASC>:-mllvm -cce-aicore-dcci-insert-for-scalar=false>"
        )
    endif()
endforeach()
