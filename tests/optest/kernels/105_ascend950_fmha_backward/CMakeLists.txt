# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# example 105_ascend950_fmha_backward: the device kernel (fab_kernel.hpp) and the
# host tiling (fab_tiling.h) are consumed straight from the example directory -
# no local copies - so the optest build always compiles the single source of
# truth and can never drift from examples/105_ascend950_fmha_backward.
set(_FAB_EXAMPLE_DIR ${CATLASS_DIR}/examples/105_ascend950_fmha_backward)

set(_FAB_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/ascend950_fmha_backward.cpp
)
set_source_files_properties(${_FAB_SOURCES} PROPERTIES LANGUAGE ASC)

# dav-3510 msSanitizer is incompatible with the mixed host/device translation unit
# in this kernel (same constraint as 49_ascend950_flash_attention_infer).
add_kernel(
    NAME ascend950_fmha_backward
    KERNEL_TYPE prebuilt
    NPU_ARCH_LIST 3510
    SKIP_MS_BUILD
    ${_FAB_SOURCES}
)

foreach(_SRC ${_FAB_SOURCES})
    foreach(_ARCH 3510)
        set(_LIB_NAME "catlass_kernel_${_ARCH}_ascend950_fmha_backward")
        if(TARGET ${_LIB_NAME})
            # Same ASC flags as the example build (examples/CMakeLists.txt).
            target_compile_options(${_LIB_NAME} PRIVATE
                "SHELL:$<$<COMPILE_LANGUAGE:ASC>:-mllvm -cce-aicore-record-overflow=true>"
                "SHELL:$<$<COMPILE_LANGUAGE:ASC>:-mllvm -cce-aicore-dcci-insert-for-scalar=false>"
            )
            target_include_directories(${_LIB_NAME} PRIVATE
                ${_FAB_EXAMPLE_DIR}
                ${CMAKE_CURRENT_SOURCE_DIR}
                ${CMAKE_CURRENT_SOURCE_DIR}/../../include
            )
        endif()
    endforeach()
endforeach()
