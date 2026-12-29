# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set_source_files_properties(test_self_contained_includes.cpp PROPERTIES LANGUAGE ASC)
add_custom_target(test_self_contained_includes)

include_directories(${CATLASS_INCLUDE_DIR})
file(GLOB_RECURSE CATLASS_HEADERS ${CATLASS_INCLUDE_DIR}/**/*.hpp)
list(FILTER CATLASS_HEADERS EXCLUDE REGEX "block")
set(ARCH_CONFIGS
    "2201\;atlasa2"
    "3510\;ascend950"
    "3511\;ascend950nx"
    "3512\;ascend950nx"
)

foreach(ARCH_CONFIG ${ARCH_CONFIGS})
    string(REPLACE ";" " " ARCH_CONFIG_STR ${ARCH_CONFIG})

    list(GET ARCH_CONFIG 0 NPU_ARCH)
    list(GET ARCH_CONFIG 1 CATLASS_ARCH_TAG)

    if(CATLASS_ARCH STREQUAL ${NPU_ARCH})
        add_compile_options("--npu-arch=dav-${NPU_ARCH}")
        add_compile_definitions(CATLASS_ARCH=${NPU_ARCH})
    else()
        list(FILTER CATLASS_HEADERS EXCLUDE REGEX ${CATLASS_ARCH_TAG})
    endif()
endforeach()

# EVG (epilogue/fusion) is Ascend950-only; skip on Atlas A2 and Atlas A3 UT.
if(NOT CATLASS_ARCH STREQUAL "3510")
    list(FILTER CATLASS_HEADERS EXCLUDE REGEX "epilogue/fusion")
endif()

# non-tla tile components of ascend950 is not ready, gemv and conv do not work.
if(CATLASS_ARCH STREQUAL "3510")
    list(FILTER CATLASS_HEADERS EXCLUDE REGEX "gemv")
    list(FILTER CATLASS_HEADERS EXCLUDE REGEX "conv")
endif()

foreach(CATLASS_HEADER ${CATLASS_HEADERS})
    file(RELATIVE_PATH REL_CATLASS_HEADER ${CATLASS_INCLUDE_DIR} ${CATLASS_HEADER})
    string(REPLACE "/" "_" TEST_TARGET ${REL_CATLASS_HEADER})
    string(REPLACE "." "_" TEST_TARGET ${TEST_TARGET})
    add_library(${TEST_TARGET} OBJECT test_self_contained_includes.cpp)
    target_compile_definitions(${TEST_TARGET} PRIVATE CATLASS_TEST_HEADER=${REL_CATLASS_HEADER})
    add_dependencies(test_self_contained_includes ${TEST_TARGET})

    # install(TARGETS ${TEST_TARGET} DESTINATION obj COMPONENT catlass_test_self_contained_includes)
endforeach()

# Block headers are excluded from the sweep above. The XFAI combine-scale header must still be
# independently includable (issue #1416): it may not name a split-KV tiling type that only exists
# in the caller's TilingData.
add_library(self_contained_epilogue_block_epilogue_xfai_combine_scale OBJECT test_self_contained_includes.cpp)
target_compile_definitions(self_contained_epilogue_block_epilogue_xfai_combine_scale PRIVATE
    CATLASS_TEST_HEADER=catlass/epilogue/block/block_epilogue_xfai_combine_scale.hpp)
add_dependencies(test_self_contained_includes self_contained_epilogue_block_epilogue_xfai_combine_scale)

# No 3511/3512 toolchain in CI: the 3511/3512 entries only keep ascend950nx out of the 2201/3510 sweeps.
# gemm/tile/ascend950nx headers are instead checked for self-containment on the dav-3510 toolchain with
# CATLASS_ARCH overridden to each of 3511 and 3512.
if(CATLASS_ARCH STREQUAL "3510")
    file(GLOB CATLASS_950NX_HEADERS ${CATLASS_INCLUDE_DIR}/gemm/tile/ascend950nx/*.hpp)
    foreach(CATLASS_HEADER ${CATLASS_950NX_HEADERS})
        file(RELATIVE_PATH REL_CATLASS_HEADER ${CATLASS_INCLUDE_DIR} ${CATLASS_HEADER})
        string(REPLACE "/" "_" TEST_TARGET ${REL_CATLASS_HEADER})
        string(REPLACE "." "_" TEST_TARGET ${TEST_TARGET})
        foreach(NPU_ARCH_OVERRIDE 3511 3512)
            add_library(${TEST_TARGET}_${NPU_ARCH_OVERRIDE} OBJECT test_self_contained_includes.cpp)
            target_compile_definitions(${TEST_TARGET}_${NPU_ARCH_OVERRIDE} PRIVATE
                CATLASS_ARCH=${NPU_ARCH_OVERRIDE} CATLASS_TEST_HEADER=${REL_CATLASS_HEADER})
            target_compile_options(${TEST_TARGET}_${NPU_ARCH_OVERRIDE} PRIVATE -Wno-macro-redefined)
            add_dependencies(test_self_contained_includes ${TEST_TARGET}_${NPU_ARCH_OVERRIDE})
        endforeach()
    endforeach()
endif()
