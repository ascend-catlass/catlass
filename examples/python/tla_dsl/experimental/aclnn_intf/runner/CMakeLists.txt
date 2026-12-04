# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

cmake_minimum_required(VERSION 3.16)
project(catlass_python_aclnn_runner LANGUAGES CXX)
set(CUSTOM_OPP_PATH "" CACHE PATH "Installed vendors/catlass_python directory")
if(NOT EXISTS "${CUSTOM_OPP_PATH}/op_api/include/aclnn_catlass_python_basic_matmul.h")
    message(FATAL_ERROR "Set CUSTOM_OPP_PATH to the installed vendors/catlass_python directory")
endif()
add_executable(run_catlass_python_basic_matmul run_catlass_python_basic_matmul.cpp)
target_compile_features(run_catlass_python_basic_matmul PRIVATE cxx_std_17)
target_include_directories(run_catlass_python_basic_matmul PRIVATE
    $ENV{ASCEND_HOME_PATH}/include
    ${CUSTOM_OPP_PATH}/op_api/include
)
target_link_directories(run_catlass_python_basic_matmul PRIVATE
    $ENV{ASCEND_HOME_PATH}/lib64
    ${CUSTOM_OPP_PATH}/op_api/lib
)
target_link_libraries(run_catlass_python_basic_matmul PRIVATE cust_opapi nnopbase ascendcl)
