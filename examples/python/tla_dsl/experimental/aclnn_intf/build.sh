#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -euo pipefail
: "${ASCEND_HOME_PATH:?Source the CANN toolkit set_env.sh first}"
script_path=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

# The project carries its own copy of the CMake helper in ./cmake.
helper="$script_path/cmake/CatlassAclnn.cmake"
[ -f "$helper" ] || { echo "missing $helper" >&2; exit 1; }

cmake -S "$script_path" -B "$script_path/build_out" \
    -DCMAKE_BUILD_TYPE=Release \
    -DENABLE_SOURCE_PACKAGE=False \
    -DENABLE_BINARY_PACKAGE=True \
    -DASCEND_COMPUTE_UNIT=ascend950 \
    -DENABLE_TEST=True \
    -Dvendor_name=catlass_python \
    -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH" \
    -DASCEND_PYTHON_EXECUTABLE=python3 \
    -DCMAKE_INSTALL_PREFIX="$script_path/build_out" \
    -DENABLE_CROSS_COMPILE=False \
    -DCMAKE_CROSS_PLATFORM_COMPILER=/usr/bin/aarch64-linux-gnu-g++ \
    -DASCEND_PACK_SHARED_LIBRARY=False
cmake --build "$script_path/build_out" --target binary package --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
