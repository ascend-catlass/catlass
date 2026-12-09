#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Generate CMakeLists.txt for a JIT kernel directory.

Usage: python gen_cmake.py <nn> <name>
"""

import sys


CMAKE_TEMPLATE = """add_kernel(NAME {name}
    NPU_ARCH_LIST 2201
    KERNEL_TYPE jit
    ${{CMAKE_CURRENT_SOURCE_DIR}}/{name}.cpp
    TEMPLATE ${{CMAKE_CURRENT_SOURCE_DIR}}/{name}_impl.cpp)
"""


def main():
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} <nn> <name>")
        sys.exit(1)

    nn = sys.argv[1]
    name = sys.argv[2]
    print(CMAKE_TEMPLATE.format(name=name))


if __name__ == "__main__":
    main()
