# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# Integrate CATLASS Python device compilation into an msopgen ACLNN operator
# project. Usage, after find_package(ASC REQUIRED):
#
#   list(APPEND CMAKE_MODULE_PATH "$ENV{CATLASS_DSL_CMAKE_DIR}")
#   include(CatlassAclnn)
#   catlass_aclnn_enable(
#       OP_TYPE     CatlassPythonBasicMatmul
#       KERNEL      ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/catlass_python_basic_matmul.py
#       FUNCTION    catlass_python_basic_matmul_1
#       TILING_BYTES 12
#       SAMPLES     address address address address address
#   )
#
# The project keeps its own kernel, Host registration, ACLNN API generation,
# indexing, and packaging. This helper only replaces the device binary
# generation step (CANN's internal ``simple_kernel_compile``) with CATLASS
# Python compilation.
#
# WARNING: ``simple_kernel_compile`` is an internal CANN interface, not a stable
# plugin API. This helper pins the argument and target contract of the CANN
# version it was verified against and fails loudly when that contract changes.

if(NOT COMMAND simple_kernel_compile)
    message(FATAL_ERROR
        "CatlassAclnn requires CANN's simple_kernel_compile build interface. "
        "Call find_package(ASC REQUIRED) before include(CatlassAclnn).")
endif()

# Verified against CANN 9.2.0; other versions may pass different arguments.
set(CATLASS_ACLNN_VERIFIED_CANN "9.2.0")

# Captured here because CMAKE_CURRENT_LIST_DIR inside a function refers to the
# caller's list file. The driver is an auxiliary script next to this module.
set(CATLASS_ACLNN_MODULE_DIR "${CMAKE_CURRENT_LIST_DIR}")

# Parsed configuration shared between the entry function and the override.
set(_CATLASS_ACLNN_OP_TYPE "" CACHE INTERNAL "CATLASS ACLNN operator type")
set(_CATLASS_ACLNN_KERNEL "" CACHE INTERNAL "CATLASS ACLNN kernel source")
set(_CATLASS_ACLNN_FUNCTION "" CACHE INTERNAL "CATLASS ACLNN kernel function")
set(_CATLASS_ACLNN_TILING_BYTES "" CACHE INTERNAL "CATLASS ACLNN tiling size")
set(_CATLASS_ACLNN_TILING_KEY "1" CACHE INTERNAL "CATLASS ACLNN tiling key")
set(_CATLASS_ACLNN_SAMPLES "" CACHE INTERNAL "CATLASS ACLNN compile samples")
set(_CATLASS_ACLNN_NPU_ARCH "3510" CACHE INTERNAL "CATLASS ACLNN npu arch")
set(_CATLASS_ACLNN_ENABLED "FALSE" CACHE INTERNAL "CATLASS ACLNN enabled")

function(_catlass_aclnn_find_python)
    if(DEFINED CATLASS_ACLNN_PYTHON AND NOT CATLASS_ACLNN_PYTHON STREQUAL "")
        return()
    endif()
    find_program(_catlass_python NAMES python3 python)
    if(NOT _catlass_python)
        message(FATAL_ERROR "CatlassAclnn could not find a Python interpreter")
    endif()
    set(CATLASS_ACLNN_PYTHON "${_catlass_python}" CACHE FILEPATH
        "Python interpreter that can import catlass" FORCE)
endfunction()

function(catlass_aclnn_enable)
    cmake_parse_arguments(CA "" "OP_TYPE;KERNEL;FUNCTION;TILING_BYTES;TILING_KEY;NPU_ARCH"
        "SAMPLES" ${ARGN})
    if(CA_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR "catlass_aclnn_enable: unexpected arguments ${CA_UNPARSED_ARGUMENTS}")
    endif()
    foreach(_required OP_TYPE KERNEL FUNCTION TILING_BYTES SAMPLES)
        if(NOT CA_${_required})
            message(FATAL_ERROR "catlass_aclnn_enable: ${_required} is required")
        endif()
    endforeach()
    if(NOT CA_KERNEL MATCHES "\\.py$")
        message(FATAL_ERROR "catlass_aclnn_enable: KERNEL must be a .py file")
    endif()
    if(ENABLE_SOURCE_PACKAGE)
        message(FATAL_ERROR
            "CatlassAclnn publishes device binaries only; set ENABLE_SOURCE_PACKAGE=False")
    endif()
    if(NOT ENABLE_BINARY_PACKAGE)
        message(FATAL_ERROR "CatlassAclnn requires ENABLE_BINARY_PACKAGE=True")
    endif()

    _catlass_aclnn_find_python()
    set(CATLASS_ACLNN_ENABLED TRUE PARENT_SCOPE)
    set(_CATLASS_ACLNN_OP_TYPE "${CA_OP_TYPE}" PARENT_SCOPE)
    set(_CATLASS_ACLNN_KERNEL "${CA_KERNEL}" PARENT_SCOPE)
    set(_CATLASS_ACLNN_FUNCTION "${CA_FUNCTION}" PARENT_SCOPE)
    set(_CATLASS_ACLNN_TILING_BYTES "${CA_TILING_BYTES}" PARENT_SCOPE)
    set(_CATLASS_ACLNN_SAMPLES "${CA_SAMPLES}" PARENT_SCOPE)
    if(CA_TILING_KEY)
        set(_CATLASS_ACLNN_TILING_KEY "${CA_TILING_KEY}" PARENT_SCOPE)
    endif()
    if(CA_NPU_ARCH)
        set(_CATLASS_ACLNN_NPU_ARCH "${CA_NPU_ARCH}" PARENT_SCOPE)
    endif()
endfunction()

# Override CANN's device generation. CANN calls this once per OpType and
# compute unit; we redirect the Ascend C compilation to CATLASS Python while
# preserving the target name, dependencies, and global registration that the
# indexing and packaging stages rely on.
function(simple_kernel_compile)
    cmake_parse_arguments(CAT ""
        "OPS_INFO;OUT_DIR;TILING_LIB;OP_TYPE;SRC;COMPUTE_UNIT;JSON_FILE;DYNAMIC_PATH;TARGET_NAME;PACKAGE_NAME"
        "OPTIONS;CONFIGS" ${ARGN})
    if(CAT_UNPARSED_ARGUMENTS OR CAT_OPTIONS OR CAT_CONFIGS)
        message(FATAL_ERROR
            "CatlassAclnn: unsupported device compiler arguments: ${ARGN}")
    endif()
    if(NOT CATLASS_ACLNN_ENABLED)
        message(FATAL_ERROR
            "CatlassAclnn: device compilation requested before catlass_aclnn_enable()")
    endif()
    if(NOT CAT_OP_TYPE STREQUAL _CATLASS_ACLNN_OP_TYPE)
        message(FATAL_ERROR
            "CatlassAclnn: project generated ${CAT_OP_TYPE} but only "
            "${_CATLASS_ACLNN_OP_TYPE} is configured")
    endif()
    if(NOT CAT_OUT_DIR OR NOT CAT_JSON_FILE OR NOT CAT_TILING_LIB
       OR NOT CAT_PACKAGE_NAME OR NOT CAT_TARGET_NAME)
        message(FATAL_ERROR
            "CatlassAclnn: CANN device compilation contract changed: ${ARGN}")
    endif()

    # The index stage derives OpType from the kernel directory name, so reuse
    # CANN's own op-file name for it.
    get_filename_component(_op_file "${CAT_SRC}" NAME_WE)
    set(_kernel_dir_name "${_op_file}")

    set(_config_file "${CMAKE_CURRENT_BINARY_DIR}/${CAT_OP_TYPE}_${CAT_COMPUTE_UNIT}_catlass.json")
    set(_samples_json "")
    if(_CATLASS_ACLNN_SAMPLES)
        foreach(_sample IN LISTS _CATLASS_ACLNN_SAMPLES)
            if(_sample STREQUAL "address")
                string(APPEND _samples_json "{\"kind\": \"address\"},")
            elseif(_sample MATCHES "^tensor:")
                # tensor:<dtype>:<shape>:<stride>, with "x"-separated ints.
                string(REPLACE ":" ";" _parts "${_sample}")
                list(GET _parts 1 _dtype)
                list(GET _parts 2 _shape)
                list(GET _parts 3 _stride)
                string(REPLACE "x" ", " _shape_list "${_shape}")
                string(REPLACE "x" ", " _stride_list "${_stride}")
                string(APPEND _samples_json
                    "{\"kind\": \"tensor\", \"dtype\": \"${_dtype}\", "
                    "\"shape\": [${_shape_list}], \"stride\": [${_stride_list}]},")
            else()
                message(FATAL_ERROR
                    "CatlassAclnn: sample must be 'address' or 'tensor:...', got ${_sample}")
            endif()
        endforeach()
        string(REGEX REPLACE ",$" "" _samples_json "${_samples_json}")
    endif()

    file(WRITE "${_config_file}"
        "{\n"
        "  \"op_type\": \"${CAT_OP_TYPE}\",\n"
        "  \"op_file\": \"${_op_file}\",\n"
        "  \"kernel_dir_name\": \"${_kernel_dir_name}\",\n"
        "  \"compute_unit\": \"${CAT_COMPUTE_UNIT}\",\n"
        "  \"kernel_module\": \"${_CATLASS_ACLNN_KERNEL}\",\n"
        "  \"kernel_function\": \"${_CATLASS_ACLNN_FUNCTION}\",\n"
        "  \"npu_arch\": \"${_CATLASS_ACLNN_NPU_ARCH}\",\n"
        "  \"tiling_bytes\": ${_CATLASS_ACLNN_TILING_BYTES},\n"
        "  \"tiling_key\": ${_CATLASS_ACLNN_TILING_KEY},\n"
        "  \"output_dir\": \"${CAT_OUT_DIR}\",\n"
        "  \"ops_info_json\": \"${CAT_JSON_FILE}\",\n"
        "  \"samples\": [${_samples_json}]\n"
        "}\n"
    )

    # Auxiliary script shipped next to this module; not part of the catlass
    # Python package namespace.
    set(_driver "${CATLASS_ACLNN_MODULE_DIR}/compile_kernel.py")
    if(NOT EXISTS "${_driver}")
        message(FATAL_ERROR "CatlassAclnn: missing helper script ${_driver}")
    endif()
    add_custom_target(${CAT_OP_TYPE}_${CAT_COMPUTE_UNIT}
        COMMAND ${CATLASS_ACLNN_PYTHON} ${_driver} --config ${_config_file}
        DEPENDS ${_config_file} ${_driver} ${_CATLASS_ACLNN_KERNEL}
        VERBATIM
    )
    add_dependencies(${CAT_OP_TYPE}_${CAT_COMPUTE_UNIT}
        ${CAT_PACKAGE_NAME}_ascendc_${CAT_TILING_LIB}
        ${CAT_TARGET_NAME}_ops_info_gen_${CAT_COMPUTE_UNIT}
    )
    set_property(GLOBAL APPEND PROPERTY
        ${CAT_TARGET_NAME}_ASCENDC_KERNEL_TARGETS_${CAT_COMPUTE_UNIT}
        ${CAT_OP_TYPE}_${CAT_COMPUTE_UNIT}
    )
endfunction()
