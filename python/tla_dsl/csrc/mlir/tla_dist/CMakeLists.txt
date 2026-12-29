# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

execute_process(
  COMMAND "${Python3_EXECUTABLE}" -c
    "import importlib.util; from pathlib import Path; spec = importlib.util.find_spec('shmem'); print(Path(spec.origin).parent if spec and spec.origin else '')"
  OUTPUT_VARIABLE CATLASS_DSL_SHMEM_PACKAGE_ROOT
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE CATLASS_DSL_SHMEM_RESULT
)
if(CATLASS_DSL_SHMEM_RESULT OR NOT CATLASS_DSL_SHMEM_PACKAGE_ROOT)
  message(FATAL_ERROR
    "Distributed support requires the installed cann-shmem package. Install the "
    "CATLASS Python dependencies declared in pyproject.toml or requirements.txt.")
endif()
foreach(shmem_directory IN ITEMS include src/device src/device_simt src/host_device)
  if(NOT IS_DIRECTORY "${CATLASS_DSL_SHMEM_PACKAGE_ROOT}/${shmem_directory}")
    message(FATAL_ERROR
      "The installed cann-shmem package is missing ${shmem_directory}; "
      "distributed support requires a complete package. Reinstall the CATLASS Python dependencies.")
  endif()
endforeach()
if(NOT EXISTS "${CATLASS_DSL_SHMEM_PACKAGE_ROOT}/include/shmem.h")
  message(FATAL_ERROR
    "The installed cann-shmem package is missing include/shmem.h; distributed support "
    "requires a complete package. Reinstall the CATLASS Python dependencies.")
endif()

set(dist_td_dir "${CMAKE_CURRENT_SOURCE_DIR}/include/Dialect/TlaDist/IR")
set(dist_gen_dir "${CMAKE_CURRENT_BINARY_DIR}/tblgen/tla_dist")
add_custom_command(
  OUTPUT "${dist_gen_dir}/Ops.h.inc" "${dist_gen_dir}/Ops.cpp.inc"
  COMMAND ${CMAKE_COMMAND} -E make_directory "${dist_gen_dir}"
  COMMAND ${METAPASSES_TBLGEN_EXE} --gen-op-decls "${dist_td_dir}/TlaDistOps.td"
          ${METAPASSES_TBLGEN_INCLUDE_FLAGS} -I "${CMAKE_CURRENT_SOURCE_DIR}/include" -o "${dist_gen_dir}/Ops.h.inc"
  COMMAND ${METAPASSES_TBLGEN_EXE} --gen-op-defs "${dist_td_dir}/TlaDistOps.td"
          ${METAPASSES_TBLGEN_INCLUDE_FLAGS} -I "${CMAKE_CURRENT_SOURCE_DIR}/include" -o "${dist_gen_dir}/Ops.cpp.inc"
  DEPENDS "${dist_td_dir}/TlaDistOps.td" "${dist_td_dir}/TlaDistDialect.td"
  VERBATIM
)

set(rma_types "${TLA_REPO_ROOT}/catlass/tla_dist/_rma_types.py")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${rma_types}")
execute_process(COMMAND "${Python3_EXECUTABLE}" "${rma_types}"
  OUTPUT_VARIABLE rma_entries COMMAND_ERROR_IS_FATAL ANY)
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/RemoteCopyTypes.inc" CONTENT "${rma_entries}")

add_library(TlaDistPasses OBJECT
  "${dist_gen_dir}/Ops.h.inc" "${dist_gen_dir}/Ops.cpp.inc"
  lib/Dialect/TlaDist/IR/TlaDistDialect.cpp
  lib/Dialect/TlaDist/IR/TlaDistOps.cpp
  lib/Passes/TlaDistLowerCommPass.cpp
  lib/Tools/TlaDistCompilePipeline.cpp
)
set_target_properties(TlaDistPasses PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(TlaDistPasses
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/tblgen"
          "${METAPASSES_TBLGEN_OUTPUT_DIR}"
          "${CATLASS_DSL_SHMEM_PACKAGE_ROOT}/include" "${ASCEND_HOME_PATH}/include"
)
add_dependencies(TlaDistPasses TlaTblgen)

# The CLI supplies its static TLA libraries. In Python, resolve the same
# symbols from the typed bridge's shared library to avoid duplicate MLIR state.
Python3_add_library(_pipeline MODULE lib/Tools/PythonExtension.cpp WITH_SOABI)
target_link_libraries(_pipeline PRIVATE TlaDistPasses ${CATLASS_DSL_MLIR_PYTHON_CAPI_LIBRARY})
add_dependencies(_pipeline CatlassAggregateCAPI)
set_target_properties(_pipeline PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CATLASS_DSL_PYTHON_PACKAGE_OUTPUT_DIR}/tla_dist"
  INSTALL_RPATH "\$ORIGIN/../_mlir/_mlir_libs"
  BUILD_WITH_INSTALL_RPATH ON
)
install(TARGETS _pipeline LIBRARY DESTINATION catlass/tla_dist COMPONENT catlass_wheel)
# The device compiler uses the same type table as the lowering pass.
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/RemoteCopyTypes.inc"
  DESTINATION catlass/tla_dist COMPONENT catlass_wheel)
install(DIRECTORY bc/Vector DESTINATION catlass/csrc/mlir/tla_dist/bc COMPONENT catlass_wheel
  FILES_MATCHING PATTERN "*.cpp")
