# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

add_library(TlaCompilePipeline CompilePipeline.cpp HivmcCompile.cpp)
set_target_properties(TlaCompilePipeline PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(TlaCompilePipeline PUBLIC
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_BINARY_DIR}/tblgen
  ${MLIR_INCLUDE_DIRS}
)
target_link_libraries(TlaCompilePipeline
  PUBLIC
    TlaPasses
    MLIRIR
    MLIRPass
    MLIRSupport
    MLIRFuncDialect
    MLIRArithDialect
    MLIRControlFlowDialect
    MLIRSCFDialect
    MLIRMemRefDialect
    MLIRMemRefTransforms
    MLIRLLVMDialect
    MLIRTargetLLVMIRExport
    MLIRToLLVMIRTranslationRegistration
    MLIRFuncToLLVM
    MLIRArithToLLVM
    MLIRMemRefToLLVM
    MLIRConvertToLLVMPass
    MLIRReconcileUnrealizedCasts
)

# In-process Tla TypeDef construction/accessors for Python frontend descriptors.
Python3_add_library(_tla_type_bridge_native MODULE TypeBridge.cpp WITH_SOABI)
target_include_directories(_tla_type_bridge_native PRIVATE
  ${MLIR_INCLUDE_DIRS}
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_BINARY_DIR}/tblgen
  ${Python3_INCLUDE_DIRS}
  ${CATLASS_DSL_PYBIND11_INCLUDE_DIRS}
)
target_link_libraries(_tla_type_bridge_native PRIVATE
  Python3::Module
  CatlassAggregateCAPI
)
target_compile_options(_tla_type_bridge_native PRIVATE
  $<$<CXX_COMPILER_ID:GNU>:-Wno-attributes>
)
if(pybind11_FOUND)
  target_link_libraries(_tla_type_bridge_native PRIVATE pybind11::headers)
endif()
add_dependencies(_tla_type_bridge_native TlaCompilePipeline TlaPasses)
set_target_properties(_tla_type_bridge_native PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY ${CATLASS_DSL_PYTHON_PACKAGE_OUTPUT_DIR}
  BUILD_RPATH "\$ORIGIN/_mlir/_mlir_libs"
  INSTALL_RPATH "\$ORIGIN/_mlir/_mlir_libs"
  BUILD_WITH_INSTALL_RPATH ON
)

# The runtime imports the profiling module on demand and loads libprofapi dynamically.
Python3_add_library(_tla_op_profiling MODULE
  ${PROJECT_SOURCE_DIR}/../runtime/op_profiler.cpp WITH_SOABI
)
target_include_directories(_tla_op_profiling PRIVATE
  ${ASCEND_HOME_PATH}/include
  ${ASCEND_HOME_PATH}/pkg_inc
  ${CATLASS_DSL_PYBIND11_INCLUDE_DIRS}
)
if(pybind11_FOUND)
  target_link_libraries(_tla_op_profiling PRIVATE pybind11::headers)
endif()
target_link_libraries(_tla_op_profiling PRIVATE ${CMAKE_DL_LIBS})
set_target_properties(_tla_op_profiling PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY ${CATLASS_DSL_PYTHON_PACKAGE_OUTPUT_DIR}
)

# Install into the cmake install prefix so setup.py can copy to the wheel
# from a single location (build→install→wheel pattern).
install(
  TARGETS _tla_type_bridge_native _tla_op_profiling
  LIBRARY DESTINATION catlass
  COMPONENT catlass_wheel
)
