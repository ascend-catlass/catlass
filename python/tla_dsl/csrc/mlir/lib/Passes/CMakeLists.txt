# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

add_library(TlaPasses
  PassRegistry.cpp
  TlaLowerDebugPrintPass.cpp
  TlaLowerScalarOpsPass.cpp
  TlaLowerFuncPass.cpp
  TlaInsertAutoMutexPass.cpp
  TlaLowerRmemPass.cpp
  TlaLowerScalarAccessPass.cpp
  TlaSplitMixedFuncPass.cpp
  TlaLowerTensorDescPass.cpp
  TlaTensorDescDerivation.cpp
  TlaTensorDescriptor.cpp
  TlaLowerBlockIdxPass.cpp
  TlaScratchAllocation.cpp
  TlaLowerPtrPass.cpp
  TlaLowerExternCallPass.cpp
  TlaLowerMutexToStdPass.cpp
  TlaFinalizeMemrefPass.cpp
  TlaCubeRegionPass.cpp
  TlaTensorToMemref.cpp
  TlaLowerFlagBarrierToHivmPass.cpp
  TlaPrologueEpiloguePass.cpp
  TlaLowerProfilingPass.cpp
  TlaLowerAVEToRegbaseIntrinsPass.cpp
  TlaLowerControlFlowPass.cpp
  TlaLowerDoubleVlControlFlowPass.cpp
  TlaVectorRegionCommon.cpp
  TlaUnalignUregPass.cpp
  TlaVectorRegionSimdPass.cpp
  TlaVectorRegionSimtPass.cpp
  TlaSimtWarpLowering.cpp
  ../Dialect/Tla/IR/TlaDialect.cpp
  ../Dialect/Tla/IR/TlaAttrs.cpp
  ../Dialect/Tla/IR/TlaOps.cpp
)
add_dependencies(TlaPasses TlaTblgen)
set_target_properties(TlaPasses PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(TlaPasses PUBLIC
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_BINARY_DIR}/tblgen
  ${MLIR_INCLUDE_DIRS}
)
target_link_libraries(TlaPasses PUBLIC -Wl,--start-group ${CATLASS_DSL_HIVM_REQUIRED_LIBS} -Wl,--end-group)
target_link_libraries(TlaPasses
  PUBLIC
    MLIRIR
    MLIRPass
    MLIRTransforms
    MLIRTransformUtils
    MLIRDialect
    MLIRSupport
    MLIRFuncDialect
    MLIRArithDialect
    MLIRArithTransforms
    MLIRControlFlowDialect
    MLIRAffineToStandard
    MLIRAffineTransforms
    MLIRSCFDialect
    MLIRSCFTransforms
    MLIRFuncTransforms
    MLIRDestinationStyleOpInterface
    MLIRLinalgDialect
    MLIRMathDialect
    MLIRMemRefDialect
    MLIRMemRefTransforms
    MLIRBufferizationTransforms
    MLIRMeshDialect
    MLIRSideEffectInterfaces
    MLIRTensorDialect
    MLIRViewLikeInterface
    MLIRMemRefUtils
    MLIRDLTIDialect
    MLIRDataLayoutInterfaces
    MLIRLLVMCommonConversion
    MLIRConvertToLLVMInterface
    MLIRLLVMDialect
    MLIRSCFToControlFlow
)

add_executable(tla_print_tensor_lowering_type_mapping_test EXCLUDE_FROM_ALL
  ${PROJECT_SOURCE_DIR}/tests/PrintTensorLoweringTypeMappingTest.cpp
)
target_include_directories(tla_print_tensor_lowering_type_mapping_test PRIVATE
  ${PROJECT_SOURCE_DIR}/lib
)
target_link_libraries(tla_print_tensor_lowering_type_mapping_test PRIVATE
  TlaPasses
)

add_executable(tla_debug_print_lowering_type_mapping_test EXCLUDE_FROM_ALL
  ${PROJECT_SOURCE_DIR}/tests/DebugPrintLoweringTypeMappingTest.cpp
)
target_include_directories(tla_debug_print_lowering_type_mapping_test PRIVATE
  ${PROJECT_SOURCE_DIR}/lib
)
target_link_libraries(tla_debug_print_lowering_type_mapping_test PRIVATE
  TlaPasses
)
