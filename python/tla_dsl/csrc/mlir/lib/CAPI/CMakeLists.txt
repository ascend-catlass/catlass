# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

add_mlir_public_c_api_library(TlaCAPI
  Dialect/Tla.cpp
  DISABLE_INSTALL
  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/catlass-c
  PARTIAL_SOURCES_INTENDED
  DEPENDS
  TlaTblgen
  LINK_LIBS PUBLIC
  MLIRCAPIIR
)

target_include_directories(obj.TlaCAPI
  PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${MLIR_INCLUDE_DIRS}
)
set_target_properties(obj.TlaCAPI PROPERTIES
  POSITION_INDEPENDENT_CODE ON
)
