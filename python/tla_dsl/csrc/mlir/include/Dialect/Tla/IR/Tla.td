/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

//===----------------------------------------------------------------------===//
// The Tla dialect.
//
// This file is the single entry point mlir-tblgen is run on; it only pulls in
// the pieces below, in dependency order. Add new definitions to the matching
// file, and list any new file here *and* in TLA_TD_SOURCES in
// csrc/mlir/CMakeLists.txt.
//===----------------------------------------------------------------------===//

include "Dialect/Tla/IR/TlaBase.td"
include "Dialect/Tla/IR/TlaEnums.td"
include "Dialect/Tla/IR/TlaTypes.td"
include "Dialect/Tla/IR/TlaRegionOps.td"
include "Dialect/Tla/IR/TlaArchOps.td"
include "Dialect/Tla/IR/TlaScalarOps.td"
include "Dialect/Tla/IR/TlaStructureOps.td"
include "Dialect/Tla/IR/TlaTensorOps.td"
include "Dialect/Tla/IR/TlaMemoryOps.td"
include "Dialect/Tla/IR/TlaSyncOps.td"
include "Dialect/Tla/IR/TlaCubeOps.td"
include "Dialect/Tla/IR/TlaSimdOps.td"
include "Dialect/Tla/IR/TlaSimtOps.td"
