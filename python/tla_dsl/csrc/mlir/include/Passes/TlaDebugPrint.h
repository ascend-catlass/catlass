/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "Dialect/Tla/IR/TlaOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"

namespace tla {
mlir::LogicalResult lowerSimtPrints(mlir::func::FuncOp function, mlir::Value workspace);
mlir::BlockArgument getOrAppendSimtPrintWorkspaceArg(mlir::func::FuncOp function);
// Reserve formats before the UB scratch global and dynamic base are finalized.
mlir::FailureOr<uint64_t> reserveVfPrintFormats(mlir::ModuleOp module, uint64_t staticBytes);
mlir::BlockArgument getOrAppendDebugPrintWorkspaceArg(mlir::func::FuncOp function);
mlir::LogicalResult lowerVfScalarPrint(mlir::OpBuilder& builder, DebugPrintOp op, mlir::ValueRange values);
void emitVfDebugBoundary(
    mlir::OpBuilder& builder, mlir::Location loc, mlir::ModuleOp module, mlir::Value workspace, bool begin);
} // namespace tla
