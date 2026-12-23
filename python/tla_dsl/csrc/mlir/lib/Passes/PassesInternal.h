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

#include <functional>
#include <memory>
#include <string>

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/StringRef.h"

namespace tla {

inline constexpr llvm::StringLiteral kSimtLoopAnnotationAttrName = "tla.simt_loop_annotation";

void registerTlaLowerDebugPrintPass();
void registerTlaLowerScalarOpsPass();
void registerTlaLowerFuncPass();
void registerTlaInsertAutoMutexPass();
void registerTlaLowerRmemPass();
void registerTlaLowerScalarAccessPass();
void registerTlaSplitMixedFuncPass();
void registerTlaLowerTensorDescPass();
void registerTlaLowerBlockIdxPass();
void registerTlaVectorRegionSimdPass();
void registerTlaVectorRegionSimtPass();
void registerTlaUnalignUregPass();
void registerTlaLowerFlagBarrierToHivmPass();
void registerTlaLowerPtrPass();
void registerTlaLowerExternCallPass();
void registerTlaLowerMutexToStdPass();
void registerTlaCubeRegionPass();
void registerTlaFinalizeMemrefPass();
void registerTlaPrologueEpiloguePass();
void registerTlaLowerProfilingPass();
void registerTlaLowerAVEToRegbaseIntrinsPass();
void registerTlaLowerControlFlowPass();
void registerTlaLowerDoubleVlControlFlowPass();

std::unique_ptr<mlir::Pass> createTlaVectorRegionSimdPass();
std::unique_ptr<mlir::Pass> createTlaVectorRegionSimtPass();
std::unique_ptr<mlir::Pass> createTlaUnalignUregPass();
std::unique_ptr<mlir::Pass> createTlaLowerMutexToStdPass();
std::unique_ptr<mlir::Pass> createTlaLowerAVEToRegbaseIntrinsPass();
std::unique_ptr<mlir::Pass> createTlaLowerControlFlowPass();
std::unique_ptr<mlir::Pass> createTlaLowerDoubleVlControlFlowPass();
mlir::FailureOr<llvm::StringRef> getPrintTensorHelperSuffix(mlir::Type elementType, std::string& diagnostic);

enum class DebugPrintPlacement
{
    Cube,
    Vector,
    Invalid,
};

struct DebugPrintHelperSpec {
    llvm::StringRef callee;
};

mlir::FailureOr<DebugPrintHelperSpec> getDebugPrintHelperSpec(
    mlir::Type type, DebugPrintPlacement placement, std::string& diagnostic);
mlir::LogicalResult lowerTlaMutexToStd(
    mlir::ModuleOp module, std::function<mlir::Value(mlir::Operation*, int64_t, unsigned)> getOrCreateConstant);

} // namespace tla
