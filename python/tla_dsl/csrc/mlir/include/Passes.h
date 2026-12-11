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

#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

namespace tla {

std::unique_ptr<mlir::Pass> createTlaLowerDebugPrintPass();
std::unique_ptr<mlir::Pass> createTlaLowerPtrPass();
std::unique_ptr<mlir::Pass> createTlaLowerExternCallPass();
std::unique_ptr<mlir::Pass> createTlaCubeRegionPass();
std::unique_ptr<mlir::Pass> createTlaFinalizeMemrefPass();
std::unique_ptr<mlir::Pass> createTlaLowerFlagBarrierToHivmPass();
std::unique_ptr<mlir::Pass> createTlaLowerFuncPass();
std::unique_ptr<mlir::Pass> createTlaInsertAutoMutexPass();
std::unique_ptr<mlir::Pass> createTlaLowerRmemPass();
std::unique_ptr<mlir::Pass> createTlaLowerScalarAccessPass();
std::unique_ptr<mlir::Pass> createTlaLowerScalarOpsPass();
std::unique_ptr<mlir::Pass> createTlaSplitMixedFuncPass();
std::unique_ptr<mlir::Pass> createTlaLowerTensorDescPass();
std::unique_ptr<mlir::Pass> createTlaLowerBlockIdxPass();
std::unique_ptr<mlir::Pass> createTlaPrologueEpiloguePass();
std::unique_ptr<mlir::Pass> createTlaLowerProfilingPass();
std::unique_ptr<mlir::Pass> createTlaLowerAVEToRegbaseIntrinsPass();

void registerTlaPasses();
void buildTlaPipeline(mlir::OpPassManager& pm);

} // namespace tla
