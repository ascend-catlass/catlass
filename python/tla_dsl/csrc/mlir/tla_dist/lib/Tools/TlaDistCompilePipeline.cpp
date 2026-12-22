// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "Tools/TlaDistCompilePipeline.h"
#include "Dialect/TlaDist/IR/TlaDistDialect.h"
#include "Passes/PipelineExtension.h"
#include "Passes/TlaDistPasses.h"

namespace tla_dist {

void loadDistDialect(mlir::MLIRContext& context)
{
    context.getOrLoadDialect<TlaDistDialect>();
}

const tla::PipelineExtension& pipelineExtension()
{
    static const tla::PipelineExtension extension = [] {
        tla::PipelineExtension hooks{};
        hooks.addCommValidateAutoSyncPasses = [](mlir::OpPassManager& pm) {
            pm.addPass(createValidateCommAutoSyncPass());
        };
        hooks.addCommLowerPtrPasses = [](mlir::OpPassManager& pm) {
            pm.addPass(createLowerShmemPtrAndSignalOrWaitPass());
        };
        hooks.addCommEventReservationPasses = [](mlir::OpPassManager& pm) { pm.addPass(createPrepareCommFlagsPass()); };
        hooks.addCommLowerOpPasses = [](mlir::OpPassManager& pm) { pm.addPass(createLowerCommPass()); };
        return hooks;
    }();
    return extension;
}

} // namespace tla_dist
