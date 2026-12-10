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

#include "mlir/Pass/PassManager.h"

namespace tla {

// Extensions are selected for one pipeline. Both sides are built against the
// same pinned CATLASS/MLIR headers; the capsule name versions this contract.
inline constexpr char pipelineExtensionCapsule[] = "catlass.pipeline_extension.v1";
// Module ArrayAttr of [source PipeAttr, destination PipeAttr, i32 event ID] entries.
// Flag lowering consumes these reservations before allocating automatic IDs.
inline constexpr char reservedPipeEventsAttr[] = "tla.reserved_pipe_events";

struct PipelineExtension {
    void (*addCommValidateAutoSyncPasses)(mlir::OpPassManager&) = nullptr;
    void (*addCommLowerPtrPasses)(mlir::OpPassManager&) = nullptr;
    void (*addCommEventReservationPasses)(mlir::OpPassManager&) = nullptr;
    void (*addCommLowerOpPasses)(mlir::OpPassManager&) = nullptr;
};

void buildTlaPipeline(mlir::OpPassManager& pm, const PipelineExtension& extension);

} // namespace tla
