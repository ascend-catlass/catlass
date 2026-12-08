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
