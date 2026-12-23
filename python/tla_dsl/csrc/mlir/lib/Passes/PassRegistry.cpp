/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "Passes/PipelineExtension.h"
#include "PassesCommon.h"
#include "PassesInternal.h"

#include "bishengir/Conversion/HIVMAVEToAVEIntrin/HIVMAVEToAVEIntrin.h"
#include "bishengir/Conversion/HIVMAVEToStandard/HIVMAVEToStandard.h"
#include "bishengir/Conversion/HIVMToStandard/HIVMToStandard.h"
#include "bishengir/Dialect/HIVMAVE/Transforms/Passes.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"

#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Pass/PassRegistry.h"

#include "llvm/ADT/Twine.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"

#include <memory>

namespace tla {

void registerTlaPasses()
{
    // Register the external pass arguments used by TlaCompile's
    // --mlir-print-ir-before/after filters without pulling in every upstream pass.
    mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return hivmave::createCombineAVEOPsPass(); });
    mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> { return mlir::createConvertHIVMAVEToAVEIntrinPass(); });
    registerTlaLowerDebugPrintPass();
    registerTlaLowerFuncPass();
    registerTlaInsertAutoMutexPass();
    registerTlaLowerRmemPass();
    registerTlaLowerScalarAccessPass();
    registerTlaSplitMixedFuncPass();
    registerTlaLowerTensorDescPass();
    registerTlaLowerBlockIdxPass();
    registerTlaVectorRegionSimtPass();
    registerTlaUnalignUregPass();
    registerTlaVectorRegionSimdPass();
    registerTlaLowerFlagBarrierToHivmPass();
    registerTlaLowerPtrPass();
    registerTlaLowerExternCallPass();
    registerTlaLowerMutexToStdPass();
    registerTlaCubeRegionPass();
    registerTlaFinalizeMemrefPass();
    registerTlaPrologueEpiloguePass();
    registerTlaLowerProfilingPass();
    registerTlaLowerAVEToRegbaseIntrinsPass();
    registerTlaLowerControlFlowPass();
    registerTlaLowerDoubleVlControlFlowPass();
    registerTlaLowerScalarOpsPass();
}

void buildTlaPipeline(OpPassManager& pm)
{
    buildTlaPipeline(pm, PipelineExtension{});
}

void buildTlaPipeline(OpPassManager& pm, const PipelineExtension& extension)
{
    if (extension.addCommValidateAutoSyncPasses)
        extension.addCommValidateAutoSyncPasses(pm);
    // Lower Tla function containers to func.func before HIVM lowering so
    // downstream passes and tools inspect func.func. This single pass classifies
    // each device function's AIC/AIV/MIX core type from its tla.cube/tla.vector
    // regions, stamps the HACC/HIVM entry metadata, lowers tla.func to func.func,
    // and tags the module core type -- one structure-derived classification the
    // HACC machinery and the mixed-func split both consume.
    pm.addPass(createTlaLowerFuncPass());
    pm.addPass(createTlaInsertAutoMutexPass());
    pm.addPass(createTlaLowerExternCallPass());
    if (extension.addCommLowerPtrPasses)
        extension.addCommLowerPtrPasses(pm);
    pm.addPass(createTlaLowerPtrPass());
    pm.addPass(createTlaSplitMixedFuncPass());
    // Fill UnAlign UPDATE ureg while scf.for still carries !tla.tensor
    // (before tla-lower-tensor-desc flattens carriers to scalars).
    pm.addPass(createTlaUnalignUregPass());
    pm.addPass(createTlaLowerRmemPass());
    // Materialize tensor-view producer chains as tla.tensor_desc before region
    // passes consume them. Runs after tla-lower-ptr so descriptor bases use the
    // bridged memref or !tla.ptr produced by the standard pipeline.
    pm.addPass(createTlaLowerTensorDescPass());
    // Record event reservations while extension operations are still available.
    if (extension.addCommEventReservationPasses)
        extension.addCommEventReservationPasses(pm);
    if (extension.addCommLowerOpPasses)
        extension.addCommLowerOpPasses(pm);
    // Lower all GM scalar accesses from the materialized descriptor form.
    pm.addPass(createTlaLowerScalarAccessPass());
    pm.addPass(createTlaVectorRegionSimtPass());
    pm.addPass(createTlaVectorRegionSimdPass());
    pm.addPass(createTlaCubeRegionPass());
    pm.addPass(createTlaFinalizeMemrefPass());
    pm.addPass(createTlaLowerDebugPrintPass());
    pm.addPass(createTlaLowerScalarOpsPass());
    pm.addPass(createTlaLowerBlockIdxPass());
    pm.addPass(createTlaLowerFlagBarrierToHivmPass());
    pm.addPass(createTlaLowerMutexToStdPass());
    pm.addPass(createTlaPrologueEpiloguePass());
    // Preserve user boundaries through splitting, outlining and region lowering.
    // Materialize controls only once the kernel's structural rewrites are done.
    pm.addPass(createTlaLowerProfilingPass());
    pm.addPass(createCSEPass());
    // Fuse AVE instruction sequences after every TLA/vector/arith producer has
    // been lowered. In particular, vsub followed by vexp becomes vexpdif on
    // Ascend 950 targets before AVE intrinsic conversion consumes the ops.
    pm.nest<func::FuncOp>().addPass(hivmave::createCombineAVEOPsPass());
    // Decompose HIVM ops which are not natively supported by hivmc.
    // For example, ``SetAtomicOp`` is decomposed into a sequence of
    // ``set_ctrl`` operations.
    pm.nest<func::FuncOp>().addPass(hivm::createHIVMDecomposeOpPass());
    mlir::ConvertHIVMToStandardOptions hivmToStdOptions;
    pm.addPass(mlir::createConvertHIVMToStandardPass(hivmToStdOptions));
    pm.addPass(mlir::createConvertHIVMAVEToStandardPass());
    pm.addPass(mlir::memref::createExpandStridedMetadataPass());
    // Prefer NPU-IR's built-in ForOpIVNarrowing (enable-i16-indvar) over a
    // duplicated TLA pass. Frontend ``tla.range`` emits i32 IVs; ccec VLOOPv2
    // recognition benefits from i16 when bounds fit. Default TableGen option is
    // false, so turn it on here when constructing the pass.
    // Sync: cann/catlass#1295
    {
        std::unique_ptr<mlir::Pass> hivmaveToIntrin = mlir::createConvertHIVMAVEToAVEIntrinPass();
        if (failed(hivmaveToIntrin->initializeOptions("enable-i16-indvar=true", [](const llvm::Twine& msg) {
                llvm::errs() << "convert-hivmave-to-ave-intrin options: " << msg << "\n";
                return mlir::failure();
            }))) {
            llvm::report_fatal_error("failed to set enable-i16-indvar=true on convert-hivmave-to-ave-intrin");
        }
        pm.addPass(std::move(hivmaveToIntrin));
    }
    pm.addPass(createTlaLowerAVEToRegbaseIntrinsPass());
    pm.addPass(createTlaLowerControlFlowPass());
    pm.addPass(createTlaLowerDoubleVlControlFlowPass());
}

} // namespace tla
