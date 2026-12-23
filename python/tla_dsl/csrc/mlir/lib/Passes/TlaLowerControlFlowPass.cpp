/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "PassesInternal.h"

#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Iterators.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/ADT/DenseMap.h"

namespace tla {
namespace {

using namespace mlir;

class TlaLowerControlFlowPass : public PassWrapper<TlaLowerControlFlowPass, OperationPass<ModuleOp>> {
public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TlaLowerControlFlowPass)

    StringRef getArgument() const override
    {
        return "tla-lower-control-flow";
    }

    void getDependentDialects(DialectRegistry& registry) const override
    {
        registry.insert<LLVM::LLVMDialect>();
        createConvertSCFToCFPass()->getDependentDialects(registry);
    }

    void runOnOperation() override
    {
        ModuleOp module = getOperation();
        // SCFToControlFlow reuses the original body block as the loop header.
        // Match dialect conversion's traversal, which skips unreachable blocks.
        DenseMap<Block*, LLVM::LoopAnnotationAttr> annotations;
        module.walk<WalkOrder::PreOrder, ForwardDominanceIterator<>>([&](scf::ForOp loop) {
            if (auto attr = loop->getAttrOfType<LLVM::LoopAnnotationAttr>(kSimtLoopAnnotationAttrName))
                annotations.try_emplace(loop.getBody(), attr);
        });

        OpPassManager pipeline(ModuleOp::getOperationName());
        pipeline.addPass(createConvertSCFToCFPass());
        if (failed(runPipeline(pipeline, module)))
            return signalPassFailure();
        if (annotations.empty())
            return;

        DominanceInfo dominance(module);
        // Visit live blocks only. A change in the upstream lowering must not
        // turn a lost header into a dangling pointer or a silently lost hint.
        auto result = module.walk([&](Block* header) {
            auto it = annotations.find(header);
            if (it == annotations.end())
                return WalkResult::advance();
            cf::BranchOp latch;
            for (Block* pred : header->getPredecessors()) {
                if (!dominance.dominates(header, pred))
                    continue;
                auto branch = dyn_cast<cf::BranchOp>(pred->getTerminator());
                if (!branch || latch)
                    return WalkResult::interrupt();
                latch = branch;
            }
            if (!latch)
                return WalkResult::interrupt();
            latch->setAttr("loop_annotation", it->second);
            annotations.erase(it);
            return WalkResult::advance();
        });
        if (result.wasInterrupted() || !annotations.empty()) {
            module.emitError("failed to identify a unique loop backedge for an annotated scf.for");
            signalPassFailure();
        }
    }
};

} // namespace

std::unique_ptr<mlir::Pass> createTlaLowerControlFlowPass()
{
    return std::make_unique<TlaLowerControlFlowPass>();
}

void registerTlaLowerControlFlowPass()
{
    mlir::PassRegistration<TlaLowerControlFlowPass>();
}

} // namespace tla
