/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "Tools/CompilePipeline.h"

#include "Dialect/Tla/IR/TlaDialect.h"
#include "Passes.h"
#include "Passes/PipelineExtension.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OperationSupport.h"
#include "llvm/Support/raw_ostream.h"

#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVMAVE/IR/HIVMAVE.h"
#include "bishengir/Dialect/HIVMRegbaseIntrins/IR/HIVMRegbaseIntrins.h"
using namespace mlir;

namespace tla::tools {

void registerTlaCompileDialectsAndTranslations(DialectRegistry& registry)
{
    registry.insert<
        arith::ArithDialect, cf::ControlFlowDialect, DLTIDialect, func::FuncDialect, scf::SCFDialect, LLVM::LLVMDialect,
        memref::MemRefDialect, vector::VectorDialect, ::tla::TlaDialect>();
    registry.insert<
        hacc::HACCDialect, hivm::HIVMDialect, hivmave::AVEDialect, hivm_regbaseintrins::HIVMRegbaseIntrinsDialect>();
    hacc::func_ext::registerHACCDialectExtension(registry);
}

void loadTlaCompileDialects(MLIRContext& context)
{
    context.getOrLoadDialect<arith::ArithDialect>();
    context.getOrLoadDialect<cf::ControlFlowDialect>();
    context.getOrLoadDialect<DLTIDialect>();
    context.getOrLoadDialect<func::FuncDialect>();
    context.getOrLoadDialect<scf::SCFDialect>();
    context.getOrLoadDialect<LLVM::LLVMDialect>();
    context.getOrLoadDialect<memref::MemRefDialect>();
    context.getOrLoadDialect<vector::VectorDialect>();
    context.getOrLoadDialect<::tla::TlaDialect>();
    context.getOrLoadDialect<hacc::HACCDialect>();
    context.getOrLoadDialect<hivm::HIVMDialect>();
    context.getOrLoadDialect<hivmave::AVEDialect>();
    context.getOrLoadDialect<hivm_regbaseintrins::HIVMRegbaseIntrinsDialect>();
}

void buildTlaCompilePassManagers(MLIRContext& context, PassManager& tlaPm)
{
    (void)context;
    ::tla::buildTlaPipeline(tlaPm);
}

void buildTlaCompilePassManagers(MLIRContext&, PassManager& tlaPm, const PipelineExtension& extension)
{
    ::tla::buildTlaPipeline(tlaPm, extension);
}

bool runTlaCompilePipelinesWithManagers(
    ModuleOp module, llvm::StringRef emitMode, PassManager& tlaPm, std::string& output, std::string& error,
    bool includeDebugInfo)
{
    if (failed(tlaPm.run(module))) {
        error = "Failed to run Tla pipeline.";
        return false;
    }

    if (emitMode == "mlir") {
        llvm::raw_string_ostream os(output);
        // The Python bridge feeds this text to Hivmc and needs FileLineColLocs
        // to map Hivmc coordinates back to user source. Keep ordinary
        // tla-compile output stable for CLI users and FileCheck fixtures.
        if (includeDebugInfo) {
            // FuncToLLVM uses the declaration location for the call inside a
            // generated C ABI wrapper. UnknownLoc drops its !dbg and LLVM then
            // discards debug info for the whole module. Line zero describes
            // compiler-generated code; each caller keeps its own source line.
            for (auto func : module.getOps<func::FuncOp>()) {
                if (func.isExternal() && func->hasAttr("llvm.emit_c_interface") && isa<UnknownLoc>(func.getLoc()))
                    func->setLoc(FileLineColLoc::get(module.getContext(), "<compiler-generated>", 0, 0));
            }
            module.print(os, OpPrintingFlags().enableDebugInfo());
        } else
            module.print(os);
        os.flush();
        return true;
    }

    error = "Unsupported emit mode; expected 'mlir'.";
    return false;
}

} // namespace tla::tools
