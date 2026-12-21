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

#include "Passes/PipelineExtension.h"
#include "Tools/DiagnosticRecord.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/ADT/StringRef.h"

#include <string>
#include <vector>

namespace tla::tools {

void registerTlaCompileDialectsAndTranslations(mlir::DialectRegistry& registry);

void loadTlaCompileDialects(mlir::MLIRContext& context);

void buildTlaCompilePassManagers(mlir::MLIRContext& context, mlir::PassManager& tlaPm);
void buildTlaCompilePassManagers(
    mlir::MLIRContext& context, mlir::PassManager& tlaPm, const PipelineExtension& extension);

bool runTlaCompilePipelinesWithManagers(
    mlir::ModuleOp module, llvm::StringRef emitMode, mlir::PassManager& tlaPm, std::string& output, std::string& error,
    bool includeDebugInfo = false);

// Options for the in-process HIVMC entry point. They mirror the hivmc command
// line this bridge used to shell out to; anything not listed keeps hivmc's own
// default (HIVMCMainConfig::createFromCLOptions()).
struct HivmcCompileOptions {
    std::string outputFile;
    std::string target{"Ascend950PR_9589"};
    std::vector<std::string> bitcodePaths;
    bool disableFFTS{true};
    bool compileHIVM{true};
    bool enableDebugInfo{false};
    std::string appendBishengOptions;
};

struct HivmcCompileResult {
    bool success{false};
    std::string error;
    std::vector<DiagnosticRecord> diagnostics;
    // Reserved for compiler output supplied by a backend-specific capture
    // mechanism. The in-process A5 entry point reports MLIR diagnostics here;
    // external tool stderr remains on the caller's stderr stream.
    std::string compilerOutput;
};

// Compile an already-lowered, in-memory MLIR module into a device kernel
// object through bishengir::runHIVMCCompile, in this process. It reuses the
// module's live MLIRContext (and everything registered in it), so no MLIR text
// is serialised or re-parsed. The module is compiled in place; callers must
// snapshot anything they need beforehand.
HivmcCompileResult runHivmcCompileToKernelModule(mlir::ModuleOp module, const HivmcCompileOptions& options);

} // namespace tla::tools
