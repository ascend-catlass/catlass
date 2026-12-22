/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "Passes.h"
#include "Tools/CompilePipeline.h"
#ifdef CATLASS_DSL_ENABLE_DIST
#include "Dialect/TlaDist/IR/TlaDistDialect.h"
#include "Tools/TlaDistCompilePipeline.h"
#endif

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassOptions.h"
#include "mlir/Support/FileUtilities.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/raw_ostream.h"

#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include <memory>
#include <string>

using namespace mlir;

static llvm::cl::opt<std::string> inputFilename(
    llvm::cl::Positional, llvm::cl::desc("<input mlir>"), llvm::cl::init("-"));

static llvm::cl::opt<std::string> outputFilename(
    "o", llvm::cl::desc("Output MLIR file"), llvm::cl::value_desc("filename"), llvm::cl::init("-"));

static llvm::cl::opt<bool> allowUnregistered(
    "allow-unregistered-dialect", llvm::cl::desc("Allow parsing unregistered dialects"), llvm::cl::init(true));

static llvm::cl::opt<std::string> emitAction(
    "emit", llvm::cl::desc("Output format"), llvm::cl::value_desc("tlair|tla-mlir|tla-mlir-no-verify|mlir|llvm"),
    llvm::cl::init("mlir"));

static llvm::cl::opt<std::string> printPipeline(
    "print-pipeline", llvm::cl::desc("Print the pass pipeline and exit"), llvm::cl::value_desc("none|mlir|all"),
    llvm::cl::init("none"));

#ifdef CATLASS_DSL_ENABLE_DIST
static llvm::cl::opt<std::string> rdmaBackend(
    "rdma-backend", llvm::cl::desc("RDMA backend for modules without tla_dist.rdma_backend"),
    llvm::cl::value_desc("NONE|XSCALE|HNS_1825"));
#endif

int main(int argc, char** argv)
{
    llvm::InitLLVM y(argc, argv);

    DialectRegistry registry;
    tla::tools::registerTlaCompileDialectsAndTranslations(registry);
    tla::registerTlaPasses();

    mlir::registerPassManagerCLOptions();
    llvm::cl::ParseCommandLineOptions(argc, argv, "tla-compile\n");

    MLIRContext context(registry);
    context.allowUnregisteredDialects(allowUnregistered);
    tla::tools::loadTlaCompileDialects(context);
#ifdef CATLASS_DSL_ENABLE_DIST
    tla_dist::loadDistDialect(context);
#endif

    if (printPipeline != "none" && printPipeline != "all" && printPipeline != "mlir") {
        llvm::errs() << "--print-pipeline flag not recognized. Available values: {none, mlir, all}.\n";
        return 1;
    }

    std::string errorMessage;
    llvm::SourceMgr sourceMgr;
    SourceMgrDiagnosticHandler diagnosticHandler(sourceMgr, &context);
    OwningOpRef<ModuleOp> moduleRef;
    // With no explicit input, --print-pipeline describes the compute pipeline
    // without reading stdin. An input selects the same passes as compilation.
    if (printPipeline == "none" || inputFilename.getNumOccurrences()) {
        auto file = mlir::openInputFile(inputFilename, &errorMessage);
        if (!file) {
            llvm::errs() << "Failed to open input: " << errorMessage << "\n";
            return 1;
        }
        sourceMgr.AddNewSourceBuffer(std::move(file), llvm::SMLoc());
        moduleRef = parseSourceFile<ModuleOp>(sourceMgr, ParserConfig(&context));
        if (!moduleRef) {
            llvm::errs() << "Failed to parse input MLIR.\n";
            return 1;
        }
    }

    tla::PipelineExtension extension{};
#ifdef CATLASS_DSL_ENABLE_DIST
    if (moduleRef && tla_dist::containsCommunication(*moduleRef)) {
        extension = tla_dist::pipelineExtension();
        if (!rdmaBackend.empty() && !(*moduleRef)->hasAttr(tla_dist::kRdmaBackendAttr))
            (*moduleRef)->setAttr(tla_dist::kRdmaBackendAttr, StringAttr::get(&context, rdmaBackend.getValue()));
    }
#endif
    PassManager tlaPm(&context);
    tla::tools::buildTlaCompilePassManagers(context, tlaPm, extension);
    auto _ignoreTla = mlir::applyPassManagerCLOptions(tlaPm);
    if (printPipeline != "none") {
        tlaPm.printAsTextualPipeline(llvm::outs());
        llvm::outs() << "\n";
        return 0;
    }

    if (emitAction == "tlair") {
        std::string errorMessage;
        std::unique_ptr<llvm::ToolOutputFile> outFile = mlir::openOutputFile(outputFilename, &errorMessage);
        if (!outFile) {
            llvm::errs() << "Failed to open output: " << errorMessage << "\n";
            return 1;
        }
        moduleRef->print(outFile->os());
        outFile->keep();
        return 0;
    }

    if (emitAction == "tla-mlir" || emitAction == "tla-mlir-no-verify") {
        if (emitAction == "tla-mlir-no-verify")
            tlaPm.enableVerifier(false);
        if (failed(tlaPm.run(moduleRef.get()))) {
            llvm::errs() << "Failed to run Tla frontend pipeline.\n";
            return 1;
        }
        std::unique_ptr<llvm::ToolOutputFile> outFile = mlir::openOutputFile(outputFilename, &errorMessage);
        if (!outFile) {
            llvm::errs() << "Failed to open output: " << errorMessage << "\n";
            return 1;
        }
        moduleRef->print(outFile->os());
        outFile->keep();
        return 0;
    }

    std::string outputText;
    std::string pipelineError;
    if (!tla::tools::runTlaCompilePipelinesWithManagers(
            moduleRef.get(), emitAction, tlaPm, outputText, pipelineError)) {
        llvm::errs() << pipelineError << "\n";
        return 1;
    }

    std::unique_ptr<llvm::ToolOutputFile> outFile = mlir::openOutputFile(outputFilename, &errorMessage);
    if (!outFile) {
        llvm::errs() << "Failed to open output: " << errorMessage << "\n";
        return 1;
    }
    outFile->os() << outputText;
    outFile->keep();
    return 0;
}
