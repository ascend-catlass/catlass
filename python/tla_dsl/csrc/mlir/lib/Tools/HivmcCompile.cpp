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

#include "bishengir/Config/bishengir-config.h"
#include "bishengir/InitAllTranslations.h"
#include "bishengir/Target/LLVMIR/Dialect/All.h"
#include "bishengir/Tools/hivmc/Config.h"
#include "bishengir/Tools/hivmc/HIVMC.h"

// Dialects, external models and transform extensions used by
// registerTlaHivmDialects() / registerTlaHivmExtensions(). They are included
// directly instead of bishengir/InitAllDialects.h and InitAllExtensions.h:
// those umbrella headers pull dialect headers (guarded by
// BISHENGIR_ENABLE_TRITON_COMPILE) that the AscendNPU-IR install tree does not
// ship, even though this file never registers those dialects.
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/MathExt/IR/MathExt.h"
#include "bishengir/Dialect/MemRefExt/IR/MemRefExt.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "bishengir/Dialect/Symbol/IR/Symbol.h"
// AscendDPX.h unconditionally includes a dialect header that the AscendNPU-IR
// install tree does not ship. registry.insert<> only needs the generated
// dialect declaration.
#include "bishengir/Dialect/AscendDPX/IR/AscendDPXDialect.h.inc"
#include "bishengir/Dialect/HIVMAVE/IR/HIVMAVE.h"
#include "bishengir/Dialect/HIVMRegbaseIntrins/IR/HIVMRegbaseIntrins.h"

#include "bishengir/Dialect/Annotation/Transforms/BufferizableOpInterfaceImpl.h"
#include "bishengir/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.h"
#include "bishengir/Dialect/Bufferization/Transforms/TilingInterfaceImpl.h"
#include "bishengir/Dialect/HFusion/Transforms/BufferizableOpInterfaceImpl.h"
#include "bishengir/Dialect/HFusion/Transforms/DecomposeOpInterfaceImpl.h"
#include "bishengir/Dialect/HFusion/Transforms/TilingInterfaceImpl.h"
#include "bishengir/Dialect/HIVM/Transforms/BufferizableOpInterfaceImpl.h"
#include "bishengir/Dialect/HIVM/Transforms/HIVMTilingInterfaceImpl.h"
#include "bishengir/Dialect/SCF/Transforms/BufferizableOpInterfaceImpl.h"
#include "bishengir/Dialect/Scope/Transforms/BufferizableOpInterfaceImpl.h"
#include "bishengir/Dialect/Tensor/Transforms/TilingInterfaceImpl.h"

#include "bishengir/Dialect/Transform/IR/TransformOps.h"
#include "bishengir/Dialect/HFusion/TransformOps/HFusionTransformOps.h"
#include "bishengir/Dialect/HIVM/IR/HIVMDialectExtension.h"
#include "bishengir/Dialect/HIVM/TransformOps/HIVMTransformOps.h"
#include "bishengir/Dialect/SCF/TransformOps/SCFTransformOps.h"
#include "bishengir/Dialect/Utils/BytecodeDialectExtensions.h"
#include "bishengir/Dialect/Utils/OpInterfaceUtils.h"

#include "mlir-c/RegisterEverything.h"
#include "mlir/CAPI/IR.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Pass/PassRegistry.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/ErrorHandling.h"

#include <mutex>

using namespace mlir;

namespace tla::tools {

namespace {

// BiShengIR's own registerAllDialects() is compiled with
// BISHENGIR_ENABLE_TRITON_COMPILE=1, so it also registers dialects and passes
// that a TLA kernel never uses. Pulling those in drags unrelated archives into
// the link just to satisfy our own translation unit. Register only the NPUIR
// (HIVM family) dialects the HIVM pipeline actually parses; the corresponding
// headers are included directly above instead of the InitAllDialects.h umbrella.
void registerTlaHivmDialects(DialectRegistry& registry)
{
    registry.insert<
        ::mlir::annotation::AnnotationDialect, ::mlir::hacc::HACCDialect, ::mlir::hfusion::HFusionDialect,
        ::mlir::hivm::HIVMDialect, ::mlir::mathExt::MathExtDialect, ::mlir::scope::ScopeDialect,
        ::mlir::symbol::SymbolDialect, ::bishengir::memref_ext::MemRefExtDialect, ::mlir::ascend_dpx::AscendDPXDialect,
        ::mlir::hivm_regbaseintrins::HIVMRegbaseIntrinsDialect, ::mlir::hivmave::AVEDialect>();

    ::mlir::hivm::registerBufferizableOpInterfaceExternalModels(registry);
    ::mlir::annotation::registerBufferizableOpInterfaceExternalModels(registry);
    ::mlir::hfusion::registerTilingInterfaceExternalModels(registry);
    ::mlir::hfusion::registerBufferizableOpInterfaceExternalModels(registry);
    ::mlir::hfusion::registerDecomposeInterfaceExternalModels(registry);
    ::mlir::hivm::registerTilingInterfaceExternalModels(registry);
    ::mlir::scf_ext::registerBufferizableOpInterfaceExternalModels(registry);
    ::mlir::bufferization_ext::registerFuncBufferizableOpInterfaceExternalModels(registry);
    ::mlir::scope::registerBufferizableOpInterfaceExternalModels(registry);
    ::bishengir::tensor::registerTilingInterfaceExternalModels(registry);
    ::bishengir::bufferization::registerTilingInterfaceExternalModels(registry);
}

// Same reasoning as registerTlaHivmDialects: bishengir::registerAllExtensions()
// has a BISHENGIR_ENABLE_TRITON_COMPILE branch that registers an extension a
// TLA kernel never uses. Register only the extensions the HIVM pipeline needs,
// from their specific headers.
void registerTlaHivmExtensions(DialectRegistry& registry)
{
    ::bishengir::transform::registerTransformDialectExtension(registry);
    ::mlir::hivm::registerTransformDialectExtension(registry);
    ::bishengir::hivm::registerHIVMDialectExtension(registry);
    ::mlir::hacc::func_ext::registerHACCDialectExtension(registry);
    ::mlir::hacc::llvm_ext::registerHACCDialectExtension(registry);
    ::mlir::hfusion::registerTransformDialectExtension(registry);
    ::bishengir::scf::registerTransformDialectExtension(registry);
    ::bishengir::registerBytecodeDialectExtensions(registry);
    ::mlir::registerOpInterfaceExtensions(registry);
}

// The hivmc tool registers its CLI options once at start up. An in-process
// caller has to do the same, exactly once per process. TLA pass registration
// stays in the lowering phase; HIVMC does not look up TLA passes by name.
void ensureHivmcRegistered()
{
    static std::once_flag once;
    std::call_once(once, [] {
        // Constructs the CL option singleton, which is what writes hivmc's
        // documented defaults into the config HIVMCMainConfig::createFromCLOptions()
        // later returns.
        ::bishengir::HIVMCMainConfig::registerCLOptions();
        // Deliberately no mlir::registerAllPasses() here: PassPipelineRegistration
        // calls mlir::registerPassPipeline(), which reports a fatal error when a
        // pipeline is already registered, and this MLIR is built with
        // LLVM_ENABLE_ASSERTIONS=ON so that check is live even in Release. The
        // upstream passes/pipelines are already registered by the MLIR layer this
        // shared object is loaded next to, and HIVMC's pipelines construct their
        // passes directly through createXxxPass(), so name-based registration is
        // not required.
    });
}

} // namespace

HivmcCompileResult runHivmcCompileToKernelModule(ModuleOp module, const HivmcCompileOptions& options)
{
    HivmcCompileResult result;
    ensureHivmcRegistered();

    // The module's context is the live Python MLIR context that already holds the
    // lowered TLA/HIVM IR. Register every dialect/extension/translation the HIVMC
    // pipeline needs into that same context (idempotent) instead of building a
    // fresh one, so the module compiles in place with no serialise + re-parse.
    MLIRContext* context = module.getContext();
    DialectRegistry registry;
    mlirRegisterAllDialects(wrap(&registry));
    registerTlaHivmDialects(registry);
    registerTlaHivmExtensions(registry);
    ::bishengir::registerAllTranslations();
    ::bishengir::registerAllToLLVMIRTranslations(registry);
    registerTlaCompileDialectsAndTranslations(registry);
    context->appendDialectRegistry(registry);
    // The frontend context is created through the Python bindings, but register
    // the LLVM translations explicitly here as well: the A5 pipeline exports
    // llvm.* ops through translateModuleToLLVMIR(), and this keeps the entry
    // point correct even for a context that did not run the Python init hook.
    mlirRegisterAllLLVMTranslations(wrap(context));
    context->printOpOnDiagnostic(true);
    // The context belongs to the caller: allowUnregisteredDialects and
    // disableMultithreading stay as the frontend set them. The module is
    // already lowered (nothing is parsed here), and the hivmc pipelines only
    // create registered ops, so neither flag changes this compile's semantics.

    ::bishengir::HIVMCMainConfig config = ::bishengir::HIVMCMainConfig::createFromCLOptions();
    config.targetBackend(options.target)
        .setOutputFile(options.outputFile)
        .setExtraDeviceBCPaths(options.bitcodePaths)
        .setDisableFFTS(options.disableFFTS)
        .compileHIVM(options.compileHIVM)
        .enableDebugInfo(options.enableDebugInfo)
        .appendBishengOptions(options.appendBishengOptions);

    {
        ScopedDiagnosticHandler diagnosticHandler(context, [&](Diagnostic& diagnostic) {
            captureDiagnosticRecords(diagnostic, result.diagnostics);
            return success();
        });
        result.success = succeeded(::bishengir::runHIVMCCompile(module, config));
    }
    if (!result.success)
        result.error = "Failed to run the HIVMC pipeline.";
    return result;
}

} // namespace tla::tools
