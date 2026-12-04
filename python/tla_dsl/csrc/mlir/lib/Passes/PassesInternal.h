#pragma once

#include <functional>
#include <memory>
#include <string>

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/StringRef.h"

namespace tla {

void registerTlaLowerDebugPrintPass();
void registerTlaLowerScalarOpsPass();
void registerTlaLowerFuncPass();
void registerTlaInsertAutoMutexPass();
void registerTlaLowerScalarAccessPass();
void registerTlaSplitMixedFuncPass();
void registerTlaLowerTensorDescPass();
void registerTlaLowerBlockIdxPass();
void registerTlaVectorRegionSimdPass();
void registerTlaVectorRegionSimtPass();
void registerTlaUnalignUregPass();
void registerTlaLowerFlagBarrierToHivmPass();
void registerTlaLowerPtrPass();
void registerTlaLowerExternCallPass();
void registerTlaLowerMutexToStdPass();
void registerTlaCubeRegionPass();
void registerTlaFinalizeMemrefPass();
void registerTlaPrologueEpiloguePass();
void registerTlaLowerProfilingPass();
void registerTlaLowerAVEToRegbaseIntrinsPass();
void registerTlaLowerDoubleVlControlFlowPass();

std::unique_ptr<mlir::Pass> createTlaVectorRegionSimdPass();
std::unique_ptr<mlir::Pass> createTlaVectorRegionSimtPass();
std::unique_ptr<mlir::Pass> createTlaUnalignUregPass();
std::unique_ptr<mlir::Pass> createTlaLowerMutexToStdPass();
std::unique_ptr<mlir::Pass> createTlaLowerAVEToRegbaseIntrinsPass();
std::unique_ptr<mlir::Pass> createTlaLowerDoubleVlControlFlowPass();
mlir::FailureOr<llvm::StringRef> getPrintTensorHelperSuffix(mlir::Type elementType, std::string& diagnostic);

enum class DebugPrintPlacement
{
    Cube,
    Vector,
    Invalid,
};

struct DebugPrintHelperSpec {
    llvm::StringRef callee;
};

mlir::FailureOr<DebugPrintHelperSpec> getDebugPrintHelperSpec(
    mlir::Type type, DebugPrintPlacement placement, std::string& diagnostic);
mlir::LogicalResult lowerTlaMutexToStd(
    mlir::ModuleOp module, std::function<mlir::Value(mlir::Operation*, int64_t, unsigned)> getOrCreateConstant);

} // namespace tla
