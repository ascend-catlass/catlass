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

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/STLExtras.h"

#include <array>

namespace tla {
namespace {

using namespace mlir;
using RegisterPair = std::array<Value, 2>;

static bool isSingleValueCast(UnrealizedConversionCastOp cast)
{
    return cast && cast->getNumOperands() == 1 && cast->getNumResults() == 1;
}

static LLVM::AllocaOp getDoubleVlSlot(Value value)
{
    auto type = dyn_cast<VectorType>(value.getType());
    if (!type || type.isScalable() || type.getShape() != ArrayRef<int64_t>{64} ||
        !type.getElementType().isSignlessInteger(64))
        return {};
    auto cast = value.getDefiningOp<UnrealizedConversionCastOp>();
    if (!isSingleValueCast(cast))
        return {};
    auto slot = cast->getOperand(0).getDefiningOp<LLVM::AllocaOp>();
    if (!slot)
        return {};
    auto pairType = dyn_cast<LLVM::LLVMStructType>(slot.getElemType());
    return pairType && pairType.isIdentified() && pairType.getName() == "vector_2xvl_s64" ? slot : LLVM::AllocaOp{};
}

static Value registerAddress(OpBuilder& builder, Location loc, Type pairType, Value pair, int32_t index)
{
    return builder.create<LLVM::GEPOp>(
        loc, pair.getType(), pairType, pair, ArrayRef<LLVM::GEPArg>{0, 0, index}, /*inbounds=*/true);
}

static llvm::SetVector<BlockArgument> findDoubleVlArguments(ModuleOp module)
{
    SmallVector<Value> worklist;
    module.walk([&](UnrealizedConversionCastOp op) {
        if (isSingleValueCast(op) && getDoubleVlSlot(op.getResult(0)))
            worklist.push_back(op.getResult(0));
    });

    // Only actual ABI slots seed the traversal. An ordinary vector<64xi64>
    // has the same MLIR type but must keep its original representation.
    llvm::SetVector<BlockArgument> arguments;
    while (!worklist.empty()) {
        Value value = worklist.pop_back_val();
        for (OpOperand& use : value.getUses()) {
            auto branch = dyn_cast<BranchOpInterface>(use.getOwner());
            if (!branch)
                continue;
            auto argument = branch.getSuccessorBlockArgument(use.getOperandNumber());
            if (argument && arguments.insert(*argument))
                worklist.push_back(*argument);
        }
    }
    return arguments;
}

struct BranchEdge {
    BranchOpInterface branch;
    unsigned successor;
    SmallVector<unsigned> pairIndices;
};

static LogicalResult collectDoubleVlEdges(
    ModuleOp module, const llvm::SetVector<BlockArgument>& arguments, Type registerType,
    SmallVectorImpl<BranchEdge>& edges, LLVM::LLVMStructType& pairType)
{
    Type registers = LLVM::LLVMArrayType::get(registerType, 2);
    Type pointerType = LLVM::LLVMPointerType::get(module.getContext());
    auto status = module.walk([&](BranchOpInterface branch) {
        for (auto [successor, block] : llvm::enumerate(branch->getSuccessors())) {
            SuccessorOperands operands = branch.getSuccessorOperands(successor);
            BranchEdge edge{branch, static_cast<unsigned>(successor), {}};
            for (auto [index, argument] : llvm::enumerate(block->getArguments())) {
                if (!arguments.contains(argument))
                    continue;
                Value value = operands[index];
                auto sourceArgument = dyn_cast_if_present<BlockArgument>(value);
                if (!sourceArgument || !arguments.contains(sourceArgument)) {
                    auto slot = value ? getDoubleVlSlot(value) : LLVM::AllocaOp{};
                    if (!slot) {
                        branch->emitOpError() << "successor #" << successor << " argument #" << index
                                              << " requires a double-VL value on every incoming edge";
                        return WalkResult::interrupt();
                    }
                    pairType = cast<LLVM::LLVMStructType>(slot.getElemType());
                    if (!pairType.isInitialized() || pairType.isOpaque() || pairType.isPacked() ||
                        pairType.getBody() != ArrayRef<Type>{registers} || slot.getType() != pointerType) {
                        branch->emitOpError(
                            "expected AVE ABI vector_2xvl_s64 to contain two vector<64xi32> "
                            "registers in the default LLVM address space");
                        return WalkResult::interrupt();
                    }
                }
                edge.pairIndices.push_back(index - operands.getProducedOperandCount());
            }
            if (!edge.pairIndices.empty())
                edges.push_back(std::move(edge));
        }
        return WalkResult::advance();
    });
    return failure(status.wasInterrupted());
}

static void expandDoubleVlEdge(
    IRRewriter& rewriter, const BranchEdge& edge, const DenseMap<Value, RegisterPair>& arguments, Type registerType,
    Type pairType)
{
    BranchOpInterface branch = edge.branch;
    rewriter.setInsertionPoint(branch);
    Location loc = branch.getLoc();
    auto operands = branch.getSuccessorOperands(edge.successor);
    SmallVector<Value> expanded;
    ArrayRef<unsigned> pairs = edge.pairIndices;
    for (auto [index, value] : llvm::enumerate(operands.getForwardedOperands())) {
        if (pairs.empty() || pairs.front() != index) {
            expanded.push_back(value);
            continue;
        }
        pairs = pairs.drop_front();
        if (auto existing = arguments.find(value); existing != arguments.end()) {
            llvm::append_range(expanded, existing->second);
            continue;
        }
        Value slot = getDoubleVlSlot(value);
        for (int32_t reg : {0, 1})
            expanded.push_back(
                rewriter.create<LLVM::LoadOp>(loc, registerType, registerAddress(rewriter, loc, pairType, slot, reg)));
    }
    operands.getMutableForwardedOperands().assign(expanded);
}

static LogicalResult replaceAbiUses(IRRewriter& rewriter, BlockArgument argument, RegisterPair registers, Type pairType)
{
    if (argument.use_empty())
        return success();
    auto block = argument.getOwner();
    auto parent = dyn_cast<func::FuncOp>(block->getParentOp());
    if (!parent)
        parent = block->getParentOp()->getParentOfType<func::FuncOp>();
    if (!parent)
        return emitError(argument.getLoc(), "double-VL ABI consumers require an enclosing func.func");

    auto pointerType = LLVM::LLVMPointerType::get(rewriter.getContext());
    SmallVector<UnrealizedConversionCastOp> uses;
    for (Operation* user : argument.getUsers()) {
        auto cast = dyn_cast<UnrealizedConversionCastOp>(user);
        if (!isSingleValueCast(cast) || cast.getResult(0).getType() != pointerType)
            return user->emitOpError("expected a double-VL ABI pointer conversion");
        uses.push_back(cast);
    }

    // Use a stable ABI slot only for library consumers. Control-flow edges
    // carry the physical registers by value, including on loop backedges.
    Location loc = argument.getLoc();
    rewriter.setInsertionPointToStart(&parent.front());
    Value one = rewriter.create<LLVM::ConstantOp>(loc, rewriter.getI64IntegerAttr(1));
    Value slot = rewriter.create<LLVM::AllocaOp>(loc, pointerType, pairType, one);
    rewriter.setInsertionPointToStart(block);
    for (int32_t reg : {0, 1})
        rewriter.create<LLVM::StoreOp>(loc, registers[reg], registerAddress(rewriter, loc, pairType, slot, reg));
    for (auto cast : uses)
        rewriter.replaceOp(cast, slot);
    return success();
}

static LogicalResult lowerDoubleVlControlFlow(ModuleOp module, IRRewriter& rewriter)
{
    auto arguments = findDoubleVlArguments(module);
    auto registerType = VectorType::get({64}, rewriter.getI32Type());
    LLVM::LLVMStructType pairType;
    SmallVector<BranchEdge> edges;
    if (failed(collectDoubleVlEdges(module, arguments, registerType, edges, pairType)))
        return failure();

    DenseMap<Value, RegisterPair> registers;
    for (BlockArgument argument : arguments) {
        Block* block = argument.getOwner();
        unsigned index = argument.getArgNumber();
        Location loc = argument.getLoc();
        registers[argument] = {
            block->insertArgument(index, registerType, loc), block->insertArgument(index + 1, registerType, loc)};
    }
    for (const BranchEdge& edge : edges)
        expandDoubleVlEdge(rewriter, edge, registers, registerType, pairType);
    for (BlockArgument argument : arguments) {
        if (failed(replaceAbiUses(rewriter, argument, registers.lookup(argument), pairType)))
            return failure();
        argument.getOwner()->eraseArgument(argument.getArgNumber());
    }

    SmallVector<UnrealizedConversionCastOp> pairCasts;
    module.walk([&](UnrealizedConversionCastOp op) {
        if (!isSingleValueCast(op))
            return;
        auto slot = getDoubleVlSlot(op->getOperand(0));
        if (getDoubleVlSlot(op->getResult(0)) || (slot && op->getResult(0).getType() == slot.getType()))
            pairCasts.push_back(op);
    });
    reconcileUnrealizedCasts(pairCasts);
    return success();
}

class TlaLowerDoubleVlControlFlowPass : public PassWrapper<TlaLowerDoubleVlControlFlowPass, OperationPass<ModuleOp>> {
public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TlaLowerDoubleVlControlFlowPass)

    StringRef getArgument() const override
    {
        return "tla-lower-double-vl-control-flow";
    }

    StringRef getName() const override
    {
        return "TlaLowerDoubleVlControlFlowPass";
    }

    void getDependentDialects(DialectRegistry& registry) const override
    {
        registry.insert<LLVM::LLVMDialect>();
    }

    void runOnOperation() override
    {
        IRRewriter rewriter(&getContext());
        if (failed(lowerDoubleVlControlFlow(getOperation(), rewriter)))
            signalPassFailure();
    }
};

} // namespace

std::unique_ptr<mlir::Pass> createTlaLowerDoubleVlControlFlowPass()
{
    return std::make_unique<TlaLowerDoubleVlControlFlowPass>();
}

void registerTlaLowerDoubleVlControlFlowPass()
{
    PassRegistration<TlaLowerDoubleVlControlFlowPass>();
}

} // namespace tla
