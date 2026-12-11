// -----------------------------------------------------------------------------------------------------------
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "Dialect/Tla/IR/TlaOps.h"
#include "Passes.h"
#include "PassesCommon.h"
#include "PassesInternal.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/Transforms/BufferViewFlowAnalysis.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/DenseMap.h"

using namespace mlir;

namespace tla {
namespace {

static Type storageType(Type type)
{
    if (isa<IntegerType>(type))
        return IntegerType::get(type.getContext(), elementStorageBits(type));
    return type;
}

static Block* getAllocationBlock(Operation* op)
{
    if (auto vector = op->getParentOfType<VecFuncOp>())
        return &vector.getBody().front();
    return &op->getParentOfType<func::FuncOp>().getBody().front();
}

static LogicalResult validateAllocation(
    MakeRmemTensorOp op, llvm::DenseMap<Operation*, BufferViewFlowAnalysis>& viewFlows)
{
    auto function = op->getParentOfType<func::FuncOp>();
    if (!function)
        return op.emitOpError("expected func.func after tla-lower-func");
    Block* allocationBlock = getAllocationBlock(op);
    BufferViewFlowAnalysis::ValueSetT aliases;
    for (Operation* nested = op; nested->getBlock() != allocationBlock; nested = nested->getParentOp()) {
        Operation* parent = nested->getParentOp();
        if (isa<scf::IfOp, CubeOp, VectorOp>(parent))
            continue;

        Block::BlockArgListType loopArgs;
        if (auto loop = dyn_cast<scf::ForOp>(parent))
            loopArgs = loop.getRegionIterArgs();
        else if (auto loop = dyn_cast<scf::WhileOp>(parent))
            loopArgs = loop.getBeforeArguments();
        else
            return op.emitOpError("unsupported region for rmem allocation");

        auto carriesRmem = [](BlockArgument arg) { return isRmemTensorType(arg.getType()); };
        if (llvm::none_of(loopArgs, carriesRmem) && llvm::none_of(parent->getResultTypes(), isRmemTensorType))
            continue;
        // Hoisting is safe only if different iterations cannot observe the
        // same allocation site as two simultaneously live tensors.
        if (aliases.empty())
            aliases = viewFlows.try_emplace(function, function.getOperation()).first->second.resolve(op.getResult());
        auto isAlias = [&](Value value) { return aliases.contains(value); };
        if (llvm::any_of(loopArgs, isAlias) || llvm::any_of(parent->getResults(), isAlias))
            return op.emitOpError("rmem allocation inside a loop cannot escape that iteration");
    }
    return success();
}

static LogicalResult validateRmem(ModuleOp module, bool& hasRmem)
{
    llvm::DenseMap<Operation*, BufferViewFlowAnalysis> viewFlows;
    auto visit = module.walk([&](Operation* op) {
        if (auto func = dyn_cast<func::FuncOp>(op)) {
            auto signature = func.getFunctionType();
            if (llvm::any_of(signature.getInputs(), isRmemTensorType) ||
                llvm::any_of(signature.getResults(), isRmemTensorType)) {
                func.emitOpError("rmem tensors cannot appear in a function signature");
                return WalkResult::interrupt();
            }
        }
        bool rmemOperand = llvm::any_of(op->getOperandTypes(), isRmemTensorType);
        bool rmemResult = llvm::any_of(op->getResultTypes(), isRmemTensorType);
        if (!rmemOperand && !rmemResult)
            return WalkResult::advance();
        hasRmem = true;
        bool isCarrier = isa<scf::IfOp, scf::ForOp, scf::WhileOp, scf::YieldOp, scf::ConditionOp>(op);
        if (auto alloc = dyn_cast<MakeRmemTensorOp>(op)) {
            if (failed(validateAllocation(alloc, viewFlows)))
                return WalkResult::interrupt();
        } else if (rmemResult && !isCarrier) {
            op->emitOpError("rmem tensors must originate from tla.make_rmem_tensor");
            return WalkResult::interrupt();
        }
        if (rmemOperand) {
            if (!isCarrier && !isa<ScalarLoadOp, ScalarStoreOp>(op)) {
                op->emitOpError("rmem tensors only support scalar indexing and structured control flow");
                return WalkResult::interrupt();
            }
            if (auto vector = op->getParentOfType<VecFuncOp>()) {
                auto isCapture = [&](Value operand) {
                    return isRmemTensorType(operand.getType()) &&
                           !vector.getBody().isAncestor(operand.getParentRegion());
                };
                if (llvm::any_of(op->getOperands(), isCapture)) {
                    op->emitOpError("rmem tensor cannot be captured by tla.vec.func");
                    return WalkResult::interrupt();
                }
            }
        }
        return WalkResult::advance();
    });
    return failure(visit.wasInterrupted());
}

static Value linearizeIndices(OpBuilder& builder, Location loc, TlaTensorType type, ValueRange indices)
{
    SmallVector<int64_t> strides;
    if (failed(getTlaIndexTreeLeaves(type.getLayout().getStride().getTree(), strides)))
        llvm_unreachable("verified rmem tensor layout must have strides");
    Value offset;
    for (auto [index, stride] : llvm::zip_equal(indices, strides)) {
        if (stride == 0)
            continue;
        if (stride != 1) {
            auto scale = builder.create<arith::ConstantIndexOp>(loc, stride);
            index = builder.createOrFold<arith::MulIOp>(loc, index, scale);
        }
        offset = offset ? builder.createOrFold<arith::AddIOp>(loc, offset, index) : index;
    }
    return offset ? offset : builder.create<arith::ConstantIndexOp>(loc, 0).getResult();
}

struct LowerRmemAlloc : OpConversionPattern<MakeRmemTensorOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(MakeRmemTensorOp op, OpAdaptor, ConversionPatternRewriter& rewriter) const override
    {
        if (op->use_empty()) {
            rewriter.eraseOp(op);
            return success();
        }
        auto type = cast<MemRefType>(getTypeConverter()->convertType(op.getResult().getType()));
        OpBuilder::InsertionGuard guard(rewriter);
        Block* block = getAllocationBlock(op);
        rewriter.setInsertionPointToStart(block);
        auto align = rewriter.getI64IntegerAttr(op.getResult().getType().getPtr().getAlignment());
        auto storage = rewriter.create<mlir::memref::AllocaOp>(op.getLoc(), type, align);
        if (isa<VecFuncOp>(block->getParentOp()))
            storage->setAttr(kRmemAllocAttrName, rewriter.getUnitAttr());
        rewriter.replaceOp(op, storage);
        return success();
    }
};

struct LowerRmemLoad : OpConversionPattern<ScalarLoadOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(
        ScalarLoadOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter) const override
    {
        Location loc = op.getLoc();
        Value offset = linearizeIndices(rewriter, loc, op.getSource().getType(), adaptor.getIndices());
        Value value = rewriter.create<mlir::memref::LoadOp>(loc, adaptor.getSource(), ValueRange{offset});
        Type logicalType = op.getResult().getType();
        if (logicalType.isSignlessInteger(1))
            value = rewriter.create<arith::TruncIOp>(loc, logicalType, value);
        else if (logicalType != value.getType())
            value = rewriter.create<UnrealizedConversionCastOp>(loc, logicalType, value).getResult(0);
        rewriter.replaceOp(op, value);
        return success();
    }
};

struct LowerRmemStore : OpConversionPattern<ScalarStoreOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(
        ScalarStoreOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter) const override
    {
        Location loc = op.getLoc();
        Value offset = linearizeIndices(rewriter, loc, op.getDest().getType(), adaptor.getIndices());
        Value value = adaptor.getValue();
        Type elementType = cast<MemRefType>(adaptor.getDest().getType()).getElementType();
        if (value.getType().isSignlessInteger(1))
            value = rewriter.create<arith::ExtUIOp>(loc, elementType, value);
        else if (elementType != value.getType())
            value = rewriter.create<UnrealizedConversionCastOp>(loc, elementType, value).getResult(0);
        rewriter.replaceOpWithNewOp<mlir::memref::StoreOp>(op, value, adaptor.getDest(), ValueRange{offset});
        return success();
    }
};

class TlaLowerRmemPass : public PassWrapper<TlaLowerRmemPass, OperationPass<ModuleOp>> {
public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TlaLowerRmemPass)

    StringRef getArgument() const override
    {
        return "tla-lower-rmem";
    }
    StringRef getDescription() const override
    {
        return "Lower rmem tensors to private scalar storage.";
    }

    void getDependentDialects(DialectRegistry& registry) const override
    {
        registry.insert<arith::ArithDialect, mlir::memref::MemRefDialect, scf::SCFDialect>();
    }

    void runOnOperation() override
    {
        ModuleOp module = getOperation();
        bool hasRmem = false;
        if (failed(validateRmem(module, hasRmem)))
            return signalPassFailure();
        if (!hasRmem)
            return;

        TypeConverter converter;
        converter.addConversion([](Type type) -> Type {
            if (!isRmemTensorType(type))
                return type;
            auto tensor = cast<TlaTensorType>(type);
            Type element = storageType(tensor.getPtr().getPointee());
            SmallVector<int64_t> shape, strides;
            auto layout = tensor.getLayout();
            if (failed(getTlaIndexTreeLeaves(layout.getShape().getTree(), shape)) ||
                failed(getTlaIndexTreeLeaves(layout.getStride().getTree(), strides)))
                return {};
            auto size = getRmemStorageSize(shape, strides, elementStorageBytes(element));
            return succeeded(size) ? MemRefType::get({*size}, element) : MemRefType{};
        });
        ConversionTarget target(getContext());
        target.addIllegalOp<MakeRmemTensorOp>();
        target.addDynamicallyLegalOp<ScalarLoadOp>(
            [](ScalarLoadOp op) { return !isRmemTensorType(op.getSource().getType()); });
        target.addDynamicallyLegalOp<ScalarStoreOp>(
            [](ScalarStoreOp op) { return !isRmemTensorType(op.getDest().getType()); });
        target.markUnknownOpDynamicallyLegal([&](Operation* op) { return converter.isLegal(op); });
        RewritePatternSet patterns(&getContext());
        patterns.add<LowerRmemAlloc, LowerRmemLoad, LowerRmemStore>(converter, &getContext());
        scf::populateSCFStructuralTypeConversionsAndLegality(converter, patterns, target);
        if (failed(applyPartialConversion(module, target, std::move(patterns))))
            signalPassFailure();
    }
};

} // namespace

std::unique_ptr<Pass> createTlaLowerRmemPass()
{
    return std::make_unique<TlaLowerRmemPass>();
}

void registerTlaLowerRmemPass()
{
    PassRegistration<TlaLowerRmemPass>();
}

} // namespace tla
