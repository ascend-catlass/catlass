/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "Passes/TlaTensorToMemref.h"
#include "PassesCommon.h"
#include "PassesInternal.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/KnownBits.h"

#include <numeric>

namespace tla {
namespace {

// Build the logical scalar-access view described by tla.tensor_desc. This is
// intentionally independent of the ABI memref's physical layout: the
// descriptor carries the logical offset, shape, and strides for both GM and UB
// tensors.
static FailureOr<Value> materializeScalarView(
    OpBuilder& builder, Operation* diagnosticOp, Value tensor, llvm::DenseMap<Value, Value>& baseMemrefCache)
{
    auto descOp = tensor.getDefiningOp<::tla::TensorDescOp>();
    if (!descOp)
        return diagnosticOp->emitError("scalar access expects a materialized tla.tensor_desc source"), failure();

    FailureOr<TensorDescriptor> descOr = descriptorFromTensorDescOp(descOp);
    FailureOr<ParsedTensorInfo> rawInfo = parseTensorInfo(tensor.getType());
    if (failed(descOr) || failed(rawInfo))
        return failure();
    TensorDescriptor& desc = *descOr;
    if (desc.addrspace != "gm" && desc.addrspace != "ub")
        return diagnosticOp->emitError("scalar access requires a GM or UB tensor descriptor"), failure();
    if (!isLinearLayout(desc.layoutTag))
        return diagnosticOp->emitError("scalar access supports only linear RowMajor/ColumnMajor descriptors"),
               failure();
    size_t logicalRank = rawInfo->shape.size();
    if (logicalRank != 1 && logicalRank != 2)
        return diagnosticOp->emitError("scalar access descriptor must have logical rank 1 or 2"), failure();
    if (!validateTensorDescriptor(diagnosticOp, desc, "malformed descriptor for scalar access"))
        return failure();

    FailureOr<Value> base =
        getOrMaterializeDescriptorBaseMemref(builder, diagnosticOp->getLoc(), desc, diagnosticOp, baseMemrefCache);
    if (failed(base))
        return failure();
    auto baseType = dyn_cast<MemRefType>((*base).getType());
    if (!baseType)
        return diagnosticOp->emitError("scalar descriptor base did not materialize as memref"), failure();

    Location loc = diagnosticOp->getLoc();
    auto metadata = builder.create<mlir::memref::ExtractStridedMetadataOp>(loc, *base);
    Value rowOffset = builder.createOrFold<arith::MulIOp>(loc, desc.coord[0], desc.stride[0]);
    Value colOffset = builder.createOrFold<arith::MulIOp>(loc, desc.coord[1], desc.stride[1]);
    Value logicalOffset = builder.createOrFold<arith::AddIOp>(loc, rowOffset, colOffset);
    Value storageOffset = builder.createOrFold<arith::AddIOp>(loc, metadata.getOffset(), logicalOffset);

    SmallVector<Value, 2> sizes;
    SmallVector<Value, 2> strides;
    if (logicalRank == 1) {
        sizes.push_back(desc.shape[1]);
        strides.push_back(desc.stride[1]);
    } else {
        sizes.append({desc.shape[0], desc.shape[1]});
        strides.append({desc.stride[0], desc.stride[1]});
    }

    SmallVector<int64_t, 2> dynamicShape(logicalRank, ShapedType::kDynamic);
    SmallVector<int64_t, 2> dynamicStrides(logicalRank, ShapedType::kDynamic);
    auto layout = StridedLayoutAttr::get(builder.getContext(), ShapedType::kDynamic, dynamicStrides);
    auto viewType = MemRefType::get(dynamicShape, baseType.getElementType(), layout, baseType.getMemorySpace());
    return builder
        .create<mlir::memref::ReinterpretCastOp>(loc, viewType, metadata.getBaseBuffer(), storageOffset, sizes, strides)
        .getResult();
}

static FailureOr<Value> materializeSsbufAddress(OpBuilder& builder, Operation* op, Value tensor, Value index)
{
    auto desc = tensor.getDefiningOp<::tla::TensorDescOp>();
    auto pointer = desc ? desc.getBase().getDefiningOp<::tla::IntToPtrOp>() : ::tla::IntToPtrOp();
    if (!pointer || !getConstantIntValue(pointer.getAddr()))
        return op->emitOpError("SSBuf scalar access requires a static allocation"), failure();

    // LowerPtr assigns the allocation's byte offset before splitting the MIX function.
    // Address zero in this address space is the hardware SSBuf base.
    Location loc = op->getLoc();
    Value slotIndex = builder.createOrFold<arith::IndexCastOp>(loc, builder.getI64Type(), index);
    Value slotBytes = builder.create<arith::ConstantIntOp>(loc, kSsbufSlotBytes, 64);
    Value slotOffset = builder.createOrFold<arith::MulIOp>(loc, slotIndex, slotBytes);
    Value byteOffset = builder.createOrFold<arith::AddIOp>(loc, pointer.getAddr(), slotOffset);
    auto pointerType =
        LLVM::LLVMPointerType::get(builder.getContext(), static_cast<unsigned>(hivm::AddressSpace::SSBUF));
    return builder.create<LLVM::IntToPtrOp>(loc, pointerType, byteOffset).getResult();
}

struct LowerScalarLoad : OpConversionPattern<::tla::ScalarLoadOp> {
    LowerScalarLoad(TypeConverter& converter, MLIRContext* context, llvm::DenseMap<Value, Value>& baseMemrefCache)
        : OpConversionPattern(converter, context), baseMemrefCache(baseMemrefCache)
    {}

    LogicalResult matchAndRewrite(
        ::tla::ScalarLoadOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter) const override
    {
        auto rawInfo = parseTensorInfo(adaptor.getSource().getType());
        if (failed(rawInfo) || adaptor.getIndices().size() != rawInfo->shape.size())
            return op.emitOpError("index count must match logical tensor rank");

        if (rawInfo->addressSpace == ::AddressSpace::ssbuf) {
            auto pointer = materializeSsbufAddress(rewriter, op, adaptor.getSource(), adaptor.getIndices().front());
            if (failed(pointer))
                return failure();
            Location loc = op.getLoc();
            Type elementType = rawInfo->elementType;
            Type storageType = getSsbufStorageType(elementType);
            if (!storageType)
                return op.emitOpError("unsupported SSBuf element type: ") << elementType;
            Value loaded = rewriter.create<LLVM::LoadOp>(loc, storageType, *pointer, kSsbufSlotBytes, true);
            if (storageType != elementType) {
                Type bitsType = rewriter.getIntegerType(elementType.getIntOrFloatBitWidth());
                if (storageType != bitsType)
                    loaded = rewriter.create<LLVM::TruncOp>(loc, bitsType, loaded);
                if (isa<FloatType>(elementType))
                    loaded = rewriter.create<LLVM::BitcastOp>(loc, elementType, loaded);
                else if (bitsType != elementType)
                    loaded = rewriter.create<UnrealizedConversionCastOp>(loc, elementType, loaded).getResult(0);
            }
            rewriter.replaceOp(op, loaded);
            return success();
        }

        FailureOr<Value> view = materializeScalarView(rewriter, op, adaptor.getSource(), baseMemrefCache);
        if (failed(view))
            return failure();
        Type elementType = cast<MemRefType>((*view).getType()).getElementType();
        if (elementType != getTypeConverter()->convertType(op.getResult().getType()))
            return op.emitOpError("unexpected scalar storage type ") << elementType;

        Value loaded = rewriter.create<mlir::memref::LoadOp>(op.getLoc(), *view, adaptor.getIndices());
        rewriter.replaceOp(op, loaded);
        return success();
    }

private:
    llvm::DenseMap<Value, Value>& baseMemrefCache;
};

static Value lowerGmStoreIndex(OpBuilder& builder, Value index)
{
    auto cast = index.getDefiningOp<arith::IndexCastOp>();
    if (!cast || !cast.getIn().getType().isInteger(32))
        return index;
    auto add = cast.getIn().getDefiningOp<arith::AddIOp>();
    if (!add)
        return index;

    auto flags = add.getOverflowFlags() | arith::IntegerOverflowFlags::nsw;
    if (flags == add.getOverflowFlags())
        return index;

    // The caller guarantees that a GM store's index arithmetic does not
    // overflow. Apply the guarantee to the store's index use so that other
    // consumers of the original sum retain their arithmetic semantics.
    Value sum = builder.create<arith::AddIOp>(add.getLoc(), add.getLhs(), add.getRhs(), flags);
    return builder.create<arith::IndexCastOp>(cast.getLoc(), index.getType(), sum);
}

class GmStoreAlignment {
public:
    bool hasEightByteAlignment(Value base)
    {
        return getKnownBits(base).countMinTrailingZeros() >= 3;
    }

private:
    static unsigned getEntryAlignment(BlockArgument base)
    {
        auto func = dyn_cast<func::FuncOp>(base.getOwner()->getParentOp());
        if (!isa<MemRefType>(base.getType()) || !func || base.getOwner() != &func.getBody().front() ||
            !hasRequiredHaccEntryAttrs(func))
            return 0;

        // Take alignment from ABI descriptors of this entry argument. A
        // derived pointer can retain the allocation's alignment in its type.
        unsigned alignment = 0;
        for (Operation* user : base.getUsers()) {
            if (auto desc = dyn_cast<::tla::TensorDescOp>(user)) {
                auto pointer = cast<::tla::TlaTensorType>(desc.getResult().getType()).getPtr();
                if (pointer.getAddrspace() == ::AddressSpace::gm)
                    alignment = std::gcd(alignment, pointer.getAlignment());
            }
        }
        return alignment;
    }

    llvm::KnownBits getKnownBits(Value value)
    {
        if (auto it = knownBits.find(value); it != knownBits.end())
            return it->second;
        llvm::KnownBits bits = inferKnownBits(value);
        knownBits.try_emplace(value, bits);
        return bits;
    }

    llvm::KnownBits inferKnownBits(Value value)
    {
        auto integerType = dyn_cast<IntegerType>(value.getType());
        // C310 lowers index to a 64-bit integer.
        unsigned width = integerType ? integerType.getWidth() : 64;
        llvm::APInt constant;
        if (matchPattern(value, m_ConstantInt(&constant)))
            return llvm::KnownBits::makeConstant(constant.sextOrTrunc(width));
        if (auto argument = dyn_cast<BlockArgument>(value)) {
            llvm::KnownBits bits(width);
            if (unsigned alignment = getEntryAlignment(argument))
                bits.Zero.setLowBits(llvm::countr_zero(alignment));
            return bits;
        }

        // Pointer lowering has already scaled each offset by its source
        // element size. Prove alignment on that byte address expression.
        return llvm::TypeSwitch<Operation*, llvm::KnownBits>(value.getDefiningOp())
            .Case<::tla::IntToPtrOp, mlir::memref::ExtractAlignedPointerAsIndexOp>(
                [&](auto op) { return getKnownBits(op->getOperand(0)); })
            .Case<arith::IndexCastOp, arith::ExtSIOp, arith::TruncIOp>(
                [&](auto op) { return getKnownBits(op.getIn()).sextOrTrunc(width); })
            .Case<arith::IndexCastUIOp, arith::ExtUIOp>(
                [&](auto op) { return getKnownBits(op.getIn()).zextOrTrunc(width); })
            .Case<arith::AddIOp, arith::SubIOp>([&](auto op) {
                return llvm::KnownBits::computeForAddSub(
                    isa<arith::AddIOp>(op), false, false, getKnownBits(op.getLhs()), getKnownBits(op.getRhs()));
            })
            .Case<arith::MulIOp>(
                [&](auto op) { return llvm::KnownBits::mul(getKnownBits(op.getLhs()), getKnownBits(op.getRhs())); })
            .Case<arith::ShLIOp>(
                [&](auto op) { return llvm::KnownBits::shl(getKnownBits(op.getLhs()), getKnownBits(op.getRhs())); })
            .Case<arith::AndIOp>([&](auto op) { return getKnownBits(op.getLhs()) & getKnownBits(op.getRhs()); })
            .Default([&](Operation*) { return llvm::KnownBits(width); });
    }

    llvm::DenseMap<Value, llvm::KnownBits> knownBits;
};

struct LowerScalarStore : OpConversionPattern<::tla::ScalarStoreOp> {
    LowerScalarStore(TypeConverter& converter, MLIRContext* context, llvm::DenseMap<Value, Value>& baseMemrefCache)
        : OpConversionPattern(converter, context), baseMemrefCache(baseMemrefCache)
    {}

    LogicalResult matchAndRewrite(
        ::tla::ScalarStoreOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter) const override
    {
        auto rawInfo = parseTensorInfo(adaptor.getDest().getType());
        if (failed(rawInfo) || adaptor.getIndices().size() != rawInfo->shape.size())
            return op.emitOpError("index count must match logical tensor rank");

        if (rawInfo->addressSpace == ::AddressSpace::ssbuf) {
            auto pointer = materializeSsbufAddress(rewriter, op, adaptor.getDest(), adaptor.getIndices().front());
            if (failed(pointer))
                return failure();
            Location loc = op.getLoc();
            Type storageType = getSsbufStorageType(rawInfo->elementType);
            if (!storageType)
                return op.emitOpError("unsupported SSBuf element type: ") << rawInfo->elementType;
            Value value = adaptor.getValue();
            Type valueType = value.getType();
            if (valueType != storageType) {
                Type bitsType = rewriter.getIntegerType(valueType.getIntOrFloatBitWidth());
                if (isa<FloatType>(valueType))
                    value = rewriter.create<LLVM::BitcastOp>(loc, bitsType, value);
                else if (valueType != bitsType)
                    value = rewriter.create<UnrealizedConversionCastOp>(loc, bitsType, value).getResult(0);
                if (bitsType != storageType)
                    value = rewriter.create<LLVM::ZExtOp>(loc, storageType, value);
            }
            rewriter.replaceOpWithNewOp<LLVM::StoreOp>(op, value, *pointer, kSsbufSlotBytes, true);
            return success();
        }

        FailureOr<Value> view = materializeScalarView(rewriter, op, adaptor.getDest(), baseMemrefCache);
        if (failed(view))
            return failure();
        auto destType = cast<::tla::TlaTensorType>(adaptor.getDest().getType());
        auto pointer = destType.getPtr();
        SmallVector<Value, 2> indices(adaptor.getIndices());
        if (pointer.getAddrspace() == ::AddressSpace::gm && hasC310TargetAttrs(op->getParentOfType<ModuleOp>())) {
            for (Value& index : indices)
                index = lowerGmStoreIndex(rewriter, index);

            // Descriptor offsets and strides count storage elements. For an
            // eight-byte element, they preserve the base address's alignment.
            Type storageType = cast<MemRefType>(view->getType()).getElementType();
            auto desc = adaptor.getDest().getDefiningOp<::tla::TensorDescOp>();
            if (::tla::elementStorageBytes(storageType) == 8 && gmStoreAlignment.hasEightByteAlignment(desc.getBase()))
                rewriter.create<mlir::memref::AssumeAlignmentOp>(op.getLoc(), *view, 8);
        }
        rewriter.replaceOpWithNewOp<mlir::memref::StoreOp>(op, adaptor.getValue(), *view, indices);
        return success();
    }

private:
    llvm::DenseMap<Value, Value>& baseMemrefCache;
    mutable GmStoreAlignment gmStoreAlignment;
};

struct LowerScalarStorageByte : OpConversionPattern<::tla::ScalarStorageByteOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(
        ::tla::ScalarStorageByteOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter) const override
    {
        rewriter.replaceOp(op, adaptor.getSource());
        return success();
    }
};

struct LowerFullScalarOperand : OpConversionPattern<::tla::FullOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(
        ::tla::FullOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter) const override
    {
        rewriter.modifyOpInPlace(op, [&] { op->setOperands(adaptor.getOperands()); });
        return success();
    }
};

// Placement: after tla-lower-tensor-desc, before vector/cube outlining. The
// same conversion changes scalar accesses and their control-flow carriers.
class TlaLowerScalarAccessPass : public PassWrapper<TlaLowerScalarAccessPass, OperationPass<ModuleOp>> {
public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TlaLowerScalarAccessPass)

    StringRef getArgument() const override
    {
        return "tla-lower-scalar-access";
    }
    StringRef getName() const override
    {
        return "TlaLowerScalarAccessPass";
    }
    StringRef getDescription() const override
    {
        return "Lower descriptor-based scalar accesses and carry encoded scalars as storage bytes.";
    }

    void getDependentDialects(DialectRegistry& registry) const override
    {
        registry.insert<
            arith::ArithDialect, cf::ControlFlowDialect, func::FuncDialect, hivm::HIVMDialect, LLVM::LLVMDialect,
            mlir::memref::MemRefDialect, scf::SCFDialect, ::tla::TlaDialect>();
    }

    void runOnOperation() override
    {
        MLIRContext* context = &getContext();
        TypeConverter converter;
        converter.addConversion([context](Type type) { return storageElementType(context, type); });

        llvm::DenseMap<Value, Value> baseMemrefCache;
        RewritePatternSet patterns(context);
        patterns.add<LowerScalarLoad, LowerScalarStore>(converter, context, baseMemrefCache);
        patterns.add<LowerScalarStorageByte, LowerFullScalarOperand>(converter, context);
        populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(patterns, converter);
        populateCallOpTypeConversionPattern(patterns, converter);
        populateBranchOpInterfaceTypeConversionPattern(patterns, converter);
        populateReturnOpTypeConversionPattern(patterns, converter);

        ConversionTarget target(*context);
        target.addIllegalOp<::tla::ScalarLoadOp, ::tla::ScalarStoreOp, ::tla::ScalarStorageByteOp>();
        scf::populateSCFStructuralTypeConversionsAndLegality(converter, patterns, target);
        target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp op) {
            return converter.isSignatureLegal(op.getFunctionType()) && converter.isLegal(&op.getBody());
        });
        target.addDynamicallyLegalOp<func::CallOp>(
            [&](func::CallOp op) { return converter.isSignatureLegal(op.getCalleeType()); });
        target.markUnknownOpDynamicallyLegal([&](Operation* op) { return converter.isLegal(op); });

        if (failed(applyPartialConversion(getOperation(), target, std::move(patterns))))
            signalPassFailure();
    }
};

} // namespace

std::unique_ptr<Pass> createTlaLowerScalarAccessPass()
{
    return std::make_unique<TlaLowerScalarAccessPass>();
}

void registerTlaLowerScalarAccessPass()
{
    PassRegistration<TlaLowerScalarAccessPass>();
}

} // namespace tla
