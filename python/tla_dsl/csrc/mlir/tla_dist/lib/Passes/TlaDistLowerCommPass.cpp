// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "Dialect/Tla/IR/TlaOps.h"
#include "Dialect/TlaDist/IR/TlaDistDialect.h"
#include "Dialect/TlaDist/IR/TlaDistOps.h"
#include "Passes/TlaDistPasses.h"
#include "host_device/shmem_common_types.h"

#include "Passes/PipelineExtension.h"
#include "Passes/TlaTensorDescriptor.h"
#include "bishengir/Dialect/HIVMRegbaseIntrins/IR/HIVMRegbaseIntrins.h"
#include "Passes/TlaTensorToMemref.h"

#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <string>
#include <type_traits>
#include <optional>

using namespace mlir;

namespace tla_dist {
namespace {

StringRef rdmaBackend(ModuleOp module)
{
    Attribute attr = module->getAttr(kRdmaBackendAttr);
    if (!attr)
        return "NONE";
    auto backend = dyn_cast<StringAttr>(attr);
    return backend ? backend.getValue() : StringRef();
}

bool rdmaEnabled(Operation* op)
{
    return rdmaBackend(op->getParentOfType<ModuleOp>()) != "NONE";
}

bool isInsideVectorRegion(Operation* op)
{
    for (Operation* parent = op ? op->getParentOp() : nullptr; parent; parent = parent->getParentOp()) {
        if (parent->getName().getStringRef() == "tla.vector")
            return true;
    }
    return false;
}

void annotateAivRuntimeCall(func::FuncOp function)
{
    MLIRContext* context = function.getContext();
    function->setAttr(hacc::stringifyEnum(hacc::HACCToLLVMIRTranslateAttr::ALWAYS_INLINE), UnitAttr::get(context));
    function->setAttr(hivm::TFuncCoreTypeAttr::name, hivm::TFuncCoreTypeAttr::get(context, hivm::TFuncCoreType::AIV));
    function->setAttr("llvm.emit_c_interface", UnitAttr::get(context));
}

func::FuncOp getOrCreateAivRuntimeCall(
    ModuleOp module, StringRef name, ArrayRef<Type> operandTypes, ArrayRef<Type> resultTypes = {})
{
    func::FuncOp function = ::tla::getOrCreateRuntimeCall(module, name, operandTypes, resultTypes);
    annotateAivRuntimeCall(function);
    return function;
}

// SIMT callees take scalar values (including byte addresses) with the Davinci callable convention.
func::FuncOp getOrCreateSimtCallableFunc(
    ModuleOp module, StringRef name, ArrayRef<Type> operandTypes, ArrayRef<Type> resultTypes = {})
{
    auto fn = ::tla::getOrCreateRuntimeCall(module, name, operandTypes, resultTypes);
    auto* ctx = module.getContext();
    fn->setAttr(hacc::stringifyEnum(hacc::HACCToLLVMIRTranslateAttr::ALWAYS_INLINE), UnitAttr::get(ctx));
    fn->setAttr(hivm::TFuncCoreTypeAttr::name, hivm::TFuncCoreTypeAttr::get(ctx, hivm::TFuncCoreType::AIV));
    fn->setAttr(hivm_regbaseintrins::kDavinciCallingConvAttrName, hivm_regbaseintrins::SIMT_CallableAttr::get(ctx));
    return fn;
}

// Dynamic GM kernel arguments use a four-slot memref ABI, whereas linear
// pointer-backed GM views and the copy/SHMEM C-interface templates use rank 2.
// Build a private descriptor for a copy operand. Other users retain the
// original tensor descriptor and its base representation.
FailureOr<Value> normalizeLinearGmCopyOperand(Value tensor, OpBuilder& builder)
{
    auto operation = tensor.getDefiningOp<::tla::TensorDescOp>();
    if (!operation)
        return failure();
    Value base = operation.getBase();
    auto baseType = dyn_cast<MemRefType>(base.getType());
    if (!baseType || baseType.getRank() != 4)
        return failure();
    // Only a logical rank-2 tensor maps directly to the first two ABI dimensions.
    SmallVector<int64_t, 2> coordLeaves;
    if (failed(::tla::getTlaIndexTreeLeaves(operation.getResult().getType().getCoord().getTree(), coordLeaves)) ||
        coordLeaves.size() != 2)
        return failure();
    auto info = ::tla::decodeTensorTypeInfo(operation.getResult().getType());
    if (failed(info) || info->addressSpace != "gm" || info->rank != 2 || !::tla::isLinearLayout(info->layoutTag))
        return failure();

    auto metadata = builder.create<mlir::memref::ExtractStridedMetadataOp>(operation.getLoc(), base);
    auto layout = StridedLayoutAttr::get(
        builder.getContext(), ShapedType::kDynamic, ArrayRef<int64_t>{ShapedType::kDynamic, ShapedType::kDynamic});
    auto runtimeType = MemRefType::get(
        {ShapedType::kDynamic, ShapedType::kDynamic}, baseType.getElementType(), layout, baseType.getMemorySpace());
    // Preserve the storage offset and root layout. Tile coordinates remain in
    // tensor_desc and must not be applied here (the runtime applies them once).
    Value normalized = builder
                           .create<mlir::memref::ReinterpretCastOp>(
                               operation.getLoc(), runtimeType, base, metadata.getOffset(),
                               ValueRange{metadata.getSizes()[0], metadata.getSizes()[1]},
                               ValueRange{metadata.getStrides()[0], metadata.getStrides()[1]})
                           .getResult();
    Operation* copyDescriptor = builder.clone(*operation.getOperation());
    copyDescriptor->setOperand(0, normalized);
    return copyDescriptor->getResult(0);
}

// Mark the original kernel before SHMEM pointer lowering and MIX splitting.
constexpr llvm::StringLiteral kCommKernelAttr = "tla_dist.contains_communication";

int64_t constant(Value value)
{
    llvm::APInt bits;
    return matchPattern(value, m_ConstantInt(&bits)) ? bits.getSExtValue() : -1;
}

// MTE stages whole 32-byte UB blocks for each row, even when the last block
// contains only a few payload bytes. Dynamic extents remain caller-managed.
LogicalResult checkMteScratch(
    Operation* op, const ::tla::TensorDescriptor& src, const ::tla::TensorDescriptor& dst,
    const ::tla::TensorDescriptor& ub)
{
    auto capacity = ::tla::getStaticAllocationElementCount(ub.base);
    int64_t rows = std::min(constant(src.originShape[0]), constant(dst.originShape[0]));
    int64_t cols = std::min(constant(src.originShape[1]), constant(dst.originShape[1]));
    int64_t row = constant(ub.coord[0]), col = constant(ub.coord[1]);
    int64_t stride = constant(ub.stride[0]), colStride = constant(ub.stride[1]);
    if (failed(capacity) || rows <= 0 || cols <= 0 || row < 0 || col < 0 || stride <= 0 || colStride <= 0)
        return success();
    if (col > *capacity / colStride || row > (*capacity - col * colStride) / stride)
        return op->emitOpError("MTE scratch offset exceeds allocation");
    int64_t available = *capacity - col * colStride - row * stride;
    int64_t elementsPerBlock = 256 / ub.elementType.getIntOrFloatBitWidth();
    if ((cols - 1) / elementsPerBlock + 1 > available / rows / elementsPerBlock)
        return op->emitOpError("MTE scratch allocation is too small for 32-byte padded rows");
    return success();
}

// SHMEM uses the scratch as raw storage. Pass a byte memref whose start is
// the actual tile address, including the offset from its backing allocation.
FailureOr<Value> buildControlBuffer(
    Operation* op, const ::tla::TensorDescriptor& desc, int64_t bytes, PatternRewriter& rewriter)
{
    auto capacity = ::tla::getStaticAllocationElementCount(desc.base);
    if (failed(capacity) || desc.addrspace != "ub" || desc.layoutTag != ::LayoutTag::RowMajor ||
        !desc.elementType.isIntOrFloat() || cast<::tla::PtrType>(desc.base.getType()).getAlignment() % 32 != 0)
        return op->emitOpError("requires a statically sized, 32-byte aligned UB allocation"), failure();
    int64_t bits = desc.elementType.getIntOrFloatBitWidth();
    int64_t row = constant(desc.coord[0]), col = constant(desc.coord[1]);
    int64_t rows = constant(desc.originShape[0]), cols = constant(desc.originShape[1]);
    int64_t stride = constant(desc.stride[0]);
    if (bits < 8 || bits % 8 || row < 0 || col < 0 || rows <= 0 || cols <= 0 || stride < cols ||
        constant(desc.stride[1]) != 1)
        return op->emitOpError("requires a statically known contiguous UB scratch region"), failure();
    int64_t elementBytes = bits / 8;
    int64_t requiredElements = (bytes + elementBytes - 1) / elementBytes;
    int64_t requiredRows = (requiredElements - 1) / cols + 1;
    if (rows < requiredRows || (requiredRows > 1 && stride != cols))
        return op->emitOpError("UB scratch tile has insufficient contiguous space"), failure();

    // Check the element offset before multiplying row by stride.
    if (col > *capacity || row > (*capacity - col) / stride)
        return op->emitOpError("UB scratch offset exceeds allocation"), failure();
    int64_t offsetElements = row * stride + col;
    if (*capacity - offsetElements < requiredElements)
        return op->emitOpError("UB scratch exceeds remaining allocation capacity"), failure();
    int64_t offsetBytes = offsetElements * elementBytes;
    if (offsetBytes % 32 != 0)
        return op->emitOpError("UB scratch tile start must be 32-byte aligned"), failure();

    Location loc = op->getLoc();
    auto ptr = desc.base.getDefiningOp<::tla::IntToPtrOp>();
    Value address = ::tla::castValueToI64(rewriter, loc, ptr.getAddr());
    if (offsetBytes)
        address =
            rewriter.create<arith::AddIOp>(loc, address, rewriter.create<arith::ConstantIntOp>(loc, offsetBytes, 64));
    auto space = cast<MemRefType>(desc.bridgedBaseMemrefType).getMemorySpace();
    auto bufferType = MemRefType::get({bytes}, rewriter.getI8Type(), AffineMap(), space);
    Value buffer = rewriter.create<hivm::PointerCastOp>(loc, bufferType, address).getResult();
    // Match the descriptor ABI of the device helper. A fully static memref
    // would let HIVMC select its bare-pointer calling convention for quiet.
    return ::tla::castMemrefToType(rewriter, loc, buffer, ::tla::getDynamicStridedMemrefType(bufferType));
}

// Allocate once per site, even in a loop. Initialize each time the constructor runs.
void lowerSubmitState(SubmitStateOp op, func::FuncOp function)
{
    OpBuilder builder = OpBuilder::atBlockBegin(&function.front());
    Location loc = op.getLoc();
    Value one = builder.create<LLVM::ConstantOp>(loc, builder.getI32IntegerAttr(1));
    Value slot =
        builder.create<LLVM::AllocaOp>(loc, LLVM::LLVMPointerType::get(op.getContext()), builder.getI64Type(), one, 8);
    builder.setInsertionPoint(op);
    Value zero = builder.create<LLVM::ConstantOp>(loc, builder.getI64IntegerAttr(0));
    builder.create<LLVM::StoreOp>(loc, zero, slot);
    op.getState().replaceAllUsesWith(slot);
    op.erase();
}

template <typename NbiOp>
class LowerNbiPattern final : public OpRewritePattern<NbiOp> {
public:
    LowerNbiPattern(MLIRContext* context, DenseMap<Value, Value>& baseMemrefCache)
        : OpRewritePattern<NbiOp>(context, /*benefit=*/3), baseMemrefCache(baseMemrefCache)
    {}

    LogicalResult matchAndRewrite(NbiOp operation, PatternRewriter& rewriter) const override
    {
        if (!isInsideVectorRegion(operation.getOperation()))
            return operation->emitOpError("must be nested inside a tla.vector region"), failure();
        constexpr bool isGet = std::is_same_v<NbiOp, GetNbiOp>;
        StringRef direction = isGet ? "get" : "put";
        StringRef transport = operation.getTransport();
        if (transport == "rdma" && !rdmaEnabled(operation))
            return operation.emitOpError("RDMA is not enabled for this module"), failure();
        if (transport != "mte" && transport != "rdma" && transport != "udma")
            return operation->emitOpError("transport must be 'mte', 'rdma', or 'udma'"), failure();
        Value dstTile = operation.getDst();
        Value srcTile = operation.getSrc();
        Value pe = operation.getPe();

        auto dstDescOp = dstTile.getDefiningOp<::tla::TensorDescOp>();
        auto srcDescOp = srcTile.getDefiningOp<::tla::TensorDescOp>();
        if (!dstDescOp || !srcDescOp)
            return rewriter.notifyMatchFailure(
                operation.getOperation(), "expected tensor_desc operands from tla-lower-tensor-desc");
        FailureOr<::tla::TensorDescriptor> dstDescOr = ::tla::descriptorFromTensorDescOp(dstDescOp);
        FailureOr<::tla::TensorDescriptor> srcDescOr = ::tla::descriptorFromTensorDescOp(srcDescOp);
        if (failed(dstDescOr) || failed(srcDescOr))
            return rewriter.notifyMatchFailure(operation.getOperation(), "failed to decode tensor descriptors");
        const ::tla::TensorDescriptor& dstDesc = *dstDescOr;
        const ::tla::TensorDescriptor& srcDesc = *srcDescOr;
        bool gmToGm = srcDesc.addrspace == "gm" && dstDesc.addrspace == "gm";
        bool gmToUb = srcDesc.addrspace == "gm" && dstDesc.addrspace == "ub";
        bool ubToGm = srcDesc.addrspace == "ub" && dstDesc.addrspace == "gm";
        if (!gmToGm && !gmToUb && !ubToGm)
            return operation->emitOpError("requires GM -> GM, GM -> UB, or UB -> GM"), failure();
        if (!gmToGm && transport != "mte")
            return operation->emitOpError("GM <-> UB is only supported for MTE"), failure();
        if (gmToUb && !isGet)
            return operation->emitOpError("GM -> UB requires get_nbi"), failure();
        if (ubToGm && isGet)
            return operation->emitOpError("UB -> GM requires put_nbi"), failure();
        if (srcDesc.layoutTag != ::LayoutTag::RowMajor || dstDesc.layoutTag != ::LayoutTag::RowMajor)
            return operation->emitOpError("requires row-major src and dst"), failure();
        auto hasUnitColumnStride = [](const ::tla::TensorDescriptor& desc) {
            llvm::APInt stride;
            return matchPattern(desc.stride[1], m_ConstantInt(&stride)) && stride == 1;
        };
        if (!hasUnitColumnStride(srcDesc))
            return operation->emitOpError("requires src column stride of 1; dynamic strides must be provably 1"),
                   failure();
        if (!hasUnitColumnStride(dstDesc))
            return operation->emitOpError("requires dst column stride of 1; dynamic strides must be provably 1"),
                   failure();
        if (srcDesc.elementType != dstDesc.elementType)
            return operation->emitOpError("requires identical src/dst element types"), failure();
        std::string spelling;
        llvm::raw_string_ostream os(spelling);
        Type type = srcDesc.elementType;
        if (auto integer = dyn_cast<IntegerType>(type); integer && integer.isSigned())
            type = IntegerType::get(type.getContext(), integer.getWidth());
        type.print(os);
        StringRef dtype = llvm::StringSwitch<StringRef>(spelling)
#define RMA_TYPE(mlirName, device, suffix) .Case(mlirName, #device)
#include "RemoteCopyTypes.inc"
#undef RMA_TYPE
                              .Default("");
        if (dtype.empty())
            return operation->emitOpError("unsupported remote copy element type ") << srcDesc.elementType, failure();
        bool compact = operation->hasAttr("compact");
        if (compact && (!ubToGm || transport != "mte"))
            return operation->emitOpError("compact requires MTE UB -> GM"), failure();
        bool enableAtomicAdd = operation->hasAttr("atomic_add");
        if (enableAtomicAdd && (!srcDesc.elementType.isF32() || compact))
            return operation->emitOpError("atomic ADD requires f32 and non-compact copy"), failure();
        if (enableAtomicAdd && (transport != "mte" || dstDesc.addrspace != "gm"))
            return operation->emitOpError("atomic ADD requires MTE and a GM destination"), failure();

        auto resources = operation.getResources();
        Value ubTile = resources.empty() ? Value{} : resources.front();
        auto action = operation.getActionAttr();
        IntegerAttr eventId = operation.getEventIdAttr();
        std::optional<::tla::TensorDescriptor> ubDesc;
        if (gmToGm) {
            if (!ubTile || !eventId)
                return operation->emitOpError("requires both a UB scratch tensor and event_id"), failure();
            auto ubDescOp = ubTile.getDefiningOp<::tla::TensorDescOp>();
            if (!ubDescOp)
                return rewriter.notifyMatchFailure(operation, "expected UB tensor_desc operand");
            auto decoded = ::tla::descriptorFromTensorDescOp(ubDescOp);
            if (failed(decoded))
                return operation->emitOpError("failed to decode UB descriptor"), failure();
            ubDesc = *decoded;
            if (transport == "mte" && ubDesc->addrspace != "ub")
                return operation->emitOpError("requires its scratch tensor in UB"), failure();
            if (transport == "mte" && ubDesc->elementType != srcDesc.elementType)
                return operation->emitOpError("requires identical src and UB scratch element types"), failure();
            if (transport == "mte" && failed(checkMteScratch(operation, srcDesc, dstDesc, *ubDesc)))
                return failure();
        } else if (ubTile || eventId) {
            return operation->emitOpError("this route does not accept ub_tensor or event_id"), failure();
        }
        std::string route = gmToGm ? "gm_row_major_to_gm_row_major" :
                            gmToUb ? "gm_row_major_to_ub_row_major" :
                                     "ub_row_major_to_gm_row_major";
        std::string calleeName = "shmem_remote_" + direction.str() + "_" + route + "_" + dtype.str();
        if (compact)
            calleeName += "_compact";

        if (transport != "mte") {
            calleeName = "shmem_" + transport.str() + "_" + direction.str();
            if (action)
                calleeName += "_" + action.getValue().str();
            if (auto order = operation.getOrderAttr(); order && order.getInt() != 0)
                calleeName += order.getInt() == 0b101 ? "_ro" : "_so";
            if (operation.getFenceAttr())
                calleeName += "_fence";
            if (!srcDesc.elementType.isF32())
                calleeName += "_" + dtype.str();
        }

        auto buildRuntimeMemref = [&](const ::tla::TensorDescriptor& descriptor) -> FailureOr<Value> {
            FailureOr<Value> base = ::tla::getOrMaterializeDescriptorBaseMemref(
                rewriter, operation->getLoc(), descriptor, operation.getOperation(), baseMemrefCache);
            if (failed(base))
                return failure();
            auto baseType = dyn_cast<MemRefType>((*base).getType());
            if (!baseType)
                return failure();
            MemRefType runtimeType = ::tla::getDynamicStridedMemrefType(baseType);
            return ::tla::castMemrefToType(rewriter, operation->getLoc(), *base, runtimeType);
        };

        FailureOr<Value> srcMemref = buildRuntimeMemref(srcDesc);
        FailureOr<Value> dstMemref = buildRuntimeMemref(dstDesc);
        if (failed(srcMemref) || failed(dstMemref))
            return operation->emitOpError("failed to materialize runtime memrefs"), failure();

        SmallVector<Value, 40> operands = {*srcMemref, *dstMemref};
        if (ubDesc) {
            // Explicit UDMA uses the base address of the first 64-byte WQE.
            int64_t bytes = action ? 64 : (transport == "rdma" ? 128 : 256);
            auto ubMemref = transport == "mte" ? buildRuntimeMemref(*ubDesc) :
                                                 buildControlBuffer(operation, *ubDesc, bytes, rewriter);
            if (failed(ubMemref))
                return operation->emitOpError("failed to materialize the UB scratch runtime memref"), failure();
            operands.push_back(*ubMemref);
        }
        auto payload = ::tla::buildCopyPayloadForRoute(rewriter, operation->getLoc(), srcDesc, dstDesc);
        operands.append(payload.begin(), payload.end());
        if (transport == "mte" && ubDesc) {
            auto ubPayload = ::tla::buildCopyPayloadForDescriptor(rewriter, operation->getLoc(), *ubDesc);
            operands.append(ubPayload.begin(), ubPayload.end());
        }
        operands.push_back(pe);
        if (transport == "rdma" || transport == "udma")
            operands.push_back(operation.getQpIdx());
        if (gmToGm)
            operands.push_back(rewriter.create<arith::ConstantIntOp>(operation.getLoc(), eventId.getInt(), 32));
        if (action)
            operands.push_back(resources.back());
        SmallVector<Type, 40> operandTypes;
        for (Value value : operands)
            operandTypes.push_back(value.getType());
        func::FuncOp callee =
            getOrCreateAivRuntimeCall(operation->template getParentOfType<ModuleOp>(), calleeName, operandTypes);

        // MTE GET/PUT accumulates at the local/remote destination respectively.
        Type dstElementType = cast<MemRefType>((*dstMemref).getType()).getElementType();
        if (enableAtomicAdd) {
            auto modeAttr = hivm::AtomicKindAttr::get(rewriter.getContext(), hivm::AtomicKind::ADD);
            rewriter.create<hivm::SetAtomicOp>(operation->getLoc(), modeAttr, TypeAttr::get(dstElementType));
        }
        rewriter.create<func::CallOp>(operation->getLoc(), callee, operands);
        if (enableAtomicAdd) {
            auto modeAttr = hivm::AtomicKindAttr::get(rewriter.getContext(), hivm::AtomicKind::NONE);
            rewriter.create<hivm::SetAtomicOp>(operation->getLoc(), modeAttr, TypeAttr::get(dstElementType));
        }
        rewriter.eraseOp(operation);
        return success();
    }

private:
    DenseMap<Value, Value>& baseMemrefCache;
};

static std::string getRmaElementTypeSuffix(Type ty)
{
    if (ty.isF16())
        return "half";
    if (ty.isBF16())
        return "bfloat16";
    if (ty.isF32())
        return "float";
    if (auto integer = dyn_cast<IntegerType>(ty)) {
        unsigned width = integer.getWidth();
        if (width == 8 || width == 16 || width == 32 || width == 64)
            return "int" + std::to_string(width); // Copies preserve signed and unsigned bits.
    }
    return {};
}

FailureOr<Value> getRmaViewAddress(PatternRewriter& rw, Location loc, Value tensor, bool simt)
{
    if (simt) {
        // SIMT outlining folds the view offset into the launch pointer and
        // resolves tensor_ptr_with_coord against the outlined buffer parameter.
        auto ptrType = cast<::tla::TlaTensorType>(tensor.getType()).getPtr();
        Value ptr = rw.create<::tla::TensorPtrWithCoordOp>(loc, ptrType, tensor);
        return rw.create<::tla::PtrToIntOp>(loc, rw.getI64Type(), ptr).getResult();
    }

    auto op = tensor.getDefiningOp<::tla::TensorDescOp>();
    if (!op)
        return failure();
    auto desc = ::tla::descriptorFromTensorDescOp(op);
    if (failed(desc))
        return failure();
    Value address;
    if (auto ptr = desc->base.getDefiningOp<::tla::IntToPtrOp>()) {
        address = ptr.getAddr();
    } else if (isa<MemRefType>(desc->base.getType())) {
        Value index = rw.create<memref::ExtractAlignedPointerAsIndexOp>(loc, desc->base);
        address = rw.create<arith::IndexCastOp>(loc, rw.getI64Type(), index);
    } else {
        return failure();
    }
    if (Value offset = ::tla::descriptorViewElementOffset(rw, loc, *desc)) {
        Value elements = rw.createOrFold<arith::IndexCastOp>(loc, rw.getI64Type(), offset);
        Value bytes = rw.create<arith::ConstantIntOp>(loc, desc->elementType.getIntOrFloatBitWidth() / 8, 64);
        Value byteOffset = rw.createOrFold<arith::MulIOp>(loc, elements, bytes);
        address = rw.createOrFold<arith::AddIOp>(loc, address, byteOffset);
    }
    return address;
}

LogicalResult replaceWithRmaCall(
    Operation* op, PatternRewriter& rw, StringRef name, SmallVectorImpl<Value>& args, bool simt)
{
    for (Value& arg : args) {
        if (!isa<::tla::TlaTensorType>(arg.getType()))
            continue;
        auto address = getRmaViewAddress(rw, op->getLoc(), arg, simt);
        if (failed(address))
            return op->emitOpError("cannot resolve the RMA tensor view address");
        arg = *address;
    }
    SmallVector<Type> inputs(ValueRange(args).getTypes()), outputs(op->getResultTypes());
    auto module = op->getParentOfType<ModuleOp>();
    auto fn = simt ? getOrCreateSimtCallableFunc(module, name, inputs, outputs) :
                     getOrCreateAivRuntimeCall(module, name, inputs, outputs);
    rw.replaceOpWithNewOp<func::CallOp>(op, fn, args);
    return success();
}

template <typename Op>
class LowerScalarRmaPattern final : public OpRewritePattern<Op> {
public:
    using OpRewritePattern<Op>::OpRewritePattern;
    LogicalResult matchAndRewrite(Op op, PatternRewriter& rw) const override
    {
        SmallVector<Value> args(op->getOperands());
        auto info = ::tla::decodeTensorTypeInfo(args.front().getType());
        if (failed(info))
            return rw.notifyMatchFailure(op, "cannot decode scalar RMA tensor type");
        StringRef mnemonic = op->getName().stripDialect();
        std::string name = "dist_" + mnemonic.str() + "_" + getRmaElementTypeSuffix(info->elementType);
        constexpr bool simt = std::is_same_v<Op, SimtPOp> || std::is_same_v<Op, SimtGOp>;
        return replaceWithRmaCall(op, rw, name, args, simt);
    }
};

template <typename Op>
class LowerLinearRmaCopyPattern final : public OpRewritePattern<Op> {
public:
    using OpRewritePattern<Op>::OpRewritePattern;
    LogicalResult matchAndRewrite(Op op, PatternRewriter& rw) const override
    {
        StringRef mnemonic = op->getName().stripDialect();
        bool simt = mnemonic.consume_front("simt_");
        std::string name = simt ? "dist_simt_" : "dist_";
        SmallVector<Value> args(op->getOperands());
        StringRef scope = "thread";
        if constexpr (!std::is_same_v<Op, PutOp> && !std::is_same_v<Op, GetOp>)
            scope = op.getScope();
        auto srcInfo = ::tla::decodeTensorTypeInfo(op.getSrc().getType());
        auto dstInfo = ::tla::decodeTensorTypeInfo(op.getDst().getType());
        if (failed(srcInfo) || failed(dstInfo))
            return rw.notifyMatchFailure(op, "cannot decode linear RMA tensor types");
        bool udma = false;
        if constexpr (std::is_same_v<Op, SimtPutNbiOp> || std::is_same_v<Op, SimtGetNbiOp>) {
            udma = static_cast<bool>(op.getQp());
            if (udma) {
                name += "udma_";
                // UDMA helpers take bytes; other copy helpers take elements.
                auto bytes = srcInfo->elementType.getIntOrFloatBitWidth() / 8;
                auto scale = rw.create<arith::ConstantIntOp>(op.getLoc(), bytes, 32);
                args[2] = rw.create<arith::MulIOp>(op.getLoc(), op.getCount(), scale);
            }
        }
        name += mnemonic.str();
        if (scope != "thread")
            name += "_" + scope.str();
        if (!udma) {
            bool ub = srcInfo->addressSpace == "ub" || dstInfo->addressSpace == "ub";
            name += (ub ? "_ub_" : "_gm_") + getRmaElementTypeSuffix(srcInfo->elementType);
        }
        return replaceWithRmaCall(op, rw, name, args, simt);
    }
};

class LowerSimtQuietPattern final : public OpRewritePattern<SimtQuietOp> {
public:
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(SimtQuietOp op, PatternRewriter& rewriter) const override
    {
        auto callee = getOrCreateSimtCallableFunc(
            op->getParentOfType<ModuleOp>(), "dist_simt_quiet_" + op.getScope().str(),
            {op.getPe().getType(), op.getQp().getType()});
        rewriter.replaceOpWithNewOp<func::CallOp>(op, callee, ValueRange{op.getPe(), op.getQp()});
        return success();
    }
};

template <typename Op>
class LowerShmemPtrPattern final : public OpRewritePattern<Op> {
public:
    using OpRewritePattern<Op>::OpRewritePattern;

    LogicalResult matchAndRewrite(Op op, PatternRewriter& rewriter) const override
    {
        Location loc = op.getLoc();
        Type addressType = rewriter.getI64Type();
        Value address = rewriter.create<::tla::PtrToIntOp>(loc, addressType, op.getPtr()).getResult();
        ModuleOp module = op->template getParentOfType<ModuleOp>();
        constexpr bool simt = std::is_same_v<Op, SimtShmemPtrOp>;
        Type inputs[] = {addressType, rewriter.getI32Type()};
        auto callee = simt ? getOrCreateSimtCallableFunc(module, "dist_simt_ptr", inputs, {addressType}) :
                             getOrCreateAivRuntimeCall(module, "shmem_ptr_addr", inputs, {addressType});
        Value remote = rewriter.create<func::CallOp>(loc, callee, ValueRange{address, op.getPe()}).getResult(0);
        rewriter.replaceOpWithNewOp<::tla::IntToPtrOp>(op, op.getRemote().getType(), remote);
        return success();
    }
};

template <typename Op, bool Simt = false>
class LowerPeQueryPattern final : public OpRewritePattern<Op> {
public:
    using OpRewritePattern<Op>::OpRewritePattern;

    LogicalResult matchAndRewrite(Op op, PatternRewriter& rewriter) const override
    {
        auto module = op->template getParentOfType<ModuleOp>();
        auto name = "tla_dist_" + op->getName().stripDialect().str();
        SmallVector<Type> inputs(op->getOperandTypes());
        auto callee = Simt ? getOrCreateSimtCallableFunc(module, name, inputs, {rewriter.getI32Type()}) :
                             getOrCreateAivRuntimeCall(module, name, inputs, {rewriter.getI32Type()});
        rewriter.replaceOpWithNewOp<func::CallOp>(op, callee, op->getOperands());
        return success();
    }
};

template <typename Op>
class LowerSignalOrWaitPattern final : public OpRewritePattern<Op> {
public:
    using OpRewritePattern<Op>::OpRewritePattern;

    LogicalResult matchAndRewrite(Op op, PatternRewriter& rewriter) const override
    {
        auto ptr = op.getAddr();
        std::string name = "tla_dist_" + op->getName().stripDialect().str();
        if constexpr (std::is_same_v<Op, WaitOp> || std::is_same_v<Op, WaitUntilOp>) {
            Type pointeeType = ptr.getType().getPointee();
            if (pointeeType.isF32()) {
                name += "_float";
            } else {
                auto integerType = cast<IntegerType>(pointeeType);
                name += (integerType.isUnsigned() ? "_uint" : "_int") + std::to_string(integerType.getWidth());
            }
        }

        SmallVector<Value> args(op->getOperands());
        args.front() = rewriter.create<::tla::PtrToIntOp>(op.getLoc(), rewriter.getI64Type(), ptr).getResult();
        SmallVector<Type> operandTypes(ValueRange(args).getTypes());
        SmallVector<Type> resultTypes(op->getResultTypes());
        ModuleOp module = op->template getParentOfType<ModuleOp>();
        auto callee = getOrCreateAivRuntimeCall(module, name, operandTypes, resultTypes);
        rewriter.replaceOpWithNewOp<func::CallOp>(op, callee, args);
        return success();
    }
};

class LowerShmemPtrAndSignalOrWaitPass final
    : public PassWrapper<LowerShmemPtrAndSignalOrWaitPass, OperationPass<ModuleOp>> {
public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerShmemPtrAndSignalOrWaitPass)

    StringRef getArgument() const override
    {
        return "tla_dist-lower-shmem-ptr-and-signal-or-wait";
    }

    void getDependentDialects(DialectRegistry& registry) const override
    {
        registry.insert<
            ::tla::TlaDialect, arith::ArithDialect, func::FuncDialect, hivm::HIVMDialect,
            hivm_regbaseintrins::HIVMRegbaseIntrinsDialect, hacc::HACCDialect>();
    }

    void runOnOperation() override
    {
        ModuleOp module = getOperation();
        for (auto function : module.getOps<func::FuncOp>()) {
            if (containsCommunication(function))
                function->setAttr(kCommKernelAttr, UnitAttr::get(&getContext()));
        }
        ConversionTarget target(getContext());
        target.addIllegalOp<ShmemPtrOp, SimtShmemPtrOp, SignalOp, SignalWaitOp, WaitOp, WaitUntilOp>();
        target.addLegalOp<::tla::PtrToIntOp, ::tla::IntToPtrOp, func::CallOp>();
        RewritePatternSet patterns(&getContext());
        patterns.add<LowerShmemPtrPattern<ShmemPtrOp>, LowerShmemPtrPattern<SimtShmemPtrOp>>(&getContext());
        patterns.add<
            LowerSignalOrWaitPattern<SignalOp>, LowerSignalOrWaitPattern<SignalWaitOp>,
            LowerSignalOrWaitPattern<WaitOp>, LowerSignalOrWaitPattern<WaitUntilOp>>(&getContext());
        if (failed(applyPartialConversion(module, target, std::move(patterns))))
            signalPassFailure();
    }
};

template <typename Op>
class LowerHasCreditPattern final : public OpRewritePattern<Op> {
public:
    using OpRewritePattern<Op>::OpRewritePattern;
    LogicalResult matchAndRewrite(Op op, PatternRewriter& rewriter) const override
    {
        auto module = op->template getParentOfType<ModuleOp>();
        SmallVector<Type> inputs(op->getOperandTypes());
        auto available = op.getAvailable().getType();
        auto callee = std::is_same_v<Op, SimtHasCreditOp> ?
                          getOrCreateSimtCallableFunc(module, "dist_simt_udma_has_credit", inputs, {available}) :
                          getOrCreateAivRuntimeCall(module, "shmem_udma_has_credit", inputs, {available});
        rewriter.replaceOpWithNewOp<func::CallOp>(op, callee, op->getOperands());
        return success();
    }
};

class LowerQuietPattern final : public OpRewritePattern<QuietOp> {
public:
    using OpRewritePattern::OpRewritePattern;
    LogicalResult matchAndRewrite(QuietOp op, PatternRewriter& rewriter) const override
    {
        if (!isInsideVectorRegion(op))
            return op.emitOpError("requires a tla.vector region with explicit synchronization"), failure();
        StringRef transport = op.getTransport();
        if (transport == "rdma" && !rdmaEnabled(op))
            return op.emitOpError("RDMA is not enabled for this module"), failure();
        SmallVector<Value> args{op.getPe(), op.getQpIdx()};
        if (transport == "rdma") {
            if (!op.getUbTensor() || !op.getEventIdAttr())
                return op.emitOpError("requires both a UB scratch tensor and event_id"), failure();
            auto tile = op.getUbTensor().getDefiningOp<::tla::TensorDescOp>();
            if (!tile)
                return rewriter.notifyMatchFailure(op, "expected UB tensor_desc operand");
            auto desc = ::tla::descriptorFromTensorDescOp(tile);
            if (failed(desc))
                return failure();
            auto buffer = buildControlBuffer(op, *desc, 128, rewriter);
            if (failed(buffer))
                return failure();
            args.push_back(*buffer);
            args.push_back(rewriter.create<arith::ConstantIntOp>(op.getLoc(), op.getEventIdAttr().getInt(), 32));
        } else if (transport != "udma" || op.getUbTensor() || op.getEventIdAttr()) {
            return op.emitOpError("expected rdma with both ub_tensor and event_id, or udma without either"), failure();
        }
        SmallVector<Type> operandTypes;
        for (Value arg : args)
            operandTypes.push_back(arg.getType());
        auto callee = getOrCreateAivRuntimeCall(
            op->getParentOfType<ModuleOp>(), "shmem_" + transport.str() + "_quiet", operandTypes);
        rewriter.create<func::CallOp>(op.getLoc(), callee, args);
        rewriter.eraseOp(op);
        return success();
    }
};

template <typename Op>
class LowerCollectivePattern final : public OpRewritePattern<Op> {
public:
    using OpRewritePattern<Op>::OpRewritePattern;

    LogicalResult matchAndRewrite(Op op, PatternRewriter& rewriter) const override
    {
        if (!isInsideVectorRegion(op) || op->template getParentOfType<::tla::VecFuncOp>())
            return op.emitOpError("must be nested inside a tla.vector region (scalar body)"), failure();
        StringRef transport = op.getTransport();
        bool isSync = isa<SyncOp, SyncAllOp>(op.getOperation());
        if (transport != "auto" && transport != "rdma" && !(transport == "mte" && isSync))
            return op.emitOpError("unsupported collective transport: ") << transport, failure();
        if constexpr (std::is_same_v<Op, SyncOp> || std::is_same_v<Op, BarrierOp>) {
            llvm::APInt team;
            if (transport == "rdma" && matchPattern(op.getTeam(), m_ConstantInt(&team)) &&
                (team.getSExtValue() < ACLSHMEM_TEAM_INVALID || team.getSExtValue() >= ACLSHMEM_MAX_TEAMS))
                return op.emitOpError("invalid RDMA team handle ")
                       << team.getSExtValue() << "; expected ACLSHMEM_TEAM_INVALID (-1) or a handle in [0, "
                       << ACLSHMEM_MAX_TEAMS << ")";
        }
        if (transport == "rdma" && !rdmaEnabled(op))
            return op.emitOpError("RDMA is not enabled for this module"), failure();
        std::string name = "tla_dist_" + transport.str() + "_" + op->getName().stripDialect().str();
        SmallVector<Type> operandTypes(op->getOperandTypes());
        auto callee = getOrCreateAivRuntimeCall(op->template getParentOfType<ModuleOp>(), name, operandTypes);
        rewriter.replaceOpWithNewOp<func::CallOp>(op, callee, op->getOperands());
        return success();
    }
};

class ValidateCommAutoSyncPass final : public PassWrapper<ValidateCommAutoSyncPass, OperationPass<ModuleOp>> {
public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ValidateCommAutoSyncPass)

    StringRef getArgument() const override
    {
        return "tla_dist-validate-comm-auto-sync";
    }

    void runOnOperation() override
    {
        for (auto function : getOperation().getOps<::tla::FuncOp>()) {
            if (!function->hasAttr("tla.auto_sync") || !containsCommunication(function))
                continue;
            function.emitOpError(
                "auto_sync cannot be combined with tla_dist operations. Use explicit synchronization.");
            return signalPassFailure();
        }
    }
};

class PrepareCommFlagsPass final : public PassWrapper<PrepareCommFlagsPass, OperationPass<ModuleOp>> {
public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PrepareCommFlagsPass)

    StringRef getArgument() const override
    {
        return "tla_dist-prepare-comm-flags";
    }

    void getDependentDialects(DialectRegistry& registry) const override
    {
        registry.insert<::tla::TlaDialect>();
    }

    void runOnOperation() override
    {
        ModuleOp module = getOperation();
        bool isHns1825 = rdmaBackend(module) == "HNS_1825";
        Builder builder(&getContext());
        llvm::SetVector<Attribute> reservations;
        if (Attribute attr = module->getAttr(::tla::reservedPipeEventsAttr)) {
            auto entries = dyn_cast<ArrayAttr>(attr);
            if (!entries) {
                module.emitOpError() << ::tla::reservedPipeEventsAttr << " must be an array";
                signalPassFailure();
                return;
            }
            reservations.insert(entries.begin(), entries.end());
        }
        module.walk([&](Operation* op) {
            bool copy = isa<GetNbiOp, PutNbiOp>(op);
            if (!copy && !isa<QuietOp>(op))
                return;
            IntegerAttr eventId = op->getAttrOfType<IntegerAttr>("event_id");
            if (!eventId)
                return;
            StringRef transport = op->getAttrOfType<StringAttr>("transport").getValue();
            auto reserve = [&](::Pipe src, ::Pipe dst) {
                reservations.insert(builder.getArrayAttr(
                    {::tla::PipeAttr::get(&getContext(), src), ::tla::PipeAttr::get(&getContext(), dst), eventId}));
            };
            if (copy && transport == "mte") {
                reserve(::Pipe::mte2, ::Pipe::mte3);
            } else if (transport == "rdma") {
                reserve(::Pipe::scalar, ::Pipe::mte3);
                reserve(::Pipe::mte3, ::Pipe::scalar);
                if (isHns1825)
                    reserve(::Pipe::mte2, ::Pipe::scalar);
            } else if (copy && transport == "udma") {
                reserve(::Pipe::scalar, ::Pipe::mte3);
                reserve(::Pipe::mte3, ::Pipe::scalar);
            }
        });
        if (!reservations.empty())
            module->setAttr(::tla::reservedPipeEventsAttr, builder.getArrayAttr(reservations.getArrayRef()));
    }
};

class LowerCommPass final : public PassWrapper<LowerCommPass, OperationPass<ModuleOp>> {
public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerCommPass)

    StringRef getArgument() const override
    {
        return "tla_dist-lower-comm";
    }
    StringRef getName() const override
    {
        return "TlaDistLowerCommPass";
    }
    StringRef getDescription() const override
    {
        return "Lower TLA communication operations to SHMEM runtime calls";
    }

    void getDependentDialects(DialectRegistry& registry) const override
    {
        registry.insert<
            TlaDistDialect, arith::ArithDialect, func::FuncDialect, memref::MemRefDialect, ::tla::TlaDialect,
            hivm::HIVMDialect, hivm_regbaseintrins::HIVMRegbaseIntrinsDialect, hacc::HACCDialect, LLVM::LLVMDialect>();
    }

    void runOnOperation() override
    {
        ModuleOp module = getOperation();
        StringRef backend = rdmaBackend(module);
        if (backend != "NONE" && backend != "XSCALE" && backend != "HNS_1825") {
            module.emitOpError("expected tla_dist.rdma_backend to be NONE, XSCALE or HNS_1825");
            return signalPassFailure();
        }
        bool hasCommunication = false;
        for (auto function : module.getOps<func::FuncOp>()) {
            if (!function->removeAttr(kCommKernelAttr) && !containsCommunication(function))
                continue;
            hasCommunication = true;
            function.walk([&](Operation* copy) {
                if (auto state = dyn_cast<SubmitStateOp>(copy))
                    return lowerSubmitState(state, function);
                if (!isa<::tla::CopyOp, GetNbiOp, PutNbiOp>(copy))
                    return;
                OpBuilder builder(copy);
                for (unsigned index = 0; index < 2; ++index) {
                    auto operand = normalizeLinearGmCopyOperand(copy->getOperand(index), builder);
                    if (succeeded(operand))
                        copy->setOperand(index, *operand);
                }
            });
        }
        if (!hasCommunication) {
            module->removeAttr(kRdmaBackendAttr);
            return;
        }
        DenseMap<Value, Value> baseMemrefCache;
        RewritePatternSet patterns(&getContext());
        patterns.add<
            LowerPeQueryPattern<MyPeOp>, LowerPeQueryPattern<NPesOp>, LowerPeQueryPattern<TeamMyPeOp>,
            LowerPeQueryPattern<TeamNPesOp>, LowerPeQueryPattern<SimtMyPeOp, true>,
            LowerPeQueryPattern<SimtNPesOp, true>, LowerPeQueryPattern<SimtTeamMyPeOp, true>,
            LowerPeQueryPattern<SimtTeamNPesOp, true>>(&getContext());
        patterns.add<
            LowerScalarRmaPattern<POp>, LowerScalarRmaPattern<GOp>, LowerScalarRmaPattern<SimtPOp>,
            LowerScalarRmaPattern<SimtGOp>>(&getContext());
        patterns.add<
            LowerLinearRmaCopyPattern<PutOp>, LowerLinearRmaCopyPattern<GetOp>, LowerLinearRmaCopyPattern<SimtPutOp>,
            LowerLinearRmaCopyPattern<SimtGetOp>, LowerLinearRmaCopyPattern<SimtPutNbiOp>,
            LowerLinearRmaCopyPattern<SimtGetNbiOp>>(&getContext());
        patterns.add<LowerHasCreditPattern<HasCreditOp>, LowerHasCreditPattern<SimtHasCreditOp>>(&getContext());
        patterns.add<LowerSimtQuietPattern>(&getContext());
        patterns.add<LowerNbiPattern<GetNbiOp>, LowerNbiPattern<PutNbiOp>>(&getContext(), baseMemrefCache);
        patterns.add<
            LowerQuietPattern, LowerCollectivePattern<SyncOp>, LowerCollectivePattern<SyncAllOp>,
            LowerCollectivePattern<BarrierOp>, LowerCollectivePattern<BarrierAllOp>>(&getContext());
        if (failed(applyPatternsGreedily(module, std::move(patterns)))) {
            signalPassFailure();
            return;
        }
        module->removeAttr(kRdmaBackendAttr);
        WalkResult remaining = module.walk([&](Operation* operation) {
            if (operation->getName().getDialectNamespace() == TlaDistDialect::getDialectNamespace()) {
                operation->emitOpError("was not lowered by tla_dist-lower-comm");
                return WalkResult::interrupt();
            }
            return WalkResult::advance();
        });
        if (remaining.wasInterrupted())
            signalPassFailure();
    }
};

} // namespace

std::unique_ptr<Pass> createValidateCommAutoSyncPass()
{
    return std::make_unique<ValidateCommAutoSyncPass>();
}

std::unique_ptr<Pass> createLowerShmemPtrAndSignalOrWaitPass()
{
    return std::make_unique<LowerShmemPtrAndSignalOrWaitPass>();
}

std::unique_ptr<Pass> createPrepareCommFlagsPass()
{
    return std::make_unique<PrepareCommFlagsPass>();
}

std::unique_ptr<Pass> createLowerCommPass()
{
    return std::make_unique<LowerCommPass>();
}

} // namespace tla_dist
