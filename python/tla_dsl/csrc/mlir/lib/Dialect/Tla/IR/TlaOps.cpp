/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "Dialect/Tla/IR/TlaOps.h"

#include <algorithm>
#include <array>
#include <limits>
#include <numeric>
#include <optional>
#include <utility>

#include "Dialect/Tla/IR/TlaAttrs.h"
#include "Dialect/Tla/IR/TlaTypes.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

#define GET_OP_CLASSES
#include "tla/Ops.cpp.inc"

namespace tla {

mlir::FailureOr<mlir::Value> resolveTensorBacking(mlir::Value tensor)
{
    if (mlir::isa<mlir::MemRefType, PtrType>(tensor.getType()))
        return tensor;
    if (auto desc = tensor.getDefiningOp<TensorDescOp>())
        return resolveTensorBacking(desc.getBase());
    if (auto tileView = tensor.getDefiningOp<TileViewOp>())
        return resolveTensorBacking(tileView.getSource());
    if (auto makeTensor = tensor.getDefiningOp<MakeTensorOp>())
        return makeTensor.getPtr();
    if (auto makeTensorLike = tensor.getDefiningOp<MakeTensorLikeOp>())
        return makeTensorLike.getPtr();
    return mlir::failure();
}

static constexpr llvm::StringLiteral kPrintTensorSupportedDtypes = "f16, f32, i8, i16, i32, u8, u16, u32";
static constexpr unsigned kDebugPrintMaxFormatFields = 8;
static constexpr uint64_t kDebugPrintFifoBytes = 1024 * 1024;
static constexpr uint64_t kDebugPrintFormatTlvBytes = 24;
static constexpr uint64_t kDebugPrintFormatSlotBytes = 8;

static std::optional<uint64_t> getLocalPrintTensorByteOffset(
    llvm::ArrayRef<uint64_t> packedCoord, llvm::ArrayRef<int64_t> packedStride, uint64_t elementBytes)
{
    uint64_t elementOffset = 0;
    uint64_t maxElementOffset = std::numeric_limits<uint32_t>::max() / elementBytes;
    for (size_t index = 0; index < packedCoord.size(); ++index) {
        uint64_t stride = static_cast<uint64_t>(packedStride[index]);
        if (stride != 0 && packedCoord[index] > (maxElementOffset - elementOffset) / stride)
            return std::nullopt;
        elementOffset += packedCoord[index] * stride;
    }
    return elementOffset * elementBytes;
}

struct DebugPrintFormatInfo {
    unsigned fieldCount = 0;
    uint64_t generatedLength = 0;
};

template <typename TreeType>
static mlir::LogicalResult getIndexTreeLeavesForVerify(
    mlir::Operation* op, TreeType treeType, llvm::SmallVectorImpl<int64_t>& leaves, llvm::StringRef name)
{
    if (failed(getTlaIndexTreeLeaves(treeType.getTree(), leaves)))
        return op->emitOpError() << "failed to decode " << name;
    return mlir::success();
}

static bool isSupportedCmpElementType(mlir::Type elementType)
{
    if (elementType.isF16() || elementType.isBF16() || elementType.isF32())
        return true;
    auto intType = mlir::dyn_cast<mlir::IntegerType>(elementType);
    if (!intType)
        return false;
    unsigned width = intType.getWidth();
    // AscendC Compare/Compares accept the 8/16/32/64-bit integer families.
    // Unsigned elements keep VCmpU* selection; signed and signless share the
    // signed instruction family.
    return width == 8 || width == 16 || width == 32 || width == 64;
}

// AscendC Select accepts bool plus the 8/16/32/64-bit widths. AVE vectors are
// signless; Bool rides the b8 carrier, so it is accepted as i1 here. The
// low-precision formats select their byte/pair carriers: f8e4m3fn/f8e5m2 use
// the native f8 vsel, hif8 and packed FP4 ride the i8 path.
static bool isSupportedSelectElementType(mlir::Type elementType)
{
    if (elementType.isInteger(1))
        return true;
    if (elementType.isF16() || elementType.isBF16() || elementType.isF32())
        return true;
    if (mlir::isa<
            mlir::Float8E4M3FNType, mlir::Float8E5M2Type, ::tla::HiFloat8Type, ::tla::Float4E2M1x2Type,
            ::tla::Float4E1M2x2Type>(elementType))
        return true;
    auto intType = mlir::dyn_cast<mlir::IntegerType>(elementType);
    if (!intType)
        return false;
    unsigned width = intType.getWidth();
    return width == 8 || width == 16 || width == 32 || width == 64;
}

// The scalar carrier of a vector-scalar compare is signless: arith.constant
// and the AVE scalar ABI only accept signless integers. An unsigned vector
// element therefore accepts its same-width signless twin.
static bool isCompareScalarTypeCompatible(mlir::Type scalarType, mlir::Type elementType)
{
    if (scalarType == elementType)
        return true;
    auto elemInt = mlir::dyn_cast<mlir::IntegerType>(elementType);
    auto scalarInt = mlir::dyn_cast<mlir::IntegerType>(scalarType);
    return elemInt && scalarInt && elemInt.isUnsigned() && scalarInt.isSignless() &&
           elemInt.getWidth() == scalarInt.getWidth();
}

static bool isSupportedPrintTensorInteger(mlir::Type elementType)
{
    auto integerType = mlir::dyn_cast<mlir::IntegerType>(elementType);
    if (!integerType)
        return false;
    unsigned width = integerType.getWidth();
    if (integerType.isSignless())
        return width == 8 || width == 16 || width == 32;
    return integerType.isUnsigned() && (width == 8 || width == 16 || width == 32);
}

static std::string typeToString(mlir::Type type)
{
    std::string text;
    llvm::raw_string_ostream os(text);
    type.print(os);
    return os.str();
}

static std::string printTensorDiagnosticTypeToken(mlir::Type type)
{
    auto integerType = mlir::dyn_cast<mlir::IntegerType>(type);
    if (integerType && integerType.isUnsigned())
        return "u" + std::to_string(integerType.getWidth());
    return typeToString(type);
}

static bool isSupportedDebugPrintScalar(mlir::Type type)
{
    return isSupportedPrintTensorInteger(type) || type.isF16() || type.isF32() || type.isSignlessInteger(64) ||
           type.isUnsignedInteger(64);
}

static mlir::LogicalResult scanDebugPrintFormat(mlir::Operation* op, llvm::StringRef format, DebugPrintFormatInfo& info)
{
    info = {};
    for (size_t i = 0; i < format.size();) {
        unsigned char c = static_cast<unsigned char>(format[i]);
        if (c == '\0')
            return op->emitOpError("format string must not contain embedded NUL");
        if (c > 0x7f)
            return op->emitOpError("format string must contain ASCII only");
        if (c == '{') {
            if (i + 1 >= format.size())
                return op->emitOpError("malformed format string");
            if (format[i + 1] == '{') {
                ++info.generatedLength;
                i += 2;
                continue;
            }
            if (format[i + 1] == '}') {
                ++info.fieldCount;
                if (info.fieldCount > kDebugPrintMaxFormatFields)
                    return op->emitOpError("formatted debug_print supports at most ")
                           << kDebugPrintMaxFormatFields << " operands";
                info.generatedLength += 2;
                i += 2;
                continue;
            }
            if (format.find('}', i + 1) == llvm::StringRef::npos)
                return op->emitOpError("malformed format string");
            return op->emitOpError("unsupported format field");
        }
        if (c == '}') {
            if (i + 1 < format.size() && format[i + 1] == '}') {
                ++info.generatedLength;
                i += 2;
                continue;
            }
            return op->emitOpError("malformed format string");
        }
        info.generatedLength += c == '%' ? 2 : 1;
        ++i;
    }
    return mlir::success();
}

static mlir::LogicalResult verifyDebugPrintRecordSize(mlir::Operation* op, const DebugPrintFormatInfo& info)
{
    uint64_t recordBytes =
        kDebugPrintFormatTlvBytes + info.fieldCount * kDebugPrintFormatSlotBytes + info.generatedLength + 1;
    recordBytes = (recordBytes + kDebugPrintFormatSlotBytes - 1) & ~(kDebugPrintFormatSlotBytes - 1);
    if (recordBytes > kDebugPrintFifoBytes)
        return op->emitOpError("formatted debug_print record exceeds ")
               << kDebugPrintFifoBytes << " byte debug FIFO limit";
    return mlir::success();
}

static mlir::LogicalResult parseDebugPrintFormat(mlir::Operation* op, llvm::StringRef format, unsigned& fieldCount)
{
    DebugPrintFormatInfo info;
    if (failed(scanDebugPrintFormat(op, format, info)))
        return mlir::failure();
    if (failed(verifyDebugPrintRecordSize(op, info)))
        return mlir::failure();
    fieldCount = info.fieldCount;
    return mlir::success();
}

static bool isSupportedCmpMode(llvm::StringRef mode)
{
    return llvm::StringSwitch<bool>(mode).Cases("lt", "le", "gt", "ge", true).Cases("eq", "ne", true).Default(false);
}

mlir::LogicalResult DynamicUbBaseOp::verify()
{
    auto resTy = llvm::dyn_cast<PtrType>(getResult().getType());
    if (!resTy)
        return emitOpError("result must be !tla.ptr");
    if (resTy.getAlignment() == 0)
        return emitOpError("result pointer alignment must be positive");
    // UB only: the launch-time declaration this region relies on is the UB/Data
    // Cache boundary, and no other memory has one.
    if (resTy.getAddrspace() != AddressSpace::ub)
        return emitOpError("dynamic_ub_base requires a ub !tla.ptr");
    // In bits, as alloc_ptr does: a packed fp4 buffer has an i4 pointee, which
    // has no whole-byte width but is still a fixed-width scalar. Asking for
    // bytes here rejected every sub-byte type, and said so with a message that
    // blamed the type for not being fixed-width.
    if (getBitSizeOfFixedWidthScalarType(resTy.getPointee()) <= 0)
        return emitOpError("dynamic_ub_base pointee must be a fixed-width scalar type");
    return mlir::success();
}

mlir::LogicalResult AllocPtrOp::verify()
{
    auto resTy = llvm::dyn_cast<PtrType>(getResult().getType());
    if (!resTy)
        return emitOpError("result must be !tla.ptr");
    if (resTy.getAlignment() == 0)
        return emitOpError("result pointer alignment must be positive");
    auto ms = resTy.getAddrspace();
    if (ms == AddressSpace::rmem)
        return emitOpError("rmem allocation requires tla.make_rmem_tensor");
    if (ms == AddressSpace::generic || ms == AddressSpace::gm)
        return emitOpError("alloc_ptr requires on-chip !tla.ptr (l1, l0a, l0b, l0c, ub)");
    int64_t sizeBytes = getSizeBytesAttr().getInt();
    if (sizeBytes <= 0)
        return emitOpError("size_bytes must be positive");
    // In bits: a packed fp4 buffer has an i4 pointee, which has no whole-byte
    // width but is still a fixed-width scalar. The allocation itself is always a
    // whole number of bytes, which the divisibility check below still enforces.
    if (ms == AddressSpace::ssbuf) {
        if (!getSsbufStorageType(resTy.getPointee()))
            return emitOpError("unsupported SSBuf element type: ") << resTy.getPointee();
        if (sizeBytes % kSsbufSlotBytes != 0 || resTy.getAlignment() != kSsbufSlotBytes)
            return emitOpError("SSBuf requires size_bytes to be a multiple of 32 and alignment=32");
        return mlir::success();
    }
    int64_t elemBits = getBitSizeOfFixedWidthScalarType(resTy.getPointee());
    if (elemBits <= 0)
        return emitOpError("alloc_ptr pointee must be a fixed-width scalar type");
    if ((sizeBytes * 8) % elemBits != 0)
        return emitOpError("size_bytes must be a multiple of result pointee type size");
    return mlir::success();
}

mlir::LogicalResult IntToPtrOp::verify()
{
    if (getPtr().getType().getAddrspace() == AddressSpace::rmem)
        return emitOpError("cannot construct an rmem pointer");
    return mlir::success();
}

mlir::LogicalResult TensorPtrOp::verify()
{
    auto resTy = mlir::dyn_cast<PtrType>(getPtr().getType());
    if (!resTy)
        return emitOpError("result must be !tla.ptr");
    if (isRmemTensorType(getSrc().getType()))
        return emitOpError("cannot extract a pointer from an rmem tensor");
    if (auto tensorTy = mlir::dyn_cast<TlaTensorType>(getSrc().getType())) {
        if (tensorTy.getPtr() != resTy)
            return emitOpError("result ptr type must match the tensor's embedded pointer type");
    }
    return mlir::success();
}

mlir::LogicalResult TensorPtrWithCoordOp::verify()
{
    auto tensorTy = mlir::dyn_cast<TlaTensorType>(getSrc().getType());
    if (!tensorTy)
        return emitOpError("src must be a !tla.tensor");
    if (isRmemTensorType(tensorTy))
        return emitOpError("cannot extract a pointer from an rmem tensor");
    auto resTy = mlir::dyn_cast<PtrType>(getPtr().getType());
    if (!resTy)
        return emitOpError("result must be !tla.ptr");
    if (tensorTy.getPtr() != resTy)
        return emitOpError("result ptr type must match the tensor's embedded pointer type");
    if (!isLinearLayout(tensorTy.getLayout().getLayoutTag()))
        return emitOpError(
            "src must use a linear layout (RowMajor, ColumnMajor or VectorLayout); "
            "the view-start offset formula does not cover packed layouts");
    llvm::SmallVector<int64_t, 2> coordLeaves;
    if (failed(getIndexTreeLeavesForVerify(getOperation(), tensorTy.getCoord(), coordLeaves, "coordinate")))
        return mlir::failure();
    if (coordLeaves.size() != 1 && coordLeaves.size() != 2)
        return emitOpError(
            "src coordinate must have one or two leaves; the view-start offset "
            "formula covers exactly two logical dimensions");
    return mlir::success();
}

mlir::LogicalResult PtrAddOp::verify()
{
    auto srcTy = mlir::dyn_cast<PtrType>(getPtr().getType());
    auto resTy = mlir::dyn_cast<PtrType>(getResult().getType());
    if (!srcTy || !resTy)
        return emitOpError("operands and result must be !tla.ptr");
    if (srcTy.getPointee() != resTy.getPointee())
        return emitOpError("result pointee type must match the source pointer's pointee");
    if (srcTy.getAddrspace() != resTy.getAddrspace())
        return emitOpError("result address space must match the source pointer's address space");
    return mlir::success();
}

mlir::LogicalResult MakeRmemTensorOp::verify()
{
    if (!isRmemTensorType(getResult().getType()))
        return emitOpError("result must be an rmem tensor");
    if (!getOperation()->getParentOfType<FuncOp>() && !getOperation()->getParentOfType<mlir::func::FuncOp>())
        return emitOpError("must be nested inside a function");
    return mlir::success();
}

mlir::LogicalResult TensorDescOp::verify()
{
    auto tensorType = getResult().getType();
    if (isRmemTensorType(tensorType))
        return emitOpError("rmem tensors cannot use tla.tensor_desc");
    auto layout = tensorType.getLayout();
    auto layoutTag = layout.getLayoutTag();
    bool isLinear = isLinearLayout(layoutTag);
    bool isNZFamily = isNZFamilyLayout(layoutTag);
    if (!isLinear && !isNZFamily)
        return emitOpError("result must use a supported linear or NZFamily layout");

    llvm::SmallVector<int64_t, 4> shapeLeaves;
    llvm::SmallVector<int64_t, 4> strideLeaves;
    llvm::SmallVector<int64_t, 2> originLeaves;
    llvm::SmallVector<int64_t, 2> coordLeaves;
    if (!layout.getOrigin())
        return emitOpError("result layout must have an origin shape");
    if (failed(getIndexTreeLeavesForVerify(getOperation(), layout.getShape(), shapeLeaves, "layout shape")) ||
        failed(getIndexTreeLeavesForVerify(getOperation(), layout.getStride(), strideLeaves, "layout stride")) ||
        failed(getIndexTreeLeavesForVerify(getOperation(), layout.getOrigin(), originLeaves, "origin shape")) ||
        failed(getIndexTreeLeavesForVerify(getOperation(), tensorType.getCoord(), coordLeaves, "coordinate")))
        return mlir::failure();
    bool batched = originLeaves.size() == 3;
    if (getBatchInfo().size() != (batched ? 4u : 0u))
        return emitOpError("batch metadata requires leading shape, stride, origin and coordinate");
    if (batched) {
        if (shapeLeaves.empty() || strideLeaves.empty() || coordLeaves.size() != 3)
            return emitOpError("malformed batch-matrix metadata");
        shapeLeaves.erase(shapeLeaves.begin());
        strideLeaves.erase(strideLeaves.begin());
        originLeaves.erase(originLeaves.begin());
        coordLeaves.erase(coordLeaves.begin());
    }
    if (isLinear) {
        size_t rank = coordLeaves.size();
        if ((rank != 1 && rank != 2) || shapeLeaves.size() != rank || strideLeaves.size() != rank ||
            originLeaves.size() != rank)
            return emitOpError("linear result metadata must have a consistent raw rank of one or two");
    }
    if (isNZFamily &&
        (shapeLeaves.size() != 4 || strideLeaves.size() != 4 || originLeaves.size() != 2 || coordLeaves.size() != 2))
        return emitOpError("NZFamily layout shape/stride must have four leaves and origin/coordinate two leaves");

    if (isLinear) {
        auto isConstantOne = [](mlir::Value value) {
            llvm::APInt constant;
            return mlir::matchPattern(value, mlir::m_ConstantInt(&constant)) && constant == 1;
        };
        if (!isConstantOne(getShape2()) || !isConstantOne(getShape3()) || !isConstantOne(getStride2()) ||
            !isConstantOne(getStride3()))
            return emitOpError("linear layout shape[2:4] and stride[2:4] must be constant 1");
    }
    return mlir::success();
}

// Walk the enclosing ops looking for an ancestor of type AncestorOp. The
// required region may be several levels up (e.g. a compute op nested inside a
// scf.for loop inside a tla.vec.func), so this checks all transitive parents
// rather than just the immediate one.
template <typename AncestorOp>
static bool hasEnclosing(mlir::Operation* op)
{
    for (mlir::Operation* parent = op->getParentOp(); parent; parent = parent->getParentOp())
        if (mlir::isa<AncestorOp>(parent))
            return true;
    return false;
}

// The region-wrapper requirement is a frontend/authoring constraint, enforced
// while ops still live in the tla.func container. Once tla-lower-func lowers
// tla.func to func.func -- and the tla.vector lowering passes /
// TlaSplitMixedFuncPass
// inline the frontend tla.cube / tla.vector wrappers into the resulting
// func.func (carrying the AIC/AIV/MIX core context on function attributes such
// as hivm.func_core_type / hivm.part_of_mix / hacc.entry rather than a lexical
// region) -- the lexical wrapper is legitimately gone. Ops already inside a
// lowered func.func are therefore exempt; the constraint is fully enforced at
// parse time and in the frontend, where ops are still under tla.func.
static bool isInLoweredFunc(mlir::Operation* op)
{
    return op->getParentOfType<mlir::func::FuncOp>() != nullptr;
}

template <typename AncestorOp>
static bool hasEnclosingRegion(mlir::Operation* op)
{
    return hasEnclosing<AncestorOp>(op) || isInLoweredFunc(op);
}

static bool hasSimdMode(VecFuncOp vf)
{
    // VecFuncOp defaults to SIMD when its mode attribute is omitted.
    auto mode = vf->getAttrOfType<mlir::StringAttr>("mode");
    return !mode || mode.getValue().equals_insensitive("simd");
}

// Batched descriptors are currently consumed only by GM-to-L1 copy. Other
// tile operations must reject them rather than silently operating on matrix 0.
static mlir::LogicalResult requireMatrixTiles(mlir::Operation* op)
{
    for (mlir::Value value : op->getOperands()) {
        auto tensor = mlir::dyn_cast<TlaTensorType>(value.getType());
        if (!tensor)
            continue;
        llvm::SmallVector<int64_t, 4> origin;
        if (mlir::failed(getTlaIndexTreeLeaves(tensor.getLayout().getOrigin().getTree(), origin)))
            return mlir::failure();
        if (origin.size() == 3)
            return op->emitOpError("currently requires individual matrix tiles; batched tensors support GM-to-L1 copy");
    }
    return mlir::success();
}

mlir::LogicalResult MmadOp::verify()
{
    if (mlir::failed(requireMatrixTiles(getOperation())))
        return mlir::failure();
    if (!hasEnclosingRegion<CubeOp>(getOperation()))
        return emitOpError("must be nested inside a tla.cube region");

    // The ODS operand constraints already guarantee TlaTensorType here.
    auto accTy = mlir::cast<TlaTensorType>(getAcc().getType());
    auto lhsTy = mlir::cast<TlaTensorType>(getLhs().getType());
    auto rhsTy = mlir::cast<TlaTensorType>(getRhs().getType());

    LayoutTag accTag = accTy.getLayout().getLayoutTag();
    if (accTag != LayoutTag::L0Clayout)
        return emitOpError() << "acc must be tagged L0Clayout, got " << stringifyLayoutTag(accTag);

    LayoutTag rhsTag = rhsTy.getLayout().getLayoutTag();
    if (rhsTag != LayoutTag::nZ)
        return emitOpError() << "mmad requires an nZ rhs tile, got " << stringifyLayoutTag(rhsTag);

    LayoutTag lhsTag = lhsTy.getLayout().getLayoutTag();
    if (lhsTag != LayoutTag::zN && lhsTag != LayoutTag::VectorLayout)
        return emitOpError() << "lhs must be tagged zN (matrix form) or VectorLayout (gemv form), got "
                             << stringifyLayoutTag(lhsTag);

    // HF32 rounding only applies to f32 L0A/L0B operands; requesting it for any
    // other source element type (f16/bf16/...) is meaningless and must be rejected.
    HF32Mode mode = getHf32Mode().getValue();
    if (mode != HF32Mode::HF32_DISABLE) {
        auto checkF32SourceOperand = [&](TlaTensorType operandType,
                                         llvm::StringRef operandName) -> mlir::LogicalResult {
            mlir::Type elementType = operandType.getPtr().getPointee();
            if (!elementType.isF32())
                return emitOpError() << "hf32_mode " << stringifyHF32Mode(mode) << " requires f32 source operands, but "
                                     << operandName << " operand has element type " << elementType;
            return mlir::success();
        };

        if (failed(checkF32SourceOperand(lhsTy, "lhs")))
            return mlir::failure();
        if (failed(checkF32SourceOperand(rhsTy, "rhs")))
            return mlir::failure();
    }

    return mlir::success();
}

mlir::LogicalResult CallExternOp::verify()
{
    auto vf = (*this)->getParentOfType<VecFuncOp>();
    bool inVector = hasEnclosing<VectorOp>(getOperation());
    bool inCube = hasEnclosing<CubeOp>(getOperation());
    if (vf) {
        // The enclosing vector wrapper is gone between SIMT and SIMD lowering.
        if (inCube || !hasEnclosingRegion<VectorOp>(getOperation()))
            return emitOpError("SIMD extern requires a vector region");
        auto mode = vf->getAttrOfType<mlir::StringAttr>("mode");
        if (mode && mode.getValue().equals_insensitive("simt"))
            return emitOpError("not supported inside a SIMT tla.vec.func");
    } else if (inVector == inCube)
        return emitOpError("must be nested inside exactly one tla.vector or tla.cube region");
    auto isExternRegister = [](mlir::Type type) {
        auto reg = mlir::dyn_cast<VectorSSAType>(type);
        if (!reg)
            return false;
        auto element = reg.getElementType();
        auto integer = mlir::dyn_cast<mlir::IntegerType>(element);
        bool supported = element.isF16() || element.isBF16() || element.isF32() ||
                         (integer && !integer.isSigned() &&
                          (integer.getWidth() == 8 || integer.getWidth() == 16 || integer.getWidth() == 32 ||
                           integer.getWidth() == 64));
        return supported && reg.getValidLanes() == 256 * 8 / element.getIntOrFloatBitWidth();
    };
    for (mlir::Value operand : getOperands()) {
        mlir::Type type = operand.getType();
        if (mlir::isa<VectorSSAType>(type)) {
            if (!vf || !isExternRegister(type))
                return emitOpError(
                    "register arguments require a SIMD VF and a full 256-byte register "
                    "of f16, bf16, f32, or 8/16/32/64-bit integer elements");
            if (!vf.getBody().isAncestor(operand.getParentRegion()))
                return emitOpError("register arguments must be defined in the same SIMD VF");
            continue;
        }
        if (mlir::isa<PtrType, mlir::IntegerType, mlir::FloatType>(type))
            continue;
        return emitOpError(
                   "operands must be !tla.ptr, scalar integer/float (not index), or a supported !tla.vector, got ")
               << type;
    }
    if (getNumResults() > 1)
        return emitOpError("supports at most one register result");
    for (mlir::Value result : getResults()) {
        if (!vf || !isExternRegister(result.getType()))
            return emitOpError(
                "register results require a SIMD VF and a full 256-byte register "
                "of f16, bf16, f32, or 8/16/32/64-bit integer elements");
        for (mlir::Operation* user : result.getUsers())
            if (user->getParentOfType<VecFuncOp>() != vf)
                return emitOpError("register results must be used in the same SIMD VF");
    }
    return mlir::success();
}

mlir::LogicalResult MmadMxOp::verify()
{
    if (mlir::failed(requireMatrixTiles(getOperation())))
        return mlir::failure();
    if (!hasEnclosingRegion<CubeOp>(getOperation()))
        return emitOpError("must be nested inside a tla.cube region");

    auto accTy = mlir::dyn_cast<TlaTensorType>(getAcc().getType());
    auto lhsTy = mlir::dyn_cast<TlaTensorType>(getLhs().getType());
    auto rhsTy = mlir::dyn_cast<TlaTensorType>(getRhs().getType());
    if (!accTy || !lhsTy || !rhsTy)
        return mlir::success(); // Operand type verifier handles malformed tensors.

    if (accTy.getPtr().getAddrspace() != AddressSpace::l0c)
        return emitOpError("acc must be an l0c tile");
    if (lhsTy.getPtr().getAddrspace() != AddressSpace::l0a)
        return emitOpError("lhs must be an l0a tile");
    if (rhsTy.getPtr().getAddrspace() != AddressSpace::l0b)
        return emitOpError("rhs must be an l0b tile");
    // Every MX route accumulates into fp32; there is no narrowing mad_mx form.
    if (!accTy.getPtr().getPointee().isF32())
        return emitOpError("acc must be f32: every MX route accumulates into an fp32 L0C");

    LayoutTag lhsTag = lhsTy.getLayout().getLayoutTag();
    LayoutTag rhsTag = rhsTy.getLayout().getLayoutTag();
    if (accTy.getLayout().getLayoutTag() != LayoutTag::L0Clayout)
        return emitOpError("acc must be tagged L0Clayout");

    // Two operand forms, and the sides must agree on which one they are in:
    // packed fp4 (!tla.f4e2m1 / !tla.f4e1m2, which mix freely) or fp8
    // (f8E4M3FN / f8E5M2, which also mix freely), both in zN / nZ.
    bool lhsFp4 = ::tla::isPackedFp4Type(lhsTy.getPtr().getPointee());
    bool rhsFp4 = ::tla::isPackedFp4Type(rhsTy.getPtr().getPointee());
    if (lhsFp4 != rhsFp4)
        return emitOpError("both operands must be packed fp4 or neither");

    auto isFp8 = [](mlir::Type ty) { return ty.isFloat8E4M3FN() || ty.isFloat8E5M2(); };
    if (lhsFp4) {
        if (lhsTag != LayoutTag::zN || rhsTag != LayoutTag::nZ)
            return emitOpError("packed fp4 operands must be tagged zN / nZ");
        // An fp4 ML0 buffer is addressed in 512-byte units, like any other
        // L0 tile, so the 512 the frontend enforces for l0a / l0b is enough.
    } else {
        if (lhsTag != LayoutTag::zN || rhsTag != LayoutTag::nZ)
            return emitOpError("fp8 MX operands must be tagged zN (lhs) and nZ (rhs)");
        if (!isFp8(lhsTy.getPtr().getPointee()) || !isFp8(rhsTy.getPtr().getPointee()))
            return emitOpError("MX operands must be f8E4M3FN / f8E5M2, or fp4-tagged i8 tiles");

        // mxfp8 raises the L0 alignment to 1024: the instruction reads the
        // operand as a whole 1024-byte block, so a buffer placed on a 512-byte
        // boundary is half a block off. The frontend cannot enforce this --
        // tla.allocate sees only the address space, and 512 is right for every
        // other L0 user -- so the requirement is checked here, where the
        // element format is known. fp4 above stays at 512.
        //
        // The test is divisibility, not size: an alignment of N promises only
        // that the address is a multiple of N, so it promises 1024-byte
        // alignment exactly when 1024 divides N. 1536 is a legal L0A alignment
        // (3 x 512) yet not a multiple of 1024, and an address it produces can
        // land 512 bytes into an mxfp8 block -- so "at least 1024" would let it
        // through.
        constexpr uint64_t kMxL0AlignBytes = 1024;
        for (auto [ptr, side] : {std::pair{lhsTy.getPtr(), "lhs"}, std::pair{rhsTy.getPtr(), "rhs"}}) {
            if (ptr.getAlignment() % kMxL0AlignBytes != 0)
                return emitOpError() << side << " must be " << kMxL0AlignBytes
                                     << "-byte aligned for an mxfp8 MX operand, but the tile is aligned to "
                                     << ptr.getAlignment()
                                     << " bytes. Allocate it with byte_alignment=" << kMxL0AlignBytes;
        }
    }
    return mlir::success();
}

mlir::LogicalResult CopyMxOp::verify()
{
    if (mlir::failed(requireMatrixTiles(getOperation())))
        return mlir::failure();
    if (!hasEnclosingRegion<CubeOp>(getOperation()))
        return emitOpError("must be nested inside a tla.cube region");
    auto srcTy = mlir::dyn_cast<TlaTensorType>(getSrc().getType());
    auto dstTy = mlir::dyn_cast<TlaTensorType>(getDst().getType());
    auto scaleTy = mlir::dyn_cast<TlaTensorType>(getScale().getType());
    if (!srcTy || !dstTy || !scaleTy)
        return mlir::success(); // Operand type verifier handles malformed tensors.

    AddressSpace src = srcTy.getPtr().getAddrspace();
    AddressSpace dst = dstTy.getPtr().getAddrspace();
    AddressSpace scale = scaleTy.getPtr().getAddrspace();
    if (src != AddressSpace::l1)
        return emitOpError("MX operand tile must come from l1");
    if (dst != AddressSpace::l0a && dst != AddressSpace::l0b)
        return emitOpError("MX operand tile must land in l0a or l0b");
    if (scale != AddressSpace::l1)
        return emitOpError("MX scale tile must live in l1");

    // The scale block is e8m0, end to end: the frontend binds GM scale buffers
    // through from_dlpack(Float8E8M0) and the L1 tile is allocated as
    // Float8E8M0 too. Only the materialized memref stores bytes (i8), which is
    // the storageElementType boundary, not a spelling callers should rely on.
    auto scaleElem = scaleTy.getPtr().getPointee();
    if (!::llvm::isa<::tla::Float8E8M0Type>(scaleElem))
        return emitOpError("MX scale tile must be f8e8m0");
    // A-side scales feed L0A and must be zZMxScale; B-side feed L0B and must be nNMxScale.
    LayoutTag expected = dst == AddressSpace::l0a ? LayoutTag::zZMxScale : LayoutTag::nNMxScale;
    if (scaleTy.getLayout().getLayoutTag() != expected)
        return emitOpError("MX scale tile for an ")
               << (dst == AddressSpace::l0a ? "l0a" : "l0b") << " destination must be tagged "
               << (dst == AddressSpace::l0a ? "zZMxScale" : "nNMxScale");
    return mlir::success();
}

mlir::LogicalResult Img2colOp::verify()
{
    if (!hasEnclosingRegion<CubeOp>(getOperation()))
        return emitOpError("must be nested inside a tla.cube region");
    auto srcTy = mlir::dyn_cast<TlaTensorType>(getSrc().getType());
    auto dstTy = mlir::dyn_cast<TlaTensorType>(getDst().getType());
    if (!srcTy || !dstTy)
        return mlir::success(); // Operand type verifier handles malformed tensors.

    if (srcTy.getPtr().getAddrspace() != AddressSpace::l1)
        return emitOpError("img2col source must be an l1 feature-map tile");
    if (srcTy.getLayout().getLayoutTag() != LayoutTag::zNUnAlign)
        return emitOpError("img2col source must be tagged zNUnAlign");
    AddressSpace dst = dstTy.getPtr().getAddrspace();
    auto dstLayout = dstTy.getLayout().getLayoutTag();
    bool toL0B = dst == AddressSpace::l0b;
    if (!((dst == AddressSpace::l0a && dstLayout == LayoutTag::zN) || (toL0B && dstLayout == LayoutTag::nZ)))
        return emitOpError("img2col destination must be an l0a tile tagged zN or an l0b tile tagged nZ");
    if (srcTy.getPtr().getPointee() != dstTy.getPtr().getPointee())
        return emitOpError("img2col source and destination element types must match");
    ::mlir::Type elem = srcTy.getPtr().getPointee();
    int64_t elementBytes = getByteSizeOfFixedWidthScalarType(elem);
    if (!isImg2colElementType(elem))
        return emitOpError("unsupported img2col element type for ") << (toL0B ? "l0b: " : "l0a: ") << elem;

    // Validate the packing contract before lowering narrows hardware fields.
    // A dynamic filter or K window cannot establish whole-C1 boundaries, so
    // reject it rather than silently configuring a different convolution.
    int64_t filterExtents[2];
    unsigned filterAxis = 0;
    for (mlir::Value extent : {getFilterH(), getFilterW()}) {
        llvm::APInt value;
        if (!mlir::matchPattern(extent, mlir::m_ConstantInt(&value)))
            return emitOpError("filter_hw must be compile-time constants for K-window validation");
        int64_t size = value.getSExtValue();
        if (size < 1 || size > 511)
            return emitOpError("filter_hw entries must be in 1..511");
        filterExtents[filterAxis++] = size;
    }

    // These fields are narrowed to uint16_t/uint8_t in the device helper.
    // Reject out-of-range constants here; dynamic values retain the documented
    // runtime precondition because their value is not available to the verifier.
    auto verifyConstantRange = [&](mlir::Value value, llvm::StringRef name, int64_t min,
                                   int64_t max) -> mlir::LogicalResult {
        llvm::APInt constant;
        if (!mlir::matchPattern(value, mlir::m_ConstantInt(&constant)))
            return mlir::success();
        int64_t integer = constant.getSExtValue();
        if (integer < min || integer > max)
            return emitOpError() << name << " must be in " << min << ".." << max << ", got " << integer;
        return mlir::success();
    };
    for (auto [value, name] : {std::pair{getFmapH(), "fmap_h"}, std::pair{getFmapW(), "fmap_w"}}) {
        if (mlir::failed(verifyConstantRange(value, name, 1, 32767)))
            return mlir::failure();
    }
    for (auto [value, name] : {std::pair{getStrideH(), "stride_h"}, std::pair{getStrideW(), "stride_w"}}) {
        if (mlir::failed(verifyConstantRange(value, name, 1, 63)))
            return mlir::failure();
    }
    for (auto [value, name] : {std::pair{getDilationH(), "dilation_h"}, std::pair{getDilationW(), "dilation_w"}}) {
        if (mlir::failed(verifyConstantRange(value, name, 1, 255)))
            return mlir::failure();
    }
    for (auto [value, name] :
         {std::pair{getPadLeft(), "pad_left"}, std::pair{getPadRight(), "pad_right"}, std::pair{getPadTop(), "pad_top"},
          std::pair{getPadBottom(), "pad_bottom"}}) {
        if (mlir::failed(verifyConstantRange(value, name, 0, 255)))
            return mlir::failure();
    }

    llvm::SmallVector<int64_t, 4> srcShape, dstShape, srcStride, dstStride;
    llvm::SmallVector<int64_t, 2> srcCoord, dstCoord, dstOrigin;
    if (failed(getTlaIndexTreeLeaves(srcTy.getLayout().getShape().getTree(), srcShape)) ||
        failed(getTlaIndexTreeLeaves(dstTy.getLayout().getShape().getTree(), dstShape)) ||
        failed(getTlaIndexTreeLeaves(srcTy.getLayout().getStride().getTree(), srcStride)) ||
        failed(getTlaIndexTreeLeaves(dstTy.getLayout().getStride().getTree(), dstStride)) || srcShape.size() != 4 ||
        dstShape.size() != 4 || srcStride.size() != 4 || dstStride.size() != 4)
        return emitOpError("requires four-leaf source and destination shapes and strides");
    if (!dstTy.getLayout().getOrigin() ||
        failed(getTlaIndexTreeLeaves(dstTy.getLayout().getOrigin().getTree(), dstOrigin)) ||
        failed(getTlaIndexTreeLeaves(srcTy.getCoord().getTree(), srcCoord)) ||
        failed(getTlaIndexTreeLeaves(dstTy.getCoord().getTree(), dstCoord)) || srcCoord.size() != 2 ||
        dstCoord.size() != 2 || dstOrigin.size() != 2)
        return emitOpError("requires two-axis coordinates and destination origin shape");
    int64_t c0 = 32 / elementBytes;
    if (srcShape[2] != c0 || srcShape[3] < 1 || srcShape[3] > 65535 / c0)
        return emitOpError("source channels must be static whole C1 slices within 1..65535 channels");

    llvm::APInt fmapH, fmapW;
    if (mlir::matchPattern(getFmapH(), mlir::m_ConstantInt(&fmapH)) &&
        mlir::matchPattern(getFmapW(), mlir::m_ConstantInt(&fmapW))) {
        int64_t positions = fmapH.getSExtValue() * fmapW.getSExtValue();
        if (!mlir::ShapedType::isDynamic(srcShape[0]) && !mlir::ShapedType::isDynamic(srcShape[1]) &&
            positions > srcShape[0] * srcShape[1])
            return emitOpError("fmap_hw exceeds the number of spatial positions in the source view");
        if (srcShape[3] > 1 && !mlir::ShapedType::isDynamic(srcStride[3]) && srcStride[3] != positions * c0)
            return emitOpError("source C1 stride must equal fmap_h * fmap_w * C0 for multiple C1 slices");
    }

    if (!mlir::ShapedType::isDynamic(dstCoord[0]) && (dstCoord[0] < 0 || dstCoord[0] > 32767))
        return emitOpError("destination M coordinate must be within 0..32767");
    if (!mlir::ShapedType::isDynamic(dstShape[0]) && !mlir::ShapedType::isDynamic(dstShape[1]) &&
        dstShape[0] * dstShape[1] > 65535)
        return emitOpError("destination M extent must be within 0..65535");

    int64_t dstKBlock = toL0B ? 16 : c0;
    int64_t kBlocks = dstShape[3];
    if (dstShape[2] != dstKBlock || kBlocks < 1)
        return emitOpError("destination storage must have static ") << dstKBlock << "-element K blocks";
    int64_t logicalK = dstOrigin[1];
    if (logicalK < 1 || logicalK > (65535 / c0) * c0)
        return emitOpError("destination logical K extent must be static and fit a C0-rounded length in 1..65535");
    int64_t kExtent = ((logicalK + c0 - 1) / c0) * c0;
    if ((kExtent + dstKBlock - 1) / dstKBlock > kBlocks)
        return emitOpError("destination K storage is smaller than the K transfer length");
    int64_t kStart = dstCoord[1];
    int64_t kAlignment = std::max(c0, dstKBlock);
    if (kStart < 0 || kStart > 65535 || kStart % kAlignment != 0)
        return emitOpError("destination K coordinate must be static, within 0..65535 and aligned to ")
               << kAlignment << " elements";
    int64_t outerStride = dstStride[toL0B ? 1 : 3];
    int64_t elementsPerFractal = 16 * c0;
    if (outerStride != mlir::ShapedType::kDynamic &&
        (outerStride <= 0 || outerStride % elementsPerFractal != 0 || outerStride / elementsPerFractal > 65535))
        return emitOpError("destination outer stride must fit the unsigned 16-bit 512-byte-fractal field");

    int64_t repeatStride = getRepeatStride();
    int64_t repeatTime = getRepeatTime();
    int64_t repeatMode = getRepeatMode();
    if (repeatStride < 0 || repeatStride > 65535)
        return emitOpError("repeat_stride must be in 0..65535");
    if (repeatTime < 0 || repeatTime > 255)
        return emitOpError("repeat_time must be in 0..255");
    if (repeatMode != 0 && repeatMode != 1)
        return emitOpError("repeat_mode must be 0 (height/M) or 1 (width/K)");
    if (repeatTime == 0)
        return mlir::success();

    int64_t fullK = c0 * srcShape[3] * filterExtents[0] * filterExtents[1];
    int64_t kEnd = kStart + kExtent;
    if (repeatMode == 1)
        kEnd += (repeatTime - 1) * repeatStride * c0;
    if (kEnd > fullK)
        return emitOpError("destination K window exceeds the source channel/filter extent");

    // Every L0 outer-fractal stride is a multiple of 512 bytes. Only the
    // coordinates within the fractal can make an otherwise aligned base miss.
    if (!mlir::ShapedType::isDynamic(dstCoord[0])) {
        int64_t row = dstCoord[0];
        int64_t withinFractal = toL0B ? row % c0 + (kStart % 16) * c0 : (row % 16) * c0 + kStart % c0;
        int64_t baseAlignment = std::gcd<int64_t>(dstTy.getPtr().getAlignment(), 512);
        if ((withinFractal * elementBytes) % baseAlignment != 0)
            return emitOpError("effective L0 destination address must be 512-byte aligned");
    }

    // Each spatial row contributes one 32-byte C0. Only the channel offset
    // can change the alignment residue.
    if (srcCoord[1] >= 0) {
        int64_t c1Residue = (srcCoord[1] / c0) % c0;
        bool staticStride = !mlir::ShapedType::isDynamic(srcStride[3]);
        if (c1Residue == 0 || staticStride) {
            int64_t strideResidue = staticStride ? srcStride[3] % c0 : 0;
            int64_t withinBlock = (srcCoord[1] % c0 + c1Residue * strideResidue) % c0;
            int64_t baseAlignment = std::gcd<int64_t>(srcTy.getPtr().getAlignment(), 32);
            if ((withinBlock * elementBytes) % baseAlignment != 0)
                return emitOpError("effective L1 source address must be 32-byte aligned");
        }
    }
    return mlir::success();
}

namespace {
// The format operand of tla.loadimg2local carries an Ascend C AippInputFormat
// enumerator; the runtime helper casts the value back into that enum.
enum class AippInputFormat : int64_t
{
    YUV420SP_U8 = 0,
    XRGB8888_U8 = 1,
    RGB888_U8 = 4,
    YUV400_U8 = 9,
};
} // namespace

mlir::LogicalResult LoadImg2LocalOp::verify()
{
    if (!hasEnclosingRegion<CubeOp>(getOperation()))
        return emitOpError("must be nested inside a tla.cube region");

    auto srcTy = mlir::dyn_cast<TlaTensorType>(getSrc().getType());
    auto dstTy = mlir::dyn_cast<TlaTensorType>(getDst().getType());
    if (!srcTy || !dstTy)
        return mlir::success(); // Operand type verifier handles malformed tensors.

    // The device helper narrows every operand after the planes to the width of the
    // field it feeds. Reject out-of-range constants here; a runtime value keeps its
    // documented precondition. The frontend's index cast of a constant counts as that constant.
    auto constant = [](mlir::Value value) -> std::optional<int64_t> {
        if (auto cast = value.getDefiningOp<mlir::arith::IndexCastOp>())
            value = cast.getIn();
        llvm::APInt ap;
        if (!mlir::matchPattern(value, mlir::m_ConstantInt(&ap)))
            return std::nullopt;
        return ap.getSExtValue();
    };
    auto requireRange = [&](mlir::Value value, llvm::StringRef what, int64_t low, int64_t high) -> mlir::LogicalResult {
        if (std::optional<int64_t> integer = constant(value); integer && (*integer < low || *integer > high))
            return emitOpError() << what << " must be in " << low << ".." << high << ", got " << *integer;
        return mlir::success();
    };
    for (auto [value, what] :
         {std::pair{getSrcW(), "window source width"}, std::pair{getCropW(), "window crop width"},
          std::pair{getCropH(), "window crop height"}}) {
        if (mlir::failed(requireRange(value, what, 2, 4095)))
            return mlir::failure();
    }
    for (auto [value, what] : {std::pair{getCropX(), "window crop x"}, std::pair{getCropY(), "window crop y"}}) {
        if (mlir::failed(requireRange(value, what, 0, 4095)))
            return mlir::failure();
    }
    for (auto [value, what] :
         {std::pair{getPadTop(), "window top padding"}, std::pair{getPadBottom(), "window bottom padding"},
          std::pair{getPadLeft(), "window left padding"}, std::pair{getPadRight(), "window right padding"}}) {
        if (mlir::failed(requireRange(value, what, 0, 32)))
            return mlir::failure();
    }
    std::optional<int64_t> srcW = constant(getSrcW());
    std::optional<int64_t> cropX = constant(getCropX()), cropY = constant(getCropY());
    std::optional<int64_t> cropW = constant(getCropW()), cropH = constant(getCropH());
    std::optional<int64_t> padTop = constant(getPadTop()), padBottom = constant(getPadBottom());
    std::optional<int64_t> padLeft = constant(getPadLeft()), padRight = constant(getPadRight());

    std::optional<int64_t> format = constant(getFormat());
    auto isFormat = [&](AippInputFormat candidate) -> bool { return format == static_cast<int64_t>(candidate); };
    if (format && !isFormat(AippInputFormat::YUV420SP_U8) && !isFormat(AippInputFormat::XRGB8888_U8) &&
        !isFormat(AippInputFormat::RGB888_U8) && !isFormat(AippInputFormat::YUV400_U8))
        return emitOpError() << "format must be an AippInputFormat enumerator, 0, 1, 4 or 9, got " << *format;
    bool isYuv420sp = isFormat(AippInputFormat::YUV420SP_U8);
    bool isXrgb = isFormat(AippInputFormat::XRGB8888_U8);
    bool isRgb = isFormat(AippInputFormat::RGB888_U8);
    // Chroma is subsampled 2x2 in YUV420SP, and every format steps whole pixels.
    if ((cropX && *cropX % 2 != 0) || (isYuv420sp && ((cropY && *cropY % 2 != 0) || (srcW && *srcW % 2 != 0))))
        return emitOpError("window crop x must be even; YUV420SP_U8 also needs an even crop y and source width");

    // A plane is a flat run of bytes: the image geometry rides in ``window``,
    // so the tensor only has to be a GM u8 run of one of the two linear tags.
    auto verifyPlane = [&](mlir::Value plane, llvm::StringRef what) -> mlir::LogicalResult {
        auto planeTy = mlir::dyn_cast<TlaTensorType>(plane.getType());
        if (!planeTy)
            return mlir::success();
        LayoutTag tag = planeTy.getLayout().getLayoutTag();
        if (planeTy.getPtr().getAddrspace() != AddressSpace::gm || !planeTy.getPtr().getPointee().isUnsignedInteger(8))
            return emitOpError() << what << " must be a GM u8 image plane, got "
                                 << stringifyAddressSpace(planeTy.getPtr().getAddrspace()) << "/"
                                 << planeTy.getPtr().getPointee();
        if (tag != LayoutTag::RowMajor && tag != LayoutTag::VectorLayout)
            return emitOpError() << what << " must be a flat RowMajor or VectorLayout run, got "
                                 << stringifyLayoutTag(tag);
        // The callee reads one flat run from the base pointer: a static layout has to be tightly packed.
        llvm::SmallVector<int64_t, 4> shape, stride;
        if (failed(getIndexTreeLeavesForVerify(getOperation(), planeTy.getLayout().getShape(), shape, "shape")) ||
            failed(getIndexTreeLeavesForVerify(getOperation(), planeTy.getLayout().getStride(), stride, "stride")))
            return mlir::failure();
        int64_t run = 1;
        bool packed = shape.size() == stride.size();
        for (auto [extent, step] : llvm::zip(llvm::reverse(shape), llvm::reverse(stride))) {
            if (mlir::ShapedType::isDynamic(extent) || mlir::ShapedType::isDynamic(step))
                return mlir::success(); // A dynamic extent or stride is the caller's to keep packed.
            packed &= step == run;
            run *= extent;
        }
        if (!packed)
            return emitOpError() << what << " must be one contiguous run of bytes";
        return mlir::success();
    };
    if (mlir::failed(verifyPlane(getSrc(), "src")))
        return mlir::failure();
    mlir::Value srcUv = getSrcUv();
    // With a constant format the plane is present exactly when the callee reads
    // it. With a runtime format the callee cannot tell, so it is always passed.
    if (format ? isYuv420sp != static_cast<bool>(srcUv) : !srcUv)
        return emitOpError(
            format ? "src_uv must be present exactly for YUV420SP_U8" :
                     "a runtime format needs src_uv, the Y plane for a format that does not read it");
    if (srcUv && mlir::failed(verifyPlane(srcUv, "src_uv")))
        return mlir::failure();

    if (dstTy.getPtr().getAddrspace() != AddressSpace::l1 ||
        dstTy.getLayout().getLayoutTag() != LayoutTag::VectorLayout)
        return emitOpError("destination must be a contiguous L1 tensor tagged VectorLayout, got ")
               << stringifyAddressSpace(dstTy.getPtr().getAddrspace()) << "/"
               << stringifyLayoutTag(dstTy.getLayout().getLayoutTag());
    ::mlir::Type dstElem = dstTy.getPtr().getPointee();
    int64_t elementBytes = dstElem.isF16() ? 2 : (dstElem.isUnsignedInteger(8) || dstElem.isSignlessInteger(8)) ? 1 : 0;
    if (elementBytes == 0)
        return emitOpError("destination element type must be u8, i8, or f16, got ") << dstElem;

    std::optional<int64_t> paddingMode = constant(getPaddingMode());
    std::optional<int64_t> singleLine = constant(getSingleLine());
    // Single-line mode reads one row, so the vertical padding has only that row to copy from.
    std::optional<int64_t> cropRows = singleLine && *singleLine ? std::optional<int64_t>(1) : cropH;
    if (mlir::failed(requireRange(getPaddingMode(), "padding mode", 0, 3)))
        return mlir::failure();
    // Constant padding only fills columns; block and mirrored-block padding copy
    // from the crop, so they cannot reach further than the crop extends.
    if (paddingMode && *paddingMode == 0 && ((padTop && *padTop != 0) || (padBottom && *padBottom != 0)))
        return emitOpError("constant padding supports left and right padding only");
    auto exceeds = [](std::optional<int64_t> size, std::optional<int64_t> crop) {
        return size && crop && *size > *crop;
    };
    if (paddingMode && *paddingMode >= 2 &&
        (exceeds(padTop, cropRows) || exceeds(padBottom, cropRows) || exceeds(padLeft, cropW) ||
         exceeds(padRight, cropW)))
        return emitOpError("block and mirrored-block padding cannot exceed the crop size");
    std::optional<int64_t> channelPaddingMode = constant(getChannelPaddingMode());
    if (channelPaddingMode && *channelPaddingMode != 0 && *channelPaddingMode != 1)
        return emitOpError("channel_padding mode must be 0 (32 bytes) or 1 (4 channels)");
    std::optional<int64_t> swapRb = constant(getSwapRb());
    std::optional<int64_t> swapUv = constant(getSwapUv()), swapAx = constant(getSwapAx());
    std::optional<int64_t> cscEnable = constant(getCscEnable());
    for (auto [value, what] :
         {std::pair{getSwapRb(), "swap entries"}, std::pair{getSwapUv(), "swap entries"},
          std::pair{getSwapAx(), "swap entries"}, std::pair{getCscEnable(), "csc enable flag"},
          std::pair{getSingleLine(), "single_line"}}) {
        if (std::optional<int64_t> flag = constant(value); flag && *flag != 0 && *flag != 1)
            return emitOpError() << what << " must be 0 or 1";
    }
    // Which swaps the load reads follows the format, where that is a constant.
    if (format) {
        if (swapRb && *swapRb != 0 && !isRgb && !isXrgb)
            return emitOpError("swapping R/B needs RGB888_U8 or XRGB8888_U8");
        if (swapUv && *swapUv != 0 && !isYuv420sp)
            return emitOpError("swapping U/V needs YUV420SP_U8");
        if (swapAx && *swapAx != 0 && !isXrgb)
            return emitOpError("swapping A/X needs XRGB8888_U8");
    }

    // The helper narrows the configuration to the field widths of AippParams: u8
    // means and biases, i16 matrix entries, u16 bit patterns. A fill value is a bit
    // pattern of the destination type, or the value itself for u8 and i8.
    for (auto [value, what] :
         {std::pair{getMean_0(), "dtc mean"}, std::pair{getMean_1(), "dtc mean"}, std::pair{getMean_2(), "dtc mean"},
          std::pair{getCscBiasIn_0(), "csc bias"}, std::pair{getCscBiasIn_1(), "csc bias"},
          std::pair{getCscBiasIn_2(), "csc bias"}, std::pair{getCscBiasOut_0(), "csc bias"},
          std::pair{getCscBiasOut_1(), "csc bias"}, std::pair{getCscBiasOut_2(), "csc bias"}}) {
        if (mlir::failed(requireRange(value, what, 0, 255)))
            return mlir::failure();
    }
    for (auto [value, what] :
         {std::pair{getCscR0c0(), "csc matrix entry"}, std::pair{getCscR0c1(), "csc matrix entry"},
          std::pair{getCscR0c2(), "csc matrix entry"}, std::pair{getCscR1c0(), "csc matrix entry"},
          std::pair{getCscR1c1(), "csc matrix entry"}, std::pair{getCscR1c2(), "csc matrix entry"},
          std::pair{getCscR2c0(), "csc matrix entry"}, std::pair{getCscR2c1(), "csc matrix entry"},
          std::pair{getCscR2c2(), "csc matrix entry"}}) {
        if (mlir::failed(requireRange(value, what, -32768, 32767)))
            return mlir::failure();
    }
    for (auto [value, what] :
         {std::pair{getMin_0(), "f16 bit pattern"}, std::pair{getMin_1(), "f16 bit pattern"},
          std::pair{getMin_2(), "f16 bit pattern"}, std::pair{getVar_0(), "f16 bit pattern"},
          std::pair{getVar_1(), "f16 bit pattern"}, std::pair{getVar_2(), "f16 bit pattern"}}) {
        if (mlir::failed(requireRange(value, what, 0, 65535)))
            return mlir::failure();
    }
    for (auto [value, what] :
         {std::pair{getPaddingValue_0(), "padding value"}, std::pair{getPaddingValue_1(), "padding value"},
          std::pair{getPaddingValue_2(), "padding value"}, std::pair{getPaddingValue_3(), "padding value"},
          std::pair{getChannelPaddingValue(), "channel padding value"}}) {
        if (mlir::failed(
                elementBytes == 2 ? requireRange(value, what, 0, 65535) : requireRange(value, what, -128, 255)))
            return mlir::failure();
    }

    auto staticElements = [](TlaTensorType type) -> int64_t {
        llvm::SmallVector<int64_t, 4> shape;
        if (failed(getTlaIndexTreeLeaves(type.getLayout().getShape().getTree(), shape)))
            return -1;
        int64_t elements = 1;
        for (int64_t extent : shape) {
            if (mlir::ShapedType::isDynamic(extent) || extent < 1)
                return -1;
            elements *= extent;
        }
        return elements;
    };
    // The output size follows from the window and the padding and channel modes:
    // check the scratch and the destination against it where those are static.
    bool staticPads = padTop && padBottom && padLeft && padRight;
    std::optional<int64_t> rows;
    if (singleLine)
        rows = *singleLine ? 1 : cropH;
    if (rows && staticPads && cropW && paddingMode && channelPaddingMode) {
        int64_t verticalPadding = *paddingMode == 0 ? 0 : *padTop + *padBottom;
        int64_t outputChannels = *channelPaddingMode == 1 ? 4 : 32 / elementBytes;
        int64_t outputElements = (*rows + verticalPadding) * (*cropW + *padLeft + *padRight) * outputChannels;
        // The scratch-to-L1 copy moves whole 32-byte blocks.
        int64_t outputStorage = (outputElements + 32 / elementBytes - 1) / (32 / elementBytes) * (32 / elementBytes);
        if (outputStorage * elementBytes > 256 * 1024)
            return emitOpError("output exceeds the 256 KiB per-block AIPP scratch");
        int64_t dstElements = staticElements(dstTy);
        if (dstElements >= 0 && dstElements < outputStorage)
            return emitOpError("dst holds fewer elements than the padded output image");
    }

    // Address alignment of the effective start addresses: only a provably misaligned
    // coordinate is rejected, a base too weakly aligned to prove it is the caller's.
    auto staticElementOffset = [](TlaTensorType type) -> int64_t {
        llvm::SmallVector<int64_t, 4> stride, coord;
        if (failed(getTlaIndexTreeLeaves(type.getLayout().getStride().getTree(), stride)) ||
            failed(getTlaIndexTreeLeaves(type.getCoord().getTree(), coord)) || stride.size() != coord.size())
            return -1;
        int64_t offset = 0;
        for (auto [step, index] : llvm::zip(stride, coord)) {
            if (mlir::ShapedType::isDynamic(step) || mlir::ShapedType::isDynamic(index))
                return -1;
            offset += step * index;
        }
        return offset;
    };
    int64_t dstOffset = staticElementOffset(dstTy);
    if (dstOffset >= 0 && (dstOffset * elementBytes) % std::gcd<int64_t>(dstTy.getPtr().getAlignment(), 32) != 0)
        return emitOpError("effective L1 destination address must be 32-byte aligned");
    // The alignment a format needs follows the format, where that is a constant.
    int64_t srcAlignment = isXrgb ? 4 : isYuv420sp ? 2 : 1;
    auto verifyPlaneAlignment = [&](mlir::Value plane, llvm::StringRef what) -> mlir::LogicalResult {
        auto planeTy = mlir::cast<TlaTensorType>(plane.getType());
        int64_t offset = staticElementOffset(planeTy);
        if (offset >= 0 && offset % std::gcd<int64_t>(planeTy.getPtr().getAlignment(), srcAlignment) != 0)
            return emitOpError() << "effective " << what << " address must be " << srcAlignment << "-byte aligned";
        return mlir::success();
    };
    if (mlir::failed(verifyPlaneAlignment(getSrc(), "src")))
        return mlir::failure();
    if (srcUv && mlir::failed(verifyPlaneAlignment(srcUv, "src_uv")))
        return mlir::failure();

    return mlir::success();
}

mlir::LogicalResult FillOp::verify()
{
    if (mlir::failed(requireMatrixTiles(getOperation())))
        return mlir::failure();
    if (!hasEnclosingRegion<CubeOp>(getOperation()))
        return emitOpError("must be nested inside a tla.cube region");
    auto dstTy = mlir::dyn_cast<TlaTensorType>(getDst().getType());
    if (!dstTy)
        return mlir::success(); // Operand type verifier handles malformed tensors.

    if (dstTy.getPtr().getAddrspace() != AddressSpace::l1)
        return emitOpError("fill destination must be an l1 tile");
    LayoutTag tag = dstTy.getLayout().getLayoutTag();
    bool scaleLayout = tag == LayoutTag::zZMxScale || tag == LayoutTag::nNMxScale;
    if (tag != LayoutTag::zN && tag != LayoutTag::nZ && !scaleLayout)
        return emitOpError("fill destination must be tagged zN or nZ, or zZMxScale/nNMxScale for E8M0");
    ::mlir::Type elem = dstTy.getPtr().getPointee();
    bool scaleElement = mlir::isa<::tla::Float8E8M0Type>(elem);
    bool packedElement = ::tla::isPackedFp4Type(elem) || mlir::isa<mlir::Float8E4M3FNType, mlir::Float8E5M2Type>(elem);
    if (!::tla::isOfficialL1FillElementType(elem) && !packedElement && !scaleElement)
        return emitOpError("unsupported L1 fill destination element type");
    if (scaleLayout != scaleElement)
        return emitOpError("E8M0 fill requires zZMxScale/nNMxScale; operand fill requires zN/nZ");
    if (packedElement || scaleElement) {
        ::llvm::APInt valueBits;
        if (mlir::matchPattern(getValue(), mlir::m_ConstantInt(&valueBits)) && !valueBits.isIntN(16))
            return emitOpError("fill bit pattern must be an unsigned 16-bit value");
    }
    return mlir::success();
}
// One thread block may hold at most this many threads on the supported targets.
// The lowering packs the product into hivm_regbaseintrins::SIMT_EntryAttr, whose
// value is a uint32_t, so an unchecked product would also truncate.
static constexpr int64_t kMaxSimtThreadsPerBlock = 2048;
// A warp is this many lanes, which is also the width of the shuffle control
// field's index: the hardware keeps its low 5 bits and discards the rest.
static constexpr int64_t kWarpSize = 32;

static mlir::LogicalResult verifyDcacheBypassPlacement(mlir::Operation* op)
{
    bool inCube = hasEnclosing<CubeOp>(op);
    bool inVector = hasEnclosing<VectorOp>(op);
    if (!inCube && !inVector && !isInLoweredFunc(op))
        return op->emitOpError("must be nested inside a tla.cube or tla.vector region");
    if (inCube && inVector)
        return op->emitOpError("mixed cube/vector placement is unsupported");
    if (hasEnclosing<VecFuncOp>(op))
        return op->emitOpError("requires scalar core code outside tla.vec.func");
    return mlir::success();
}

mlir::LogicalResult ArchLoadBypassDcacheOp::verify()
{
    if (mlir::failed(verifyDcacheBypassPlacement(getOperation())))
        return mlir::failure();
    auto resultType = mlir::cast<mlir::IntegerType>(getResult().getType());
    if (!llvm::is_contained(llvm::ArrayRef<unsigned>{8, 16, 32, 64}, resultType.getWidth()))
        return emitOpError("result must be an 8-, 16-, 32-, or 64-bit integer");
    return mlir::success();
}

mlir::LogicalResult ArchStoreBypassDcacheOp::verify()
{
    if (mlir::failed(verifyDcacheBypassPlacement(getOperation())))
        return mlir::failure();
    auto valueType = mlir::cast<mlir::IntegerType>(getValue().getType());
    if (!llvm::is_contained(llvm::ArrayRef<unsigned>{8, 16, 32, 64}, valueType.getWidth()))
        return emitOpError("value must be an 8-, 16-, 32-, or 64-bit integer");
    return mlir::success();
}

static mlir::LogicalResult verifyScalarArchPlacement(mlir::Operation* op)
{
    if (op->getParentOfType<VecFuncOp>() || (!op->getParentOfType<VectorOp>() && !op->getParentOfType<CubeOp>()))
        return op->emitOpError("requires a scalar tla.vector or tla.cube region");
    return mlir::success();
}

mlir::LogicalResult ArchDcachePrefetchOp::verify()
{
    if (mlir::cast<PtrType>(getAddress().getType()).getAddrspace() != AddressSpace::gm)
        return emitOpError("requires a GM pointer");
    return verifyScalarArchPlacement(*this);
}

static mlir::LogicalResult verifyUbDcciPlacement(mlir::Operation* op);

mlir::LogicalResult ArchDcciCachelinesOp::verify()
{
    if (getTarget() == ::DcciTarget::ub)
        return verifyUbDcciPlacement(getOperation());
    return mlir::success();
}

mlir::LogicalResult ArchDcciUbCachelineOp::verify()
{
    return verifyUbDcciPlacement(getOperation());
}

// Before core-region flattening, the enclosing region identifies the issuer.
// After flattening, the split function carries the concrete core type.
static std::optional<mlir::hivm::TFuncCoreType> getScalarArchCoreType(mlir::Operation* op)
{
    if (op->getParentOfType<VecFuncOp>())
        return std::nullopt;
    bool aiv = bool(op->getParentOfType<VectorOp>());
    bool aic = bool(op->getParentOfType<CubeOp>());
    if (aiv != aic)
        return aiv ? mlir::hivm::TFuncCoreType::AIV : mlir::hivm::TFuncCoreType::AIC;
    if (aiv && aic)
        return std::nullopt;
    if (auto func = op->getParentOfType<mlir::func::FuncOp>()) {
        auto issuer = func->getAttrOfType<mlir::hivm::TFuncCoreTypeAttr>(mlir::hivm::TFuncCoreTypeAttr::name);
        if (issuer && (issuer.getFuncCoreType() == mlir::hivm::TFuncCoreType::AIV ||
                       issuer.getFuncCoreType() == mlir::hivm::TFuncCoreType::AIC))
            return issuer.getFuncCoreType();
    }
    return std::nullopt;
}

static mlir::LogicalResult verifyUbDcciPlacement(mlir::Operation* op)
{
    if (op->getParentOfType<CubeOp>())
        return op->emitOpError("UB DCCI is AIV-only and requires a scalar tla.vector region");
    auto coreType = getScalarArchCoreType(op);
    if (!coreType)
        return op->emitOpError("requires one scalar tla.vector region outside tla.vec.func");
    if (*coreType != mlir::hivm::TFuncCoreType::AIV)
        return op->emitOpError("UB DCCI is AIV-only and requires a scalar tla.vector region");
    return mlir::success();
}

mlir::LogicalResult ArchICachePrefetchOp::verify()
{
    auto coreType = getScalarArchCoreType(getOperation());
    if (!coreType)
        return emitOpError("requires one scalar vector or cube region outside tla.vec.func");
    int64_t limit = *coreType == mlir::hivm::TFuncCoreType::AIV ? 7 : 15;
    int64_t units = getPrefetchUnitsAttr().getInt();
    if (units < 0 || units > limit)
        return emitOpError() << "prefetch_units must be in [0, " << limit << "]";
    return mlir::success();
}

mlir::LogicalResult ArchGetICachePrefetchStatusOp::verify()
{
    if (!getScalarArchCoreType(getOperation()))
        return emitOpError("requires one scalar vector or cube region outside tla.vec.func");
    return mlir::success();
}

mlir::LogicalResult ArchDynamicUbSizeOp::verify()
{
    mlir::Operation* op = getOperation();
    if (op->getParentOfType<mlir::func::FuncOp>() || op->getParentOfType<FuncOp>())
        return mlir::success();
    return emitOpError("must be nested inside a kernel function");
}

mlir::LogicalResult ArchGetProgramCounterOp::verify()
{
    mlir::Operation* op = getOperation();
    if (auto vf = op->getParentOfType<VecFuncOp>()) {
        if (!hasSimdMode(vf))
            return emitOpError("is unavailable inside tla.vec.func(mode=\"simt\")");
        return emitOpError(
            "reads the AI Core scalar PC register and cannot execute inside "
            "tla.vec.func(mode=\"simd\"); place it in an enclosing scalar scope "
            "(tla.vector, tla.cube, or kernel top level)");
    }
    if (op->getParentOfType<VectorOp>() && op->getParentOfType<CubeOp>())
        return emitOpError("cannot be nested inside both tla.vector and tla.cube");
    bool inKernel = op->getParentOfType<VectorOp>() || op->getParentOfType<CubeOp>() ||
                    op->getParentOfType<mlir::func::FuncOp>() || op->getParentOfType<FuncOp>();
    if (inKernel)
        return mlir::success();
    return emitOpError("must be nested inside a kernel function");
}

namespace {
constexpr std::pair<unsigned, unsigned> ctrlFields[] = {{6, 8},   {9, 10},  {45, 45}, {48, 48}, {49, 49},
                                                        {50, 50}, {53, 53}, {59, 59}, {60, 60}};

mlir::LogicalResult verifyScalarCtrlPlacement(mlir::Operation* op)
{
    if (!getScalarArchCoreType(op))
        return op->emitOpError("requires a scalar tla.vector or tla.cube region");
    return mlir::success();
}

mlir::LogicalResult verifyCtrlMask(mlir::Operation* op, uint64_t selected, mlir::Value bits)
{
    if (!selected)
        return op->emitOpError("requires a nonempty CTRL field mask");
    uint64_t remaining = selected;
    llvm::APInt constant;
    bool known = mlir::matchPattern(bits, mlir::m_ConstantInt(&constant));
    for (auto [lo, hi] : ctrlFields) {
        uint64_t field = ((UINT64_C(1) << (hi - lo + 1)) - 1) << lo;
        if ((remaining & field) != field)
            continue;
        if (known && (lo == 6 || lo == 9) && (constant.getZExtValue() & field) == field)
            return op->emitOpError("reserved atomic field encoding");
        remaining &= ~field;
    }
    if (remaining)
        return op->emitOpError("mask must select only complete documented CTRL fields");
    return verifyScalarCtrlPlacement(op);
}
} // namespace

mlir::LogicalResult ArchGetCtrlOp::verify()
{
    if (!(getLo() == 0 && getHi() == 63) &&
        !llvm::is_contained(ctrlFields, std::make_pair(unsigned(getLo()), unsigned(getHi()))))
        return emitOpError("requires a documented CTRL field or the full register");
    return verifyScalarCtrlPlacement(*this);
}

mlir::LogicalResult ArchSetCtrlOp::verify()
{
    return verifyCtrlMask(*this, getMask(), getBits());
}

static mlir::LogicalResult requireSimtVecFunc(mlir::Operation* op)
{
    auto region = op->getParentOfType<VecFuncOp>();
    auto mode = region ? region->getAttrOfType<mlir::StringAttr>("mode") : mlir::StringAttr{};
    if (!mode || !mode.getValue().equals_insensitive("simt"))
        return op->emitOpError("must be nested inside a tla.vec.func with mode='simt'");
    return mlir::success();
}

mlir::LogicalResult SimtMulHiOp::verify()
{
    return requireSimtVecFunc(getOperation());
}

mlir::LogicalResult ArchLaneIdxOp::verify()
{
    return requireSimtVecFunc(getOperation());
}

mlir::LogicalResult SimtCeilOp::verify()
{
    return requireSimtVecFunc(getOperation());
}

mlir::LogicalResult ArchActivemaskOp::verify()
{
    return requireSimtVecFunc(getOperation());
}

mlir::LogicalResult ArchVoteBallotOp::verify()
{
    return requireSimtVecFunc(getOperation());
}

mlir::LogicalResult ArchVoteAllOp::verify()
{
    return requireSimtVecFunc(getOperation());
}

mlir::LogicalResult ArchVoteAnyOp::verify()
{
    return requireSimtVecFunc(getOperation());
}

mlir::LogicalResult SimtLog1pOp::verify()
{
    return requireSimtVecFunc(getOperation());
}

mlir::LogicalResult SimtRsqrtOp::verify()
{
    return requireSimtVecFunc(getOperation());
}

mlir::LogicalResult ArchLanemaskOp::verify()
{
    if (failed(requireSimtVecFunc(getOperation())))
        return mlir::failure();
    auto mode = getMode();
    if (mode != "eq" && mode != "lt" && mode != "le" && mode != "gt" && mode != "ge")
        return emitOpError("mode must be one of eq, lt, le, gt, ge");
    return mlir::success();
}

template <typename OpTy>
static mlir::LogicalResult verifySimtBasedLog(OpTy op)
{
    if (failed(requireSimtVecFunc(op.getOperation())))
        return mlir::failure();
    auto type = op.getOperand().getType();
    if (!type.isF16() && !type.isBF16() && !type.isF32())
        return op.emitOpError("requires an f16, bf16 or f32 scalar");
    return mlir::success();
}

mlir::LogicalResult SimtLog2Op::verify()
{
    return verifySimtBasedLog(*this);
}

mlir::LogicalResult SimtLog10Op::verify()
{
    return verifySimtBasedLog(*this);
}

mlir::LogicalResult SimtFastDivOp::verify()
{
    return requireSimtVecFunc(getOperation());
}

mlir::LogicalResult SimtFastModOp::verify()
{
    return requireSimtVecFunc(getOperation());
}

mlir::LogicalResult SimtFmaOp::verify()
{
    return requireSimtVecFunc(getOperation());
}

mlir::LogicalResult SimtRemOp::verify()
{
    return requireSimtVecFunc(getOperation());
}

mlir::LogicalResult SimtSinOp::verify()
{
    return requireSimtVecFunc(getOperation());
}

mlir::LogicalResult SimtCosOp::verify()
{
    return requireSimtVecFunc(getOperation());
}

mlir::LogicalResult SimtTanOp::verify()
{
    return requireSimtVecFunc(getOperation());
}

mlir::LogicalResult SimtAsinOp::verify()
{
    return requireSimtVecFunc(getOperation());
}

mlir::LogicalResult SimtSinhOp::verify()
{
    return requireSimtVecFunc(getOperation());
}

mlir::LogicalResult SimtAcosOp::verify()
{
    return requireSimtVecFunc(getOperation());
}

mlir::LogicalResult SimtCoshOp::verify()
{
    return requireSimtVecFunc(getOperation());
}

mlir::LogicalResult SimtAtanOp::verify()
{
    return requireSimtVecFunc(getOperation());
}

mlir::LogicalResult SimtTanhOp::verify()
{
    return requireSimtVecFunc(getOperation());
}

mlir::LogicalResult SimtErfcOp::verify()
{
    return requireSimtVecFunc(getOperation());
}

mlir::LogicalResult SimtErfinvOp::verify()
{
    return requireSimtVecFunc(getOperation());
}

mlir::LogicalResult SimtExpm1Op::verify()
{
    return requireSimtVecFunc(getOperation());
}

mlir::LogicalResult SimtSignbitOp::verify()
{
    return requireSimtVecFunc(getOperation());
}

mlir::LogicalResult ArchPopcOp::verify()
{
    return requireSimtVecFunc(getOperation());
}

mlir::LogicalResult ArchWarpReduceOp::verify()
{
    if (failed(requireSimtVecFunc(getOperation())))
        return mlir::failure();
    if (getKind() != "add" && getKind() != "max" && getKind() != "min")
        return emitOpError("kind must be one of add, max, min");
    auto type = getValue().getType();
    bool integer = type.isSignlessInteger(8) || type.isSignlessInteger(16) || type.isSignlessInteger(32);
    if (!integer && !type.isF16() && !type.isF32())
        return emitOpError("value must be i8, i16, i32, f16, or f32");
    if (getIsUnsigned() && !integer)
        return emitOpError("isUnsigned requires an integer value");
    return mlir::success();
}

mlir::LogicalResult SubBlockNumOp::verify()
{
    if (hasEnclosing<VecFuncOp>(getOperation()))
        return emitOpError("compute outside tla.vec.func and pass the scalar into the region");
    return mlir::success();
}

mlir::LogicalResult VecFuncOp::verify()
{
    if (!hasEnclosingRegion<VectorOp>(getOperation()))
        return emitOpError("must be nested inside a tla.vector region");

    mlir::Operation* op = getOperation();
    // A missing mode means "simd" -- that is the documented default and what the
    // lowering assumes -- but a mode that is spelled out must be one we know,
    // otherwise a typo silently lowers as SIMD.
    bool isSimt = false;
    if (auto modeAttr = op->getAttrOfType<mlir::StringAttr>("mode")) {
        llvm::StringRef mode = modeAttr.getValue();
        isSimt = mode.equals_insensitive("simt");
        if (!isSimt && !mode.equals_insensitive("simd"))
            return emitOpError() << "mode must be \"simd\" or \"simt\", got \"" << mode << "\"";
    }

    auto dimsAttr = op->getAttrOfType<mlir::DenseI64ArrayAttr>("thread_block_dim");
    if (!isSimt) {
        if (dimsAttr)
            return emitOpError("'thread_block_dim' is only valid with mode = \"simt\"");
        return mlir::success();
    }

    if (!dimsAttr)
        return emitOpError("mode = \"simt\" requires a 'thread_block_dim' attribute");
    if (dimsAttr.size() != 3)
        return emitOpError() << "'thread_block_dim' must have exactly 3 elements, got " << dimsAttr.size();

    int64_t product = 1;
    for (int i = 0; i < 3; ++i) {
        int64_t extent = dimsAttr[i];
        if (extent < 1)
            return emitOpError() << "'thread_block_dim' entries must be positive, got " << extent << " at index " << i;
        // Bound each factor before multiplying dimensions from hand-written IR.
        if (extent > kMaxSimtThreadsPerBlock)
            return emitOpError() << "'thread_block_dim' entry at index " << i << " exceeds " << kMaxSimtThreadsPerBlock;
        product *= extent;
    }
    if (product > kMaxSimtThreadsPerBlock)
        return emitOpError() << "thread_block_dim describes " << product
                             << " threads per block, more than the supported maximum of " << kMaxSimtThreadsPerBlock;

    return mlir::success();
}

static mlir::LogicalResult verifyInterleaveLikeElementTypes(
    mlir::Operation* op, VectorSSAType src0Type, VectorSSAType src1Type, VectorSSAType dst0Type, VectorSSAType dst1Type)
{
    mlir::Type src0ElementType = src0Type.getElementType();
    mlir::Type src1ElementType = src1Type.getElementType();
    mlir::Type dst0ElementType = dst0Type.getElementType();
    mlir::Type dst1ElementType = dst1Type.getElementType();
    if (src0ElementType != src1ElementType || src0ElementType != dst0ElementType || src0ElementType != dst1ElementType)
        return op->emitOpError() << "requires all operands and results to have the same element "
                                    "type, got "
                                 << "src0=" << src0ElementType << ", src1=" << src1ElementType
                                 << ", dst0=" << dst0ElementType << ", dst1=" << dst1ElementType;

    return mlir::success();
}

static mlir::LogicalResult verifyInterleaveLikeMaskTypes(
    mlir::Operation* op, MaskSSAType src0Type, MaskSSAType src1Type, MaskSSAType dst0Type, MaskSSAType dst1Type)
{
    if (src1Type != src0Type || dst0Type != src0Type || dst1Type != src0Type)
        return op->emitOpError("requires all operands and results to have the same MaskSSA type");

    int64_t lanes = src0Type.getPhysicalLanes();
    if (lanes != 64 && lanes != 128 && lanes != 256)
        return op->emitOpError("supports only mask<64>, mask<128>, and mask<256>; mask<32>/b64 is unsupported");

    return mlir::success();
}

mlir::LogicalResult PackOp::verify()
{
    if (!hasEnclosingRegion<VecFuncOp>(getOperation()))
        return emitOpError("must be nested inside a tla.vec.func region");

    if (auto src = mlir::dyn_cast<VectorSSAx2Type>(getSrc().getType())) {
        if (!src.getElementType().isInteger(64))
            return emitOpError("double-VL pack requires 64-bit integer elements");
        auto dst = mlir::dyn_cast<VectorSSAType>(getResult().getType());
        if (!dst || dst.getValidLanes() != 64 || !dst.getElementType().isUnsignedInteger(32) ||
            getPart() != RegPart::low)
            return emitOpError("double-VL pack requires LOW and a full UInt32 result");
        return mlir::success();
    }

    if (auto src = mlir::dyn_cast<VectorSSAType>(getSrc().getType())) {
        auto dst = mlir::dyn_cast<VectorSSAType>(getResult().getType());
        if (!dst)
            return emitOpError("requires source and result to both be VectorSSA or both be MaskSSA");
        if (auto region = getOperation()->getParentOfType<VecFuncOp>())
            if (auto mode = region->getAttrOfType<mlir::StringAttr>("mode"))
                if (!mode.getValue().equals_insensitive("simd"))
                    return emitOpError("is only supported in tla.vec.func(mode='simd')");

        auto srcInt = mlir::dyn_cast<mlir::IntegerType>(src.getElementType());
        auto dstInt = mlir::dyn_cast<mlir::IntegerType>(dst.getElementType());
        if (!srcInt || !dstInt || !dstInt.isUnsigned() ||
            (dstInt.getWidth() != 8 && dstInt.getWidth() != 16 && dstInt.getWidth() != 32) ||
            srcInt.getWidth() != 2 * dstInt.getWidth())
            return emitOpError() << "unsupported vector element type pair " << src.getElementType() << " -> "
                                 << dst.getElementType()
                                 << "; expected 16->8, 32->16 or 64->32 integers with an unsigned result";

        // VectorSSAType caps values at one 256-byte register (RegTraitNumOne).
        // CANN RegTraitNumTwo supports LOW only, but is not represented here.
        if (src.getValidLanes() != 2048 / srcInt.getWidth() || dst.getValidLanes() != 2048 / dstInt.getWidth())
            return emitOpError("requires full 256-byte vector registers (RegTraitNumOne)");
        return mlir::success();
    }
    if (auto src = mlir::dyn_cast<MaskSSAType>(getSrc().getType())) {
        auto dst = mlir::dyn_cast<MaskSSAType>(getResult().getType());
        if (!dst)
            return emitOpError("requires source and result to both be VectorSSA or both be MaskSSA");
        int64_t srcLanes = src.getPhysicalLanes();
        int64_t resultLanes = dst.getPhysicalLanes();
        if (srcLanes == 256) {
            if (resultLanes != 256)
                return emitOpError() << "a 256-lane mask source packs to a 256-lane result, got " << resultLanes;
        } else if (resultLanes != 2 * srcLanes) {
            return emitOpError() << "mask result must have twice the source lane count, got source " << srcLanes
                                 << " and result " << resultLanes;
        }
        return mlir::success();
    }
    return emitOpError("expects VectorSSA or MaskSSA operands");
}

mlir::LogicalResult UnpackOp::verify()
{
    if (!hasEnclosingRegion<VecFuncOp>(getOperation()))
        return emitOpError("must be nested inside a tla.vec.func region");
    if (auto region = getOperation()->getParentOfType<VecFuncOp>())
        if (auto mode = region->getAttrOfType<mlir::StringAttr>("mode"))
            if (!mode.getValue().equals_insensitive("simd"))
                return emitOpError("is only supported in tla.vec.func(mode='simd')");

    if (auto src = mlir::dyn_cast<MaskSSAType>(getSrc().getType())) {
        auto dst = mlir::dyn_cast<MaskSSAType>(getResult().getType());
        if (!dst)
            return emitOpError("requires source and result to both be VectorSSA or both be MaskSSA");
        int64_t srcLanes = src.getPhysicalLanes();
        int64_t resultLanes = dst.getPhysicalLanes();
        if (srcLanes != 64 && srcLanes != 128 && srcLanes != 256)
            return emitOpError() << "unsupported mask source width " << srcLanes << "; expected 64, 128 or 256 lanes";
        if (srcLanes != 2 * resultLanes)
            return emitOpError() << "mask result must have half the source lane count, got source " << srcLanes
                                 << " and result " << resultLanes;
        return mlir::success();
    }

    auto src = mlir::cast<VectorSSAType>(getSrc().getType());
    if (auto wide = mlir::dyn_cast<VectorSSAx2Type>(getResult().getType())) {
        auto elem = mlir::dyn_cast<mlir::IntegerType>(wide.getElementType());
        if (!elem || elem.getWidth() != 64)
            return emitOpError("double-VL unpack requires 64-bit integer elements");
        auto from = src.getElementType();
        const bool matches = elem.isUnsigned() ? from.isUnsignedInteger(32) : from.isSignlessInteger(32);
        if (!matches || src.getValidLanes() != 64 || getPart() != RegPart::low)
            return emitOpError(
                "double-VL unpack requires LOW and a full 64-lane i32 or ui32 source with matching signedness");
        return mlir::success();
    }

    auto dst = mlir::dyn_cast<VectorSSAType>(getResult().getType());
    if (!dst)
        return emitOpError("requires source and result to both be VectorSSA or both be MaskSSA");
    // 64-bit destinations are legal (i32/u32 sources widen to i64/u64); the
    // AIV stubs compose them because Ascend 950 has no native vunpack for
    // that width. 64-bit sources would need a 128-bit destination and stay
    // rejected.
    auto srcInt = mlir::dyn_cast<mlir::IntegerType>(src.getElementType());
    auto dstInt = mlir::dyn_cast<mlir::IntegerType>(dst.getElementType());
    if (!srcInt || !dstInt || srcInt.isUnsigned() != dstInt.isUnsigned() ||
        (srcInt.getWidth() != 8 && srcInt.getWidth() != 16 && srcInt.getWidth() != 32) ||
        dstInt.getWidth() != 2 * srcInt.getWidth())
        return emitOpError() << "unsupported vector element type pair " << src.getElementType() << " -> "
                             << dst.getElementType()
                             << "; expected 8->16, 16->32 or 32->64 integers with matching signedness";

    // VectorSSAType caps values at one 256-byte register.
    if (src.getValidLanes() != 2048 / srcInt.getWidth() || dst.getValidLanes() != 2048 / dstInt.getWidth())
        return emitOpError("requires full 256-byte vector registers (RegTraitNumOne)");
    return mlir::success();
}

mlir::LogicalResult InterleaveOp::verify()
{
    if (!hasEnclosingRegion<VecFuncOp>(getOperation()))
        return emitOpError("must be nested inside a tla.vec.func region");

    if (auto type = mlir::dyn_cast<VectorSSAx2Type>(getSrc0().getType())) {
        if (getSrc1().getType() != type || getDst0().getType() != type || getDst1().getType() != type)
            return emitOpError("requires matching double-VL operands and results");
        if (!type.getElementType().isInteger(64))
            return emitOpError("double-VL interleave requires 64-bit integer elements");
        return mlir::success();
    }

    if (auto srcType = mlir::dyn_cast<VectorSSAType>(getSrc0().getType())) {
        auto src1Type = mlir::dyn_cast<VectorSSAType>(getSrc1().getType());
        auto dst0Type = mlir::dyn_cast<VectorSSAType>(getDst0().getType());
        auto dst1Type = mlir::dyn_cast<VectorSSAType>(getDst1().getType());
        if (!src1Type || !dst0Type || !dst1Type)
            return emitOpError("requires all operands and results to be VectorSSA or all to be MaskSSA");
        return verifyInterleaveLikeElementTypes(getOperation(), srcType, src1Type, dst0Type, dst1Type);
    }
    if (auto srcType = mlir::dyn_cast<MaskSSAType>(getSrc0().getType())) {
        auto src1Type = mlir::dyn_cast<MaskSSAType>(getSrc1().getType());
        auto dst0Type = mlir::dyn_cast<MaskSSAType>(getDst0().getType());
        auto dst1Type = mlir::dyn_cast<MaskSSAType>(getDst1().getType());
        if (!src1Type || !dst0Type || !dst1Type)
            return emitOpError("requires all operands and results to be VectorSSA or all to be MaskSSA");
        return verifyInterleaveLikeMaskTypes(getOperation(), srcType, src1Type, dst0Type, dst1Type);
    }
    return emitOpError("expects VectorSSA or MaskSSA operands");
}

mlir::LogicalResult DeInterleaveOp::verify()
{
    if (!hasEnclosingRegion<VecFuncOp>(getOperation()))
        return emitOpError("must be nested inside a tla.vec.func region");

    if (auto type = mlir::dyn_cast<VectorSSAx2Type>(getSrc0().getType())) {
        if (getSrc1().getType() != type || getDst0().getType() != type || getDst1().getType() != type)
            return emitOpError("requires matching double-VL operands and results");
        if (!type.getElementType().isInteger(64))
            return emitOpError("double-VL deinterleave requires 64-bit integer elements");
        return mlir::success();
    }

    if (auto srcType = mlir::dyn_cast<VectorSSAType>(getSrc0().getType())) {
        auto src1Type = mlir::dyn_cast<VectorSSAType>(getSrc1().getType());
        auto dst0Type = mlir::dyn_cast<VectorSSAType>(getDst0().getType());
        auto dst1Type = mlir::dyn_cast<VectorSSAType>(getDst1().getType());
        if (!src1Type || !dst0Type || !dst1Type)
            return emitOpError("requires all operands and results to be VectorSSA or all to be MaskSSA");
        return verifyInterleaveLikeElementTypes(getOperation(), srcType, src1Type, dst0Type, dst1Type);
    }
    if (auto srcType = mlir::dyn_cast<MaskSSAType>(getSrc0().getType())) {
        auto src1Type = mlir::dyn_cast<MaskSSAType>(getSrc1().getType());
        auto dst0Type = mlir::dyn_cast<MaskSSAType>(getDst0().getType());
        auto dst1Type = mlir::dyn_cast<MaskSSAType>(getDst1().getType());
        if (!src1Type || !dst0Type || !dst1Type)
            return emitOpError("requires all operands and results to be VectorSSA or all to be MaskSSA");
        return verifyInterleaveLikeMaskTypes(getOperation(), srcType, src1Type, dst0Type, dst1Type);
    }
    return emitOpError("expects VectorSSA or MaskSSA operands");
}

// Register predicates describe the physical lane width of a 256-byte data
// register. Valid data lanes may be smaller, but predicate compatibility is
// determined by element width rather than VectorSSA valid_lanes.
static mlir::FailureOr<int64_t> getPhysicalVectorLanes(VectorSSAType vectorType)
{
    constexpr int64_t kVectorRegisterBytes = 256;
    int64_t elementBytes = elementStorageBytes(vectorType.getElementType());
    if (elementBytes <= 0 || kVectorRegisterBytes % elementBytes != 0)
        return mlir::failure();
    return kVectorRegisterBytes / elementBytes;
}

static mlir::LogicalResult verifyMaskMatchesVector(mlir::Operation* op, mlir::Value mask, VectorSSAType vectorType)
{
    if (!mask)
        return mlir::success();
    auto maskType = mlir::dyn_cast<MaskSSAType>(mask.getType());
    if (!maskType)
        return op->emitOpError("expected a !tla.mask<N> predicate");
    auto expectedPhysicalLanes = getPhysicalVectorLanes(vectorType);
    if (mlir::failed(expectedPhysicalLanes))
        return op->emitOpError() << "cannot derive predicate lanes for " << vectorType;
    if (maskType.getPhysicalLanes() != *expectedPhysicalLanes)
        return op->emitOpError() << "mask has " << maskType.getPhysicalLanes() << " predicate lanes, expected "
                                 << *expectedPhysicalLanes << " for " << vectorType.getElementType() << " VectorSSA";
    return mlir::success();
}

static mlir::LogicalResult verifyB32Pair(mlir::Operation* op, VectorSSAType lhs, VectorSSAType rhs, mlir::Value mask)
{
    auto vf = op->getParentOfType<VecFuncOp>();
    auto mode = vf ? vf->getAttrOfType<mlir::StringAttr>("mode") : mlir::StringAttr();
    if (!vf || (mode && !mode.getValue().equals_insensitive("simd")))
        return op->emitOpError("must be nested inside a SIMD tla.vec.func region");
    auto elem = mlir::dyn_cast<mlir::IntegerType>(lhs.getElementType());
    if (!elem || elem.isSigned() || elem.getWidth() != 32 || lhs.getValidLanes() != 64)
        return op->emitOpError("requires full 64-lane i32/u32 registers");
    if (lhs != rhs)
        return op->emitOpError("requires lhs and rhs to have the same VectorSSA type");
    return verifyMaskMatchesVector(op, mask, lhs);
}

template <typename CarryOp>
static mlir::LogicalResult verifyB32CarryPair(CarryOp op, mlir::Value dataResult)
{
    auto lhs = op.getLhs().getType();
    if (failed(verifyB32Pair(op.getOperation(), lhs, op.getRhs().getType(), op.getMask())) ||
        failed(verifyMaskMatchesVector(op.getOperation(), op.getCarryIn(), lhs)))
        return mlir::failure();
    if (dataResult.getType() != lhs || op.getCarryOut().getType() != op.getCarryIn().getType())
        return op.emitOpError("data result and carry-out types must match lhs and carry-in");
    return mlir::success();
}

mlir::LogicalResult AddCOp::verify()
{
    return verifyB32CarryPair(*this, getSum());
}

mlir::LogicalResult SubCOp::verify()
{
    return verifyB32CarryPair(*this, getDiff());
}

mlir::LogicalResult MullOp::verify()
{
    auto lhs = getLhs().getType();
    if (failed(verifyB32Pair(getOperation(), lhs, getRhs().getType(), getMask())))
        return mlir::failure();
    if (getLow().getType() != lhs || getHigh().getType() != lhs)
        return emitOpError("low and high result types must match lhs");
    return mlir::success();
}

// Vector compute ops must live inside a tla.vec.func region.
#define TLA_VERIFY_IN_VEC_FUNC(OpTy)                                           \
    mlir::LogicalResult OpTy::verify()                                         \
    {                                                                          \
        if (!hasEnclosingRegion<VecFuncOp>(getOperation()))                    \
            return emitOpError("must be nested inside a tla.vec.func region"); \
        return mlir::success();                                                \
    }

// AscendC Duplicate accepts Bool, the 8/16/32/64-bit integers, f16/bf16/f32,
// fp8 e4m3fn/e5m2, and the byte-carried TLA formats (hif8/e8m0/fp4x2).
static bool isSupportedFullElementType(mlir::Type elementType)
{
    if (auto intType = mlir::dyn_cast<mlir::IntegerType>(elementType)) {
        unsigned width = intType.getWidth();
        return width == 1 || width == 8 || width == 16 || width == 32 || width == 64;
    }
    return elementType.isF16() || elementType.isBF16() || elementType.isF32() ||
           mlir::isa<mlir::Float8E4M3FNType, mlir::Float8E5M2Type, HiFloat8Type, Float8E8M0Type>(elementType) ||
           isFp4PairType(elementType);
}

// The scalar carrier of a tla.full value: Bool/hif8/e8m0/fp4x2 broadcast an i8
// byte, unsigned elements broadcast their same-width signless twin, and every
// other element type broadcasts itself.
static bool isFullScalarCarrier(mlir::Type scalarType, mlir::Type elementType)
{
    if (scalarType == elementType)
        return true;
    if (isBoolElementType(elementType) || mlir::isa<HiFloat8Type, Float8E8M0Type>(elementType) ||
        isFp4PairType(elementType))
        return scalarType.isInteger(8);
    if (auto elemInt = mlir::dyn_cast<mlir::IntegerType>(elementType); elemInt && elemInt.isUnsigned()) {
        auto scalarInt = mlir::dyn_cast<mlir::IntegerType>(scalarType);
        return scalarInt && scalarInt.isSignless() && scalarInt.getWidth() == elemInt.getWidth();
    }
    return scalarType == elementType;
}

static mlir::LogicalResult verifyVectorX2Mask(mlir::Operation* op, mlir::Value mask, VectorSSAx2Type type)
{
    int64_t lanes = 512 / elementStorageBytes(type.getElementType());
    if (mask && mlir::cast<MaskSSAType>(mask.getType()).getPhysicalLanes() != lanes)
        return op->emitOpError() << "requires a " << lanes << "-lane mask for vector_x2";
    return mlir::success();
}

// tla.full broadcasts a scalar, or lane 0 of a vector source: a one-lane
// fragment such as a tla.reduce result, or a full-width register whose other
// lanes are ignored. A 64-bit vector source must be a whole register, as for
// the store and shift ops. The optional predicate must match the result,
// checked with the same helper the binary ops use.
mlir::LogicalResult FullOp::verify()
{
    if (!hasEnclosingRegion<VecFuncOp>(getOperation()))
        return emitOpError("must be nested inside a tla.vec.func region");
    if (auto region = getOperation()->getParentOfType<VecFuncOp>())
        if (auto mode = region->getAttrOfType<mlir::StringAttr>("mode"))
            if (!mode.getValue().equals_insensitive("simd"))
                return emitOpError("is only supported in tla.vec.func(mode='simd')");
    auto imag = getImag();
    auto mask = getMask();
    auto resultType = mlir::dyn_cast<VectorSSAType>(getResult().getType());
    auto wide = mlir::dyn_cast<VectorSSAx2Type>(getResult().getType());
    auto element = wide ? wide.getElementType() : resultType.getElementType();
    auto source = getValue().getType();
    if (auto component = getComplexComponentType(element)) {
        if (imag) {
            if (source != component || imag.getType() != component)
                return emitOpError("requires real and imaginary scalars matching the complex result element type");
        } else if (wide) {
            if (source != wide)
                return emitOpError("requires a complex source register pair matching the result type");
        } else {
            auto vec = mlir::dyn_cast<VectorSSAType>(source);
            if (!vec || vec.getElementType() != element || vec.getValidLanes() <= 0)
                return emitOpError("requires a nonempty source register matching the complex result element type");
        }
        if (wide)
            return verifyVectorX2Mask(getOperation(), mask, wide);
        return verifyMaskMatchesVector(getOperation(), mask, resultType);
    }
    if (imag)
        return emitOpError("an imaginary component requires a complex result element type");
    if (wide) {
        if (!source.isSignlessInteger(64) && source != wide)
            return emitOpError("double-VL broadcast requires a 64-bit scalar carrier or a matching register pair");
        return verifyVectorX2Mask(getOperation(), mask, wide);
    }
    if (mlir::isa<VectorSSAx2Type>(getValue().getType()))
        return emitOpError("double-VL input requires double-VL result");
    if (!isSupportedFullElementType(resultType.getElementType()))
        return emitOpError() << "unsupported full element type " << resultType.getElementType();
    if (auto srcType = mlir::dyn_cast<VectorSSAType>(getValue().getType())) {
        if (srcType.getElementType() != resultType.getElementType())
            return emitOpError() << "vector source element type " << srcType.getElementType()
                                 << " does not match result element type " << resultType.getElementType();
        // The 64-bit ops handle whole registers only, as for the load, store
        // and shift ops.
        if (srcType.getElementType().isInteger(64) && srcType.getValidLanes() != 32)
            return emitOpError("64-bit vector source requires a full 256-byte vector register (32 lanes)");
    } else if (!isFullScalarCarrier(getValue().getType(), resultType.getElementType())) {
        return emitOpError() << "scalar source type " << getValue().getType() << " is not a valid carrier for "
                             << resultType.getElementType();
    }
    return verifyMaskMatchesVector(getOperation(), mask, resultType);
}

#undef TLA_VERIFY_IN_VEC_FUNC

static mlir::LogicalResult verifyIntegerVectorX2Mask(mlir::Operation* op, mlir::Value mask, VectorSSAx2Type type)
{
    if (!type.getElementType().isInteger(64))
        return op->emitOpError("double-VL operation requires 64-bit integer elements");
    return verifyVectorX2Mask(op, mask, type);
}

static mlir::Type getArithmeticElementType(mlir::Type type)
{
    if (auto wide = mlir::dyn_cast<VectorSSAx2Type>(type))
        return wide.getElementType();
    if (auto vec = mlir::dyn_cast<VectorSSAType>(type))
        return vec.getElementType();
    return type;
}

static mlir::LogicalResult verifyMaskedVectorArithmetic(
    mlir::Operation* op, mlir::Type lhs, mlir::Type rhs, mlir::Type result, mlir::Value mask)
{
    if (!hasEnclosingRegion<VecFuncOp>(op))
        return op->emitOpError("must be nested inside a tla.vec.func region");
    if (getComplexComponentType(getArithmeticElementType(lhs)) ||
        getComplexComponentType(getArithmeticElementType(rhs)) ||
        getComplexComponentType(getArithmeticElementType(result))) {
        if (!mlir::isa<AddOp, AddX2Op, SubOp, MulOp, ComplexMulsOp, DivOp>(op))
            return op->emitOpError("complex arithmetic requires add, sub, mul or div");
        if (!hasSimdMode(op->getParentOfType<VecFuncOp>()))
            return op->emitOpError("complex arithmetic requires SIMD mode");
        if (lhs != rhs || lhs != result)
            return op->emitOpError("complex arithmetic requires matching register types");
        if (auto wide = mlir::dyn_cast<VectorSSAx2Type>(lhs))
            return verifyVectorX2Mask(op, mask, wide);
        auto vec = mlir::cast<VectorSSAType>(lhs);
        if (vec.getValidLanes() == mlir::ShapedType::kDynamic)
            return op->emitOpError("complex arithmetic requires static valid lanes");
        return verifyMaskMatchesVector(op, mask, vec);
    }
    if (auto wide = mlir::dyn_cast<VectorSSAx2Type>(lhs)) {
        if (!wide.getElementType().isInteger(64))
            return op->emitOpError("double-VL arithmetic requires 64-bit integer elements");
        if (mlir::isa<VectorSSAType, VectorSSAx2Type>(rhs)) {
            if (rhs != wide || result != wide)
                return op->emitOpError("requires matching double-VL register types");
        } else if (result != wide || !rhs.isSignlessInteger(64)) {
            return op->emitOpError(
                "double-VL scalar arithmetic requires a matching double-VL result and a 64-bit scalar carrier");
        }
        return verifyVectorX2Mask(op, mask, wide);
    }
    if (mlir::isa<VectorSSAx2Type>(rhs) || mlir::isa<VectorSSAx2Type>(result))
        return op->emitOpError("double-VL operands and results require a double-VL lhs");
    return verifyMaskMatchesVector(op, mask, mlir::cast<VectorSSAType>(lhs));
}

#define TLA_VERIFY_MASKED_VECTOR_LHS(OpTy)                                                             \
    mlir::LogicalResult OpTy::verify()                                                                 \
    {                                                                                                  \
        return verifyMaskedVectorArithmetic(                                                           \
            getOperation(), getLhs().getType(), getRhs().getType(), getResult().getType(), getMask()); \
    }

TLA_VERIFY_MASKED_VECTOR_LHS(AddOp)
TLA_VERIFY_MASKED_VECTOR_LHS(SubOp)
TLA_VERIFY_MASKED_VECTOR_LHS(MulOp)
TLA_VERIFY_MASKED_VECTOR_LHS(DivOp)
TLA_VERIFY_MASKED_VECTOR_LHS(MaxOp)
TLA_VERIFY_MASKED_VECTOR_LHS(MinOp)
TLA_VERIFY_MASKED_VECTOR_LHS(AddsOp)
TLA_VERIFY_MASKED_VECTOR_LHS(SubsOp)
TLA_VERIFY_MASKED_VECTOR_LHS(MulsOp)
TLA_VERIFY_MASKED_VECTOR_LHS(DivsOp)
TLA_VERIFY_MASKED_VECTOR_LHS(MaxsOp)
TLA_VERIFY_MASKED_VECTOR_LHS(MinsOp)

#undef TLA_VERIFY_MASKED_VECTOR_LHS

mlir::LogicalResult ComplexMulsOp::verify()
{
    mlir::Type src = getSrc().getType();
    auto component = getComplexComponentType(getArithmeticElementType(src));
    if (!component || getReal().getType() != component || getImag().getType() != component)
        return emitOpError("requires real and imaginary scalars matching the complex vector element type");
    return verifyMaskedVectorArithmetic(getOperation(), src, src, getResult().getType(), getMask());
}

static mlir::LogicalResult verifyReluOp(
    mlir::Operation* op, VectorSSAType source, VectorSSAType result, mlir::Value mask)
{
    auto region = op->getParentOfType<VecFuncOp>();
    if (!region)
        return op->emitOpError("must be nested inside a tla.vec.func region");
    if (auto mode = region->getAttrOfType<mlir::StringAttr>("mode");
        mode && !mode.getValue().equals_insensitive("simd"))
        return op->emitOpError("requires a SIMD tla.vec.func region");

    if (result != source)
        return op->emitOpError("requires the result type to match the source vector type");
    return verifyMaskMatchesVector(op, mask, source);
}

mlir::LogicalResult ReluOp::verify()
{
    VectorSSAType source = getOperand().getType();
    mlir::Type element = source.getElementType();
    if (!element.isF16() && !element.isF32() && !element.isSignlessInteger(32) && !element.isSignlessInteger(64))
        return emitOpError("requires f16, f32, i32, or i64 source elements");
    if (element.isSignlessInteger(64) && source.getValidLanes() != 32)
        return emitOpError("requires a full 32-lane i64 source register");
    return verifyReluOp(getOperation(), source, getResult().getType(), getMask());
}

static mlir::LogicalResult verifyReluWithSlopeOp(
    mlir::Operation* op, VectorSSAType source, mlir::Type slopeElement, VectorSSAType result, mlir::Value mask)
{
    mlir::Type element = source.getElementType();
    if ((!element.isF16() && !element.isF32()) || slopeElement != element)
        return op->emitOpError("requires matching f16 or f32 source and slope element types");
    return verifyReluOp(op, source, result, mask);
}

mlir::LogicalResult PreluOp::verify()
{
    return verifyReluWithSlopeOp(
        getOperation(), getLhs().getType(), getRhs().getType().getElementType(), getResult().getType(), getMask());
}

mlir::LogicalResult LeakyReluOp::verify()
{
    return verifyReluWithSlopeOp(
        getOperation(), getLhs().getType(), getRhs().getType(), getResult().getType(), getMask());
}

mlir::LogicalResult InplaceMulAddOp::verify()
{
    if (!hasEnclosingRegion<VecFuncOp>(getOperation()))
        return emitOpError("requires an enclosing tla.vec.func");
    auto vf = getOperation()->getParentOfType<VecFuncOp>();
    if (vf && !hasSimdMode(vf))
        return emitOpError("requires SIMD mode");
    VectorSSAType type = getDst().getType();
    auto element = type.getElementType();
    if (!element.isF16() && !element.isBF16() && !element.isF32())
        return emitOpError("requires f16, bf16 or f32 elements");
    return verifyMaskMatchesVector(getOperation(), getMask(), type);
}

mlir::LogicalResult ExpSubOp::verify()
{
    if (!hasEnclosingRegion<VecFuncOp>(getOperation()))
        return emitOpError("must be nested inside a tla.vec.func region");
    VectorSSAType lhsType = getLhs().getType();
    VectorSSAType rhsType = getRhs().getType();
    VectorSSAType resultType = getResult().getType();
    MaskSSAType maskType = getMask().getType();
    auto elem = lhsType.getElementType();
    if ((!elem.isF16() && !elem.isF32()) || rhsType.getElementType() != elem)
        return emitOpError("requires matching f16 or f32 input element types");
    int64_t lanes = elem.isF16() ? 128 : 64;
    if (!resultType.getElementType().isF32() || resultType.getValidLanes() != 64)
        return emitOpError("requires a 64-lane f32 result vector");
    if (maskType.getPhysicalLanes() != lanes)
        return emitOpError("requires a ") << lanes << "-lane input-domain mask";
    if (getPart() != 0 && getPart() != 1)
        return emitOpError("part must be 0 or 1");
    return mlir::success();
}

static mlir::LogicalResult verifyFullRegisterResultAndMask(
    mlir::Operation* op, VectorSSAType input, VectorSSAType result, mlir::Value mask, mlir::Type resultElement)
{
    auto vf = op->getParentOfType<VecFuncOp>();
    auto mode = vf ? vf->getAttrOfType<mlir::StringAttr>("mode") : mlir::StringAttr();
    if (!vf || (mode && !mode.getValue().equals_insensitive("simd")))
        return op->emitOpError("must be nested inside a SIMD tla.vec.func region");
    auto physicalLanes = getPhysicalVectorLanes(result);
    if (result.getElementType() != resultElement || mlir::failed(physicalLanes) ||
        result.getValidLanes() != *physicalLanes)
        return op->emitOpError("requires a full result register of element type ") << resultElement;
    return verifyMaskMatchesVector(op, mask, input);
}

mlir::LogicalResult AxpyOp::verify()
{
    auto element = getX().getType().getElementType();
    if ((!element.isF16() && !element.isF32() && !element.isSignlessInteger(64) && !element.isUnsignedInteger(64)) ||
        getY().getType().getElementType() != element)
        return emitOpError("requires matching f16, f32, i64, or ui64 vector elements");
    auto scalar = getAlpha().getType();
    if (scalar != element && !(element.isUnsignedInteger(64) && scalar.isSignlessInteger(64)))
        return emitOpError("requires a scalar carrier matching the vector element type");
    return verifyFullRegisterResultAndMask(getOperation(), getX().getType(), getResult().getType(), getMask(), element);
}

mlir::LogicalResult SubAbsOp::verify()
{
    auto element = getLhs().getType().getElementType();
    if ((!element.isF16() && !element.isF32() && !element.isSignlessInteger(64)) ||
        getRhs().getType().getElementType() != element)
        return emitOpError("requires matching f16, f32, or i64 vector elements");
    return verifyFullRegisterResultAndMask(
        getOperation(), getLhs().getType(), getResult().getType(), getMask(), element);
}

mlir::LogicalResult MulsCastOp::verify()
{
    if (!getSrc().getType().getElementType().isF32())
        return emitOpError("requires an f32 input vector");
    if (getPart() != 0 && getPart() != 1)
        return emitOpError("part must be 0 or 1");
    return verifyFullRegisterResultAndMask(
        getOperation(), getSrc().getType(), getResult().getType(), getMask(), mlir::Float16Type::get(getContext()));
}

static mlir::LogicalResult verifyShiftSourceAndResult(
    mlir::Operation* op, VectorSSAType sourceType, VectorSSAType resultType, mlir::Value mask)
{
    auto sourceElement = mlir::dyn_cast<mlir::IntegerType>(sourceType.getElementType());
    if (!sourceElement || sourceElement.isSigned() ||
        (sourceElement.getWidth() != 8 && sourceElement.getWidth() != 16 && sourceElement.getWidth() != 32 &&
         sourceElement.getWidth() != 64))
        return op->emitOpError("requires an i8/i16/i32/i64 or ui8/ui16/ui32/ui64 source vector");
    if (sourceElement.getWidth() == 64 && sourceType.getValidLanes() != 32)
        return op->emitOpError("64-bit shifts require a full 256-byte register (32 lanes)");
    if (sourceType != resultType)
        return op->emitOpError("requires source and result to have identical VectorSSA types");
    return verifyMaskMatchesVector(op, mask, sourceType);
}

template <typename OpTy>
static mlir::LogicalResult verifyVectorShiftOp(OpTy op)
{
    if (!hasEnclosingRegion<VecFuncOp>(op.getOperation()))
        return op.emitOpError("must be nested inside a tla.vec.func region");
    if (auto wide = mlir::dyn_cast<VectorSSAx2Type>(op.getLhs().getType())) {
        auto amount = op.getRhs().getType();
        if (op.getResult().getType() != wide || !amount.getElementType().isSignlessInteger(32) ||
            amount.getValidLanes() != 64)
            return op.emitOpError("double-VL shifts require a matching result and a full Int32 shift vector");
        return verifyIntegerVectorX2Mask(op.getOperation(), op.getMask(), wide);
    }
    auto source = mlir::dyn_cast<VectorSSAType>(op.getLhs().getType());
    auto result = mlir::dyn_cast<VectorSSAType>(op.getResult().getType());
    if (!source || !result)
        return op.emitOpError("requires source and result to have identical VectorSSA types");
    if (mlir::failed(verifyShiftSourceAndResult(op.getOperation(), source, result, op.getMask())))
        return mlir::failure();

    VectorSSAType shiftType = op.getRhs().getType();
    auto sourceElement = mlir::cast<mlir::IntegerType>(source.getElementType());
    auto shiftElement = mlir::dyn_cast<mlir::IntegerType>(shiftType.getElementType());
    if (!shiftElement || !shiftElement.isSignless() || shiftElement.getWidth() != sourceElement.getWidth())
        return op.emitOpError() << "requires a signed shift vector with the source element width ("
                                << sourceElement.getWidth() << " bits)";
    if (shiftType.getValidLanes() != source.getValidLanes())
        return op.emitOpError("requires source and shift vectors to have the same valid lane count");
    return mlir::success();
}

template <typename OpTy>
static mlir::LogicalResult verifyScalarShiftOp(OpTy op)
{
    if (!hasEnclosingRegion<VecFuncOp>(op.getOperation()))
        return op.emitOpError("must be nested inside a tla.vec.func region");
    if (auto wide = mlir::dyn_cast<VectorSSAx2Type>(op.getLhs().getType())) {
        if (op.getResult().getType() != wide)
            return op.emitOpError("double-VL shifts require a matching result");
        return verifyIntegerVectorX2Mask(op.getOperation(), op.getMask(), wide);
    }
    auto source = mlir::dyn_cast<VectorSSAType>(op.getLhs().getType());
    auto result = mlir::dyn_cast<VectorSSAType>(op.getResult().getType());
    if (!source || !result)
        return op.emitOpError("requires source and result to have identical VectorSSA types");
    if (mlir::failed(verifyShiftSourceAndResult(op.getOperation(), source, result, op.getMask())))
        return mlir::failure();
    if (!op.getRhs().getType().isSignlessInteger(16))
        return op.emitOpError("requires an i16 scalar shift amount");
    return mlir::success();
}

mlir::LogicalResult ShiftLeftOp::verify()
{
    return verifyVectorShiftOp(*this);
}

mlir::LogicalResult ShiftRightOp::verify()
{
    return verifyVectorShiftOp(*this);
}

mlir::LogicalResult ShiftLeftsOp::verify()
{
    return verifyScalarShiftOp(*this);
}

mlir::LogicalResult ShiftRightsOp::verify()
{
    return verifyScalarShiftOp(*this);
}

#define TLA_VERIFY_MASKED_VECTOR_OPERAND(OpTy)                                             \
    mlir::LogicalResult OpTy::verify()                                                     \
    {                                                                                      \
        if (!hasEnclosingRegion<VecFuncOp>(getOperation()))                                \
            return emitOpError("must be nested inside a tla.vec.func region");             \
        return verifyMaskMatchesVector(getOperation(), getMask(), getOperand().getType()); \
    }

TLA_VERIFY_MASKED_VECTOR_OPERAND(ExpOp)
TLA_VERIFY_MASKED_VECTOR_OPERAND(LogOp)
TLA_VERIFY_MASKED_VECTOR_OPERAND(SqrtOp)
TLA_VERIFY_MASKED_VECTOR_OPERAND(NegOp)

#undef TLA_VERIFY_MASKED_VECTOR_OPERAND

mlir::LogicalResult AbsOp::verify()
{
    auto vf = getOperation()->getParentOfType<VecFuncOp>();
    if (!vf)
        return emitOpError("must be nested inside a tla.vec.func region");
    auto source = getOperand().getType();
    auto component = getComplexComponentType(getArithmeticElementType(source));
    auto wide = mlir::dyn_cast<VectorSSAx2Type>(source);
    if (!component) {
        if (wide)
            return emitOpError("double-VL magnitude requires a complex operand");
        return verifyMaskMatchesVector(getOperation(), getMask(), mlir::cast<VectorSSAType>(source));
    }
    if (!hasSimdMode(vf))
        return emitOpError("complex magnitude requires SIMD mode");
    int64_t lanes =
        wide ? 512 / elementStorageBytes(wide.getElementType()) : mlir::cast<VectorSSAType>(source).getValidLanes();
    if (lanes == mlir::ShapedType::kDynamic || getResult().getType().getElementType() != component ||
        getResult().getType().getValidLanes() != lanes)
        return emitOpError("complex magnitude requires a component vector with matching static valid lanes");
    if (wide)
        return verifyVectorX2Mask(getOperation(), getMask(), wide);
    return verifyMaskMatchesVector(getOperation(), getMask(), mlir::cast<VectorSSAType>(source));
}

template <typename OpTy>
static mlir::LogicalResult verifyVectorBasedLog(OpTy op)
{
    auto region = op->template getParentOfType<VecFuncOp>();
    auto mode = region ? region->template getAttrOfType<mlir::StringAttr>("mode") : mlir::StringAttr{};
    if (!region || (mode && mode.getValue().equals_insensitive("simt")))
        return op.emitOpError("must be nested inside a SIMD tla.vec.func");
    auto type = mlir::cast<VectorSSAType>(op.getOperand().getType()).getElementType();
    if (!type.isF16() && !type.isF32())
        return op.emitOpError("requires f16 or f32 elements");
    if (op.getOperand().getType() != op.getResult().getType())
        return op.emitOpError("requires matching operand and result types");
    return verifyMaskMatchesVector(op.getOperation(), op.getMask(), op.getOperand().getType());
}

mlir::LogicalResult Log2Op::verify()
{
    return verifyVectorBasedLog(*this);
}

mlir::LogicalResult Log10Op::verify()
{
    return verifyVectorBasedLog(*this);
}

static int64_t getIntlvWidth(::StoreDist dist)
{
    switch (dist) {
        case ::StoreDist::intlv_b8:
            return 1;
        case ::StoreDist::intlv_b16:
            return 2;
        case ::StoreDist::intlv_b32:
            return 4;
        default:
            return 0;
    }
}

static bool isFirstElementStore(::StoreDist dist)
{
    return dist == ::StoreDist::first_element_b8 || dist == ::StoreDist::first_element_b16 ||
           dist == ::StoreDist::first_element_b32;
}

static mlir::LogicalResult verifyAddrMode(mlir::Operation* op, mlir::Value window)
{
    auto mode = op->getAttrOfType<AddrModeAttr>("addr_mode");
    if (!mode || mode.getAddrMode() == ::AddrMode::normal)
        return mlir::success();
    auto vf = op->getParentOfType<VecFuncOp>();
    if ((!vf && !isInLoweredFunc(op)) || (vf && !hasSimdMode(vf)))
        return op->emitOpError("addr_mode=areg requires a SIMD vector function");
    auto type = mlir::dyn_cast<TlaTensorType>(window.getType());
    if (!type)
        return op->emitOpError("window must be !tla.tensor");
    auto tag = type.getLayout().getLayoutTag();
    if (!isLinearLayout(tag))
        return op->emitOpError("addr_mode=areg requires a linear UB layout, got ") << stringifyLayoutTag(tag);
    if (op->hasAttr("block_stride") || op->hasAttr("repeat_stride"))
        return op->emitOpError("addr_mode=areg does not support block transfers");
    if (auto store = mlir::dyn_cast<StoreOp>(op); store && store.getBlockStride())
        return op->emitOpError("addr_mode=areg does not support block transfers");
    if (auto store = mlir::dyn_cast<StoreUnalignUpdateOp>(op);
        store && (store.getCompressed() || mlir::isa<MaskSSAType>(store.getSource().getType())))
        return op->emitOpError("addr_mode=areg does not support compressed or unaligned mask stores");
    return mlir::success();
}

mlir::LogicalResult StoreOp::verify()
{
    if (failed(verifyAddrMode(getOperation(), getDest())))
        return mlir::failure();
    if (!hasEnclosingRegion<VecFuncOp>(getOperation()))
        return emitOpError("must be nested inside a tla.vec.func region");
    auto destType = mlir::dyn_cast<TlaTensorType>(getDest().getType());
    if (!destType)
        return emitOpError("dest must be !tla.tensor");
    if (destType.getPtr().getAddrspace() != AddressSpace::ub)
        return emitOpError("dest !tla.tensor must be in ub address space");

    if (auto wide = mlir::dyn_cast<VectorSSAx2Type>(getSource().getType())) {
        if (!wide.getElementType().isInteger(64) || !getUnalignedUbAccess() || getMask() || getSource2() ||
            getBlockStride() || (getStoreDist() && getStoreDist()->getStoreDist() != ::StoreDist::norm))
            return emitOpError("double-VL unaligned store requires DIST_NORM and one 64-bit integer register pair");
        if (destType.getPtr().getPointee() != wide.getElementType())
            return emitOpError("requires matching UB destination and register element types");
        llvm::SmallVector<int64_t> stride;
        if (failed(getIndexTreeLeavesForVerify(getOperation(), destType.getLayout().getStride(), stride, "stride")))
            return mlir::failure();
        if (stride.size() != 1 || stride.front() != 1)
            return emitOpError("requires a rank-1 UB tile with unit stride");
        return mlir::success();
    }

    if (mlir::isa<MaskSSAType>(getSource().getType())) {
        if (getMask())
            return emitOpError("predicate mask is not supported when storing !tla.mask");
        if (getSource2() || getBlockStride() ||
            (getStoreDist() && getStoreDist()->getStoreDist() != ::StoreDist::mask_pack))
            return emitOpError("MaskSSA store only supports the mask_pack distribution");
        if (getUnalignedUbAccess())
            return emitOpError("unaligned_ub_access is not supported when storing !tla.mask");
        // AscendC StoreAlign<__ubuf__ T*, MaskReg>: SupportBytes<T,1,2,4,8>;
        // Bool (i1) is b8 storage (elementStorageBytes → 1).
        int64_t destElemBytes = elementStorageBytes(destType.getPtr().getPointee());
        if (destElemBytes != 1 && destElemBytes != 2 && destElemBytes != 4 && destElemBytes != 8)
            return emitOpError(
                "dest !tla.tensor element type must be a b8/b16/b32/b64 scalar "
                "for MaskSSA store");
        return mlir::success();
    }

    auto vectorSource = mlir::dyn_cast<VectorSSAType>(getSource().getType());
    if (!vectorSource)
        return emitOpError("source must be !tla.vector or !tla.mask");

    if ((vectorSource.getElementType().isInteger(64) || vectorSource.getElementType().isF64()) &&
        vectorSource.getValidLanes() != 32)
        return emitOpError("64-bit register store requires a full 256-byte vector register (32 lanes)");

    bool isUnaligned = getUnalignedUbAccess().value_or(false);
    if (isUnaligned && getBlockStride())
        return emitOpError("unaligned_ub_access and block_stride are mutually exclusive");
    if (isUnaligned && getMask())
        return emitOpError("unaligned_ub_access uses the destination extent and does not accept a predicate mask");

    auto destElementType = destType.getPtr().getPointee();
    auto sourceElementType = vectorSource.getElementType();
    if (elementStorageBytes(sourceElementType) == 8 || elementStorageBytes(destElementType) == 8) {
        if (sourceElementType != destElementType)
            return emitOpError("64-bit register store requires matching source and destination element types");
        if (getBlockStride())
            return emitOpError("64-bit register store does not support block_stride");
    }
    if (auto storeDist = getStoreDist()) {
        ::StoreDist dist = storeDist->getStoreDist();
        bool isNormal = dist == ::StoreDist::norm;
        bool isFirstElement = isFirstElementStore(dist);
        int64_t intlvWidth = getIntlvWidth(dist);
        bool isIntlv = intlvWidth != 0;
        if (dist == ::StoreDist::mask_pack)
            return emitOpError("mask_pack requires a MaskSSA source");
        if (getExplicitNormStoreBytes(dist) &&
            !getPackedStorePredicateGeometry(dist, sourceElementType, destElementType))
            return emitOpError("explicit NORM store requires matching element types that support the store width");
        // AscendC packed StoreAlign requires T == ActualT.
        bool isPack = dist == ::StoreDist::pack_b16 || dist == ::StoreDist::pack_b32 || dist == ::StoreDist::pack_b64 ||
                      dist == ::StoreDist::pack4_b32;
        if (!isNormal && isUnaligned)
            return emitOpError("non-normal store_dist is incompatible with unaligned_ub_access");
        if (!isNormal && getBlockStride())
            return emitOpError("non-normal store_dist is incompatible with block_stride");
        if (isFirstElement && getMask())
            return emitOpError("predicate mask is not supported with first_element store_dist");
        if (isIntlv && getMask())
            return emitOpError("predicate mask is not supported with intlv store_dist");

        mlir::Value source2 = getSource2();
        if (isIntlv) {
            if (!source2)
                return emitOpError("intlv store_dist requires a second !tla.vector source");
            auto second = mlir::dyn_cast<VectorSSAType>(source2.getType());
            if (!second || second != vectorSource)
                return emitOpError("intlv store_dist requires matching !tla.vector source types");
            if (vectorSource.getElementType() != destElementType)
                return emitOpError("intlv store source and destination element types must match");
            // Bool (i1) is b8 storage — use elementStorageBytes, not getByteSize
            // (which is 0 for i1 and would divide-by-zero).
            int64_t elemBytes = elementStorageBytes(vectorSource.getElementType());
            if (elemBytes <= 0 || 256 % elemBytes != 0)
                return emitOpError("intlv store_dist requires a supported element width");
            int64_t expectedLanes = 256 / elemBytes;
            if (vectorSource.getValidLanes() != expectedLanes)
                return emitOpError("intlv store_dist requires two identical full VL vectors");
            if (elemBytes != intlvWidth && !(intlvWidth == 1 && sourceElementType.isUnsignedInteger(16)) &&
                !(intlvWidth == 2 && sourceElementType.isUnsignedInteger(32)) && !(intlvWidth == 4 && elemBytes == 8))
                return emitOpError() << stringifyStoreDist(dist) << " requires a " << intlvWidth
                                     << "-byte element type";
        } else if (source2) {
            return emitOpError("second source is only valid with intlv_b8/intlv_b16/intlv_b32 store_dist");
        }

        if (isPack && vectorSource.getElementType() != destElementType &&
            elementStorageBytes(vectorSource.getElementType()) == elementStorageBytes(destElementType))
            return emitOpError() << stringifyStoreDist(dist)
                                 << " requires matching source and destination element types";

        // Pack / first_element / intlv always need a supported source→dest
        // pairing, including when an explicit mask is present.
        if ((isPack || isFirstElement) &&
            !getPackedStorePredicateGeometry(dist, vectorSource.getElementType(), destElementType)) {
            return emitOpError() << "unsupported " << stringifyStoreDist(dist)
                                 << " source/destination element widths: source "
                                 << getBitSizeOfFixedWidthScalarType(vectorSource.getElementType())
                                 << " bits, destination " << getBitSizeOfFixedWidthScalarType(destElementType)
                                 << " bits; supported layouts are pack_b16 16->16 or 8->8, "
                                    "pack_b32 32->32 or 16->16, pack_b64 64->64, "
                                    "pack4_b32 matching 8/16/32-bit types, first_element_b8 8->8, "
                                    "first_element_b16 16->16, and first_element_b32 32->32";
        }
        // NORM / same-width pack / first_element: only Bool mismatches are
        // rejected here so historical same-width signedness differences
        // (e.g. ui32→i32, i16→u16 histograms) keep working. Frontend matches.
        if (sourceElementType != destElementType &&
            (isBoolElementType(sourceElementType) || isBoolElementType(destElementType)))
            return emitOpError("store source and destination element types must match");
    } else {
        if (getSource2())
            return emitOpError("second source is only valid with intlv_b8/intlv_b16/intlv_b32 store_dist");
        if (vectorSource.getElementType() != destElementType &&
            (isBoolElementType(vectorSource.getElementType()) || isBoolElementType(destElementType))) {
            return emitOpError("store source and destination element types must match");
        }
    }
    return verifyMaskMatchesVector(getOperation(), getMask(), vectorSource);
}

static mlir::LogicalResult verifyVectorX2Tile(mlir::Operation* op, mlir::Value tile, VectorSSAx2Type type)
{
    auto tensor = mlir::cast<TlaTensorType>(tile.getType());
    if (tensor.getPtr().getAddrspace() != AddressSpace::ub)
        return op->emitOpError("requires a UB tile");
    auto component = getComplexComponentType(type.getElementType());
    auto storage = component ? component : type.getElementType();
    if (tensor.getPtr().getPointee() != storage)
        return op->emitOpError("requires matching tile and vector_x2 element types");
    auto layout = tensor.getLayout();
    llvm::SmallVector<int64_t> origin;
    llvm::SmallVector<int64_t> stride;
    if (mlir::failed(getIndexTreeLeavesForVerify(op, layout.getOrigin(), origin, "origin shape")) ||
        mlir::failed(getIndexTreeLeavesForVerify(op, layout.getStride(), stride, "stride")))
        return mlir::failure();
    int64_t storageElements = 512 / elementStorageBytes(storage);
    if (origin.size() != 1 || origin.front() != storageElements || stride.size() != 1 || stride.front() != 1)
        return op->emitOpError() << "requires a static " << storageElements << "-element UB tile with unit stride";
    return mlir::success();
}

mlir::LogicalResult LoadX2Op::verify()
{
    if (failed(verifyAddrMode(getOperation(), getSource())))
        return mlir::failure();
    auto element = getResult().getType().getElementType();
    if (getUnaligned() && !getComplexComponentType(element))
        return emitOpError("the unaligned form requires a complex register pair");
    return verifyVectorX2Tile(getOperation(), getSource(), getResult().getType());
}

mlir::LogicalResult AddX2Op::verify()
{
    if (getLhs().getType() != getRhs().getType() || getLhs().getType() != getResult().getType())
        return emitOpError("requires identical vector_x2 operand and result types");
    return verifyVectorX2Mask(getOperation(), getMask(), getResult().getType());
}

static mlir::LogicalResult verifyUnalignedComplexStoreMask(mlir::Operation* op, mlir::Value mask)
{
    auto createMask = mask.getDefiningOp<CreateMaskOp>();
    if (!createMask || !createMask.getPattern().equals_insensitive("ALL"))
        return op->emitOpError("an unaligned complex store requires an all-true mask");
    return mlir::success();
}

mlir::LogicalResult StoreX2Op::verify()
{
    if (failed(verifyAddrMode(getOperation(), getDest())))
        return mlir::failure();
    auto type = getSource().getType();
    if (getUnaligned() && !getComplexComponentType(type.getElementType()))
        return emitOpError("the unaligned form requires a complex register pair");
    if (getUnaligned() && failed(verifyUnalignedComplexStoreMask(getOperation(), getMask())))
        return mlir::failure();
    if (getPacked() && !type.getElementType().isInteger(64))
        return emitOpError("double-VL DIST_PACK_B64 requires 64-bit integer elements");
    if (mlir::failed(verifyVectorX2Tile(getOperation(), getDest(), type)))
        return mlir::failure();
    return verifyVectorX2Mask(getOperation(), getMask(), type);
}

static mlir::LogicalResult verifyMaskProducerType(mlir::Operation* op, MaskSSAType maskType, mlir::Type elementType)
{
    constexpr int64_t kVectorRegisterBytes = 256;
    // Bool (i1) uses elementStorageBytes → 1B/lane (AscendC CreateMask<bool>/pset_b8).
    int64_t elementBytes = elementStorageBytes(elementType);
    if (elementBytes <= 0 || kVectorRegisterBytes % elementBytes != 0)
        return op->emitOpError() << "unsupported predicate dtype " << elementType;
    int64_t oneVlLanes = kVectorRegisterBytes / elementBytes;
    // Register pair integer and complex masks may use 2×VL logical lanes. Accept either
    // width so create_mask/update_mask can select via result type.
    int64_t lanes = maskType.getPhysicalLanes();
    bool allowNumTwo = (elementBytes == 8 && mlir::isa<mlir::IntegerType>(elementType)) ||
                       static_cast<bool>(getComplexComponentType(elementType));
    if (lanes == oneVlLanes || (allowNumTwo && lanes == oneVlLanes * 2))
        return mlir::success();
    if (allowNumTwo)
        return op->emitOpError() << "result mask has " << lanes << " predicate lanes, expected " << oneVlLanes << " or "
                                 << (oneVlLanes * 2) << " for dtype " << elementType;
    return op->emitOpError() << "result mask has " << lanes << " predicate lanes, expected " << oneVlLanes
                             << " for dtype " << elementType;
}

mlir::LogicalResult CreateMaskOp::verify()
{
    if (!hasEnclosingRegion<VecFuncOp>(getOperation()))
        return emitOpError("must be nested inside a tla.vec.func region");
    return verifyMaskProducerType(getOperation(), getResult().getType(), getDtype());
}

mlir::LogicalResult UpdateMaskOp::verify()
{
    if (!hasEnclosingRegion<VecFuncOp>(getOperation()))
        return emitOpError("must be nested inside a tla.vec.func region");
    return verifyMaskProducerType(getOperation(), getMask().getType(), getDtype());
}

mlir::LogicalResult GenerateMaskOp::verify()
{
    if (!hasEnclosingRegion<VecFuncOp>(getOperation()))
        return emitOpError("must be nested inside a tla.vec.func region");
    if (auto region = getOperation()->getParentOfType<VecFuncOp>())
        if (auto mode = region->getAttrOfType<mlir::StringAttr>("mode"))
            if (!mode.getValue().equals_insensitive("simd"))
                return emitOpError("is only supported in tla.vec.func(mode='simd')");

    auto srcType = mlir::dyn_cast<VectorSSAType>(getSrc().getType());
    if (!srcType)
        return emitOpError("src must be !tla.vector");
    // Only the element bit width matters: the register is a bit array, offset
    // selects a block of 256/sizeof(T) bits, and each bit of that block becomes
    // one predicate lane. Any 16- or 32-bit integer or float element qualifies.
    mlir::Type elementType = srcType.getElementType();
    if (!elementType.isIntOrFloat())
        return emitOpError() << "unsupported source element type " << elementType
                             << "; generate_mask only supports 16- and 32-bit elements";
    int64_t elementBits = elementType.getIntOrFloatBitWidth();
    if (elementBits != 16 && elementBits != 32)
        return emitOpError() << "unsupported source element type " << elementType
                             << "; generate_mask only supports 16- and 32-bit elements";

    if (failed(verifyMaskProducerType(getOperation(), getResult().getType(), elementType)))
        return mlir::failure();

    int64_t maxOffset = elementBits == 16 ? 15 : 31;
    int64_t offset = getOffset();
    if (offset < 0 || offset > maxOffset)
        return emitOpError() << "offset must be in 0.." << maxOffset << " for a b" << elementBits << " source, got "
                             << offset;
    return mlir::success();
}

static mlir::LogicalResult verifyMaskSelectTypes(
    mlir::Operation* op, mlir::Type mask, mlir::Type x, mlir::Type y, mlir::Type result)
{
    auto maskType = mlir::dyn_cast<MaskSSAType>(mask);
    auto xType = mlir::dyn_cast<MaskSSAType>(x);
    auto yType = mlir::dyn_cast<MaskSSAType>(y);
    auto resultType = mlir::dyn_cast<MaskSSAType>(result);
    if (!maskType || !xType || !yType || !resultType)
        return op->emitOpError("requires mask, x, y, and result to all be MaskSSA");
    if (maskType != xType || yType != xType || resultType != xType)
        return op->emitOpError("requires mask, x, y, and result to have the same MaskSSA type");
    return mlir::success();
}

mlir::LogicalResult MulInplaceAddOp::verify()
{
    if (!hasEnclosingRegion<VecFuncOp>(getOperation()))
        return emitOpError("must be nested inside a tla.vec.func region");
    auto vf = getOperation()->getParentOfType<VecFuncOp>();
    if (vf && !hasSimdMode(vf))
        return emitOpError("is only supported in tla.vec.func(mode='simd')");
    auto type = getAccumulator().getType();
    if (getLhs().getType() != type || getRhs().getType() != type || getResult().getType() != type)
        return emitOpError("requires all inputs and result to have the same type and valid lane count");
    if (auto wide = mlir::dyn_cast<VectorSSAx2Type>(type))
        return verifyIntegerVectorX2Mask(getOperation(), getMask(), wide);
    auto single = mlir::cast<VectorSSAType>(type);
    mlir::Type element = single.getElementType();
    auto integer = mlir::dyn_cast<mlir::IntegerType>(element);
    if (!element.isF16() && !element.isBF16() && !element.isF32() &&
        !(integer && !integer.isSigned() &&
          (integer.getWidth() == 16 || integer.getWidth() == 32 || integer.getWidth() == 64)))
        return emitOpError("unsupported element type ")
               << element << "; supported element types are bf16, f16, f32, i16, i32, i64, ui16, ui32, ui64";
    return verifyMaskMatchesVector(getOperation(), getMask(), single);
}

mlir::LogicalResult WhereOp::verify()
{
    if (!hasEnclosingRegion<VecFuncOp>(getOperation()))
        return emitOpError("must be nested inside a tla.vec.func region");

    if (auto wide = mlir::dyn_cast<VectorSSAx2Type>(getX().getType())) {
        if (getY().getType() != wide || getResult().getType() != wide)
            return emitOpError("double-VL select requires matching input and result types");
        return verifyIntegerVectorX2Mask(getOperation(), getMask(), wide);
    }

    bool xIsVector = mlir::isa<VectorSSAType>(getX().getType());
    bool yIsVector = mlir::isa<VectorSSAType>(getY().getType());
    bool resultIsVector = mlir::isa<VectorSSAType>(getResult().getType());
    if (xIsVector != yIsVector || xIsVector != resultIsVector)
        return emitOpError("requires x, y, and result to all be VectorSSA or all be MaskSSA");

    if (xIsVector) {
        auto xVec = mlir::cast<VectorSSAType>(getX().getType());
        auto yVec = mlir::dyn_cast<VectorSSAType>(getY().getType());
        auto resultVec = mlir::dyn_cast<VectorSSAType>(getResult().getType());
        if (!isSupportedSelectElementType(xVec.getElementType()))
            return emitOpError() << "unsupported select element type " << xVec.getElementType();
        if (!yVec || !resultVec || yVec.getElementType() != xVec.getElementType() ||
            resultVec.getElementType() != xVec.getElementType())
            return emitOpError("requires x, y, and result to have the same VectorSSA element type");
        return verifyMaskMatchesVector(getOperation(), getMask(), xVec);
    }

    return verifyMaskSelectTypes(
        getOperation(), getMask().getType(), getX().getType(), getY().getType(), getResult().getType());
}

void GatherOp::getEffects(llvm::SmallVectorImpl<mlir::MemoryEffects::EffectInstance>& effects)
{
    if (mlir::isa<TlaTensorType>(getX().getType()))
        effects.emplace_back(
            mlir::MemoryEffects::Read::get(), &getOperation()->getOpOperand(0),
            mlir::SideEffects::DefaultResource::get());
}

mlir::Speculation::Speculatability GatherOp::getSpeculatability()
{
    return mlir::isa<TlaTensorType>(getX().getType()) ? mlir::Speculation::NotSpeculatable :
                                                        mlir::Speculation::Speculatable;
}

static std::optional<int64_t> getTensorBlockResidue(mlir::Value tensor, mlir::Value relativeTo = {});

static mlir::LogicalResult verifyBlockGather(GatherOp op)
{
    auto vf = op->getParentOfType<VecFuncOp>();
    if (!vf || !hasSimdMode(vf))
        return op.emitOpError("block gather requires a SIMD tla.vec.func region");
    auto src = mlir::dyn_cast<TlaTensorType>(op.getX().getType());
    if (!src || src.getPtr().getAddrspace() != ::AddressSpace::ub)
        return op.emitOpError("block gather requires a UB tensor source");
    if (mlir::failed(requireMatrixTiles(op.getOperation())))
        return mlir::failure();
    auto tag = src.getLayout().getLayoutTag();
    if (!isLinearLayout(tag) && tag != LayoutTag::zN && tag != LayoutTag::zNUnAlign)
        return op.emitOpError("block gather does not support source layout ") << stringifyLayoutTag(tag);
    auto elem = src.getPtr().getPointee();
    auto integer = mlir::dyn_cast<mlir::IntegerType>(elem);
    bool supportedInt = integer && !integer.isSigned() &&
                        (elem.isInteger(8) || elem.isInteger(16) || elem.isInteger(32) || elem.isInteger(64));
    if (!supportedInt && !elem.isF16() && !elem.isBF16() && !elem.isF32())
        return op.emitOpError("unsupported block gather element type: ") << elem;
    if (auto address = getTensorBlockResidue(op.getX()); address && *address != 0)
        return op.emitOpError("block gather requires a 32-byte aligned UB address");
    auto result = mlir::cast<VectorSSAType>(op.getResult().getType());
    auto lanes = getPhysicalVectorLanes(result);
    if (result.getElementType() != elem || failed(lanes) || result.getValidLanes() != *lanes)
        return op.emitOpError("block gather requires a full 256-byte result of the source element type");
    auto index = mlir::cast<VectorSSAType>(op.getY().getType());
    if (!index.getElementType().isUnsignedInteger(32) || index.getValidLanes() < 8)
        return op.emitOpError("block gather requires at least 8 valid u32 byte offsets");
    return verifyMaskMatchesVector(op.getOperation(), op.getMask(), index);
}

mlir::LogicalResult GatherOp::verify()
{
    if (!hasEnclosingRegion<VecFuncOp>(getOperation()))
        return emitOpError("must be nested inside a tla.vec.func region");

    if (auto result = mlir::dyn_cast<VectorSSAx2Type>(getResult().getType())) {
        if (getBlock().value_or(false))
            return emitOpError("block gather requires a single-VL result");
        auto source = mlir::dyn_cast<TlaTensorType>(getX().getType());
        if (!source || source.getPtr().getAddrspace() != AddressSpace::ub ||
            source.getPtr().getPointee() != result.getElementType())
            return emitOpError("vector_x2 gather requires a UB tensor with matching element type");
        llvm::SmallVector<int64_t> stride;
        if (failed(getIndexTreeLeavesForVerify(getOperation(), source.getLayout().getStride(), stride, "stride")))
            return mlir::failure();
        if (stride.size() != 1 || stride.front() != 1)
            return emitOpError("vector_x2 gather requires a rank-1 UB tensor with unit stride");
        if (auto index = mlir::dyn_cast<VectorSSAx2Type>(getY().getType())) {
            if (!index.getElementType().isUnsignedInteger(64))
                return emitOpError("vector_x2 gather requires ui64 double-VL indices");
        } else {
            auto single = mlir::cast<VectorSSAType>(getY().getType());
            if (!single.getElementType().isUnsignedInteger(32) || single.getValidLanes() != 64)
                return emitOpError("vector_x2 gather requires a full ui32 single-VL index register");
        }
        return verifyIntegerVectorX2Mask(getOperation(), getMask(), result);
    }

    auto indexType = mlir::dyn_cast<VectorSSAType>(getY().getType());
    if (!indexType)
        return emitOpError("gather indices must be !tla.vector");
    auto resultTy = mlir::dyn_cast<VectorSSAType>(getResult().getType());
    if (!resultTy)
        return emitOpError("gather result must be !tla.vector");

    if (getBlock().value_or(false))
        return verifyBlockGather(*this);

    // Reg→Reg: x is VectorSSA; lowers via bc vselr. No mask.
    if (auto srcTy = mlir::dyn_cast<VectorSSAType>(getX().getType())) {
        if (getMask())
            return emitOpError("Reg→Reg gather does not support mask");
        if (resultTy != srcTy)
            return emitOpError("result type must match src vector type");

        mlir::Type srcElem = srcTy.getElementType();
        if (isBoolElementType(srcElem) || isBoolElementType(resultTy.getElementType()))
            return emitOpError("Bool VectorSSA is move-only (load/store); gather is not supported");
        unsigned srcBytes = 0;
        if (auto intTy = mlir::dyn_cast<mlir::IntegerType>(srcElem)) {
            if (intTy.getWidth() != 8 && intTy.getWidth() != 16 && intTy.getWidth() != 32)
                return emitOpError("src element width must be 8/16/32 bits");
            srcBytes = intTy.getWidth() / 8;
        } else if (srcElem.isF16() || srcElem.isBF16()) {
            srcBytes = 2;
        } else if (srcElem.isF32()) {
            srcBytes = 4;
        } else {
            return emitOpError("unsupported src element type for Reg→Reg gather");
        }

        auto indexElem = mlir::dyn_cast<mlir::IntegerType>(indexType.getElementType());
        if (!indexElem || indexElem.getWidth() != srcBytes * 8)
            return emitOpError(
                "Reg→Reg gather index must be an integer with the same bit-width as "
                "src element (i8/u8, i16/u16, or i32/u32)");

        if (srcTy.getValidLanes() != mlir::ShapedType::kDynamic &&
            indexType.getValidLanes() != mlir::ShapedType::kDynamic &&
            indexType.getValidLanes() < srcTy.getValidLanes())
            return emitOpError() << "index has " << indexType.getValidLanes() << " lanes but src has "
                                 << srcTy.getValidLanes() << "; the index may be wider but not narrower";

        return mlir::success();
    }

    // UB→Reg indexed load with optional mask.
    if (!mlir::isa<TlaTensorType>(getX().getType()))
        return emitOpError("gather source must be a UB tensor or !tla.vector");

    if (isBoolElementType(resultTy.getElementType()) ||
        isBoolElementType(mlir::cast<TlaTensorType>(getX().getType()).getPtr().getPointee()))
        return emitOpError("Bool VectorSSA is move-only (load/store); gather is not supported");

    auto indexElementType = indexType.getElementType();
    if (indexElementType.isUnsignedInteger(16)) {
        auto lanes = getPhysicalVectorLanes(indexType);
        if (mlir::failed(lanes))
            return emitOpError("cannot determine the register width for u16 indices");
        if (indexType.getValidLanes() != *lanes)
            return emitOpError() << "u16-offset gather needs exactly " << *lanes << " valid index lanes, got "
                                 << indexType.getValidLanes();
        auto sourceElement = mlir::cast<TlaTensorType>(getX().getType()).getPtr().getPointee();
        if ((!sourceElement.isUnsignedInteger(8) && !sourceElement.isUnsignedInteger(16)) ||
            !resultTy.getElementType().isUnsignedInteger(16) || resultTy.getValidLanes() != *lanes)
            return emitOpError() << "u16 gather requires a u8 or u16 source and a " << *lanes << "-lane u16 result";
        return verifyMaskMatchesVector(getOperation(), getMask(), resultTy);
    }
    auto integerType = mlir::dyn_cast<mlir::IntegerType>(indexElementType);
    if (!integerType || !integerType.isSignless() || integerType.getWidth() != 32)
        return emitOpError() << "gather indices must be i32, got " << indexElementType;
    return verifyMaskMatchesVector(getOperation(), getMask(), resultTy);
}

mlir::LogicalResult ScatterOp::verify()
{
    if (!hasEnclosingRegion<VecFuncOp>(getOperation()))
        return emitOpError("must be nested inside a tla.vec.func region");
    if (auto vf = getOperation()->getParentOfType<VecFuncOp>()) {
        if (auto mode = vf->getAttrOfType<mlir::StringAttr>("mode");
            mode && !mode.getValue().equals_insensitive("simd"))
            return emitOpError("requires a SIMD tla.vec.func region");
    }

    auto dstType = getDst().getType();
    if (dstType.getPtr().getAddrspace() != ::AddressSpace::ub)
        return emitOpError("destination must reside in UB");
    if (auto source = mlir::dyn_cast<VectorSSAx2Type>(getSrc().getType())) {
        if (dstType.getPtr().getPointee() != source.getElementType())
            return emitOpError("source and destination element types must match");
        llvm::SmallVector<int64_t> stride;
        if (failed(getIndexTreeLeavesForVerify(getOperation(), dstType.getLayout().getStride(), stride, "stride")))
            return mlir::failure();
        if (stride.size() != 1 || stride.front() != 1)
            return emitOpError("vector_x2 scatter requires a rank-1 UB tensor with unit stride");
        if (auto index = mlir::dyn_cast<VectorSSAx2Type>(getIndices().getType())) {
            if (!index.getElementType().isUnsignedInteger(64))
                return emitOpError("vector_x2 scatter requires ui64 double-VL indices");
        } else {
            auto single = mlir::cast<VectorSSAType>(getIndices().getType());
            if (!single.getElementType().isUnsignedInteger(32) || single.getValidLanes() != 64)
                return emitOpError("vector_x2 scatter requires a full ui32 single-VL index register");
        }
        return verifyIntegerVectorX2Mask(getOperation(), getMask(), source);
    }
    auto srcType = mlir::cast<VectorSSAType>(getSrc().getType());
    mlir::Type element = srcType.getElementType();
    if (dstType.getPtr().getPointee() != element)
        return emitOpError("source and destination element types must match");
    if (isBoolElementType(element) || isBoolElementType(dstType.getPtr().getPointee()))
        return emitOpError("Bool VectorSSA is move-only (load/store); scatter is not supported");
    unsigned bits = 0;
    if (auto integer = mlir::dyn_cast<mlir::IntegerType>(element)) {
        bits = integer.getWidth();
        if (bits != 8 && bits != 16 && bits != 32 && bits != 64)
            return emitOpError("unsupported data element type: ") << element;
    } else if (element.isF16() || element.isBF16()) {
        bits = 16;
    } else if (element.isF32()) {
        bits = 32;
    } else {
        return emitOpError("unsupported data element type: ") << element;
    }
    if (auto wideIndex = mlir::dyn_cast<VectorSSAx2Type>(getIndices().getType())) {
        if (bits != 64 || !wideIndex.getElementType().isUnsignedInteger(64))
            return emitOpError("double-VL indices must have dtype ui64 and require i64 or ui64 data");
    } else {
        auto indexType = mlir::cast<VectorSSAType>(getIndices().getType());
        auto indexElement = mlir::dyn_cast<mlir::IntegerType>(indexType.getElementType());
        unsigned indexBits = bits <= 16 ? 16 : 32;
        if (!indexElement || !indexElement.isUnsigned() ||
            (indexElement.getWidth() != indexBits && !(bits == 64 && indexElement.getWidth() == 64)))
            return emitOpError("indices must be unsigned u16 for b8/b16, u32 for b32, or u32/u64 for b64 data");
        int64_t sourceLanes = srcType.getValidLanes();
        int64_t indexLanes = indexType.getValidLanes();
        if (sourceLanes != mlir::ShapedType::kDynamic && indexLanes != mlir::ShapedType::kDynamic) {
            int64_t required = bits == 8 ? (sourceLanes + 1) / 2 : sourceLanes;
            if (indexLanes < required)
                return emitOpError("indices have fewer valid lanes than the source requires");
        }
    }
    if (getMask()) {
        int64_t expected = 2048 / std::max(bits, 16u);
        if (getMask().getType().getPhysicalLanes() != expected)
            return emitOpError("mask has incorrect predicate lane count; expected ") << expected;
    }
    return mlir::success();
}

namespace {
struct SqueezeStateResource : mlir::SideEffects::Resource::Base<SqueezeStateResource> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SqueezeStateResource)
    llvm::StringRef getName() final
    {
        return "tla.squeeze_state";
    }
};
} // namespace

void SqueezeOp::getEffects(llvm::SmallVectorImpl<mlir::MemoryEffects::EffectInstance>& effects)
{
    if (getStoreReg()) {
        effects.emplace_back(mlir::MemoryEffects::Read::get(), SqueezeStateResource::get());
        effects.emplace_back(mlir::MemoryEffects::Write::get(), SqueezeStateResource::get());
    }
}

mlir::Speculation::Speculatability SqueezeOp::getSpeculatability()
{
    return getStoreReg() ? mlir::Speculation::NotSpeculatable : mlir::Speculation::Speculatable;
}

void ClearSqueezeStateOp::getEffects(llvm::SmallVectorImpl<mlir::MemoryEffects::EffectInstance>& effects)
{
    effects.emplace_back(mlir::MemoryEffects::Write::get(), SqueezeStateResource::get());
}

void StoreUnalignUpdateOp::getEffects(llvm::SmallVectorImpl<mlir::MemoryEffects::EffectInstance>& effects)
{
    if (getCompressed()) {
        effects.emplace_back(mlir::MemoryEffects::Read::get(), SqueezeStateResource::get());
        effects.emplace_back(mlir::MemoryEffects::Write::get(), SqueezeStateResource::get());
    }
    effects.emplace_back(
        mlir::MemoryEffects::Write::get(), &getOperation()->getOpOperand(0), mlir::SideEffects::DefaultResource::get());
}

void StoreUnalignPostOp::getEffects(llvm::SmallVectorImpl<mlir::MemoryEffects::EffectInstance>& effects)
{
    if (getCompressed()) {
        effects.emplace_back(mlir::MemoryEffects::Read::get(), SqueezeStateResource::get());
        effects.emplace_back(mlir::MemoryEffects::Write::get(), SqueezeStateResource::get());
    }
    if (getDest().getType().isInteger(64))
        effects.emplace_back(mlir::MemoryEffects::Write::get(), mlir::SideEffects::DefaultResource::get());
    else
        effects.emplace_back(
            mlir::MemoryEffects::Write::get(), &getOperation()->getOpOperand(1),
            mlir::SideEffects::DefaultResource::get());
}

mlir::LogicalResult SqueezeOp::verify()
{
    if (!hasEnclosingRegion<VecFuncOp>(getOperation()))
        return emitOpError("must be nested inside a tla.vec.func region");
    return verifyMaskMatchesVector(getOperation(), getMask(), getSrc().getType());
}

mlir::LogicalResult UnsqueezeOp::verify()
{
    if (!hasEnclosingRegion<VecFuncOp>(getOperation()))
        return emitOpError("must be nested inside a tla.vec.func region");
    if (auto vf = getOperation()->getParentOfType<VecFuncOp>()) {
        if (auto mode = vf->getAttrOfType<mlir::StringAttr>("mode");
            mode && !mode.getValue().equals_insensitive("simd"))
            return emitOpError("requires a SIMD tla.vec.func region");
    }
    auto resultType = getResult().getType();
    auto elementType = mlir::dyn_cast<mlir::IntegerType>(resultType.getElementType());
    if (!elementType || (elementType.getWidth() != 8 && elementType.getWidth() != 16 && elementType.getWidth() != 32))
        return emitOpError("result element type must be an 8/16/32-bit integer, got ") << resultType.getElementType();
    return verifyMaskMatchesVector(getOperation(), getMask(), resultType);
}

mlir::LogicalResult HistogramsOp::verify()
{
    if (!hasEnclosingRegion<VecFuncOp>(getOperation()))
        return emitOpError("must be nested inside a tla.vec.func region");

    auto srcTy = mlir::dyn_cast<VectorSSAType>(getSrc().getType());
    if (!srcTy)
        return emitOpError("src must be !tla.vector");
    auto srcElem = mlir::dyn_cast<mlir::IntegerType>(srcTy.getElementType());
    if (!srcElem || srcElem.getWidth() != 8)
        return emitOpError("src element type must be i8 or ui8");

    auto dstTy = mlir::dyn_cast<VectorSSAType>(getDst().getType());
    if (!dstTy)
        return emitOpError("dst must be !tla.vector");
    auto dstElem = mlir::dyn_cast<mlir::IntegerType>(dstTy.getElementType());
    if (!dstElem || dstElem.getWidth() != 16)
        return emitOpError("dst element type must be i16 or ui16");

    auto resultTy = mlir::dyn_cast<VectorSSAType>(getResult().getType());
    if (!resultTy)
        return emitOpError("result must be !tla.vector");
    if (resultTy != dstTy)
        return emitOpError("dst type must match result type");

    // VL = 256B: 256 x i8 in, 128 x i16 out.
    if (srcTy.getValidLanes() != mlir::ShapedType::kDynamic && srcTy.getValidLanes() != 256)
        return emitOpError("src must have 256 lanes (full VL for i8)");
    if (dstTy.getValidLanes() != mlir::ShapedType::kDynamic && dstTy.getValidLanes() != 128)
        return emitOpError("dst must have 128 lanes (full VL for i16)");

    if (getMask())
        return verifyMaskMatchesVector(getOperation(), getMask(), getSrc().getType());
    return mlir::success();
}

mlir::LogicalResult CastOp::verify()
{
    if (!hasEnclosingRegion<VecFuncOp>(getOperation()))
        return emitOpError("must be nested inside a tla.vec.func region");
    auto sourceType = getSource().getType();
    auto destType = getResult().getType();
    auto wideSource = mlir::dyn_cast<VectorSSAx2Type>(sourceType);
    auto wideDest = mlir::dyn_cast<VectorSSAx2Type>(destType);
    if (wideSource || wideDest) {
        auto trait = getTrait();
        if (trait.size() != 3 || trait[0] != static_cast<int32_t>(RegSlot::zero) || !symbolizeSatMode(trait[1]) ||
            !symbolizeRoundMode(trait[2]))
            return emitOpError("double-VL cast requires slot ZERO and valid saturation and rounding modes");
        auto sat = static_cast<SatMode>(trait[1]);
        auto round = static_cast<RoundMode>(trait[2]);
        auto single = mlir::dyn_cast<VectorSSAType>(wideDest ? sourceType : destType);
        auto wide = wideDest ? wideDest : wideSource;
        if (!single || single.getValidLanes() != 64 || !wide.getElementType().isSignlessInteger(64) ||
            (!single.getElementType().isSignlessInteger(32) && !single.getElementType().isF32()))
            return emitOpError("requires full Int32 or Float32 paired with double-VL Int64");
        bool isFloat = single.getElementType().isF32();
        bool hasSaturation = static_cast<bool>(wideDest) == isFloat;
        if (hasSaturation == (sat == SatMode::unknown))
            return emitOpError("invalid saturation mode for double-VL cast type pair");
        if ((!isFloat && round != RoundMode::cast_none) || round == RoundMode::cast_odd ||
            round == RoundMode::cast_hybrid)
            return emitOpError("unsupported double-VL cast rounding mode");
        return verifyVectorX2Mask(getOperation(), getMask(), wideDest ? wideDest : wideSource);
    }
    auto source = mlir::cast<VectorSSAType>(sourceType).getElementType();
    auto dest = mlir::cast<VectorSSAType>(destType).getElementType();
    bool fromFp8 = mlir::isa<mlir::Float8E4M3FNType, mlir::Float8E5M2Type>(source);
    bool toFp8 = mlir::isa<mlir::Float8E4M3FNType, mlir::Float8E5M2Type>(dest);
    bool fromHalf = source.isF16() || source.isBF16();
    bool toHalf = dest.isF16() || dest.isBF16();
    bool sameTypeFloat = source == dest && (fromHalf || source.isF32());
    bool fromE8M0 = mlir::isa<Float8E8M0Type>(source);
    bool toE8M0 = mlir::isa<Float8E8M0Type>(dest);
    bool fromHiF8 = mlir::isa<HiFloat8Type>(source);
    bool fixedModes =
        (fromHalf && dest.isF32()) || (fromFp8 && (toHalf || dest.isF32())) ||
        (fromHiF8 && (dest.isF16() || dest.isF32())) || ((fromE8M0 || isFp4PairType(source)) && dest.isBF16()) ||
        (source.isBF16() && toE8M0) || (isInt4PairType(source) && (dest.isSignlessInteger(16) || toHalf)) ||
        (source.isSignlessInteger(8) && (dest.isSignlessInteger(16) || dest.isSignlessInteger(32) || dest.isF16())) ||
        (source.isSignlessInteger(16) && (dest.isSignlessInteger(32) || dest.isF32())) ||
        (source.isSignlessInteger(32) && dest.isSignlessInteger(64)) ||
        (source.isUnsignedInteger(8) &&
         (dest.isUnsignedInteger(16) || dest.isUnsignedInteger(32) || dest.isF16() || dest.isF32())) ||
        (source.isUnsignedInteger(16) && dest.isUnsignedInteger(32));
    auto trait = getTrait();
    if (trait.size() != 3 || !::symbolizeRegSlot(trait[0]) || !::symbolizeSatMode(trait[1]) ||
        !::symbolizeRoundMode(trait[2]))
        return emitOpError("trait must contain valid register-slot, saturation and rounding codes");
    auto slot = static_cast<::RegSlot>(trait[0]);
    auto sat = static_cast<::SatMode>(trait[1]);
    auto round = static_cast<::RoundMode>(trait[2]);
    bool quarterSlot = slot == ::RegSlot::two || slot == ::RegSlot::three;
    if (fixedModes && (round != ::RoundMode::cast_none || sat != ::SatMode::unknown))
        return emitOpError() << source << "->" << dest << " requires CAST_NONE and SatMode.UNKNOWN";
    if (dest.isSignlessInteger(8) && (source.isSignlessInteger(16) || source.isSignlessInteger(32))) {
        if (sat != ::SatMode::nosat)
            return emitOpError("Int") << source.getIntOrFloatBitWidth() << " to Int8 requires SatMode.NOSAT";
        if (source.isSignlessInteger(16) && quarterSlot)
            return emitOpError("Int16 to Int8 requires slot ZERO or ONE");
    }
    if (round != ::RoundMode::cast_none &&
        ((source.isSignlessInteger(16) && (isInt4PairType(dest) || dest.isSignlessInteger(8) ||
                                           dest.isUnsignedInteger(8) || dest.isUnsignedInteger(32))) ||
         (source.isSignlessInteger(32) && (dest.isSignlessInteger(8) || dest.isSignlessInteger(16) ||
                                           dest.isUnsignedInteger(8) || dest.isUnsignedInteger(16))) ||
         (source.isSignlessInteger(64) && dest.isSignlessInteger(32)) ||
         (source.isUnsignedInteger(16) && dest.isUnsignedInteger(8)) ||
         (source.isUnsignedInteger(32) &&
          (dest.isSignlessInteger(16) || dest.isUnsignedInteger(8) || dest.isUnsignedInteger(16)))))
        return emitOpError() << source << "->" << dest << " requires CAST_NONE";
    if (((fromFp8 && toHalf) || (fromHalf && toFp8)) && quarterSlot)
        return emitOpError("casts between FP8 and Float16/BFloat16 require slot ZERO or ONE");
    if (toFp8 && (fromHalf || source.isF32()) && round != ::RoundMode::cast_roundeven &&
        round != ::RoundMode::cast_none)
        return emitOpError() << source << "->" << dest << " requires CAST_ROUNDEVEN or CAST_NONE";
    if (toE8M0 || fromE8M0) {
        if (!source.isBF16() && !dest.isBF16())
            return emitOpError("E8M0 pairs with BFloat16");
        if (quarterSlot)
            return emitOpError("BF16 <-> E8M0 requires slot ZERO or ONE");
    }
    bool toHiF8 = mlir::isa<HiFloat8Type>(dest);
    if (round == ::RoundMode::cast_hybrid && !((source.isF16() || source.isF32()) && toHiF8))
        return emitOpError("CAST_HYBRID only supports Float16/Float32->HiFloat8");
    if (round == ::RoundMode::cast_odd &&
        (sameTypeFloat ||
         (source.isF16() && (dest.isBF16() || dest.isSignlessInteger(8) || dest.isSignlessInteger(16) ||
                             dest.isSignlessInteger(32) || dest.isUnsignedInteger(8))) ||
         (source.isBF16() && (dest.isF16() || dest.isSignlessInteger(32))) ||
         (source.isF32() &&
          (dest.isBF16() || dest.isSignlessInteger(16) || dest.isSignlessInteger(32) || dest.isSignlessInteger(64))) ||
         (source.isSignlessInteger(16) && dest.isF16()) ||
         ((source.isSignlessInteger(32) || source.isSignlessInteger(64)) && dest.isF32())))
        return emitOpError() << "CAST_ODD is unsupported for " << source << "->" << dest;
    bool noSaturationOperand = sameTypeFloat || (source.isF16() && (dest.isBF16() || dest.isSignlessInteger(32))) ||
                               (source.isSignlessInteger(16) && (dest.isF16() || dest.isUnsignedInteger(32))) ||
                               ((source.isSignlessInteger(32) || source.isSignlessInteger(64)) && dest.isF32());
    if (noSaturationOperand && sat != ::SatMode::unknown)
        return emitOpError() << source << "->" << dest << " requires SatMode.UNKNOWN";
    if (toHiF8 || fromHiF8) {
        mlir::Type other = toHiF8 ? source : dest;
        if (!other.isF16() && !other.isF32())
            return emitOpError("HiFloat8 pairs with Float16 or Float32");
        if (other.isF16() && quarterSlot)
            return emitOpError("FP16 <-> HiFloat8 requires slot ZERO or ONE");
        if (toHiF8 && round != ::RoundMode::cast_none && round != ::RoundMode::cast_round &&
            round != ::RoundMode::cast_hybrid)
            return emitOpError("conversion to HiFloat8 requires CAST_NONE, CAST_ROUND, or CAST_HYBRID");
    }
    if (mlir::isa<mlir::IntegerType>(source) && mlir::isa<mlir::IntegerType>(dest) &&
        source.isUnsignedInteger() != dest.isUnsignedInteger()) {
        bool packed = source.isSignlessInteger(32) && dest.isUnsignedInteger(8);
        if (!packed && !(source.isSignlessInteger(16) && (dest.isUnsignedInteger(8) || dest.isUnsignedInteger(32))) &&
            !(source.isSignlessInteger(32) && dest.isUnsignedInteger(16)) &&
            !(source.isUnsignedInteger(32) && dest.isSignlessInteger(16)))
            return emitOpError("unsupported mixed signedness cast from ") << source << " to " << dest;
        if (!packed && quarterSlot)
            return emitOpError("this mixed signedness cast requires slot ZERO or ONE");
    }
    if (isInt4PairType(dest)) {
        if (!source.isSignlessInteger(16) && !source.isF16())
            return emitOpError("Int4x2 narrows from Int16 or Float16");
        if (source.isF16() && round == ::RoundMode::cast_odd)
            return emitOpError("CAST_ODD is unsupported for Float16->Int4x2");
    }
    bool fp4Narrow = source.isBF16() && isFp4PairType(dest);
    if (isFp4PairType(source) || isFp4PairType(dest)) {
        if (!fp4Narrow && !(isFp4PairType(source) && dest.isBF16()))
            return emitOpError("FP4x2 pairs with BFloat16; compose other routes explicitly");
        if (fp4Narrow && sat != ::SatMode::unknown)
            return emitOpError("BF16->FP4x2 requires SatMode.UNKNOWN");
        if (fp4Narrow && round == ::RoundMode::cast_odd)
            return emitOpError(
                "BF16->FP4x2 supports CAST_ROUND/CAST_FLOOR/CAST_CEIL/CAST_TRUNC/CAST_ROUNDEVEN/CAST_NONE only");
    }
    if (sat == ::SatMode::unknown && !(fixedModes || noSaturationOperand || fp4Narrow))
        return emitOpError() << source << "->" << dest << " requires explicit SatMode.SAT or SatMode.NOSAT";
    if (isInt4PairType(dest) || isFp4PairType(dest)) {
        if (getMask() && getMask().getType().getPhysicalLanes() != 64 && getMask().getType().getPhysicalLanes() != 128)
            return emitOpError("packed 4-bit narrowing requires a 128-lane source mask or a 64-lane pair mask");
        return mlir::success();
    }
    return verifyMaskMatchesVector(getOperation(), getMask(), mlir::cast<VectorSSAType>(getSource().getType()));
}

mlir::LogicalResult BitCastOp::verify()
{
    if (!hasEnclosingRegion<VecFuncOp>(getOperation()))
        return emitOpError("must be nested inside a tla.vec.func region");

    VectorSSAType sourceType = getSource().getType();
    VectorSSAType resultType = getResult().getType();
    auto source = sourceType.getElementType();
    auto dest = resultType.getElementType();
    auto sourceComponent = getComplexComponentType(source);
    auto destComponent = getComplexComponentType(dest);
    if ((sourceComponent || destComponent) && source != dest && sourceComponent != dest && destComponent != source) {
        auto carrier = sourceComponent ? dest : source;
        auto complex = sourceComponent ? source : dest;
        if (!carrier.isUnsignedInteger(getBitSizeOfFixedWidthScalarType(complex)))
            return emitOpError("complex register bitcast requires the matching component type or unsigned carrier");
    }
    if ((mlir::isa<Float8E8M0Type>(source) || mlir::isa<Float8E8M0Type>(dest)) && source != dest &&
        !source.isUnsignedInteger(8) && !dest.isUnsignedInteger(8))
        return emitOpError("E8M0 register bitcast requires UInt8");
    // Bool keeps an i1 IR identity but is move-only; do not treat i1 as a 1-bit
    // register lane for bitcast width math (AscendC storage is b8 / 1 byte).
    if (isBoolElementType(sourceType.getElementType()) || isBoolElementType(resultType.getElementType()))
        return emitOpError("Bool VectorSSA is move-only (load/store); bitcast is not supported");
    int64_t sourceBits = getBitSizeOfFixedWidthScalarType(sourceType.getElementType());
    int64_t resultBits = getBitSizeOfFixedWidthScalarType(resultType.getElementType());
    if (sourceBits <= 0 || resultBits <= 0)
        return emitOpError() << "unsupported element type: source " << sourceType.getElementType() << ", result "
                             << resultType.getElementType();
    int64_t sourceLanes = sourceType.getValidLanes();
    int64_t resultLanes = resultType.getValidLanes();
    bool sourceDynamic = sourceLanes == mlir::ShapedType::kDynamic;
    bool resultDynamic = resultLanes == mlir::ShapedType::kDynamic;
    if (sourceDynamic != resultDynamic || (!sourceDynamic && sourceLanes * sourceBits != resultLanes * resultBits))
        return emitOpError("preserves the valid bit count; both lane counts must be dynamic or describe equal bits");

    return mlir::success();
}

mlir::LogicalResult ReduceOp::verify()
{
    if (!hasEnclosingRegion<VecFuncOp>(getOperation()))
        return emitOpError("must be nested inside a tla.vec.func region");
    if (auto wide = mlir::dyn_cast<VectorSSAx2Type>(getOperand().getType())) {
        if (getResult().getType() != wide)
            return emitOpError("double-VL reduction requires a matching input and result");
        if (getKind() != "add" && getKind() != "max" && getKind() != "min")
            return emitOpError("double-VL reduction supports add, max, and min");
        if (!getMask())
            return emitOpError("double-VL reduction requires a mask");
        return verifyIntegerVectorX2Mask(getOperation(), getMask(), wide);
    }
    if (mlir::isa<VectorSSAx2Type>(getResult().getType()))
        return emitOpError("double-VL result requires a double-VL operand");
    return verifyMaskMatchesVector(getOperation(), getMask(), mlir::cast<VectorSSAType>(getOperand().getType()));
}

mlir::LogicalResult ReduceIntraBlockOp::verify()
{
    if (!hasEnclosingRegion<VecFuncOp>(getOperation()))
        return emitOpError("must be nested inside a tla.vec.func region");

    if ((getKind() != "add") && (getKind() != "max") && (getKind() != "min"))
        return emitOpError() << "kind must be add, max, or min, got \"" << getKind() << "\"";

    auto operandTy = mlir::dyn_cast<VectorSSAType>(getOperand().getType());
    if (!operandTy)
        return emitOpError("operand must be !tla.vector");
    auto resultTy = mlir::dyn_cast<VectorSSAType>(getResult().getType());
    if (!resultTy)
        return emitOpError("result must be !tla.vector");
    if (resultTy != operandTy) {
        // ADD on 16-bit sources widens to a 32-bit result (the same widening
        // behavior as vcadd): the Vcgadd dst is 32-bit, and the DSL returns it
        // as-is instead of casting back, so block sums may exceed the source
        // type's representable range and stay exact in i32/ui32.
        auto operandElem = mlir::dyn_cast<mlir::IntegerType>(operandTy.getElementType());
        bool widenAdd = (getKind() == "add") && operandElem && (operandElem.getWidth() == 16);
        if (!widenAdd)
            return emitOpError("result type must match operand type (packed mirror)");
        // The widening keeps the operand's sign category: i16 -> i32, ui16 -> ui32.
        auto resultElem = mlir::dyn_cast<mlir::IntegerType>(resultTy.getElementType());
        if (!resultElem || (resultElem.getWidth() != 32) || (resultElem.getSignedness() != operandElem.getSignedness()))
            return emitOpError() << "add on i16/ui16 widens the result to the matching 32-bit type "
                                 << "(i16->i32, ui16->ui32), got " << resultTy.getElementType();
        // Lane count halves per 32-bit result lane, rounding up so a tail's
        // last valid element keeps its widened lane (one valid i16 lane still
        // yields one valid i32 result lane).
        if ((operandTy.getValidLanes() != mlir::ShapedType::kDynamic) &&
            (resultTy.getValidLanes() != ((operandTy.getValidLanes() + 1) / 2)))
            return emitOpError() << "add on i16/ui16 keeps the 256B container, expected "
                                 << ((operandTy.getValidLanes() + 1) / 2) << " result lane(s), got "
                                 << resultTy.getValidLanes();
    }

    // The Vcg group-reduction instructions cover f16/f32 and 16/32-bit integers
    // (S/U variants). i8/u8/i64/bf16/f8 are not supported.
    mlir::Type elem = operandTy.getElementType();
    bool supported = mlir::isa<mlir::Float16Type, mlir::Float32Type>(elem);
    if (auto intType = mlir::dyn_cast<mlir::IntegerType>(elem))
        supported = (intType.getWidth() == 16) || (intType.getWidth() == 32);
    if (!supported)
        return emitOpError() << "unsupported reduce_intra_block element type " << elem
                             << " (supported: f16/f32/i16/i32/ui16/ui32)";

    return verifyMaskMatchesVector(getOperation(), getMask(), getOperand().getType());
}

mlir::LogicalResult PairWiseOp::verify()
{
    if (!hasEnclosingRegion<VecFuncOp>(getOperation()))
        return emitOpError("must be nested inside a tla.vec.func region");
    auto parent = getOperation()->getParentOfType<VecFuncOp>();
    if (auto mode = parent->getAttrOfType<mlir::StringAttr>("mode");
        mode && !mode.getValue().equals_insensitive("simd"))
        return emitOpError("pair_wise is only supported in SIMD mode");

    if (getKind() != "add")
        return emitOpError() << "kind must be \"add\" for pair_wise operation, got \"" << getKind() << "\"";

    auto sourceType = mlir::dyn_cast<VectorSSAType>(getOperand().getType());
    if (!sourceType)
        return emitOpError("operand must be !tla.vector");
    auto resultType = mlir::dyn_cast<VectorSSAType>(getResult().getType());
    if (!resultType)
        return emitOpError("result must be !tla.vector");
    if (resultType != sourceType)
        return emitOpError("result type must match operand type");

    mlir::Type elem = sourceType.getElementType();
    if (!mlir::isa<mlir::Float16Type, mlir::Float32Type>(elem))
        return emitOpError() << "unsupported pair_wise element type " << elem << " (supported: f16/f32)";

    return verifyMaskMatchesVector(getOperation(), getMask(), sourceType);
}

static int64_t getLoadDistWidth(::LoadDist dist, mlir::Type sourceElem)
{
    switch (dist) {
        case ::LoadDist::brc_b8:
        case ::LoadDist::us_b8:
        case ::LoadDist::ds_b8:
        case ::LoadDist::unpack_b8:
        case ::LoadDist::unpack4_b8:
        case ::LoadDist::dintlv_b8:
            return 1;
        case ::LoadDist::brc_b16:
        case ::LoadDist::us_b16:
        case ::LoadDist::ds_b16:
        case ::LoadDist::unpack_b16:
        case ::LoadDist::e2b_b16:
        case ::LoadDist::dintlv_b16:
            return 2;
        case ::LoadDist::brc_b32:
        case ::LoadDist::unpack_b32:
        case ::LoadDist::e2b_b32:
        case ::LoadDist::dintlv_b32:
            return 4;
        case ::LoadDist::blk: {
            int64_t bytes = elementStorageBytes(sourceElem);
            return bytes == 1 || bytes == 2 || bytes == 4 ? bytes : 0;
        }
        default:
            return 0;
    }
}

static int64_t getDintlvWidth(::LoadDist dist)
{
    switch (dist) {
        case ::LoadDist::dintlv_b8:
            return 1;
        case ::LoadDist::dintlv_b16:
            return 2;
        case ::LoadDist::dintlv_b32:
            return 4;
        default:
            return 0;
    }
}

static bool isLoadDistElementSupported(::LoadDist dist, mlir::Type elem, int64_t width)
{
    if (width <= 0)
        return false;
    if (elementStorageBytes(elem) == width)
        return true;
    return (elem.isUnsignedInteger(32) &&
            (dist == ::LoadDist::brc_b8 || dist == ::LoadDist::brc_b16 || dist == ::LoadDist::dintlv_b16)) ||
           (elem.isUnsignedInteger(16) && dist == ::LoadDist::dintlv_b8) ||
           (elem.isUnsignedInteger(8) && dist == ::LoadDist::unpack_b16) ||
           (dist == ::LoadDist::dintlv_b32 && elementStorageBytes(elem) == 8);
}

mlir::LogicalResult LoadOp::verify()
{
    if (failed(verifyAddrMode(getOperation(), getSource())))
        return mlir::failure();
    if (!hasEnclosingRegion<VecFuncOp>(getOperation()))
        return emitOpError("must be nested inside a tla.vec.func region");

    auto sourceType = mlir::dyn_cast<TlaTensorType>(getSource().getType());
    if (!sourceType)
        return emitOpError("source must be !tla.tensor");
    if (sourceType.getPtr().getAddrspace() != AddressSpace::ub)
        return emitOpError("source !tla.tensor must be in ub address space");

    if (auto wide = mlir::dyn_cast<VectorSSAx2Type>(getResult().getType())) {
        if (!wide.getElementType().isInteger(64) || !getUnalignedUbAccess() || getMask() || getBlockStride() ||
            getRepeatStride() || getResult2() || (getLoadDist() && getLoadDist()->getLoadDist() != ::LoadDist::norm))
            return emitOpError("double-VL unaligned load requires DIST_NORM and one 64-bit integer register pair");
        return verifyVectorX2Tile(getOperation(), getSource(), wide);
    }

    if (getMask() && !getBlockStride())
        return emitOpError("load predicate requires block_stride");
    if (auto maskResult = mlir::dyn_cast<MaskSSAType>(getResult().getType())) {
        if (getResult2())
            return emitOpError("second result is not valid when loading !tla.mask");
        auto dist = getLoadDist() ? getLoadDist()->getLoadDist() : ::LoadDist::norm;
        if (dist != ::LoadDist::norm && dist != ::LoadDist::us && dist != ::LoadDist::ds)
            return emitOpError("mask load only supports load_dist norm|us|ds (AscendC MaskDist NORM/US/DS)");
        if (getBlockStride() || getRepeatStride())
            return emitOpError("block_stride/repeat_stride is not supported when loading !tla.mask");
        if (getUnalignedUbAccess())
            return emitOpError("unaligned_ub_access is not supported when loading !tla.mask");
        int64_t sourceElemBytes = elementStorageBytes(sourceType.getPtr().getPointee());
        if (sourceElemBytes != 1 && sourceElemBytes != 2 && sourceElemBytes != 4 && sourceElemBytes != 8)
            return emitOpError("source !tla.tensor element type must be a b8/b16/b32/b64 scalar for MaskSSA load");
        int64_t lanes = maskResult.getPhysicalLanes();
        if (lanes != 32 && lanes != 64 && lanes != 128 && lanes != 256)
            return emitOpError() << "unsupported !tla.mask lane count " << lanes;
        return mlir::success();
    }

    if (!mlir::isa<VectorSSAType>(getResult().getType()))
        return emitOpError("result must be !tla.vector or !tla.mask");

    auto vectorResult = mlir::cast<VectorSSAType>(getResult().getType());
    if (failed(verifyMaskMatchesVector(getOperation(), getMask(), vectorResult)))
        return mlir::failure();
    if (vectorResult.getElementType().isF64() && vectorResult.getValidLanes() != 32)
        return emitOpError("f64 register load requires a full 256-byte vector register (32 lanes)");
    if (sourceType.getPtr().getPointee().isInteger(64) || sourceType.getPtr().getPointee().isF64() ||
        vectorResult.getElementType().isInteger(64) || vectorResult.getElementType().isF64()) {
        if (vectorResult.getElementType() != sourceType.getPtr().getPointee())
            return emitOpError("64-bit register load requires matching element types");
        if ((getLoadDist() && getLoadDist()->getLoadDist() != LoadDist::norm &&
             getLoadDist()->getLoadDist() != LoadDist::dintlv_b32) ||
            getBlockStride())
            return emitOpError("64-bit register load requires NORM or DINTLV_B32 distribution");
        // The 64-bit lowering only handles a whole register: the generic path
        // links a register-pair helper and emits no load for a one-register
        // result.
        if (vectorResult.getValidLanes() != 32)
            return emitOpError("64-bit register load requires a full 256-byte vector register (32 lanes)");
    }

    if (auto blockStrideAttr = getBlockStrideAttr()) {
        if (getLoadDist())
            return emitOpError("block_stride is mutually exclusive with load_dist");
        if (getUnalignedUbAccess())
            return emitOpError("block_stride is mutually exclusive with unaligned_ub_access");
        if (getResult2())
            return emitOpError("block_stride is not valid with a second (dual-destination) result");
        if (blockStrideAttr.getInt() < 0 || blockStrideAttr.getInt() > 0xFFFF)
            return emitOpError("block_stride must fit the 16-bit vsldb immediate field [0, 65535]");
    }
    if (auto repeatStrideAttr = getRepeatStrideAttr()) {
        if (!getBlockStrideAttr())
            return emitOpError("repeat_stride requires block_stride (POST_MODE_NORMAL pre-offset)");
        if (repeatStrideAttr.getInt() < 0 || repeatStrideAttr.getInt() > 0xFFFF)
            return emitOpError("repeat_stride must fit the 16-bit vsldb immediate field [0, 65535]");
    }

    auto dist = getLoadDist() ? getLoadDist()->getLoadDist() : ::LoadDist::norm;
    const bool dual = getDintlvWidth(dist) != 0;
    if (dual && !getResult2())
        return emitOpError() << "load_dist " << stringifyLoadDist(dist) << " requires a second !tla.vector result";
    if (!dual && getResult2())
        return emitOpError("second result is only valid as !tla.vector with a dintlv_b8/b16/b32 load_dist");
    auto sourceElem = sourceType.getPtr().getPointee();

    if (dist == ::LoadDist::norm)
        return mlir::success();
    int64_t width = getLoadDistWidth(dist, sourceElem);
    if (width == 0)
        return emitOpError(
            dist == ::LoadDist::blk ? "blk requires a 1/2/4-byte source element type" :
                                      "load_dist must be a vector distribution");
    if (getUnalignedUbAccess().value_or(false))
        return emitOpError() << "load_dist " << stringifyLoadDist(dist) << " requires aligned UB access";
    const int64_t sourceBytes = elementStorageBytes(sourceElem);
    if (!isLoadDistElementSupported(dist, sourceElem, width))
        return emitOpError() << stringifyLoadDist(dist) << " requires a " << width << "-byte source element type";
    const int64_t lanes = 256 / sourceBytes;
    if (dual && (getResult2().getType() != vectorResult || vectorResult.getElementType() != sourceElem ||
                 vectorResult.getValidLanes() != lanes))
        return emitOpError() << stringifyLoadDist(dist) << " requires two identical full " << lanes
                             << "-lane vectors matching the source type";
    if (!dual && (vectorResult.getElementType() != sourceElem || vectorResult.getValidLanes() != lanes))
        return emitOpError() << stringifyLoadDist(dist) << " requires a full " << lanes
                             << "-lane vector matching the source type";
    return mlir::success();
}

static mlir::LogicalResult verifyUpdateStride(mlir::Operation* op, mlir::Value stride, bool allowZero = false)
{
    if (!stride)
        return op->emitOpError("requires post_update_stride");
    if (auto constantOp = stride.getDefiningOp<mlir::arith::ConstantOp>()) {
        if (auto intAttr = mlir::dyn_cast<mlir::IntegerAttr>(constantOp.getValue())) {
            if (intAttr.getInt() < (allowZero ? 0 : 1))
                return op->emitOpError(
                    allowZero ? "post_update_stride must be >= 0" : "post_update_stride must be > 0");
        }
    }
    return mlir::success();
}

/// UnAlign UPDATE stride advances up to one VL per register in the operation.
static mlir::LogicalResult verifyUnalignUpdateStride(
    mlir::Operation* op, mlir::Value stride, mlir::Type elemType, bool dual, bool allowZero = false)
{
    if (failed(verifyUpdateStride(op, stride, allowZero)))
        return mlir::failure();
    auto constantOp = stride.getDefiningOp<mlir::arith::ConstantOp>();
    if (!constantOp)
        return mlir::success();
    auto intAttr = mlir::dyn_cast<mlir::IntegerAttr>(constantOp.getValue());
    if (!intAttr)
        return mlir::success();
    // SoT: Bool i1 is b8 (1), not getByteSize(i1)==0.
    int64_t elemBytes = elementStorageBytes(elemType);
    if (elemBytes <= 0)
        return mlir::success();
    constexpr int64_t kVectorRegisterBytes = 256;
    int64_t vl = kVectorRegisterBytes / elemBytes;
    if (intAttr.getInt() > (dual ? 2 * vl : vl))
        return op->emitOpError("post_update_stride must be in ")
               << (allowZero ? "[0, " : "(0, ") << (dual ? "2 * VL" : "VL") << "] for the dtype (VL=" << vl
               << " elements), got " << intAttr.getInt();
    return mlir::success();
}

static mlir::LogicalResult verifyUpdatePtr(mlir::Operation* op, mlir::Value ptr, mlir::Type elemType)
{
    auto ptrTy = mlir::dyn_cast<PtrType>(ptr.getType());
    if (!ptrTy)
        return op->emitOpError("next-window result must be !tla.ptr");
    if (ptrTy.getAddrspace() != AddressSpace::ub)
        return op->emitOpError("next-window !tla.ptr must be ub");
    if (ptrTy.getPointee() != elemType)
        return op->emitOpError("next-window !tla.ptr pointee must match the tensor element type");
    return mlir::success();
}

static mlir::LogicalResult verifyOptionalBlockStride(mlir::Operation* op, mlir::Value stride)
{
    if (!stride)
        return mlir::success();
    if (auto constantOp = stride.getDefiningOp<mlir::arith::ConstantOp>()) {
        if (auto intAttr = mlir::dyn_cast<mlir::IntegerAttr>(constantOp.getValue())) {
            int64_t value = intAttr.getInt();
            if (value < 0 || value > 0xFFFF)
                return op->emitOpError("block_stride must be in [0, 65535]");
        }
    }
    return mlir::success();
}

static mlir::LogicalResult verifyDataBlockUpdateStride(mlir::Operation* op, mlir::Value stride)
{
    if (failed(verifyUpdateStride(op, stride)))
        return mlir::failure();
    if (auto constantOp = stride.getDefiningOp<mlir::arith::ConstantOp>()) {
        if (auto intAttr = mlir::dyn_cast<mlir::IntegerAttr>(constantOp.getValue())) {
            if (intAttr.getInt() > 0xFFFF)
                return op->emitOpError("DATA_BLOCK_COPY post_update_stride must be in [1, 65535]");
        }
    }
    return mlir::success();
}

static constexpr int64_t kDataBlockBytes = 32;
static constexpr int64_t kDataCopyMaxBlockCount = 4095;

static mlir::Value foldIntegerExpression(mlir::Value value, mlir::OpBuilder& scratch, mlir::IRMapping& constants)
{
    if (mlir::Value cached = constants.lookupOrNull(value))
        return cached;
    mlir::IntegerAttr attr;
    if (mlir::matchPattern(value, mlir::m_Constant(&attr))) {
        mlir::Value constant = scratch.create<mlir::arith::ConstantOp>(value.getLoc(), attr);
        constants.map(value, constant);
        return constant;
    }

    mlir::Operation* producer = value.getDefiningOp();
    if (!producer || producer->getName().getDialectNamespace() != mlir::arith::ArithDialect::getDialectNamespace() ||
        !value.getType().isIntOrIndex() || producer->getNumResults() != 1)
        return {};
    for (mlir::Value operand : producer->getOperands())
        if (!foldIntegerExpression(operand, scratch, constants))
            return {};

    // Fold an isolated copy because a fold hook may update its operation in place.
    mlir::Operation* copy = scratch.clone(*producer, constants);
    llvm::SmallVector<mlir::Value, 1> folded;
    if (mlir::failed(scratch.tryFold(copy, folded)) || folded.size() != 1 ||
        !mlir::matchPattern(folded.front(), mlir::m_Constant(&attr)))
        return {};
    constants.map(value, folded.front());
    return folded.front();
}

static std::optional<int64_t> getStaticInteger(mlir::Value value)
{
    mlir::IntegerAttr attr;
    if (!mlir::matchPattern(value, mlir::m_Constant(&attr))) {
        mlir::Block scratch;
        mlir::OpBuilder builder(value.getContext());
        builder.setInsertionPointToEnd(&scratch);
        mlir::IRMapping constants;
        if (mlir::Value folded = foldIntegerExpression(value, builder, constants))
            mlir::matchPattern(folded, mlir::m_Constant(&attr));
    }
    if (attr && attr.getValue().isSignedIntN(64))
        return attr.getInt();
    return std::nullopt;
}

static std::optional<int64_t> getPointerBlockResidue(mlir::Value pointer, mlir::Value relativeTo = {})
{
    auto pointerType = mlir::dyn_cast<PtrType>(pointer.getType());
    if (!pointerType)
        return std::nullopt;
    if (auto add = pointer.getDefiningOp<PtrAddOp>()) {
        auto base = getPointerBlockResidue(add.getPtr(), relativeTo);
        auto offset = getStaticInteger(add.getOffset());
        auto elem = pointerType.getPointee();
        int64_t elemBits = isPackedFp4Type(elem) ? 4 : elementStorageBits(elem);
        if (!base || !offset || elemBits <= 0)
            return std::nullopt;
        int64_t offsetBits = (*offset % (8 * kDataBlockBytes)) * elemBits;
        if (offsetBits % 8 != 0)
            return std::nullopt;
        return (*base + offsetBits / 8) % kDataBlockBytes;
    }
    if (auto recast = pointer.getDefiningOp<RecastPtrOp>())
        return getPointerBlockResidue(recast.getSrc(), relativeTo);
    if (auto tensorPtr = pointer.getDefiningOp<TensorPtrOp>()) {
        auto backing = resolveTensorBacking(tensorPtr.getSrc());
        if (succeeded(backing))
            return getPointerBlockResidue(*backing, relativeTo);
        return std::nullopt;
    }
    if (relativeTo) {
        mlir::Value window, stride;
        if (auto load = pointer.getDefiningOp<LoadUpdateOp>(); load && !load.getBlockStride()) {
            window = load.getSource();
            stride = load.getPostUpdateStride();
        } else if (auto store = pointer.getDefiningOp<StoreUpdateOp>(); store && !store.getBlockStride()) {
            window = store.getDest();
            stride = store.getPostUpdateStride();
        } else {
            return std::nullopt;
        }
        auto base = getTensorBlockResidue(window, relativeTo);
        auto advance = getStaticInteger(stride);
        auto elemBytes = elementStorageBytes(pointerType.getPointee());
        if (base && advance && elemBytes > 0)
            return (*base + (*advance % kDataBlockBytes) * elemBytes) % kDataBlockBytes;
        return std::nullopt;
    }
    if (auto fromInt = pointer.getDefiningOp<IntToPtrOp>()) {
        auto address = getStaticInteger(fromInt.getOperand());
        if (address)
            return *address % kDataBlockBytes;
        return std::nullopt;
    }
    // UPDATE results carry the same pointer type even if the advance changes
    // alignment. An arbitrary block argument can carry such a result too.
    if (pointer.getDefiningOp<AllocPtrOp>() && pointerType.getAlignment() % kDataBlockBytes == 0)
        return 0;
    return std::nullopt;
}

static std::optional<int64_t> getTensorBlockResidue(mlir::Value tensor, mlir::Value relativeTo)
{
    if (tensor == relativeTo)
        return 0;
    auto type = mlir::cast<TlaTensorType>(tensor.getType());
    if (!isLinearLayout(type.getLayout().getLayoutTag()))
        return std::nullopt;
    if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(tensor)) {
        // A loop argument inherits its initial residue only when the backedge
        // is derived from that argument and advances it by a multiple of 32 bytes.
        auto loop = mlir::dyn_cast<mlir::scf::ForOp>(argument.getOwner()->getParentOp());
        if (relativeTo || !loop || argument.getArgNumber() == 0)
            return std::nullopt;
        unsigned index = argument.getArgNumber() - 1;
        auto yield = mlir::cast<mlir::scf::YieldOp>(loop.getBody()->getTerminator());
        auto delta = getTensorBlockResidue(yield.getOperand(index), argument);
        if (!delta || *delta != 0)
            return std::nullopt;
        return getTensorBlockResidue(loop.getInitArgs()[index]);
    }
    mlir::Value pointer;
    llvm::SmallVector<int64_t, 2> coord, stride;
    if (auto desc = tensor.getDefiningOp<TensorDescOp>()) {
        pointer = desc.getBase();
        coord = {
            getStaticInteger(desc.getCoord0()).value_or(mlir::ShapedType::kDynamic),
            getStaticInteger(desc.getCoord1()).value_or(mlir::ShapedType::kDynamic)};
        stride = {
            getStaticInteger(desc.getStride0()).value_or(mlir::ShapedType::kDynamic),
            getStaticInteger(desc.getStride1()).value_or(mlir::ShapedType::kDynamic)};
    } else {
        // A tile view already includes the accumulated element coordinates.
        auto backing = resolveTensorBacking(tensor);
        if (failed(backing))
            return std::nullopt;
        pointer = *backing;
        if (failed(getTlaIndexTreeLeaves(type.getCoord().getTree(), coord)) ||
            failed(getTlaIndexTreeLeaves(type.getLayout().getStride().getTree(), stride)))
            return std::nullopt;
    }
    auto base = getPointerBlockResidue(pointer, relativeTo);
    if (!base || coord.size() != stride.size())
        return std::nullopt;
    int64_t elemOffset = 0;
    for (auto [c, s] : llvm::zip_equal(coord, stride)) {
        if (c == 0 || s == 0)
            continue;
        if (mlir::ShapedType::isDynamic(c) || mlir::ShapedType::isDynamic(s))
            return std::nullopt;
        elemOffset += (c % kDataBlockBytes) * (s % kDataBlockBytes);
    }
    auto elemBytes = elementStorageBytes(type.getPtr().getPointee());
    return (*base + elemOffset * elemBytes) % kDataBlockBytes;
}

static mlir::LogicalResult verifyDualUpdate(
    mlir::Operation* op, mlir::Value window, int64_t distBytes, mlir::Type elem, VectorSSAType first,
    mlir::Value second, mlir::Value stride, bool remapped = false)
{
    int64_t elemBytes = elementStorageBytes(elem);
    bool usesB32Carrier = distBytes == 4 && (elem.isInteger(64) || elem.isF64());
    if (elemBytes != distBytes && !usesB32Carrier && !remapped)
        return op->emitOpError("dual UPDATE distribution does not match the element width");
    if (!second || second.getType() != first || first.getValidLanes() != 256 / elemBytes)
        return op->emitOpError("dual UPDATE requires two identical full VL vectors");
    if (auto address = getTensorBlockResidue(window); address && *address != 0)
        return op->emitOpError("dual UPDATE effective UB address must be 32-byte aligned");
    if (auto advance = getStaticInteger(stride); advance && *advance % (kDataBlockBytes / elemBytes) != 0)
        return op->emitOpError("dual UPDATE post_update_stride in bytes must be 32-byte aligned");
    return mlir::success();
}

static mlir::LogicalResult verifyVectorX2Update(
    mlir::Operation* op, mlir::Value window, VectorSSAx2Type type, mlir::Value stride, mlir::Value nextPtr,
    bool unaligned)
{
    auto element = type.getElementType();
    if (unaligned && !getComplexComponentType(element))
        return op->emitOpError("the unaligned form requires a complex register pair");
    if (!element.isInteger(64) && !getComplexComponentType(element))
        return op->emitOpError("double-VL aligned UPDATE requires 64-bit integer elements");
    if (failed(verifyVectorX2Tile(op, window, type)) || failed(verifyUpdatePtr(op, nextPtr, element)))
        return mlir::failure();
    if (unaligned)
        return verifyUnalignUpdateStride(op, stride, element, /*dual=*/true, /*allowZero=*/true);
    if (failed(verifyUpdateStride(op, stride, /*allowZero=*/true)))
        return mlir::failure();
    if (auto advance = getStaticInteger(stride); advance && *advance % (kDataBlockBytes / elementStorageBytes(element)))
        return op->emitOpError("dual UPDATE post_update_stride in bytes must be 32-byte aligned");
    return mlir::success();
}

mlir::LogicalResult LoadUpdateOp::verify()
{
    if (!hasEnclosingRegion<VecFuncOp>(getOperation()))
        return emitOpError("must be nested inside a tla.vec.func region");
    auto sourceType = mlir::dyn_cast<TlaTensorType>(getSource().getType());
    if (!sourceType)
        return emitOpError("source must be !tla.tensor");
    if (sourceType.getPtr().getAddrspace() != AddressSpace::ub)
        return emitOpError("source !tla.tensor must be in ub address space");
    mlir::Type srcElem = sourceType.getPtr().getPointee();
    auto dist = getLoadDist() ? getLoadDist()->getLoadDist() : ::LoadDist::norm;
    if (auto wide = mlir::dyn_cast<VectorSSAx2Type>(getResult().getType())) {
        if (getResult2() || getBlockStride() || getMask() || dist != ::LoadDist::norm)
            return emitOpError("double-VL UPDATE load requires DIST_NORM and one register-pair result");
        return verifyVectorX2Update(
            getOperation(), getSource(), wide, getPostUpdateStride(), getNextPtr(), getUnaligned());
    }
    if (getUnaligned())
        return emitOpError("the unaligned form requires a complex register pair");
    if (mlir::isa<MaskSSAType>(getResult().getType())) {
        int64_t bytes = elementStorageBytes(srcElem);
        if (getResult2() || getBlockStride() || getMask() || (bytes != 1 && bytes != 2 && bytes != 4 && bytes != 8) ||
            (dist != ::LoadDist::norm && dist != ::LoadDist::us && dist != ::LoadDist::ds))
            return emitOpError("MaskSSA UPDATE load requires aligned norm|us|ds on b8/b16/b32/b64 UB");
        if (failed(verifyUpdateStride(getOperation(), getPostUpdateStride(), /*allowZero=*/true)))
            return mlir::failure();
        return verifyUpdatePtr(getOperation(), getNextPtr(), srcElem);
    }
    auto resultVec = mlir::cast<VectorSSAType>(getResult().getType());
    if (resultVec.getElementType() != srcElem)
        return emitOpError("load_update source and result element types must match");
    if (getMask() && !getBlockStride())
        return emitOpError("load predicate requires block_stride");
    if (getMask() && failed(verifyMaskMatchesVector(getOperation(), getMask(), resultVec)))
        return mlir::failure();
    if (getLoadDist() && getBlockStride())
        return emitOpError("load_dist is mutually exclusive with block_stride");
    if (int64_t distBytes = getDintlvWidth(dist)) {
        bool remapped = isLoadDistElementSupported(dist, srcElem, distBytes);
        if (failed(verifyDualUpdate(
                getOperation(), getSource(), distBytes, srcElem, resultVec, getResult2(), getPostUpdateStride(),
                remapped)))
            return mlir::failure();
    } else if (getResult2()) {
        return emitOpError("second vector result requires a DINTLV load_dist");
    } else if (dist != ::LoadDist::norm) {
        int64_t width = getLoadDistWidth(dist, srcElem);
        if (!isLoadDistElementSupported(dist, srcElem, width))
            return emitOpError("load_update distribution does not match the element width");
        if (resultVec.getValidLanes() != 256 / elementStorageBytes(srcElem))
            return emitOpError("distributed load_update requires a full VL vector");
    }
    if (failed(verifyOptionalBlockStride(getOperation(), getBlockStride())))
        return mlir::failure();
    if (getBlockStride()) {
        if (failed(verifyDataBlockUpdateStride(getOperation(), getPostUpdateStride())))
            return mlir::failure();
    } else if (failed(verifyUpdateStride(getOperation(), getPostUpdateStride(), /*allowZero=*/true))) {
        return mlir::failure();
    }
    return verifyUpdatePtr(getOperation(), getNextPtr(), srcElem);
}

mlir::LogicalResult StoreUpdateOp::verify()
{
    if (!hasEnclosingRegion<VecFuncOp>(getOperation()))
        return emitOpError("must be nested inside a tla.vec.func region");
    auto destType = mlir::dyn_cast<TlaTensorType>(getDest().getType());
    if (!destType)
        return emitOpError("dest must be !tla.tensor");
    if (destType.getPtr().getAddrspace() != AddressSpace::ub)
        return emitOpError("dest !tla.tensor must be in ub address space");
    mlir::Type destElem = destType.getPtr().getPointee();
    auto dist = getStoreDist() ? getStoreDist()->getStoreDist() : ::StoreDist::norm;
    if (auto wide = mlir::dyn_cast<VectorSSAx2Type>(getSource().getType())) {
        if (getSource2() || getBlockStride() || !getMask() ||
            (dist != ::StoreDist::norm && dist != ::StoreDist::pack_b64))
            return emitOpError(
                "double-VL aligned UPDATE store requires DIST_NORM or DIST_PACK_B64, one pair and a mask");
        if (failed(verifyVectorX2Mask(getOperation(), getMask(), wide)))
            return mlir::failure();
        if (getUnaligned() && failed(verifyUnalignedComplexStoreMask(getOperation(), getMask())))
            return mlir::failure();
        return verifyVectorX2Update(
            getOperation(), getDest(), wide, getPostUpdateStride(), getNextPtr(), getUnaligned());
    }
    if (getUnaligned())
        return emitOpError("the unaligned form requires a complex register pair");
    if (mlir::isa<MaskSSAType>(getSource().getType())) {
        int64_t bytes = elementStorageBytes(destElem);
        if (getSource2() || getBlockStride() || getMask() || (bytes != 1 && bytes != 2 && bytes != 4 && bytes != 8) ||
            (dist != ::StoreDist::norm && dist != ::StoreDist::mask_pack))
            return emitOpError("MaskSSA UPDATE store requires aligned norm|mask_pack on b8/b16/b32/b64 UB");
        if (failed(verifyUpdateStride(getOperation(), getPostUpdateStride(), /*allowZero=*/true)))
            return mlir::failure();
        return verifyUpdatePtr(getOperation(), getNextPtr(), destElem);
    }
    auto sourceVec = mlir::cast<VectorSSAType>(getSource().getType());
    mlir::Type srcElem = sourceVec.getElementType();
    if (srcElem != destElem)
        return emitOpError("store_update source and destination element types must match");
    if (dist == ::StoreDist::mask_pack)
        return emitOpError("mask_pack requires a MaskSSA source");
    if (getStoreDist() && getBlockStride())
        return emitOpError("store_dist is mutually exclusive with block_stride");
    if (int64_t distBytes = getIntlvWidth(dist)) {
        if (getMask())
            return emitOpError("predicate mask is not supported with intlv store_dist");
        if (failed(verifyDualUpdate(
                getOperation(), getDest(), distBytes, destElem, sourceVec, getSource2(), getPostUpdateStride())))
            return mlir::failure();
    } else if (getSource2()) {
        return emitOpError("second vector source requires an INTLV store_dist");
    } else if (dist != ::StoreDist::norm) {
        if (!getPackedStorePredicateGeometry(dist, srcElem, destElem))
            return emitOpError("store_update distribution does not match the element widths");
        if (isFirstElementStore(dist) && getMask())
            return emitOpError("predicate mask is not supported with first_element store_dist");
    }
    if (failed(verifyOptionalBlockStride(getOperation(), getBlockStride())))
        return mlir::failure();
    if (getBlockStride()) {
        if (failed(verifyDataBlockUpdateStride(getOperation(), getPostUpdateStride())))
            return mlir::failure();
    } else if (failed(verifyUpdateStride(getOperation(), getPostUpdateStride(), /*allowZero=*/true))) {
        return mlir::failure();
    }
    if (failed(verifyUpdatePtr(getOperation(), getNextPtr(), destElem)))
        return mlir::failure();
    return verifyMaskMatchesVector(getOperation(), getMask(), sourceVec);
}

static mlir::LogicalResult verifyUnalignUbTensor(mlir::Operation* op, mlir::Value tensor, llvm::StringRef name)
{
    if (!hasEnclosingRegion<VecFuncOp>(op))
        return op->emitOpError("must be nested inside a tla.vec.func region");
    auto tensorType = mlir::dyn_cast<TlaTensorType>(tensor.getType());
    if (!tensorType)
        return op->emitOpError() << name << " must be !tla.tensor";
    if (tensorType.getPtr().getAddrspace() != AddressSpace::ub)
        return op->emitOpError() << name << " !tla.tensor must be in ub address space";
    return mlir::success();
}

static mlir::LogicalResult verifyUnalignDualVectors(mlir::Operation* op, VectorSSAType first, mlir::Value second)
{
    auto elemBytes = elementStorageBytes(first.getElementType());
    if (elemBytes != 1 && elemBytes != 2 && elemBytes != 4 && elemBytes != 8)
        return op->emitOpError("dual unaligned UPDATE requires b8/b16/b32/b64 storage");
    if (second.getType() != first || first.getValidLanes() != 256 / elemBytes)
        return op->emitOpError("dual unaligned UPDATE requires two identical full VL vectors");
    return mlir::success();
}

mlir::LogicalResult LoadUnalignUpdateOp::verify()
{
    if (failed(verifyAddrMode(getOperation(), getSource())))
        return mlir::failure();
    if (failed(verifyUnalignUbTensor(getOperation(), getSource(), "source")))
        return mlir::failure();
    if (auto wide = mlir::dyn_cast<VectorSSAx2Type>(getResult().getType())) {
        if (!wide.getElementType().isInteger(64) || getResult2())
            return emitOpError("double-VL unaligned UPDATE requires one 64-bit integer register pair");
        if (failed(verifyVectorX2Tile(getOperation(), getSource(), wide)) ||
            failed(verifyUnalignUpdateStride(
                getOperation(), getPostUpdateStride(), wide.getElementType(), /*dual=*/true, /*allowZero=*/true)))
            return mlir::failure();
        return verifyUpdatePtr(getOperation(), getNextPtr(), wide.getElementType());
    }
    auto resultVec = mlir::dyn_cast<VectorSSAType>(getResult().getType());
    if (!resultVec)
        return emitOpError("result must be !tla.vector");
    auto sourceType = mlir::cast<TlaTensorType>(getSource().getType());
    mlir::Type elemType = sourceType.getPtr().getPointee();
    if (resultVec.getElementType() != elemType)
        return emitOpError("load_unalign_update source and result element types must match");
    // Bool UnAlign Load UPDATE: AscendC casts to int8_t (SupportBytes b8).
    if (getResult2() && failed(verifyUnalignDualVectors(getOperation(), resultVec, getResult2())))
        return mlir::failure();
    if (failed(verifyUnalignUpdateStride(
            getOperation(), getPostUpdateStride(), elemType, bool(getResult2()), /*allowZero=*/true)))
        return mlir::failure();
    return verifyUpdatePtr(getOperation(), getNextPtr(), elemType);
}

// UPDATE uses an origin window. Recover known byte offsets from its backing
// pointer, including ptr_add, whose type alone may describe the allocation.
static std::optional<uint64_t> getStaticMaskStoreAddressRemainder(mlir::Value value, uint64_t alignment)
{
    uint64_t byteOffset = 0;
    while (value) {
        if (auto view = value.getDefiningOp<TileViewOp>()) {
            value = view.getSource();
        } else if (auto make = value.getDefiningOp<MakeTensorOp>()) {
            value = make.getPtr();
        } else if (auto like = value.getDefiningOp<MakeTensorLikeOp>()) {
            value = like.getPtr();
        } else if (auto desc = value.getDefiningOp<TensorDescOp>();
                   desc && mlir::isa<PtrType>(desc.getBase().getType())) {
            value = desc.getBase();
        } else if (auto tensorPtr = value.getDefiningOp<TensorPtrOp>()) {
            value = tensorPtr.getSrc();
        } else if (auto recast = value.getDefiningOp<RecastPtrOp>()) {
            value = recast.getSrc();
        } else if (auto add = value.getDefiningOp<PtrAddOp>()) {
            llvm::APInt offset;
            if (!mlir::matchPattern(add.getOffset(), mlir::m_ConstantInt(&offset)))
                return std::nullopt;
            int64_t elemBytes = elementStorageBytes(add.getPtr().getType().getPointee());
            if (elemBytes <= 0)
                return std::nullopt;
            byteOffset += (offset.sextOrTrunc(64).getZExtValue() % alignment) * elemBytes;
            value = add.getPtr();
        } else if (auto ptrFromInt = value.getDefiningOp<IntToPtrOp>()) {
            llvm::APInt address;
            if (!mlir::matchPattern(ptrFromInt.getAddr(), mlir::m_ConstantInt(&address)))
                return std::nullopt;
            return (address.sextOrTrunc(64).getZExtValue() + byteOffset) % alignment;
        } else if (auto ifOp = value.getDefiningOp<mlir::scf::IfOp>()) {
            // Pointer types can retain the allocation alignment after offsets.
            // A branch result only proves the remainder common to both yields.
            unsigned index = mlir::cast<mlir::OpResult>(value).getResultNumber();
            std::optional<uint64_t> remainder;
            for (mlir::Region& region : ifOp->getRegions()) {
                if (!region.hasOneBlock() || !region.front().mightHaveTerminator())
                    return std::nullopt;
                auto yield = mlir::dyn_cast<mlir::scf::YieldOp>(region.front().getTerminator());
                if (!yield || index >= yield.getNumOperands())
                    return std::nullopt;
                auto branchRemainder = getStaticMaskStoreAddressRemainder(yield.getOperand(index), alignment);
                if (!branchRemainder || (remainder && remainder != branchRemainder))
                    return std::nullopt;
                remainder = branchRemainder;
            }
            return (*remainder + byteOffset) % alignment;
        } else {
            // A store fed by a loop-carried window can use the seed on the
            // first iteration, including when the store is in a nested branch.
            // Inspect the seed before relying on the carried type.
            if (auto arg = mlir::dyn_cast<mlir::BlockArgument>(value); arg && arg.getArgNumber() > 0) {
                if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(arg.getOwner()->getParentOp());
                    loop && arg.getArgNumber() <= loop.getInitArgs().size()) {
                    value = loop.getInitArgs()[arg.getArgNumber() - 1];
                    continue;
                }
            }
            auto ptr = mlir::dyn_cast<PtrType>(value.getType());
            if (auto tensor = mlir::dyn_cast<TlaTensorType>(value.getType()))
                ptr = tensor.getPtr();
            if (ptr && ptr.getAlignment() != 0 && ptr.getAlignment() % alignment == 0)
                return byteOffset % alignment;
            return std::nullopt;
        }
    }
    return std::nullopt;
}

mlir::LogicalResult StoreUnalignUpdateOp::verify()
{
    if (failed(verifyAddrMode(getOperation(), getDest())))
        return mlir::failure();
    if (failed(verifyUnalignUbTensor(getOperation(), getDest(), "dest")))
        return mlir::failure();
    auto destType = mlir::cast<TlaTensorType>(getDest().getType());
    mlir::Type elemType = destType.getPtr().getPointee();
    if (auto wide = mlir::dyn_cast<VectorSSAx2Type>(getSource().getType())) {
        if (!wide.getElementType().isInteger(64) || getSource2() || getCompressed())
            return emitOpError("double-VL unaligned UPDATE requires one 64-bit integer register pair");
        if (destType.getPtr().getPointee() != wide.getElementType())
            return emitOpError("requires matching UB destination and register element types");
        llvm::SmallVector<int64_t> stride;
        if (failed(getIndexTreeLeavesForVerify(getOperation(), destType.getLayout().getStride(), stride, "stride")))
            return mlir::failure();
        if (stride.size() != 1 || stride.front() != 1)
            return emitOpError("requires a rank-1 UB tile with unit stride");
        if (failed(verifyUnalignUpdateStride(
                getOperation(), getPostUpdateStride(), elemType, /*dual=*/true, /*allowZero=*/true)))
            return mlir::failure();
        return verifyUpdatePtr(getOperation(), getNextPtr(), elemType);
    }

    if (auto sourceMask = mlir::dyn_cast<MaskSSAType>(getSource().getType())) {
        if (getSource2())
            return emitOpError("unaligned mask store requires a single mask source");
        if (getCompressed())
            return emitOpError("compressed UPDATE requires a vector source");
        auto region = getOperation()->getParentOfType<VecFuncOp>();
        if (auto mode = region->getAttrOfType<mlir::StringAttr>("mode");
            mode && !mode.getValue().equals_insensitive("simd"))
            return emitOpError("unaligned mask store requires a SIMD tla.vec.func region");
        int64_t elemBytes = elementStorageBytes(elemType);
        if (elemBytes != 2 && elemBytes != 4)
            return emitOpError("unaligned mask store destination must have b16 or b32 elements");
        constexpr int64_t kVectorRegisterBytes = 256;
        int64_t lanes = kVectorRegisterBytes / elemBytes;
        if (sourceMask.getPhysicalLanes() != lanes)
            return emitOpError("unaligned mask store requires a mask with ") << lanes << " lanes";
        int64_t packedBytes = lanes / 8;
        llvm::APInt stride;
        if (!mlir::matchPattern(getPostUpdateStride(), mlir::m_ConstantInt(&stride)) ||
            stride != packedBytes / elemBytes)
            return emitOpError("unaligned mask store requires a constant post_update_stride of ")
                   << packedBytes / elemBytes << " elements";
        if (auto remainder = getStaticMaskStoreAddressRemainder(getDest(), packedBytes); remainder && *remainder != 0)
            return emitOpError("unaligned mask store requires a ") << packedBytes << "-byte-aligned UB address";
        return verifyUpdatePtr(getOperation(), getNextPtr(), elemType);
    }
    auto sourceVec = mlir::cast<VectorSSAType>(getSource().getType());
    if (sourceVec.getElementType() != elemType)
        return emitOpError("store_unalign_update source and destination element types must match");
    if (getCompressed()) {
        if (getSource2())
            return emitOpError("compressed UPDATE requires a single vector");
        if (isBoolElementType(elemType))
            return emitOpError("compressed UPDATE does not support Bool elements");
    } else {
        if (getSource2() && failed(verifyUnalignDualVectors(getOperation(), sourceVec, getSource2())))
            return mlir::failure();
        if (failed(verifyUnalignUpdateStride(
                getOperation(), getPostUpdateStride(), elemType, bool(getSource2()), /*allowZero=*/true)))
            return mlir::failure();
    }
    return verifyUpdatePtr(getOperation(), getNextPtr(), elemType);
}

static mlir::LogicalResult verifyConstantScalarIndexInBounds(mlir::Operation* op, mlir::Value index, int64_t length)
{
    if (length == mlir::ShapedType::kDynamic)
        return mlir::success();
    auto constantOp = index.getDefiningOp<mlir::arith::ConstantOp>();
    if (!constantOp)
        return mlir::success();
    auto indexAttr = mlir::dyn_cast<mlir::IntegerAttr>(constantOp.getValue());
    if (!indexAttr)
        return mlir::success();
    int64_t constantIndex = indexAttr.getInt();
    if (constantIndex < 0 || constantIndex >= length)
        return op->emitOpError() << "index " << constantIndex << " is out of bounds for length " << length;
    return mlir::success();
}

// Shared checks for the scalar PIPE_S atomics: element address in GM, value and
// result matching the pointee, the v1 type matrix, and placement outside any
// tla.vec.func.
static mlir::LogicalResult verifyScalarAtomicOp(
    mlir::Operation* op, mlir::Value ptr, mlir::Value value, mlir::Value result, bool isExch)
{
    auto ptrType = mlir::dyn_cast<PtrType>(ptr.getType());
    if (!ptrType)
        return op->emitOpError() << "address must be a !tla.ptr, got " << ptr.getType();
    if (ptrType.getAddrspace() != AddressSpace::gm)
        return op->emitOpError() << "scalar PIPE_S atomic operations require a gm pointer, got "
                                 << stringifyAddressSpace(ptrType.getAddrspace());

    mlir::Type elementType = ptrType.getPointee();
    if (value.getType() != elementType)
        return op->emitOpError() << "value type " << value.getType() << " must match the pointer's pointee type "
                                 << elementType;
    if (result.getType() != elementType)
        return op->emitOpError() << "result type " << result.getType() << " must match the pointer's pointee type "
                                 << elementType;

    auto intType = mlir::dyn_cast<mlir::IntegerType>(elementType);
    if (isExch) {
        if (!intType || !intType.isUnsigned() || (intType.getWidth() != 32 && intType.getWidth() != 64))
            return op->emitOpError() << "atomic exch supports only ui32 and ui64, got " << elementType;
    } else {
        bool supported = intType ? (intType.getWidth() == 32 || intType.getWidth() == 64) : elementType.isF32();
        if (!supported)
            return op->emitOpError() << "unsupported atomic add element type " << elementType
                                     << " (expected i32, ui32, i64, ui64 or f32)";
    }

    if (op->getParentOfType<VecFuncOp>())
        return op->emitOpError(
            "scalar PIPE_S atomic operations must not be nested inside a tla.vec.func: "
            "the atom unit runs on PIPE_S");
    return mlir::success();
}

mlir::LogicalResult ArchAtomicAddOp::verify()
{
    return verifyScalarAtomicOp(getOperation(), getPtr(), getValue(), getResult(), /*isExch=*/false);
}

mlir::LogicalResult ArchAtomicExchOp::verify()
{
    return verifyScalarAtomicOp(getOperation(), getPtr(), getValue(), getResult(), /*isExch=*/true);
}

// Scalar PIPE_S atomics. The address is a GM !tla.ptr until tla-lower-ptr
// rewrites it to an i64 byte address; both forms are accepted here. Placement
// allows tla.cube, tla.vector and kernel-top scalar code, and rejects every
// tla.vec.func (SIMD and SIMT).
static mlir::LogicalResult verifyScalarAtomicPlacement(mlir::Operation* op)
{
    if (hasEnclosing<VecFuncOp>(op))
        return op->emitOpError(
            "must not be nested inside tla.vec.func: scalar atomics run on PIPE_S, "
            "and mode=\"simt\" only allows __simt_callee__ calls");
    bool inCube = hasEnclosing<CubeOp>(op);
    bool inVector = hasEnclosing<VectorOp>(op);
    if (inCube && inVector)
        return op->emitOpError("mixed cube/vector placement is unsupported");
    if (!inCube && !inVector && !hasEnclosing<FuncOp>(op) && !isInLoweredFunc(op))
        return op->emitOpError("must be called from kernel scalar code");
    return mlir::success();
}

static mlir::LogicalResult verifyScalarAtomicExtremeElementType(mlir::Operation* op, mlir::Type elementType)
{
    auto intType = mlir::dyn_cast<mlir::IntegerType>(elementType);
    bool supported = elementType.isF32() ||
                     (intType && !intType.isSigned() && (intType.getWidth() == 32 || intType.getWidth() == 64));
    if (!supported)
        return op->emitOpError() << "supports i32, ui32, i64, ui64 and f32, got " << elementType;
    return mlir::success();
}

static mlir::LogicalResult verifyScalarAtomicAddress(mlir::Operation* op, mlir::Value address, mlir::Type elementType)
{
    if (auto ptrType = mlir::dyn_cast<PtrType>(address.getType())) {
        if (ptrType.getAddrspace() != AddressSpace::gm)
            return op->emitOpError() << "requires a gm pointer, got " << stringifyAddressSpace(ptrType.getAddrspace());
        if (ptrType.getPointee() != elementType)
            return op->emitOpError() << "pointer pointee " << ptrType.getPointee() << " must match the value type "
                                     << elementType;
        unsigned need = elementType.isF32() ? 4u : 0u;
        if (auto intType = mlir::dyn_cast<mlir::IntegerType>(elementType))
            need = intType.getWidth() / 8;
        if (need == 0 || ptrType.getAlignment() < need)
            return op->emitOpError() << "requires " << need << "-byte alignment, got " << ptrType.getAlignment();
        return mlir::success();
    }
    if (address.getType().isInteger(64))
        return mlir::success();
    return op->emitOpError() << "address must be !tla.ptr or i64, got " << address.getType();
}

mlir::LogicalResult ArchAtomicCasOp::verify()
{
    if (getCompare().getType() != getValue().getType())
        return emitOpError() << "compare type " << getCompare().getType() << " must match the value type "
                             << getValue().getType();
    mlir::Type elementType = getValue().getType();
    if (mlir::failed(verifyScalarAtomicPlacement(getOperation())))
        return mlir::failure();
    auto intType = mlir::dyn_cast<mlir::IntegerType>(elementType);
    if (!intType || !intType.isUnsigned() || (intType.getWidth() != 32 && intType.getWidth() != 64))
        return emitOpError() << "atomic_cas supports only ui32 and ui64, got " << elementType;
    if (getResult().getType() != elementType)
        return emitOpError() << "result type " << getResult().getType() << " must match the value type " << elementType;
    return verifyScalarAtomicAddress(getOperation(), getPtr(), elementType);
}

static mlir::LogicalResult verifyScalarAtomicResult(mlir::Operation* op, mlir::Type elementType, mlir::Type resultType)
{
    if (resultType != elementType)
        return op->emitOpError() << "result type " << resultType << " must match the value type " << elementType;
    return mlir::success();
}

static mlir::LogicalResult verifyScalarAtomicExtremeOp(
    mlir::Operation* op, mlir::Value ptr, mlir::Value value, mlir::Value result)
{
    mlir::Type elementType = value.getType();
    if (mlir::failed(verifyScalarAtomicPlacement(op)) ||
        mlir::failed(verifyScalarAtomicExtremeElementType(op, elementType)) ||
        mlir::failed(verifyScalarAtomicResult(op, elementType, result.getType())) ||
        mlir::failed(verifyScalarAtomicAddress(op, ptr, elementType)))
        return mlir::failure();
    return mlir::success();
}

mlir::LogicalResult ArchAtomicMaxOp::verify()
{
    return verifyScalarAtomicExtremeOp(getOperation(), getPtr(), getValue(), getResult());
}

mlir::LogicalResult ArchAtomicMinOp::verify()
{
    return verifyScalarAtomicExtremeOp(getOperation(), getPtr(), getValue(), getResult());
}

mlir::LogicalResult BitwiseNotOp::verify()
{
    if (!hasEnclosingRegion<VecFuncOp>(getOperation()))
        return emitOpError("must be nested inside a tla.vec.func region");

    if (auto wide = mlir::dyn_cast<VectorSSAx2Type>(getOperand().getType())) {
        if (getResult().getType() != wide)
            return emitOpError("double-VL bitwise not requires a matching result");
        return verifyIntegerVectorX2Mask(getOperation(), getMask(), wide);
    }
    if (mlir::isa<VectorSSAx2Type>(getResult().getType()))
        return emitOpError("double-VL result requires a double-VL operand");
    auto operandVector = mlir::dyn_cast<VectorSSAType>(getOperand().getType());
    auto resultVector = mlir::dyn_cast<VectorSSAType>(getResult().getType());
    bool operandIsVector = static_cast<bool>(operandVector);
    bool resultIsVector = static_cast<bool>(resultVector);
    if (operandIsVector != resultIsVector)
        return emitOpError("requires operand and result to have the same !tla.vector or !tla.mask category");

    if (operandIsVector) {
        if (operandVector.getElementType() != resultVector.getElementType())
            return emitOpError("requires !tla.vector operand and result to have identical element types");
        return verifyMaskMatchesVector(getOperation(), getMask(), operandVector);
    }

    auto operandMask = mlir::cast<MaskSSAType>(getOperand().getType());
    auto resultMask = mlir::cast<MaskSSAType>(getResult().getType());
    if (resultMask != operandMask)
        return emitOpError("requires MaskSSA operand and result to have identical types");
    if (getMask() && getMask().getType() != operandMask)
        return emitOpError("requires optional mask to have the same MaskSSA type as operand");
    return mlir::success();
}

template <typename OpTy>
static mlir::LogicalResult verifyBitwiseBinaryOp(OpTy op)
{
    if (!hasEnclosingRegion<VecFuncOp>(op.getOperation()))
        return op.emitOpError("must be nested inside a tla.vec.func region");

    if (auto wide = mlir::dyn_cast<VectorSSAx2Type>(op.getLhs().getType())) {
        if (op.getRhs().getType() != wide || op.getResult().getType() != wide)
            return op.emitOpError("double-VL bitwise operations require matching operands and result");
        return verifyIntegerVectorX2Mask(op.getOperation(), op.getMask(), wide);
    }
    if (mlir::isa<VectorSSAx2Type>(op.getRhs().getType()) || mlir::isa<VectorSSAx2Type>(op.getResult().getType()))
        return op.emitOpError("double-VL bitwise operations require matching operands and result");
    auto lhsVector = mlir::dyn_cast<VectorSSAType>(op.getLhs().getType());
    auto rhsVector = mlir::dyn_cast<VectorSSAType>(op.getRhs().getType());
    auto resultVector = mlir::dyn_cast<VectorSSAType>(op.getResult().getType());
    bool lhsIsVector = static_cast<bool>(lhsVector);
    bool rhsIsVector = static_cast<bool>(rhsVector);
    bool resultIsVector = static_cast<bool>(resultVector);
    if (lhsIsVector != rhsIsVector || lhsIsVector != resultIsVector)
        return op.emitOpError("requires lhs, rhs, and result to have the same !tla.vector or !tla.mask category");

    if (lhsIsVector) {
        mlir::Type lhsElementType = lhsVector.getElementType();
        if (rhsVector.getElementType() != lhsElementType || resultVector.getElementType() != lhsElementType)
            return op.emitOpError("requires !tla.vector lhs, rhs, and result to have identical element types");
        return verifyMaskMatchesVector(op.getOperation(), op.getMask(), lhsVector);
    }

    auto lhsMask = mlir::cast<MaskSSAType>(op.getLhs().getType());
    auto rhsMask = mlir::cast<MaskSSAType>(op.getRhs().getType());
    auto resultMask = mlir::cast<MaskSSAType>(op.getResult().getType());
    if (rhsMask != lhsMask || resultMask != lhsMask)
        return op.emitOpError("requires MaskSSA lhs, rhs, and result to have identical types");
    if (op.getMask() && op.getMask().getType() != lhsMask)
        return op.emitOpError("requires optional mask to have the same MaskSSA type as operands");
    return mlir::success();
}

mlir::LogicalResult BitwiseAndOp::verify()
{
    return verifyBitwiseBinaryOp(*this);
}

mlir::LogicalResult BitwiseOrOp::verify()
{
    return verifyBitwiseBinaryOp(*this);
}

mlir::LogicalResult BitwiseXorOp::verify()
{
    return verifyBitwiseBinaryOp(*this);
}

mlir::LogicalResult ArangeOp::verify()
{
    if (!hasEnclosingRegion<VecFuncOp>(getOperation()))
        return emitOpError("must be nested inside a tla.vec.func region");
    auto order = getOrderAttr().getValue();
    if (order != "increase" && order != "decrease")
        return emitOpError("unsupported arange order '") << order << "'; expected 'increase' or 'decrease'";
    auto resultType = mlir::dyn_cast<VectorSSAType>(getResult().getType());
    if (auto wide = mlir::dyn_cast<VectorSSAx2Type>(getResult().getType())) {
        if (!wide.getElementType().isSignlessInteger(64) || !getStart().getType().isSignlessInteger(64))
            return emitOpError("double-VL arange requires an Int64 base and result");
        return mlir::success();
    }
    if (!resultType)
        return emitOpError("result must be a tla.vector type");
    mlir::Type elementType = resultType.getElementType();
    mlir::Type expectedStartType;
    if (auto intType = mlir::dyn_cast<mlir::IntegerType>(elementType)) {
        auto width = intType.getWidth();
        if (width != 8 && width != 16 && width != 32 && width != 64)
            return emitOpError("unsupported arange element type ") << elementType;
        expectedStartType = elementType;
    } else if (mlir::isa<mlir::Float16Type>(elementType)) {
        // Floating-point lanes are built from an integral lane sequence, so the
        // start operand keeps the matching integer width.
        expectedStartType = mlir::IntegerType::get(getContext(), 16);
    } else if (mlir::isa<mlir::Float32Type>(elementType)) {
        expectedStartType = mlir::IntegerType::get(getContext(), 32);
    } else {
        return emitOpError("unsupported arange element type ") << elementType;
    }
    if (getStart().getType() != expectedStartType)
        return emitOpError("start type ") << getStart().getType() << " does not match the " << expectedStartType
                                          << " lane base required for element type " << elementType;
    if (mlir::isa<mlir::Float16Type, mlir::Float32Type>(elementType) &&
        !getStart().getDefiningOp<mlir::arith::ConstantOp>())
        return emitOpError("floating-point arange requires a constant start");
    return mlir::success();
}

mlir::LogicalResult FlagOp::verify()
{
    int64_t id = getId();
    if (id < -1 || id > 7)
        return emitOpError("id must be -1 or in range 0..7");
    return mlir::success();
}

// Trap terminates the core from scalar code. Inside tla.vec.func it has no
// supported lowering, so reject it at the placement rather than fail later while
// outlining the vector region. The message names the way out: the condition has
// to be decided before the region is entered.
mlir::LogicalResult TrapOp::verify()
{
    if (hasEnclosing<VecFuncOp>(getOperation()))
        return emitOpError("requires scalar code outside tla.vec.func; hoist the check out of the region");
    return mlir::success();
}

// Synchronization/mutex/barrier ops must live inside a tla.cube or tla.vector
mlir::LogicalResult GetSystemCycleOp::verify()
{
    if (hasEnclosing<VecFuncOp>(getOperation()))
        return emitOpError("must execute on Scalar outside tla.vec.func");
    if (!hasEnclosingRegion<CubeOp>(getOperation()) && !hasEnclosingRegion<VectorOp>(getOperation()))
        return emitOpError("must be nested inside a tla.cube or tla.vector region");
    return mlir::success();
}

// region (either core-kind region; not the func-level scope).
#define TLA_VERIFY_IN_CUBE_OR_VECTOR(OpTy)                                                                \
    mlir::LogicalResult OpTy::verify()                                                                    \
    {                                                                                                     \
        if (!hasEnclosingRegion<CubeOp>(getOperation()) && !hasEnclosingRegion<VectorOp>(getOperation())) \
            return emitOpError("must be nested inside a tla.cube or tla.vector region");                  \
        return mlir::success();                                                                           \
    }

TLA_VERIFY_IN_CUBE_OR_VECTOR(SetFlagOp)
TLA_VERIFY_IN_CUBE_OR_VECTOR(WaitFlagOp)
TLA_VERIFY_IN_CUBE_OR_VECTOR(MutexLockOp)
TLA_VERIFY_IN_CUBE_OR_VECTOR(MutexUnlockOp)
TLA_VERIFY_IN_CUBE_OR_VECTOR(PipeBarrierOp)

#undef TLA_VERIFY_IN_CUBE_OR_VECTOR

mlir::LogicalResult NopOp::verify()
{
    if (hasEnclosing<VecFuncOp>(getOperation()))
        return emitOpError("must not be nested inside a tla.vec.func region; move the call outside the region");
    if (!hasEnclosingRegion<CubeOp>(getOperation()) && !hasEnclosingRegion<VectorOp>(getOperation()))
        return emitOpError("must be nested inside a tla.cube or tla.vector region");
    return mlir::success();
}

// Look up ``tla.core_ratio`` on the enclosing entry func (tla.func / func.func).
// Returns the AIV half of the ratio when present; otherwise nullopt (legacy
// default allows aiv_id in {0,1}).
static std::optional<int64_t> getEnclosingMixAivRatio(mlir::Operation* op)
{
    for (mlir::Operation* parent = op->getParentOp(); parent; parent = parent->getParentOp()) {
        auto attr = parent->getAttrOfType<mlir::DenseI64ArrayAttr>("tla.core_ratio");
        if (attr && attr.size() == 2)
            return attr[1];
        if (mlir::isa<mlir::func::FuncOp, FuncOp>(parent))
            break;
    }
    return std::nullopt;
}

template <typename OpTy>
static mlir::LogicalResult verifyCrossCoreFlagOp(OpTy op)
{
    if (!hasEnclosingRegion<CubeOp>(op.getOperation()) && !hasEnclosingRegion<VectorOp>(op.getOperation()))
        return op.emitOpError("must be nested inside a tla.cube or tla.vector region");
    auto flagType = mlir::cast<CrossFlagType>(op.getFlag().getType());
    auto aivIdAttr = op->template getAttrOfType<mlir::IntegerAttr>("aiv_id");
    if (flagType.getMode() == 4) {
        std::optional<int64_t> aivRatio = getEnclosingMixAivRatio(op.getOperation());
        if (aivRatio && *aivRatio == 1) {
            if (!aivIdAttr || aivIdAttr.getInt() != 0)
                return op.emitOpError("core_ratio [1, 1] requires aiv_id to be the compile-time integer 0");
        } else if (!aivIdAttr || (aivIdAttr.getInt() != 0 && aivIdAttr.getInt() != 1)) {
            return op.emitOpError("mode 4 requires aiv_id to be the compile-time integer 0 or 1");
        }
    } else if (aivIdAttr) {
        return op.emitOpError("aiv_id is only valid for mode 4 cross flags");
    }
    return mlir::success();
}

mlir::LogicalResult CrossCoreSetFlagOp::verify()
{
    return verifyCrossCoreFlagOp(*this);
}

mlir::LogicalResult CrossCoreWaitFlagOp::verify()
{
    return verifyCrossCoreFlagOp(*this);
}

mlir::LogicalResult LocalMemBarOp::verify()
{
    auto kind = getBarrierKind();
    if (kind < 0 || kind > 11)
        return emitOpError("barrier_kind ") << kind << " is out of range [0, 11]";
    if (!hasEnclosingRegion<CubeOp>(getOperation()) && !hasEnclosingRegion<VectorOp>(getOperation()))
        return emitOpError("must be nested inside a tla.cube or tla.vector region");
    return mlir::success();
}

mlir::LogicalResult DataSyncBarrierOp::verify()
{
    if ((*this)->getParentOfType<VecFuncOp>())
        return emitOpError("must not be nested inside a tla.vec.func region; move the barrier outside the region");
    // Lexical check only: the op is re-verified after tla-lower-func moves it
    // into func.func, where the tla.cube wrapper is legitimately gone and
    // hasEnclosingRegion would report every lowered func as a cube.
    if (getDomain() == DsbTarget::ub && hasEnclosing<CubeOp>(getOperation()))
        return emitOpError(
            "ub domain is not issued on AIC; use gm, gm_ub or seq inside tla.cube, or move the barrier into "
            "tla.vector");
    return mlir::success();
}

static mlir::LogicalResult verifyL12UBCopy(CopyOp op, TlaTensorType src, TlaTensorType dst)
{
    auto srcLayout = src.getLayout(), dstLayout = dst.getLayout();
    const auto srcTag = srcLayout.getLayoutTag(), dstTag = dstLayout.getLayoutTag();
    const bool vector = srcTag == LayoutTag::VectorLayout;
    const bool row = srcTag == LayoutTag::RowMajor;
    const bool linear = vector || row;
    const bool mxA = srcTag == LayoutTag::zZMxScale, mxB = srcTag == LayoutTag::nNMxScale;
    const bool compact = dstTag == LayoutTag::zNUnAlign;
    const bool supportedPair = srcTag == LayoutTag::zN ?
                                   dstTag == LayoutTag::RowMajor || dstTag == LayoutTag::zN || compact :
                                   (linear || mxA || mxB) && srcTag == dstTag;
    if (!supportedPair)
        return op.emitOpError("unsupported L1 to UB layout pair");

    auto elem = src.getPtr().getPointee();
    const bool packed = isPackedFp4Type(elem);
    const bool compactType = elem.isF32() || elem.isF16() || elem.isBF16() || elem.isSignlessInteger(8) ||
                             elem.isFloat8E4M3FN() || elem.isFloat8E5M2() || mlir::isa<HiFloat8Type>(elem);
    const bool matrixType = compactType || packed || isBoolElementType(elem) || elem.isUnsignedInteger(8) ||
                            elem.isSignlessInteger(16) || elem.isUnsignedInteger(16) || elem.isSignlessInteger(32) ||
                            elem.isUnsignedInteger(32);
    const bool scaleType = mlir::isa<Float8E8M0Type>(elem);
    if (elem != dst.getPtr().getPointee() ||
        !(mxA || mxB ? scaleType : (compact ? compactType : matrixType || (linear && scaleType))))
        return op.emitOpError("L1 to UB requires matching element types supported by the layout pair");

    constexpr int64_t dynamic = mlir::ShapedType::kDynamic;
    auto origin = srcLayout.getOrigin().getTree(), dstOrigin = dstLayout.getOrigin().getTree();
    const unsigned rank = vector ? 1 : 2;
    if (origin.size() != rank || dstOrigin.size() != rank ||
        (!vector && failed(mlir::verifyCompatibleShape(origin, dstOrigin))))
        return op.emitOpError(
            vector ? "L1 to UB vectors require rank-one extents" : "L1 to UB requires matching matrix extents");
    if (vector && origin.back() != dynamic && dstOrigin.back() != dynamic && dstOrigin.back() < origin.back())
        return op.emitOpError("L1 to UB destination vector must cover the source length");
    if (llvm::is_contained(origin, 0))
        return mlir::success();

    constexpr int64_t fractalRows = 16;
    const int64_t elemBits = packed ? 4 : elementStorageBits(elem);
    const int64_t blockElements = 8 * kDataBlockBytes / elemBits;
    const int64_t rowAlignment = mxA ? fractalRows : mxB ? 2 : 1;
    const int64_t colAlignment = mxA ? 2 : mxB ? fractalRows : blockElements;
    const auto aligned = [&](int64_t value, int64_t alignment) { return value == dynamic || value % alignment == 0; };
    for (auto [value, tensor] : {std::pair{op.getSrc(), src}, std::pair{op.getDst(), dst}}) {
        auto coord = tensor.getCoord().getTree();
        if (coord.size() != rank)
            return op.emitOpError("L1 to UB view coordinates must match the layout rank");
        auto tag = tensor.getLayout().getLayoutTag();
        if (tag == LayoutTag::VectorLayout || tag == LayoutTag::RowMajor) {
            if (coord.back() == dynamic)
                continue;
            // A valid RowMajor pitch contributes whole blocks to the address.
            const int64_t offsetBits = (coord.back() % blockElements) * elemBits;
            auto backing = resolveTensorBacking(value);
            auto base = succeeded(backing) ? getPointerBlockResidue(*backing) : std::nullopt;
            if (offsetBits % 8 != 0 || (base && (*base + offsetBits / 8) % kDataBlockBytes != 0))
                return op.emitOpError("L1 to UB effective view address must be 32-byte aligned");
        } else if (!aligned(coord.back(), colAlignment) || !aligned(coord.front(), rowAlignment)) {
            return op.emitOpError("L1 to UB view must start on a block boundary");
        }
    }

    const auto validStrides = [&](LayoutType layout, llvm::SmallVectorImpl<int64_t>& strides) {
        auto tree = layout.getStride().getTree();
        const auto tag = layout.getLayoutTag();
        if (tag == LayoutTag::VectorLayout || tag == LayoutTag::RowMajor) {
            strides.append(tree.begin(), tree.end());
            return tree.size() == (tag == LayoutTag::VectorLayout ? 1u : 2u) && tree.back() == 1;
        }
        if (failed(getTlaIndexTreeLeaves(tree, strides)) || strides.size() != 4)
            return false;
        if (mxA)
            return strides[0] == 2 && strides[2] == 1 && strides[3] == blockElements;
        if (mxB)
            return strides[0] == 1 && strides[1] == blockElements && strides[2] == 2;
        return strides[0] == blockElements && strides[2] == 1 &&
               (tag == LayoutTag::zNUnAlign || strides[1] == fractalRows * blockElements);
    };
    llvm::SmallVector<int64_t, 4> srcStrides, dstStrides;
    if (!validStrides(srcLayout, srcStrides) || !validStrides(dstLayout, dstStrides))
        return op.emitOpError("L1 to UB requires standard inner strides for the layout pair");

    constexpr int64_t maxBlockCount = 4095;
    constexpr int64_t maxBlockField = 65535;
    const auto fitsBlockField = [&](int64_t elements) {
        return elements == dynamic || (elements % blockElements == 0 && elements / blockElements <= maxBlockField);
    };
    const int64_t width = row && origin.back() == dynamic ? dstOrigin.back() : origin.back();
    if (linear && !fitsBlockField(width))
        return op.emitOpError("L1 to UB source length or row width must fit the 32-byte block encoding");
    if (vector)
        return mlir::success();

    const unsigned fractalPitchIndex = mxA ? 1 : 3;
    const int64_t srcPitch = srcStrides[row ? 0 : fractalPitchIndex];
    const int64_t dstPitch = dstStrides[dstTag == LayoutTag::RowMajor ? 0 : fractalPitchIndex];
    const int64_t minPitch = row ? width : 1;
    const auto validPitch = [&](int64_t pitch) {
        return pitch == dynamic || (pitch >= minPitch && aligned(pitch, blockElements));
    };
    if (!validPitch(srcPitch) || !validPitch(dstPitch))
        return op.emitOpError(
            row ? "L1 to UB row pitches must cover the row width and align to 32 bytes" :
                  "L1 to UB requires pitches in 32-byte units");

    const int64_t rows = origin.front() == dynamic ? dstOrigin.front() : origin.front();
    if (!row || width == dynamic || rows == 1)
        return mlir::success();
    const int64_t srcGap = srcPitch == dynamic ? dynamic : srcPitch - width;
    const int64_t dstGap = dstPitch == dynamic ? dynamic : dstPitch - width;
    if (!fitsBlockField(srcGap) || !fitsBlockField(dstGap) ||
        (rows != dynamic && rows > maxBlockCount && (srcGap > 0 || dstGap > 0)))
        return op.emitOpError("L1 to UB row count and gaps must fit the block encoding");
    if (rows > maxBlockCount && srcGap == 0 && dstGap == 0 && width / blockElements > maxBlockField / rows)
        return op.emitOpError("L1 to UB contiguous size must fit the block encoding");
    return mlir::success();
}

static mlir::LogicalResult verifyL12BiasCopy(CopyOp op, TlaTensorType src, TlaTensorType dst)
{
    auto srcLayout = src.getLayout();
    auto dstLayout = dst.getLayout();
    if (srcLayout.getLayoutTag() == LayoutTag::VectorLayout && dstLayout.getLayoutTag() == LayoutTag::VectorLayout)
        return mlir::success();
    if (srcLayout.getLayoutTag() != LayoutTag::RowMajor || dstLayout.getLayoutTag() != LayoutTag::RowMajor)
        return op.emitOpError("L1 to BiasTable requires matching VectorLayout or RowMajor views");

    const auto srcElem = src.getPtr().getPointee();
    const auto dstElem = dst.getPtr().getPointee();
    if (!((srcElem == dstElem && srcElem.isSignlessInteger(32)) ||
          (dstElem.isF32() && (srcElem.isF32() || srcElem.isF16() || srcElem.isBF16()))))
        return op.emitOpError("unsupported L1 to BiasTable element types");

    const auto origin = srcLayout.getOrigin().getTree();
    const auto dstOrigin = dstLayout.getOrigin().getTree();
    const auto srcStrides = srcLayout.getStride().getTree();
    const auto dstStrides = dstLayout.getStride().getTree();
    const auto dynamic = mlir::ShapedType::kDynamic;
    if (origin.size() != 2 || failed(mlir::verifyCompatibleShape(origin, dstOrigin)) || srcStrides.size() != 2 ||
        dstStrides.size() != 2 || srcStrides[1] != 1 || dstStrides[1] != 1)
        return op.emitOpError("L1 to BiasTable RowMajor requires matching extents and unit inner strides");

    const int64_t rows = origin[0] == dynamic ? dstOrigin[0] : origin[0];
    const int64_t width = origin[1] == dynamic ? dstOrigin[1] : origin[1];
    if (rows == 0 || width == 0)
        return mlir::success();
    const int64_t srcPitch = srcStrides[0], dstPitch = dstStrides[0];
    if (width != dynamic && ((srcPitch != dynamic && srcPitch < width) || (dstPitch != dynamic && dstPitch < width)))
        return op.emitOpError("L1 to BiasTable row pitches must cover the row width");

    constexpr int64_t blockBytes = 32;
    constexpr int64_t maxBlockCount = 4095;
    constexpr int64_t maxBlockField = 65535;
    const int64_t srcBlockElems = blockBytes / elementStorageBytes(srcElem);
    const int64_t dstBlockElems = blockBytes / elementStorageBytes(dstElem);
    const auto isAligned = [&](TlaTensorType tensor, int64_t pitch, int64_t alignment) {
        auto coord = tensor.getCoord().getTree();
        if (coord.size() != 2)
            return false;
        if (coord[0] == dynamic || coord[1] == dynamic || (pitch == dynamic && coord[0] % alignment != 0))
            return true;
        return ((coord[0] % alignment) * (pitch % alignment) + coord[1] % alignment) % alignment == 0;
    };
    if (!isAligned(src, srcPitch, srcBlockElems) || !isAligned(dst, dstPitch, 2 * dstBlockElems))
        return op.emitOpError(
            "L1 to BiasTable view offsets require a 32-byte source and 64-byte destination alignment");

    // At runtime the caller ensures that the selected contiguous or gapped
    // transfer fits the hardware fields. Check the static portions here.
    if (rows == dynamic || width == dynamic)
        return mlir::success();
    if (rows == 1 || (srcPitch == width && dstPitch == width)) {
        if (width > maxBlockField * srcBlockElems / rows || rows * width % (2 * srcBlockElems) != 0)
            return op.emitOpError(
                "L1 to BiasTable contiguous source length must be a multiple of 64 bytes and fit "
                "the 32-byte block encoding");
        return mlir::success();
    }

    const bool hasKnownGap = (srcPitch != dynamic && srcPitch != width) || (dstPitch != dynamic && dstPitch != width);
    if (!hasKnownGap)
        return mlir::success();

    const int64_t srcGap = srcPitch == dynamic ? dynamic : srcPitch - width;
    const int64_t dstGap = dstPitch == dynamic ? dynamic : dstPitch - width;
    const auto fitsField = [&](int64_t amount, int64_t blockElems) {
        return amount == dynamic || (amount % blockElems == 0 && amount / blockElems <= maxBlockField);
    };
    if (rows > maxBlockCount || width % (2 * srcBlockElems) || !fitsField(width, srcBlockElems) ||
        !fitsField(srcGap, srcBlockElems) || !fitsField(dstGap, dstBlockElems))
        return op.emitOpError("L1 to BiasTable row count, width and gaps must fit the 32-byte block encoding");
    // The BiasTable DMA requires an even destination gap in 32-byte blocks,
    // including for widening copies.
    if (dstGap != dynamic && dstGap % (2 * dstBlockElems))
        return op.emitOpError("L1 to BiasTable requires a 64-byte destination gap multiple");
    return mlir::success();
}

static std::optional<int64_t> getContiguousRankOneSize(TlaTensorType tensor, llvm::ArrayRef<int64_t> origin)
{
    auto layout = tensor.getLayout();
    llvm::SmallVector<int64_t, 1> shape, stride;
    if (layout.getLayoutTag() != LayoutTag::RowMajor || origin.size() != 1 || origin.front() < 0 ||
        mlir::failed(getTlaIndexTreeLeaves(layout.getShape().getTree(), shape)) || shape.size() != 1 ||
        shape.front() < origin.front() || mlir::failed(getTlaIndexTreeLeaves(layout.getStride().getTree(), stride)) ||
        stride.size() != 1 || stride.front() != 1)
        return std::nullopt;
    return shape.front();
}

mlir::LogicalResult ComplexComponentViewOp::verify()
{
    auto source = getSource().getType();
    auto result = getResult().getType();
    auto srcPtr = source.getPtr();
    auto dstPtr = result.getPtr();
    auto component = getComplexComponentType(srcPtr.getPointee());
    bool packed = dstPtr.getPointee().isUnsignedInteger(getBitSizeOfFixedWidthScalarType(srcPtr.getPointee()));
    if (!component || (!packed && component != dstPtr.getPointee()) || srcPtr.getAddrspace() != dstPtr.getAddrspace() ||
        srcPtr.getAlignment() != dstPtr.getAlignment())
        return emitOpError("requires the component type or unsigned carrier with matching address space and alignment");
    if (packed) {
        if (source.getLayout() != result.getLayout() || source.getCoord() != result.getCoord())
            return emitOpError("requires unchanged layout and coordinate for a packed view");
        return mlir::success();
    }

    llvm::SmallVector<int64_t, 1> srcOrigin, dstOrigin, srcCoord, dstCoord;
    if (mlir::failed(getTlaIndexTreeLeaves(source.getLayout().getOrigin().getTree(), srcOrigin)) ||
        mlir::failed(getTlaIndexTreeLeaves(result.getLayout().getOrigin().getTree(), dstOrigin)) ||
        mlir::failed(getTlaIndexTreeLeaves(source.getCoord().getTree(), srcCoord)) ||
        mlir::failed(getTlaIndexTreeLeaves(result.getCoord().getTree(), dstCoord)))
        return emitOpError("requires flat rank-1 tensor metadata");
    auto srcSize = getContiguousRankOneSize(source, srcOrigin);
    auto dstSize = getContiguousRankOneSize(result, dstOrigin);
    if (!srcSize || !dstSize || srcCoord.size() != 1 || dstCoord.size() != 1)
        return emitOpError("requires contiguous rank-1 RowMajor views with static extents");

    auto matchesView = [factor = packed ? 1 : 2](int64_t value, int64_t view) {
        if (value == mlir::ShapedType::kDynamic || view == mlir::ShapedType::kDynamic)
            return view == value;
        return view % factor == 0 && view / factor == value;
    };
    if (!matchesView(*srcSize, *dstSize) || !matchesView(srcOrigin[0], dstOrigin[0]) ||
        !matchesView(srcCoord[0], dstCoord[0]))
        return emitOpError("result shape, origin and coordinate must match the view element units");
    return mlir::success();
}

static mlir::LogicalResult verifySmallC0Storage(CopyOp op, mlir::Value tensor, int64_t bytes, int64_t alignment)
{
    auto ptr = mlir::cast<TlaTensorType>(tensor.getType()).getPtr();
    if (!ptr.getAlignment() || ptr.getAlignment() % alignment)
        return op.emitOpError("SmallC0 requires pointer alignment in bytes of ") << alignment;
    auto backing = resolveTensorBacking(tensor);
    if (failed(backing))
        return mlir::success();

    // Follow aliases to the allocation. tensor_ptr keeps the base address,
    // whereas tensor_ptr_with_coord also advances to the start of the view.
    int64_t offset = 0;
    mlir::Value base = *backing;
    while (auto pointer = mlir::dyn_cast<PtrType>(base.getType())) {
        if (auto recast = base.getDefiningOp<RecastPtrOp>()) {
            base = recast.getSrc();
            continue;
        }
        int64_t count = 0;
        if (auto add = base.getDefiningOp<PtrAddOp>()) {
            auto index = getStaticInteger(add.getOffset());
            if (!index)
                return mlir::success();
            count = *index;
            base = add.getPtr();
        } else if (auto alias = base.getDefiningOp<TensorPtrOp>()) {
            auto root = resolveTensorBacking(alias.getSrc());
            if (failed(root))
                return mlir::success();
            base = *root;
            continue;
        } else if (auto view = base.getDefiningOp<TensorPtrWithCoordOp>()) {
            auto type = mlir::dyn_cast<TlaTensorType>(view.getSrc().getType());
            llvm::SmallVector<int64_t, 2> coord, stride;
            if (!type || failed(getTlaIndexTreeLeaves(type.getCoord().getTree(), coord)) ||
                failed(getTlaIndexTreeLeaves(type.getLayout().getStride().getTree(), stride)) ||
                coord.size() != stride.size())
                return op.emitOpError("invalid SmallC0 view offset");
            for (auto [c, s] : llvm::zip_equal(coord, stride)) {
                if (!c || !s)
                    continue;
                if (mlir::ShapedType::isDynamic(c) || mlir::ShapedType::isDynamic(s))
                    return mlir::success();
                int64_t term;
                if (llvm::MulOverflow(c, s, term) || llvm::AddOverflow(count, term, count))
                    return op.emitOpError("invalid SmallC0 view offset");
            }
            auto root = resolveTensorBacking(view.getSrc());
            if (failed(root))
                return mlir::success();
            base = *root;
        } else {
            break;
        }
        auto elem = pointer.getPointee();
        int64_t bits = isPackedFp4Type(elem) ? 4 : elementStorageBits(elem);
        int64_t delta;
        if (bits <= 0 || llvm::MulOverflow(count, bits, delta) || delta % 8 ||
            llvm::AddOverflow(offset, delta / 8, offset))
            return op.emitOpError("invalid SmallC0 byte offset");
    }
    if (auto alloc = base.getDefiningOp<AllocPtrOp>()) {
        int64_t capacity = alloc.getSizeBytesAttr().getInt();
        if (offset < 0 || capacity < bytes || offset > capacity - bytes)
            return op.emitOpError("SmallC0 allocation is too small, required bytes = ") << bytes;
    } else if (auto raw = base.getDefiningOp<IntToPtrOp>()) {
        auto address = getStaticInteger(raw.getAddr());
        if (!address)
            return mlir::success();
        const int64_t capacity = ptr.getAddrspace() == AddressSpace::l1 ? 512 * 1024 : 64 * 1024;
        if (llvm::AddOverflow(offset, *address, offset) || offset < 0 || offset > capacity - bytes)
            return op.emitOpError("SmallC0 address range exceeds the local memory capacity");
    }
    if (offset % alignment)
        return op.emitOpError("SmallC0 address must be aligned to ") << alignment << " bytes";
    return mlir::success();
}

// The compact wrappers consume complete matrices at their base addresses. Check
// both the unpadded shape and the physical layout before discarding the views.
static mlir::LogicalResult verifySmallC0Copy(
    CopyOp op, TlaTensorType src, TlaTensorType dst, llvm::ArrayRef<int64_t> dims)
{
    auto from = src.getLayout().getLayoutTag();
    auto to = dst.getLayout().getLayoutTag();
    auto elem = src.getPtr().getPointee();
    if (elem != dst.getPtr().getPointee() ||
        !isSupportedSmallC0Copy(src.getPtr().getAddrspace(), from, dst.getPtr().getAddrspace(), to, elem))
        return op.emitOpError("unsupported SmallC0 copy route or element type");
    if (op.getParams())
        return op.emitOpError("SmallC0 copy does not accept params");
    if (dims.size() != 2 || src.getLayout().getOrigin() != dst.getLayout().getOrigin())
        return op.emitOpError("SmallC0 requires matching static 2D logical shapes");

    const bool upload = src.getPtr().getAddrspace() == AddressSpace::gm;
    const bool row = (upload ? to : from) == LayoutTag::zNSmallC0;
    const int64_t groups = dims[row ? 0 : 1], extent = dims[row ? 1 : 0];
    const int64_t perUnit = isPackedFp4Type(elem) ? 2 : 1;
    const int64_t unitBytes = isPackedFp4Type(elem) ? 1 : elementStorageBytes(elem);
    const int64_t width = 4 * perUnit;
    if (groups < 1 || groups > 16384 || extent < 1 || extent > width || extent % perUnit)
        return op.emitOpError("SmallC0 requires 1 to 16384 groups of 1 to 4 whole transfer units");

    llvm::SmallVector<int64_t, 4> shape, stride, coord;
    auto readLayout = [&](TlaTensorType tensor) {
        shape.clear();
        stride.clear();
        coord.clear();
        return succeeded(getTlaIndexTreeLeaves(tensor.getLayout().getShape().getTree(), shape)) &&
               succeeded(getTlaIndexTreeLeaves(tensor.getLayout().getStride().getTree(), stride)) &&
               succeeded(getTlaIndexTreeLeaves(tensor.getCoord().getTree(), coord)) && shape.size() == stride.size() &&
               coord == llvm::ArrayRef<int64_t>({0, 0});
    };
    if (!readLayout(upload ? dst : src) || shape.size() != 2 || shape[row ? 0 : 1] != groups ||
        shape[row ? 1 : 0] != width || stride[row ? 0 : 1] != width || stride[row ? 1 : 0] != 1)
        return op.emitOpError("SmallC0 requires a compact L1 layout with zero coordinates");
    const int64_t l1Bytes = (groups * 4 * unitBytes + 31) / 32 * 32;
    if (failed(verifySmallC0Storage(op, upload ? op.getDst() : op.getSrc(), l1Bytes, 32)))
        return mlir::failure();
    if (upload) {
        if (!readLayout(src) || shape != dims || stride[row ? 1 : 0] != 1)
            return op.emitOpError("SmallC0 requires a complete GM matrix with unit inner stride and zero coordinates");
        int64_t pitch = stride[row ? 0 : 1];
        if (pitch < extent || pitch % perUnit || pitch / perUnit > ((1LL << 40) - 1) / unitBytes)
            return op.emitOpError("SmallC0 requires a valid GM pitch in whole transfer units");
        return mlir::success();
    }

    // The L0 destination is an ordinary zN or nZ fractal, including the 512-byte tail.
    const bool a = to == LayoutTag::zN;
    const int64_t c0 = 32 * perUnit / unitBytes;
    const int64_t m = (dims[a ? 0 : 1] + 15) / 16;
    const int64_t k = (dims[a ? 1 : 0] + c0 - 1) / c0;
    const int64_t fractal = 16 * c0;
    if (!readLayout(dst) || shape.size() != 4)
        return op.emitOpError("SmallC0 requires a full L0 fractal layout with zero coordinates");
    if (!a) {
        std::rotate(shape.begin(), shape.begin() + 2, shape.end());
        std::rotate(stride.begin(), stride.begin() + 2, stride.end());
    }
    if (shape != llvm::ArrayRef<int64_t>({16, m, c0, k}) ||
        stride != llvm::ArrayRef<int64_t>({c0, fractal, 1, m * fractal}))
        return op.emitOpError("SmallC0 requires a contiguous L0 fractal layout");
    if (m * k > 128)
        return op.emitOpError("SmallC0 matrix exceeds the 64 KiB L0 operand capacity");
    return verifySmallC0Storage(op, op.getDst(), m * k * 512, 512);
}

static mlir::LogicalResult verifyGmToL1StridedCopy(
    CopyOp op, TlaTensorType src, TlaTensorType dst, llvm::ArrayRef<int64_t> origin)
{
    auto elem = src.getPtr().getPointee();
    if ((!elem.isUnsignedInteger(32) && !elem.isUnsignedInteger(64)) || elem != dst.getPtr().getPointee() ||
        op.getParams())
        return op.emitOpError(
            "strided GM to L1 copy requires matching unsigned 32- or 64-bit elements and no parameters");
    llvm::SmallVector<int64_t, 2> dstOrigin, srcStride, dstStride;
    if (failed(getTlaIndexTreeLeaves(dst.getLayout().getOrigin().getTree(), dstOrigin)) ||
        failed(getTlaIndexTreeLeaves(src.getLayout().getStride().getTree(), srcStride)) ||
        failed(getTlaIndexTreeLeaves(dst.getLayout().getStride().getTree(), dstStride)))
        return op.emitOpError("strided GM to L1 copy requires rank-2 RowMajor views");
    if (origin.size() != 2 || origin != llvm::ArrayRef<int64_t>(dstOrigin) || srcStride.size() != 2 ||
        dstStride.size() != 2 || srcStride[1] != 1 || dstStride[1] != 1)
        return op.emitOpError("strided GM to L1 copy requires matching rank-2 extents and unit inner strides");

    const int64_t blockElements = kDataBlockBytes / elementStorageBytes(elem);
    auto validBlockField = [blockElements](int64_t elements) {
        return elements >= 0 && elements % blockElements == 0 && elements / blockElements <= 65535;
    };
    auto [rows, cols] = std::make_pair(origin[0], origin[1]);
    if (rows < 0 || rows > 4095 || !validBlockField(cols))
        return op.emitOpError(
            "strided GM to L1 copy needs a static row count in [0, 4095] and row length within the 32-byte block "
            "field");
    if (rows > 1 && cols != 0 &&
        (srcStride[0] < cols || dstStride[0] < cols || !validBlockField(srcStride[0] - cols) ||
         !validBlockField(dstStride[0] - cols)))
        return op.emitOpError("strided GM to L1 copy requires static, nonnegative row gaps in 32-byte blocks");

    auto dest = op.getDst();
    if (auto view = dest.getDefiningOp<ComplexComponentViewOp>())
        dest = view.getSource();
    if (auto addr = getTensorBlockResidue(dest); addr && *addr != 0)
        return op.emitOpError("strided GM to L1 copy requires a 32-byte-aligned destination");
    return mlir::success();
}

mlir::LogicalResult CopyL0C2DstParamsOp::verify()
{
    const auto mode = getQuantMode().getQuantMode();
    if (getQuantScale() && mode != QuantMode::PER_TENSOR)
        return emitOpError("quant_scale requires PER_TENSOR");
    if (getQuantOffset() && mode != QuantMode::PER_TENSOR)
        return emitOpError("quant_offset requires PER_TENSOR");
    if (getQuantTensor() && mode != QuantMode::PER_CHANNEL)
        return emitOpError("quant_tensor requires PER_CHANNEL");
    if (mode == QuantMode::PER_TENSOR && !getQuantScale())
        return emitOpError("PER_TENSOR requires quant_scale");
    if (mode == QuantMode::PER_CHANNEL && !getQuantTensor())
        return emitOpError("PER_CHANNEL requires quant_tensor");
    return mlir::success();
}

mlir::LogicalResult CopyOp::verify()
{
    auto srcTy = mlir::dyn_cast<TlaTensorType>(getSrc().getType());
    auto dstTy = mlir::dyn_cast<TlaTensorType>(getDst().getType());
    if (!srcTy || !dstTy)
        return mlir::success(); // Operand type verifier handles malformed tensors.
    AddressSpace src = srcTy.getPtr().getAddrspace();
    AddressSpace dst = dstTy.getPtr().getAddrspace();
    llvm::SmallVector<int64_t, 4> srcOrigin, dstOrigin;
    if (mlir::failed(::tla::getTlaIndexTreeLeaves(srcTy.getLayout().getOrigin().getTree(), srcOrigin)) ||
        mlir::failed(::tla::getTlaIndexTreeLeaves(dstTy.getLayout().getOrigin().getTree(), dstOrigin)))
        return mlir::failure();
    auto atomicModeAttr = getAtomicModeAttr();
    auto srcElement = srcTy.getPtr().getPointee();
    auto dstElement = dstTy.getPtr().getPointee();
    const auto getPackedComplexResidue = [](mlir::Value tensor) -> std::optional<int64_t> {
        auto view = tensor.getDefiningOp<ComplexComponentViewOp>();
        if (!view || !getComplexComponentType(view.getSource().getType().getPtr().getPointee()))
            return std::nullopt;
        if (auto residue = getTensorBlockResidue(view.getSource()))
            return residue;
        // Packed layouts do not expose a linear coordinate/stride formula.
        // Their tensor pointer already carries the effective packed address.
        auto backing = resolveTensorBacking(view.getSource());
        if (mlir::failed(backing))
            return std::nullopt;
        return getPointerBlockResidue(*backing);
    };
    const auto isPackedComplexView = [](mlir::Value tensor) {
        auto view = tensor.getDefiningOp<ComplexComponentViewOp>();
        return view && getComplexComponentType(view.getSource().getType().getPtr().getPointee());
    };
    if (src == AddressSpace::ub && dst == AddressSpace::l1) {
        auto srcResidue = getPackedComplexResidue(getSrc());
        auto dstResidue = getPackedComplexResidue(getDst());
        if ((srcResidue && *srcResidue != 0) || (dstResidue && *dstResidue != 0))
            return emitOpError("complex UB to L1 copy requires both effective tensor addresses to be 32-byte aligned");
        if (isPackedComplexView(getSrc()) && srcOrigin.size() == 2) {
            if (srcOrigin[0] != mlir::ShapedType::kDynamic && srcOrigin[0] > kDataCopyMaxBlockCount)
                return emitOpError("complex UB to L1 copy row count must be at most 4095");

            const int64_t elementBytes = elementStorageBytes(srcTy.getPtr().getPointee());
            const int64_t blockElements = elementBytes > 0 ? kDataBlockBytes / elementBytes : 0;
            if (blockElements > 0 && srcOrigin[1] != mlir::ShapedType::kDynamic &&
                srcTy.getLayout().getLayoutTag() == LayoutTag::RowMajor &&
                (srcOrigin[1] / blockElements + (srcOrigin[1] % blockElements != 0)) > kDataCopyMaxBlockCount)
                return emitOpError("complex UB to L1 copy block count must be at most 4095");
        }
        if (isPackedComplexView(getSrc()) && (srcTy.getLayout().getLayoutTag() == LayoutTag::zN ||
                                              srcTy.getLayout().getLayoutTag() == LayoutTag::zNUnAlign)) {
            llvm::SmallVector<int64_t, 4> shape;
            if (succeeded(getTlaIndexTreeLeaves(srcTy.getLayout().getShape().getTree(), shape)) && shape.size() == 4 &&
                shape[3] != mlir::ShapedType::kDynamic && shape[3] > kDataCopyMaxBlockCount)
                return emitOpError("complex UB to L1 copy block count must be at most 4095");
        }
    }

    if (src == AddressSpace::gm && dst == AddressSpace::l1 && srcTy.getLayout().getLayoutTag() == LayoutTag::RowMajor &&
        dstTy.getLayout().getLayoutTag() == LayoutTag::RowMajor &&
        failed(verifyGmToL1StridedCopy(*this, srcTy, dstTy, srcOrigin)))
        return mlir::failure();
    bool gmUb =
        (src == AddressSpace::gm && dst == AddressSpace::ub) || (src == AddressSpace::ub && dst == AddressSpace::gm);
    if (getComplexComponentType(srcElement) || getComplexComponentType(dstElement)) {
        bool atomic = atomicModeAttr && atomicModeAttr.getAtomicMode() != AtomicMode::none;
        if (!gmUb || getParams() || getCompact() || atomic)
            return emitOpError("complex copy requires GM/UB endpoints and default copy parameters");
        if (srcElement != dstElement)
            return emitOpError("complex copy requires matching complex element types");
        if (!getContiguousRankOneSize(srcTy, srcOrigin) || !getContiguousRankOneSize(dstTy, dstOrigin) ||
            srcOrigin != dstOrigin)
            return emitOpError("complex copy requires contiguous rank-1 RowMajor tiles with matching static extents");
    }
    if ((isSmallC0Layout(srcTy.getLayout().getLayoutTag()) || isSmallC0Layout(dstTy.getLayout().getLayoutTag())) &&
        failed(verifySmallC0Copy(*this, srcTy, dstTy, srcOrigin)))
        return mlir::failure();
    if (src == AddressSpace::ub && dst == AddressSpace::ub) {
        for (auto endpoint : {getSrc(), getDst()}) {
            if (auto view = endpoint.getDefiningOp<ComplexComponentViewOp>()) {
                // The same-width view preserves the address of the complex tile.
                if (auto residue = getTensorBlockResidue(view.getSource()); residue && *residue != 0)
                    return emitOpError("complex UB to UB copy requires 32-byte aligned starting addresses");
            }
        }
    }
    if (gmUb) {
        auto ub = src == AddressSpace::ub ? getSrc() : getDst();
        if (auto view = ub.getDefiningOp<ComplexComponentViewOp>()) {
            // The packed view preserves the byte address of its complex source.
            if (auto address = getTensorBlockResidue(view.getSource()); address && *address != 0)
                return emitOpError("complex copy requires a 32-byte aligned UB starting address");
        }
    }
    if (srcOrigin.size() == 3 || dstOrigin.size() == 3) {
        if (srcOrigin.size() != 3 || dstOrigin.size() != 3 || src != AddressSpace::gm || dst != AddressSpace::l1)
            return emitOpError("batch-matrix copy currently requires two rank-3 GM/L1 tensors");
        auto elem = srcTy.getPtr().getPointee();
        if ((!elem.isFloat8E4M3FN() && !elem.isFloat8E5M2() && !mlir::isa<Float8E8M0Type>(elem)) ||
            elem != dstTy.getPtr().getPointee())
            return emitOpError("batch-matrix copy supports matching FP8 or E8M0 element types");
        if (!isSupportedBatchCopyLayout(srcTy.getLayout().getLayoutTag(), dstTy.getLayout().getLayoutTag(), elem))
            return emitOpError("unsupported batch-matrix copy layout conversion");
        if (srcOrigin[0] != mlir::ShapedType::kDynamic && (srcOrigin[0] < 0 || srcOrigin[0] > 65535))
            return emitOpError("batch count must fit the unsigned 16-bit hardware field");
        llvm::SmallVector<int64_t, 5> srcStride, dstStride;
        if (mlir::failed(getTlaIndexTreeLeaves(srcTy.getLayout().getStride().getTree(), srcStride)) ||
            mlir::failed(getTlaIndexTreeLeaves(dstTy.getLayout().getStride().getTree(), dstStride)))
            return mlir::failure();
        if (dstStride[0] != mlir::ShapedType::kDynamic &&
            (dstStride[0] <= 0 || dstStride[0] % 32 || dstStride[0] / 32 > 65535))
            return emitOpError("destination batch stride must fit the unsigned 16-bit 32-byte-block field");
        if (mlir::isa<Float8E8M0Type>(elem) && srcStride[0] != mlir::ShapedType::kDynamic && srcStride[0] % 2)
            return emitOpError("E8M0 source batch stride must preserve exponent pairs");
        for (size_t i = 0; i < 3; ++i)
            if (srcOrigin[i] != mlir::ShapedType::kDynamic && dstOrigin[i] != mlir::ShapedType::kDynamic &&
                srcOrigin[i] != dstOrigin[i])
                return emitOpError("batch-matrix copy logical extents must match");
    }

    if (src == AddressSpace::l0c && dst == AddressSpace::ub &&
        dstTy.getLayout().getLayoutTag() == LayoutTag::L0Clayout) {
        L0C2UBMode l0c2ubMode = L0C2UBMode::NO_SPLIT_VEC_0;
        if (mlir::Value params = getParams()) {
            if (auto paramsOp = mlir::dyn_cast_or_null<::tla::CopyL0C2DstParamsOp>(params.getDefiningOp()))
                l0c2ubMode = paramsOp.getL0c2ubMode().getL0c2ubMode();
        }
        const int64_t mStep = l0c2ubMode == L0C2UBMode::SPLIT_M ? 32 : 16;
        const int64_t nStep = l0c2ubMode == L0C2UBMode::SPLIT_N ? 32 : 16;
        const std::string nzPrefix = "NZ " + stringifyL0C2UBMode(l0c2ubMode).str() + " requires ";
        if (srcOrigin.size() != 2 || srcOrigin[0] <= 0 || srcOrigin[0] > 65535 || srcOrigin[0] % mStep ||
            srcOrigin[1] <= 0 || srcOrigin[1] > 4095 || srcOrigin[1] % nStep)
            return emitOpError(nzPrefix + "static aligned source extents within the FixPipe size fields");
        int64_t m = srcOrigin[0], n = srcOrigin[1];
        if (dstOrigin != srcOrigin)
            return emitOpError(nzPrefix + "matching full source and destination shapes");

        auto isCompact = [m, n](TlaTensorType tensor) {
            llvm::SmallVector<int64_t, 4> shape, stride, coord;
            auto layout = tensor.getLayout();
            return succeeded(getTlaIndexTreeLeaves(layout.getShape().getTree(), shape)) &&
                   succeeded(getTlaIndexTreeLeaves(layout.getStride().getTree(), stride)) &&
                   succeeded(getTlaIndexTreeLeaves(tensor.getCoord().getTree(), coord)) &&
                   shape == llvm::ArrayRef<int64_t>({16, m / 16, 16, n / 16}) &&
                   stride == llvm::ArrayRef<int64_t>({16, 256, 1, m * 16}) && coord == llvm::ArrayRef<int64_t>({0, 0});
        };
        if (!isCompact(srcTy) || !isCompact(dstTy))
            return emitOpError(nzPrefix + "compact, zero-coordinate L0Clayout tiles");
    }

    if (src == AddressSpace::l0c && dst == AddressSpace::gm && dstTy.getLayout().getLayoutTag() == LayoutTag::zN) {
        const mlir::Type dstElem = dstTy.getPtr().getPointee();
        const bool is8BitDst = dstElem.isSignlessInteger(8) || dstElem.isUnsignedInteger(8);
        if (!dstElem.isF32() && !dstElem.isF16() && !dstElem.isBF16() && !is8BitDst)
            return emitOpError("L0C to GM zN requires an f32, f16, bf16, i8 or u8 destination");
        const unsigned dstBits = dstElem.getIntOrFloatBitWidth();
        const int64_t nStep = dstBits == 32 ? 8 : dstBits == 16 ? 16 : 32;
        if (srcOrigin.size() != 2 || srcOrigin[0] <= 0 || srcOrigin[0] > 65535 || srcOrigin[1] <= 0 ||
            srcOrigin[1] > 4095 || srcOrigin[1] % nStep)
            return emitOpError(
                "L0C to GM zN requires static source extents within the FixPipe size fields and N a multiple of "
                "8 for f32, 16 for 16-bit and 32 for 8-bit destinations");
        int64_t m = srcOrigin[0], n = srcOrigin[1];
        if (mlir::Value params = getParams()) {
            if (auto paramsOp = mlir::dyn_cast_or_null<::tla::CopyL0C2DstParamsOp>(params.getDefiningOp())) {
                const auto quantMode = paramsOp.getQuantMode().getQuantMode();
                if (quantMode == QuantMode::PER_CHANNEL && n > 512)
                    return emitOpError("L0C to GM zN per-channel quant requires N <= 512");
                if (dstBits == 32 && quantMode == QuantMode::NO_QUANT && paramsOp.getUnitFlag() != 0 &&
                    srcTy.getPtr().getPointee().isF32() && dstElem.isF32())
                    return emitOpError("L0C to GM zN f32 output uses the channel split and requires unit_flag = 0");
            }
        }
        llvm::SmallVector<int64_t, 4> dstShapeLeaves, dstStrideLeaves;
        auto dstLayout = dstTy.getLayout();
        const auto isDynamic = [](int64_t leaf) { return leaf == mlir::ShapedType::kDynamic; };
        const bool dstStatic = succeeded(getTlaIndexTreeLeaves(dstLayout.getShape().getTree(), dstShapeLeaves)) &&
                               succeeded(getTlaIndexTreeLeaves(dstLayout.getStride().getTree(), dstStrideLeaves)) &&
                               llvm::none_of(dstOrigin, isDynamic) && llvm::none_of(dstShapeLeaves, isDynamic) &&
                               llvm::none_of(dstStrideLeaves, isDynamic);
        if (!dstStatic)
            return emitOpError(
                "L0C to GM zN requires a static destination layout; build the tile in the kernel over a GM "
                "pointer instead of passing a zN tensor argument");
        if (dstOrigin != srcOrigin)
            return emitOpError("L0C to GM zN requires matching source and destination shapes");

        const int64_t rowsRu = (m + 15) / 16 * 16;
        const int64_t c0 = 256 / dstBits;
        llvm::SmallVector<int64_t, 4> srcShape = {16, (m + 15) / 16, 16, (n + 15) / 16};
        llvm::SmallVector<int64_t, 4> srcStride = {16, 256, 1, rowsRu * 16};
        llvm::SmallVector<int64_t, 4> dstShape = {16, (m + 15) / 16, c0, (n + c0 - 1) / c0};
        llvm::SmallVector<int64_t, 4> dstStride = {c0, 16 * c0, 1, rowsRu * c0};
        auto isCompact = [](TlaTensorType tensor, const llvm::SmallVector<int64_t, 4>& shape,
                            const llvm::SmallVector<int64_t, 4>& stride) {
            llvm::SmallVector<int64_t, 4> gotShape, gotStride, gotCoord;
            auto layout = tensor.getLayout();
            return succeeded(getTlaIndexTreeLeaves(layout.getShape().getTree(), gotShape)) &&
                   succeeded(getTlaIndexTreeLeaves(layout.getStride().getTree(), gotStride)) &&
                   succeeded(getTlaIndexTreeLeaves(tensor.getCoord().getTree(), gotCoord)) &&
                   llvm::ArrayRef<int64_t>(gotShape) == llvm::ArrayRef<int64_t>(shape) &&
                   llvm::ArrayRef<int64_t>(gotStride) == llvm::ArrayRef<int64_t>(stride) &&
                   llvm::ArrayRef<int64_t>(gotCoord) == llvm::ArrayRef<int64_t>({0, 0});
        };
        if (!isCompact(srcTy, srcShape, srcStride) || !isCompact(dstTy, dstShape, dstStride))
            return emitOpError("L0C to GM zN requires compact, zero-coordinate source and destination tiles");
    }

    const bool l1ToUb = src == AddressSpace::l1 && dst == AddressSpace::ub;
    const bool l1ToBias = src == AddressSpace::l1 && dst == AddressSpace::biasbuf;
    if (l1ToUb && failed(verifyL12UBCopy(*this, srcTy, dstTy)))
        return mlir::failure();
    if (l1ToBias && failed(verifyL12BiasCopy(*this, srcTy, dstTy)))
        return mlir::failure();
    if ((*this)->hasAttr("block_params"))
        return emitOpError("explicit block parameters have been removed, use tensor layouts to describe blocks");

    bool cubeRoute = (src == AddressSpace::gm && dst == AddressSpace::l1) ||
                     (src == AddressSpace::l1 && dst == AddressSpace::l0a) ||
                     (src == AddressSpace::l1 && dst == AddressSpace::l0b) ||
                     (src == AddressSpace::l0c && dst == AddressSpace::gm) ||
                     (src == AddressSpace::l0c && dst == AddressSpace::ub) ||
                     (src == AddressSpace::l0c && dst == AddressSpace::l1) || l1ToUb || l1ToBias;
    // Vector staging copies: GM->UB, UB->GM, UB->L1.
    bool vectorRoute =
        (src == AddressSpace::gm && dst == AddressSpace::ub) || (src == AddressSpace::ub && dst == AddressSpace::gm) ||
        (src == AddressSpace::ub && dst == AddressSpace::l1) || (src == AddressSpace::ub && dst == AddressSpace::ub);

    if (cubeRoute && !hasEnclosingRegion<CubeOp>(getOperation()))
        return emitOpError(
            "copy between GM/L1/L0A/L0B/L0C/UB must be nested inside "
            "a tla.cube region");
    if (vectorRoute && !hasEnclosingRegion<VectorOp>(getOperation()))
        return emitOpError("copy between GM/UB/L1 must be nested inside a tla.vector region");

    // Validate atomic_mode attribute when present.
    if (getCompact()) {
        if (!((src == AddressSpace::gm && dst == AddressSpace::ub) ||
              (src == AddressSpace::ub && dst == AddressSpace::gm)))
            return emitOpError("compact requires GM -> UB or UB -> GM");
        if (srcTy.getLayout().getLayoutTag() != LayoutTag::RowMajor ||
            dstTy.getLayout().getLayoutTag() != LayoutTag::RowMajor)
            return emitOpError("compact requires RowMajor src and dst");
        auto srcElement = srcTy.getPtr().getPointee();
        auto integer = mlir::dyn_cast<mlir::IntegerType>(srcElement);
        bool supportedInteger =
            integer &&
            (integer.getWidth() == 1 ||
             (!integer.isSigned() && llvm::is_contained(llvm::ArrayRef<unsigned>{8, 16, 32, 64}, integer.getWidth())));
        bool supportedFloat = srcElement.isF16() || srcElement.isBF16() || srcElement.isF32() || srcElement.isF64() ||
                              srcElement.isFloat8E4M3FN() || srcElement.isFloat8E5M2();
        if (!(supportedInteger || supportedFloat || isTlaCustomElementType(srcElement)) ||
            srcElement != dstTy.getPtr().getPointee())
            return emitOpError("compact requires matching element types supported by RowMajor GM/UB copies");
        if (getParams())
            return emitOpError("compact copy does not accept a padding parameter operand");
        if (atomicModeAttr && atomicModeAttr.getAtomicMode() != AtomicMode::none)
            return emitOpError("compact copy does not support atomic writeback");
    }
    if (atomicModeAttr && atomicModeAttr.getAtomicMode() != AtomicMode::none) {
        if (dst != AddressSpace::gm)
            return emitOpError("atomic operation requires dst to be in GM address space");

        if (src != AddressSpace::ub && src != AddressSpace::l0c)
            return emitOpError("atomic writeback requires a UB or L0C source");

        auto elemType = dstTy.getPtr().getPointee();
        if (!elemType.isF32() && !elemType.isF16() && !elemType.isBF16() && !elemType.isSignlessInteger(32) &&
            !elemType.isSignlessInteger(16) && !elemType.isSignlessInteger(8))
            return emitOpError(
                "atomic operation requires dst element type to be one of "
                "f32, f16, bf16, i32, i16, i8");
    }

    // L2 cache hints only apply to the GM endpoint of a copy.
    if (getSrcCachePolicyAttr() && src != AddressSpace::gm)
        return emitOpError("src_cache_policy requires src to be in GM address space");
    if (getDstCachePolicyAttr() && dst != AddressSpace::gm)
        return emitOpError("dst_cache_policy requires dst to be in GM address space");

    // Typed parameter operands are specific to their copy routes.
    if (mlir::Value params = getParams()) {
        mlir::Type paramsTy = params.getType();
        if (mlir::isa<CopyPadParamsType>(paramsTy)) {
            const bool gmToUb = src == AddressSpace::gm && dst == AddressSpace::ub;
            const bool gmToL1 = src == AddressSpace::gm && dst == AddressSpace::l1;
            if (!(gmToUb || gmToL1))
                return emitOpError("copy_pad_params require GM→UB or GM→L1 copy route");
            if (gmToL1) {
                // Pad ABI is only registered for VectorLayout→VectorLayout; other
                // GM→L1 layouts would silently drop pad trailing operands.
                if (srcTy.getLayout().getLayoutTag() != LayoutTag::VectorLayout ||
                    dstTy.getLayout().getLayoutTag() != LayoutTag::VectorLayout)
                    return emitOpError("copy_pad_params on GM→L1 require VectorLayout→VectorLayout");
                // fp8/fp4 VL stubs exist for exact copy, but padEnable=1 falls through to
                // the two-arg path in Cube BC — reject here to match frontend whitelist.
                mlir::Type padElem = srcTy.getPtr().getPointee();
                if (padElem.isFloat8E4M3FN() || padElem.isFloat8E5M2() || mlir::isa<::tla::Float8E8M0Type>(padElem) ||
                    ::tla::isPackedFp4Type(padElem))
                    return emitOpError("copy_pad_params on GM→L1 does not support fp8/fp4 element types");
            }
            if (!params.getDefiningOp<CopyPadParamsOp>())
                return emitOpError("copy_pad_params must be produced by tla.CopyPadParams");
        } else if (mlir::isa<CopyL0C2DstParamsType>(paramsTy)) {
            if (src != AddressSpace::l0c)
                return emitOpError("copy_l0c2dst_params require an L0C source");
        } else if (mlir::isa<CopyL12UBParamsType>(paramsTy)) {
            if (!l1ToUb || !params.getDefiningOp<CopyL12UBParamsOp>())
                return emitOpError("copy_l12ub_params require a tla.CopyL12UBParams on an L1 to UB copy");
        }
    }

    return mlir::success();
}

mlir::LogicalResult SimtCastOp::verify()
{
    static constexpr ::llvm::StringLiteral kKinds[] = {"extsi",  "extui",  "trunci", "extf",  "truncf",
                                                       "sitofp", "uitofp", "fptosi", "fptoui"};
    for (::llvm::StringLiteral kind : kKinds)
        if (getKind() == kind)
            return mlir::success();
    return emitOpError() << "unsupported cast kind \"" << getKind() << "\"";
}

mlir::LogicalResult ScalarRoundCastOp::verify()
{
    // The mode and the result type are not independent: the scalar unit has
    // four f32->i32 instructions and exactly one f32->f16 one.
    bool resultIsF16 = mlir::isa<mlir::Float16Type>(getResult().getType());
    if (resultIsF16) {
        if (getMode() == "o")
            return mlir::success();
        return emitOpError() << "an f16 result takes only mode \"o\" (round to odd), got \"" << getMode() << "\"";
    }
    static constexpr ::llvm::StringLiteral kIntModes[] = {"rn", "ra", "rd", "ru"};
    for (::llvm::StringLiteral mode : kIntModes)
        if (getMode() == mode)
            return mlir::success();
    if (getMode() == "o")
        return emitOpError() << "mode \"o\" (round to odd) produces an f16 result, not i32";
    return emitOpError() << "an i32 result takes one of rn, ra, rd, ru, got \"" << getMode() << "\"";
}

mlir::LogicalResult ScalarBfindOp::verify()
{
    if (!getScalarArchCoreType(getOperation()))
        return emitOpError("requires a scalar tla.vector or tla.cube region outside tla.vec.func");
    return mlir::success();
}

mlir::LogicalResult ScalarBitOp::verify()
{
    static constexpr ::llvm::StringLiteral kModes[] = {"bcnt0", "bcnt1", "clz", "sff0", "sff1"};
    for (::llvm::StringLiteral mode : kModes)
        if (getMode() == mode)
            return mlir::success();
    return emitOpError() << "unsupported bit query \"" << getMode() << "\"";
}

namespace {

// Value of an integer constant operand, or nullopt when it is runtime. The
// signless carrier is read as an unsigned bit pattern: a constant with the top
// bit set shows up negative and fails the ranges below, which is exactly the
// out-of-domain case these unsigned ops must reject.
std::optional<int64_t> scalarConstantInt(mlir::Value value)
{
    llvm::APInt constant;
    if (mlir::matchPattern(value, mlir::m_ConstantInt(&constant)))
        return constant.getSExtValue();
    return std::nullopt;
}

int64_t fastDivUpperBound(mlir::Type type)
{
    return type.isInteger(32) ? static_cast<int64_t>(std::numeric_limits<int32_t>::max()) :
                                std::numeric_limits<int64_t>::max();
}

mlir::LogicalResult verifyFastDivConstantRange(
    mlir::Operation* op, mlir::Value value, int64_t low, int64_t high, llvm::StringRef what)
{
    std::optional<int64_t> constant = scalarConstantInt(value);
    if (!constant)
        return mlir::success();
    if (*constant < low || *constant > high)
        return op->emitOpError() << "constant " << what << " must be in [" << low << ", " << high << "], got "
                                 << *constant;
    return mlir::success();
}

} // namespace

mlir::LogicalResult ScalarFastDivDivisor::verify()
{
    // The three values form one narrow or one wide problem: the magic and
    // shift are produced in the same width as the divisor, and mixing widths
    // would leave the caller with a pair it could not feed back together.
    mlir::Type divisor = getDivisor().getType();
    mlir::Type magic = getMagic().getType();
    mlir::Type shift = getShift().getType();
    if (!divisor.isInteger(32) && !divisor.isInteger(64))
        return emitOpError() << "expects an i32 or i64 divisor, got " << divisor;
    if (magic != divisor || shift != divisor)
        return emitOpError() << "divisor, magic and shift must share one type, got " << divisor << ", " << magic
                             << " and " << shift;
    // A constant zero divisor would reach the bitcode's division-by-zero.
    if (failed(verifyFastDivConstantRange(getOperation(), getDivisor(), 1, fastDivUpperBound(divisor), "divisor")))
        return mlir::failure();
    return mlir::success();
}

mlir::LogicalResult ScalarSimdFastDiv::verify()
{
    // One width-sized problem: the dividend, the precomputed pair and the
    // quotient all belong to the same i32 or i64 domain.
    mlir::Type dividend = getDividend().getType();
    mlir::Type magic = getMagic().getType();
    mlir::Type shift = getShift().getType();
    mlir::Type quotient = getQuotient().getType();
    if (!dividend.isInteger(32) && !dividend.isInteger(64))
        return emitOpError() << "expects an i32 or i64 dividend, got " << dividend;
    if (magic != dividend || shift != dividend || quotient != dividend)
        return emitOpError() << "dividend, magic, shift and quotient must share one type, got " << dividend << ", "
                             << magic << ", " << shift << " and " << quotient;
    int64_t width = dividend.isInteger(32) ? 32 : 64;
    if (failed(verifyFastDivConstantRange(getOperation(), getDividend(), 0, fastDivUpperBound(dividend), "dividend")))
        return mlir::failure();
    if (failed(verifyFastDivConstantRange(getOperation(), getShift(), 0, width - 1, "shift")))
        return mlir::failure();
    return mlir::success();
}

mlir::LogicalResult ScalarSimdFastMod::verify()
{
    mlir::Type dividend = getDividend().getType();
    mlir::Type divisor = getDivisor().getType();
    mlir::Type magic = getMagic().getType();
    mlir::Type shift = getShift().getType();
    mlir::Type remainder = getRemainder().getType();
    if (!dividend.isInteger(32) && !dividend.isInteger(64))
        return emitOpError() << "expects an i32 or i64 dividend, got " << dividend;
    if (divisor != dividend || magic != dividend || shift != dividend || remainder != dividend)
        return emitOpError() << "dividend, divisor, magic, shift and remainder must "
                                "share one type, got "
                             << dividend << ", " << divisor << ", " << magic << ", " << shift << " and " << remainder;
    int64_t width = dividend.isInteger(32) ? 32 : 64;
    if (failed(verifyFastDivConstantRange(getOperation(), getDividend(), 0, fastDivUpperBound(dividend), "dividend")))
        return mlir::failure();
    if (failed(verifyFastDivConstantRange(getOperation(), getDivisor(), 1, fastDivUpperBound(dividend), "divisor")))
        return mlir::failure();
    if (failed(verifyFastDivConstantRange(getOperation(), getShift(), 0, width - 1, "shift")))
        return mlir::failure();
    return mlir::success();
}

mlir::LogicalResult SimtCmpOp::verify()
{
    if (!isSupportedCmpMode(getMode()))
        return emitOpError() << "mode must be one of lt, le, gt, ge, eq, ne, got \"" << getMode() << "\"";
    return mlir::success();
}

mlir::LogicalResult SimtIsNanOp::verify()
{
    return requireSimtVecFunc(getOperation());
}

mlir::LogicalResult SimtIsInfOp::verify()
{
    return requireSimtVecFunc(getOperation());
}

mlir::LogicalResult SimtIsFiniteOp::verify()
{
    return requireSimtVecFunc(getOperation());
}

mlir::LogicalResult SimtAtomicAddOp::verify()
{
    auto ptrType = mlir::dyn_cast<PtrType>(getPtr().getType());
    if (!ptrType)
        return emitOpError("ptr must be a !tla.ptr");
    mlir::Type elemType = ptrType.getPointee();
    if (getValue().getType() != elemType)
        return emitOpError() << "value type " << getValue().getType() << " must match the pointer's pointee type "
                             << elemType;
    if (getResult().getType() != elemType)
        return emitOpError() << "result type " << getResult().getType() << " must match the pointer's pointee type "
                             << elemType;

    auto intType = mlir::dyn_cast<mlir::IntegerType>(elemType);
    bool supported = intType ? (intType.getWidth() == 32 || intType.getWidth() == 64) :
                               mlir::isa<mlir::Float32Type, mlir::Float16Type, mlir::BFloat16Type>(elemType);
    if (!supported)
        return emitOpError() << "unsupported atomic add element type " << elemType
                             << " (expected i32, ui32, i64, ui64, f32, f16 or bf16)";

    // The hardware atom unit has 64-bit forms only for GM.
    if (intType && intType.getWidth() == 64 && ptrType.getAddrspace() != AddressSpace::gm)
        return emitOpError("64-bit atomic add is only supported on gm pointers");
    return mlir::success();
}

static bool hasValidSimtAtomicPointerSource(mlir::Value ptr, mlir::Region& simtRegion)
{
    // Follow the pointer transform chain back to its root. Checking only the
    // outer pointer's region would let an in-region ptr_add / recast_ptr launder
    // a non-inttoptr pointer built outside the SIMT region.
    mlir::Value root = ptr;
    while (true) {
        if (auto add = root.getDefiningOp<PtrAddOp>()) {
            root = add.getPtr();
            continue;
        }
        if (auto recast = root.getDefiningOp<RecastPtrOp>()) {
            root = recast.getSrc();
            continue;
        }
        break;
    }
    if (simtRegion.isAncestor(root.getParentRegion()))
        return true;
    return root.getDefiningOp<IntToPtrOp>() != nullptr;
}

static mlir::LogicalResult verifySimtAtomicRmw(
    mlir::Operation* op, mlir::Value ptr, mlir::Value value, mlir::Value result, llvm::StringRef label,
    mlir::Value compare = mlir::Value(), bool allowFloats = true, bool allowHalfFloats = true)
{
    if (failed(requireSimtVecFunc(op)))
        return mlir::failure();
    // The pointer must be built inside the SIMT region, from tensor.ptr /
    // tensor.ptr_with_coord / make_ptr / inttoptr (possibly through ptr_add /
    // recast_ptr). A pointer value cannot be captured from outside; the only
    // exception is an inttoptr-backed pointer (materialized by tla-lower-ptr or
    // written outside with tla.make_ptr), whose i64 address is captured and the
    // pointer rebuilt inside by the SIMT pass before lowering.
    mlir::Region& simtRegion = op->getParentOfType<VecFuncOp>().getBody();
    if (!hasValidSimtAtomicPointerSource(ptr, simtRegion))
        return op->emitOpError(
            "ptr must be built inside the SIMT region; a pointer value cannot be captured from outside it");
    auto ptrType = mlir::dyn_cast<PtrType>(ptr.getType());
    if (!ptrType)
        return op->emitOpError("ptr must be a !tla.ptr");
    mlir::Type elemType = ptrType.getPointee();
    if (compare && compare.getType() != elemType)
        return op->emitOpError() << "compare type " << compare.getType() << " must match the pointer's pointee type "
                                 << elemType;
    if (value.getType() != elemType)
        return op->emitOpError() << "value type " << value.getType() << " must match the pointer's pointee type "
                                 << elemType;
    if (result.getType() != elemType)
        return op->emitOpError() << "result type " << result.getType() << " must match the pointer's pointee type "
                                 << elemType;

    auto intType = mlir::dyn_cast<mlir::IntegerType>(elemType);
    bool integerSupported = intType && (intType.getWidth() == 32 || intType.getWidth() == 64);
    bool floatSupported =
        allowFloats && (mlir::isa<mlir::Float32Type>(elemType) ||
                        (allowHalfFloats && mlir::isa<mlir::Float16Type, mlir::BFloat16Type>(elemType)));
    if (!integerSupported && !floatSupported)
        return op->emitOpError() << "unsupported " << label << " element type " << elemType
                                 << (allowFloats ?
                                         (allowHalfFloats ? " (expected i32, ui32, i64, ui64, f32, f16 or bf16)" :
                                                            " (expected i32, ui32, i64, ui64 or f32)") :
                                         " (expected i32, ui32, i64 or ui64)");

    // The hardware atom unit has 64-bit forms only for GM, and the UB (S)
    // forms only exist for 32-bit and f32.
    if (intType && intType.getWidth() == 64 && ptrType.getAddrspace() != AddressSpace::gm)
        return op->emitOpError() << "64-bit " << label << " is only supported on gm pointers";
    return mlir::success();
}

mlir::LogicalResult SimtAtomicCasOp::verify()
{
    return verifySimtAtomicRmw(
        getOperation(), getPtr(), getValue(), getResult(), "atomic cas", getCompare(), /*allowFloats=*/true,
        /*allowHalfFloats=*/false);
}

mlir::LogicalResult SimtAtomicExchOp::verify()
{
    return verifySimtAtomicRmw(
        getOperation(), getPtr(), getValue(), getResult(), "atomic exch", /*compare=*/mlir::Value(),
        /*allowFloats=*/true, /*allowHalfFloats=*/false);
}

mlir::LogicalResult SimtAtomicSubOp::verify()
{
    return verifySimtAtomicRmw(getOperation(), getPtr(), getValue(), getResult(), "atomic sub");
}

mlir::LogicalResult SimtAtomicMaxOp::verify()
{
    return verifySimtAtomicRmw(getOperation(), getPtr(), getValue(), getResult(), "atomic max");
}

mlir::LogicalResult SimtAtomicOrOp::verify()
{
    return verifySimtAtomicRmw(
        getOperation(), getPtr(), getValue(), getResult(), "atomic or", /*compare=*/mlir::Value(),
        /*allowFloats=*/false, /*allowHalfFloats=*/false);
}

mlir::LogicalResult CmpOp::verify()
{
    if (!hasEnclosingRegion<VecFuncOp>(getOperation()))
        return emitOpError("must be nested inside a tla.vec.func region");
    if (!isSupportedCmpMode(getMode()))
        return emitOpError() << "mode must be one of lt, le, gt, ge, eq, ne, got \"" << getMode() << "\"";
    if (auto wide = mlir::dyn_cast<VectorSSAx2Type>(getLhs().getType())) {
        auto rhsType = getRhs().getType();
        if (mlir::isa<VectorSSAx2Type>(rhsType)) {
            if (rhsType != wide)
                return emitOpError("requires matching vector_x2 input types");
        } else if (!rhsType.isSignlessInteger(64)) {
            return emitOpError("double-VL scalar comparison requires a signless 64-bit scalar carrier");
        }
        if (!wide.getElementType().isInteger(64))
            return emitOpError("double-VL compare requires 64-bit integer elements");
        if (failed(verifyVectorX2Mask(getOperation(), getResult(), wide)))
            return mlir::failure();
        return verifyVectorX2Mask(getOperation(), getMask(), wide);
    }
    if (mlir::isa<VectorSSAx2Type>(getRhs().getType()))
        return emitOpError("double-VL operands require a double-VL lhs");
    auto lhsType = mlir::cast<VectorSSAType>(getLhs().getType());
    mlir::Type lhsElementType = lhsType.getElementType();
    if (!isSupportedCmpElementType(lhsElementType))
        return emitOpError() << "unsupported compare element type " << lhsElementType;
    if (failed(verifyMaskMatchesVector(getOperation(), getResult(), lhsType)) ||
        failed(verifyMaskMatchesVector(getOperation(), getMask(), lhsType)))
        return mlir::failure();

    auto rhsType = getRhs().getType();
    auto rhsVectorType = mlir::dyn_cast<::tla::VectorSSAType>(rhsType);
    if (!rhsVectorType) {
        if (!isCompareScalarTypeCompatible(rhsType, lhsElementType))
            return emitOpError() << "scalar operand must have element type " << lhsElementType
                                 << " or its same-width signless carrier, got " << rhsType;
        return mlir::success();
    }

    mlir::Type rhsElementType = rhsVectorType.getElementType();
    if (lhsElementType != rhsElementType)
        return emitOpError() << "operands must have the same element type, got " << lhsElementType << " and "
                             << rhsElementType;

    return mlir::success();
}

mlir::LogicalResult DebugPrintOp::verify()
{
    if (!hasEnclosingRegion<CubeOp>(getOperation()) && !hasEnclosingRegion<VectorOp>(getOperation()))
        return emitOpError("must be nested inside a tla.cube or tla.vector region");

    auto formatAttr = (*this)->getAttrOfType<mlir::StringAttr>("format");
    if (!formatAttr) {
        if (getValues().size() != 1)
            return emitOpError("legacy debug_print expects exactly one operand");
        auto type = getValues().front().getType();
        if (!isSupportedDebugPrintScalar(type))
            return emitOpError("expected a supported scalar, got ") << type;
        if ((type.isSignlessInteger(64) || type.isUnsignedInteger(64)) && hasEnclosing<VecFuncOp>(getOperation()))
            return emitOpError("64-bit scalar printing requires scalar code outside tla.vec.func");
        return mlir::success();
    }

    unsigned fieldCount = 0;
    if (failed(parseDebugPrintFormat(getOperation(), formatAttr.getValue(), fieldCount)))
        return mlir::failure();
    if (fieldCount != getValues().size())
        return emitOpError("format argument count mismatch: format has ")
               << fieldCount << " fields but got " << getValues().size() << " operands";
    for (mlir::Value value : getValues()) {
        auto type = value.getType();
        if (!isSupportedDebugPrintScalar(type))
            return emitOpError("expected a supported scalar, got ") << type;
        if ((type.isSignlessInteger(64) || type.isUnsignedInteger(64)) && hasEnclosing<VecFuncOp>(getOperation()))
            return emitOpError("64-bit scalar printing requires scalar code outside tla.vec.func");
    }
    return mlir::success();
}

mlir::LogicalResult PrintVectorOp::verify()
{
    if (!hasEnclosing<VecFuncOp>(getOperation()))
        return emitOpError("must be nested inside a SIMD tla.vec.func");
    auto parent = getOperation()->getParentOfType<VecFuncOp>();
    if (auto mode = parent->getAttrOfType<mlir::StringAttr>("mode");
        mode && !mode.getValue().equals_insensitive("simd"))
        return emitOpError("register printing requires SIMD mode");
    auto element = getValue().getType().getElementType();
    if (!isSupportedPrintTensorInteger(element) && !element.isF16() && !element.isF32())
        return emitOpError("unsupported register print dtype; expected ") << kPrintTensorSupportedDtypes;
    llvm::APInt length;
    if (mlir::matchPattern(getLength(), mlir::m_ConstantInt(&length))) {
        int64_t count = length.getSExtValue();
        if (count <= 0 || count > 2048 / element.getIntOrFloatBitWidth())
            return emitOpError("register prefix length is outside the physical lane capacity");
    }
    return mlir::success();
}

mlir::LogicalResult PrintTensorOp::verify()
{
    if (auto desc = (*this)->getAttr("tla.print.desc")) {
        auto tag = mlir::dyn_cast<mlir::IntegerAttr>(desc);
        if (!tag || !tag.getValue().isIntN(32))
            return emitOpError("desc must be a uint32 integer");
        if (hasEnclosing<VecFuncOp>(getOperation()))
            return emitOpError("desc requires scalar code outside tla.vec.func");
    }

    // CANN's 1 MiB debug FIFO reserves 48 bytes for the shape TLV and 72 bytes
    // for the tensor TLV. Its 32-byte payload alignment leaves 262112 f32 values:
    // floor((1 MiB - 48 - 72) / 32) * (32 / sizeof(float)).
    constexpr int64_t kMaxFloat32Elements = 262112;
    auto tensorType = getValue().getType();
    auto ptr = tensorType.getPtr();
    auto elementType = ptr.getPointee();
    if (auto vf = getOperation()->getParentOfType<VecFuncOp>()) {
        auto mode = vf->getAttrOfType<mlir::StringAttr>("mode");
        bool simt = mode && mode.getValue().equals_insensitive("simt");
        if (simt && ptr.getAddrspace() != AddressSpace::gm && ptr.getAddrspace() != AddressSpace::ub)
            return emitOpError("tensor printing inside a SIMT vec.func requires GM or UB storage");
        if (!simt && ptr.getAddrspace() != AddressSpace::ub)
            return emitOpError("tensor printing inside a SIMD vec.func requires UB storage");
    }
    if (ptr.getAddrspace() != AddressSpace::gm && ptr.getAddrspace() != AddressSpace::ub &&
        ptr.getAddrspace() != AddressSpace::l1 && ptr.getAddrspace() != AddressSpace::l0c)
        return emitOpError("requires a GM-, UB-, L1-, or L0C-resident tensor");
    bool extended = elementType.isSignlessInteger(1) || elementType.isSignlessInteger(64) ||
                    elementType.isUnsignedInteger(64) || elementType.isBF16() || elementType.isFloat8E4M3FN() ||
                    elementType.isFloat8E5M2() || mlir::isa<Float8E8M0Type, HiFloat8Type>(elementType);
    if (extended && hasEnclosing<VecFuncOp>(getOperation()))
        return emitOpError("this tensor print dtype requires scalar code outside tla.vec.func");
    if (!extended && !elementType.isF16() && !elementType.isF32() && !isSupportedPrintTensorInteger(elementType)) {
        std::string diagnostic = "unsupported dtype " + printTensorDiagnosticTypeToken(elementType) +
                                 "; supported dtypes: " + kPrintTensorSupportedDtypes.str();
        return emitOpError(diagnostic);
    }
    const uint64_t elementBytes = elementStorageBytes(elementType);
    if (!hasEnclosingRegion<CubeOp>(getOperation()) && !hasEnclosingRegion<VectorOp>(getOperation()))
        return emitOpError("must be nested inside a tla.cube or tla.vector region");
    if (ptr.getAddrspace() == AddressSpace::ub) {
        if (!hasEnclosingRegion<VectorOp>(getOperation()))
            return emitOpError("requires UB tensors to be nested in a tla.vector region");
    }
    if (ptr.getAddrspace() == AddressSpace::l1) {
        if (!hasEnclosingRegion<CubeOp>(getOperation()))
            return emitOpError("requires L1 tensors to be nested in a tla.cube region");
        auto layoutTag = tensorType.getLayout().getLayoutTag();
        std::optional<uint64_t> byteOffset;
        if (layoutTag == LayoutTag::VectorLayout) {
            llvm::SmallVector<int64_t, 4> shape, stride, coords;
            if (failed(getIndexTreeLeavesForVerify(
                    getOperation(), tensorType.getLayout().getShape(), shape, "tensor shape")) ||
                failed(getIndexTreeLeavesForVerify(
                    getOperation(), tensorType.getLayout().getStride(), stride, "tensor stride")) ||
                failed(
                    getIndexTreeLeavesForVerify(getOperation(), tensorType.getCoord(), coords, "tensor coordinates")))
                return mlir::failure();
            if (shape.size() != 1 || shape[0] <= 0 || stride.size() != 1 || stride[0] != 1 || coords.size() != 1 ||
                coords[0] < 0)
                return emitOpError("requires a static contiguous rank-1 L1 VectorLayout view");
            std::array<uint64_t, 1> coord = {static_cast<uint64_t>(coords[0])};
            byteOffset = getLocalPrintTensorByteOffset(coord, stride, elementBytes);
        } else {
            if (layoutTag != LayoutTag::zN && layoutTag != LayoutTag::nZ)
                return emitOpError("requires an L1 zN, nZ, or VectorLayout tensor");
            llvm::SmallVector<int64_t, 4> originShape;
            llvm::SmallVector<int64_t, 4> packedShape;
            llvm::SmallVector<int64_t, 4> packedStride;
            llvm::SmallVector<int64_t, 4> coords;
            if (failed(getIndexTreeLeavesForVerify(
                    getOperation(), tensorType.getLayout().getOrigin(), originShape, "tensor origin shape")) ||
                failed(getIndexTreeLeavesForVerify(
                    getOperation(), tensorType.getLayout().getShape(), packedShape, "tensor packed shape")) ||
                failed(getIndexTreeLeavesForVerify(
                    getOperation(), tensorType.getLayout().getStride(), packedStride, "tensor packed stride")) ||
                failed(
                    getIndexTreeLeavesForVerify(getOperation(), tensorType.getCoord(), coords, "tensor coordinates")))
                return mlir::failure();
            if (originShape.size() != 2 || packedShape.size() != 4 || packedStride.size() != 4 || coords.size() != 2)
                return emitOpError("requires a static rank-2 L1 view");
            int64_t rows = originShape[0];
            int64_t cols = originShape[1];
            int64_t row = coords[0];
            int64_t col = coords[1];
            uint64_t c0Elements = 32 / elementBytes;
            if (rows < 1 || cols < 1 || row < 0 || col < 0 ||
                llvm::any_of(packedShape, [](int64_t value) { return value <= 0; }) ||
                llvm::any_of(packedStride, [](int64_t value) { return value < 0; }))
                return emitOpError("requires static valid L1 shape, stride, and coordinates");
            if (layoutTag == LayoutTag::zN) {
                if (cols != static_cast<int64_t>(c0Elements))
                    return emitOpError("requires zN L1 logical C0 width ") << c0Elements << " elements";
            } else {
                if (rows != static_cast<int64_t>(c0Elements))
                    return emitOpError("requires nZ L1 logical C0 width ") << c0Elements << " elements";
            }
            std::array<uint64_t, 4> packedCoord = {
                static_cast<uint64_t>(row % packedShape[0]), static_cast<uint64_t>(row / packedShape[0]),
                static_cast<uint64_t>(col % packedShape[2]), static_cast<uint64_t>(col / packedShape[2])};
            byteOffset = getLocalPrintTensorByteOffset(packedCoord, packedStride, elementBytes);
        }
        if (!byteOffset)
            return emitOpError("requires an L1 byte offset representable as uint32");
        if (std::gcd<uint64_t>(ptr.getAlignment(), *byteOffset) < 32)
            return emitOpError("requires a statically proven 32-byte aligned L1 address");
    }
    if (ptr.getAddrspace() == AddressSpace::l0c) {
        if (!hasEnclosingRegion<CubeOp>(getOperation()))
            return emitOpError("requires L0C tensors to be nested in a tla.cube region");
        if (tensorType.getLayout().getLayoutTag() != LayoutTag::L0Clayout)
            return emitOpError("requires an L0C tensor with L0Clayout");
        llvm::SmallVector<int64_t, 4> originShape;
        llvm::SmallVector<int64_t, 4> packedShape;
        llvm::SmallVector<int64_t, 4> packedStride;
        llvm::SmallVector<int64_t, 4> coords;
        if (failed(getIndexTreeLeavesForVerify(
                getOperation(), tensorType.getLayout().getOrigin(), originShape, "tensor origin shape")) ||
            failed(getIndexTreeLeavesForVerify(
                getOperation(), tensorType.getLayout().getShape(), packedShape, "tensor packed shape")) ||
            failed(getIndexTreeLeavesForVerify(
                getOperation(), tensorType.getLayout().getStride(), packedStride, "tensor packed stride")) ||
            failed(getIndexTreeLeavesForVerify(getOperation(), tensorType.getCoord(), coords, "tensor coordinates")))
            return mlir::failure();
        if (originShape.size() != 2 || packedShape.size() != 4 || packedStride.size() != 4 || coords.size() != 2)
            return emitOpError("requires a static rank-2 L0C view");
        int64_t rows = originShape[0];
        int64_t cols = originShape[1];
        int64_t row = coords[0];
        int64_t col = coords[1];
        if (rows < 16 || cols < 16 || row < 0 || col < 0 ||
            llvm::any_of(packedShape, [](int64_t value) { return value <= 0; }) ||
            llvm::any_of(packedStride, [](int64_t value) { return value < 0; }))
            return emitOpError("requires a complete 16x16 L0C tile inside the logical shape");
        if (row % 16 != 0 || col % 16 != 0)
            return emitOpError("requires L0C coordinates aligned to a 16x16 fractal");
        std::array<uint64_t, 4> packedCoord = {
            static_cast<uint64_t>(row % packedShape[0]), static_cast<uint64_t>(row / packedShape[0]),
            static_cast<uint64_t>(col % packedShape[2]), static_cast<uint64_t>(col / packedShape[2])};
        auto byteOffset = getLocalPrintTensorByteOffset(packedCoord, packedStride, elementBytes);
        if (!byteOffset)
            return emitOpError("requires an L0C byte offset representable as uint32");
        if (std::gcd<uint64_t>(ptr.getAlignment(), *byteOffset) < 32)
            return emitOpError("requires a statically proven 32-byte aligned L0C address");
    }
    if (getShape().size() < 1 || getShape().size() > 2)
        return emitOpError("shape must have rank 1 or 2");
    llvm::SmallVector<int64_t, 4> tensorShape;
    if (ptr.getAddrspace() == AddressSpace::l0c) {
        tensorShape.assign({16, 16});
    } else {
        auto shapeType = tensorType.getLayout().getShape();
        if (ptr.getAddrspace() == AddressSpace::l1 && tensorType.getLayout().getLayoutTag() != LayoutTag::VectorLayout)
            shapeType = tensorType.getLayout().getOrigin();
        if (failed(getIndexTreeLeavesForVerify(getOperation(), shapeType, tensorShape, "tensor shape")))
            return mlir::failure();
        if (tensorShape.size() > 2) {
            tensorShape.clear();
            if (failed(getIndexTreeLeavesForVerify(
                    getOperation(), tensorType.getLayout().getOrigin(), tensorShape, "tensor logical shape")))
                return mlir::failure();
        }
    }
    if (getShape().size() != tensorShape.size())
        return emitOpError("shape must match the logical tensor shape");
    for (auto [declared, actual] : llvm::zip_equal(getShape(), tensorShape)) {
        if (declared == -1 && mlir::ShapedType::isDynamic(actual))
            continue;
        if (declared != actual)
            return emitOpError("shape must match the logical tensor shape");
    }
    std::optional<int64_t> product = 1;
    for (int64_t extent : getShape()) {
        if (extent == -1) {
            product.reset();
            continue;
        }
        if (extent < 1 || (product && *product > std::numeric_limits<int64_t>::max() / extent))
            return emitOpError("shape must contain a valid positive element count");
        if (product)
            *product *= extent;
    }
    if (auto constant = getLength().getDefiningOp<mlir::arith::ConstantOp>()) {
        auto lengthAttr = mlir::dyn_cast<mlir::IntegerAttr>(constant.getValue());
        if (!lengthAttr)
            return emitOpError("constant length must be an integer");
        int64_t length = lengthAttr.getInt();
        int64_t maxLength = ptr.getAddrspace() == AddressSpace::l1  ? 64 :
                            ptr.getAddrspace() == AddressSpace::l0c ? 256 :
                            elementBytes == 8                       ? kMaxFloat32Elements / 2 :
                                                                      kMaxFloat32Elements;
        if (auto vf = getOperation()->getParentOfType<VecFuncOp>()) {
            auto mode = vf->getAttrOfType<mlir::StringAttr>("mode");
            if (!mode || !mode.getValue().equals_insensitive("simt"))
                maxLength = 1952 * 8 / elementType.getIntOrFloatBitWidth();
        }
        if (length < 1 || length > maxLength)
            return emitOpError() << "length must be between 1 and " << maxLength << " elements";
        if (product && length > *product)
            return emitOpError("length must not exceed the tensor element count");
    }
    return mlir::success();
}

static mlir::ParseResult parseIndexTreeValueOp(mlir::OpAsmParser& parser, mlir::OperationState& result)
{
    llvm::SmallVector<mlir::OpAsmParser::UnresolvedOperand, 4> dynElemsOperands;
    llvm::SMLoc dynElemsOperandsLoc = parser.getCurrentLocation();
    mlir::Type resultType;

    if (parser.parseOperandList(dynElemsOperands))
        return mlir::failure();
    if (parser.parseOptionalAttrDict(result.attributes))
        return mlir::failure();
    if (parser.parseArrow())
        return mlir::failure();
    if (parser.parseType(resultType))
        return mlir::failure();

    result.addTypes(resultType);
    if (parser.resolveOperands(
            dynElemsOperands, parser.getBuilder().getIndexType(), dynElemsOperandsLoc, result.operands))
        return mlir::failure();
    return mlir::success();
}

template <typename OpTy>
static void printIndexTreeValueOp(OpTy op, mlir::OpAsmPrinter& printer)
{
    if (!op.getDynElems().empty()) {
        printer << ' ';
        printer << op.getDynElems();
    }
    printer.printOptionalAttrDict(op->getAttrs());
    printer << " -> ";
    printer.printType(op.getResult().getType());
}

mlir::ParseResult DebugPrintOp::parse(mlir::OpAsmParser& parser, mlir::OperationState& result)
{
    llvm::SmallVector<mlir::OpAsmParser::UnresolvedOperand, 4> operands;
    llvm::SmallVector<mlir::Type, 4> operandTypes;
    llvm::SMLoc operandsLoc = parser.getCurrentLocation();

    if (succeeded(parser.parseOptionalKeyword("format"))) {
        mlir::StringAttr formatAttr;
        if (parser.parseAttribute(formatAttr, "format", result.attributes))
            return mlir::failure();
        if (succeeded(parser.parseOptionalLParen())) {
            if (failed(parser.parseOptionalRParen())) {
                do {
                    mlir::OpAsmParser::UnresolvedOperand operand;
                    if (parser.parseOperand(operand))
                        return mlir::failure();
                    operands.push_back(operand);
                } while (succeeded(parser.parseOptionalComma()));
                if (parser.parseRParen())
                    return mlir::failure();
            }
        }
        if (parser.parseOptionalAttrDict(result.attributes) || parser.parseColon() || parser.parseLParen())
            return mlir::failure();
        if (failed(parser.parseOptionalRParen())) {
            do {
                mlir::Type type;
                if (parser.parseType(type))
                    return mlir::failure();
                operandTypes.push_back(type);
            } while (succeeded(parser.parseOptionalComma()));
            if (parser.parseRParen())
                return mlir::failure();
        }
        if (operands.size() != operandTypes.size())
            return parser.emitError(operandsLoc)
                   << "expected " << operands.size() << " operand types, got " << operandTypes.size();
        if (parser.resolveOperands(operands, operandTypes, operandsLoc, result.operands))
            return mlir::failure();
        return mlir::success();
    }

    mlir::OpAsmParser::UnresolvedOperand operand;
    mlir::Type type;
    operandsLoc = parser.getCurrentLocation();
    if (parser.parseOperand(operand) || parser.parseOptionalAttrDict(result.attributes) || parser.parseColon() ||
        parser.parseType(type))
        return mlir::failure();
    if (parser.resolveOperand(operand, type, result.operands))
        return mlir::failure();
    return mlir::success();
}

void DebugPrintOp::print(mlir::OpAsmPrinter& printer)
{
    auto formatAttr = (*this)->getAttrOfType<mlir::StringAttr>("format");
    if (!formatAttr) {
        printer << ' ' << getValues().front();
        printer.printOptionalAttrDict((*this)->getAttrs());
        printer << " : ";
        printer.printType(getValues().front().getType());
        return;
    }

    printer << " format " << formatAttr;
    printer << '(' << getValues() << ')';
    printer.printOptionalAttrDict((*this)->getAttrs(), {"format"});
    printer << " : (";
    for (auto item : llvm::enumerate(getValues())) {
        if (item.index() != 0)
            printer << ", ";
        printer.printType(item.value().getType());
    }
    printer << ')';
}

mlir::ParseResult MakeShapeOp::parse(mlir::OpAsmParser& parser, mlir::OperationState& result)
{
    return parseIndexTreeValueOp(parser, result);
}

void MakeShapeOp::print(mlir::OpAsmPrinter& printer)
{
    printIndexTreeValueOp(*this, printer);
}

mlir::ParseResult MakeCoordOp::parse(mlir::OpAsmParser& parser, mlir::OperationState& result)
{
    return parseIndexTreeValueOp(parser, result);
}

void MakeCoordOp::print(mlir::OpAsmPrinter& printer)
{
    printIndexTreeValueOp(*this, printer);
}

mlir::ParseResult MakeStrideOp::parse(mlir::OpAsmParser& parser, mlir::OperationState& result)
{
    return parseIndexTreeValueOp(parser, result);
}

void MakeStrideOp::print(mlir::OpAsmPrinter& printer)
{
    printIndexTreeValueOp(*this, printer);
}

mlir::ParseResult FuncOp::parse(mlir::OpAsmParser& parser, mlir::OperationState& result)
{
    mlir::StringAttr symNameAttr;
    if (parser.parseSymbolName(symNameAttr, "sym_name", result.attributes))
        return llvm::failure();

    llvm::SmallVector<mlir::OpAsmParser::Argument, 4> arguments;
    if (parser.parseArgumentList(
            arguments, mlir::OpAsmParser::Delimiter::Paren,
            /*allowType=*/true))
        return llvm::failure();

    llvm::SmallVector<mlir::Type, 4> inputTypes;
    inputTypes.reserve(arguments.size());
    for (const auto& arg : arguments) {
        if (!arg.type)
            return parser.emitError(arg.ssaName.location) << "expected type for function argument";
        inputTypes.push_back(arg.type);
    }

    llvm::SmallVector<mlir::Type, 2> resultTypes;
    if (parser.parseOptionalArrowTypeList(resultTypes))
        return llvm::failure();

    if (parser.parseOptionalAttrDictWithKeyword(result.attributes))
        return llvm::failure();

    auto functionType = parser.getBuilder().getFunctionType(inputTypes, resultTypes);
    result.attributes.set("function_type", mlir::TypeAttr::get(functionType));

    mlir::Region* body = result.addRegion();
    if (parser.parseRegion(*body, arguments))
        return llvm::failure();

    return llvm::success();
}

void FuncOp::print(mlir::OpAsmPrinter& printer)
{
    printer << " @" << getSymName() << "(";

    auto fnType = llvm::dyn_cast<mlir::FunctionType>(getFunctionType());
    llvm::ArrayRef<mlir::Type> inputs = fnType ? fnType.getInputs() : llvm::ArrayRef<mlir::Type>{};
    mlir::Block* entry = getBody().empty() ? nullptr : &getBody().front();

    for (size_t i = 0; i < inputs.size(); ++i) {
        if (i)
            printer << ", ";
        if (entry && i < entry->getNumArguments()) {
            printer << entry->getArgument(i);
        } else {
            printer << "%arg" << i;
        }
        printer << ": " << inputs[i];
    }
    printer << ")";

    if (fnType && !fnType.getResults().empty()) {
        printer << " -> (";
        for (size_t i = 0; i < fnType.getResults().size(); ++i) {
            if (i)
                printer << ", ";
            printer.printType(fnType.getResults()[i]);
        }
        printer << ")";
    }

    printer.printOptionalAttrDictWithKeyword((*this)->getAttrs(), {"sym_name", "function_type"});
    printer << " ";
    printer.printRegion(getBody(), /*printEntryBlockArgs=*/false);
}

static mlir::LogicalResult verifyScalarTensorAccess(
    mlir::Operation* op, TlaTensorType tensorType, mlir::ValueRange indices, mlir::Type scalarType,
    llvm::StringRef tensorRole)
{
    PtrType ptrType = tensorType.getPtr();
    AddressSpace addrspace = ptrType.getAddrspace();
    if (addrspace != AddressSpace::gm && addrspace != AddressSpace::ub && addrspace != AddressSpace::rmem &&
        addrspace != AddressSpace::ssbuf)
        return op->emitOpError() << tensorRole << " must be in gm, ub, rmem, or ssbuf address space";

    if (addrspace == AddressSpace::ub) {
        if (!hasEnclosing<VectorOp>(op))
            return op->emitOpError("UB scalar access must be nested inside a tla.vector region");
    }

    auto layoutTag = tensorType.getLayout().getLayoutTag();
    if (!isLinearLayout(layoutTag))
        return op->emitOpError() << tensorRole << " layout must be RowMajor, ColumnMajor, or VectorLayout";

    mlir::Type expected = ptrType.getPointee();
    if (scalarType != expected)
        return op->emitOpError("scalar type must match tensor element type, expected ")
               << expected << ", got " << scalarType;

    llvm::SmallVector<int64_t, 4> shapeLeaves;
    if (failed(getIndexTreeLeavesForVerify(op, tensorType.getLayout().getShape(), shapeLeaves, "shape")))
        return mlir::failure();
    size_t rank = shapeLeaves.size();
    if (addrspace != AddressSpace::rmem && rank != 1 && rank != 2)
        return op->emitOpError("scalar access requires a rank-1 or rank-2 tensor view");
    if (indices.size() != rank)
        return op->emitOpError() << "scalar access index count must match tensor logical rank " << rank;
    for (mlir::Value index : indices) {
        if (!index.getType().isIndex())
            return op->emitOpError("scalar access indices must be index-typed");
    }

    if (addrspace == AddressSpace::ssbuf) {
        if (hasEnclosing<VecFuncOp>(op))
            return op->emitOpError("SSBuf scalar access must be outside tla.vec.func");
        if (rank != 1 || shapeLeaves.front() <= 0)
            return op->emitOpError("SSBuf scalar access requires a static, non-empty rank-1 view");
        return verifyConstantScalarIndexInBounds(op, indices.front(), shapeLeaves.front());
    }
    if (addrspace == AddressSpace::rmem) {
        for (auto [index, length] : llvm::zip_equal(indices, shapeLeaves)) {
            if (failed(verifyConstantScalarIndexInBounds(op, index, length)))
                return mlir::failure();
        }
        return mlir::success();
    }
    if (addrspace != AddressSpace::ub)
        return mlir::success();
    ShapeType origin = tensorType.getLayout().getOrigin();
    if (!origin)
        return op->emitOpError("UB scalar access requires tensor origin shape metadata");
    llvm::SmallVector<int64_t, 4> originShape;
    if (failed(getIndexTreeLeavesForVerify(op, origin, originShape, "origin shape")))
        return mlir::failure();
    if (originShape.size() != rank)
        return op->emitOpError("UB scalar access origin rank must match tensor rank");
    for (auto [index, length] : llvm::zip_equal(indices, originShape)) {
        if (length != mlir::ShapedType::kDynamic && length <= 0)
            return op->emitOpError("UB scalar access requires a non-empty tensor view");
        if (failed(verifyConstantScalarIndexInBounds(op, index, length)))
            return mlir::failure();
    }
    return mlir::success();
}

mlir::LogicalResult ScalarLoadOp::verify()
{
    return verifyScalarTensorAccess(
        getOperation(), getSource().getType(), getIndices(), getResult().getType(), "source !tla.tensor");
}

mlir::LogicalResult ScalarStoreOp::verify()
{
    return verifyScalarTensorAccess(
        getOperation(), getDest().getType(), getIndices(), getValue().getType(), "destination !tla.tensor");
}

mlir::LogicalResult ArchShuffleOp::verify()
{
    // The shuffle reads another lane's register, which only exists in a SIMT
    // region; outside one there is no warp and nothing lowers the op, so an
    // unchecked shuffle would survive the pipeline unlowered.
    if (failed(requireSimtVecFunc(getOperation())))
        return mlir::failure();

    const int64_t width = getWidth();
    // A group must tile the 32-lane warp exactly, so only powers of two divide it
    // evenly. width == 1 would make every shuffle a no-op read of the lane itself.
    if (width < 2 || width > 32 || (width & (width - 1)) != 0)
        return emitOpError() << "width must be a power of two in [2, 32], got " << width;

    // Only a constant index can be checked here; a runtime index is the caller's
    // responsibility, and the hardware masks it to 5 bits either way.
    mlir::APInt indexValue;
    if (!mlir::matchPattern(getIndex(), mlir::m_ConstantInt(&indexValue)))
        return mlir::success();
    const int64_t index = indexValue.getSExtValue();
    if (index < 0)
        return emitOpError() << "index must be non-negative, got " << index;
    // The index travels in a 5-bit control field, so 32 and above is where it
    // wraps: 33 becomes 1 and reads a neighbour. Below 32 nothing is lost, and a
    // distance or mask that reaches outside the lane's group is answered by the
    // hardware keeping the lane's own value -- a legal request, not an error.
    // "idx" is exempt because there the index is a lane number and the masking
    // is exactly the documented src_lane % width.
    if (getMode() != ::ShuffleMode::idx && index >= kWarpSize)
        return emitOpError() << "index must be less than " << kWarpSize << " for this mode, got " << index;
    return mlir::success();
}

} // namespace tla
