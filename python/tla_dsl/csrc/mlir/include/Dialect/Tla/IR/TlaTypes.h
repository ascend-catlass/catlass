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

#include <optional>

#include "Dialect/Tla/IR/TlaAttrs.h"
#include "Dialect/Tla/IR/TlaDialect.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"

#define GET_TYPEDEF_CLASSES
#include "tla/Types.h.inc"

namespace tla {

/// Packed x2 byte carriers, distinct from logical 4-bit FP4 types.
inline bool isFp4PairType(::mlir::Type type)
{
    return ::llvm::isa<::tla::Float4E2M1x2Type, ::tla::Float4E1M2x2Type>(type);
}

::mlir::LogicalResult getTlaIndexTreeLeaves(::llvm::ArrayRef<int64_t> tree, ::llvm::SmallVectorImpl<int64_t>& leaves);

inline bool isRmemTensorType(::mlir::Type type)
{
    auto tensor = ::llvm::dyn_cast<TlaTensorType>(type);
    return tensor && tensor.getPtr().getAddrspace() == ::AddressSpace::rmem;
}

/// Number of elements in the storage span, including stride holes.
::mlir::FailureOr<int64_t> getRmemStorageSize(
    ::llvm::ArrayRef<int64_t> shape, ::llvm::ArrayRef<int64_t> strides, int64_t elementBytes);

/// GM-side MX scale blocks. NZFamily descriptors -- the 2x2 nested tree of
/// tla::MakeMxScaleLayout with the plain matrix dimension spelled as a
/// (1, dim) pair whose leading leaf carries stride 0. The tag records which
/// side (A / B) and orientation, which is what selects the copy; the bc layer
/// re-derives the rank structure Catlass's copy predicates key on device-side.
inline bool isMxScaleGmLayout(::LayoutTag layoutTag)
{
    return layoutTag == ::LayoutTag::RowMajorMxScaleA || layoutTag == ::LayoutTag::ColMajorMxScaleA ||
           layoutTag == ::LayoutTag::RowMajorMxScaleB || layoutTag == ::LayoutTag::ColMajorMxScaleB;
}

/// GM-to-L1 layout conversions with a registered batched BC wrapper.
inline bool isSupportedBatchCopyLayout(::LayoutTag srcLayout, ::LayoutTag dstLayout, ::mlir::Type elementType)
{
    if (elementType.isFloat8E4M3FN() || elementType.isFloat8E5M2())
        return (srcLayout == ::LayoutTag::RowMajor && dstLayout == ::LayoutTag::zN) ||
               (srcLayout == ::LayoutTag::ColumnMajor && dstLayout == ::LayoutTag::nZ);
    if (::llvm::isa<::tla::Float8E8M0Type>(elementType))
        return (dstLayout == ::LayoutTag::zZMxScale &&
                (srcLayout == ::LayoutTag::RowMajorMxScaleA || srcLayout == ::LayoutTag::ColMajorMxScaleA)) ||
               (dstLayout == ::LayoutTag::nNMxScale &&
                (srcLayout == ::LayoutTag::RowMajorMxScaleB || srcLayout == ::LayoutTag::ColMajorMxScaleB));
    return false;
}

/// The single source of truth for layouts whose shape and stride each have
/// four physical leaves in tensor descriptors.
inline bool isNZFamilyLayout(::LayoutTag layoutTag)
{
    return layoutTag == ::LayoutTag::zN || layoutTag == ::LayoutTag::nZ || layoutTag == ::LayoutTag::L0Clayout ||
           layoutTag == ::LayoutTag::zNUnAlign || layoutTag == ::LayoutTag::zZMxScale ||
           layoutTag == ::LayoutTag::nNMxScale || isMxScaleGmLayout(layoutTag);
}

/// A flat, unit-stride run of elements: rank-1 shape/stride, a single coordinate.
///
/// This is the tag that lines up with `tla::detail::isVector` on the tile side
/// (depth 1, rank 1, stride 0 == 1), so the VectorLayout TileCopyTla
/// specializations serve a VectorLayout tile without the bc layer having to project a
/// two-dimensional layout down to one. RowMajor deliberately stays rank-2: a
/// flat tile is spelled with this tag rather than as a (1, N) RowMajor one.
inline bool isVectorLayout(::LayoutTag layoutTag)
{
    return layoutTag == ::LayoutTag::VectorLayout;
}

/// Linear layouts carry a flat (non-fractal) shape/stride pair. VectorLayout is one of
/// them, so every linear rule -- rank-1 or rank-2 metadata, unit padding in
/// descriptor slots 2 and 3, `layout()(coord)` addressing -- covers it too.
///
/// This is the single classifier for that family; the descriptor/schema code and
/// the dialect verifiers all ask it rather than re-listing the three tags.
inline bool isLinearLayout(::LayoutTag layoutTag)
{
    return layoutTag == ::LayoutTag::RowMajor || layoutTag == ::LayoutTag::ColumnMajor || isVectorLayout(layoutTag);
}

inline bool isOfficialL1FillElementType(::mlir::Type type)
{
    return type.isF16() || type.isBF16() || type.isF32() || type.isSignlessInteger(16) || type.isUnsignedInteger(16) ||
           type.isSignlessInteger(32) || type.isUnsignedInteger(32);
}

/// Element types supported by LoadDataWithStride into L0A and its NC1HWC0 staging copy.
inline bool isImg2colElementType(::mlir::Type type)
{
    return type.isF16() || type.isBF16() || type.isF32() || type.isSignlessInteger(32) || type.isUnsignedInteger(32) ||
           type.isSignlessInteger(8) || type.isUnsignedInteger(8) || type.isFloat8E4M3FN() || type.isFloat8E5M2() ||
           ::llvm::isa<::tla::HiFloat8Type>(type);
}

inline constexpr int64_t kSsbufSlotBytes = 32;

/// Native storage for one SSBuf scalar. Narrow values use the low bits of a
/// 32-bit word because 8- and 16-bit Scalar accesses to SSBuf fault on 950DT.
inline ::mlir::Type getSsbufStorageType(::mlir::Type type)
{
    if (type.isF32() || type.isF64())
        return type;
    if (type.isInteger(64))
        return ::mlir::IntegerType::get(type.getContext(), 64);
    if (type.isInteger(1) || type.isInteger(8) || type.isInteger(16) || type.isInteger(32) || type.isF16() ||
        type.isBF16())
        return ::mlir::IntegerType::get(type.getContext(), 32);
    return {};
}

inline ::mlir::Type getComplexComponentType(::mlir::Type type)
{
    if (auto complexTy = ::llvm::dyn_cast<::mlir::ComplexType>(type)) {
        auto component = complexTy.getElementType();
        if (component.isF16() || component.isF32())
            return component;
    }
    return {};
}

inline int64_t getByteSizeOfFixedWidthScalarType(::mlir::Type type)
{
    if (type.isBF16() || type.isF16())
        return 2;
    if (type.isF32())
        return 4;
    if (type.isF64())
        return 8;
    if (auto component = getComplexComponentType(type))
        return 2 * getByteSizeOfFixedWidthScalarType(component);
    // fp8 cube operand formats (f8E4M3FN / f8E5M2) are byte-sized.
    if (::llvm::isa<::mlir::Float8E4M3FNType, ::mlir::Float8E5M2Type>(type))
        return 1;
    // HiF8, packed FP4 pairs, Int4x2 pairs and E8M0 shared exponents occupy one byte.
    if (::llvm::isa<
            ::tla::Float8E8M0Type, ::tla::HiFloat8Type, ::tla::Float4E2M1x2Type, ::tla::Float4E1M2x2Type,
            ::tla::Int4x2Type>(type))
        return 1;
    if (auto intTy = ::llvm::dyn_cast<::mlir::IntegerType>(type)) {
        if (intTy.getWidth() % 8 == 0)
            return intTy.getWidth() / 8;
    }
    return 0;
}

/// True for IR Bool (`i1`). Logical identity only — physical storage is b8
/// (`elementStorageBytes` → 1); AscendC `TypeGet<bool>` → `vector_s8`.
inline bool isBoolElementType(::mlir::Type type)
{
    if (auto intTy = ::llvm::dyn_cast<::mlir::IntegerType>(type))
        return intTy.getWidth() == 1;
    return false;
}

/// Byte width used for VectorSSA / MaskSSA lane capacity, pointer scaling, and
/// allocation element counts (VL = 256B / bytes).
///
/// AscendC `TypeGet<bool>` → `vector_s8` and `CreateMask<bool>` take the
/// `sizeof(T)==1` / `pset_b8` path, so Bool occupies **1 byte per lane** even
/// though IR keeps an `i1` element identity. `getByteSizeOfFixedWidthScalarType`
/// returns 0 for i1 (not byte-aligned); this helper maps i1 → 1 and otherwise
/// forwards to that helper. **Prefer this over `getBitSize…` for any
/// byte-denominated math.**
inline int64_t elementStorageBytes(::mlir::Type type)
{
    if (isBoolElementType(type))
        return 1;
    return getByteSizeOfFixedWidthScalarType(type);
}

/// Storage width in bits (`elementStorageBytes * 8`). Use for stride alignment
/// quanta; do not confuse with `getBitSizeOfFixedWidthScalarType` (logical bits,
/// where Bool is 1).
inline int64_t elementStorageBits(::mlir::Type type)
{
    int64_t bytes = elementStorageBytes(type);
    return bytes > 0 ? bytes * 8 : 0;
}

/// Logical width of a scalar element in *bits* (Bool → 1, packed fp4 → 4).
///
/// Not for capacity / pointer arithmetic — those use `elementStorageBytes` /
/// `elementStorageBits`. `getByteSizeOfFixedWidthScalarType` answers 0 for
/// sub-byte types; callers that convert element counts to byte sizes of true
/// packed formats need this one instead.
inline int64_t getBitSizeOfFixedWidthScalarType(::mlir::Type type)
{
    if (auto intTy = ::llvm::dyn_cast<::mlir::IntegerType>(type))
        return intTy.getWidth();
    // The packed fp4 formats are the sub-byte cases getByteSize... cannot
    // express.
    if (::llvm::isa<::tla::Float4E2M1Type, ::tla::Float4E1M2Type>(type))
        return 4;
    return getByteSizeOfFixedWidthScalarType(type) * 8;
}

/// True for the packed signed int4 pair byte.
inline bool isInt4PairType(::mlir::Type type)
{
    return ::llvm::isa<::tla::Int4x2Type>(type);
}

/// Register-view bit width. Int4x2 is already an 8-bit Byte carrier.
inline int64_t getRegisterBitSize(::mlir::Type type)
{
    return getBitSizeOfFixedWidthScalarType(type);
}

/// Register-view byte width. Int4x2 is already an 8-bit Byte carrier.
inline int64_t getRegisterByteSize(::mlir::Type type)
{
    return getByteSizeOfFixedWidthScalarType(type);
}

/// Predicate geometry for a packed vector store.  The factor converts logical
/// destination elements into predicate lanes for the source register.
struct PackedStorePredicateGeometry {
    int64_t sourcePredicateLanesPerDestElement;
};

inline int64_t getExplicitNormStoreBytes(::StoreDist dist)
{
    switch (dist) {
        case ::StoreDist::norm_b8:
            return 1;
        case ::StoreDist::norm_b16:
            return 2;
        case ::StoreDist::norm_b32:
            return 4;
        default:
            return 0;
    }
}

/// Return the supported non-NORM store predicate geometry for ``storeDist``.
///
/// PACK_B16/B32/B64 write the lower half of each hardware lane. For a
/// same-type tile, each destination element has room for two source lanes.
/// PACK4_B32 writes one byte per 32-bit slot, including views that already
/// use a narrower element type for those slots.
inline std::optional<PackedStorePredicateGeometry> getPackedStorePredicateGeometry(
    ::StoreDist storeDist, ::mlir::Type sourceElementType, ::mlir::Type destElementType)
{
    if (storeDist == ::StoreDist::norm)
        return PackedStorePredicateGeometry{1};

    // Storage widths. Int4x2 already reports one Byte per lane through
    // elementStorageBits.
    int64_t sourceBits = elementStorageBits(sourceElementType);
    int64_t destBits = elementStorageBits(destElementType);
    if (sourceElementType == destElementType) {
        if (int64_t normBits = getExplicitNormStoreBytes(storeDist) * 8) {
            if ((normBits <= sourceBits && sourceBits <= 32) || (normBits == 32 && sourceBits == 64))
                return PackedStorePredicateGeometry{1};
        }
        if ((storeDist == ::StoreDist::pack_b16 && (sourceBits == 8 || sourceBits == 16)) ||
            (storeDist == ::StoreDist::pack_b32 && (sourceBits == 16 || sourceBits == 32)) ||
            (storeDist == ::StoreDist::pack_b64 && sourceBits == 64))
            return PackedStorePredicateGeometry{2};
        if (storeDist == ::StoreDist::pack4_b32 && (sourceBits == 8 || sourceBits == 16 || sourceBits == 32))
            return PackedStorePredicateGeometry{4};
    }

    if ((storeDist == ::StoreDist::first_element_b8 && sourceBits == 8 && destBits == 8) ||
        (storeDist == ::StoreDist::first_element_b16 && sourceBits == 16 && destBits == 16) ||
        (storeDist == ::StoreDist::first_element_b32 && sourceBits == 32 && destBits == 32))
        return PackedStorePredicateGeometry{1};
    if ((storeDist == ::StoreDist::intlv_b8 || storeDist == ::StoreDist::intlv_b16 ||
         storeDist == ::StoreDist::intlv_b32) &&
        sourceBits == destBits && sourceBits > 0)
        return PackedStorePredicateGeometry{1};
    return std::nullopt;
}

/// True for a packed 4-bit cube float, either encoding.
inline bool isPackedFp4Type(::mlir::Type type)
{
    return ::llvm::isa<::tla::Float4E2M1Type, ::tla::Float4E1M2Type>(type);
}

/// True for an element format this dialect defines itself because MLIR has no
/// builtin for it. These are buffered as i8 at the memref boundary.
inline bool isTlaCustomElementType(::mlir::Type type)
{
    return isPackedFp4Type(type) || ::llvm::isa<
                                        ::tla::Float8E8M0Type, ::tla::HiFloat8Type, ::tla::Float4E2M1x2Type,
                                        ::tla::Float4E1M2x2Type, ::tla::Int4x2Type>(type);
}

using coord = ::mlir::Type;
using cross_flag = ::mlir::Type;
using flag = ::mlir::Type;
using index = ::mlir::IndexType;
using memref = ::mlir::Type;
using mutex = ::mlir::Type;
using range = ::mlir::Type;
using shape = ::mlir::Type;
using stride = ::mlir::Type;
using layout = ::mlir::Type;
using tensor = ::mlir::Type;
using tile = ::mlir::Type;
// PtrType is defined in Types.h.inc (TableGen TypeDef).
} // namespace tla
