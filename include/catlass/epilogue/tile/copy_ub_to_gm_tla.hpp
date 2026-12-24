/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_EPILOGUE_TILE_COPY_UB_TO_GM_TLA_HPP
#define CATLASS_EPILOGUE_TILE_COPY_UB_TO_GM_TLA_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "tla/tensor.hpp"
#include "tla/layout.hpp"

namespace Catlass::Epilogue::Tile {

template <class ArchTag, class TensorSrc, class TensorDst, class Enable = void>
struct CopyUb2GmTla {
    static_assert(DEPENDENT_FALSE<ArchTag>, "Unsupported CopyUb2GmTla, can not find the specialization.");
};

/// Partial specialization for AtlasA2, RowMajor in and RowMajor out.
template <class ElementSrc, class ElementDst, class LayoutSrc, class LayoutDst, class CoordSrc, class CoordDst>
struct CopyUb2GmTla<
    Arch::AtlasA2, tla::Tensor<AscendC::LocalTensor<ElementSrc>, LayoutSrc, CoordSrc, AscendC::TPosition::VECCALC>,
    tla::Tensor<AscendC::GlobalTensor<ElementDst>, LayoutDst, CoordDst, AscendC::TPosition::GM>,
    std::enable_if_t<tla::detail::isRowMajor<LayoutSrc>::value && tla::detail::isRowMajor<LayoutDst>::value>> {
    static constexpr uint32_t ELE_NUM_PER_C0 = BYTE_PER_C0 / sizeof(ElementSrc);

    // Methods

    CATLASS_DEVICE
    CopyUb2GmTla() = default;

    template <class TensorDst, class TensorSrc>
    CATLASS_DEVICE void operator()(TensorDst const& dstTensor, TensorSrc const& srcTensor)
    {
        static_assert(
            tla::detail::isRowMajor<typename TensorSrc::Layout>::value &&
                tla::detail::isRowMajor<typename TensorDst::Layout>::value &&
                TensorSrc::position == AscendC::TPosition::VECCALC && TensorDst::position == AscendC::TPosition::GM,
            "The input parameters do not match. TensorSrc must be UB and RowMajor, "
            "while TensorDst must be GM and RowMajor");

        AscendC::DataCopyExtParams dataCopyParams(
            tla::get<0>(dstTensor.originShape()), tla::get<1>(dstTensor.originShape()) * sizeof(ElementSrc),
            (tla::get<0>(srcTensor.stride()) - tla::get<1>(dstTensor.originShape())) / ELE_NUM_PER_C0,
            (tla::get<0>(dstTensor.stride()) - tla::get<1>(dstTensor.originShape())) * sizeof(ElementSrc), 0);
        auto dstOffset = dstTensor.layout()(dstTensor.coord());
        auto srcOffset = srcTensor.layout()(srcTensor.coord());
        AscendC::DataCopyPad(dstTensor.data()[dstOffset], srcTensor.data()[srcOffset], dataCopyParams);
    };
};

#if (defined(CATLASS_ARCH) && (CATLASS_ARCH == 3510 || CATLASS_ARCH == 3511 || CATLASS_ARCH == 3512)) || \
    (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 3511 || __NPU_ARCH__ == 3512))
/// Partial specialization for Ascend950, RowMajor in and RowMajor out.
template <class ElementSrc, class ElementDst, class LayoutSrc, class LayoutDst, class CoordSrc, class CoordDst>
struct CopyUb2GmTla<
    Arch::Ascend950, tla::Tensor<AscendC::LocalTensor<ElementSrc>, LayoutSrc, CoordSrc, AscendC::TPosition::VECCALC>,
    tla::Tensor<AscendC::GlobalTensor<ElementDst>, LayoutDst, CoordDst, AscendC::TPosition::GM>,
    std::enable_if_t<tla::detail::isRowMajor<LayoutSrc>::value && tla::detail::isRowMajor<LayoutDst>::value>> {
    static constexpr uint32_t ELE_NUM_PER_BLK = BytesToBits(BYTE_PER_BLK) / SizeOfBits<ElementSrc>::value;

    // Methods

    CATLASS_DEVICE
    CopyUb2GmTla() = default;

    template <class TensorDst, class TensorSrc, bool Compact = false>
    CATLASS_DEVICE void operator()(TensorDst const& dstTensor, TensorSrc const& srcTensor, tla::Bool<Compact> = {})
    {
        static_assert(
            tla::detail::isRowMajor<typename TensorSrc::Layout>::value &&
                tla::detail::isRowMajor<typename TensorDst::Layout>::value &&
                TensorSrc::position == AscendC::TPosition::VECCALC && TensorDst::position == AscendC::TPosition::GM,
            "The input parameters do not match. TensorSrc must be UB and RowMajor, "
            "while TensorDst must be GM and RowMajor");

        const auto rows = tla::get<0>(dstTensor.originShape());
        const auto columns = tla::get<1>(dstTensor.originShape());
        const uint32_t blockLen = ElementsToBytes<ElementSrc>(columns);
        if constexpr (Compact) {
            static_assert(std::is_same_v<ElementSrc, ElementDst>, "Compact UB -> GM requires matching element types");
            if (rows == 0 || columns == 0)
                return;
        }

        const int64_t dstStride =
            ElementsToBytes<ElementSrc, int64_t>(tla::get<0>(dstTensor.stride())) - static_cast<int64_t>(blockLen);

        // Compact consumes exactly blockLen bytes per UB row.
        const int64_t srcStride = Compact ? 0 : (tla::get<0>(srcTensor.stride()) - columns) / ELE_NUM_PER_BLK;
        AscendC::DataCopyExtParams dataCopyParams(rows, blockLen, srcStride, dstStride, 0);

        auto dstOffset = dstTensor.layout()(dstTensor.coord());
        auto srcOffset = srcTensor.layout()(srcTensor.coord());
        // UB -> GM has no pad-parameter overload; fp8/fp4/hif8 move as bytes through uint8_t.
        if constexpr (AscendC::Std::is_one_of_v<
                          ElementSrc, float8_e4m3_t, float8_e5m2_t, float8_e8m0_t, hifloat8_t, float4_e2m1x2_t,
                          float4_e1m2x2_t>) {
            // data()[offset] already turns the fp4 element offset into a byte offset before the cast.
            copyRows<Compact>(
                dstTensor.data()[dstOffset].template ReinterpretCast<uint8_t>(),
                srcTensor.data()[srcOffset].template ReinterpretCast<uint8_t>(), dataCopyParams);
        } else {
            copyRows<Compact>(dstTensor.data()[dstOffset], srcTensor.data()[srcOffset], dataCopyParams);
        }
    };

private:
    template <bool Compact, class T>
    CATLASS_DEVICE static void copyRows(
        const AscendC::GlobalTensor<T>& dst, const AscendC::LocalTensor<T>& src,
        const AscendC::DataCopyExtParams& params)
    {
        if constexpr (Compact) {
            AscendC::DataCopyPad<T, AscendC::PaddingMode::Compact>(dst, src, params);
        } else {
            AscendC::DataCopyPad(dst, src, params);
        }
    }
};

/// Partial specialization for Ascend950, Vector in and Vector out.
template <class ElementSrc, class ElementDst, class LayoutSrc, class LayoutDst, class CoordSrc, class CoordDst>
struct CopyUb2GmTla<
    Arch::Ascend950, tla::Tensor<AscendC::LocalTensor<ElementSrc>, LayoutSrc, CoordSrc, AscendC::TPosition::VECCALC>,
    tla::Tensor<AscendC::GlobalTensor<ElementDst>, LayoutDst, CoordDst, AscendC::TPosition::GM>,
    std::enable_if_t<tla::detail::isVector<LayoutSrc>::value && tla::detail::isVector<LayoutDst>::value>> {
    static constexpr uint32_t ELE_NUM_PER_BLK = BytesToBits(BYTE_PER_BLK) / SizeOfBits<ElementSrc>::value;

    CATLASS_DEVICE
    CopyUb2GmTla() = default;

    template <class TensorDst, class TensorSrc>
    CATLASS_DEVICE void operator()(TensorDst const& dstTensor, TensorSrc const& srcTensor)
    {
        static_assert(
            tla::detail::isVector<typename TensorSrc::Layout>::value &&
                tla::detail::isVector<typename TensorDst::Layout>::value &&
                TensorSrc::position == AscendC::TPosition::VECCALC && TensorDst::position == AscendC::TPosition::GM,
            "The input parameters do not match. TensorSrc must be UB and Vector, "
            "while TensorDst must be GM and Vector");

        AscendC::DataCopyExtParams dataCopyParams(
            1, ElementsToBytes<ElementSrc>(tla::get<0>(dstTensor.originShape())), 0, 0, 0);
        auto dstOffset = dstTensor.layout()(dstTensor.coord());
        auto srcOffset = srcTensor.layout()(srcTensor.coord());
        if constexpr (AscendC::Std::is_one_of_v<
                          ElementSrc, float8_e4m3_t, float8_e5m2_t, float8_e8m0_t, hifloat8_t, float4_e2m1x2_t,
                          float4_e1m2x2_t>) {
            AscendC::DataCopyPad(
                dstTensor.data()[dstOffset].template ReinterpretCast<uint8_t>(),
                srcTensor.data()[srcOffset].template ReinterpretCast<uint8_t>(), dataCopyParams);
        } else {
            AscendC::DataCopyPad(dstTensor.data()[dstOffset], srcTensor.data()[srcOffset], dataCopyParams);
        }
    };
};
#endif
#if defined(CATLASS_ARCH) && (CATLASS_ARCH == 3511 || CATLASS_ARCH == 3512)
template <class ElementSrc, class ElementDst, class LayoutSrc, class LayoutDst, class CoordSrc, class CoordDst>
struct CopyUb2GmTla<
    Arch::Ascend950NX_RZ,
    tla::Tensor<AscendC::LocalTensor<ElementSrc>, LayoutSrc, CoordSrc, AscendC::TPosition::VECCALC>,
    tla::Tensor<AscendC::GlobalTensor<ElementDst>, LayoutDst, CoordDst, AscendC::TPosition::GM>,
    std::enable_if_t<tla::detail::isRowMajor<LayoutSrc>::value && tla::detail::isRowMajor<LayoutDst>::value>>
    : CopyUb2GmTla<
          Arch::Ascend950,
          tla::Tensor<AscendC::LocalTensor<ElementSrc>, LayoutSrc, CoordSrc, AscendC::TPosition::VECCALC>,
          tla::Tensor<AscendC::GlobalTensor<ElementDst>, LayoutDst, CoordDst, AscendC::TPosition::GM>,
          std::enable_if_t<tla::detail::isRowMajor<LayoutSrc>::value && tla::detail::isRowMajor<LayoutDst>::value>> {};
template <class ElementSrc, class ElementDst, class LayoutSrc, class LayoutDst, class CoordSrc, class CoordDst>
struct CopyUb2GmTla<
    Arch::Ascend950NX_ZR,
    tla::Tensor<AscendC::LocalTensor<ElementSrc>, LayoutSrc, CoordSrc, AscendC::TPosition::VECCALC>,
    tla::Tensor<AscendC::GlobalTensor<ElementDst>, LayoutDst, CoordDst, AscendC::TPosition::GM>,
    std::enable_if_t<tla::detail::isRowMajor<LayoutSrc>::value && tla::detail::isRowMajor<LayoutDst>::value>>
    : CopyUb2GmTla<
          Arch::Ascend950,
          tla::Tensor<AscendC::LocalTensor<ElementSrc>, LayoutSrc, CoordSrc, AscendC::TPosition::VECCALC>,
          tla::Tensor<AscendC::GlobalTensor<ElementDst>, LayoutDst, CoordDst, AscendC::TPosition::GM>,
          std::enable_if_t<tla::detail::isRowMajor<LayoutSrc>::value && tla::detail::isRowMajor<LayoutDst>::value>> {};
template <class ElementSrc, class ElementDst, class LayoutSrc, class LayoutDst, class CoordSrc, class CoordDst>
struct CopyUb2GmTla<
    Arch::Ascend950NX_RZ,
    tla::Tensor<AscendC::LocalTensor<ElementSrc>, LayoutSrc, CoordSrc, AscendC::TPosition::VECCALC>,
    tla::Tensor<AscendC::GlobalTensor<ElementDst>, LayoutDst, CoordDst, AscendC::TPosition::GM>,
    std::enable_if_t<tla::detail::isVector<LayoutSrc>::value && tla::detail::isVector<LayoutDst>::value>>
    : CopyUb2GmTla<
          Arch::Ascend950,
          tla::Tensor<AscendC::LocalTensor<ElementSrc>, LayoutSrc, CoordSrc, AscendC::TPosition::VECCALC>,
          tla::Tensor<AscendC::GlobalTensor<ElementDst>, LayoutDst, CoordDst, AscendC::TPosition::GM>,
          std::enable_if_t<tla::detail::isVector<LayoutSrc>::value && tla::detail::isVector<LayoutDst>::value>> {};
template <class ElementSrc, class ElementDst, class LayoutSrc, class LayoutDst, class CoordSrc, class CoordDst>
struct CopyUb2GmTla<
    Arch::Ascend950NX_ZR,
    tla::Tensor<AscendC::LocalTensor<ElementSrc>, LayoutSrc, CoordSrc, AscendC::TPosition::VECCALC>,
    tla::Tensor<AscendC::GlobalTensor<ElementDst>, LayoutDst, CoordDst, AscendC::TPosition::GM>,
    std::enable_if_t<tla::detail::isVector<LayoutSrc>::value && tla::detail::isVector<LayoutDst>::value>>
    : CopyUb2GmTla<
          Arch::Ascend950,
          tla::Tensor<AscendC::LocalTensor<ElementSrc>, LayoutSrc, CoordSrc, AscendC::TPosition::VECCALC>,
          tla::Tensor<AscendC::GlobalTensor<ElementDst>, LayoutDst, CoordDst, AscendC::TPosition::GM>,
          std::enable_if_t<tla::detail::isVector<LayoutSrc>::value && tla::detail::isVector<LayoutDst>::value>> {};
#endif

} // namespace Catlass::Epilogue::Tile

#endif // CATLASS_EPILOGUE_TILE_COPY_UB_TO_GM_TLA_HPP
