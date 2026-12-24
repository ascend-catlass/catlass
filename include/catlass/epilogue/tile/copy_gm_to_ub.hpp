/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it
 * and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the
 * "License").
 * Please refer to the License for details. You may not use this file except in compliance with the
 * License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 *
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_EPILOGUE_TILE_TILE_COPY_GM_TO_UB_HPP
#define CATLASS_EPILOGUE_TILE_TILE_COPY_GM_TO_UB_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/numeric_size.hpp"
#include "catlass/conv_coord.hpp"

namespace Catlass::Epilogue::Tile {

template <class ArchTag, class GmType>
struct CopyGm2Ub {
    static_assert(DEPENDENT_FALSE<ArchTag>, "Unsupported copy gm to ub, can not find the specialization.");
};

template <typename Element>
struct CopyGm2Ub<Arch::AtlasA2, Gemm::GemmType<Element, layout::RowMajor>> {
    using LayoutSrc = layout::RowMajor;
    using LayoutDst = layout::RowMajor;

    static constexpr uint32_t ELE_NUM_PER_BLK = BYTE_PER_BLK / sizeof(Element);

    CATLASS_DEVICE
    CopyGm2Ub() = default;

    CATLASS_DEVICE
    void operator()(
        AscendC::LocalTensor<Element> const& dstTensor, AscendC::GlobalTensor<Element> const& srcTensor,
        layout::RowMajor const& layoutDst, layout::RowMajor const& layoutSrc)
    {
        AscendC::DataCopyExtParams dataCopyParams(
            layoutSrc.shape(0), layoutSrc.shape(1) * sizeof(Element),
            (layoutSrc.stride(0) - layoutSrc.shape(1)) * sizeof(Element),
            (layoutDst.stride(0) - layoutDst.shape(1)) / ELE_NUM_PER_BLK, 0);
        AscendC::DataCopyPadExtParams<Element> padParams(false, 0, 0, 0);
        AscendC::DataCopyPad(dstTensor, srcTensor, dataCopyParams, padParams);
    };
};

template <typename Element>
struct CopyGm2Ub<Arch::AtlasA2, Gemm::GemmType<Element, layout::VectorLayout>> {
    using LayoutSrc = layout::VectorLayout;
    using LayoutDst = layout::VectorLayout;

    static constexpr uint32_t ELE_NUM_PER_BLK = BYTE_PER_BLK / sizeof(Element);

    CATLASS_DEVICE
    CopyGm2Ub() = default;

    CATLASS_DEVICE
    void operator()(
        AscendC::LocalTensor<Element> const& dstTensor, AscendC::GlobalTensor<Element> const& srcTensor,
        layout::VectorLayout const& layoutDst, layout::VectorLayout const& layoutSrc)
    {
        AscendC::DataCopyExtParams dataCopyParams(1, layoutSrc.shape(0) * sizeof(Element), 0, 0, 0);
        AscendC::DataCopyPadExtParams<Element> padParams(false, 0, 0, 0);
        AscendC::DataCopyPad(dstTensor, srcTensor, dataCopyParams, padParams);
    };
};

/// @brief This copy instruction used to copy per token scale from GM to UB.
/// Copy the scale of shape (m,1) on GM to the first column of shape (m,n) on UB,
/// and pad the first block of each row (i.e. pad to shape (m,8) when element type is float).
/// @tparam ArchTag: Architecture tag.
/// @tparam GmType: Type of data on GM.
template <class ArchTag, class GmType>
struct CopyPerTokenScale2Ub {
    static_assert(
        std::is_same_v<typename GmType::Layout, layout::ColumnMajor>, "Unsupported layout for CopyPerTokenScale2Ub.");

    using Element = typename GmType::Element;
    using LayoutSrc = typename GmType::Layout;
    using LayoutDst = layout::RowMajor;

    static constexpr uint32_t ELE_NUM_PER_BLK = BYTE_PER_BLK / sizeof(Element);

    CATLASS_DEVICE
    CopyPerTokenScale2Ub() = default;

    CATLASS_DEVICE
    void operator()(
        AscendC::LocalTensor<Element> const& dstTensor, AscendC::GlobalTensor<Element> const& srcTensor,
        LayoutDst const& layoutDst, LayoutSrc const& layoutSrc)
    {
        AscendC::DataCopyExtParams dataCopyParams;
        AscendC::DataCopyPadExtParams<Element> padParams;

        dataCopyParams.blockCount = layoutSrc.shape(0);
        dataCopyParams.blockLen = layoutSrc.shape(1) * sizeof(Element); // per token scale has only one column
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = (layoutDst.stride(0) - layoutDst.shape(1)) / ELE_NUM_PER_BLK;
        // Pad the data to the complete block
        padParams.isPad = true;
        padParams.leftPadding = 0;
        padParams.rightPadding = 0;

        AscendC::DataCopyPad(dstTensor, srcTensor, dataCopyParams, padParams);
    }
};

template <class ArchTag, class GmType>
struct CopyGm2UbAligned {
    static_assert(DEPENDENT_FALSE<ArchTag>, "Unsupported copy gm to ub aligned, can not find the specialization.");
};

template <typename Element>
struct CopyGm2UbAligned<Arch::AtlasA2, Gemm::GemmType<Element, layout::RowMajor>> {
    using LayoutSrc = layout::RowMajor;
    using LayoutDst = layout::RowMajor;

    static constexpr uint32_t ELE_NUM_PER_BLK = BYTE_PER_BLK / sizeof(Element);
    static constexpr uint32_t BLOCK_LEN_LIMIT = 65536;
    static constexpr uint32_t MAX_REPEAT = 4095;
    static constexpr uint32_t STRIDE_LIMIT = 65536;

    CATLASS_DEVICE
    CopyGm2UbAligned() = default;

    CATLASS_DEVICE
    void operator()(
        AscendC::LocalTensor<Element> const& dstTensor, AscendC::GlobalTensor<Element> const& srcTensor,
        layout::RowMajor const& layoutDst, layout::RowMajor const& layoutSrc)
    {
        uint32_t rows = layoutSrc.shape(0);
        uint32_t cols = layoutSrc.shape(1);
        uint32_t srcStride = (layoutSrc.stride(0) - layoutSrc.shape(1)) / ELE_NUM_PER_BLK;
        uint32_t dstStride = (layoutDst.stride(0) - layoutDst.shape(1)) / ELE_NUM_PER_BLK;

        if ((layoutSrc.shape(1) == layoutSrc.stride(0)) && (layoutDst.shape(1) == layoutDst.stride(0))) {
            DataCopy(dstTensor, srcTensor, rows * cols);
        } else if (srcStride < STRIDE_LIMIT && dstStride < STRIDE_LIMIT && (cols / ELE_NUM_PER_BLK) < BLOCK_LEN_LIMIT) {
            uint32_t rLoops = CeilDiv(rows, MAX_REPEAT);
            for (uint32_t i = 0; i < rLoops; ++i) {
                uint32_t rActual = (i < rLoops - 1) ? MAX_REPEAT : rows - i * MAX_REPEAT;
                AscendC::DataCopyParams dataCopyParams(rActual, cols / ELE_NUM_PER_BLK, srcStride, dstStride);
                DataCopy(
                    dstTensor[i * MAX_REPEAT * layoutDst.stride(0)], srcTensor[i * MAX_REPEAT * layoutSrc.stride(0)],
                    dataCopyParams);
            }
        } else {
            for (uint32_t i = 0; i < rows; ++i) {
                DataCopy(dstTensor[i * layoutDst.stride(0)], srcTensor[i * layoutSrc.stride(0)], cols);
            }
        }
    };
};

//////////////////////////// CopyGm2Ub(Ascend950, No TLA) ////////////////////////////
#if (defined(CATLASS_ARCH) && (CATLASS_ARCH == 3510 || CATLASS_ARCH == 3511 || CATLASS_ARCH == 3512)) || \
    (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 3511 || __NPU_ARCH__ == 3512))
// Partial specialization for CopyGm2Ub(Ascend950, No TLA), RowMajor in and RowMajor out.
template <class Element>
struct CopyGm2Ub<Arch::Ascend950, Gemm::GemmType<Element, layout::RowMajor>> {
    using LayoutSrc = layout::RowMajor;
    using LayoutDst = layout::RowMajor;
    static constexpr uint32_t ELE_NUM_PER_BLK = BYTE_PER_BLK / sizeof(Element);

    CATLASS_DEVICE
    CopyGm2Ub() = default;

    CATLASS_DEVICE
    void operator()(
        AscendC::LocalTensor<Element> const& dstTensor, AscendC::GlobalTensor<Element> const& srcTensor,
        layout::RowMajor const& layoutDst, layout::RowMajor const& layoutSrc)
    {
        AscendC::DataCopyExtParams dataCopyParams(
            layoutSrc.shape(0), layoutSrc.shape(1) * sizeof(Element),
            (layoutSrc.stride(0) - layoutSrc.shape(1)) * sizeof(Element),
            (layoutDst.stride(0) - layoutDst.shape(1)) / ELE_NUM_PER_BLK, 0);
        AscendC::DataCopyPadExtParams<Element> padParams(false, 0, 0, 0);
        AscendC::DataCopyPad(dstTensor, srcTensor, dataCopyParams, padParams);
    }
};
#if defined(CATLASS_ARCH) && (CATLASS_ARCH == 3511 || CATLASS_ARCH == 3512)
template <class Element>
struct CopyGm2Ub<Arch::Ascend950NX_RZ, Gemm::GemmType<Element, layout::RowMajor>>
    : CopyGm2Ub<Arch::Ascend950, Gemm::GemmType<Element, layout::RowMajor>> {};
template <class Element>
struct CopyGm2Ub<Arch::Ascend950NX_ZR, Gemm::GemmType<Element, layout::RowMajor>>
    : CopyGm2Ub<Arch::Ascend950, Gemm::GemmType<Element, layout::RowMajor>> {};
#endif

template <class Element>
struct CopyGm2Ub<Arch::Ascend950, Gemm::GemmType<Element, layout::VectorLayout>> {
    using LayoutSrc = layout::VectorLayout;
    using LayoutDst = layout::VectorLayout;
    static constexpr uint32_t ELE_NUM_PER_BLK = BYTE_PER_BLK / sizeof(Element);

    CATLASS_DEVICE
    CopyGm2Ub() = default;

    CATLASS_DEVICE
    void operator()(
        AscendC::LocalTensor<Element> const& dstTensor, AscendC::GlobalTensor<Element> const& srcTensor,
        layout::VectorLayout const& layoutDst, layout::VectorLayout const& layoutSrc)
    {
        AscendC::DataCopyExtParams dataCopyParams(1, layoutSrc.shape(0) * sizeof(Element), 0, 0, 0);
        if constexpr (AscendC::Std::is_one_of_v<
                          Element, float8_e4m3_t, float8_e5m2_t, float8_e8m0_t, float4_e2m1x2_t, float4_e1m2x2_t>) {
            AscendC::DataCopyPadExtParams<uint8_t> padParams(false, 0, 0, 0);
            AscendC::DataCopyPad(
                dstTensor.template ReinterpretCast<uint8_t>(), srcTensor.template ReinterpretCast<uint8_t>(),
                dataCopyParams, padParams);
        } else {
            AscendC::DataCopyPadExtParams<Element> padParams(false, 0, 0, 0);
            AscendC::DataCopyPad(dstTensor, srcTensor, dataCopyParams, padParams);
        }
    };
};
#if defined(CATLASS_ARCH) && (CATLASS_ARCH == 3511 || CATLASS_ARCH == 3512)
template <class Element>
struct CopyGm2Ub<Arch::Ascend950NX_RZ, Gemm::GemmType<Element, layout::VectorLayout>>
    : CopyGm2Ub<Arch::Ascend950, Gemm::GemmType<Element, layout::VectorLayout>> {};
template <class Element>
struct CopyGm2Ub<Arch::Ascend950NX_ZR, Gemm::GemmType<Element, layout::VectorLayout>>
    : CopyGm2Ub<Arch::Ascend950, Gemm::GemmType<Element, layout::VectorLayout>> {};
#endif

#endif // CATLASS_ARCH == 3510/3511/3512 || __NPU_ARCH__ == 3510/3511/3512

template <class Element>
struct CopyGm2UbAligned<Arch::Ascend950, Gemm::GemmType<Element, layout::RowMajor>> {
    using LayoutSrc = layout::RowMajor;
    using LayoutDst = layout::RowMajor;

    static constexpr uint32_t ELE_NUM_PER_BLK = BytesToBits(BYTE_PER_BLK) / SizeOfBits<Element>::value;
    static constexpr uint32_t BLOCK_LEN_LIMIT = 65536;
    static constexpr uint32_t MAX_REPEAT = 4095;
    static constexpr uint32_t STRIDE_LIMIT = 65536;

    CATLASS_DEVICE
    CopyGm2UbAligned() = default;

    CATLASS_DEVICE
    void operator()(
        AscendC::LocalTensor<Element> const& dstTensor, AscendC::GlobalTensor<Element> const& srcTensor,
        layout::RowMajor const& layoutDst, layout::RowMajor const& layoutSrc)
    {
        uint32_t rows = layoutSrc.shape(0);
        uint32_t cols = layoutSrc.shape(1);
        uint32_t srcStride = (layoutSrc.stride(0) - layoutSrc.shape(1)) / ELE_NUM_PER_BLK;
        uint32_t dstStride = (layoutDst.stride(0) - layoutDst.shape(1)) / ELE_NUM_PER_BLK;

        if ((cols == layoutSrc.stride(0)) && (layoutDst.shape(1) == layoutDst.stride(0))) {
            // continuous case
            DataCopy(dstTensor, srcTensor, rows * cols);
        } else if (srcStride < STRIDE_LIMIT && dstStride < STRIDE_LIMIT && (cols / ELE_NUM_PER_BLK) < BLOCK_LEN_LIMIT) {
            // "small" stride
            uint32_t rLoops = CeilDiv(rows, MAX_REPEAT);
            for (uint32_t i = 0; i < rLoops; ++i) {
                uint32_t rActual = (i < rLoops - 1) ? MAX_REPEAT : rows - i * MAX_REPEAT;
                AscendC::DataCopyParams dataCopyParams(rActual, cols / ELE_NUM_PER_BLK, srcStride, dstStride);
                DataCopy(
                    dstTensor[i * MAX_REPEAT * layoutDst.stride(0)], srcTensor[i * MAX_REPEAT * layoutSrc.stride(0)],
                    dataCopyParams);
            }
        } else {
            // long stride
            for (uint32_t i = 0; i < rows; ++i) {
                DataCopy(dstTensor[i * layoutDst.stride(0)], srcTensor[i * layoutSrc.stride(0)], cols);
            }
        }
    }
};
#if defined(CATLASS_ARCH) && (CATLASS_ARCH == 3511 || CATLASS_ARCH == 3512)
template <class Element>
struct CopyGm2UbAligned<Arch::Ascend950NX_RZ, Gemm::GemmType<Element, layout::RowMajor>>
    : CopyGm2UbAligned<Arch::Ascend950, Gemm::GemmType<Element, layout::RowMajor>> {};
template <class Element>
struct CopyGm2UbAligned<Arch::Ascend950NX_ZR, Gemm::GemmType<Element, layout::RowMajor>>
    : CopyGm2UbAligned<Arch::Ascend950, Gemm::GemmType<Element, layout::RowMajor>> {};
#endif

////////////////////////////////////////////////////////////
// NC1HWC0 specialized copies for Conv2d epilogue
////////////////////////////////////////////////////////////

template <typename Element>
struct CopyGm2Ub<Arch::AtlasA2, Gemm::GemmType<Element, layout::NC1HWC0>> {
    using LayoutSrc = layout::NC1HWC0;
    using LayoutDst = layout::RowMajor;

    static constexpr uint32_t C0_SIZE = BYTE_PER_C0 / sizeof(Element);

    CATLASS_DEVICE
    CopyGm2Ub() = default;

    CATLASS_DEVICE
    void operator()(
        AscendC::LocalTensor<Element> const& dstTensor, AscendC::GlobalTensor<Element> const& srcTensor,
        layout::RowMajor const& layoutDst, layout::NC1HWC0 const& layoutSrc, int64_t tileBaseOffset = 0,
        uint32_t localStart = 0)
    {
        uint32_t batch = layoutSrc.shape(0);
        uint32_t c1 = layoutSrc.shape(1);
        uint32_t h = layoutSrc.shape(2);
        uint32_t w = layoutSrc.shape(3);
        uint32_t c0 = layoutSrc.shape(4);

        uint32_t totalElements = batch * c1 * h * w * c0;
        uint32_t dstRows = layoutDst.shape(0);
        uint32_t dstCols = layoutDst.shape(1);
        uint32_t actualLen = dstRows * dstCols;

        if (actualLen >= totalElements) {
            actualLen = totalElements;
        }

        int64_t strideB = layoutSrc.stride(0);
        int64_t strideC1 = layoutSrc.stride(1);
        int64_t strideH = layoutSrc.stride(2);
        int64_t strideW = layoutSrc.stride(3);
        int64_t strideC0 = layoutSrc.stride(4);

        int64_t localFlat = localStart;
        uint32_t remainingElements = actualLen;
        uint32_t dstIdx = 0;

        while (remainingElements > 0) {
            uint32_t chunkSize = (remainingElements > C0_SIZE) ? C0_SIZE : remainingElements;

            uint32_t localC0 = localFlat % c0;
            uint32_t remIdx = localFlat / c0;
            uint32_t localW = remIdx % w;
            remIdx /= w;
            uint32_t localH = remIdx % h;
            remIdx /= h;
            uint32_t localC1 = remIdx % c1;
            uint32_t localB = remIdx / c1;

            int64_t gmOffset = tileBaseOffset + localB * strideB + localC1 * strideC1 + localH * strideH +
                               localW * strideW + localC0 * strideC0;

            AscendC::DataCopyExtParams copyParams(1, chunkSize * sizeof(Element), 0, 0, 0);
            AscendC::DataCopyPadExtParams<Element> padParams(false, 0, 0, 0);
            AscendC::DataCopyPad(dstTensor[dstIdx], srcTensor[gmOffset], copyParams, padParams);

            localFlat += chunkSize;
            dstIdx += chunkSize;
            remainingElements -= chunkSize;
        }
    };
};

#if (defined(CATLASS_ARCH) && (CATLASS_ARCH == 3510 || CATLASS_ARCH == 3511 || CATLASS_ARCH == 3512)) || \
    (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 3511 || __NPU_ARCH__ == 3512))
template <typename Element>
struct CopyGm2Ub<Arch::Ascend950, Gemm::GemmType<Element, layout::NC1HWC0>> {
    using LayoutSrc = layout::NC1HWC0;
    using LayoutDst = layout::RowMajor;

    static constexpr uint32_t C0_SIZE = BYTE_PER_C0 / sizeof(Element);

    CATLASS_DEVICE
    CopyGm2Ub() = default;

    CATLASS_DEVICE
    void operator()(
        AscendC::LocalTensor<Element> const& dstTensor, AscendC::GlobalTensor<Element> const& srcTensor,
        layout::RowMajor const& layoutDst, layout::NC1HWC0 const& layoutSrc, int64_t tileBaseOffset = 0,
        uint32_t localStart = 0)
    {
        uint32_t batch = layoutSrc.shape(0);
        uint32_t c1 = layoutSrc.shape(1);
        uint32_t h = layoutSrc.shape(2);
        uint32_t w = layoutSrc.shape(3);
        uint32_t c0 = layoutSrc.shape(4);

        uint32_t totalElements = batch * c1 * h * w * c0;
        uint32_t dstRows = layoutDst.shape(0);
        uint32_t dstCols = layoutDst.shape(1);
        uint32_t actualLen = dstRows * dstCols;

        if (actualLen >= totalElements) {
            actualLen = totalElements;
        }

        // tileBaseOffset is the absolute GM offset for the tile's local index 0
        // localStart is the starting local index within the tile
        int64_t strideB = layoutSrc.stride(0);
        int64_t strideC1 = layoutSrc.stride(1);
        int64_t strideH = layoutSrc.stride(2);
        int64_t strideW = layoutSrc.stride(3);
        int64_t strideC0 = layoutSrc.stride(4);

        int64_t localFlat = localStart;
        uint32_t remainingElements = actualLen;
        uint32_t dstIdx = 0;

        while (remainingElements > 0) {
            uint32_t chunkSize = (remainingElements > C0_SIZE) ? C0_SIZE : remainingElements;

            // Convert localFlat to tile-local NC1HWC0 coordinate
            uint32_t localC0 = localFlat % c0;
            uint32_t remIdx = localFlat / c0;
            uint32_t localW = remIdx % w;
            remIdx /= w;
            uint32_t localH = remIdx % h;
            remIdx /= h;
            uint32_t localC1 = remIdx % c1;
            uint32_t localB = remIdx / c1;

            // Compute absolute GM offset: tileBaseOffset + local coord * global strides
            int64_t gmOffset = tileBaseOffset + localB * strideB + localC1 * strideC1 + localH * strideH +
                               localW * strideW + localC0 * strideC0;

            AscendC::DataCopyExtParams copyParams(1, chunkSize * sizeof(Element), 0, 0, 0);
            AscendC::DataCopyPadExtParams<Element> padParams(false, 0, 0, 0);
            AscendC::DataCopyPad(dstTensor[dstIdx], srcTensor[gmOffset], copyParams, padParams);

            localFlat += chunkSize;
            dstIdx += chunkSize;
            remainingElements -= chunkSize;
        }
    };
};
#if defined(CATLASS_ARCH) && (CATLASS_ARCH == 3511 || CATLASS_ARCH == 3512)
template <typename Element>
struct CopyGm2Ub<Arch::Ascend950NX_RZ, Gemm::GemmType<Element, layout::NC1HWC0>>
    : CopyGm2Ub<Arch::Ascend950, Gemm::GemmType<Element, layout::NC1HWC0>> {};
template <typename Element>
struct CopyGm2Ub<Arch::Ascend950NX_ZR, Gemm::GemmType<Element, layout::NC1HWC0>>
    : CopyGm2Ub<Arch::Ascend950, Gemm::GemmType<Element, layout::NC1HWC0>> {};
#endif

#endif
} // namespace Catlass::Epilogue::Tile

// Dgrad independent interface additions.
#if (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510)
namespace Catlass::Epilogue::Tile {
template <class ArchTag, class Element, uint8_t Rank>
struct CopyGm2UbNd {
    static_assert(DEPENDENT_FALSE<ArchTag>, "Unsupported ND copy architecture");
};
template <class Element, uint8_t Rank>
struct CopyGm2UbNd<Arch::Ascend950, Element, Rank> {
    static_assert(Rank >= 1 && Rank <= 3);
    using Params = AscendC::NdDmaParams<Element, Rank>;
    CATLASS_DEVICE static void Axis(
        Params& p, uint8_t axis, uint32_t count, uint64_t sourceStride, uint32_t destinationStride, uint32_t right = 0)
    {
        p.loopInfo.loopSize[axis] = count;
        p.loopInfo.loopSrcStride[axis] = sourceStride;
        p.loopInfo.loopDstStride[axis] = destinationStride;
        p.loopInfo.loopLpSize[axis] = 0;
        p.loopInfo.loopRpSize[axis] = right;
    }
    // Rows and pitches are physical storage contracts. IndividualRows keeps
    // the tail-safe issue policy explicit for mixed AIV producers.
    template <bool IndividualRows>
    CATLASS_DEVICE static void PaddedRows(
        AscendC::LocalTensor<Element> const& dst, AscendC::GlobalTensor<Element> const& src, uint32_t rows,
        uint32_t columns, uint64_t sourcePitch, uint32_t destinationPitch, uint8_t left, uint8_t right)
    {
        constexpr uint32_t elementsPerBlock = BYTE_PER_BLK / sizeof(Element);
        const uint32_t paddedColumns = left + columns + right;
        AscendC::DataCopyExtParams params;
        params.blockCount = IndividualRows ? 1 : rows;
        params.blockLen = columns * sizeof(Element);
        params.srcStride = IndividualRows ? 0 : static_cast<int64_t>(sourcePitch * sizeof(Element) - params.blockLen);
        params.dstStride = IndividualRows ? 0 : (destinationPitch - paddedColumns) / elementsPerBlock;
        AscendC::DataCopyPadExtParams<Element> padding(true, left, right, 0);
        if constexpr (IndividualRows) {
            for (uint32_t row = 0; row < rows; ++row) {
                AscendC::DataCopyPad(dst[row * destinationPitch], src[row * sourcePitch], params, padding);
            }
        } else {
            AscendC::DataCopyPad(dst, src, params, padding);
        }
    }

    // Scratch preparation for padded rows. The caller owns all pipe events.
    CATLASS_DEVICE static void ClearPadding(AscendC::LocalTensor<Element> const& dst, uint32_t elements)
    {
        static_assert(sizeof(Element) == sizeof(uint16_t));
        AscendC::Duplicate<uint16_t>(dst.template ReinterpretCast<uint16_t>(), uint16_t(0), elements);
    }

    CATLASS_DEVICE static void CopyPaddingPrefix(
        AscendC::LocalTensor<Element> const& dst, AscendC::LocalTensor<Element> const& src, uint32_t rows,
        uint32_t columns, uint32_t destinationPitch, uint32_t sourcePitch)
    {
        static_assert(sizeof(Element) == sizeof(uint16_t));
        auto dstBits = dst.template ReinterpretCast<uint16_t>();
        auto srcBits = src.template ReinterpretCast<uint16_t>();
        for (uint32_t row = 0; row < rows; ++row) {
            for (uint32_t column = 0; column < columns; ++column) {
                dstBits.SetValue(row * destinationPitch + column, srcBits.GetValue(row * sourcePitch + column));
            }
        }
    }

    // Scalar fallback for an explicit padded C0 filter storage contract.
    CATLASS_DEVICE void operator()(
        AscendC::LocalTensor<Element> const& dst, AscendC::GlobalTensor<Element> const& src, Params const& params) const
    {
        AscendC::DataCopy<Element, Rank>(dst, src, params);
    }
};

} // namespace Catlass::Epilogue::Tile

#endif
#endif
