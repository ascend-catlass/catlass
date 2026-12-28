/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_GEMV_TILE_MATRIX_COPY_GM_TO_UB_HPP
#define CATLASS_GEMV_TILE_MATRIX_COPY_GM_TO_UB_HPP

#include <cstdint>
#include <limits>

#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemv/helper.hpp"

namespace Catlass::Gemv::Tile {

namespace detail {

struct MatrixCopyDesc {
    uint32_t mActual{0U};
    uint32_t nActual{0U};
    uint32_t dstRows{0U};
    uint32_t dstCols{0U};
    uint32_t innerActual{0U};
    uint32_t outerActual{0U};
    int64_t srcStride{0};
    int64_t dstStride{0};
    int64_t srcInnerStride{0};
    int64_t dstInnerStride{0};
};

template <class Element>
struct MatrixCopyGmToUbImpl {
    static constexpr uint32_t ALIGN = Gemv::helper::UBAlignHelper<Element>::ALIGN;
    static constexpr uint32_t MAX_BLOCK_COUNT = 4095U;
    static constexpr uint64_t MAX_U16 = 0xFFFFULL;
    static constexpr uint64_t MAX_U32 = 0xFFFFFFFFULL;

    CATLASS_DEVICE
    static bool Validate(MatrixCopyDesc const& desc)
    {
        if (desc.mActual == 0U || desc.nActual == 0U || desc.innerActual == 0U || desc.outerActual == 0U) {
            return false;
        }
        if (desc.dstRows < desc.mActual || desc.dstCols < desc.nActual) {
            return false;
        }
        if (desc.srcInnerStride != 1 || desc.dstInnerStride != 1) {
            return false;
        }

        uint64_t inner = static_cast<uint64_t>(desc.innerActual);
        uint64_t outer = static_cast<uint64_t>(desc.outerActual);
        uint64_t align = static_cast<uint64_t>(ALIGN);
        constexpr uint64_t elemBytes = sizeof(Element);
        if (desc.srcStride < static_cast<int64_t>(inner)) {
            return false;
        }
        if (desc.dstStride <= 0) {
            return false;
        }
        uint64_t dstStride = static_cast<uint64_t>(desc.dstStride);
        uint64_t alignedInner = RoundUp(inner, align);
        if (dstStride < alignedInner || (dstStride % align) != 0ULL || dstStride > MAX_U32) {
            return false;
        }
        if (dstStride > MAX_U32 / outer || inner > MAX_U32 / elemBytes) {
            return false;
        }

        uint64_t srcStride = static_cast<uint64_t>(desc.srcStride);
        uint64_t maxInt64 = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
        uint64_t lastOuter = outer - 1ULL;
        if (lastOuter > 0ULL && srcStride > maxInt64 / lastOuter) {
            return false;
        }
        if (lastOuter * srcStride > maxInt64 - inner) {
            return false;
        }
        return true;
    }

    CATLASS_DEVICE
    static void Copy(
        AscendC::LocalTensor<Element> const& dstTensor, AscendC::GlobalTensor<Element> const& srcTensor,
        MatrixCopyDesc const& desc)
    {
        if (!Validate(desc)) {
            return;
        }
        uint64_t inner = static_cast<uint64_t>(desc.innerActual);
        uint64_t outer = static_cast<uint64_t>(desc.outerActual);
        uint64_t align = static_cast<uint64_t>(ALIGN);
        constexpr uint64_t elemBytes = sizeof(Element);
        uint64_t alignedInner = RoundUp(inner, align);
        uint64_t srcStride = static_cast<uint64_t>(desc.srcStride);
        uint64_t dstStride = static_cast<uint64_t>(desc.dstStride);
        uint64_t copyBytes = inner * elemBytes;
        uint64_t srcGapElems = srcStride - inner;
        uint64_t dstGapBlocks = (dstStride - alignedInner) / align;

        bool alignedLength = (inner % align) == 0ULL;
        uint64_t blockLenBlocks = inner / align;
        uint64_t srcGapBlocks = srcGapElems / align;
        bool canDataCopy = alignedLength && (outer <= MAX_BLOCK_COUNT) && (blockLenBlocks <= MAX_U16) &&
                           (outer == 1ULL ||
                            (((srcStride % align) == 0ULL) && (srcGapBlocks <= MAX_U16) && (dstGapBlocks <= MAX_U16)));
        if (canDataCopy) {
            AscendC::DataCopyParams params;
            params.blockCount = static_cast<uint16_t>(outer);
            params.blockLen = static_cast<uint16_t>(blockLenBlocks);
            params.srcStride = (outer == 1ULL) ? 0U : static_cast<uint16_t>(srcGapBlocks);
            params.dstStride = (outer == 1ULL) ? 0U : static_cast<uint16_t>(dstGapBlocks);
            AscendC::DataCopy(dstTensor, srcTensor, params);
            return;
        }

        AscendC::DataCopyPadExtParams<Element> padParams(false, 0U, 0U, Element{});
        AscendC::DataCopyExtParams params;
        params.blockCount = 1U;
        params.blockLen = static_cast<uint32_t>(copyBytes);
        params.srcStride = 0U;
        params.dstStride = 0U;
        params.rsv = 0U;

        bool srcGapFitsU32 = srcGapElems <= MAX_U32 / elemBytes;
        bool singleDataCopyPad =
            (outer <= MAX_BLOCK_COUNT) && (outer == 1ULL || (srcGapFitsU32 && dstGapBlocks <= MAX_U16));
        if (singleDataCopyPad) {
            if (outer > 1ULL) {
                params.blockCount = static_cast<uint16_t>(outer);
                params.srcStride = static_cast<uint32_t>(srcGapElems * elemBytes);
                params.dstStride = static_cast<uint32_t>(dstGapBlocks);
            }
            AscendC::DataCopyPad(dstTensor, srcTensor, params, padParams);
            return;
        }

        for (uint32_t i = 0U; i < desc.outerActual; ++i) {
            uint64_t dstOffset = static_cast<uint64_t>(i) * dstStride;
            uint64_t srcOffset = static_cast<uint64_t>(i) * srcStride;
            AscendC::DataCopyPad(
                dstTensor[static_cast<uint32_t>(dstOffset)], srcTensor[static_cast<int64_t>(srcOffset)], params,
                padParams);
        }
    }
};

} // namespace detail

template <class ArchTag, class GmType>
struct MatrixCopyGmToUB {
    static_assert(DEPENDENT_FALSE<ArchTag>, "Unsupported copy gm to UB, can not find the specialization.");
};

/// Partial specialization for AtlasA2, RowMajor in and RowMajor out.
/// Matrix A confirm
template <class Element>
struct MatrixCopyGmToUB<Arch::AtlasA2, Gemm::GemmType<Element, layout::RowMajor>> {
    using LayoutDst = layout::RowMajor;
    using LayoutSrc = layout::RowMajor;

    // Methods

    CATLASS_DEVICE
    MatrixCopyGmToUB() {};

    CATLASS_DEVICE
    void operator()(
        AscendC::LocalTensor<Element> dstTensor, AscendC::GlobalTensor<Element> srcTensor, LayoutDst const& layoutDst,
        LayoutSrc const& layoutSrc)
    {
        uint32_t m_actual = layoutSrc.shape(0);
        uint32_t n_actual = layoutSrc.shape(1);
        detail::MatrixCopyDesc desc{
            m_actual,
            n_actual,
            layoutDst.shape(0),
            layoutDst.shape(1),
            n_actual,
            m_actual,
            layoutSrc.stride(0),
            layoutDst.stride(0),
            layoutSrc.stride(1),
            layoutDst.stride(1)};
        detail::MatrixCopyGmToUbImpl<Element>::Copy(dstTensor, srcTensor, desc);
    }
};

/// Partial specialization for AtlasA2, ColumnMajor in and ColumnMajor out.
/// Matrix A confirm
template <class Element>
struct MatrixCopyGmToUB<Arch::AtlasA2, Gemm::GemmType<Element, layout::ColumnMajor>> {
    using LayoutDst = layout::ColumnMajor;
    using LayoutSrc = layout::ColumnMajor;

    // Methods

    CATLASS_DEVICE
    MatrixCopyGmToUB() {};

    CATLASS_DEVICE
    void operator()(
        AscendC::LocalTensor<Element> const& dstTensor, AscendC::GlobalTensor<Element> const& srcTensor,
        LayoutDst const& layoutDst, LayoutSrc const& layoutSrc)
    {
        uint32_t m_actual = layoutSrc.shape(0);
        uint32_t n_actual = layoutSrc.shape(1);
        detail::MatrixCopyDesc desc{
            m_actual,
            n_actual,
            layoutDst.shape(0),
            layoutDst.shape(1),
            m_actual,
            n_actual,
            layoutSrc.stride(1),
            layoutDst.stride(1),
            layoutSrc.stride(0),
            layoutDst.stride(0)};
        detail::MatrixCopyGmToUbImpl<Element>::Copy(dstTensor, srcTensor, desc);
    }
};

} // namespace Catlass::Gemv::Tile

#endif // CATLASS_GEMV_TILE_MATRIX_COPY_GM_TO_UB_HPP
