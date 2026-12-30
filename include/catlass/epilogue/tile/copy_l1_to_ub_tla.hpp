/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_EPILOGUE_TILE_COPY_L1_TO_UB_TLA_HPP
#define CATLASS_EPILOGUE_TILE_COPY_L1_TO_UB_TLA_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

#if __has_include("ascendc/asc_devkit_version.h")
#include "ascendc/asc_devkit_version.h"
#endif

namespace Catlass::Epilogue::Tile {

template <class ArchTag, class TensorSrc, class TensorDst>
struct CopyL12UbTla {
    static_assert(DEPENDENT_FALSE<ArchTag>, "Unsupported L1 to UB tile copy");
};

#if (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510) || (defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510)
template <class TensorSrc, class TensorDst>
struct CopyL12UbTla<Arch::Ascend950, TensorSrc, TensorDst> {
    using Element = typename TensorSrc::Element;
    using SrcLayout = typename TensorSrc::Layout;
    using DstLayout = typename TensorDst::Layout;

    static constexpr bool mxA = tla::detail::isMxScaleForzZ<Element, SrcLayout>::value;
    static constexpr bool mxB = tla::detail::isMxScaleFornN<Element, SrcLayout>::value;
    static constexpr bool vector = tla::detail::isVector<SrcLayout>::value;
    static constexpr bool fromRow = tla::detail::isRowMajor<SrcLayout>::value;
    static constexpr bool toRow = tla::detail::isRowMajor<DstLayout>::value;
    static constexpr uint32_t elementBits = SizeOfBits<Element>::value;
    static constexpr uint32_t elementsPerBlock = BytesToBits(BYTE_PER_C0) / elementBits;
    static_assert(TensorSrc::position == AscendC::TPosition::A1 && TensorDst::position == AscendC::TPosition::VECCALC);
    static_assert(std::is_same_v<Element, typename TensorDst::Element>);
    static_assert(
        (vector && tla::detail::isVector<DstLayout>::value) || (fromRow && toRow) ||
            (mxA && tla::detail::isMxScaleForzZ<Element, DstLayout>::value) ||
            (mxB && tla::detail::isMxScaleFornN<Element, DstLayout>::value) ||
            (tla::detail::iszN<Element, SrcLayout>::value && (toRow || tla::detail::iszN<Element, DstLayout>::value ||
                                                              tla::detail::iszNUnAlign<Element, DstLayout>::value)),
        "Unsupported L1 to UB layout pair");

    CATLASS_DEVICE void operator()(TensorDst const& dst, TensorSrc const& src, uint8_t subBlockId = 0) const
    {
        constexpr unsigned columnIndex = vector ? 0 : 1;
        const uint32_t rows = vector ? 1 : tla::get<0>(src.originShape());
        const uint32_t cols = tla::get<columnIndex>(src.originShape());
        if (rows == 0 || cols == 0)
            return;

        const uint32_t srcPitch = pitchInBlocks(src);
        const uint32_t dstPitch = pitchInBlocks(dst);
        uint32_t count = 1;
        uint32_t length;
        uint32_t srcGap = 0;
        uint32_t dstGap = 0;
        uint32_t groups = 1;
        uint32_t srcGroupPitch = 0;
        uint32_t dstGroupPitch = 0;

        if constexpr (vector) {
            length = cols / elementsPerBlock;
        } else if constexpr (toRow && !fromRow) {
            // As for the reverse copy, walk the smaller of the row count and
            // the number of C0 columns. All pitches here are in device blocks.
            const uint32_t columnBlocks = CeilDiv<elementsPerBlock>(cols);
            length = 1;
            if (rows < columnBlocks) {
                count = columnBlocks;
                srcGap = srcPitch - 1;
                groups = rows;
                srcGroupPitch = 1;
                dstGroupPitch = dstPitch;
            } else {
                count = rows;
                dstGap = dstPitch - 1;
                groups = columnBlocks;
                srcGroupPitch = srcPitch;
                dstGroupPitch = 1;
            }
        } else {
            count = fromRow ? rows :
                    mxA     ? CeilDiv<C0_NUM_PER_FRACTAL>(rows) :
                    mxB     ? CeilDiv<C0_NUM_PER_FRACTAL>(cols) :
                              CeilDiv<elementsPerBlock>(cols);
            length = fromRow ? cols / elementsPerBlock : mxA ? CeilDiv<2>(cols) : mxB ? CeilDiv<2>(rows) : rows;
            srcGap = srcPitch - length;
            dstGap = dstPitch - length;
        }
        if (count == 1)
            srcGap = dstGap = 0;
        // A gap-free run can use one burst even when the group has more than
        // 4095 C0 blocks.
        const uint64_t mergedLength = static_cast<uint64_t>(count) * length;
        if (srcGap == 0 && dstGap == 0 && mergedLength <= UINT16_MAX) {
            length = static_cast<uint32_t>(mergedLength);
            count = 1;
        }

        uint32_t srcOffset = tileByteOffset(src, srcPitch);
        uint32_t dstOffset = tileByteOffset(dst, dstPitch);
        auto source = src.data().template ReinterpretCast<uint8_t>();
        auto destination = dst.data().template ReinterpretCast<uint8_t>();
        AscendC::DataCopyParams params(
            static_cast<uint16_t>(count), static_cast<uint16_t>(length), static_cast<uint16_t>(srcGap),
            static_cast<uint16_t>(dstGap));
        for (uint32_t group = 0; group < groups; ++group) {
            if (subBlockId == 0)
                copyToUb<0>(destination[dstOffset], source[srcOffset], params);
            else
                copyToUb<1>(destination[dstOffset], source[srcOffset], params);
            srcOffset += srcGroupPitch * BYTE_PER_C0;
            dstOffset += dstGroupPitch * BYTE_PER_C0;
        }
    }

private:
    template <uint8_t SubBlockId>
    CATLASS_DEVICE static void copyToUb(
        const AscendC::LocalTensor<uint8_t>& dst, const AscendC::LocalTensor<uint8_t>& src,
        const AscendC::DataCopyParams& params)
    {
#if ASC_DEVKIT_MAJOR == 9 && ASC_DEVKIT_MINOR == 0
        // CANN 9.0 lacks DataCopyL1ToUB. Keep the target sub-block an immediate.
        if ASCEND_IS_AIC {
            copy_cbuf_to_ubuf(
                (__ubuf__ void*)dst.GetPhyAddr(), (__cbuf__ void*)src.GetPhyAddr(), static_cast<bool>(SubBlockId),
                params.blockCount, params.blockLen, params.srcStride, params.dstStride);
        }
#else
        AscendC::DataCopyL1ToUB<uint8_t, SubBlockId>(dst, src, params);
#endif
    }

    template <class Tensor>
    CATLASS_DEVICE static uint32_t pitchInBlocks(Tensor const& tensor)
    {
        if constexpr (vector)
            return 0;
        else if constexpr (tla::detail::isRowMajor<typename Tensor::Layout>::value)
            return tla::get<0>(tensor.stride()) / elementsPerBlock;
        else if constexpr (mxA)
            return tla::get<0, 1>(tensor.stride()) / elementsPerBlock;
        else
            return tla::get<1, 1>(tensor.stride()) / elementsPerBlock;
    }

    template <class Tensor>
    CATLASS_DEVICE static uint32_t tileByteOffset(Tensor const& tensor, uint32_t pitch)
    {
        const uint32_t row = tla::get<0>(tensor.coord());
        // A linear view combines its coordinate offset with the backing
        // pointer before applying the DMA address alignment requirement.
        if constexpr (vector) {
            return row * elementBits / 8;
        } else {
            const uint32_t col = tla::get<1>(tensor.coord());
            if constexpr (mxA)
                return (row / C0_NUM_PER_FRACTAL * pitch + col / 2) * BYTE_PER_C0;
            else if constexpr (mxB)
                return (col / C0_NUM_PER_FRACTAL * pitch + row / 2) * BYTE_PER_C0;
            else if constexpr (tla::detail::isRowMajor<typename Tensor::Layout>::value)
                return row * pitch * BYTE_PER_C0 + col * elementBits / 8;
            else
                return (col / elementsPerBlock * pitch + row) * BYTE_PER_C0;
        }
    }
};
#endif

} // namespace Catlass::Epilogue::Tile

#endif // CATLASS_EPILOGUE_TILE_COPY_L1_TO_UB_TLA_HPP
