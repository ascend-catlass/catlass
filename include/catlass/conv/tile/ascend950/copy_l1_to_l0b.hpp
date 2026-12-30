/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_CONV_TILE_ASCEND950_COPY_L1_TO_L0B_HPP
#define CATLASS_CONV_TILE_ASCEND950_COPY_L1_TO_L0B_HPP

#include "catlass/arch/arch.hpp"
#include "catlass/catlass.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "tla/tensor.hpp"

namespace Catlass::Conv::Tile {

namespace wgrad {

/// Fill the window fields of one Load3D descriptor from a filter geometry.
///
/// Local copy of the window exchange: this header owns the walk it describes,
/// so it must not include the forward L0A tile to borrow it.  The ten 8-bit
/// fields are the whole window contract and both copies write exactly the same
/// ones, which is why the body is repeated verbatim.
template <class Element, class FilterParams>
CATLASS_DEVICE void SetLoad3dWindowFields(
    AscendC::LoadData3DParamsV2<Element>& params, FilterParams const& filter, uint8_t const* pads)
{
    params.strideW = static_cast<uint8_t>(filter.strideW());
    params.strideH = static_cast<uint8_t>(filter.strideH());
    params.filterW = static_cast<uint8_t>(filter.kw());
    params.filterH = static_cast<uint8_t>(filter.kh());
    params.dilationFilterW = static_cast<uint8_t>(filter.dilationW());
    params.dilationFilterH = static_cast<uint8_t>(filter.dilationH());
    params.padList[0] = pads[0];
    params.padList[1] = pads[1];
    params.padList[2] = pads[2];
    params.padList[3] = pads[3];
}

} // namespace wgrad

/// CopyL1ToL0BTla, Ascend950, CI1KHKWCOCI0 in and nZ out.
template <class Element>
struct CopyL1ToL0BTla {
    static constexpr uint32_t ELE_NUM_PER_C0 = BytesToBits(BYTE_PER_C0) / SizeOfBits<Element>::value;

    // Methods

    CATLASS_DEVICE
    CopyL1ToL0BTla() {};

    template <class TensorDst, class TensorSrc>
    CATLASS_DEVICE void operator()(TensorDst const& dstTensor, TensorSrc const& srcTensor)
    {
        uint32_t cin1 = tla::get<0>(srcTensor.shape());
        uint32_t kh = tla::get<1>(srcTensor.shape());
        uint32_t kw = tla::get<2>(srcTensor.shape());
        uint32_t cout = tla::get<3>(srcTensor.shape());
        uint32_t coutOrg = tla::get<2>(srcTensor.stride()) / ELE_NUM_PER_C0;

        AscendC::LoadData2DParamsV2 loadDataParams;

        loadDataParams.mStartPosition = 0;
        loadDataParams.kStartPosition = 0;
        loadDataParams.mStep = CeilDiv<C0_NUM_PER_FRACTAL>(cout);
        loadDataParams.kStep = cin1 * kh * kw;
        loadDataParams.srcStride = CeilDiv<C0_NUM_PER_FRACTAL>(coutOrg);
        loadDataParams.dstStride = tla::get<1, 1>(dstTensor.shape());
        loadDataParams.ifTranspose = false;

        auto dstOffset = dstTensor.layout()(dstTensor.coord());
        auto srcOffset = srcTensor.layout()(srcTensor.coord());

        AscendC::LoadData(dstTensor.data()[dstOffset], srcTensor.data()[srcOffset], loadDataParams);
    }
};

/// L1 -> L0B of one weight-gradient X tile.
///
/// Load3D walks the staged CI1HWC0 map along the im2col lanes (K) and pixels (M).
/// Dense selects the 1x1 form with a unit filter and no padding.
template <class ArchTag, bool Dense>
struct CopyL1ToL0BWgrad {
    template <class TensorDst, class TensorSrc, class FilterParams>
    CATLASS_DEVICE void operator()(
        TensorDst const& dstTensor, TensorSrc const& srcTensor, FilterParams const& filterParams,
        uint8_t const* padList, uint32_t kStartPt, uint32_t mStartPt) const
    {
        // The two extents are properties of the destination tile: its N
        // (im2col-lane) size is the K extent of the walk and its K size is the
        // M extent, so the caller never restates them.
        uint32_t const kExtent = static_cast<uint32_t>(tla::get<1>(dstTensor.originShape()));
        uint32_t const mExtent = static_cast<uint32_t>(tla::get<0>(dstTensor.originShape()));
        using ElementSrc = typename TensorSrc::Element;
        constexpr uint32_t ELE_PER_C0 = BytesToBits(BYTE_PER_C0) / SizeOfBits<ElementSrc>::value;

        uint32_t const cin1 = static_cast<uint32_t>(tla::get<1>(srcTensor.shape()));
        uint32_t const l1H = static_cast<uint32_t>(tla::get<2>(srcTensor.shape()));
        uint32_t const l1W = static_cast<uint32_t>(tla::get<3>(srcTensor.shape()));

        AscendC::LoadData3DParamsV2<ElementSrc> loadDataParams;
        loadDataParams.padList[0] = 0;
        loadDataParams.padList[1] = 0;
        loadDataParams.padList[2] = 0;
        loadDataParams.padList[3] = 0;
        loadDataParams.l1H = static_cast<uint16_t>(l1H);
        loadDataParams.l1W = static_cast<uint16_t>(l1W);
        // Restrict the Load3D walk to the channel blocks in this source tile.
        loadDataParams.channelSize = static_cast<uint16_t>(cin1 * ELE_PER_C0);
        loadDataParams.kExtension = static_cast<uint16_t>(kExtent);
        loadDataParams.kStartPt = static_cast<uint16_t>(kStartPt);
        loadDataParams.strideW = 1;
        loadDataParams.strideH = 1;
        loadDataParams.filterW = 1;
        loadDataParams.filterH = 1;
        loadDataParams.dilationFilterW = 1;
        loadDataParams.dilationFilterH = 1;
        loadDataParams.enTranspose = false;
        loadDataParams.enSmallK = false;
        loadDataParams.padValue = ElementSrc(0);

        auto const dstOffset = dstTensor.layout()(dstTensor.coord());
        auto const srcOffset = srcTensor.layout()(srcTensor.coord());
        if constexpr (Dense) {
            loadDataParams.mStartPt = static_cast<uint16_t>(mStartPt);
            loadDataParams.mExtension = static_cast<uint16_t>(mExtent);
            uint16_t const dstGroups = static_cast<uint16_t>(CeilDiv<C0_NUM_PER_FRACTAL>(kExtent));
            AscendC::SetLoadDataRepeatWithStride({0, 1, 0, dstGroups});
            AscendC::LoadDataWithStride(dstTensor.data()[dstOffset], srcTensor.data()[srcOffset], loadDataParams);
        } else {
            wgrad::SetLoad3dWindowFields(loadDataParams, filterParams, padList);
            // Each nZ fractal row holds all tap/channel groups contiguously. Use unit stride
            // within a row and advance to the next row using the physical L0B pitch.
            AscendC::SetLoadDataRepeatWithStride({0, 1, 0, 1});
            auto const rowStride = tla::get<0, 1>(dstTensor.stride());
            for (uint32_t m = 0, row = 0; m < mExtent; m += C0_NUM_PER_FRACTAL, ++row) {
                loadDataParams.mStartPt = static_cast<uint16_t>(mStartPt + m);
                loadDataParams.mExtension = static_cast<uint16_t>(Min(mExtent - m, C0_NUM_PER_FRACTAL));
                AscendC::LoadDataWithStride(
                    dstTensor.data()[dstOffset + row * rowStride], srcTensor.data()[srcOffset], loadDataParams);
            }
        }
    }
};

} // namespace Catlass::Conv::Tile

// Dgrad independent interface additions.
// BEGIN DGRAD VIEW EXTENSIONS: original interfaces above are unchanged.
#include "catlass/gemm/tile/copy_l1_to_l0b.hpp"
#if (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510)
namespace Catlass::Conv::Tile {
template <
    class Element, bool Reverse = false, bool Transpose = false, uint32_t FilterArea = 0, bool SinglePatch = false>
struct CopyL1ToL0BView {
    using LayoutDst = layout::nZ;
    using LayoutSrc = layout::nZ;
    static constexpr uint32_t ELE_NUM_PER_C0 = BytesToBits(BYTE_PER_C0) / SizeOfBits<Element>::value;

    // Methods

    CATLASS_DEVICE
    CopyL1ToL0BView() {};

    template <class TensorDst, class TensorSrc>
    CATLASS_DEVICE void operator()(TensorDst const& dstTensor, TensorSrc const& srcTensor)
    {
        CopyL1ToL0BTla<Element>{}(dstTensor, srcTensor);
    }

    // Flat K is an explicit view of the resident BL1; matrix DMA stays in GEMM.
    template <class Dst, class Src>
    CATLASS_DEVICE void operator()(Dst const& dst, Src const& src, uint32_t start, uint32_t count) const
    {
        const uint32_t n = tla::get<3>(src.shape());
        const uint32_t originalN = tla::get<2>(src.stride()) / 16;
        using Copy = Gemm::Tile::CopyL1ToL0B<
            Arch::Ascend950, Gemm::GemmType<Element, layout::nZ, AscendC::TPosition::B1>,
            Gemm::GemmType<Element, layout::nZ, AscendC::TPosition::B2>>;
        Copy{}(
            dst.data()[dst.layout()(dst.coord())],
            src.data()[src.layout()(src.coord()) + uint64_t(start / 16) * CeilDiv(originalN, 16U) * 256],
            layout::nZ::template MakeLayout<Element>(count, n),
            layout::nZ::template MakeLayout<Element>(count, originalN));
    }

    template <class Dst>
    CATLASS_DEVICE void operator()(
        Dst const& dst, AscendC::LocalTensor<Element> const& src, uint32_t n, uint32_t channels, uint32_t taps,
        uint32_t start, uint32_t count) const
    {
        static_assert(Reverse, "Tap reversal must be explicitly selected");
        const uint32_t nBlocks = CeilDiv(n, 16U), roundedK = CeilDiv(channels, 16U) * 16;
        CopyReversed(
            dst.data()[dst.layout()(dst.coord())], src, nBlocks, start / 16, count / 16, taps, 0,
            Transpose ? 256 : taps * nBlocks * 256, Transpose ? roundedK * 16 : nBlocks * 256,
            Transpose ? roundedK * taps / 16 : nBlocks);
    }

    CATLASS_DEVICE void operator()(
        AscendC::LocalTensor<Element> const& dst, AscendC::LocalTensor<Element> const& src, LayoutDst const& dstLayout,
        LayoutSrc const& srcLayout, uint32_t nStart, uint32_t start, uint32_t count) const
    {
        static_assert(Reverse && Transpose && FilterArea > 0, "Explicit reversed patch policy required");
        const uint32_t nBlocks = CeilDiv(dstLayout.orgShape(1), 16U);
        const uint32_t sourceBlocks = SinglePatch ? FilterArea : srcLayout.orgShape(0) / 16;
        CopyReversed(
            dst, src, nBlocks, start / 16, count / 16, FilterArea, (nStart / 16) * sourceBlocks * 256, FilterArea * 256,
            256, sourceBlocks);
    }

private:
    // All reverse paths use one tap-to-address mapping and one LoadData encoder.
    CATLASS_DEVICE static void CopyReversed(
        AscendC::LocalTensor<Element> const& dst, AscendC::LocalTensor<Element> const& src, uint32_t nBlocks,
        uint32_t first, uint32_t blocks, uint32_t taps, uint32_t sourceBase, uint32_t groupPitch, uint32_t tapPitch,
        uint32_t sourceStride)
    {
        for (uint32_t j = 0; j < blocks; ++j) {
            const uint32_t q = first + j;
            const uint32_t source = sourceBase + (q / taps) * groupPitch + (taps - 1 - q % taps) * tapPitch;
            AscendC::LoadData2DParamsV2 params;
            params.mStartPosition = 0;
            params.kStartPosition = 0;
            params.mStep = Transpose ? 1 : nBlocks;
            params.kStep = Transpose ? nBlocks : 1;
            params.srcStride = sourceStride;
            params.dstStride = Transpose ? 1 : nBlocks;
            params.ifTranspose = Transpose;
            AscendC::LoadData(dst[j * nBlocks * 256], src[source], params);
        }
    }
};
} // namespace Catlass::Conv::Tile
#endif
// END DGRAD VIEW EXTENSIONS
#endif // CATLASS_CONV_TILE_ASCEND950_COPY_L1_TO_L0B_HPP
