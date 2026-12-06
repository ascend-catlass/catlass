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
