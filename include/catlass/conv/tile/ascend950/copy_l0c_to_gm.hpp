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

#ifndef CATLASS_CONV_TILE_ASCEND950_COPY_L0C_TO_GM_HPP
#define CATLASS_CONV_TILE_ASCEND950_COPY_L0C_TO_GM_HPP

#include "catlass/arch/arch.hpp"
#include "catlass/catlass.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/conv/tile/ascend950/copy_l0c_to_dst.hpp"
#include "tla/tensor.hpp"
#include "catlass/conv/tile/tile_copy_tla.hpp"

namespace Catlass::Conv::Tile {

constexpr AscendC::FixpipeConfig CFG_NCDHW_GM = {AscendC::CO2Layout::COLUMN_MAJOR, false};

/// Write L0C's spatial-by-channel matrix directly to physical NCDHW.
/// L0C(L0C layout) to an NCDHW output view, batched across H rows.
template <class TensorSrc, class TensorDst>
struct TileCopyTlaExt<Arch::Ascend950, TensorSrc, TensorDst, layout::L0C, layout::NCDHW> {
    CATLASS_DEVICE void operator()(TensorDst const& dst, TensorSrc const& src, uint8_t unitFlag = 0)
    {
        using ElementOut = typename TensorDst::Element;
        using ElementAccumulator = typename TensorSrc::Element;
        static_assert(TensorSrc::position == AscendC::TPosition::CO1 && TensorDst::position == AscendC::TPosition::GM);
        constexpr auto quantPre =
            CopyL0CToDstQuantMode<Arch::Ascend950, ElementAccumulator, ElementOut, ScaleGranularity::NO_QUANT>::VALUE;
        // Block constructs a five-axis GM view (1, validCout, 1, tileH, tileW).
        static_assert(tla::tuple_size<tla::remove_cvref_t<decltype(dst.originShape())>>::value == 5);
        const uint32_t tileH = tla::get<3>(dst.originShape());
        const uint32_t tileW = tla::get<4>(dst.originShape());
        const uint32_t validCout = tla::get<1>(dst.originShape());
        const uint32_t alignedM = tla::get<1, 1>(src.stride()) / 16;
        // L0C stores this rectangular HW tile as a compact MxN matrix. Use
        // C310's DN loop to describe all H rows in one Fixpipe instruction:
        // loop3 advances one compact tile row in L0C and one physical output
        // row in NCDHW GM. This preserves the global-W gap without issuing a
        // separate Fixpipe for every H row.
        AscendC::FixpipeParamsC310<AscendC::CO2Layout::COLUMN_MAJOR> params;
        params.nSize = validCout;
        params.mSize = tileW;
        params.srcStride = alignedM;
        params.dstStride = tla::get<1>(dst.stride());
        params.params.dnNum = tileH;
        params.params.srcNzMatrixStride = tileW;
        params.params.dstDnMatrixStride = tla::get<3>(dst.stride());
        params.params.srcNzC0Stride = 1;
        params.quantPre = quantPre;
        params.reluEn = false;
        params.unitFlag = unitFlag;
        AscendC::Fixpipe<ElementOut, ElementAccumulator, CFG_NCDHW_GM>(
            dst.data()[dst.layout()(dst.coord())], src.data()[src.layout()(src.coord())], params);
    }
};

template <
    class ArchTag, class TensorSrc, class TensorDst, ScaleGranularity DEQUANT_GRANULARITY = ScaleGranularity::NO_QUANT,
    bool ReluEnable = false>
struct CopyL0CToGmTla {
    static_assert(DEPENDENT_FALSE<ArchTag>, "Unsupported copy l0c to gm, can not find the specialization.");
};

template <class TensorSrc_, class TensorDst_, bool ReluEnable_>
struct CopyL0CToGmTla<Catlass::Arch::Ascend950, TensorSrc_, TensorDst_, ScaleGranularity::NO_QUANT, ReluEnable_> {
    using ArchTag = Catlass::Arch::Ascend950;
    using ElementDst = typename TensorDst_::Element;
    using ElementSrc = typename TensorSrc_::Element;
    static constexpr auto quantPre =
        CopyL0CToDstQuantMode<ArchTag, ElementSrc, ElementDst, ScaleGranularity::NO_QUANT>::VALUE;
    static constexpr auto reluEn = ReluEnable_;
    static constexpr uint32_t ELE_NUM_PER_C0 = BytesToBits(BYTE_PER_C0) / SizeOfBits<ElementDst>::value;

    template <class TensorDst, class TensorSrc>
    CATLASS_DEVICE void operator()(TensorDst const& dstTensor, TensorSrc const& srcTensor, uint8_t unitFlag = 0)
    {
        // compute sizes
        uint32_t coutRound = tla::get<1, 0>(srcTensor.shape()) * tla::get<1, 1>(srcTensor.shape());
        uint32_t howoRound = tla::get<0, 0>(srcTensor.shape()) * tla::get<0, 1>(srcTensor.shape());
        uint32_t hoActual = tla::get<2>(dstTensor.shape());
        uint32_t woActual = tla::get<3>(dstTensor.shape());

        AscendC::FixpipeParamsC310<AscendC::CO2Layout::NZ> intriParams;

        // Fixpipe layout information
        intriParams.nSize = coutRound;
        intriParams.mSize = woActual;
        intriParams.srcStride = howoRound;
        intriParams.dstStride = tla::get<1>(dstTensor.stride());

        // Fixpipe auxiliary arguments
        intriParams.quantPre = quantPre;
        intriParams.reluEn = reluEn;
        intriParams.unitFlag = unitFlag;

        int64_t dstOffset = dstTensor.layout()(dstTensor.coord());
        int64_t srcOffset = srcTensor.layout()(srcTensor.coord());
        int64_t srcOffsetInner = woActual * ELE_NUM_PER_C0;

        // Call AscendC Fixpipe
        for (int hoIdx = 0; hoIdx < hoActual; hoIdx++) {
            AscendC::Fixpipe<ElementDst, ElementSrc, AscendC::CFG_NZ>(
                dstTensor.data()[dstOffset], srcTensor.data()[srcOffset], intriParams);
            dstOffset += tla::get<2>(dstTensor.stride());
            srcOffset += srcOffsetInner;
        }
    }
};

/// L0C -> GM writeback of one weight-gradient tile.
///
/// The accumulator tile is an (m, n) FP32 fractal block and gradWeight is a real
/// OIHW/OIDHW tensor, so the store is one COLUMN_MAJOR burst: its m rows step by
/// the channel pitch, its n lanes are the C0 lanes of one channel block, and the
/// filter positions are walked inside the burst by `dnNum`.  The same burst
/// serves the windowed scatter and the flat 1x1 landing (where a store tile is a
/// single im2col period), so there is no second row-major form to keep.
///
/// `atomic` accumulates into gradWeight instead of overwriting it, which is how
/// the reduction split-K partitions after the first one publish their partial
/// sums.  The atomic mode is a device state, so the empty-tile check runs before
/// it is entered and an empty tile never leaves the pipe in accumulate mode.
template <class ArchTag, class ElementDst>
struct CopyL0CToGmWgrad {
    template <class TensorDst, class TensorSrc>
    CATLASS_DEVICE void operator()(TensorDst const& dstTensor, TensorSrc const& srcTensor, bool atomic) const
    {
        uint32_t const mRound =
            static_cast<uint32_t>(tla::get<0, 0>(srcTensor.shape()) * tla::get<0, 1>(srcTensor.shape()));
        uint32_t const withinBurst = static_cast<uint32_t>(tla::get<2>(dstTensor.shape()));
        uint32_t const lanes = static_cast<uint32_t>(tla::get<1>(dstTensor.shape()));
        uint32_t const rows = static_cast<uint32_t>(tla::get<0>(dstTensor.shape()));
        if (withinBurst == 0u || lanes == 0u || rows == 0u) {
            return;
        }
        auto const dstOffset = static_cast<uint64_t>(dstTensor.layout()(dstTensor.coord()));
        auto const srcOffset = static_cast<uint64_t>(srcTensor.layout()(srcTensor.coord()));

        if (atomic) {
            AscendC::SetAtomicAdd<ElementDst>();
        }
        AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::COLUMN_MAJOR> fp;
        fp.nSize = static_cast<uint16_t>(lanes);
        fp.mSize = static_cast<uint16_t>(withinBurst);
        fp.srcStride = static_cast<uint16_t>(withinBurst * mRound);
        fp.dstStride = static_cast<uint32_t>(tla::get<1>(dstTensor.stride()));
        fp.params.dnNum = static_cast<uint16_t>(rows);
        fp.params.srcNzMatrixStride = 1;
        fp.params.dstDnMatrixStride = static_cast<uint32_t>(tla::get<0>(dstTensor.stride()));
        fp.params.srcNzC0Stride = static_cast<uint16_t>(mRound);
        fp.quantPre = CopyL0CToDstQuantMode<ArchTag, float, ElementDst>::VALUE;
        fp.reluEn = false;
        fp.unitFlag = 0;
        AscendC::Fixpipe<ElementDst, float, AscendC::CFG_COLUMN_MAJOR>(
            dstTensor.data()[dstOffset], srcTensor.data()[srcOffset], fp);
        if (atomic) {
            AscendC::SetAtomicNone();
        }
    }
};

} // namespace Catlass::Conv::Tile

#include "catlass/gemm/tile/tile_copy_tla.hpp"
#include "catlass/gemm/tile/copy_l0c_to_gm.hpp"
// Dgrad independent interface additions.
// BEGIN DGRAD VIEW EXTENSIONS: original interfaces above are unchanged.

#if (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510)
namespace Catlass::Conv::Tile {
template <class ElementAccumulator, class ElementOut = ElementAccumulator>
struct CopyL0CToGmView {
    using ArchTag = Arch::Ascend950;
    using ElementDst = ElementOut;
    using ElementSrc = ElementAccumulator;
    static constexpr auto quantPre =
        CopyL0CToDstQuantMode<ArchTag, ElementSrc, ElementDst, ScaleGranularity::NO_QUANT>::VALUE;
    CATLASS_DEVICE static void StoreRows(
        AscendC::GlobalTensor<ElementOut> const& dstData, AscendC::LocalTensor<ElementAccumulator> const& srcData,
        uint32_t h, uint32_t w, uint32_t channels, uint32_t alignedM, uint32_t channelStride, uint32_t rowStride,
        uint8_t unitFlag = 0)
    {
        auto destinationLayout = tla::MakeLayout(
            tla::MakeShape(uint32_t(1), channels, uint32_t(1), h, w),
            tla::MakeStride(
                int64_t(0), int64_t(channelStride), int64_t(channelStride), int64_t(rowStride), tla::Int<1>{}));
        auto sourceLayout = tla::MakeLayout<ElementAccumulator, layout::L0C>(alignedM, channels);
        auto destination = tla::MakeTensor(dstData, destinationLayout, Arch::PositionGM{});
        auto source = tla::MakeTensor(srcData, sourceLayout, Arch::PositionL0C{});
        TileCopyTlaExt<Arch::Ascend950, decltype(source), decltype(destination), layout::L0C, layout::NCDHW>{}(
            destination, source, unitFlag);
    }
    static constexpr uint32_t kC0 = BytesToBits(BYTE_PER_C0) / SizeOfBits<ElementDst>::value;

    template <class TensorDst, class TensorSrc>
    CATLASS_DEVICE void operator()(TensorDst const& dstTensor, TensorSrc const& srcTensor, uint8_t unitFlag = 0)
    {
        const uint32_t mRound = tla::get<0, 0>(srcTensor.shape()) * tla::get<0, 1>(srcTensor.shape());
        const uint32_t nActual = tla::get<1>(srcTensor.originShape());
        const uint32_t tileH = tla::get<2>(dstTensor.shape());
        const uint32_t tileW = tla::get<3>(dstTensor.shape());
        const uint32_t fullHw = tla::get<1>(dstTensor.stride()) / kC0;
        const uint32_t fullW = tla::get<2>(dstTensor.stride()) / kC0;
        const uint32_t roundedChannels = tla::get<0>(dstTensor.stride()) / fullHw;
        const auto dstCoord = dstTensor.coord();
        const uint64_t dstOffset = (static_cast<uint64_t>(tla::get<0>(dstCoord)) * roundedChannels +
                                    static_cast<uint64_t>(tla::get<1>(dstCoord)) * kC0) *
                                       fullHw +
                                   static_cast<uint64_t>(tla::get<2>(dstCoord)) * fullW + tla::get<3>(dstCoord);
        const uint64_t srcOffset = srcTensor.layout()(srcTensor.coord());

        // NCHW is the shared NCDHW writeback with a unit depth. Only the
        // logical NC1HWC0 view and its element offsets need adaptation here.
        StoreRows(
            dstTensor.data()[dstOffset], srcTensor.data()[srcOffset], tileH, tileW, nActual, mRound, fullHw, fullW,
            unitFlag);
    }

    CATLASS_DEVICE void operator()(
        AscendC::GlobalTensor<ElementOut> const& dst, AscendC::LocalTensor<ElementAccumulator> const& src, uint32_t m,
        uint32_t n, uint32_t sourceStride, uint32_t channelStride) const
    {
        // Unit depth and one contiguous row reuse the original NCDHW Fixpipe encoder.
        StoreRows(dst, src, 1, m, n, sourceStride, channelStride, channelStride);
    }
    template <class TensorC>
    CATLASS_DEVICE void CopyL0CToGm(
        AscendC::GlobalTensor<ElementOut> const& dst, TensorC const& src, uint64_t offset, uint64_t spatial,
        uint32_t channels) const
    {
        Store(dst, src, offset, spatial, channels, 1);
    }

    template <class TensorC>
    CATLASS_DEVICE void Store(
        AscendC::GlobalTensor<ElementOut> const& dst, TensorC const& src, uint64_t offset, uint64_t spatial,
        uint32_t channels, uint32_t count) const
    {
        if (spatial <= UINT32_MAX) {
            auto tensor = tla::MakeTensor(
                dst[offset],
                tla::MakeLayout(tla::MakeShape(count, channels), tla::MakeStride(tla::Int<1>{}, uint32_t(spatial))),
                Arch::PositionGM{});
            Gemm::Tile::CopyL0CToGmTla<Arch::Ascend950, TensorC, decltype(tensor)>{}(tensor, src);
        } else {
            for (uint32_t channel = 0; channel < channels; ++channel) {
                auto tensor = tla::MakeTensor(
                    dst[offset + uint64_t(channel) * spatial],
                    tla::MakeLayout(tla::MakeShape(count, 1U), tla::MakeStride(tla::Int<1>{}, count)),
                    Arch::PositionGM{});
                auto column =
                    tla::MakeTensor(src.data(), src.layout(), tla::MakeCoord(0U, channel), Arch::PositionL0C{});
                Gemm::Tile::CopyL0CToGmTla<Arch::Ascend950, decltype(column), decltype(tensor)>{}(tensor, column);
            }
        }
    }
};

} // namespace Catlass::Conv::Tile
#endif
// END DGRAD VIEW EXTENSIONS
#endif // CATLASS_CONV_TILE_ASCEND950_COPY_L0C_TO_GM_HPP
