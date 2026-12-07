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

#ifndef CATLASS_CONV_TILE_ASCEND950_COPY_GM_TO_L1_HPP
#define CATLASS_CONV_TILE_ASCEND950_COPY_GM_TO_L1_HPP

#include <type_traits>

#include "catlass/arch/arch.hpp"
#include "catlass/catlass.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "tla/tensor.hpp"
#include "catlass/conv/tile/tile_copy_tla.hpp"

namespace Catlass::Conv::Tile {

/// AL1 spatial organization used by the Ascend 950 Conv3D loader.
///
/// The mode describes the consumer's spatial iteration. Descriptor formation
/// itself is geometry driven: every complete-row tile may merge consecutive
/// depth slices, while partial-width tiles use one Dn2Nz matrix per row.
enum class Conv3dL1LoadMode : uint8_t
{
    Hw,
    M,
};

enum class Conv3dL1Source : uint8_t
{
    Gm,
    Zero,
};

/// NCDHW in GM to NDC1HWC0 in L1. One batch view is copied per call.
/// Source axes: N,C,D,H,W; destination axes: N,D,C1,H,W,C0.
/// The C1 stride includes any pointwise M padding. Depth and row strides
/// preserve the existing batched Dn2Nz instruction organization.
template <class TensorSrc, class TensorDst>
struct TileCopyTlaExt<Arch::Ascend950, TensorSrc, TensorDst, layout::NCDHW, layout::NDC1HWC0> {
    CATLASS_DEVICE void operator()(
        TensorDst const& dst, TensorSrc const& src, Conv3dL1Source source = Conv3dL1Source::Gm)
    {
        using Element = typename TensorSrc::Element;
        static_assert(TensorSrc::position == AscendC::TPosition::GM && TensorDst::position == AscendC::TPosition::A1);
        static_assert(std::is_same_v<Element, typename TensorDst::Element> && sizeof(Element) == 2);
        const uint32_t validH = tla::get<3>(src.originShape());
        const uint32_t validW = tla::get<4>(src.originShape());
        static_assert(tla::tuple_size<tla::remove_cvref_t<decltype(src.originShape())>>::value == 5);
        static_assert(tla::tuple_size<tla::remove_cvref_t<decltype(dst.shape())>>::value == 6);
        const uint32_t validCin = tla::get<1>(src.originShape());
        const uint32_t channelPlanes = tla::get<2>(dst.shape());
        const uint32_t depthSlices = tla::get<1>(dst.shape());
        const uint32_t storageM = tla::get<2>(dst.stride()) / 16;
        auto dstTensor = dst.data()[dst.layout()(dst.coord())];
        if (source == Conv3dL1Source::Zero || validCin < channelPlanes * 16 || validH * validW < storageM) {
            AscendC::InitConstValueParams<Element> zeroParams;
            zeroParams.repeatTimes = 1;
            zeroParams.blockNum = depthSlices * channelPlanes * storageM;
            zeroParams.dstGap = 0;
            zeroParams.initValue = 0;
            AscendC::InitConstValue(dstTensor, zeroParams);
            if (source == Conv3dL1Source::Zero) {
                return;
            }
            AscendC::PipeBarrier<PIPE_MTE2>();
        }
        const uint32_t sourceW = tla::get<3>(src.stride());
        AscendC::Dn2NzParams params;
        if (validW == sourceW && depthSlices > 1) {
            params.dnNum = depthSlices;
            params.nValue = validH * sourceW;
            params.srcDnMatrixStride = tla::get<2>(src.stride());
            params.dstNzMatrixStride = tla::get<1>(dst.stride());
        } else if (validW == sourceW) {
            params.dnNum = 1;
            params.nValue = validH * validW;
            params.srcDnMatrixStride = 0;
            params.dstNzMatrixStride = 0;
        } else {
            params.dnNum = validH;
            params.nValue = validW;
            params.srcDnMatrixStride = sourceW;
            params.dstNzMatrixStride = tla::get<3>(dst.stride());
        }
        params.dValue = validCin;
        // Adjacent single-channel starts in GM are one full D*H*W plane apart.
        params.srcDValue = tla::get<1>(src.stride());
        params.dstNzC0Stride = storageM;
        params.dstNzNStride = tla::get<4>(dst.stride()) / 16;
        AscendC::DataCopy<Element>(dstTensor, src.data()[src.layout()(src.coord())], params);
    }
};

/// Contiguous bias vector with a logical GM length and aligned L1 storage.
/// Keep the exact zero-fill, barrier and DataCopyPad sequence used by Conv3D.
template <class TensorSrc, class TensorDst>
struct TileCopyTlaExt<Arch::Ascend950, TensorSrc, TensorDst, layout::VectorLayout, layout::VectorLayout> {
    CATLASS_DEVICE void operator()(TensorDst const& dst, TensorSrc const& src)
    {
        using Element = typename TensorSrc::Element;
        static_assert(TensorSrc::position == AscendC::TPosition::GM && TensorDst::position == AscendC::TPosition::A1);
        static_assert(std::is_same_v<Element, typename TensorDst::Element>);
        const uint32_t alignedElements = tla::get<0>(dst.shape());
        const uint32_t actualElements = tla::get<0>(src.originShape());
        auto dstTensor = dst.data()[dst.layout()(dst.coord())];
        auto srcTensor = src.data()[src.layout()(src.coord())];
        AscendC::InitConstValueParams<Element> initParams;
        initParams.repeatTimes = 1;
        initParams.blockNum = alignedElements * sizeof(Element) / BYTE_PER_C0;
        initParams.dstGap = 0;
        initParams.initValue = 0;
        AscendC::InitConstValue<Element>(dstTensor, initParams);
        AscendC::PipeBarrier<PIPE_MTE2>();
        AscendC::DataCopyParams copyParams(1, actualElements * sizeof(Element), 0, 0);
        const uint8_t rightPadding = static_cast<uint8_t>(
            CeilDiv(actualElements * sizeof(Element), BYTE_PER_C0) * BYTE_PER_C0 / sizeof(Element) - actualElements);
        AscendC::DataCopyPadParams padParams(true, 0, rightPadding, 0);
        AscendC::DataCopyPad<Element>(dstTensor, srcTensor, copyParams, padParams);
    }
};

/// OIDHW weights in GM to nZ(K,N) in L1. K follows Kd,Cin1,Kh,Kw,Cin0.
/// Source shape describes full weight strides; source coordinate is the first
/// Cout/Cin/Kd element. Destination originShape carries the valid Cout tail.
template <class TensorSrc, class TensorDst>
struct TileCopyTlaExt<Arch::Ascend950, TensorSrc, TensorDst, layout::NCDHWFilter, layout::nZ> {
    CATLASS_DEVICE void operator()(TensorDst const& dst, TensorSrc const& src)
    {
        using Element = typename TensorSrc::Element;
        static_assert(TensorSrc::position == AscendC::TPosition::GM && TensorDst::position == AscendC::TPosition::A1);
        static_assert(std::is_same_v<Element, typename TensorDst::Element> && sizeof(Element) == 2);
        auto dstTensor = dst.data()[dst.layout()(dst.coord())];
        auto srcTensor = src.data();
        constexpr uint32_t C0 = 16;
        const uint32_t cin = tla::get<1>(src.shape());
        const uint32_t kdSize = tla::get<2>(src.shape());
        const uint32_t khkw = tla::get<3>(src.shape()) * tla::get<4>(src.shape());
        const uint32_t cin1 = CeilDiv(cin, C0);
        const uint32_t currentK = tla::get<0>(dst.originShape());
        const uint32_t currentN = tla::get<1, 0>(dst.shape()) * tla::get<1, 1>(dst.shape());
        const uint32_t coutStart = tla::get<0>(src.coord());
        const uint32_t firstPlane = tla::get<2>(src.coord()) * cin1 + tla::get<1>(src.coord()) / C0;
        uint32_t actualN = tla::get<1>(dst.originShape());
        const uint32_t currentPlanes = CeilDiv(currentK, khkw * C0);
        actualN = Min(actualN, currentN);

        const bool needsPadding = actualN < currentN || cin % C0 != 0;
        if (needsPadding) {
            AscendC::InitConstValueParams<Element> zeroParams;
            zeroParams.repeatTimes = 1;
            zeroParams.blockNum = CeilDiv(currentK * currentN, C0);
            zeroParams.dstGap = 0;
            zeroParams.initValue = 0;
            AscendC::InitConstValue(dstTensor, zeroParams);
            // The following Dn2Nz writes only the valid Cin/Cout rectangle.
            // Keep the zero-fill and conversion ordered on MTE2 so padded K/N
            // lanes cannot race with the wider pointwise BL1 transfer.
            AscendC::PipeBarrier<PIPE_MTE2>();
        }

        const uint32_t firstCin1 = firstPlane % cin1;
        // Match CANN's NCDHW weight path: one Dn2Nz descriptor covers all
        // contiguous Cin channels in the same Kd plane.  A segment crossing a
        // Kd boundary is split into maximal contiguous Cin groups, one per Kd.
        if (firstCin1 + currentPlanes <= cin1) {
            const uint32_t kd = firstPlane / cin1;
            const uint32_t cinStart = firstCin1 * C0;
            const uint32_t actualCin = Min(currentPlanes * C0, cin - cinStart);
            const uint64_t srcOffset = static_cast<uint64_t>(coutStart) * tla::get<0>(src.stride()) +
                                       static_cast<uint64_t>(cinStart) * tla::get<1>(src.stride()) +
                                       static_cast<uint64_t>(kd) * tla::get<2>(src.stride());

            AscendC::Dn2NzParams params;
            params.dnNum = actualN;
            params.nValue = khkw;
            params.dValue = actualCin;
            params.srcDnMatrixStride = tla::get<0>(src.stride());
            params.srcDValue = tla::get<1>(src.stride());
            params.dstNzC0Stride = tla::get<0, 1>(dst.stride()) / C0 * khkw;
            params.dstNzNStride = tla::get<0, 1>(dst.stride()) / C0;
            params.dstNzMatrixStride = tla::get<1, 0>(dst.stride());
            AscendC::DataCopy<Element>(dstTensor, srcTensor[srcOffset], params);
            return;
        }

        for (uint32_t planeIter = 0; planeIter < currentPlanes;) {
            const uint32_t plane = firstPlane + planeIter;
            const uint32_t kd = plane / cin1;
            const uint32_t cinStart = (plane % cin1) * C0;
            const uint32_t channelPlanes = Min(currentPlanes - planeIter, cin1 - plane % cin1);
            const uint32_t actualCin = Min(channelPlanes * C0, cin - cinStart);
            const uint64_t srcOffset = static_cast<uint64_t>(coutStart) * tla::get<0>(src.stride()) +
                                       static_cast<uint64_t>(cinStart) * tla::get<1>(src.stride()) +
                                       static_cast<uint64_t>(kd) * tla::get<2>(src.stride());
            const uint32_t dstK = planeIter * khkw * C0;

            AscendC::Dn2NzParams params;
            params.dnNum = actualN;
            params.nValue = khkw;
            params.dValue = actualCin;
            params.srcDnMatrixStride = tla::get<0>(src.stride());
            params.srcDValue = tla::get<1>(src.stride());
            params.dstNzC0Stride = tla::get<0, 1>(dst.stride()) / C0 * khkw;
            params.dstNzNStride = tla::get<0, 1>(dst.stride()) / C0;
            params.dstNzMatrixStride = tla::get<1, 0>(dst.stride());
            AscendC::DataCopy<Element>(
                dstTensor[dst.layout()(tla::MakeCoord(dstK, uint32_t(0)))], srcTensor[srcOffset], params);
            planeIter += channelPlanes;
        }
    }
};

/// CopyGmToL1ATla, Ascend950, NC1HWC0 in and NC1HWC0 out.
template <class Element>
struct CopyGmToL1ATla {
    static constexpr uint32_t ELE_NUM_PER_C0 = BytesToBits(BYTE_PER_C0) / SizeOfBits<Element>::value;

    // Methods

    CATLASS_DEVICE
    CopyGmToL1ATla() {};

    template <class TensorDst, class TensorSrc>
    CATLASS_DEVICE void operator()(TensorDst const& dstTensor, TensorSrc const& srcTensor)
    {
        uint32_t cin1Actual = tla::get<1>(srcTensor.shape());
        uint32_t hiActual = tla::get<2>(srcTensor.shape());
        uint32_t wiActual = tla::get<3>(srcTensor.shape());
        uint32_t srcStrideCin1 = tla::get<1>(srcTensor.stride()); // Hi * Wi * ELE_NUM_PER_C0
        uint32_t dstStrideCin1 = tla::get<1>(dstTensor.stride()); // Hi * Wi * ELE_NUM_PER_C0
        uint32_t wiOrg = tla::get<2>(srcTensor.stride()) / ELE_NUM_PER_C0;

        int64_t dstOffset = dstTensor.layout()(dstTensor.coord());
        int64_t srcOffset = srcTensor.layout()(srcTensor.coord());

        for (int cin1Idx = 0; cin1Idx < cin1Actual; cin1Idx++) {
            AscendC::DataCopy(
                dstTensor.data()[dstOffset], srcTensor.data()[srcOffset],
                {
                    static_cast<uint16_t>(hiActual),         // blockCount 连续传输数据块个数
                    static_cast<uint16_t>(wiActual),         // blockLen 每个连续传输数据块长度(32Bytes)
                    static_cast<uint16_t>(wiOrg - wiActual), // srcStride 相邻连续数据块的间隔(32Bytes)
                    0                                        // dstStride 相邻连续数据块间的间隔(32Bytes)
                });
            srcOffset += srcStrideCin1;
            dstOffset += dstStrideCin1;
        }
    }
};

/// CopyGmToL1BTla, Ascend950, CI1KHKWCOCI0 in and CI1KHKWCOCI0 out.
template <class Element>
struct CopyGmToL1BTla {
    static constexpr uint32_t ELE_NUM_PER_C0 = BytesToBits(BYTE_PER_C0) / SizeOfBits<Element>::value;

    // Methods

    CATLASS_DEVICE
    CopyGmToL1BTla() {};

    template <class TensorDst, class TensorSrc>
    CATLASS_DEVICE void operator()(TensorDst const& dstTensor, TensorSrc const& srcTensor)
    {
        uint32_t cin1Actual = tla::get<0>(srcTensor.shape());
        uint32_t KhKw = tla::get<1>(srcTensor.shape()) * tla::get<2>(srcTensor.shape());
        uint32_t coutActual = tla::get<3>(srcTensor.shape());
        uint32_t coutRound = tla::get<3>(dstTensor.shape());
        uint32_t coutOrg = tla::get<2>(srcTensor.stride()) / ELE_NUM_PER_C0;

        auto dstOffset = dstTensor.layout()(dstTensor.coord());
        auto srcOffset = srcTensor.layout()(srcTensor.coord());

        AscendC::DataCopy(
            dstTensor.data()[dstOffset], srcTensor.data()[srcOffset],
            AscendC::DataCopyParams(
                cin1Actual * KhKw,     // blockCount 连续传输数据块个数
                coutActual,            // blockLen 每个连续传输数据块长度
                coutOrg - coutActual,  // 源操作数，相邻连续数据块的间隔(32Bytes)
                coutRound - coutActual // 目的操作数，相邻连续数据块间的间隔(32Bytes)
                ));
    }
};

namespace wgrad {

/// Narrow fields of the data-copy descriptors (ndNum/dnNum, nValue, the two
/// nZ strides) are 16 bit on this architecture.
constexpr uint32_t FIELD_LIMIT = 32768;

/// Destination pitches of one nZ landing, in descriptor units: the C0 pitch and
/// the n pitch count 32-byte blocks, the matrix pitch counts elements.
struct NzPitches {
    uint16_t c0Stride{1};
    uint16_t nStride{1};
};

/// Pitches of a zN / nZ L1 landing: the n axis steps one 32-byte block, the C0
/// axis steps a whole set of 16-lane rows, the matrix axis is the row pitch.
template <class TensorDst>
CATLASS_DEVICE NzPitches PitchesOfZ(TensorDst const& dst)
{
    NzPitches p;
    p.nStride = static_cast<uint16_t>(tla::get<1, 0>(dst.stride()) / C0_NUM_PER_FRACTAL);
    p.c0Stride = static_cast<uint16_t>(tla::get<0, 1>(dst.stride()) / C0_NUM_PER_FRACTAL);
    return p;
}

/// Pitches of a CI1HWC0 L1 map ([batch][cin1][h][w][c0]): one 16-lane row of the
/// map is one 32-byte block, so the C0 pitch is the pixel count and the row
/// pitch is one row of pixels.
template <class TensorDst>
CATLASS_DEVICE NzPitches PitchesOfFmap(TensorDst const& dst)
{
    uint32_t const h = static_cast<uint32_t>(tla::get<2>(dst.shape()));
    uint32_t const w = static_cast<uint32_t>(tla::get<3>(dst.shape()));
    NzPitches p;
    p.c0Stride = static_cast<uint16_t>(h * w);
    p.nStride = 1;
    return p;
}

template <class TensorDst>
CATLASS_DEVICE NzPitches PitchesOf(TensorDst const& dst)
{
    if constexpr (TensorDst::rank == 5) {
        return PitchesOfFmap(dst);
    } else {
        return PitchesOfZ(dst);
    }
}

} // namespace wgrad

/// GM -> L1 nZ, Dn source: the source is read as rank-3 [matrix][d][n] with the
/// n axis contiguous.  Every window stage uses this form - one matrix per output
/// row (2d) or per output depth slice (3d), with the C0 lanes walked by the
/// source pitch.
template <class ArchTag>
struct CopyGmToL1DnWgrad {
    template <class TensorDst, class TensorSrc>
    CATLASS_DEVICE void operator()(TensorDst const& dstTensor, TensorSrc const& srcTensor) const
    {
        uint32_t const matrices = static_cast<uint32_t>(tla::get<0>(srcTensor.shape()));
        uint32_t const dLength = static_cast<uint32_t>(tla::get<1>(srcTensor.shape()));
        uint32_t const nLength = static_cast<uint32_t>(tla::get<2>(srcTensor.shape()));
        if (matrices == 0 || nLength == 0 || dLength == 0) {
            return;
        }
        auto const pitches = wgrad::PitchesOf(dstTensor);
        uint64_t const srcOffset = static_cast<uint64_t>(srcTensor.layout()(srcTensor.coord()));
        uint64_t const dstOffset = static_cast<uint64_t>(dstTensor.layout()(dstTensor.coord()));
        uint64_t const srcMatrixStride = static_cast<uint64_t>(tla::get<0>(srcTensor.stride()));
        uint64_t const dstMatrixStride = static_cast<uint64_t>(nLength) * C0_NUM_PER_FRACTAL;
        uint64_t const srcDValue = static_cast<uint64_t>(tla::get<1>(srcTensor.stride()));

        bool const splitMatrices = matrices > 1 && (pitches.c0Stride >= wgrad::FIELD_LIMIT ||
                                                    nLength >= wgrad::FIELD_LIMIT || matrices >= wgrad::FIELD_LIMIT);
        uint32_t const nChunk = pitches.nStride >= wgrad::FIELD_LIMIT ?
                                    1u :
                                    (nLength < wgrad::FIELD_LIMIT - 1u ? nLength : wgrad::FIELD_LIMIT - 1u);

        AscendC::Dn2NzParams q;
        q.dValue = dLength;
        q.srcDValue = srcDValue;
        q.dstNzC0Stride = splitMatrices ? static_cast<uint16_t>(1) : pitches.c0Stride;
        q.dstNzMatrixStride = dstMatrixStride;
        q.dstNzNStride = static_cast<uint16_t>(nChunk == nLength ? pitches.nStride : 1);
        if (nChunk == nLength) {
            q.nValue = static_cast<uint16_t>(nLength);
            if (!splitMatrices) {
                q.dnNum = static_cast<uint16_t>(matrices);
                q.srcDnMatrixStride = srcMatrixStride;
                AscendC::DataCopy(dstTensor.data()[dstOffset], srcTensor.data()[srcOffset], q);
                return;
            }
            q.dnNum = 1;
            q.srcDnMatrixStride = 0;
            for (uint32_t m = 0; m < matrices; ++m) {
                AscendC::DataCopy(
                    dstTensor.data()[dstOffset + static_cast<uint64_t>(m) * dstMatrixStride],
                    srcTensor.data()[srcOffset + static_cast<uint64_t>(m) * srcMatrixStride], q);
            }
            return;
        }
        q.dnNum = 1;
        q.srcDnMatrixStride = 0;
        for (uint32_t m = 0; m < matrices; ++m) {
            uint64_t const srcMatrix = srcOffset + static_cast<uint64_t>(m) * srcMatrixStride;
            uint64_t const dstMatrix = dstOffset + static_cast<uint64_t>(m) * dstMatrixStride;
            for (uint32_t n0 = 0; n0 < nLength; n0 += nChunk) {
                uint32_t const left = nLength - n0;
                uint32_t const len = left < nChunk ? left : nChunk;
                q.nValue = static_cast<uint16_t>(len);
                AscendC::DataCopy(
                    dstTensor.data()[dstMatrix + static_cast<uint64_t>(n0) * pitches.nStride * C0_NUM_PER_FRACTAL],
                    srcTensor.data()[srcMatrix + static_cast<uint64_t>(n0)], q);
            }
        }
    }
};

} // namespace Catlass::Conv::Tile

// Dgrad independent interface additions.
// BEGIN DGRAD VIEW EXTENSIONS: original interfaces above are unchanged.
#include <type_traits>
#if (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510)
namespace Catlass::Conv::Tile {
// Dgrad additions use explicit physical storage policies; original interfaces are unchanged.
enum class GmToL1ViewKind : uint8_t
{
    Rectangle,
    Spatial,
    SpatialRows,
    SpatialTla,
    CompactSpatialTla,
    ExpandedSpatialTla,
    FilterTla,
    Gather,
    BlockedSpatial,
    PackedFilter,
    Matrix,
    FilterDepthSlice,
    Linear,
    Segments,
    PermutedSegments,
    FractalLoad,
    Lattice
};

// Extents are compile-time storage dimensions interpreted by the selected policy.
// Logical lengths and physical strides are explicit in runtime views and descriptors.
template <
    class Element, GmToL1ViewKind Kind = GmToL1ViewKind::Rectangle, uint64_t Extent0 = 0, uint64_t Extent1 = 0,
    uint64_t Extent2 = 0>
struct CopyGmToL1View {
    static_assert(
        Kind == GmToL1ViewKind::Linear || Kind == GmToL1ViewKind::Segments ||
        Kind == GmToL1ViewKind::PermutedSegments || Kind == GmToL1ViewKind::FractalLoad);
    using Common = CopyGmToL1View<Element>;
    using LayoutDst = layout::nZ;
    using LayoutSrc = layout::KDC1KHKWN1N0C0;
    CATLASS_DEVICE void operator()(
        AscendC::LocalTensor<Element> const& dst, AscendC::GlobalTensor<Element> const& src, LayoutDst const& dl,
        LayoutSrc const&) const
    {
        if constexpr (Kind == GmToL1ViewKind::Linear) {
            Common::Linear(dst, src, CeilDiv(dl.orgShape(0), uint32_t(Extent0)) * Extent0 * dl.orgShape(1));
        } else if constexpr (Kind == GmToL1ViewKind::FractalLoad) {
            AscendC::LoadData2DParams p;
            p.srcStride = 1;
            p.repeatTimes = Extent0 * Extent1 / 256;
            AscendC::LoadData<Element>(dst, src, p);
        } else {
            constexpr uint32_t count = Kind == GmToL1ViewKind::Segments ? Extent0 : Extent1 * Extent2;
            constexpr uint32_t sourcePitch = Kind == GmToL1ViewKind::Segments ? Extent1 : Extent0 * 16;
            constexpr uint32_t destinationPitch = Kind == GmToL1ViewKind::Segments ? Extent2 : Extent0 * 16;
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t destinationIndex =
                    Kind == GmToL1ViewKind::Segments ? i : (i % Extent1) * Extent2 + i / Extent1;
                Common::Linear(dst[destinationIndex * destinationPitch], src[i * sourcePitch], destinationPitch);
            }
        }
    }
};

template <class Element>
struct CopyGmToL1View<Element, GmToL1ViewKind::Rectangle, 0, 0, 0> {
    static_assert(sizeof(Element) == 2, "Conv tile views require 16-bit storage");
    struct Rectangle {
        uint32_t outer, inner, taps;
        uint64_t sourceOuterStride, sourceInnerStride;
        uint32_t destinationOuterStride, destinationInnerStride, destinationTapStride;
        uint32_t clearElements;
    };
    // Reuse the submitted Conv3D Tensor copy; origin shape and physical
    // strides express compact and pointwise views without a new copy family.
    CATLASS_DEVICE static void CompactSpatial(
        AscendC::LocalTensor<Element> const& dstData, AscendC::GlobalTensor<Element> const& srcData, uint32_t h,
        uint32_t w, uint32_t sourceW, uint64_t channelStride, uint32_t channels, uint32_t planes, uint32_t storageM)
    {
        auto sourceLayout = tla::MakeLayout(
            tla::MakeShape(uint32_t(1), channels, uint32_t(1), h, w),
            tla::MakeStride(int64_t(0), int64_t(channelStride), int64_t(h) * sourceW, int64_t(sourceW), tla::Int<1>{}));
        auto destinationLayout = tla::MakeLayout(
            tla::MakeShape(uint32_t(1), uint32_t(1), planes, h, w, tla::Int<16>{}),
            tla::MakeStride(
                int64_t(0), int64_t(planes) * storageM * 16, int64_t(storageM) * 16, int64_t(w) * 16, tla::Int<16>{},
                tla::Int<1>{}));
        auto source = tla::MakeTensor(srcData, sourceLayout, Arch::PositionGM{});
        auto destination = tla::MakeTensor(dstData, destinationLayout, Arch::PositionL1{});
        TileCopyTlaExt<Arch::Ascend950, decltype(source), decltype(destination), layout::NCDHW, layout::NDC1HWC0>{}(
            destination, source);
    }
    // This view is already C0-blocked: copy rows, with no ND-to-NZ conversion.
    CATLASS_DEVICE static void BlockedRows(
        AscendC::LocalTensor<Element> const& dst, AscendC::GlobalTensor<Element> const& src, uint32_t h, uint32_t w,
        uint32_t sourceW)
    {
        AscendC::DataCopyParams copy;
        copy.blockCount = h;
        copy.blockLen = w;
        copy.srcStride = sourceW - w;
        copy.dstStride = 0;
        AscendC::DataCopy<Element>(dst, src, copy);
    }
    CATLASS_DEVICE static void Clear(AscendC::LocalTensor<Element> const& dst, uint32_t elements, bool order = true)
    {
        AscendC::InitConstValueParams<uint16_t> zero;
        zero.repeatTimes = 1;
        zero.blockNum = CeilDiv(elements * uint32_t(sizeof(Element)), 32U);
        zero.dstGap = 0;
        zero.initValue = 0;
        AscendC::InitConstValue(dst.template ReinterpretCast<uint16_t>(), zero);
        if (order)
            AscendC::PipeBarrier<PIPE_MTE2>();
    }
    CATLASS_DEVICE static AscendC::Dn2NzParams MakeDn(
        uint32_t matrices, uint32_t n, uint32_t d, uint64_t sourceMatrixStride, uint64_t sourceChannelStride,
        uint32_t destinationMatrixStride, uint32_t destinationChannelStride, uint32_t destinationSpatialStride)
    {
        AscendC::Dn2NzParams p;
        p.dnNum = matrices;
        p.nValue = n;
        p.dValue = d;
        p.srcDnMatrixStride = sourceMatrixStride;
        p.srcDValue = sourceChannelStride;
        p.dstNzMatrixStride = destinationMatrixStride;
        p.dstNzC0Stride = destinationChannelStride;
        p.dstNzNStride = destinationSpatialStride;
        return p;
    }
    template <bool SmallC0 = false>
    CATLASS_DEVICE static void Dn(
        AscendC::LocalTensor<Element> const& dst, AscendC::GlobalTensor<Element> const& src, Rectangle const& r)
    {
        if (r.clearElements)
            Clear(dst, r.clearElements);
        auto p = MakeDn(
            r.outer, r.taps, r.inner, r.sourceOuterStride, r.sourceInnerStride, r.destinationOuterStride,
            r.destinationInnerStride, r.destinationTapStride);
        if constexpr (SmallC0)
            AscendC::DataCopy<Element, true>(dst, src, p);
        else
            AscendC::DataCopy<Element>(dst, src, p);
    }
    CATLASS_DEVICE void operator()(
        AscendC::LocalTensor<Element> const& dst, AscendC::GlobalTensor<Element> const& src, Rectangle const& r) const
    {
        Dn(dst, src, r);
    }
    CATLASS_DEVICE static void Linear(
        AscendC::LocalTensor<Element> const& dst, AscendC::GlobalTensor<Element> const& src, uint32_t elements)
    {
        AscendC::DataCopy<Element>(dst, src, AscendC::DataCopyParams(1, CeilDiv(elements, 16U), 0, 0));
    }
    template <class Src>
    CATLASS_DEVICE static uint64_t SpatialOffset(
        Src const& src, uint32_t first, uint32_t channels, uint32_t depth = 1, uint32_t plane = 0,
        bool includeBatch = true)
    {
        const uint64_t spatial = tla::get<1>(src.stride()) / 16;
        const uint32_t width = tla::get<2>(src.stride()) / 16;
        const uint64_t batch = includeBatch ? uint64_t(tla::get<0>(src.coord())) * channels : 0;
        return (batch + first) * depth * spatial + uint64_t(plane) * spatial +
               uint64_t(tla::get<2>(src.coord())) * width + tla::get<3>(src.coord());
    }
    // Preserve the noinline boundary used for depth/reduction iteration.
    __attribute__((noinline)) CATLASS_DEVICE static void IssuePlane(
        AscendC::LocalTensor<Element> dst, AscendC::GlobalTensor<Element> src, AscendC::Dn2NzParams params)
    {
        AscendC::DataCopy(dst, src, params);
    }
};

template <class Element, uint64_t StrideH, uint64_t StrideW>
struct CopyGmToL1View<Element, GmToL1ViewKind::ExpandedSpatialTla, StrideH, StrideW, 0> {
    using Common = CopyGmToL1View<Element>;
    using FilterRectangle = typename Common::Rectangle;
    static_assert(
        (StrideH == 0 && StrideW == 0) || (StrideH > 0 && StrideW > 0),
        "dgrad expansion strides must both be static or both be runtime");

    static constexpr uint32_t kC0 = BYTE_PER_C0 / sizeof(Element);

    uint32_t strideH;
    uint32_t strideW;

    CATLASS_HOST_DEVICE explicit CopyGmToL1View(uint32_t strideH_ = StrideH, uint32_t strideW_ = StrideW)
        : strideH(strideH_), strideW(strideW_)
    {}

    template <class TensorDst, class TensorSrc>
    CATLASS_DEVICE void operator()(TensorDst const& dstTensor, TensorSrc const& srcTensor) const
    {
        const uint32_t channelStart = tla::get<1>(srcTensor.coord()) * kC0;
        const uint32_t channelActual = tla::get<1>(srcTensor.shape()) * kC0;
        Load(dstTensor, srcTensor, channelStart, channelActual, 0, channelActual);
    }

    template <class TensorDst, class TensorSrc>
    CATLASS_DEVICE void operator()(
        TensorDst const& dstTensor, TensorSrc const& srcTensor, uint32_t channelStart, uint32_t channelActual) const
    {
        Load(dstTensor, srcTensor, channelStart, channelActual, 0, channelActual);
    }

    template <class TensorDst, class TensorSrc>
    CATLASS_DEVICE void operator()(
        TensorDst const& dstTensor, TensorSrc const& srcTensor, uint32_t channelStart, uint32_t channelStorage,
        uint32_t globalChannels, uint32_t channelActual) const
    {
        Load(dstTensor, srcTensor, channelStart, channelStorage, globalChannels, channelActual);
    }

private:
    template <class TensorDst, class TensorSrc>
    CATLASS_DEVICE void Load(
        TensorDst const& dstTensor, TensorSrc const& srcTensor, uint32_t channelStart, uint32_t channelStorage,
        uint32_t globalChannels, uint32_t channelActual) const
    {
        if (strideH == 0 || strideW == 0) {
            return;
        }
        const uint32_t expandedW = static_cast<uint32_t>(tla::get<2>(srcTensor.stride()) / kC0);
        const uint32_t expandedPlane = static_cast<uint32_t>(tla::get<1>(srcTensor.stride()) / kC0);
        const uint32_t expandedH = expandedPlane / expandedW;
        // expanded=(raw-1)*stride+1+outputPadding and outputPadding<stride,
        // so integer division recovers raw exactly.  The extra tail positions
        // are already zero because the complete destination tile is cleared.
        const uint32_t rawH = (expandedH - 1) / strideH + 1;
        const uint32_t rawW = (expandedW - 1) / strideW + 1;
        const uint32_t rawPlane = rawH * rawW;
        if (globalChannels == 0) {
            const uint32_t globalC1 =
                static_cast<uint32_t>(tla::get<0>(srcTensor.stride()) / tla::get<1>(srcTensor.stride()));
            globalChannels = globalC1 * kC0;
        }

        const uint32_t batchIdx = tla::get<0>(srcTensor.coord());
        const uint32_t expandedHStart = tla::get<2>(srcTensor.coord());
        const uint32_t expandedWStart = tla::get<3>(srcTensor.coord());
        const uint32_t tileH = tla::get<2>(srcTensor.shape());
        const uint32_t tileW = tla::get<3>(srcTensor.shape());
        const auto dstBase = dstTensor.layout()(dstTensor.coord());

        // l1ATensorList entries are offset views into one shared L1 buffer;
        // LocalTensor::GetSize() therefore includes later A/B stages.  Clear
        // exactly the current logical channel tile or we overwrite another
        // ping-pong stage and make multi-C1 accumulation nondeterministic.
        Common::Clear(dstTensor.data()[dstBase], channelStorage * tileH * tileW);

        const uint32_t expandedHEnd = expandedHStart + tileH;
        const uint32_t expandedWEnd = expandedWStart + tileW;
        const uint32_t firstH = ((expandedHStart + strideH - 1) / strideH) * strideH;
        const uint32_t firstW = ((expandedWStart + strideW - 1) / strideW) * strideW;
        const uint32_t lastRealH = (rawH - 1) * strideH;
        const uint32_t lastRealW = (rawW - 1) * strideW;
        if (firstH >= expandedHEnd || firstW >= expandedWEnd || firstH > lastRealH || firstW > lastRealW) {
            return;
        }

        const uint32_t lastH = (expandedHEnd - 1 < lastRealH) ? expandedHEnd - 1 : lastRealH;
        const uint32_t lastW = (expandedWEnd - 1 < lastRealW) ? expandedWEnd - 1 : lastRealW;
        const uint32_t rawRows = (lastH - firstH) / strideH + 1;
        const uint32_t rawCols = (lastW - firstW) / strideW + 1;
        const uint32_t rawHStart = firstH / strideH;
        const uint32_t rawWStart = firstW / strideW;
        const uint32_t localHStart = firstH - expandedHStart;
        const uint32_t localWStart = firstW - expandedWStart;

        auto params = Common::MakeDn(
            rawRows, rawCols, channelActual, rawW, rawPlane, strideH * tileW * kC0, tileH * tileW, strideW);
        const uint64_t srcOffset = (static_cast<uint64_t>(batchIdx) * globalChannels + channelStart) * rawPlane +
                                   static_cast<uint64_t>(rawHStart) * rawW + rawWStart;
        const uint32_t dstOffset = dstBase + (localHStart * tileW + localWStart) * kC0;
        AscendC::DataCopy(dstTensor.data()[dstOffset], srcTensor.data()[srcOffset], params);
    }
};

template <class Element, uint64_t Transpose, uint64_t ClearTail>
struct CopyGmToL1View<Element, GmToL1ViewKind::FilterTla, Transpose, ClearTail, 0> {
    using Common = CopyGmToL1View<Element>;
    using FilterRectangle = typename Common::Rectangle;
    static constexpr uint32_t kC0 = BYTE_PER_C0 / sizeof(Element);
    template <class TensorSrc>
    CATLASS_DEVICE void operator()(
        AscendC::LocalTensor<Element> const& dst, TensorSrc const& src, uint32_t coStart, uint32_t coCount,
        uint32_t ciStart, uint32_t ciCount, uint32_t globalCi, uint32_t taps, uint32_t stageElements = 0) const
    {
        const uint32_t outer = Transpose ? ciCount : coCount;
        const uint32_t inner = Transpose ? coCount : ciCount;
        const uint32_t rounded = CeilDiv(outer, kC0) * kC0;
        FilterRectangle rectangle{
            outer,
            inner,
            taps,
            Transpose ? taps : uint64_t(globalCi) * taps,
            Transpose ? uint64_t(globalCi) * taps : taps,
            kC0,
            taps * rounded,
            rounded,
            ClearTail && rounded != outer ? stageElements : 0};
        using Copy = CopyGmToL1View<Element>;
        Copy{}(dst, src.data()[uint64_t(coStart) * globalCi * taps + uint64_t(ciStart) * taps], rectangle);
    }
};

template <class Element>
struct CopyGmToL1View<Element, GmToL1ViewKind::Gather, 0, 0, 0> {
    using Common = CopyGmToL1View<Element>;
    using FilterRectangle = typename Common::Rectangle;
    static_assert(sizeof(Element) == 2, "Conv tile adapters require 16-bit storage");
    CATLASS_DEVICE void CopyGmToL1(
        AscendC::LocalTensor<Element> const& a, AscendC::LocalTensor<Element> const& b,
        AscendC::GlobalTensor<Element> const& dy, AscendC::GlobalTensor<Element> const& weight, uint64_t dyOffset,
        uint64_t weightOffset, uint64_t outputSpatial, uint64_t taps, uint64_t ciPerGroup, uint32_t coCount,
        uint32_t ciCount, bool transposed = false) const
    {
        if (coCount == 0) {
            Common::Clear(a, 256, false);
            Common::Clear(b, 256);
            return;
        }
        if (outputSpatial <= UINT32_MAX) {
            Common::CompactSpatial(a, dy[dyOffset], 1, 1, 1, outputSpatial, coCount, 1, 16);
        } else {
            // DN2NZ supports the wide physical channel stride; the pointwise API is uint32_t.
            Common::Clear(a, 256);
            auto copy = Common::MakeDn(1, 1, coCount, 0, outputSpatial, 16, 16, 1);
            AscendC::DataCopy(a, dy[dyOffset], copy);
        }
        using Filter = CopyGmToL1View<Element>;
        Filter{}(
            b, weight[weightOffset],
            FilterRectangle{
                coCount, ciCount, 1, transposed ? taps : ciPerGroup * taps, transposed ? ciPerGroup * taps : taps, 16,
                16, 1, 256});
    }
};

template <class Element, uint64_t Plane>
struct CopyGmToL1View<Element, GmToL1ViewKind::SpatialTla, Plane, 0, 0> {
    using Common = CopyGmToL1View<Element>;
    using FilterRectangle = typename Common::Rectangle;
    static constexpr uint32_t kC0 = Catlass::BYTE_PER_C0 / sizeof(Element);
    template <class Destination, class Source>
    CATLASS_DEVICE void operator()(
        const Destination& dst, const Source& src, uint32_t channelStart, uint32_t channelCount,
        uint32_t depthOrChannels = 0, uint32_t plane = 0) const
    {
        const uint32_t width = tla::get<2>(src.stride()) / kC0;
        const uint32_t spatial = tla::get<1>(src.stride()) / kC0;
        const uint32_t channels = !Plane && depthOrChannels != 0 ?
                                      depthOrChannels :
                                      uint32_t(tla::get<0>(src.stride()) / tla::get<1>(src.stride())) * kC0;
        const uint32_t h = tla::get<2>(src.shape()), w = tla::get<3>(src.shape());
        const uint64_t channelStride = Plane ? uint64_t(depthOrChannels) * spatial : spatial;
        auto copy = Common::MakeDn(
            h, w, channelCount, width, Plane ? channelStride : (spatial / width) * width, w * kC0, h * w, 1);
        const uint64_t offset = Common::SpatialOffset(src, channelStart, channels, Plane ? depthOrChannels : 1, plane);
        const auto destination = dst.data()[dst.layout()(dst.coord())];
        if constexpr (Plane) {
            Common::IssuePlane(destination, src.data()[offset], copy);
        } else {
            AscendC::DataCopy(destination, src.data()[offset], copy);
        }
    }
};

template <class Element, uint64_t FilterArea, uint64_t FilterVolume, uint64_t ChannelBlocks>
struct CopyGmToL1View<Element, GmToL1ViewKind::FilterDepthSlice, FilterArea, FilterVolume, ChannelBlocks> {
    using Common = CopyGmToL1View<Element>;
    using FilterRectangle = typename Common::Rectangle;
    using LayoutDst = layout::nZ;
    using LayoutSrc = layout::KDC1KHKWN1N0C0;

    static constexpr uint32_t kC0 = BYTE_PER_C0 / sizeof(Element);
    static constexpr uint32_t kPlanarFilterArea = FilterArea;
    static constexpr uint32_t kFilterVolume = FilterVolume;
    static constexpr uint32_t kCiBlocks = ChannelBlocks;
    static constexpr uint32_t kFractalElements = C0_NUM_PER_FRACTAL * C0_NUM_PER_FRACTAL;

    CATLASS_DEVICE
    CopyGmToL1View() = default;

    CATLASS_DEVICE
    void operator()(
        AscendC::LocalTensor<Element> const& dstTensor, AscendC::GlobalTensor<Element> const& srcTensor,
        LayoutDst const& layoutDst, LayoutSrc const& layoutSrc)
    {
        const uint32_t currentN = layoutDst.orgShape(1);
        const uint32_t globalN = layoutSrc.shape(3) * layoutSrc.shape(2);
        constexpr uint32_t kTotalKBlocks = kCiBlocks * kPlanarFilterArea;

        for (uint32_t ciBlock = 0; ciBlock < kCiBlocks; ++ciBlock) {
            auto params = Common::MakeDn(
                kC0, kPlanarFilterArea, currentN, globalN * kFilterVolume, kFilterVolume, kC0, kTotalKBlocks * kC0,
                kC0);
            const uint32_t dstOffset = ciBlock * kPlanarFilterArea * kFractalElements;
            const uint64_t srcOffset = static_cast<uint64_t>(ciBlock) * kC0 * globalN * kFilterVolume;
            AscendC::DataCopy(dstTensor[dstOffset], srcTensor[srcOffset], params);
        }
    }
};

template <class Element, uint64_t Rows, uint64_t Reduction>
struct CopyGmToL1View<Element, GmToL1ViewKind::Lattice, Rows, Reduction, 0> {
    using Common = CopyGmToL1View<Element>;
    using FilterRectangle = typename Common::Rectangle;
    CATLASS_DEVICE void operator()(
        AscendC::LocalTensor<Element> const& dst, AscendC::GlobalTensor<Element> const& src, uint64_t offset,
        uint64_t channelStride, uint32_t channels, uint32_t first, uint32_t count, uint32_t step,
        bool clear = true) const
    {
        if (clear)
            CopyGmToL1View<Element>::Clear(dst, Rows * Reduction);
        if (!count || !channels)
            return;
        auto p = Common::MakeDn(1, count, channels, 0, channelStride, 0, Rows, step);
        AscendC::DataCopy(dst[first * 16], src[offset], p);
    }
};

// NCHW and NCDHW share the same compact spatial view; depth=1 is the 2D case.
template <class Element, uint64_t DepthView>
struct CopyGmToL1View<Element, GmToL1ViewKind::CompactSpatialTla, DepthView, 0, 0> {
    using Common = CopyGmToL1View<Element>;
    template <class Dst, class Src>
    CATLASS_DEVICE void operator()(
        Dst const& dst, Src const& src, uint32_t first, uint32_t count, uint32_t exactChannels = 0, uint32_t depth = 1,
        uint32_t plane = 0) const
    {
        constexpr uint32_t c0 = BYTE_PER_C0 / sizeof(Element);
        const uint32_t width = tla::get<2>(src.stride()) / c0;
        const uint64_t spatial = tla::get<1>(src.stride()) / c0;
        const uint32_t channels =
            exactChannels ? exactChannels : uint32_t(tla::get<0>(src.stride()) / tla::get<1>(src.stride())) * c0;
        if constexpr (DepthView)
            count = Min(count, channels - first);
        const uint32_t h = tla::get<2>(src.shape());
        const uint32_t w = tla::get<3>(src.shape());
        Common::CompactSpatial(
            dst.data()[dst.layout()(dst.coord())],
            src.data()[Common::SpatialOffset(src, first, channels, depth, plane, !DepthView)], h, w, width,
            depth * spatial, count, CeilDiv(count, c0), h * w);
    }
};

// Valid channels and physical C0 storage are independent compile-time contracts.
template <class Element, uint64_t ValidChannels, uint64_t StorageChannels>
struct CopyGmToL1View<Element, GmToL1ViewKind::Spatial, ValidChannels, StorageChannels, 0> {
    using Common = CopyGmToL1View<Element>;
    using LayoutDst = layout::NDC1HWC0;
    using LayoutSrc = layout::NDC1HWC0;
    CATLASS_DEVICE void operator()(
        AscendC::LocalTensor<Element> const& dst, AscendC::GlobalTensor<Element> const& src, LayoutDst const& dl,
        LayoutSrc const& sl) const
    {
        const uint32_t spatial = dl.orgShape(3) * dl.orgShape(4);
        const uint32_t blocks = dl.orgShape(2);
        const uint32_t channels = ValidChannels ? ValidChannels : blocks * dl.orgShape(5);
        const uint64_t channelStride = uint64_t(sl.orgShape(1)) * sl.orgShape(3) * sl.orgShape(4);
        if constexpr (ValidChannels != 0)
            Common::Clear(dst, blocks * spatial * StorageChannels, false);
        Common::template Dn<(StorageChannels < 16)>(
            dst, src, {1, channels, spatial, 0, channelStride, 0, spatial, 1, 0});
    }
};

template <class Element, uint64_t Width, uint64_t Channels, uint64_t ChannelStride>
struct CopyGmToL1View<Element, GmToL1ViewKind::SpatialRows, Width, Channels, ChannelStride> {
    using Common = CopyGmToL1View<Element>;
    using LayoutDst = layout::NDC1HWC0;
    using LayoutSrc = layout::NDC1HWC0;
    CATLASS_DEVICE void operator()(
        AscendC::LocalTensor<Element> const& dst, AscendC::GlobalTensor<Element> const& src, LayoutDst const& dl,
        LayoutSrc const&) const
    {
        const uint32_t spatial = dl.orgShape(3) * Width;
        // Hardware SmallC0 pads each spatial point; this path needs no full-stage clear.
        Common::template Dn<true>(dst, src, {1, Channels, spatial, 0, ChannelStride, 0, spatial, 1, 0});
    }
};

template <class Element>
struct CopyGmToL1View<Element, GmToL1ViewKind::BlockedSpatial, 0, 0, 0> {
    using LayoutDst = layout::NDC1HWC0;
    using LayoutSrc = layout::NDC1HWC0;
    CATLASS_DEVICE void operator()(
        AscendC::LocalTensor<Element> const& dst, AscendC::GlobalTensor<Element> const& src, LayoutDst const& dl,
        LayoutSrc const& sl) const
    {
        if (dl.orgShape(4) < sl.orgShape(4)) {
            const uint32_t planes = dl.orgShape(2), h = dl.orgShape(3), w = dl.orgShape(4);
            const uint32_t sourcePlanes = sl.orgShape(2), sourceH = sl.orgShape(3), sourceW = sl.orgShape(4);
            for (uint32_t plane = 0; plane < planes; ++plane) {
                const uint64_t sourcePlane =
                    uint64_t(plane / sourcePlanes) * sl.orgShape(1) * sourcePlanes + plane % sourcePlanes;
                CopyGmToL1View<Element>::BlockedRows(
                    dst[plane * h * w * 16], src[sourcePlane * sourceH * sourceW * 16], h, w, sourceW);
            }
        } else {
            const uint32_t planes = dl.orgShape(2), h = dl.orgShape(3);
            const uint32_t sourcePlanes = sl.orgShape(2), sourceH = sl.orgShape(3);
            const uint32_t sourceW = sl.orgShape(4), c0 = sl.orgShape(5);
            const bool separatePlanes = uint64_t(sourceH - h) * sourceW > 65535;
            AscendC::DataCopyParams copy;
            copy.blockLen = h * sourceW;
            copy.srcStride = separatePlanes ? 0 : (sourceH - h) * sourceW;
            copy.dstStride = 0;
            uint64_t gmOffset = 0, destinationOffset = 0;
            for (uint32_t first = 0; first < planes; first += sourcePlanes) {
                const uint32_t count = Min(sourcePlanes, planes - first);
                copy.blockCount = separatePlanes ? 1 : count;
                if (separatePlanes) {
                    for (uint32_t channel = 0; channel < count; ++channel)
                        AscendC::DataCopy<Element>(
                            dst[destinationOffset + uint64_t(channel) * h * sourceW * c0],
                            src[gmOffset + uint64_t(channel) * sourceH * sourceW * c0], copy);
                } else {
                    AscendC::DataCopy<Element>(dst[destinationOffset], src[gmOffset], copy);
                }
                gmOffset += uint64_t(sl.orgShape(1)) * sourcePlanes * sourceH * sourceW * c0;
                destinationOffset += uint64_t(count) * h * sourceW * c0;
            }
        }
    }
};

template <class Element>
struct CopyGmToL1View<Element, GmToL1ViewKind::PackedFilter, 0, 0, 0> {
    using LayoutDst = layout::nZ;
    using LayoutSrc = layout::KDC1KHKWN1N0C0;
    CATLASS_DEVICE void operator()(
        AscendC::LocalTensor<Element> const& dst, AscendC::GlobalTensor<Element> const& src, LayoutDst const& dl,
        LayoutSrc const& sl) const
    {
        const uint32_t n = dl.orgShape(1), k = dl.orgShape(0), sourceN = sl.shape(3) * sl.shape(2);
        const uint32_t repeats = k * n / (sl.shape(2) * sl.shape(0));
        if (n >= sourceN && repeats <= 255) {
            AscendC::LoadData2DParams p;
            p.srcStride = 1;
            p.repeatTimes = repeats;
            AscendC::LoadData<Element>(dst, src, p);
        } else {
            AscendC::DataCopyParams copy;
            copy.blockCount = n >= sourceN ? 1 : k / 16;
            copy.blockLen = n >= sourceN ? CeilDiv(k * n, 16U) : n;
            copy.srcStride = n >= sourceN ? 0 : sourceN - n;
            copy.dstStride = 0;
            AscendC::DataCopy<Element>(dst, src, copy);
        }
    }
};

// Matrix is explicitly planar-feature (Transpose=1) or pointwise-filter storage (Transpose=0).
template <class Element, uint64_t Transpose>
struct CopyGmToL1View<Element, GmToL1ViewKind::Matrix, Transpose, 0, 0> {
    using LayoutDst = std::conditional_t<Transpose, layout::nZ, layout::zN>;
    using LayoutSrc = std::conditional_t<Transpose, layout::NDC1HWC0, layout::KDC1KHKWN1N0C0>;
    CATLASS_DEVICE void operator()(
        AscendC::LocalTensor<Element> const& dst, AscendC::GlobalTensor<Element> const& src, LayoutDst const& dl,
        LayoutSrc const& sl) const
    {
        AscendC::Nd2NzParams p;
        p.ndNum = 1;
        p.nValue = dl.orgShape(Transpose ? 1 : 0);
        p.dValue = dl.orgShape(Transpose ? 0 : 1);
        if constexpr (Transpose)
            p.srcDValue = sl.orgShape(1) * sl.orgShape(3) * sl.orgShape(4);
        else
            p.srcDValue = sl.shape(3) * sl.shape(2);
        p.dstNzC0Stride = dl.stride(Transpose ? 1 : 3) / 16;
        p.dstNzNStride = dl.stride(Transpose ? 2 : 0) / 16;
        p.srcNdMatrixStride = 0;
        p.dstNzMatrixStride = 0;
        AscendC::DataCopy(dst, src, p);
    }
};

} // namespace Catlass::Conv::Tile
#endif
// END DGRAD VIEW EXTENSIONS
#endif // CATLASS_CONV_TILE_ASCEND950_COPY_GM_TO_L1_HPP
