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

} // namespace Catlass::Conv::Tile

#endif // CATLASS_CONV_TILE_ASCEND950_COPY_GM_TO_L1_HPP
