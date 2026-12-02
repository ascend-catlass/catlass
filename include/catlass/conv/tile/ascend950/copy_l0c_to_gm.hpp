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

} // namespace Catlass::Conv::Tile

#endif // CATLASS_CONV_TILE_ASCEND950_COPY_L0C_TO_GM_HPP
