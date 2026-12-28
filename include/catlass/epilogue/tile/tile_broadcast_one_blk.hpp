/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_EPILOGUE_TILE_TILE_BROADCAST_ONE_BLK_HPP
#define CATLASS_EPILOGUE_TILE_TILE_BROADCAST_ONE_BLK_HPP

#include "catlass/catlass.hpp"

namespace Catlass::Epilogue::Tile {

// Broadcasts each of the COMPUTE_LENGTH elements in ubIn to one 32B block in ubOut.
// Precondition: COMPUTE_LENGTH must be a multiple of BLK_NUM_PER_VECTOR_FRACTAL (8). Brcb always
// writes whole 8-element vector fractals, so a non-multiple would write past the output tail and
// read past the input tail. The constraint is enforced at compile time by the static_assert below.
template <class ArchTag_, class ComputeType_, uint32_t COMPUTE_LENGTH_>
struct TileBroadcastOneBlk {
    using ArchTag = ArchTag_;
    using ElementCompute = typename ComputeType_::Element;
    static constexpr uint32_t COMPUTE_LENGTH = COMPUTE_LENGTH_;
    static_assert(
        COMPUTE_LENGTH % BLK_NUM_PER_VECTOR_FRACTAL == 0,
        "TileBroadcastOneBlk requires COMPUTE_LENGTH to be a multiple of 8; Brcb writes full 8-element blocks and "
        "would overrun otherwise.");

    CATLASS_DEVICE
    TileBroadcastOneBlk()
    {}

    CATLASS_DEVICE
    void operator()(AscendC::LocalTensor<ElementCompute> const& ubOut, AscendC::LocalTensor<ElementCompute> const& ubIn)
    {
        constexpr uint32_t maxRepeatNum = 255;
        constexpr uint32_t eleNumPerBlk = BYTE_PER_BLK / sizeof(ElementCompute);

        AscendC::BrcbRepeatParams repeatParams;
        repeatParams.dstBlkStride = 1;
        repeatParams.dstRepStride = BLK_NUM_PER_VECTOR_FRACTAL;

        constexpr uint32_t eleNumPerCompute = RoundDown<eleNumPerBlk>(maxRepeatNum * BLK_NUM_PER_VECTOR_FRACTAL);
        for (uint32_t offset = 0; offset < COMPUTE_LENGTH; offset += eleNumPerCompute) {
            uint32_t residueM = COMPUTE_LENGTH - offset;
            uint32_t computeM = (residueM > eleNumPerCompute) ? eleNumPerCompute : residueM;
            uint8_t repeatTimes = static_cast<uint8_t>(CeilDiv<BLK_NUM_PER_VECTOR_FRACTAL>(computeM));
            AscendC::Brcb(ubOut[offset * eleNumPerBlk], ubIn[offset], repeatTimes, repeatParams);
        }
    }
};

// TLA version of TileBroadcastOneBlk. It ends in the same AscendC::Brcb call with the same repeat
// formula, so it carries the same precondition: COMPUTE_LENGTH must be a multiple of
// BLK_NUM_PER_VECTOR_FRACTAL (8), enforced at compile time by the static_assert below.
template <class ArchTag_, class ElementCompute_, uint32_t COMPUTE_LENGTH_>
struct TileBroadcastOneBlkTla {
    using ArchTag = ArchTag_;
    using ElementCompute = ElementCompute_;
    static constexpr uint32_t COMPUTE_LENGTH = COMPUTE_LENGTH_;
    static_assert(
        COMPUTE_LENGTH % BLK_NUM_PER_VECTOR_FRACTAL == 0,
        "TileBroadcastOneBlkTla requires COMPUTE_LENGTH to be a multiple of 8; Brcb writes full 8-element blocks and "
        "would overrun otherwise.");

    CATLASS_DEVICE
    TileBroadcastOneBlkTla()
    {}

    template <class TensorUbOut, class TensorUbIn>
    CATLASS_DEVICE void operator()(TensorUbOut& ubOut, TensorUbIn& ubIn)
    {
        constexpr uint32_t maxRepeatNum = 255;
        constexpr uint32_t eleNumPerBlk = BYTE_PER_BLK / sizeof(ElementCompute);

        AscendC::BrcbRepeatParams repeatParams;
        repeatParams.dstBlkStride = 1;
        repeatParams.dstRepStride = BLK_NUM_PER_VECTOR_FRACTAL;

        auto ubOutOffset = ubOut.layout()(ubOut.coord());
        auto ubInOffset = ubIn.layout()(ubIn.coord());

        constexpr uint32_t eleNumPerCompute = RoundDown<eleNumPerBlk>(maxRepeatNum * BLK_NUM_PER_VECTOR_FRACTAL);
        for (uint32_t offset = 0; offset < COMPUTE_LENGTH; offset += eleNumPerCompute) {
            uint32_t residueM = COMPUTE_LENGTH - offset;
            uint32_t computeM = (residueM > eleNumPerCompute) ? eleNumPerCompute : residueM;
            uint8_t repeatTimes = static_cast<uint8_t>(CeilDiv<BLK_NUM_PER_VECTOR_FRACTAL>(computeM));
            AscendC::Brcb(
                ubOut.data()[ubOutOffset + offset * eleNumPerBlk], ubIn.data()[ubInOffset + offset], repeatTimes,
                repeatParams);
        }
    }
};

} // namespace Catlass::Epilogue::Tile

#endif
