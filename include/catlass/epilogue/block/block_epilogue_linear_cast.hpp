/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_EPILOGUE_BLOCK_EPILOGUE_LINEAR_CAST_HPP
#define CATLASS_EPILOGUE_BLOCK_EPILOGUE_LINEAR_CAST_HPP

#include <cstdint>
#include <type_traits>

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"

namespace Catlass::Epilogue::Block {

/// Linear device cast of a contiguous array: `ElementInput` GM -> UB -> `ElementOutput` GM.
///
/// The kernel that accumulates in a wider type (an FP32 reduction buffer, for instance)
/// finishes by publishing its result in the operand dtype.  That publication is a pure
/// elementwise cast over a contiguous run, so it carries no matrix or convolution
/// geometry and can be shared by every operator that needs it: the caller only supplies
/// the two buffers and the element count.
///
/// Work split: every AIV vector unit takes every `coreCount`-th tile of the run, so the
/// tiles of one unit are strided.  Two UB stages let the next tile's copy-in overlap the current
/// tile's cast and copy-out, 32-byte-aligned copies carry the bulk of a tile, and the last
/// tile of the run is copied with the padded form so only its valid bytes are written back.
template <class ArchTag, class ElementInput, class ElementOutput>
class BlockEpilogueLinearCast {
public:
    static_assert(
        std::is_same_v<ElementInput, float>,
        "the linear cast publishes a 32-bit accumulator; ElementInput must be float");
    static_assert(
        std::is_same_v<ElementOutput, float> || std::is_same_v<ElementOutput, half> ||
            std::is_same_v<ElementOutput, bfloat16_t>,
        "the linear cast publishes a float, half or bfloat16 tensor");

    /// Elements per tile.  4096 FP32 elements are 16 KiB in and 8 KiB out per stage, so the
    /// two stages together use 48 KiB of the UB.
    static constexpr uint32_t TILE_ELEMENTS = 4096;
    static constexpr uint32_t STAGES = 2;
    /// Slack past the tile so a vec instruction may round its element count up without
    /// leaving the stage buffer.
    static constexpr uint32_t TAIL_ELEMENTS = 64;
    static constexpr uint32_t INPUT_TILE_BYTES = (TILE_ELEMENTS + TAIL_ELEMENTS) * sizeof(ElementInput);
    static constexpr uint32_t OUTPUT_TILE_BYTES = (TILE_ELEMENTS + TAIL_ELEMENTS) * sizeof(ElementOutput);
    static constexpr uint32_t STAGE_BYTES = INPUT_TILE_BYTES + OUTPUT_TILE_BYTES;
    /// The cast rounds its element count up to a 32-byte block in the narrower type.
    static constexpr uint32_t CAST_GRANULARITY = 32 / sizeof(ElementOutput);
    /// FP16 rounds to nearest even by the plain conversion; BF16 needs the explicit
    /// round-to-nearest instruction to match the host-side conversion.
    static constexpr AscendC::RoundMode CAST_MODE =
        std::is_same_v<ElementOutput, bfloat16_t> ? AscendC::RoundMode::CAST_RINT : AscendC::RoundMode::CAST_NONE;

    CATLASS_DEVICE
    BlockEpilogueLinearCast(Arch::Resource<ArchTag>& resource)
    {
        for (uint32_t stage = 0; stage < STAGES; ++stage) {
            inputUb_[stage] = resource.ubBuf.template GetBufferByByte<ElementInput>(stage * STAGE_BYTES);
            outputUb_[stage] =
                resource.ubBuf.template GetBufferByByte<ElementOutput>(stage * STAGE_BYTES + INPUT_TILE_BYTES);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(stage);
        }
    }

    CATLASS_DEVICE
    ~BlockEpilogueLinearCast()
    {
        for (uint32_t stage = 0; stage < STAGES; ++stage) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(stage);
        }
    }

    /// Publish `elementCount` elements of `src` into `dst`, this core's share only.
    CATLASS_DEVICE
    void operator()(
        AscendC::GlobalTensor<ElementOutput> dst, AscendC::GlobalTensor<ElementInput> src, uint64_t elementCount)
    {
        if (elementCount == 0) {
            return;
        }
        // On the vector side `GetBlockIdx()` already counts the sub-blocks of a block
        // (the same convention the GEMM epilogues use), so the grid is
        // `GetBlockNum() * GetSubBlockNum()` units wide and each one owns its own stride.
        uint32_t const coreCount = AscendC::GetBlockNum() * AscendC::GetSubBlockNum();
        uint32_t const coreIdx = AscendC::GetBlockIdx();
        uint64_t const tileCount = (elementCount + TILE_ELEMENTS - 1) / TILE_ELEMENTS;

        uint32_t stage = 0;
        bool staged = false;
        uint64_t tile = coreIdx;
        while (tile < tileCount) {
            if (!staged) {
                Stage(tile, stage, src, elementCount);
            }
            // Prefetch the next tile of this core into the other stage while this one is
            // being cast, so the copy-in and the vector work overlap.
            uint64_t const nextTile = tile + coreCount;
            if (nextTile < tileCount) {
                Stage(nextTile, stage ^ 1u, src, elementCount);
            }
            Publish(tile, stage, dst, elementCount);
            tile = nextTile;
            stage ^= 1u;
            staged = (nextTile < tileCount);
        }
    }

private:
    /// Elements of tile `tile`, clamped to the run.
    static CATLASS_DEVICE uint32_t TileElements(uint64_t tile, uint64_t elementCount)
    {
        uint64_t const begin = tile * TILE_ELEMENTS;
        uint64_t const left = elementCount - begin;
        return static_cast<uint32_t>(left < TILE_ELEMENTS ? left : TILE_ELEMENTS);
    }

    /// GM -> UB.  A whole tile is a plain 32-byte-aligned copy; a partial tile goes through
    /// the padded form so the last bytes of the run do not pull in neighbours.
    CATLASS_DEVICE
    void Stage(uint64_t tile, uint32_t stage, AscendC::GlobalTensor<ElementInput> const& src, uint64_t elementCount)
    {
        uint32_t const count = TileElements(tile, elementCount);
        uint64_t const offset = tile * TILE_ELEMENTS;
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(stage);
        if (count == TILE_ELEMENTS) {
            AscendC::DataCopy(inputUb_[stage], src[offset], TILE_ELEMENTS);
        } else {
            AscendC::DataCopyExtParams extParams{1, static_cast<uint32_t>(count * sizeof(ElementInput)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<ElementInput> padParams{false, 0, 0, 0};
            AscendC::DataCopyPad(inputUb_[stage], src[offset], extParams, padParams);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(stage);
    }

    /// UB -> typed GM, after the cast of the staged tile.
    CATLASS_DEVICE
    void Publish(uint64_t tile, uint32_t stage, AscendC::GlobalTensor<ElementOutput>& dst, uint64_t elementCount)
    {
        uint32_t const count = TileElements(tile, elementCount);
        uint64_t const offset = tile * TILE_ELEMENTS;
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(stage);
        uint32_t const castCount = (count + CAST_GRANULARITY - 1) / CAST_GRANULARITY * CAST_GRANULARITY;
        if constexpr (!std::is_same_v<ElementOutput, ElementInput>) {
            AscendC::Cast(outputUb_[stage], inputUb_[stage], CAST_MODE, castCount);
        } else {
            AscendC::DataCopy(outputUb_[stage], inputUb_[stage], castCount);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(stage);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(stage);
        if (count == TILE_ELEMENTS) {
            AscendC::DataCopy(dst[offset], outputUb_[stage], TILE_ELEMENTS);
        } else {
            AscendC::DataCopyExtParams extParams{1, static_cast<uint32_t>(count * sizeof(ElementOutput)), 0, 0, 0};
            AscendC::DataCopyPad(dst[offset], outputUb_[stage], extParams);
        }
        // The stage is free again only once its store has retired.
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(stage);
    }

    AscendC::LocalTensor<ElementInput> inputUb_[STAGES];
    AscendC::LocalTensor<ElementOutput> outputUb_[STAGES];
};

} // namespace Catlass::Epilogue::Block

#endif // CATLASS_EPILOGUE_BLOCK_EPILOGUE_LINEAR_CAST_HPP
