/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_EPILOGUE_TILE_TILE_ELEMWISE_ADD_HPP
#define CATLASS_EPILOGUE_TILE_TILE_ELEMWISE_ADD_HPP

#include "catlass/catlass.hpp"

namespace Catlass::Epilogue::Tile {

template <
    /// Tag indicating architecture
    class ArchTag_,
    /// Compute data type
    class ComputeType_,
    /// Length of the compute buffer
    uint32_t COMPUTE_LENGTH_>
struct TileElemWiseAdd {
    using ArchTag = ArchTag_;
    using ElementCompute = typename ComputeType_::Element;

    static constexpr uint32_t COMPUTE_LENGTH = COMPUTE_LENGTH_;

    CATLASS_DEVICE
    TileElemWiseAdd()
    {}

    CATLASS_DEVICE
    void operator()(
        AscendC::LocalTensor<ElementCompute> const& ubOut, AscendC::LocalTensor<ElementCompute> const& ubIn0,
        AscendC::LocalTensor<ElementCompute> const& ubIn1)
    {
        // Do the calculation
        AscendC::Add(ubOut, ubIn0, ubIn1, COMPUTE_LENGTH);
    }
};

} // namespace Catlass::Epilogue::Tile

// Dgrad independent interface additions.
namespace Catlass::Epilogue::Tile {
// FP32 TwoSum with caller-owned scratch. Instruction order preserves rounding residuals.
template <class ArchTag>
struct CompensatedTileAdd {
    CATLASS_DEVICE static void Clear(AscendC::LocalTensor<float> const& dst, uint32_t count)
    {
        AscendC::Duplicate(dst, 0.0f, count);
    }
    CATLASS_DEVICE static void Accumulate(
        AscendC::LocalTensor<float> const& value, AscendC::LocalTensor<float> const& input,
        AscendC::LocalTensor<float> const& correction, AscendC::LocalTensor<float> const& total,
        AscendC::LocalTensor<float> const& virtualInput, AscendC::LocalTensor<float> const& residual, uint32_t count)
    {
        AscendC::Add(total, value, input, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(virtualInput, total, value, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(residual, total, virtualInput, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(residual, value, residual, count);
        AscendC::Sub(virtualInput, input, virtualInput, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(residual, residual, virtualInput, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(correction, correction, residual, count);
        AscendC::Adds(value, total, 0.0f, count);
        AscendC::PipeBarrier<PIPE_V>();
    }
    CATLASS_DEVICE static void Finish(
        AscendC::LocalTensor<float> const& value, AscendC::LocalTensor<float> const& correction, uint32_t count)
    {
        AscendC::Add(value, value, correction, count);
        AscendC::PipeBarrier<PIPE_V>();
    }
};

} // namespace Catlass::Epilogue::Tile
#endif
