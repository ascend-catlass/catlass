/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_CONV_BLOCK_BLOCK_CONV_WGRAD_HPP
#define CATLASS_CONV_BLOCK_BLOCK_CONV_WGRAD_HPP

#include <type_traits>

/// Public entry point of the weight-gradient block family.
///
/// This header owns the registry primary and the rank-specific public names; the
/// pipelines themselves are implementation headers it includes in rank order, so
/// the primary is always declared before the specialisations that fill it in.
namespace Catlass::Conv::Block {

/// Makes the primary's static_assert dependent on the dispatch policy, so an
/// unknown policy/tiling pair is a compile-time error instead of a silent
/// selection of another rank's pipeline.
template <class>
struct WgradDependentFalse : std::false_type {};

/// Registry: each rank/mode combination is one partial specialization in the
/// matching 2d/3d header.  An unknown dispatch policy fails at compile time.
template <class DispatchPolicy, class Tiling, class ElementInput, class ElementOutput, class TileCopy, class TileMmad>
struct BlockConvWgradTla {
    static_assert(
        WgradDependentFalse<DispatchPolicy>::value,
        "BlockConvWgradTla has no instance for this DispatchPolicy/Tiling pair");
};

} // namespace Catlass::Conv::Block

#include "catlass/conv/block/block_conv_wgrad_2d_tla.hpp"
#include "catlass/conv/block/block_conv_wgrad_3d_tla.hpp"

namespace Catlass::Conv::Block {

/// Public 2d name: the tiling bundle carries only the three tile shapes the
/// caller already passes; the dispatch policy selects Identity1x1 vs WholeWindow.
template <
    class DispatchPolicy, class DyL1Tile, class XL1Tile, class L0Tile, class ElementInput, class ElementOutput,
    class TileCopy, class TileMmad>
using BlockConv2dWgradTla = BlockConvWgradTla<
    DispatchPolicy, Wgrad2dTiling<DyL1Tile, XL1Tile, L0Tile>, ElementInput, ElementOutput, TileCopy, TileMmad>;

/// Public 3d name: the depth chunk and the tap override live in the tiling.
template <
    class DispatchPolicy, class DyL1Tile, class XL1Tile, class ChunkTile, class L0Tile, class ElementInput,
    class ElementOutput, class TileCopy, class TileMmad, uint32_t TapTile>
using BlockConv3dWgradTla = BlockConvWgradTla<
    DispatchPolicy, Wgrad3dTiling<DyL1Tile, XL1Tile, ChunkTile, L0Tile, TapTile>, ElementInput, ElementOutput, TileCopy,
    TileMmad>;

} // namespace Catlass::Conv::Block

#endif // CATLASS_CONV_BLOCK_BLOCK_CONV_WGRAD_HPP
