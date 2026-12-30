/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */
#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#include <stdexcept>
#include <type_traits>
#include "catlass_kernel_prebuilt.h"
#include "catlass/arch/arch.hpp"
#include "catlass/catlass.hpp"
#include "catlass/conv_coord.hpp"
#include "catlass/status.hpp"
#include "catlass/conv/block/block_conv_wgrad.hpp"
#include "catlass/conv/device/device_conv.hpp"
#include "catlass/conv/kernel/basic_conv_wgrad_tla.hpp"
#include "catlass/conv/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"

namespace CatlassKernel {
namespace {
using namespace Catlass;

/// Four static instances cover the delivered geometry range:
/// - default (9 taps) for 1x1..3x3 filter positions per depth plane;
/// - `LargeStride` narrows the chunk and the channel block so a large H/W
///   stride still fits the L1 window budget;
/// - `LargeTap` raises TAP_TILE to 121 so filters up to 11x11 (in any H/W
///   factorization) need only one tap group.  Its L0C/L0B budgets require
///   BASE_M=32, one channel block, L0 K=16 and a single L0B buffer.
/// - `MultiTap` keeps TAP_TILE at 9 and one channel block but walks more than one
///   tap group, covering unpadded filters above 121 H/W positions.
template <bool LargeStride, bool LargeTap, bool MultiTap>
struct Tiling {
    using DyL1Tile = std::conditional_t<
        MultiTap, Conv3dWgradDyL1Shape<128, 108>,
        std::conditional_t<
            LargeTap, Conv3dWgradDyL1Shape<32, 108>,
            std::conditional_t<LargeStride, Conv3dWgradDyL1Shape<64, 4>, Conv3dWgradDyL1Shape<128, 108>>>>;
    using XL1Tile = std::conditional_t<
        MultiTap, Conv3dWgradXL1Shape<1, 2, 54, 16>,
        std::conditional_t<
            LargeTap, Conv3dWgradXL1Shape<1, 2, 54, 16>,
            std::conditional_t<LargeStride, Conv3dWgradXL1Shape<1, 2, 2, 16>, Conv3dWgradXL1Shape<1, 2, 54, 48>>>>;
    using ChunkTile = std::conditional_t<
        MultiTap, Conv3dWgradChunkShape<1, 2, 54>,
        std::conditional_t<
            LargeTap, Conv3dWgradChunkShape<1, 2, 54>,
            std::conditional_t<LargeStride, Conv3dWgradChunkShape<1, 2, 2>, Conv3dWgradChunkShape<1, 2, 54>>>>;
    using L0Tile = std::conditional_t<
        MultiTap, Conv3dWgradL0Shape<128, 144, 32>,
        std::conditional_t<
            LargeTap, Conv3dWgradL0Shape<32, 1936, 16>,
            std::conditional_t<LargeStride, Conv3dWgradL0Shape<64, 144, 32>, Conv3dWgradL0Shape<128, 432, 32>>>>;
    static constexpr uint32_t TAP_TILE = MultiTap ? 9u : (LargeTap ? 121u : 9u);
    static constexpr uint32_t L0B_STAGES = MultiTap ? 2u : (LargeTap ? 1u : 2u);
};

/// Static configuration of one wgrad instance, shared by the launch and the
/// host-side CanImplement query so both agree on the geometry the instance walks.
template <class Element, class ElementOutput, bool LargeStride, bool LargeTap, bool MultiTap, bool HighPrec>
struct Config {
    using StaticTiling = Tiling<LargeStride, LargeTap, MultiTap>;
    using DispatchPolicy = Conv::ConvPingpong<Arch::Ascend950, 2, 2, 2, StaticTiling::L0B_STAGES, 1, false, HighPrec>;
    using TileCopy = Conv::Tile::WgradTileCopyTla<Arch::Ascend950, Element>;
    using TileMmad = Gemm::Tile::TileMmadTla<Arch::Ascend950, Element, layout::nZ>;
    using BlockWgrad = Conv::Block::BlockConv3dWgradTla<
        DispatchPolicy, typename StaticTiling::DyL1Tile, typename StaticTiling::XL1Tile,
        typename StaticTiling::ChunkTile, typename StaticTiling::L0Tile, Element, ElementOutput, TileCopy, TileMmad,
        StaticTiling::TAP_TILE>;
    using Kernel = Conv::Kernel::BasicConv3dWgradTla<BlockWgrad, Conv::Block::Wgrad3dBlockScheduler>;
    using Device = Conv::Device::DeviceConv<Kernel>;
};

Conv3dWgradParams MakeProblem(const ConvWgradParams& p)
{
    return Conv3dWgradParams(
        p.inputShape.at(0), p.inputShape.at(1), p.gradOutputShape.at(1), p.inputShape.at(2), p.inputShape.at(3),
        p.inputShape.at(4), p.gradOutputShape.at(2), p.gradOutputShape.at(3), p.gradOutputShape.at(4),
        p.kernelSize.at(0), p.kernelSize.at(1), p.kernelSize.at(2), p.stride.at(0), p.stride.at(1), p.stride.at(2),
        p.dilation.at(0), p.dilation.at(1), p.dilation.at(2), p.padding.at(0), p.padding.at(0), p.padding.at(1),
        p.padding.at(1), p.padding.at(2), p.padding.at(2));
}

template <class Element, class ElementOutput, bool LargeStride, bool LargeTap, bool MultiTap, bool HighPrec>
bool CanLaunch(Conv3dWgradParams const& problem, uint32_t splitk)
{
    return Config<Element, ElementOutput, LargeStride, LargeTap, MultiTap, HighPrec>::Kernel::CanImplement(
        problem, splitk);
}

/// Returns false when the static instance cannot implement the problem, so the
/// caller can fall back to another instance instead of failing the whole op.
template <class Element, class ElementOutput, bool LargeStride, bool LargeTap, bool MultiTap, bool HighPrec>
bool TryLaunch(uint32_t coreNum, aclrtStream stream, const ConvWgradParams& p)
{
    Conv3dWgradParams problem = MakeProblem(p);
    using Kernel = typename Config<Element, ElementOutput, LargeStride, LargeTap, MultiTap, HighPrec>::Kernel;
    using Device = typename Config<Element, ElementOutput, LargeStride, LargeTap, MultiTap, HighPrec>::Device;

    if (coreNum == 0 || p.accumulator == nullptr) {
        throw std::invalid_argument("Wgrad requires a core count and a reduction workspace");
    }
    typename Kernel::Arguments arguments{};
    arguments.problem = problem;
    arguments.ptrDy = p.inputAddr.at(0);
    arguments.ptrX = p.inputAddr.at(1);
    arguments.ptrDw = p.outputAddr.at(0);
    arguments.splitkFactor = p.splitk;
    if (Device::CanImplement(arguments) != Status::kSuccess) {
        return false;
    }
    // The split-K accumulator is the kernel workspace: the caller sizes it from
    // GetWorkspaceSize, exactly like any other CATLASS kernel.
    size_t const workspaceBytes = Device::GetWorkspaceSize(arguments);
    if (p.accumulatorBytes < workspaceBytes) {
        throw std::invalid_argument("Wgrad reduction workspace is too small");
    }
    Device op;
    if (op.Initialize(arguments, p.accumulator, stream) != Status::kSuccess) {
        throw std::invalid_argument("Wgrad reduction workspace is rejected");
    }
    op(stream, coreNum);
    return true;
}

template <class Element, class ElementOutput, bool HighPrec>
bool CanDispatch(Conv3dWgradParams const& problem, uint32_t splitk)
{
    return CanLaunch<Element, ElementOutput, false, false, false, HighPrec>(problem, splitk) ||
           CanLaunch<Element, ElementOutput, false, true, false, HighPrec>(problem, splitk) ||
           CanLaunch<Element, ElementOutput, false, false, true, HighPrec>(problem, splitk) ||
           CanLaunch<Element, ElementOutput, true, false, false, HighPrec>(problem, splitk);
}

template <class Element, class ElementOutput, bool HighPrec>
bool TryDispatch(uint32_t coreNum, aclrtStream stream, const ConvWgradParams& p)
{
    // Geometry order, not a performance search: the default instance covers up
    // to 9 taps, LargeTap covers 10..121 taps, MultiTap covers unpadded filters
    // above 121 taps with one channel block, and the narrow instance covers a
    // large H/W stride.  CanImplement rejects each instance outside its range.
    return TryLaunch<Element, ElementOutput, false, false, false, HighPrec>(coreNum, stream, p) ||
           TryLaunch<Element, ElementOutput, false, true, false, HighPrec>(coreNum, stream, p) ||
           TryLaunch<Element, ElementOutput, false, false, true, HighPrec>(coreNum, stream, p) ||
           TryLaunch<Element, ElementOutput, true, false, false, HighPrec>(coreNum, stream, p);
}

/// The published gradWeight is either the FP32 accumulator or the operand dtype;
/// every other combination has no instance.
bool SupportedOutput(aclDataType inputType, aclDataType outputType)
{
    return outputType == ACL_FLOAT || outputType == inputType;
}

template <class Element>
bool CanDispatchOutput(Conv3dWgradParams const& problem, aclDataType outputType, bool highPrec, uint32_t splitk)
{
    if (outputType == ACL_FLOAT) {
        return highPrec ? CanDispatch<Element, float, true>(problem, splitk) :
                          CanDispatch<Element, float, false>(problem, splitk);
    }
    return highPrec ? CanDispatch<Element, Element, true>(problem, splitk) :
                      CanDispatch<Element, Element, false>(problem, splitk);
}

template <class Element>
bool TryDispatchOutput(uint32_t coreNum, aclrtStream stream, const ConvWgradParams& p)
{
    bool const highPrec = p.tparams.enableHighPrec;
    if (p.tparams.outputDataType == ACL_FLOAT) {
        return highPrec ? TryDispatch<Element, float, true>(coreNum, stream, p) :
                          TryDispatch<Element, float, false>(coreNum, stream, p);
    }
    return highPrec ? TryDispatch<Element, Element, true>(coreNum, stream, p) :
                      TryDispatch<Element, Element, false>(coreNum, stream, p);
}

template <class Element>
void Dispatch(uint32_t coreNum, aclrtStream stream, const ConvWgradParams& p)
{
    if (!SupportedOutput(p.tparams.inputDataType, p.tparams.outputDataType)) {
        throw std::invalid_argument("Wgrad publishes float32 or the operand dtype only");
    }
    if (!TryDispatchOutput<Element>(coreNum, stream, p)) {
        throw std::invalid_argument("Wgrad static configuration cannot implement this problem");
    }
}
} // namespace

bool CanImplementAscend950Conv3dWgrad(const ConvWgradParams& params)
{
    Conv3dWgradParams const problem = MakeProblem(params);
    if (!SupportedOutput(params.tparams.inputDataType, params.tparams.outputDataType)) {
        return false;
    }
    if (params.tparams.inputDataType == ACL_FLOAT16) {
        return CanDispatchOutput<half>(
            problem, params.tparams.outputDataType, params.tparams.enableHighPrec, params.splitk);
    }
    if (params.tparams.inputDataType == ACL_BF16) {
        return CanDispatchOutput<bfloat16_t>(
            problem, params.tparams.outputDataType, params.tparams.enableHighPrec, params.splitk);
    }
    return false;
}

void Ascend950Conv3dWgrad(uint32_t blockNum, aclrtStream stream, const ConvWgradParams& params)
{
    if (params.tparams.inputDataType == ACL_FLOAT16)
        Dispatch<half>(blockNum, stream, params);
    else if (params.tparams.inputDataType == ACL_BF16)
        Dispatch<bfloat16_t>(blockNum, stream, params);
    else
        throw std::invalid_argument("Wgrad supports float16 and bfloat16 only");
}
} // namespace CatlassKernel
