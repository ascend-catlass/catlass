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

/// `LargeStride` trades the wide output chunk for a narrow one, so a stride the
/// wide instance cannot stage still fits the L1 window budget.
template <bool Identity, bool LargeStride>
struct Tiling {
    using DyL1Tile = std::conditional_t<
        Identity, Conv2dWgradDyL1Shape<128, 432>,
        std::conditional_t<LargeStride, Conv2dWgradDyL1Shape<64, 4>, Conv2dWgradDyL1Shape<64, 432>>>;
    using XL1Tile = std::conditional_t<
        Identity, Conv2dWgradXL1Shape<2, 216, 128>,
        std::conditional_t<LargeStride, Conv2dWgradXL1Shape<2, 2, 16>, Conv2dWgradXL1Shape<2, 216, 48>>>;
    using L0Tile = std::conditional_t<
        Identity, Conv2dWgradL0Shape<128, 128, 128>,
        std::conditional_t<LargeStride, Conv2dWgradL0Shape<64, 144, 64>, Conv2dWgradL0Shape<64, 144, 64>>>;
    static constexpr uint32_t L0B_STAGES = Identity ? 2 : 3;
};

/// Static configuration of one wgrad instance, shared by the launch and the
/// host-side CanImplement query so both agree on the geometry the instance walks.
template <class Element, class ElementOutput, bool Identity, bool LargeStride, bool HighPrec>
struct Config {
    using StaticTiling = Tiling<Identity, LargeStride>;
    using DispatchPolicy = Conv::Conv2dWgradPingpong<
        Arch::Ascend950,
        (Identity ? Conv::Conv2dWgradComputeMode::Identity1x1 : Conv::Conv2dWgradComputeMode::WholeWindow), 2, 2, 2,
        StaticTiling::L0B_STAGES, 1, false, HighPrec>;
    using TileCopy = Conv::Tile::WgradTileCopyTla<Arch::Ascend950, Element>;
    using TileMmad = Gemm::Tile::TileMmadTla<Arch::Ascend950, Element, layout::nZ>;
    using BlockWgrad = Conv::Block::BlockConv2dWgradTla<
        DispatchPolicy, typename StaticTiling::DyL1Tile, typename StaticTiling::XL1Tile, typename StaticTiling::L0Tile,
        Element, ElementOutput, TileCopy, TileMmad>;
    using Kernel = Conv::Kernel::BasicConv2dWgradTla<BlockWgrad, Conv::Block::Wgrad2dBlockScheduler>;
    using Device = Conv::Device::DeviceConv<Kernel>;
};

Conv2dWgradParams MakeProblem(const ConvWgradParams& p)
{
    return Conv2dWgradParams(
        p.inputShape.at(0), p.inputShape.at(1), p.gradOutputShape.at(1), p.inputShape.at(2), p.inputShape.at(3),
        p.gradOutputShape.at(2), p.gradOutputShape.at(3), p.kernelSize.at(0), p.kernelSize.at(1), p.stride.at(0),
        p.stride.at(1), p.dilation.at(0), p.dilation.at(1), p.padding.at(0), p.padding.at(0), p.padding.at(1),
        p.padding.at(1));
}

template <class Element, class ElementOutput, bool Identity, bool LargeStride, bool HighPrec>
bool CanLaunch(Conv2dWgradParams const& problem, uint32_t splitk)
{
    return Config<Element, ElementOutput, Identity, LargeStride, HighPrec>::Kernel::CanImplement(problem, splitk);
}

/// Returns false when the static instance cannot implement the problem, so the
/// caller can fall back to another instance instead of failing the whole op.
template <class Element, class ElementOutput, bool Identity, bool LargeStride, bool HighPrec>
bool TryLaunch(uint32_t coreNum, aclrtStream stream, const ConvWgradParams& p)
{
    Conv2dWgradParams problem = MakeProblem(p);
    using Kernel = typename Config<Element, ElementOutput, Identity, LargeStride, HighPrec>::Kernel;
    using Device = typename Config<Element, ElementOutput, Identity, LargeStride, HighPrec>::Device;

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
bool CanDispatch(Conv2dWgradParams const& problem, bool identity, uint32_t splitk)
{
    if (identity) {
        return CanLaunch<Element, ElementOutput, true, false, HighPrec>(problem, splitk);
    }
    return CanLaunch<Element, ElementOutput, false, false, HighPrec>(problem, splitk) ||
           CanLaunch<Element, ElementOutput, false, true, HighPrec>(problem, splitk);
}

template <class Element, class ElementOutput, bool HighPrec>
bool TryDispatch(uint32_t coreNum, aclrtStream stream, const ConvWgradParams& p)
{
    if (p.tparams.identity) {
        return TryLaunch<Element, ElementOutput, true, false, HighPrec>(coreNum, stream, p);
    }
    return TryLaunch<Element, ElementOutput, false, false, HighPrec>(coreNum, stream, p) ||
           TryLaunch<Element, ElementOutput, false, true, HighPrec>(coreNum, stream, p);
}

/// The published gradWeight is either the FP32 accumulator or the operand dtype;
/// every other combination has no instance.
bool SupportedOutput(aclDataType inputType, aclDataType outputType)
{
    return outputType == ACL_FLOAT || outputType == inputType;
}

template <class Element>
bool CanDispatchOutput(Conv2dWgradParams const& problem, aclDataType outputType, bool identity, bool highPrec,
                       uint32_t splitk)
{
    if (outputType == ACL_FLOAT) {
        return highPrec ? CanDispatch<Element, float, true>(problem, identity, splitk) :
                          CanDispatch<Element, float, false>(problem, identity, splitk);
    }
    return highPrec ? CanDispatch<Element, Element, true>(problem, identity, splitk) :
                      CanDispatch<Element, Element, false>(problem, identity, splitk);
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

bool CanImplementAscend950Conv2dWgrad(const ConvWgradParams& params)
{
    Conv2dWgradParams const problem = MakeProblem(params);
    if (!SupportedOutput(params.tparams.inputDataType, params.tparams.outputDataType)) {
        return false;
    }
    if (params.tparams.inputDataType == ACL_FLOAT16) {
        return CanDispatchOutput<half>(
            problem, params.tparams.outputDataType, params.tparams.identity, params.tparams.enableHighPrec,
            params.splitk);
    }
    if (params.tparams.inputDataType == ACL_BF16) {
        return CanDispatchOutput<bfloat16_t>(
            problem, params.tparams.outputDataType, params.tparams.identity, params.tparams.enableHighPrec,
            params.splitk);
    }
    return false;
}

void Ascend950Conv2dWgrad(uint32_t blockNum, aclrtStream stream, const ConvWgradParams& params)
{
    if (params.tparams.inputDataType == ACL_FLOAT16)
        Dispatch<half>(blockNum, stream, params);
    else if (params.tparams.inputDataType == ACL_BF16)
        Dispatch<bfloat16_t>(blockNum, stream, params);
    else
        throw std::invalid_argument("Wgrad supports float16 and bfloat16 only");
}
} // namespace CatlassKernel
