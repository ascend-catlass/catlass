/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_CONV_KERNEL_BASIC_CONV_WGRAD_TLA_HPP
#define CATLASS_CONV_KERNEL_BASIC_CONV_WGRAD_TLA_HPP

#include <acl/acl.h>
#include <cstdint>
#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/conv_coord.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/detail/kernel_adapter.hpp"
#include "catlass/epilogue/block/block_epilogue_linear_cast.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/conv/block/block_swizzle.hpp"
#include "catlass/conv/dispatch_policy.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

namespace Catlass::Conv::Kernel {

/// Rank-agnostic Conv weight-gradient kernel.
///
/// The split-K protocol, phase barrier, workspace handling and the AIV cast live
/// here only once.  Everything rank-specific -- the problem and task types, the
/// layouts derived from a problem, the tile slices and the staging contract -- is
/// read from `BlockWgrad`, which the registry already binds to a rank and a
/// problem type, so the kernel carries no geometry of its own.
///
/// `BasicConv2dWgradTla` / `BasicConv3dWgradTla` at the bottom are thin aliases,
/// so callers keep using the rank-specific names.
template <class BlockWgrad_, class BlockScheduler_>
class BasicConvWgradTla {
public:
    using BlockWgrad = BlockWgrad_;
    using ArchTag = typename BlockWgrad::ArchTag;
    using DispatchPolicy = typename BlockWgrad::DispatchPolicy;
    using ElementInput = typename BlockWgrad::ElementInput;
    using ElementAccumulator = typename BlockWgrad::ElementAccumulator;

    using Problem = typename BlockWgrad::Problem;
    using TaskCoord = typename BlockWgrad::TaskCoord;
    using BlockParams = typename BlockWgrad::BlockParams;

    using LayoutDy = typename BlockWgrad::LayoutDy;
    using LayoutX = typename BlockWgrad::LayoutX;
    using LayoutDw = typename BlockWgrad::LayoutDw;

    /// Public output dtype: selected by the block and published by an AIV cast
    /// of the finished FP32 accumulator.
    using ElementOutput = typename BlockWgrad::ElementOutput;
    using OutputCast = Epilogue::Block::BlockEpilogueLinearCast<ArchTag, ElementAccumulator, ElementOutput>;

    using BlockScheduler = BlockScheduler_;

    /// Split-K phase barrier id; the plain phase publishes its stores with it.
    static constexpr Arch::FlagID PHASE_FLAG_ID = 11;
    /// Completion barrier of the AIC reduction, awaited by the AIV cast.
    static constexpr Arch::FlagID CAST_FLAG_ID = 12;

    /// Kernel-side inputs: the problem, its filter geometry in the 8-bit Load3D
    /// form, the four GM pointers and the layouts derived from the problem.
    struct Params {
        Problem problem;
        Conv2dFilterParams filterParams;
        GM_ADDR ptrDy;
        LayoutDy layoutDy;
        GM_ADDR ptrX;
        LayoutX layoutX;
        /// FP32 split-K accumulator.  It lives in the caller's workspace buffer.
        GM_ADDR ptrDwAccum;
        LayoutDw layoutDwAccum;
        GM_ADDR ptrDw;
        uint32_t splitkFactor;
        uint32_t partials;
    };

    /// User-facing arguments.  Everything geometry-shaped is derived from the
    /// problem, so a caller cannot pass a layout that disagrees with it.  The
    /// reduction buffer is not an argument: it is the workspace
    /// GetWorkspaceSize reports.
    struct Arguments {
        Problem problem;
        GM_ADDR ptrDy;
        GM_ADDR ptrX;
        /// Public operator output in the operand dtype.  Null asks for the
        /// accumulator alone; the FP32 result then stays in the workspace.
        GM_ADDR ptrDw;
        uint32_t splitkFactor{1};
    };

    static uint32_t PartialCount(Problem const& p, uint32_t splitk)
    {
        uint32_t const partials = WgradPartialCount(p.kSize(), OutputElements(p), splitk);
        return DispatchPolicy::enableHighPrecision ? partials : 1u;
    }

    /// Problem-only precheck: everything a launch depends on except the buffers.
    static bool CanImplement(Problem const& p, uint32_t splitkFactor)
    {
        if (splitkFactor == 0) {
            return false;
        }
        if (!BlockWgrad::CanImplementProblem(p)) {
            return false;
        }
        uint32_t const partials = PartialCount(p, splitkFactor);
        auto scheduler = BlockScheduler::template Make<BlockWgrad>(p, partials > 1 ? partials : splitkFactor);
        if (!scheduler.TaskSpaceFits()) {
            return false;
        }
        // The accumulator workspace is zeroed before every launch, so a tile
        // whose partition has no contributing chunk is published as zero.
        return true;
    }

    static bool CanImplement(const Arguments& args)
    {
        return CanImplement(args.problem, args.splitkFactor);
    }

    /// Host hook used by DeviceConv before the compute launch.  The MemSet
    /// kernel runs on the same stream, so the reduction always sees zeroed
    /// accumulator storage regardless of how the caller allocated it.
    static aclError LaunchMemSet(Params const& params, aclrtStream stream);

    /// The split-K accumulator is the workspace; publishing into the same bytes
    /// would destroy the sums the cast still has to read.  Compare full ranges:
    /// comparing only the bases would accept a partially overlapping output.
    static bool ValidateWorkspace(const Arguments& args, uint8_t* workspace)
    {
        if (args.ptrDw == nullptr) {
            return true;
        }
        if (workspace == nullptr) {
            return false;
        }

        uint64_t const elements = OutputElements(args.problem);
        uint64_t const accumulatorBytes = GetWorkspaceSize(args);
        uint64_t const outputBytes = elements * sizeof(ElementOutput);

        auto const workspaceBegin = reinterpret_cast<uintptr_t>(workspace);
        auto const outputBegin = reinterpret_cast<uintptr_t>(args.ptrDw);
        if (accumulatorBytes > uint64_t(UINTPTR_MAX) - workspaceBegin ||
            outputBytes > uint64_t(UINTPTR_MAX) - outputBegin) {
            return false;
        }

        uintptr_t const workspaceEnd = workspaceBegin + accumulatorBytes;
        uintptr_t const outputEnd = outputBegin + outputBytes;
        return outputEnd <= workspaceBegin || outputBegin >= workspaceEnd;
    }

    /// Elements of the public gradWeight: the published run is exactly this many
    /// elements. Each FP32 partial has the same extent.
    CATLASS_HOST_DEVICE
    static uint64_t OutputElements(Problem const& p)
    {
        return BlockWgrad::OutputElements(p);
    }

    static uint64_t AccumulatorElements(Problem const& p)
    {
        return OutputElements(p);
    }

    static size_t GetWorkspaceSize(const Arguments& args)
    {
        // Each partition owns a full FP32 plane on the compensated path.
        // The first plane also holds the final result for accumulator-only calls.
        uint64_t const bytes = AccumulatorElements(args.problem) * sizeof(ElementAccumulator) *
                               PartialCount(args.problem, args.splitkFactor);
        return static_cast<size_t>(bytes);
    }

    static Conv2dFilterParams MakeFilterParams(Problem const& p)
    {
        return Conv2dFilterParams(
            static_cast<uint8_t>(p.kh), static_cast<uint8_t>(p.kw), static_cast<uint8_t>(p.padLeft),
            static_cast<uint8_t>(p.padRight), static_cast<uint8_t>(p.padTop), static_cast<uint8_t>(p.padBottom),
            static_cast<uint8_t>(p.strideH), static_cast<uint8_t>(p.strideW), static_cast<uint8_t>(p.dilationH),
            static_cast<uint8_t>(p.dilationW));
    }

    static Params ToUnderlyingArguments(const Arguments& args, uint8_t* workspace)
    {
        Problem const& p = args.problem;
        Params params;
        params.problem = p;
        params.filterParams = MakeFilterParams(p);
        params.ptrDy = args.ptrDy;
        params.ptrX = args.ptrX;
        // DeviceConv::Initialize refuses a null workspace when GetWorkspaceSize is
        // non-zero, so the accumulator is always backed here.
        params.ptrDwAccum = workspace;
        params.layoutDy = BlockWgrad::MakeLayoutDy(p);
        params.layoutX = BlockWgrad::MakeLayoutX(p);
        params.layoutDwAccum = BlockWgrad::MakeLayoutDw(p);
        params.ptrDw = args.ptrDw;
        params.partials = PartialCount(p, args.splitkFactor);
        params.splitkFactor = params.partials > 1 ? params.partials : args.splitkFactor;
        return params;
    }

    CATLASS_DEVICE
    BasicConvWgradTla() : cast_(resource_)
    {}

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params);

    /// AIC side: build the GM tensors from the layouts, create the block and the
    /// scheduler, then hand one task at a time to the block.
    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const& params)
    {
        Problem const& problem = params.problem;

        AscendC::GlobalTensor<ElementInput> gmDy;
        gmDy.SetGlobalBuffer((__gm__ ElementInput*)params.ptrDy);
        gmDy.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
        AscendC::GlobalTensor<ElementInput> gmX;
        gmX.SetGlobalBuffer((__gm__ ElementInput*)params.ptrX);
        gmX.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
        AscendC::GlobalTensor<ElementAccumulator> gmDwAccum;
        gmDwAccum.SetGlobalBuffer((__gm__ ElementAccumulator*)params.ptrDwAccum);

        auto tensorDy = tla::MakeTensor(gmDy, params.layoutDy, Arch::PositionGM{});
        auto tensorX = tla::MakeTensor(gmX, params.layoutX, Arch::PositionGM{});

        BlockWgrad blockWgrad(resource_, problem);

        auto scheduler = BlockScheduler::template Make<BlockWgrad>(problem, params.splitkFactor);
        uint32_t const phases = scheduler.IsPartitioned() ? 2u : 1u;

        for (uint32_t phase = 0; phase < phases; ++phase) {
            if (phase == 1 && params.partials == 1) {
                AscendC::CrossCoreWaitFlag<0, PIPE_FIX>(PHASE_FLAG_ID);
            }
            uint32_t const tasks = scheduler.GetTaskCount(phase);
            for (uint64_t taskIdx = AscendC::GetBlockIdx(); taskIdx < tasks; taskIdx += AscendC::GetBlockNum()) {
                TaskCoord const task = scheduler.GetBlockCoord(static_cast<uint32_t>(taskIdx), phase);
                bool const atomicWriteback = phase != 0 && params.partials == 1;
                uint64_t const plane = params.partials > 1 ? task.partition : 0;
                auto tensorDwAccum = tla::MakeTensor(
                    gmDwAccum[plane * OutputElements(problem)], params.layoutDwAccum, Arch::PositionGM{});
                uint32_t const mBegin = task.mIdx * BlockWgrad::BASE_M;
                uint32_t const mCount =
                    (mBegin + BlockWgrad::BASE_M <= problem.cout) ? BlockWgrad::BASE_M : (problem.cout - mBegin);

                // dY of the whole batch: the block decodes the chunks of its
                // phase itself, because one task accumulates across chunks.
                auto tensorDyTile = BlockWgrad::MakeDyTile(tensorDy, problem, mBegin, mCount);
                // X is addressed by absolute input coordinates inside the block's
                // window, so it is passed whole.
                auto tensorXTile = BlockWgrad::MakeXTile(tensorX, problem);
                // gradWeight crop: one C0 channel block of the task's filter slice.
                auto tensorDwTile = BlockWgrad::MakeDwTile(tensorDwAccum, problem, task, mBegin, mCount);

                BlockParams blockParams =
                    BlockWgrad::MakeBlockParams(problem, params.filterParams, task, atomicWriteback);
                blockWgrad(tensorDyTile, tensorXTile, tensorDwTile, blockParams);
            }
            // Only the shared accumulator needs ordering between the plain
            // store and the atomic additions.
            if (phases == 2 && phase == 0 && params.partials == 1) {
                AscendC::CrossCoreSetFlag<0, PIPE_FIX>(PHASE_FLAG_ID);
            }
        }
        // The reduction is complete on every AIC, including the cores that found no
        // task: restore the atomic state, drain the pipes, and publish the completion
        // so the AIV half may read the accumulator.
        AscendC::SetAtomicNone();
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(CAST_FLAG_ID);
    }

    /// Sum planes in partition order. Kahan compensation retains the rounding
    /// residual of each addition when large opposite-signed partials cancel.
    /// The dispatch policy keeps this optional because the ordinary FP32 add is
    /// the default path.
    CATLASS_DEVICE static void ReducePartials(
        Arch::Resource<ArchTag>& resource, AscendC::GlobalTensor<float> accum, uint64_t elements, uint32_t partials)
    {
        constexpr uint32_t TILE = 512;
        auto sum = resource.ubBuf.template GetBufferByByte<float>(0);
        AscendC::LocalTensor<float> term[2] = {
            resource.ubBuf.template GetBufferByByte<float>(2 * TILE * sizeof(float)),
            resource.ubBuf.template GetBufferByByte<float>(3 * TILE * sizeof(float))};
        uint32_t const cores = AscendC::GetBlockNum() * AscendC::GetSubBlockNum();
        if constexpr (DispatchPolicy::enableHighPrecision) {
            auto correction = resource.ubBuf.template GetBufferByByte<float>(TILE * sizeof(float));
            AscendC::LocalTensor<float> next[2] = {
                resource.ubBuf.template GetBufferByByte<float>(4 * TILE * sizeof(float)),
                resource.ubBuf.template GetBufferByByte<float>(5 * TILE * sizeof(float))};
            uint32_t nextBuffer = 0;
            for (uint64_t offset = uint64_t(AscendC::GetBlockIdx()) * TILE; offset < elements; offset += cores * TILE) {
                uint32_t const count = elements - offset < TILE ? static_cast<uint32_t>(elements - offset) : TILE;
                AscendC::DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0};
                AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0};
                AscendC::Duplicate(sum, 0.0f, count);
                AscendC::Duplicate(correction, 0.0f, count);
                for (uint32_t part = 0; part < partials; ++part) {
                    uint32_t const termBuffer = part & 1;
                    uint32_t const outputBuffer = nextBuffer;
                    AscendC::DataCopyPad(term[termBuffer], accum[part * elements + offset], copy, pad);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::Sub(term[termBuffer], term[termBuffer], correction, count);
                    AscendC::Add(next[outputBuffer], sum, term[termBuffer], count);
                    AscendC::Sub(correction, next[outputBuffer], sum, count);
                    AscendC::Sub(correction, correction, term[termBuffer], count);
                    sum = next[outputBuffer];
                    nextBuffer ^= 1;
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::DataCopyPad(accum[offset], sum, copy);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        } else {
            for (uint64_t offset = uint64_t(AscendC::GetBlockIdx()) * TILE; offset < elements; offset += cores * TILE) {
                uint32_t const count = elements - offset < TILE ? static_cast<uint32_t>(elements - offset) : TILE;
                AscendC::DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0};
                AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0};
                AscendC::Duplicate(sum, 0.0f, count);
                for (uint32_t part = 0; part < partials; ++part) {
                    uint32_t const buffer = part & 1;
                    AscendC::DataCopyPad(term[buffer], accum[part * elements + offset], copy, pad);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::Add(sum, sum, term[buffer], count);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::DataCopyPad(accum[offset], sum, copy);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }

    /// AIV side: publish the finished FP32 accumulator in the operand dtype.
    ///
    /// Every AIV waits for its AIC and then all of them meet at the inter-block
    /// barrier, so the first read of the accumulator happens after the last atomic
    /// update.  A null `ptrDw` asks for the accumulator alone and skips the cast.
    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const& params)
    {
        Catlass::Arch::CrossCoreFlag flagAicFinishCast(CAST_FLAG_ID);
        Catlass::Arch::CrossCoreWaitFlag(flagAicFinishCast);
        Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
        AscendC::GlobalTensor<ElementAccumulator> gmAccum;
        gmAccum.SetGlobalBuffer(reinterpret_cast<__gm__ ElementAccumulator*>(params.ptrDwAccum));
        if (params.partials > 1) {
            ReducePartials(resource_, gmAccum, OutputElements(params.problem), params.partials);
            Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
        }
        if (params.ptrDw == nullptr) {
            return;
        }
        AscendC::GlobalTensor<ElementOutput> gmOutput;
        gmOutput.SetGlobalBuffer(reinterpret_cast<__gm__ ElementOutput*>(params.ptrDw));

        cast_(gmOutput, gmAccum, OutputElements(params.problem));

        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    /// The whole local memory of this core, and the AIV cast that takes its UB
    /// staging from it.  Both are built here so every allocation happens before
    /// the operator body runs.
    Arch::Resource<ArchTag> resource_;
    OutputCast cast_;
};

/// Clear the split-K accumulator before the wgrad launch.
///
/// The accumulator is device memory, so a host memset is not a valid
/// initialisation.  This tiny AIV kernel is launched on the same stream ahead of
/// the wgrad kernel and fills the whole workspace with zero using one reusable
/// UB block; DataCopyPad handles the non-32-Byte tail.  `Element` is the
/// accumulator dtype and `ArchTag` selects the local memory the block comes from.
template <class ArchTag_, class Element_>
class WgradMemSetKernel {
public:
    using ArchTag = ArchTag_;
    using Element = Element_;

    static constexpr uint32_t CHUNK = 8192;

    struct Params {
        GM_ADDR ptr;
        uint64_t bytes;
    };

    CATLASS_DEVICE
    WgradMemSetKernel()
    {
        ub_ = resource.ubBuf.template GetBufferByByte<Element>(0);
    }

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params);

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const& params)
    {}

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const& params)
    {
        if (params.ptr == nullptr || params.bytes < sizeof(Element)) {
            return;
        }

        AscendC::GlobalTensor<Element> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(params.ptr));

        uint64_t const total = params.bytes / sizeof(Element);
        uint32_t const block = AscendC::GetBlockIdx();
        uint32_t const blocks = AscendC::GetBlockNum();
        for (uint64_t offset = uint64_t(block) * CHUNK; offset < total; offset += uint64_t(blocks) * CHUNK) {
            uint64_t const left = total - offset;
            uint32_t const count = static_cast<uint32_t>(left < CHUNK ? left : CHUNK);
            AscendC::Duplicate(ub_, Element(0), count);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopyExtParams copyParams(1, static_cast<uint32_t>(count * sizeof(Element)), 0, 0, 0);
            AscendC::DataCopyPad(gm[offset], ub_, copyParams);
        }
    }

private:
    /// The UB block is taken once, when the kernel object is built.
    Arch::Resource<ArchTag> resource;
    AscendC::LocalTensor<Element> ub_;
};

template <class BlockWgrad, class BlockScheduler>
aclError BasicConvWgradTla<BlockWgrad, BlockScheduler>::LaunchMemSet(Params const& params, aclrtStream stream)
{
    using MemSetKernel = WgradMemSetKernel<ArchTag, ElementAccumulator>;
    // Every partial owns a full plane, and a plane whose partition contributes no
    // chunk is never written by the wgrad kernel, so all of them are cleared.
    uint64_t const bytes =
        static_cast<uint64_t>(AccumulatorElements(params.problem)) * sizeof(ElementAccumulator) * params.partials;
    typename MemSetKernel::Params clear{params.ptrDwAccum, bytes};
    Catlass::KernelAdapter<MemSetKernel><<<1, nullptr, stream>>>(clear);
    return ACL_SUCCESS;
}

/// Compatibility aliases: the rank-specific class names stay available, without a
/// rank policy parameter.  The block they are instantiated with already names the
/// rank, so a mismatch between the alias and the block is a compile-time error in
/// the block's own `static_assert(Tiling::RANK == ...)`.
template <class BlockWgrad, class BlockScheduler>
using BasicConv2dWgradTla = BasicConvWgradTla<BlockWgrad, BlockScheduler>;

template <class BlockWgrad, class BlockScheduler>
using BasicConv3dWgradTla = BasicConvWgradTla<BlockWgrad, BlockScheduler>;

} // namespace Catlass::Conv::Kernel

#endif // CATLASS_CONV_KERNEL_BASIC_CONV_WGRAD_TLA_HPP
