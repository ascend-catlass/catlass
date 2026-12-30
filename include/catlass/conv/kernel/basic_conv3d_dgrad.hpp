/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_CONV_KERNEL_BASIC_CONV3D_DGRAD_HPP
#define CATLASS_CONV_KERNEL_BASIC_CONV3D_DGRAD_HPP

#if defined(CATLASS_ARCH) && CATLASS_ARCH == 3510

#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/status.hpp"
#include "tiling/platform/platform_ascendc.h"
#include "tla/layout.hpp"
#include "catlass/conv/kernel/basic_conv2d_tla.hpp"
#include "catlass/gemm/kernel/splitk_matmul.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/conv/dispatch_policy.hpp"
#include "catlass/conv/tile/tile_copy.hpp"
#include "catlass/conv_coord.hpp"
#include "tla/tensor.hpp"
#include "catlass/conv/block/block_conv3d_dgrad.hpp"
#include "catlass/coord.hpp"
#include "catlass/matrix_coord.hpp"

// Shared coordinate helpers for the rank-independent dgrad kernel.
namespace Catlass::Conv::Kernel::DgradShared::detail {
struct TaskCoordinate {
    uint64_t remaining;
    template <class Integer>
    CATLASS_HOST_DEVICE Integer Take(Integer extent)
    {
        const Integer value = static_cast<Integer>(remaining % extent);
        remaining /= extent;
        return value;
    }
};

} // namespace Catlass::Conv::Kernel::DgradShared::detail

namespace Catlass::Conv::Kernel {

namespace detail {
struct InputWindow {
    int32_t start;
    uint32_t extent;
    uint8_t padBefore{0};
    uint8_t padAfter{0};
};
CATLASS_DEVICE InputWindow ClipInputWindow(int64_t start, uint64_t span, uint32_t inputExtent)
{
    const int64_t end = start + static_cast<int64_t>(span);
    const int64_t last = static_cast<int64_t>(inputExtent) - 1;
    InputWindow window{};
    // CanImplement checks the descriptor bounds before any launch or narrowing.
    window.padBefore = start < 0 ? static_cast<uint8_t>(-start) : 0;
    window.padAfter = end > last ? static_cast<uint8_t>(end - last) : 0;
    const int64_t clippedStart = start < 0 ? 0 : start;
    const int64_t clippedEnd = end > last ? last : end;
    if (clippedStart <= clippedEnd) {
        window.start = static_cast<int32_t>(clippedStart);
        window.extent = static_cast<uint32_t>(clippedEnd - clippedStart + 1);
    }
    return window;
}

CATLASS_DEVICE InputWindow MakeConvWindow(
    uint32_t outputStart, uint32_t outputExtent, uint32_t stride, uint32_t kernel, uint32_t dilation, int64_t padOffset,
    uint32_t inputExtent)
{
    return ClipInputWindow(
        int64_t(outputStart) * stride + padOffset,
        uint64_t(outputExtent - 1) * stride + uint64_t(kernel - 1) * dilation, inputExtent);
}

} // namespace detail
} // namespace Catlass::Conv::Kernel

namespace Catlass::Conv::Kernel {

// Packed dgrad convolution with depth accumulation and direct NCDHW output.
template <class BlockConv_, class BlockEpilogue_, class BlockScheduler_>
class BasicConv3dDgradPacked {
public:
    using BlockConv = BlockConv_;
    using ArchTag = typename BlockConv::ArchTag;
    using ElementFmap = typename BlockConv::ElementFmap;
    using ElementFilter = typename BlockConv::ElementFilter;
    using ElementOut = typename BlockConv::ElementOut;

    using BlockScheduler = BlockScheduler_;

    struct Params {
        // Data members
        Conv3dParams problemShape;
        GM_ADDR ptrFmap;
        GM_ADDR ptrFilter;
        GM_ADDR ptrOut;
        GM_ADDR ptrBias;
        bool precisionReverse = false;
    };

    using Arguments = Params;

    static bool OutputExtentMatches(
        uint32_t input, uint32_t kernel, uint32_t stride, uint32_t dilation, uint32_t padding, uint32_t actual)
    {
        if (input == 0 || kernel == 0 || stride == 0 || dilation == 0 || actual == 0) {
            return false;
        }
        const uint64_t effectiveKernel = 1 + static_cast<uint64_t>(kernel - 1) * dilation;
        const uint64_t paddedInput = static_cast<uint64_t>(input) + 2ULL * padding;
        if (paddedInput > 0xffffffffULL || effectiveKernel > 0xffffffffULL || paddedInput < effectiveKernel) {
            return false;
        }
        const uint64_t expected = (paddedInput - effectiveKernel) / stride + 1;
        return expected <= 0xffffffffULL && expected == static_cast<uint64_t>(actual);
    }

    static bool CanImplement(const Arguments& args)
    {
        const Conv3dParams& shape = args.problemShape;
        if (shape.cin0() != Conv3dParams::N0 || shape.n0() != Conv3dParams::N0 || shape.cout0() != Conv3dParams::N0 ||
            shape.n1() != shape.cout1()) {
            return false;
        }
        const uint64_t alignedCout = static_cast<uint64_t>(shape.cout1()) * shape.cout0();
        const uint64_t previousAlignedCout = static_cast<uint64_t>(shape.cout1() - 1) * shape.cout0();
        if (shape.cout() <= previousAlignedCout || shape.cout() > alignedCout || alignedCout > 0xffffffffULL) {
            return false;
        }
        if (!OutputExtentMatches(shape.di(), shape.kd(), shape.sD(), shape.dD(), shape.padhead(), shape.dout()) ||
            !OutputExtentMatches(shape.hi(), shape.kh(), shape.sH(), shape.dH(), shape.padtop(), shape.ho()) ||
            !OutputExtentMatches(shape.wi(), shape.kw(), shape.sW(), shape.dW(), shape.padleft(), shape.wo())) {
            return false;
        }

        using Fmap = typename BlockConv::FmapL1TileShape;
        using namespace Catlass::Conv::Detail::Conv3dDgradResources;
        if (!PackedWindowFits(shape.hi(), shape.ho(), shape.kh(), shape.sH(), shape.dH(), shape.padtop(), Fmap::Ho) ||
            !PackedWindowFits(shape.wi(), shape.wo(), shape.kw(), shape.sW(), shape.dW(), shape.padleft(), Fmap::Wo))
            return false;

        const uint64_t outHw = static_cast<uint64_t>(shape.ho()) * shape.wo();
        if (outHw == 0 || outHw > 0xffffffffULL) {
            return false;
        }
        // Several Conv3dParams accessors and block offsets are uint32_t.
        // Reject shapes before any of those products can silently wrap.
        const uint32_t fmapFactors[] = {shape.batch(), shape.di(), shape.cin1(), shape.hi(), shape.wi(), shape.cin0()};
        const uint32_t filterFactors[] = {shape.kd(), shape.cin1(), shape.kh(),  shape.kw(),
                                          shape.n1(), shape.n0(),   shape.cin0()};
        const uint32_t outputFactors[] = {shape.batch(), shape.dout(), shape.cout1(),
                                          shape.ho(),    shape.wo(),   shape.cout0()};
        // Positive integer factors make every accessor subproduct no larger
        // than one of these complete physical tensors.
        if (!Catlass::Conv::Detail::Conv3dDgradResources::PositiveProductFits(fmapFactors, 6, 0xffffffffULL) ||
            !Catlass::Conv::Detail::Conv3dDgradResources::PositiveProductFits(filterFactors, 7, 0xffffffffULL) ||
            !Catlass::Conv::Detail::Conv3dDgradResources::PositiveProductFits(outputFactors, 6, 0xffffffffULL)) {
            return false;
        }
        return BlockConv::ResourcesFit(shape);
    }

    static size_t GetWorkspaceSize(const Arguments& args)
    {
        return 0;
    }

    static Params ToUnderlyingArguments(const Arguments& args, uint8_t*)
    {
        return args;
    }

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params);

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const& params)
    {
        using Fmap = typename BlockConv::FmapL1TileShape;
        using Filter = typename BlockConv::FilterL1TileShape;
        using Storage = typename BlockConv::StoragePolicy;
        constexpr bool rawA = Storage::kRawFmap;
        constexpr bool rawB = Storage::kDirectFilter;
        constexpr bool compact = Storage::kCompactFilter;
        constexpr bool nchw = std::is_same_v<typename Storage::OutputLayout, layout::NCDHW>;
        const auto& p = params.problemShape;
        const uint32_t channels = Storage::ReductionChannels(p);
        const Conv2dParams problem(
            1, p.hi(), p.wi(), channels, p.cout(), p.kh(), p.kw(), p.padleft(), p.padleft(), p.padtop(), p.padtop(),
            p.sH(), p.sW(), p.dH(), p.dW());
        BlockScheduler scheduler(
            Conv2dCoord(1, p.ho(), p.wo(), p.cout(), CeilDiv(channels, 16u)),
            Conv2dHoWoCoCoord(Fmap::Ho, Fmap::Wo, Filter::Cout));
        const uint32_t planeTasks = scheduler.GetLoops();
        Arch::Resource<ArchTag> resource;
        BlockConv block(resource, problem.getFilterParams());
        const auto fmapLayout = tla::MakeLayoutFmap<ElementFmap>(1u, CeilDiv(channels, 16u), p.hi(), p.wi());
        const auto filterLayout = tla::MakeLayoutFilter<ElementFilter, Arch::PositionGM>(
            CeilDiv(channels, 16u), p.kh(), p.kw(), p.alignCout());
        constexpr uint32_t outC0 = BYTE_PER_C0 / sizeof(ElementOut);
        const auto outputLayout =
            tla::MakeLayoutFmap<ElementOut>(1u, CeilDiv(p.cout(), outC0), nchw ? p.dout() * p.ho() : p.ho(), p.wo());
        for (uint64_t task = AscendC::GetBlockIdx(); task < uint64_t(p.batch()) * p.dout() * planeTasks;
             task += AscendC::GetBlockNum()) {
            DgradShared::detail::TaskCoordinate index{task};
            const auto coord = scheduler.GetBlockCoord(index.Take(planeTasks));
            const auto actual = scheduler.GetActualBlockShape(coord);
            const uint32_t depth = index.Take(p.dout()), batch = index.remaining;
            const uint32_t hStart = coord.h() * Fmap::Ho, wStart = coord.w() * Fmap::Wo,
                           nStart = coord.cout() * Filter::Cout;
            auto h = detail::MakeConvWindow(
                hStart, actual.h(), p.sH(), p.kh(), p.dH(), -static_cast<int64_t>(p.padtop()), p.hi());
            auto w = detail::MakeConvWindow(
                wStart, actual.w(), p.sW(), p.kw(), p.dW(), -static_cast<int64_t>(p.padleft()), p.wi());
            const bool spatialEmpty = !h.extent || h.extent > p.hi() || !w.extent || w.extent > p.wi();
            if (spatialEmpty) {
                h = {0, 1, 0, static_cast<uint8_t>(uint64_t(actual.h() - 1) * p.sH() + uint64_t(p.kh() - 1) * p.dH())};
                w = {0, 1, 0, static_cast<uint8_t>(uint64_t(actual.w() - 1) * p.sW() + uint64_t(p.kw() - 1) * p.dW())};
            }
            uint8_t pads[4] = {w.padBefore, w.padAfter, h.padBefore, h.padAfter};
            const Conv2dCoord inputActual(1, h.extent, w.extent, actual.cout(), CeilDiv(channels, 16u));
            block.LoadBias(params.ptrBias, nStart, actual.cout(), p.alignCout());
            const uint64_t outputBatch =
                nchw ? uint64_t(p.cout()) * p.dout() * p.ho() * p.wo() : p.outputOneBatchSize();
            const uint64_t outputPlane = nchw ? 0u : uint64_t(depth) * p.ho() * p.wo() * p.alignCout();
            AscendC::GlobalTensor<ElementOut> outGm;
            outGm.SetGlobalBuffer(reinterpret_cast<__gm__ ElementOut*>(
                params.ptrOut + (uint64_t(batch) * outputBatch + outputPlane) * sizeof(ElementOut)));
            const auto out = tla::MakeTensor(outGm, outputLayout, Arch::PositionGM{});
            const auto output = GetTile(
                out, tla::MakeCoord(0, nStart / outC0, nchw ? depth * p.ho() + hStart : hStart, wStart, 0),
                tla::MakeShape(1u, CeilDiv(actual.cout(), outC0), actual.h(), actual.w(), outC0));
            uint32_t first = 0, end = p.kd();
            while (first < end && int64_t(depth) * p.sD() + int64_t(first) * p.dD() - p.padhead() < 0)
                ++first;
            while (end > first && int64_t(depth) * p.sD() + int64_t(end - 1) * p.dD() - p.padhead() >= p.di())
                --end;
            const bool depthEmpty = first == end;
            if (depthEmpty) {
                first = 0;
                end = 1;
            }
            // Keep adjacent channel groups together across depth for the packed BF16 path.
            // This avoids a long depth-major FP32 accumulation chain without adding a cast or workspace.
            constexpr bool channelMajor = std::is_same_v<ElementFmap, bfloat16_t> && !rawA && !rawB && !compact;
            const uint32_t groups = channelMajor ? CeilDiv(CeilDiv(channels, 16u), Fmap::Cin1) : 1;
            for (uint32_t group = 0; group < groups; ++group) {
                for (uint32_t tap = first; tap < end; ++tap) {
                    const uint32_t source = depthEmpty ? 0u : depth * p.sD() + tap * p.dD() - p.padhead();
                    block.SetLiftViews(
                        channels, p.di(), source, tap, p.kd(), p.cout(), spatialEmpty || depthEmpty, compact,
                        params.precisionReverse);
                    const uint64_t fmapBatch =
                        rawA ? uint64_t(channels) * p.di() * p.hi() * p.wi() : p.fmapOneBatchSize();
                    const uint64_t fmapPlane = rawA ? 0u : uint64_t(source) * p.cin1() * p.cin0() * p.hi() * p.wi();
                    AscendC::GlobalTensor<ElementFmap> fmapGm;
                    fmapGm.SetGlobalBuffer(reinterpret_cast<__gm__ ElementFmap*>(
                        params.ptrFmap + (uint64_t(batch) * fmapBatch + fmapPlane) * sizeof(ElementFmap)));
                    const auto a = tla::MakeTensor(fmapGm, fmapLayout, Arch::PositionGM{});
                    const uint64_t filterPlane =
                        rawB || compact ? 0u : uint64_t(tap) * p.cin1() * p.khkw() * p.n1() * p.n0() * p.cin0();
                    AscendC::GlobalTensor<ElementFilter> filterGm;
                    filterGm.SetGlobalBuffer(reinterpret_cast<__gm__ ElementFilter*>(
                        params.ptrFilter + filterPlane * sizeof(ElementFilter)));
                    const auto b = tla::MakeTensor(filterGm, filterLayout, Arch::PositionGM{});
                    const auto tileA = GetTile(
                        a, tla::MakeCoord(0, 0, uint32_t(h.start), uint32_t(w.start), 0),
                        tla::MakeShape(1u, CeilDiv(channels, 16u), h.extent, w.extent, 16u));
                    const auto tileB = GetTile(
                        b, tla::MakeCoord(0, 0, 0, nStart, 0),
                        tla::MakeShape(CeilDiv(channels, 16u), p.kh(), p.kw(), actual.cout(), 16u));
                    block(
                        tileA, tileB, output, inputActual, pads, group == 0 && tap == first,
                        group + 1 == groups && tap + 1 == end, 0xFFFFFFFFu, channelMajor ? group : 0u,
                        channelMajor ? group + 1 : 0xFFFFFFFFu);
                }
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const& params)
    {}
};

} // namespace Catlass::Conv::Kernel

namespace Catlass::Conv::Kernel::Layout::DgradPlaneTransport {
using Block::DgradPlaneTransport::CopyTask;

// Task index distance between two tasks a core owns.
template <bool UseTaskRatio = true>
CATLASS_DEVICE uint64_t TransformTaskStep()
{
    return uint64_t(AscendC::GetBlockNum()) * (UseTaskRatio ? AscendC::GetTaskRation() : 1);
}

// One queued block per core; its caller prepares every CopyTask and hands it in.
template <class TensorDst, class TensorSrc, uint32_t Bytes, class Element = uint16_t, bool Expanded = false>
struct TransformTaskQueue {
    Block::Conv3dDgrad::TransformCopyBlock<Element, Bytes, Expanded> copy;
    CATLASS_DEVICE TransformTaskQueue(TensorDst& dst, TensorSrc& src, uint32_t bufferBytes = Bytes)
        : copy(
              reinterpret_cast<GM_ADDR>(const_cast<__gm__ Element*>(src.GetPhyAddr())),
              reinterpret_cast<GM_ADDR>(const_cast<__gm__ Element*>(dst.GetPhyAddr())), bufferBytes)
    {}
    CATLASS_DEVICE void operator()(CopyTask const& task)
    {
        copy(task);
    }
};

// Both OIDHW orientations use the same C0-by-C0 DMA descriptor. Padding
// belongs to the transfer; channel tails no longer need scalar GM reads.
template <bool Ordinary>
CATLASS_DEVICE CopyTask MakeFilterTransformTask(
    uint64_t task, uint32_t inputBlocks, uint32_t outputBlocks, uint32_t inputChannels, uint32_t outputChannels,
    uint32_t area, uint32_t volume)
{
    const uint32_t output = task % outputBlocks * 16;
    const uint64_t outer = task / outputBlocks;
    const uint32_t tap = outer % area + outer / (area * inputBlocks) * area;
    const uint32_t input = outer / area % inputBlocks * 16;
    const uint32_t rows = inputChannels - input < 16 ? inputChannels - input : 16;
    const uint32_t columns = outputChannels - output < 16 ? outputChannels - output : 16;
    const uint64_t source = Ordinary ? (uint64_t(input) * outputChannels + output) * volume + (volume - 1 - tap) :
                                       (uint64_t(output) * inputChannels + input) * volume + tap;
    CopyTask copy{
        source,
        task * 256,
        Ordinary ? uint64_t(outputChannels) * volume : volume,
        Ordinary ? volume : uint64_t(inputChannels) * volume,
        rows,
        columns,
        16,
        512};
    copy.rightPadColumns = 16 - columns;
    return copy;
}

template <bool Ordinary, class TensorDst, class TensorSrc>
CATLASS_DEVICE void RunConv3dDgradFilterTransform(
    TensorDst& dst, TensorSrc& src, uint32_t outputChannels, uint32_t inputChannels, uint32_t kernelD, uint32_t kernelH,
    uint32_t kernelW)
{
    const uint32_t inputBlocks = (inputChannels + 15) / 16;
    const uint32_t outputBlocks = (outputChannels + 15) / 16;
    const uint32_t area = kernelH * kernelW;
    const uint32_t volume = kernelD * area;
    const uint64_t tasks = uint64_t(inputBlocks) * outputBlocks * volume;
    const uint64_t step = TransformTaskStep();
    if (!step)
        return;
    TransformTaskQueue<TensorDst, TensorSrc, 512> queue(dst, src);
    for (uint64_t index = AscendC::GetBlockIdx(); index < tasks; index += step)
        queue(MakeFilterTransformTask<Ordinary>(
            index, inputBlocks, outputBlocks, inputChannels, outputChannels, area, volume));
}

template <class Contract, uint32_t SourceChannels>
CATLASS_DEVICE CopyTask MakeFmapPackTask(
    uint64_t task, uint32_t channels, uint32_t depth, uint32_t spatial, uint32_t channelBlocks, uint32_t spatialTiles)
{
    const uint32_t begin = task % spatialTiles * Contract::SpatialChunk;
    const uint32_t outer = task / spatialTiles;
    const uint32_t c1 = outer % channelBlocks;
    const uint32_t d = outer / channelBlocks % depth;
    const uint32_t n = outer / channelBlocks / depth;
    const uint32_t count = spatial - begin < Contract::SpatialChunk ? spatial - begin : Contract::SpatialChunk;
    const uint64_t source = ((uint64_t(n) * channels + c1 * SourceChannels) * depth + d) * spatial + begin;
    const uint64_t destination = (((uint64_t(n) * depth + d) * channelBlocks + c1) * spatial + begin) * Contract::C0;
    const uint32_t rows =
        channels - c1 * SourceChannels < SourceChannels ? channels - c1 * SourceChannels : SourceChannels;
    return CopyTask{
        source,
        destination,
        uint64_t(depth) * spatial,
        1,
        rows,
        count,
        Contract::C0,
        uint32_t(count * Contract::C0 * sizeof(uint16_t))};
}

template <
    class Contract, uint32_t SourceChannels = Contract::C0, bool FullSpatialTiles = false, class TensorDst,
    class TensorSrc>
CATLASS_DEVICE void RunConv3dDgradFmapPackImpl(
    TensorDst& dst, TensorSrc& src, uint32_t channels, uint32_t depth, uint32_t height, uint32_t width,
    uint32_t batch = 1)
{
    // Example 108 CopyC0Tensor expresses channel packing as an ND DMA.
    // Add the depth-plane offset while retaining the existing destination
    // NDC1HWC0 format, C0=4/16 contract and per-task ownership.
    static_assert(SourceChannels <= Contract::C0);
    constexpr uint32_t bytes = Contract::SpatialChunk * Contract::C0 * sizeof(uint16_t);
    static_assert(bytes <= Catlass::Arch::Ascend950::UB_SIZE);
    const uint32_t spatial = height * width;
    const uint32_t spatialTiles = FullSpatialTiles ? spatial / Contract::SpatialChunk :
                                                     (spatial + Contract::SpatialChunk - 1) / Contract::SpatialChunk;
    const uint32_t channelBlocks = (channels + SourceChannels - 1) / SourceChannels;
    const uint64_t tasks = uint64_t(batch) * depth * channelBlocks * spatialTiles;
    const uint64_t step = TransformTaskStep();
    if (!step)
        return;
    TransformTaskQueue<TensorDst, TensorSrc, bytes> queue(dst, src);
    for (uint64_t index = AscendC::GetBlockIdx(); index < tasks; index += step)
        queue(MakeFmapPackTask<Contract, SourceChannels>(index, channels, depth, spatial, channelBlocks, spatialTiles));
}

} // namespace Catlass::Conv::Kernel::Layout::DgradPlaneTransport

namespace Catlass::Conv::Kernel::Layout {
using namespace Catlass::Conv::Tile;

// The main dgrad path uses a single C0=16 pack with actual tensor geometry.
struct Conv3dDgradFmapPack {
    static bool CanImplement(const uint32_t (&geometry)[5])
    {
        const auto& [n, c, d, h, w] = geometry;
        using Detail::Conv3dDgradResources::PositiveProductFits;
        const uint32_t spatial[] = {h, w};
        if (c > UINT32_MAX - 15 || !PositiveProductFits(spatial, 2, UINT32_MAX - 1023))
            return false;
        const uint64_t blocks = (uint64_t(c) + 15) / 16;
        const uint64_t outer[] = {n, d, blocks};
        const uint64_t packed[] = {n, d, blocks, h, w, 16};
        return PositiveProductFits(outer, 3, UINT32_MAX) &&
               PositiveProductFits(packed, 6, INT64_MAX / sizeof(uint16_t));
    }
    template <class Dst, class Src>
    CATLASS_DEVICE void operator()(Dst& dst, Src& src, uint32_t n, uint32_t c, uint32_t d, uint32_t h, uint32_t w) const
    {
        DgradPlaneTransport::RunConv3dDgradFmapPackImpl<Detail::Conv3dDgradChannelPackContract<16, 1024>>(
            dst, src, c, d, h, w, n);
    }
};

/** NCDHW -> stride-expanded NDC1HWC0, inserting interior and trailing zeros. */
class Conv3dDgradPackExpandedFmapNcdhw {
public:
    static bool CanImplement(const uint32_t (&geometry)[11])
    {
        for (uint32_t value : geometry)
            if (!value)
                return false;
        const auto& [n, c, sd, sh, sw, ed, eh, ew, strideD, strideH, strideW] = geometry;
        if (c > UINT32_MAX - 15 || ew > UINT32_MAX - 255)
            return false;
        const uint32_t heightTile = ew <= 256 ? 65536 / (ew * 32) : 1;
        if (eh > UINT32_MAX - (heightTile - 1) || (uint64_t(sd) - 1) * strideD + 1 > ed ||
            (uint64_t(sh) - 1) * strideH + 1 > eh || (uint64_t(sw) - 1) * strideW + 1 > ew)
            return false;
        using Detail::Conv3dDgradResources::PositiveProductFits;
        // Multi-plane DMA is confined to the 64 KiB UB tile. A stride
        // unused by a single-plane copy does not constrain the geometry.
        const uint64_t source[] = {n, c, sd, sh, sw};
        const uint64_t packed[] = {n, (uint64_t(c) + 15) / 16, ed, eh, ew, 16};
        return PositiveProductFits(source, 5, INT64_MAX / sizeof(uint16_t)) &&
               PositiveProductFits(packed, 6, INT64_MAX / sizeof(uint16_t));
    }
    template <class TensorDst, class TensorSrc>
    CATLASS_DEVICE void operator()(
        TensorDst& dst, TensorSrc& src, uint32_t batch, uint32_t channels, uint32_t sourceDepth, uint32_t sourceHeight,
        uint32_t sourceWidth, uint32_t expandedDepth, uint32_t expandedHeight, uint32_t expandedWidth,
        uint32_t strideDepth, uint32_t strideHeight, uint32_t strideWidth) const
    {
        // Batch adjacent rows within one UB tile to amortize expansion DMA setup.
        constexpr uint32_t bufferBytes = 65536;
        const uint32_t heightTile = expandedWidth <= 256 ? bufferBytes / (expandedWidth * 32) : 1;
        const uint32_t heightTiles = CeilDiv(expandedHeight, heightTile);
        const uint32_t channelBlocks = CeilDiv(channels, 16u), widthTiles = CeilDiv(expandedWidth, 256u);
        const uint64_t tasks = uint64_t(batch) * expandedDepth * channelBlocks * heightTiles * widthTiles;
        const uint64_t step = DgradPlaneTransport::TransformTaskStep();
        if (!step)
            return;
        DgradPlaneTransport::TransformTaskQueue<TensorDst, TensorSrc, bufferBytes, uint16_t, true> queue(dst, src);
        for (uint64_t index = AscendC::GetBlockIdx(); index < tasks; index += step)
            queue(MakeExpandedFmapTask(
                index, channels, sourceDepth, sourceHeight, sourceWidth, expandedDepth, expandedHeight, expandedWidth,
                strideDepth, strideHeight, strideWidth, heightTile, heightTiles, channelBlocks, widthTiles));
    }

private:
    CATLASS_DEVICE static DgradPlaneTransport::CopyTask MakeExpandedFmapTask(
        uint64_t task, uint32_t channels, uint32_t sourceDepth, uint32_t sourceHeight, uint32_t sourceWidth,
        uint32_t expandedDepth, uint32_t expandedHeight, uint32_t expandedWidth, uint32_t strideDepth,
        uint32_t strideHeight, uint32_t strideWidth, uint32_t heightTile, uint32_t heightTiles, uint32_t channelBlocks,
        uint32_t widthTiles)
    {
        const uint32_t column = task % widthTiles * 256;
        uint64_t outer = task / widthTiles;
        const uint32_t h = outer % heightTiles * heightTile;
        outer /= heightTiles;
        const uint32_t c1 = outer % channelBlocks;
        outer /= channelBlocks;
        const uint32_t d = outer % expandedDepth, n = outer / expandedDepth;
        const uint32_t count = Min(expandedWidth - column, 256u);
        const uint32_t rowCount = Min(expandedHeight - h, heightTile);
        const uint32_t gap = (strideWidth - column % strideWidth) % strideWidth;
        const uint32_t rowGap = (strideHeight - h % strideHeight) % strideHeight;
        const bool live = d % strideDepth == 0 && d / strideDepth < sourceDepth && rowGap < rowCount &&
                          (h + rowGap) / strideHeight < sourceHeight && gap < count &&
                          (column + gap) / strideWidth < sourceWidth;
        const uint32_t columns =
            live ? Min(sourceWidth - (column + gap) / strideWidth, 1 + (count - gap - 1) / strideWidth) : 0;
        const uint32_t planes =
            live ? Min(sourceHeight - (h + rowGap) / strideHeight, 1 + (rowCount - rowGap - 1) / strideHeight) : 0;
        DgradPlaneTransport::CopyTask copy{
            live ? ((uint64_t(n) * channels + c1 * 16) * sourceDepth + d / strideDepth) * sourceHeight * sourceWidth +
                       uint64_t((h + rowGap) / strideHeight) * sourceWidth + (column + gap) / strideWidth :
                   0,
            ((((uint64_t(n) * expandedDepth + d) * channelBlocks + c1) * expandedHeight + h) * expandedWidth + column) *
                16,
            uint64_t(sourceDepth) * sourceHeight * sourceWidth,
            1,
            live ? Min(channels - c1 * 16, 16u) : 0,
            columns,
            16,
            rowCount * count * 32};
        copy.destinationColumnStride = columns > 1 ? strideWidth * 16 : 16;
        copy.destinationBegin = live ? (rowGap * expandedWidth + gap) * 16 : 0;
        copy.planes = planes;
        copy.sourcePlaneStride = sourceWidth;
        copy.destinationPlaneStride = strideHeight * expandedWidth * 16;
        return copy;
    }
};

// One filter adapter owns aligned DMA and the scalar tail fallback.
// Ordinary=false preserves the non-reversed OIDHW storage contract.
template <bool Ordinary>
class Conv3dDgradFilterPackPolicy {
public:
    static bool CanImplement(const uint32_t (&geometry)[5])
    {
        const auto& [co, ci, kd, kh, kw] = geometry;
        using Detail::Conv3dDgradResources::PositiveProductFits;
        if (co > UINT32_MAX - 15 || ci > UINT32_MAX - 15 || !PositiveProductFits(geometry + 2, 3, UINT32_MAX))
            return false;
        const uint64_t inputBlocks = (uint64_t(ci) + 15) / 16;
        const uint64_t outputBlocks = (uint64_t(co) + 15) / 16;
        const uint64_t tapDivisor[] = {kh, kw, inputBlocks};
        const uint64_t packed[] = {inputBlocks, outputBlocks, kd, kh, kw, 256};
        return PositiveProductFits(tapDivisor, 3, UINT32_MAX) &&
               PositiveProductFits(packed, 6, INT64_MAX / sizeof(uint16_t));
    }
    template <class TensorDst, class TensorSrc>
    CATLASS_DEVICE void operator()(
        TensorDst& dst, TensorSrc& src, uint32_t outputChannels, uint32_t inputChannels, uint32_t kernelD,
        uint32_t kernelH, uint32_t kernelW) const
    {
        DgradPlaneTransport::RunConv3dDgradFilterTransform<Ordinary>(
            dst, src, outputChannels, inputChannels, kernelD, kernelH, kernelW);
    }
};

// The same DMA unpack handles aligned and tail planes. The public Host
// selectors retain their bounds; the general producer accepts the full tensor.

} // namespace Catlass::Conv::Kernel::Layout
#ifndef CATLASS_CONV_KERNEL_CONV3D_DGRAD_LAYOUT_TRANSFORM_HPP
#define CATLASS_CONV_KERNEL_CONV3D_DGRAD_LAYOUT_TRANSFORM_HPP

namespace Catlass::Conv::Kernel {
// Every transform consumes two GM tensors followed by unsigned dimensions.
// The array retains the scalar parameter ABI: same order, width and alignment.
template <class TileTransform, uint32_t Dimensions>
struct Conv3dDgradTransform {
    using Transform = TileTransform;
    struct Params {
        GM_ADDR src;
        GM_ADDR dst;
        uint32_t geometry[Dimensions];
    };
    using Arguments = Params;
    static bool CanImplement(Arguments const& p)
    {
        return p.src && p.dst && Transform::CanImplement(p.geometry);
    }
    static size_t GetWorkspaceSize(Arguments const&)
    {
        return 0;
    }
    static Params ToUnderlyingArguments(Arguments const& p, uint8_t*)
    {
        return p;
    }

    template <size_t... I, class... Selection>
    CATLASS_DEVICE void Run(Params const& p, std::index_sequence<I...>, Selection... selection) const
    {
        AscendC::GlobalTensor<uint16_t> src, dst;
        src.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(p.src));
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(p.dst));
        TileTransform{}(dst, src, p.geometry[I]..., selection...);
    }
    CATLASS_DEVICE void operator()(Params const& p) const
    {
        Run(p, std::make_index_sequence<Dimensions>{});
    }
};
template <class T>
using Conv3dDgradPackFmap = Conv3dDgradTransform<T, 5>;
template <class T>
using Conv3dDgradPackFilter = Conv3dDgradTransform<T, 5>;
template <class T>
using Conv3dDgradPackExpandedFmap = Conv3dDgradTransform<T, 11>;
} // namespace Catlass::Conv::Kernel

#endif

namespace Catlass::Conv::Kernel {
template <class Element, uint32_t Rows = 1, uint32_t Reduction = 16, uint32_t Columns = 16>
struct GeneralDgrad {
    using Block = Conv::Block::GeneralDgradCube<Element, Rows, Reduction, Columns>;
    using Params = typename Block::Params;
    using ArchTag = typename Block::ArchTag;
    struct Arguments {
        GM_ADDR dy;
        GM_ADDR filter;
        GM_ADDR output;
        DgradProblem problem;
    };
    static bool CanImplement(Arguments const& args)
    {
        return args.dy && args.filter && args.output && DgradProblem::CanImplement(args.problem);
    }
    static size_t GetWorkspaceSize(Arguments const&)
    {
        return 0;
    }
    static Params ToUnderlyingArguments(Arguments const& args, uint8_t*)
    {
        const auto& p = args.problem;

        Catlass::Conv::Detail::GeneralDgrad::Geometry g{};
        g.batch = p.batch;
        g.cin = p.cin;
        g.cout = p.cout;
        g.groups = p.groups;
        for (int i = 0; i < 3; ++i) {
            const auto& a = p.axis[i];
            uint64_t divisor = a.stride, remainder = a.dilation;
            while (remainder) {
                const auto next = divisor % remainder;
                divisor = remainder;
                remainder = next;
            }
            const int64_t step = a.stride / divisor;
            int64_t oldR = step, r = a.dilation / divisor, oldT = 0, t = 1;
            while (r) {
                const auto q = oldR / r;
                const auto nextR = oldR - q * r, nextT = oldT - q * t;
                oldR = r;
                r = nextR;
                oldT = t;
                t = nextT;
            }
            const uint64_t inverse = step == 1 ? 0 : (oldT % step + step) % step;
            g.axis[i] = {a.input,    a.output, a.kernel,       a.stride, a.padding,
                         a.dilation, divisor,  uint64_t(step), inverse};
        }
        return {args.dy, args.filter, args.output, g};
    }

    CATLASS_DEVICE void operator()(Params const& p) const
    {
        if (g_coreType == AscendC::AIC) {
            auto const& g = p.geometry;
            const uint64_t spatial = g.axis[0].input * g.axis[1].input * g.axis[2].input;
            const uint64_t cig = g.cin / g.groups, channelTiles = (cig + Columns - 1) / Columns;
            const uint64_t width = g.axis[2].input, chunks = (width + Rows - 1) / Rows;
            const uint64_t rowTasks = g.axis[0].input * g.axis[1].input * chunks;
            const uint64_t tasks = g.batch * g.groups * channelTiles * rowTasks;
            typename Block::Resource resource;
            for (uint64_t task = AscendC::GetBlockIdx(); task < tasks; task += AscendC::GetBlockNum()) {
                const uint64_t rowTask = task % rowTasks;
                const uint64_t column = rowTask % chunks * Rows;
                const uint64_t pixel = rowTask / chunks * width + column;
                uint64_t q = task / rowTasks;
                const uint64_t ci = q % channelTiles * Columns;
                q /= channelTiles;
                Block{}(
                    p, resource,
                    {q / g.groups, q % g.groups, ci, pixel, uint32_t(cig - ci < Columns ? cig - ci : Columns),
                     uint32_t(width - column < Rows ? width - column : Rows)});
            }
        }
    }
};
} // namespace Catlass::Conv::Kernel

#endif // CATLASS_ARCH == 3510

#endif // CATLASS_CONV_KERNEL_BASIC_CONV3D_DGRAD_HPP
