/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_CONV_BLOCK_BLOCK_CONV_WGRAD_2D_TLA_HPP
#define CATLASS_CONV_BLOCK_BLOCK_CONV_WGRAD_2D_TLA_HPP

#include "catlass/conv/block/block_conv_wgrad_window_tla.hpp"

/// 2d weight-gradient implementation header.
///
/// It holds the whole 2d half of the block family: the identity (dense 1x1) block,
/// the 2d window geometry, the tile bundle and the two `BlockConvWgradTla`
/// specialisations that publish them.  It depends on the registry primary being
/// declared first, so it is included by `block_conv_wgrad.hpp` rather than used
/// on its own.

namespace Catlass::Conv::Block {

using Wgrad2dComputeMode = Catlass::Conv::Conv2dWgradComputeMode;

/// Length of one dense 1x1 reduction run, in pixels: a whole row band when that
/// fits L1 twice, otherwise as much of the pixel axis as the two staging slots can
/// hold.  Keeping the run contiguous is what lets the dense copies use one
/// descriptor per chunk.
template <class ArchTag, class ElementInput, uint32_t BaseM, uint32_t BaseN, uint32_t RowChunk>
CATLASS_HOST_DEVICE uint32_t Wgrad2dIdentityPixels(Conv2dWgradParams const& problem)
{
    uint64_t const hw = uint64_t(problem.ho) * problem.wo;
    uint64_t const rowBand = uint64_t(RowChunk) * problem.wo;
    // One slot must hold dY [M, pixels] and X [BASE_N, pixels].
    uint64_t const budget = ArchTag::L1_SIZE / 2;
    uint64_t const perPixel = (uint64_t(BaseM) + uint64_t(BaseN)) * sizeof(ElementInput);
    uint64_t const cap = (budget / perPixel / Catlass::C0_NUM_PER_FRACTAL) * Catlass::C0_NUM_PER_FRACTAL;
    uint64_t const want = rowBand < hw ? rowBand : hw;
    uint64_t use = want <= cap ? want : cap;
    if (use < Catlass::C0_NUM_PER_FRACTAL) {
        use = Catlass::C0_NUM_PER_FRACTAL;
    }
    return static_cast<uint32_t>(use);
}

/// Rank-2 half of the weight-gradient block interface.
///
/// The kernel reads everything rank-specific from the block it instantiates: the
/// problem and task types, the layouts a problem implies, its output extent and
/// the tile slices of one task.  This helper carries that surface once, so both
/// 2d pipelines expose it identically; what stays rank-instance specific is the
/// staging contract, which each block keeps as its own `FitsProblem`.
///
/// A block derives from it, so the names its own body spells have to be re-bound
/// there: a dependent base class is not searched by unqualified lookup.
template <class ElementInput_, class ElementOutput_>
struct Wgrad2dBlockApi {
    using ElementInput = ElementInput_;
    using ElementOutput = ElementOutput_;
    using ElementAccumulator = float;
    using Problem = Conv2dWgradParams;
    using TaskCoord = Wgrad2dTaskCoord;
    using BlockParams = Wgrad2dBlockParams;

    /// dY and X live in the plain NCHW index space the block gathers from;
    /// gradWeight is OIHW in the accumulator dtype.  Stride, dilation, padding and
    /// window clamping are the block's business, never the layout's.
    using LayoutDy = decltype(tla::MakeLayoutNchw<ElementInput_>(0, 0, 0, 0));
    using LayoutX = decltype(tla::MakeLayoutNchw<ElementInput_>(0, 0, 0, 0));
    using LayoutDw = decltype(tla::MakeLayoutOihw<float>(0, 0, 0, 0));

    /// Elements of the published gradWeight.  The FP32 accumulator and the
    /// workspace share this extent.
    CATLASS_HOST_DEVICE
    static uint64_t OutputElements(Problem const& p)
    {
        return static_cast<uint64_t>(p.cout) * p.cin * p.kh * p.kw;
    }

    static LayoutDy MakeLayoutDy(Problem const& p)
    {
        return tla::MakeLayoutNchw<ElementInput_>(p.batch, p.cout, p.ho, p.wo);
    }

    static LayoutX MakeLayoutX(Problem const& p)
    {
        return tla::MakeLayoutNchw<ElementInput_>(p.batch, p.cin, p.hi, p.wi);
    }

    static LayoutDw MakeLayoutDw(Problem const& p)
    {
        return tla::MakeLayoutOihw<float>(p.cout, p.cin, p.kh, p.kw);
    }

    /// dY of one task: this task's m rows of the whole batch, every output
    /// position.  The block decodes its own reduction chunks from them.
    template <class TDy>
    CATLASS_DEVICE static auto MakeDyTile(TDy const& tensorDy, Problem const& p, uint32_t mBegin, uint32_t mCount)
    {
        return GetTile(
            tensorDy, tla::MakeCoord(uint32_t(0), mBegin, uint32_t(0), uint32_t(0)),
            tla::MakeShape(p.batch, mCount, p.ho, p.wo));
    }

    /// X is addressed by absolute input coordinates inside the block's window, so
    /// the whole map is handed over.
    template <class TX>
    CATLASS_DEVICE static auto MakeXTile(TX const& tensorX, Problem const& p)
    {
        return GetTile(
            tensorX, tla::MakeCoord(uint32_t(0), uint32_t(0), uint32_t(0), uint32_t(0)),
            tla::MakeShape(p.batch, p.cin, p.hi, p.wi));
    }

    /// gradWeight crop of one task: the task's channel range of its filter slice.
    /// The 1x1 instance is required to have a 1x1 filter, so the plain filter
    /// extent is that instance's crop as well.
    template <class TDw>
    CATLASS_DEVICE static auto MakeDwTile(
        TDw const& tensorDw, Problem const& p, TaskCoord const& task, uint32_t mBegin, uint32_t mCount)
    {
        return GetTile(
            tensorDw, tla::MakeCoord(mBegin, task.channelBegin, uint32_t(0), uint32_t(0)),
            tla::MakeShape(mCount, task.channelCount, p.kh, p.kw));
    }

    CATLASS_DEVICE static BlockParams MakeBlockParams(
        Problem const& p, Conv2dFilterParams const& filterParams, TaskCoord const& task, bool atomic)
    {
        return BlockParams{p, filterParams, task, atomic};
    }
};

template <
    class DispatchPolicy_, class DyL1TileShape_, class XL1TileShape_, class L0TileShape_, class ElementInput_,
    class ElementOutput_, class TileCopy_, class TileMmad_>
class BlockConv2dWgradIdentityTla : public Wgrad2dBlockApi<ElementInput_, ElementOutput_> {
    using Api = Wgrad2dBlockApi<ElementInput_, ElementOutput_>;

public:
    /// Re-bound from the dependent base, which unqualified lookup does not search.
    using ElementInput = typename Api::ElementInput;
    using ElementOutput = typename Api::ElementOutput;
    using ElementAccumulator = typename Api::ElementAccumulator;
    using Problem = typename Api::Problem;
    using TaskCoord = typename Api::TaskCoord;
    using BlockParams = typename Api::BlockParams;

    using ArchTag = typename DispatchPolicy_::ArchTag;
    using DispatchPolicy = DispatchPolicy_;
    using DyL1TileShape = DyL1TileShape_;
    using XL1TileShape = XL1TileShape_;
    using L0TileShape = L0TileShape_;
    using TileCopy = TileCopy_;
    using TileMmad = TileMmad_;
    /// The pipeline reads its copies through the bundle's forward-style surface:
    /// dY is A, X is B, and the dense path takes the 1x1 form of the L0B walk.
    using CopyGmToL1A = typename TileCopy::CopyGmToL1A;
    using CopyGmToL1B = typename TileCopy::CopyGmToL1B;
    using CopyL1ToL0A = typename TileCopy::CopyL1ToL0A;
    template <bool Dense>
    using CopyL1ToL0B = typename TileCopy::template CopyL1ToL0B<Dense>;
    static constexpr Wgrad2dComputeMode MODE = DispatchPolicy::COMPUTE_MODE;
    static constexpr bool DENSE_L0B = (MODE == Wgrad2dComputeMode::Identity1x1);
    static_assert(MODE == Wgrad2dComputeMode::Identity1x1, "the identity block only runs the dense 1x1 reduction");

    using Constraints =
        WgradBlockConstraints<DispatchPolicy, L0TileShape, ArchTag, ElementInput, DyL1TileShape::M, L0TileShape::N>;
    static constexpr uint32_t L1A_STAGES = Constraints::L1A_STAGES;
    static constexpr uint32_t L1B_STAGES = Constraints::L1B_STAGES;
    static constexpr uint32_t L0A_STAGES = Constraints::L0A_STAGES;
    static constexpr uint32_t L0B_STAGES = Constraints::L0B_STAGES;
    static constexpr uint32_t L0C_STAGES = Constraints::L0C_STAGES;
    static constexpr uint32_t STAGE_SLOTS = L1A_STAGES;
    static constexpr uint32_t MMAD_N = Catlass::C0_NUM_PER_FRACTAL;
    /// Reduction pixels staged per dY tile; the scheduler cuts the pixel axis
    /// into runs of this length.
    static constexpr uint32_t K_TILE = DyL1TileShape::K;
    /// gradWeight rows (cout) computed per task.
    static constexpr uint32_t BASE_M = DyL1TileShape::M;
    /// gradWeight columns per task: one C0 channel block per MMAD.
    static constexpr uint32_t BASE_N = L0TileShape::N;
    static constexpr uint32_t TAP_TILE = (L0TileShape::N / MMAD_N) == 0 ? 1 : (L0TileShape::N / MMAD_N);
    /// The dense path reads one channel block per task because its N axis is
    /// channels.
    static constexpr uint32_t CHANNEL_BLOCKS = 1u;
    /// N columns of one L0B buffer: the dense channel run.
    static constexpr uint32_t L0B_WIDTH = BASE_N;
    static constexpr uint32_t L0B_BYTES_PER_BUFFER = L0TileShape::K * L0B_WIDTH * sizeof(ElementInput);
    static constexpr uint32_t L0B_BUFFERS = L0B_STAGES;
    /// Window path reduction chunk: an output rectangle of row x col positions.
    static constexpr uint32_t ROW_CHUNK = XL1TileShape::H;
    static constexpr uint32_t COL_CHUNK = XL1TileShape::W;
    using LayoutTagL0A = typename Gemm::helper::L0ALayoutSelector<ArchTag>::Layout;

    /// Host precheck of the geometry: the declared gradOutput must be the shape
    /// this filter produces, and this instance must be able to stage the problem.
    static bool CanImplementProblem(Problem const& p)
    {
        return Wgrad2dOutputShapeMatches(p) && FitsProblem(p);
    }

    /// L1 staging contract of one task.  The host calls this through
    /// CanImplement so an instance is only selected when its staging fits.
    static bool FitsProblem(Problem const& problem)
    {
        // The LoadData3D and fixpipe fields the tiles write are narrower than the problem type, so a
        // request the hardware cannot express is refused here instead of being truncated inside a
        // descriptor.
        if (!Wgrad2dFieldsFitHardware(problem)) {
            return false;
        }
        if (problem.padTop > problem.kh || problem.padBottom > problem.kh || problem.padLeft > problem.kw ||
            problem.padRight > problem.kw) {
            return false;
        }
        if (problem.kh != 1 || problem.kw != 1 || problem.strideH != 1 || problem.strideW != 1 ||
            problem.dilationH != 1 || problem.dilationW != 1 || problem.hi != problem.ho || problem.wi != problem.wo ||
            (problem.padTop | problem.padBottom | problem.padLeft | problem.padRight) != 0) {
            return false;
        }
        // dY: [M, pixel run], x: [BASE_N, pixel run] channels by pixel, so one
        // dense walk covers the whole n tile.  The run length shrinks with the
        // problem when a row band would not fit L1 twice.
        uint64_t const kPixels = WgradAlign16(IdentityPixelsPerChunk(problem));
        uint64_t const dyBytes = uint64_t(BASE_M) * kPixels * sizeof(ElementInput);
        uint64_t const xBytes = uint64_t(BASE_N) * kPixels * sizeof(ElementInput);
        return STAGE_SLOTS * (dyBytes + xBytes) <= ArchTag::L1_SIZE;
    }

    /// Pixel run of one dense reduction chunk; the scheduler mirrors it so both
    /// sides agree on the chunk count.
    static uint32_t IdentityPixels(Problem const& problem)
    {
        return IdentityPixelsPerChunk(problem);
    }

    CATLASS_DEVICE
    BlockConv2dWgradIdentityTla(Arch::Resource<ArchTag>& resource, Problem const& problem)
        : resource(resource), problem_(problem)
    {
        MakeLocalTensors();
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
#pragma unroll
        for (uint32_t i = 0; i < L0B_BUFFERS; ++i) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<uint16_t>(EVENT_ID2 + i));
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        if constexpr (STAGE_SLOTS > 1u) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    }

    CATLASS_DEVICE
    ~BlockConv2dWgradIdentityTla()
    {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    }

    /// One task: stage the reduction chunk into L1, walk its K parts into L0,
    /// accumulate them into one L0C tile, and write that tile back once.  The
    /// mainloop below reads in exactly that order -- GM->L1 staging, L1->L0A/L0B
    /// loads, MMAD, fixpipe -- so a reader can follow one chunk top to bottom.
    template <class TDy, class TX, class TDw>
    CATLASS_DEVICE void operator()(
        TDy const& tensorDy, TX const& tensorX, TDw const& tensorDw, Wgrad2dBlockParams const& params)
    {
        RunIdentityMainloop(tensorDy, tensorX, tensorDw, params);
    }

private:
    /// Allocate the L1 and L0 staging this block owns.  The dense run is the only
    /// runtime-sized buffer: its extent follows the problem's pixel axis.
    CATLASS_DEVICE void MakeLocalTensors()
    {
        // The path alternates `STAGE_SLOTS` L1 slots so staging overlaps the cube.
        uint32_t const kPixels = IdentityPixelsPerChunk(problem_);
        pixelChunk_ = kPixels;
        dySlotElems_ = BASE_M * WgradAlign16(kPixels);
        // The dense landing is one map per channel block, so every block gets its
        // own aligned pixel run.
        xSlotElems_ = BASE_N * WgradAlign16(kPixels);
        uint32_t const dySlotBytes = dySlotElems_ * static_cast<uint32_t>(sizeof(ElementInput));

        l1Dy_ = resource.l1Buf.template GetBufferByByte<ElementInput>(0);
        l1X_ = resource.l1Buf.template GetBufferByByte<ElementInput>(STAGE_SLOTS * dySlotBytes);

        l0A_ = resource.l0ABuf.template GetBufferByByte<ElementInput>(0);
        l0B_ = resource.l0BBuf.template GetBufferByByte<ElementInput>(0);
        l0C_ = resource.l0CBuf.template GetBufferByByte<ElementAccumulator>(0);
    }

    /// Length of one dense reduction run, in pixels: a whole row band when that
    /// fits L1 twice, otherwise as much of the pixel axis as the two staging slots
    /// can hold.  Keeping the run contiguous is what lets the dense copies use one
    /// descriptor per chunk.
    static uint32_t IdentityPixelsPerChunk(Problem const& problem)
    {
        return Wgrad2dIdentityPixels<ArchTag, ElementInput, BASE_M, BASE_N, ROW_CHUNK>(problem);
    }

    /// One reduction chunk of the dense path: a run of whole output rows of a
    /// single batch.  `kPixels` is the number of reduction positions it adds.
    struct IdentityChunk {
        uint32_t batch;
        uint32_t pixelStart;
        uint32_t kPixels;
    };

    CATLASS_DEVICE IdentityChunk DecodeIdentityChunk(uint32_t chunk, uint32_t chunksPerBatch) const
    {
        IdentityChunk out;
        out.batch = chunk / chunksPerBatch;
        uint32_t const pixelStart = (chunk % chunksPerBatch) * pixelChunk_;
        uint32_t const hw = problem_.ho * problem_.wo;
        out.pixelStart = pixelStart;
        out.kPixels = (pixelStart + pixelChunk_ <= hw) ? pixelChunk_ : (hw - pixelStart);
        return out;
    }

    /// Stage one dense chunk into L1 slot `slot`: dY as nZ [m, pixel] and X as a
    /// one-row CI1HWC0 map [channel block][pixel][C0].
    template <class TDy, class TX>
    CATLASS_DEVICE void StageIdentityChunk(
        uint32_t slot, IdentityChunk const& chunk, uint32_t channelBegin, uint32_t channelCount, uint32_t nGroups,
        TDy const& tensorDy, TX const& tensorX)
    {
        uint32_t const mCount = static_cast<uint32_t>(tla::get<1>(tensorDy.shape()));
        int64_t const xChannelStride = tla::get<1>(tensorX.stride());

        auto layoutL1Dy = tla::MakeLayout<ElementInput, layout::nZ>(mCount, chunk.kPixels);
        auto tensorL1Dy = tla::MakeTensor(l1Dy_[slot * dySlotElems_], layoutL1Dy, Arch::PositionL1{});
        // A 1x1 chunk is one contiguous pixel run in dY as well (hi == ho and
        // wi == wo), so the copy keeps `kPixels` in a single burst per channel.
        auto layoutSrcDy = tla::MakeLayout(
            tla::MakeShape(uint32_t(1), mCount, chunk.kPixels),
            tla::MakeStride(int64_t(1), tla::get<1>(tensorDy.stride()), int64_t(1)));
        uint64_t const dyBase =
            static_cast<uint64_t>(tensorDy.layout()(tensorDy.coord())) +
            static_cast<uint64_t>(chunk.batch) * static_cast<uint64_t>(tla::get<0>(tensorDy.stride())) +
            static_cast<uint64_t>(chunk.pixelStart);
        auto srcDy = tla::MakeTensor(tensorDy.data()[dyBase], layoutSrcDy, tla::MakeCoord(0, 0, 0), Arch::PositionGM{});

        auto layoutL1X =
            tla::MakeLayoutFmap<ElementInput>(uint32_t(1), nGroups, uint32_t(1), WgradAlign16(chunk.kPixels));
        auto tensorL1X = tla::MakeTensor(l1X_[slot * xSlotElems_], layoutL1X, Arch::PositionL1{});
        auto layoutSrcX = tla::MakeLayout(
            tla::MakeShape(uint32_t(1), channelCount, chunk.kPixels),
            tla::MakeStride(int64_t(1), xChannelStride, int64_t(1)));
        uint64_t const xBase =
            static_cast<uint64_t>(tensorX.layout()(tensorX.coord())) +
            static_cast<uint64_t>(chunk.batch) * static_cast<uint64_t>(tla::get<0>(tensorX.stride())) +
            static_cast<uint64_t>(channelBegin) * static_cast<uint64_t>(xChannelStride) +
            static_cast<uint64_t>(chunk.pixelStart);
        auto srcX = tla::MakeTensor(tensorX.data()[xBase], layoutSrcX, tla::MakeCoord(0, 0, 0), Arch::PositionGM{});

        // The channel tail of the X landing is walked by the dense descriptor but
        // has no source, so it is defined as zero before the copy lands.
        if (nGroups * MMAD_N > channelCount) {
            WgradZeroL1(tensorL1X.data(), nGroups * WgradAlign16(chunk.kPixels) * MMAD_N);
        }
        CopyGmToL1A{}(tensorL1Dy, srcDy);
        CopyGmToL1B{}(tensorL1X, srcX);
        WgradZeroPixelTail(
            tensorL1Dy.data(), WgradAlign16(chunk.kPixels), (mCount + MMAD_N - 1) / MMAD_N, chunk.kPixels);
        WgradZeroPixelTail(tensorL1X.data(), WgradAlign16(chunk.kPixels), nGroups, chunk.kPixels);
    }

    /// Dense 1x1 reduction: the receptive window is a single pixel, so both
    /// staging forms are plain channel-by-pixel maps and the L0B walk needs no
    /// filter geometry at all.  `N` spans several C0 channel blocks of the input
    /// (the dense Load3D form carries them in one descriptor), which is what keeps
    /// dY from being re-read once per channel block.  The two L1 slots are
    /// alternated so the staging of a chunk overlaps the cube work of the last.
    template <class TDy, class TX, class TDw>
    CATLASS_DEVICE void RunIdentityMainloop(
        TDy const& tensorDy, TX const& tensorX, TDw const& tensorDw, Wgrad2dBlockParams const& params)
    {
        TileMmad tileMmad;
        Wgrad2dTaskCoord const& task = params.task;
        Problem const& p = params.problem;

        uint32_t const mCount = static_cast<uint32_t>(tla::get<1>(tensorDy.shape()));
        uint32_t const channelCount = static_cast<uint32_t>(tla::get<1>(tensorDw.shape()));
        uint32_t const nGroups = (channelCount + MMAD_N - 1) / MMAD_N;
        uint32_t const nLanes = nGroups * MMAD_N;
        if (mCount == 0 || channelCount == 0 || task.kCount == 0) {
            return;
        }

        // Reduction chunks: whole output rows of one batch.  With a 1x1 filter a
        // chunk is a contiguous pixel run in both dY and X, so the Dn staging is
        // one descriptor per chunk.
        uint32_t const chunksPerBatch = ((p.ho * p.wo) + pixelChunk_ - 1) / pixelChunk_;

        auto layoutL0C = tla::MakeLayoutL0C(mCount, nLanes);
        auto tensorL0C = tla::MakeTensor(l0C_, layoutL0C, Arch::PositionL0C{});
        uint32_t const kPartMax = L0TileShape::K;
        uint8_t const* const noPads = nullptr;

        // Prologue: stage the first chunk so the loop body only ever prefetches.
        if (task.kCount > 0) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
            StageIdentityChunk(
                0u, DecodeIdentityChunk(task.kBegin, chunksPerBatch), task.channelBegin, channelCount, nGroups,
                tensorDy, tensorX);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
        }

        bool accumulated = false;
        for (uint32_t slot = 0; slot < task.kCount; ++slot) {
            uint32_t const buf = (STAGE_SLOTS == 1u) ? 0u : (slot & 1u);
            uint16_t const bufEvent = static_cast<uint16_t>(EVENT_ID0 + buf);
            IdentityChunk const chunk = DecodeIdentityChunk(task.kBegin + slot, chunksPerBatch);
            if (chunk.kPixels == 0) {
                continue;
            }

            // Prefetch the next chunk into the other slot once its consumer has
            // released it; the cube below keeps running while it lands.
            if (slot + 1u < task.kCount) {
                uint32_t const nextBuf = (slot + 1u) & 1u;
                uint16_t const nextEvent = static_cast<uint16_t>(EVENT_ID0 + nextBuf);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(nextEvent);
                StageIdentityChunk(
                    nextBuf, DecodeIdentityChunk(task.kBegin + slot + 1u, chunksPerBatch), task.channelBegin,
                    channelCount, nGroups, tensorDy, tensorX);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(nextEvent);
            }

            auto layoutL1Dy = tla::MakeLayout<ElementInput, layout::nZ>(mCount, chunk.kPixels);
            auto tensorL1Dy = tla::MakeTensor(l1Dy_[buf * dySlotElems_], layoutL1Dy, Arch::PositionL1{});
            auto layoutL1X = tla::MakeLayoutFmap<ElementInput>(uint32_t(1), nGroups, uint32_t(1), chunk.kPixels);
            auto tensorL1X = tla::MakeTensor(l1X_[buf * xSlotElems_], layoutL1X, Arch::PositionL1{});
            // The L0B walk sees the landing's padded pixel pitch, not the chunk's
            // pixel count: Load3D derives every channel-block offset from it.
            auto tileL1X = GetTile(
                tensorL1X, tla::MakeCoord(0, 0, 0, 0, 0),
                tla::MakeShape(1u, nGroups, 1u, WgradAlign16(chunk.kPixels), MMAD_N));
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(bufEvent);

            // The cube absorbs whole fractal rows, so a part that would end
            // mid-fractal is carried to the boundary; the staging zeroes that tail.
            // Two-stage L0 pipeline: part kp loads while part kp-1 absorbs.
            uint32_t const kPartLoop = (chunk.kPixels + kPartMax - 1) / kPartMax;
            for (uint32_t kp = 0; kp < kPartLoop; ++kp) {
                uint32_t const kPartStart = kp * kPartMax;
                uint32_t const kPart = WgradAlign16((kp + 1 < kPartLoop) ? kPartMax : (chunk.kPixels - kPartStart));
                uint8_t const l0Buf = static_cast<uint8_t>(kp & 1u);

                auto layoutL0A = tla::MakeLayout<ElementInput, LayoutTagL0A>(mCount, kPart);
                auto tensorL0A = tla::MakeTensor(l0A_[l0Buf * (BASE_M * kPartMax)], layoutL0A, Arch::PositionL0A{});
                auto tileL1A =
                    GetTile(tensorL1Dy, tla::MakeCoord(uint32_t(0), kPartStart), tla::MakeShape(mCount, kPart));
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0Buf);
                CopyL1ToL0A{}(tensorL0A, tileL1A);

                auto layoutL0B = tla::MakeLayout<ElementInput, layout::nZ>(kPart, nLanes);
                auto tensorL0B = tla::MakeTensor(l0B_[l0Buf * (kPartMax * L0B_WIDTH)], layoutL0B, Arch::PositionL0B{});
                CopyL1ToL0B<DENSE_L0B>{}(tensorL0B, tileL1X, params.filterParams, noPads, 0, kPartStart);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0Buf);

                if (kp > 0) {
                    // The deferred issue is the PREVIOUS part, so it must keep
                    // that part's K extent, not this one's.
                    uint32_t const prevKp = kp - 1u;
                    uint32_t const prevK =
                        WgradAlign16((prevKp + 1u < kPartLoop) ? kPartMax : (chunk.kPixels - prevKp * kPartMax));
                    uint8_t const prev = static_cast<uint8_t>(prevKp & 1u);
                    auto prevL0A = tla::MakeTensor(
                        l0A_[prev * (BASE_M * kPartMax)], tla::MakeLayout<ElementInput, LayoutTagL0A>(mCount, prevK),
                        Arch::PositionL0A{});
                    auto prevL0B = tla::MakeTensor(
                        l0B_[prev * (kPartMax * L0B_WIDTH)], tla::MakeLayout<ElementInput, layout::nZ>(prevK, nLanes),
                        Arch::PositionL0B{});
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(prev);
                    tileMmad(tensorL0C, prevL0A, prevL0B, mCount, nLanes, prevK, (slot == 0 && prevKp == 0));
                    accumulated = true;
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(prev);
                }
            }
            {
                uint32_t const kp = kPartLoop - 1u;
                uint32_t const kPartStart = kp * kPartMax;
                uint32_t const kPart = WgradAlign16((kp + 1 < kPartLoop) ? kPartMax : (chunk.kPixels - kPartStart));
                uint8_t const l0Buf = static_cast<uint8_t>(kp & 1u);
                auto layoutL0A = tla::MakeLayout<ElementInput, LayoutTagL0A>(mCount, kPart);
                auto layoutL0B = tla::MakeLayout<ElementInput, layout::nZ>(kPart, nLanes);
                auto tensorL0A = tla::MakeTensor(l0A_[l0Buf * (BASE_M * kPartMax)], layoutL0A, Arch::PositionL0A{});
                auto tensorL0B = tla::MakeTensor(l0B_[l0Buf * (kPartMax * L0B_WIDTH)], layoutL0B, Arch::PositionL0B{});
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0Buf);
                tileMmad(tensorL0C, tensorL0A, tensorL0B, mCount, nLanes, kPart, (slot == 0 && kp == 0));
                accumulated = true;
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0Buf);
            }
            // All L0 loads of this slot are queued: the slot can be restaged.
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(bufEvent);
        }

        // No pixel was accumulated, so nothing may be written: the accumulator
        // still holds the previous task's values.  Hand the fixpipe token back
        // that the prologue consumed.
        if (!accumulated) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
            return;
        }

        // Writeback: a 1x1 filter leaves a single tap, so the gradWeight tile is
        // the plain [cout][cin] rectangle with a unit filter axis.  Expressing it
        // as the one-tap form keeps both paths on the same fixpipe mode.
        uint64_t const dwBase = static_cast<uint64_t>(tensorDw.layout()(tensorDw.coord()));
        auto layoutStore = tla::MakeLayout(
            tla::MakeShape(mCount, channelCount, 1u),
            tla::MakeStride(tla::get<0>(tensorDw.stride()), tla::get<1>(tensorDw.stride()), int64_t(1)));
        auto storeTile =
            tla::MakeTensor(tensorDw.data()[dwBase], layoutStore, tla::MakeCoord(0, 0, 0), Arch::PositionGM{});

        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
        typename TileCopy::template CopyL0CToGm<decltype(storeTile)>{}(storeTile, tensorL0C, params.atomic);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    }

    Arch::Resource<ArchTag>& resource;
    Problem problem_;
    AscendC::LocalTensor<ElementInput> l1Dy_;
    AscendC::LocalTensor<ElementInput> l1X_;
    /// Elements per L1 slot (the dense path owns two of each).
    uint32_t dySlotElems_{0};
    /// Pixels of one dense reduction run.
    uint32_t pixelChunk_{0};
    uint32_t xSlotElems_{0};
    AscendC::LocalTensor<ElementInput> l0A_;
    AscendC::LocalTensor<ElementInput> l0B_;
    AscendC::LocalTensor<ElementAccumulator> l0C_;
};

/// 2d window geometry: NCHW/OIHW, one output rectangle per reduction chunk, one
/// accumulator per C0 channel block, and a filter tap group along N.
template <
    class DispatchPolicy_, class DyL1TileShape_, class XL1TileShape_, class L0TileShape_, class ElementInput_,
    class ElementOutput_, class TileCopy_>
struct Wgrad2dWindowGeometry : public Wgrad2dBlockApi<ElementInput_, ElementOutput_> {
    using Api = Wgrad2dBlockApi<ElementInput_, ElementOutput_>;

public:
    /// Re-bound from the dependent base, which unqualified lookup does not search.
    using ElementInput = typename Api::ElementInput;
    using ElementOutput = typename Api::ElementOutput;
    using ElementAccumulator = typename Api::ElementAccumulator;
    using Problem = typename Api::Problem;
    using TaskCoord = typename Api::TaskCoord;
    using BlockParams = typename Api::BlockParams;

    using ArchTag = typename DispatchPolicy_::ArchTag;
    using Chunk = WgradWindowChunk;
    using CopyGmToL1A = typename TileCopy_::CopyGmToL1A;
    using CopyGmToL1B = typename TileCopy_::CopyGmToL1B;

    static constexpr uint32_t MMAD_N = Catlass::C0_NUM_PER_FRACTAL;
    static constexpr uint32_t STAGE_SLOTS = DispatchPolicy_::L1A_STAGES;
    static constexpr uint32_t BASE_M = DyL1TileShape_::M;
    static constexpr uint32_t BASE_N = L0TileShape_::N;
    static constexpr uint32_t TAP_TILE = WgradTapTile<static_cast<uint32_t>(L0TileShape_::N)>::value;
    /// Input channel blocks (C0 each) of X that one task stages in a single map.
    static constexpr uint32_t CHANNEL_BLOCKS = static_cast<uint32_t>(XL1TileShape_::N) / Catlass::C0_NUM_PER_FRACTAL;
    /// N columns of one L0B buffer: the tap tile times its C0 lanes.
    static constexpr uint32_t L0B_WIDTH = TAP_TILE * Catlass::C0_NUM_PER_FRACTAL;
    /// Window path reduction chunk: an output rectangle of row x col positions.
    static constexpr uint32_t ROW_CHUNK = XL1TileShape_::H;
    static constexpr uint32_t COL_CHUNK = XL1TileShape_::W;

    /// Host precheck of the geometry: the declared gradOutput must be the shape
    /// this filter produces, and this instance must be able to stage the problem.
    static bool CanImplementProblem(Problem const& p)
    {
        return Wgrad2dOutputShapeMatches(p) && FitsProblem(p);
    }

    /// L1 staging contract of one task.  The host calls this through
    /// CanImplement so an instance is only selected when its staging fits.
    static bool FitsProblem(Problem const& problem)
    {
        // The LoadData3D and fixpipe fields the tiles write are narrower than the problem type, so a
        // request the hardware cannot express is refused here instead of being truncated inside a
        // descriptor.
        if (!Wgrad2dFieldsFitHardware(problem)) {
            return false;
        }
        if (problem.padTop > problem.kh || problem.padBottom > problem.kh || problem.padLeft > problem.kw ||
            problem.padRight > problem.kw) {
            return false;
        }
        // A tap group past the first starts the Load3D walk `TAP_TILE` taps into
        // the receptive window while the descriptor's padding stays anchored at
        // tap 0; with padding the two disagree, so reject such a filter rather
        // than returning a shifted gradWeight.
        uint64_t const hwTaps = uint64_t(problem.kh) * problem.kw;
        bool const padded = (problem.padTop | problem.padBottom | problem.padLeft | problem.padRight) != 0;
        if (hwTaps > uint64_t(TAP_TILE) && padded) {
            return false;
        }
        // Both the check and the allocation read the same byte model, so a shape
        // that the device cannot stage is refused here instead of overrunning L1
        // at run time.
        return STAGE_SLOTS * (DySlotBytes(problem) + XSlotBytes(problem)) <= ArchTag::L1_SIZE &&
               L0CBytes(problem) <= ArchTag::L0C_SIZE;
    }

    /// Receptive window height of one chunk (output rows expanded by the filter).
    static uint32_t HiWindow(Problem const& problem)
    {
        return static_cast<uint32_t>(
            uint64_t(ROW_CHUNK - 1) * problem.strideH + uint64_t(problem.kh - 1) * problem.dilationH + 1);
    }

    /// Receptive window width of one chunk.
    static uint32_t WiWindow(Problem const& problem)
    {
        return static_cast<uint32_t>(
            uint64_t(COL_CHUNK - 1) * problem.strideW + uint64_t(problem.kw - 1) * problem.dilationW + 1);
    }

    /// Elements of one dY staging slot: the landing is pixel-major and carried to
    /// a fractal row so a K part that ends mid-fractal reads defined columns.
    static uint32_t DySlotElements(Problem const& problem)
    {
        (void)problem;
        return BASE_M * WgradAlign16(ROW_CHUNK * COL_CHUNK);
    }

    /// Elements of one X staging slot: the receptive rectangle of the chunk at
    /// every channel block, each block rounded up to a fractal row, plus one
    /// fractal row of tail that a non-aligned K part may read.
    static uint32_t XSlotElements(Problem const& problem)
    {
        uint64_t const pixels = uint64_t(HiWindow(problem)) * WiWindow(problem);
        return static_cast<uint32_t>(
            uint64_t(MMAD_N) * CHANNEL_BLOCKS * WgradAlign16(static_cast<uint32_t>(pixels)) +
            uint64_t(MMAD_N) * MMAD_N);
    }

    static uint64_t DySlotBytes(Problem const& problem)
    {
        return uint64_t(DySlotElements(problem)) * sizeof(ElementInput);
    }

    static uint64_t XSlotBytes(Problem const& problem)
    {
        return uint64_t(XSlotElements(problem)) * sizeof(ElementInput);
    }

    static uint64_t L0CBytes(Problem const& problem)
    {
        (void)problem;
        return uint64_t(BASE_M) * TAP_TILE * MMAD_N * CHANNEL_BLOCKS * sizeof(ElementAccumulator);
    }

    /// One task is worth running while it has an m tile, an n tile and at least
    /// one reduction chunk.
    static bool TaskValid(
        Problem const& problem, TaskCoord const& task, uint32_t mCount, uint32_t channelCount, uint32_t hwTaps)
    {
        (void)problem;
        (void)hwTaps;
        return mCount != 0u && task.tapCount != 0u && channelCount != 0u && task.kCount != 0u;
    }

    /// This rank cuts the reduction axis into (row band, column band) rectangles
    /// of one batch, so there is no depth axis to cross.
    static uint32_t ChunksPerBatch(Problem const& problem, uint32_t rowBands, uint32_t colBands)
    {
        (void)problem;
        return rowBands * colBands;
    }

    /// This rank has no depth tap: every chunk reads one image plane.
    static uint32_t DepthTap(TaskCoord const& task)
    {
        (void)task;
        return 0u;
    }

    /// First filter position of the task, in tap units.
    static uint32_t TapStart(TaskCoord const& task, uint32_t hwTaps)
    {
        (void)hwTaps;
        return task.tapBegin;
    }

    /// C0 channel blocks of X the task stages map-wise.
    static uint32_t ChannelBlocks(Problem const& problem, uint32_t channelCount)
    {
        (void)problem;
        return (channelCount + MMAD_N - 1u) / MMAD_N;
    }

    /// One accumulator per channel block, each owning one C0 lane group of an
    /// nGroupAligned-wide L0C tile.
    static uint32_t LanesPerBlock(Problem const& problem, TaskCoord const& task, uint32_t hwTaps)
    {
        (void)problem;
        (void)task;
        (void)hwTaps;
        return MMAD_N;
    }

    /// A 2d task never folds the channel blocks of a tap group into one walk.
    static bool FoldBlocks(Problem const& problem, uint32_t hwTaps)
    {
        (void)problem;
        (void)hwTaps;
        return false;
    }

    /// Every decoded 2d chunk has an output rectangle, so it is always staged;
    /// an all-padding chunk stages a zeroed X map instead of reading GM.
    static bool ChunkStageable(Chunk const& chunk)
    {
        return chunk.kPixels != 0u;
    }

    static bool ChunkComputable(Chunk const& chunk)
    {
        return chunk.kPixels != 0u;
    }

    /// A chunk whose whole receptive window falls into the padding has nothing to
    /// contribute, so its staged (all-zero) map is not walked.
    static uint32_t ChunkKParts(Chunk const& chunk, uint32_t kPartMax)
    {
        return chunk.usable ? (chunk.kPixels + kPartMax - 1u) / kPartMax : 0u;
    }

    /// Decode the reduction chunk `chunk` into its batch and output rectangle; the
    /// device mainloop uses the decoded window to stage dY and X.
    static CATLASS_HOST_DEVICE Chunk DecodeChunk(
        Problem const& p, uint32_t chunk, uint32_t rowBands, uint32_t colBands, uint32_t chunksPerBatch,
        uint32_t depthTap)
    {
        (void)rowBands;
        (void)depthTap;
        Chunk out;
        out.batch = chunk / chunksPerBatch;
        uint32_t const inBatch = chunk % chunksPerBatch;
        out.rowBegin = (inBatch / colBands) * ROW_CHUNK;
        out.rows = (out.rowBegin + ROW_CHUNK <= p.ho) ? ROW_CHUNK : (p.ho - out.rowBegin);
        out.colBegin = (inBatch % colBands) * COL_CHUNK;
        out.cols = (out.colBegin + COL_CHUNK <= p.wo) ? COL_CHUNK : (p.wo - out.colBegin);
        out.kPixels = out.rows * out.cols;

        // The staged window is the chunk's receptive rectangle clipped to the
        // image; the pads are the part of the rectangle outside it.
        WgradWindowClip const clip = ClipWgradWindow(
            out.rowBegin, out.rows, out.colBegin, out.cols, p.hi, p.wi, p.kh, p.kw, p.strideH, p.strideW, p.dilationH,
            p.dilationW, p.padTop, p.padLeft);
        out.validHiStart = clip.validHiStart;
        out.validWiStart = clip.validWiStart;
        out.validRows = clip.validRows;
        out.validCols = clip.validCols;
        out.pads[0] = clip.pads[0];
        out.pads[1] = clip.pads[1];
        out.pads[2] = clip.pads[2];
        out.pads[3] = clip.pads[3];
        out.usable = !clip.empty;
        return out;
    }

    /// Stage one decoded chunk into L1 slot `buf`: dY as an nZ [m, pixel] landing
    /// and X as the CI1HWC0 map Load3D walks.  A chunk whose receptive window is
    /// entirely padding has no X source, so its whole map is zeroed instead.
    template <class TDy, class TX>
    CATLASS_DEVICE static void StageChunk(
        Chunk const& chunk, uint32_t buf, uint32_t channelBegin, uint32_t channelCount, uint32_t channelBlocks,
        Problem const& problem, AscendC::LocalTensor<ElementInput> const& l1Dy,
        AscendC::LocalTensor<ElementInput> const& l1X, uint32_t dySlotElems, uint32_t xSlotElems, TDy const& tensorDy,
        TX const& tensorX)
    {
        uint32_t const mCount = static_cast<uint32_t>(tla::get<1>(tensorDy.shape()));

        auto layoutL1Dy = tla::MakeLayout<ElementInput, layout::nZ>(mCount, chunk.kPixels);
        auto tensorL1Dy = tla::MakeTensor(l1Dy[buf * dySlotElems], layoutL1Dy, Arch::PositionL1{});
        // When the chunk spans whole output rows its pixels are one contiguous run
        // in dY, so the copy is issued as a single matrix with longer bursts.
        bool const dyRowsContiguous = tla::get<2>(tensorDy.stride()) == int64_t(chunk.cols);
        auto layoutSrcDy = tla::MakeLayout(
            tla::MakeShape(dyRowsContiguous ? 1u : chunk.rows, mCount, dyRowsContiguous ? chunk.kPixels : chunk.cols),
            tla::MakeStride(tla::get<2>(tensorDy.stride()), tla::get<1>(tensorDy.stride()), int64_t(1)));
        uint64_t const dyBase =
            static_cast<uint64_t>(tensorDy.layout()(tensorDy.coord())) +
            static_cast<uint64_t>(chunk.batch) * static_cast<uint64_t>(tla::get<0>(tensorDy.stride())) +
            static_cast<uint64_t>(chunk.rowBegin) * static_cast<uint64_t>(tla::get<2>(tensorDy.stride())) +
            static_cast<uint64_t>(chunk.colBegin) * static_cast<uint64_t>(tla::get<3>(tensorDy.stride()));
        auto srcDy = tla::MakeTensor(tensorDy.data()[dyBase], layoutSrcDy, tla::MakeCoord(0, 0, 0), Arch::PositionGM{});
        CopyGmToL1A{}(tensorL1Dy, srcDy);
        WgradZeroPixelTail(
            tensorL1Dy.data(), WgradAlign16(chunk.kPixels), (mCount + MMAD_N - 1) / MMAD_N, chunk.kPixels);

        auto layoutL1X =
            tla::MakeLayoutFmap<ElementInput>(uint32_t(1), channelBlocks, chunk.validRows, chunk.validCols);
        auto tensorL1X = tla::MakeTensor(l1X[buf * xSlotElems], layoutL1X, Arch::PositionL1{});
        if (!chunk.usable) {
            // Every output position of this chunk reads padding only, so the map
            // the descriptor walks must be all zeros.  The walk spans the whole
            // receptive rectangle of the chunk, not just its output pixels, so the
            // zeroed region is the map the allocation reserved: too small a zero
            // leaves the previous chunk's window visible at the taps that reach
            // outside the output.
            uint32_t const mapRows = HiWindow(problem);
            uint32_t const mapCols = WiWindow(problem);
            auto layoutEmpty = tla::MakeLayoutFmap<ElementInput>(uint32_t(1), channelBlocks, mapRows, mapCols);
            auto tensorEmpty = tla::MakeTensor(l1X[buf * xSlotElems], layoutEmpty, Arch::PositionL1{});
            WgradZeroL1(tensorEmpty.data(), MMAD_N * channelBlocks * WgradAlign16(mapRows * mapCols));
            return;
        }
        auto layoutSrcX = tla::MakeLayout(
            tla::MakeShape(chunk.validRows, channelCount, chunk.validCols),
            tla::MakeStride(tla::get<2>(tensorX.stride()), tla::get<1>(tensorX.stride()), int64_t(1)));
        uint64_t const xBase =
            static_cast<uint64_t>(tensorX.layout()(tensorX.coord())) +
            static_cast<uint64_t>(chunk.batch) * static_cast<uint64_t>(tla::get<0>(tensorX.stride())) +
            static_cast<uint64_t>(channelBegin) * static_cast<uint64_t>(tla::get<1>(tensorX.stride())) +
            static_cast<uint64_t>(chunk.validHiStart) * static_cast<uint64_t>(tla::get<2>(tensorX.stride())) +
            static_cast<uint64_t>(chunk.validWiStart);
        auto srcX = tla::MakeTensor(tensorX.data()[xBase], layoutSrcX, tla::MakeCoord(0, 0, 0), Arch::PositionGM{});

        CopyGmToL1B{}(tensorL1X, srcX);
    }

    /// Write one task's accumulators into the OIHW slab of the gradWeight.
    template <class TDw>
    CATLASS_DEVICE static void Writeback(
        TDw const& tensorDw, AscendC::LocalTensor<float> const& l0C, WgradWindowStorePlan const& plan, bool atomic)
    {
        WgradWindowStore<TileCopy_, BASE_M, TAP_TILE, MMAD_N>(tensorDw, l0C, plan, atomic);
    }
};

/// 2d tile bundle: the three tile shapes the caller already passes.  The dispatch
/// policy selects Identity1x1 vs WholeWindow, so the registry can pick the
/// instance from the policy alone.
template <class DyL1Tile_, class XL1Tile_, class L0Tile_>
struct Wgrad2dTiling {
    /// Rank the bundle describes; the 2d specialisations assert it so a 3d bundle
    /// can never select a 2d pipeline.
    static constexpr int RANK = 2;
    using DyL1Tile = DyL1Tile_;
    using XL1Tile = XL1Tile_;
    using L0Tile = L0Tile_;
    static constexpr uint32_t TAP_TILE = WgradTapTile<static_cast<uint32_t>(L0Tile::N)>::value;
};

template <
    class ArchTag, uint32_t L1A, uint32_t L1B, uint32_t L0A, uint32_t L0B, uint32_t L0C, bool Unit, bool HighPrecision,
    class Tiling, class ElementInput, class ElementOutput, class TileCopy, class TileMmad>
struct BlockConvWgradTla<
    Conv2dWgradPingpong<ArchTag, Conv2dWgradComputeMode::Identity1x1, L1A, L1B, L0A, L0B, L0C, Unit, HighPrecision>,
    Tiling, ElementInput, ElementOutput, TileCopy, TileMmad>
    : public BlockConv2dWgradIdentityTla<
          Conv2dWgradPingpong<
              ArchTag, Conv2dWgradComputeMode::Identity1x1, L1A, L1B, L0A, L0B, L0C, Unit, HighPrecision>,
          typename Tiling::DyL1Tile, typename Tiling::XL1Tile, typename Tiling::L0Tile, ElementInput, ElementOutput,
          TileCopy, TileMmad> {
    static_assert(Tiling::RANK == 2, "the 2d wgrad identity instance requires a 2d tiling bundle");
    using Base = BlockConv2dWgradIdentityTla<
        Conv2dWgradPingpong<ArchTag, Conv2dWgradComputeMode::Identity1x1, L1A, L1B, L0A, L0B, L0C, Unit, HighPrecision>,
        typename Tiling::DyL1Tile, typename Tiling::XL1Tile, typename Tiling::L0Tile, ElementInput, ElementOutput,
        TileCopy, TileMmad>;

public:
    static constexpr Wgrad2dComputeMode MODE = Wgrad2dComputeMode::Identity1x1;
    using Base::Base;
    using Base::operator();
};

template <
    class ArchTag, uint32_t L1A, uint32_t L1B, uint32_t L0A, uint32_t L0B, uint32_t L0C, bool Unit, bool HighPrecision,
    class Tiling, class ElementInput, class ElementOutput, class TileCopy, class TileMmad>
struct BlockConvWgradTla<
    Conv2dWgradPingpong<ArchTag, Conv2dWgradComputeMode::WholeWindow, L1A, L1B, L0A, L0B, L0C, Unit, HighPrecision>,
    Tiling, ElementInput, ElementOutput, TileCopy, TileMmad>
    : public BlockConvWgradWindowTla<
          Wgrad2dWindowGeometry<
              Conv2dWgradPingpong<
                  ArchTag, Conv2dWgradComputeMode::WholeWindow, L1A, L1B, L0A, L0B, L0C, Unit, HighPrecision>,
              typename Tiling::DyL1Tile, typename Tiling::XL1Tile, typename Tiling::L0Tile, ElementInput, ElementOutput,
              TileCopy>,
          Conv2dWgradPingpong<
              ArchTag, Conv2dWgradComputeMode::WholeWindow, L1A, L1B, L0A, L0B, L0C, Unit, HighPrecision>,
          typename Tiling::DyL1Tile, typename Tiling::XL1Tile, typename Tiling::L0Tile, ElementInput, ElementOutput,
          TileCopy, TileMmad, Tiling::TAP_TILE> {
    static_assert(Tiling::RANK == 2, "the 2d wgrad window instance requires a 2d tiling bundle");
    using Base = BlockConvWgradWindowTla<
        Wgrad2dWindowGeometry<
            Conv2dWgradPingpong<
                ArchTag, Conv2dWgradComputeMode::WholeWindow, L1A, L1B, L0A, L0B, L0C, Unit, HighPrecision>,
            typename Tiling::DyL1Tile, typename Tiling::XL1Tile, typename Tiling::L0Tile, ElementInput, ElementOutput,
            TileCopy>,
        Conv2dWgradPingpong<ArchTag, Conv2dWgradComputeMode::WholeWindow, L1A, L1B, L0A, L0B, L0C, Unit, HighPrecision>,
        typename Tiling::DyL1Tile, typename Tiling::XL1Tile, typename Tiling::L0Tile, ElementInput, ElementOutput,
        TileCopy, TileMmad, Tiling::TAP_TILE>;

public:
    static constexpr Wgrad2dComputeMode MODE = Wgrad2dComputeMode::WholeWindow;
    using Base::Base;
    using Base::operator();
};

} // namespace Catlass::Conv::Block

#endif // CATLASS_CONV_BLOCK_BLOCK_CONV_WGRAD_2D_TLA_HPP
