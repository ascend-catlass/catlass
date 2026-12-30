/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_CONV_BLOCK_BLOCK_CONV_WGRAD_3D_TLA_HPP
#define CATLASS_CONV_BLOCK_BLOCK_CONV_WGRAD_3D_TLA_HPP

#include "catlass/conv/block/block_conv_wgrad_window_tla.hpp"

/// 3d weight-gradient implementation header.
///
/// It holds the 3d window geometry, the tile bundle and the `BlockConvWgradTla`
/// specialisation that publishes them.  It depends on the registry primary being
/// declared first, so it is included by `block_conv_wgrad.hpp` rather than used
/// on its own.

namespace Catlass::Conv::Block {

/// Rank-3 half of the weight-gradient block interface.
///
/// The kernel reads everything rank-specific from the block it instantiates: the
/// problem and task types, the layouts a problem implies, its output extent and
/// the tile slices of one task.  This helper carries that surface, so the 3d
/// pipeline exposes it the same way the 2d ones do; what stays instance specific
/// is the staging contract, which the 3d geometry keeps as its own `FitsProblem`.
///
/// A block derives from it, so the names its own body spells have to be re-bound
/// there: a dependent base class is not searched by unqualified lookup.
template <class ElementInput_, class ElementOutput_>
struct Wgrad3dBlockApi {
    using ElementInput = ElementInput_;
    using ElementOutput = ElementOutput_;
    using ElementAccumulator = float;
    using Problem = Conv3dWgradParams;
    using TaskCoord = Wgrad3dTaskCoord;
    using BlockParams = Wgrad3dBlockParams;

    /// dY and X live in the plain NCDHW index space the block gathers from;
    /// gradWeight is OIDHW in the accumulator dtype.  Stride, dilation, padding,
    /// the depth tap and window clamping are the block's business, never the
    /// layout's.
    using LayoutDy = decltype(tla::MakeLayoutNcdhw<ElementInput_>(0, 0, 0, 0, 0));
    using LayoutX = decltype(tla::MakeLayoutNcdhw<ElementInput_>(0, 0, 0, 0, 0));
    using LayoutDw = decltype(tla::MakeLayoutOidhw<float>(0, 0, 0, 0, 0));

    /// Elements of the published gradWeight.  The FP32 accumulator and the
    /// workspace share this extent.
    CATLASS_HOST_DEVICE
    static uint64_t OutputElements(Problem const& p)
    {
        return static_cast<uint64_t>(p.cout) * p.cin * p.kd * p.kh * p.kw;
    }

    static LayoutDy MakeLayoutDy(Problem const& p)
    {
        return tla::MakeLayoutNcdhw<ElementInput_>(p.batch, p.cout, p.dout, p.ho, p.wo);
    }

    static LayoutX MakeLayoutX(Problem const& p)
    {
        return tla::MakeLayoutNcdhw<ElementInput_>(p.batch, p.cin, p.di, p.hi, p.wi);
    }

    static LayoutDw MakeLayoutDw(Problem const& p)
    {
        return tla::MakeLayoutOidhw<float>(p.cout, p.cin, p.kd, p.kh, p.kw);
    }

    /// dY of one task: this task's m rows of the whole batch, every output
    /// position.  The block decodes its own reduction chunks from them.
    template <class TDy>
    CATLASS_DEVICE static auto MakeDyTile(TDy const& tensorDy, Problem const& p, uint32_t mBegin, uint32_t mCount)
    {
        return GetTile(
            tensorDy, tla::MakeCoord(uint32_t(0), mBegin, uint32_t(0), uint32_t(0), uint32_t(0)),
            tla::MakeShape(p.batch, mCount, p.dout, p.ho, p.wo));
    }

    /// X is addressed by absolute input coordinates inside the block's window, so
    /// the whole map is handed over.
    template <class TX>
    CATLASS_DEVICE static auto MakeXTile(TX const& tensorX, Problem const& p)
    {
        return GetTile(
            tensorX, tla::MakeCoord(uint32_t(0), uint32_t(0), uint32_t(0), uint32_t(0), uint32_t(0)),
            tla::MakeShape(p.batch, p.cin, p.di, p.hi, p.wi));
    }

    /// gradWeight crop of one task: one input depth plane of the task's channel
    /// range, carrying the H/W filter positions the task accumulates.
    template <class TDw>
    CATLASS_DEVICE static auto MakeDwTile(
        TDw const& tensorDw, Problem const& p, TaskCoord const& task, uint32_t mBegin, uint32_t mCount)
    {
        return GetTile(
            tensorDw, tla::MakeCoord(mBegin, task.channelBegin, task.depthTap, uint32_t(0), uint32_t(0)),
            tla::MakeShape(mCount, task.channelCount, 1u, p.kh, p.kw));
    }

    CATLASS_DEVICE static BlockParams MakeBlockParams(
        Problem const& p, Conv2dFilterParams const& filterParams, TaskCoord const& task, bool atomic)
    {
        return BlockParams{p, filterParams, task, atomic};
    }
};

/// 3d tile bundle: the depth chunk and the tap override are part of the tiling,
/// so the registry can select the instance from geometry data alone.
template <class DyL1Tile_, class XL1Tile_, class ChunkTile_, class L0Tile_, uint32_t TapTile_>
struct Wgrad3dTiling {
    /// Rank the bundle describes; the 3d specialisation asserts it so a 2d bundle
    /// can never select the 3d pipeline.
    static constexpr int RANK = 3;
    using DyL1Tile = DyL1Tile_;
    using XL1Tile = XL1Tile_;
    using ChunkTile = ChunkTile_;
    using L0Tile = L0Tile_;
    static constexpr uint32_t TAP_TILE = TapTile_;
};

/// 3d window geometry: NCDHW/OIDHW, one output rectangle of one (batch, dout)
/// plane per reduction chunk, one accumulator group per channel block or per
/// folded block group, and the H/W filter tap group along N.
template <
    class DispatchPolicy_, class DyL1TileShape_, class XL1TileShape_, class ChunkShape_, class L0TileShape_,
    class ElementInput_, class ElementOutput_, class TileCopy_, uint32_t TapTile_ = 0u>
struct Wgrad3dWindowGeometry : public Wgrad3dBlockApi<ElementInput_, ElementOutput_> {
    using Api = Wgrad3dBlockApi<ElementInput_, ElementOutput_>;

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

    static_assert(ChunkShape_::D == 1, "a 3d wgrad chunk covers one output depth plane");
    static constexpr uint32_t MMAD_N = Catlass::C0_NUM_PER_FRACTAL;
    static constexpr uint32_t STAGE_SLOTS = DispatchPolicy_::L1A_STAGES;
    static constexpr uint32_t BASE_M = DyL1TileShape_::M;
    static constexpr uint32_t BASE_N = L0TileShape_::N;
    /// H/W filter positions accumulated per task: one L0 N column group each.
    static constexpr uint32_t TAP_TILE = WgradTapTile<static_cast<uint32_t>(L0TileShape_::N), TapTile_>::value;
    static constexpr uint32_t ROW_CHUNK = ChunkShape_::H;
    static constexpr uint32_t COL_CHUNK = ChunkShape_::W;
    /// C0 channel blocks of X folded into one accumulator tile: every extra block
    /// saves one full pass of dY over the reduction axis, which is what the
    /// whole-window path trades L0C and L0B room for.
    static constexpr uint32_t CHANNEL_BLOCKS =
        (static_cast<uint32_t>(XL1TileShape_::N) / Catlass::C0_NUM_PER_FRACTAL) == 0 ?
            1u :
            (static_cast<uint32_t>(XL1TileShape_::N) / Catlass::C0_NUM_PER_FRACTAL);
    /// Channel blocks one MMAD covers.  `L0TileShape::N` is a multiple of the
    /// tap-tile width only in the fused instantiation, and that is the whole
    /// difference between the two forms: fused loads all channel blocks together
    /// and issues one (M x blocks * taps * 16) MMAD per K part.
    static constexpr uint32_t FUSED_BLOCKS =
        (static_cast<uint32_t>(L0TileShape_::N) > TAP_TILE * Catlass::C0_NUM_PER_FRACTAL) ?
            (static_cast<uint32_t>(L0TileShape_::N) / (TAP_TILE * Catlass::C0_NUM_PER_FRACTAL)) :
            1u;
    /// N columns consumed per MMAD (taps x their C0 lanes x channel blocks).
    static constexpr uint32_t L0B_WIDTH = TAP_TILE * Catlass::C0_NUM_PER_FRACTAL * FUSED_BLOCKS;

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

    /// Host precheck of the geometry: the declared gradOutput must be the shape
    /// this filter produces, and this instance must be able to stage the problem.
    static bool CanImplementProblem(Problem const& p)
    {
        return Wgrad3dOutputShapeMatches(p) && FitsProblem(p);
    }

    /// L1 staging contract of one task; the host calls this through
    /// CanImplement so an instance is only selected when its staging fits.
    /// The staging is double buffered (STAGE_SLOTS), so every slot must fit.
    static bool FitsProblem(Problem const& problem)
    {
        // Same fail-closed rule as the 2D block: refuse geometry the tile descriptors cannot hold.
        if (!Wgrad3dFieldsFitHardware(problem)) {
            return false;
        }
        // The H/W filter positions of one depth plane are the N extent of the
        // L0B tile, and Load3D derives them from the staged input window.
        uint64_t const hwTaps = uint64_t(problem.kh) * problem.kw;
        if (hwTaps == 0) {
            return false;
        }
        // Depth padding is supported: DecodeChunk skips an input depth plane that
        // falls outside the padded volume, and the kernel zeroes the accumulator
        // before each launch, so an empty depth tap contributes zero.
        // The walk's virtual pixel origin matches the clipped map only while a pad
        // stays within the filter extent of its own axis.
        if (problem.padTop > problem.kh || problem.padBottom > problem.kh || problem.padLeft > problem.kw ||
            problem.padRight > problem.kw) {
            return false;
        }
        // A tap group past the first starts the Load3D walk `TAP_TILE` taps into the
        // receptive window, while the descriptor's padding stays anchored at tap 0.
        // With padding the two disagree and the group would read shifted rows, so a
        // padded, multi-group filter is rejected instead of returning a wrong dW.
        // A task that folds several channel blocks has the same problem in the
        // channel direction: only the one-block, non-fused walk addresses a later
        // tap group correctly.  Unpadded filters that satisfy that shape may use
        // multiple groups.
        bool const padded = (problem.padTop | problem.padBottom | problem.padLeft | problem.padRight) != 0;
        bool const multiTapGroup = hwTaps > uint64_t(TAP_TILE);
        if (multiTapGroup && (padded || CHANNEL_BLOCKS > 1 || FUSED_BLOCKS > 1)) {
            return false;
        }
        uint64_t const dyBytes = DySlotBytes(problem);
        uint64_t const xBytes = XSlotBytes(problem);
        // A single-tap filter folds every channel block into one accumulator, so its
        // accumulator spans CHANNEL_BLOCKS lanes; a real filter keeps TAP_TILE taps
        // per channel block.
        uint64_t const accLanes =
            hwTaps == 1u ? uint64_t(CHANNEL_BLOCKS) : uint64_t(TAP_TILE) * uint64_t(CHANNEL_BLOCKS);
        uint64_t const l0cBytes = uint64_t(BASE_M) * accLanes * MMAD_N * sizeof(ElementAccumulator);
        if (l0cBytes > uint64_t(ArchTag::L0C_SIZE)) {
            return false;
        }
        return uint64_t(STAGE_SLOTS) * (dyBytes + xBytes) <= uint64_t(ArchTag::L1_SIZE);
    }

    /// Elements of one dY staging slot: the landing is pixel-major and carried to
    /// a fractal row so a K part that ends mid-fractal reads defined columns.
    static uint32_t DySlotElements(Problem const& problem)
    {
        (void)problem;
        return BASE_M * WgradAlign16(ROW_CHUNK * COL_CHUNK);
    }

    /// Elements of one X staging slot of this instance's chunk.
    static uint32_t XSlotElements(Problem const& problem)
    {
        return (HiWindow(problem) * WiWindow(problem) + MMAD_N) * MMAD_N * CHANNEL_BLOCKS;
    }

    static uint64_t DySlotBytes(Problem const& problem)
    {
        return uint64_t(DySlotElements(problem)) * sizeof(ElementInput);
    }

    static uint64_t XSlotBytes(Problem const& problem)
    {
        return uint64_t(XSlotElements(problem)) * sizeof(ElementInput);
    }

    /// One task is worth running while it has an m tile, an n tile, a real H/W
    /// filter and at least one reduction chunk.
    static bool TaskValid(
        Problem const& problem, TaskCoord const& task, uint32_t mCount, uint32_t channelCount, uint32_t hwTaps)
    {
        (void)problem;
        return mCount != 0u && hwTaps != 0u && task.tapCount != 0u && channelCount != 0u && task.kCount != 0u;
    }

    /// A batch of this rank cuts the reduction axis into (dout, row band, column
    /// band) boxes.
    static uint32_t ChunksPerBatch(Problem const& problem, uint32_t rowBands, uint32_t colBands)
    {
        return problem.dout * rowBands * colBands;
    }

    /// Depth tap of the task's filter slice.
    static uint32_t DepthTap(TaskCoord const& task)
    {
        return task.depthTap;
    }

    /// First filter position of the task inside its input depth plane, in tap
    /// units.  Every tap of the slab starts at the plane's own origin.
    static uint32_t TapStart(TaskCoord const& task, uint32_t hwTaps)
    {
        return task.tapBegin - task.depthTap * hwTaps;
    }

    /// Channel blocks the staged map holds, capped by the L0C/L0B room the
    /// instance reserved.
    static uint32_t ChannelBlocks(Problem const& problem, uint32_t channelCount)
    {
        (void)problem;
        uint32_t const blocks = (channelCount + MMAD_N - 1u) / MMAD_N;
        return blocks > CHANNEL_BLOCKS ? CHANNEL_BLOCKS : blocks;
    }

    /// Lanes one channel block owns inside the accumulator: a single C0 group for
    /// a 1x1 filter, a full tap tile otherwise.
    static uint32_t LanesPerBlock(Problem const& problem, TaskCoord const& task, uint32_t hwTaps)
    {
        (void)problem;
        return hwTaps == 1u ? MMAD_N : task.tapCount * MMAD_N;
    }

    /// A 1x1 filter makes the im2col axis identical to the channel axis, so the
    /// channel blocks of the staged map are one contiguous run; the fused
    /// instantiation folds them for every filter.
    static bool FoldBlocks(Problem const& problem, uint32_t hwTaps)
    {
        (void)problem;
        return FUSED_BLOCKS > 1u || hwTaps == 1u;
    }

    /// A chunk whose input depth plane falls outside the padded volume, or whose
    /// receptive window is entirely padding, contributes nothing.
    static bool ChunkStageable(Chunk const& chunk)
    {
        return chunk.usable;
    }

    static bool ChunkComputable(Chunk const& chunk)
    {
        return chunk.usable;
    }

    static uint32_t ChunkKParts(Chunk const& chunk, uint32_t kPartMax)
    {
        return (chunk.kPixels + kPartMax - 1u) / kPartMax;
    }

    /// Decode the reduction box `chunk`: which output depth plane and H/W band it
    /// covers, which input depth plane that reads, and the padding Load3D has to
    /// synthesise at the image border.  A box whose input depth plane falls
    /// outside the padded volume is marked unusable and contributes zero.
    static CATLASS_HOST_DEVICE Chunk DecodeChunk(
        Problem const& p, uint32_t chunk, uint32_t rowBands, uint32_t colBands, uint32_t chunksPerBatch,
        uint32_t depthTap)
    {
        Chunk c;
        c.batch = chunk / chunksPerBatch;
        uint32_t const inBatch = chunk % chunksPerBatch;
        c.od = inBatch / (rowBands * colBands);
        uint32_t const inPlane = inBatch % (rowBands * colBands);
        c.rowBegin = (inPlane / colBands) * ROW_CHUNK;
        c.rows = (c.rowBegin + ROW_CHUNK <= p.ho) ? ROW_CHUNK : (p.ho - c.rowBegin);
        c.colBegin = (inPlane % colBands) * COL_CHUNK;
        c.cols = (c.colBegin + COL_CHUNK <= p.wo) ? COL_CHUNK : (p.wo - c.colBegin);
        c.kPixels = c.rows * c.cols;
        if (c.kPixels == 0) {
            return c;
        }
        // The input depth plane this (dout, depth tap) pair reads; a plane outside
        // the padded volume contributes nothing to the reduction.
        c.i0 = int64_t(c.od) * p.strideD + int64_t(depthTap) * p.dilationD - p.padFront;
        if (c.i0 < 0 || c.i0 >= int64_t(p.di)) {
            return c;
        }
        // The staged window is the box's receptive rectangle clipped to the image;
        // the pads are the part of the rectangle outside it.
        WgradWindowClip const clip = ClipWgradWindow(
            c.rowBegin, c.rows, c.colBegin, c.cols, p.hi, p.wi, p.kh, p.kw, p.strideH, p.strideW, p.dilationH,
            p.dilationW, p.padTop, p.padLeft);
        c.validHiStart = clip.validHiStart;
        c.validWiStart = clip.validWiStart;
        c.validRows = clip.validRows;
        c.validCols = clip.validCols;
        c.pads[0] = clip.pads[0];
        c.pads[1] = clip.pads[1];
        c.pads[2] = clip.pads[2];
        c.pads[3] = clip.pads[3];
        // Without a receptive position inside the image every tap of the box is
        // padding, so the box contributes nothing and is skipped.
        c.usable = !clip.empty;
        return c;
    }

    /// Stage one decoded box into L1 slot `buf`: dY pixel-major, X as the CI1HWC0
    /// map Load3D walks.
    template <class TDy, class TX>
    CATLASS_DEVICE static void StageChunk(
        Chunk const& c, uint32_t buf, uint32_t channelBegin, uint32_t channelCount, uint32_t channelBlocks,
        Problem const& problem, AscendC::LocalTensor<ElementInput> const& l1Dy,
        AscendC::LocalTensor<ElementInput> const& l1X, uint32_t dySlotElems, uint32_t xSlotElems, TDy const& tensorDy,
        TX const& tensorX)
    {
        (void)problem;
        uint32_t const mCount = static_cast<uint32_t>(tla::get<1>(tensorDy.shape()));
        uint32_t const kRound = WgradAlign16(c.kPixels);
        auto layoutL1Dy = tla::MakeLayout<ElementInput, layout::nZ>(mCount, c.kPixels);
        auto tensorL1Dy = tla::MakeTensor(l1Dy[buf * dySlotElems], layoutL1Dy, Arch::PositionL1{});
        auto layoutSrcDy = tla::MakeLayout(
            tla::MakeShape(c.rows, mCount, c.cols),
            tla::MakeStride(tla::get<3>(tensorDy.stride()), tla::get<1>(tensorDy.stride()), int64_t(1)));
        uint64_t const dyBase =
            static_cast<uint64_t>(tensorDy.layout()(tensorDy.coord())) +
            static_cast<uint64_t>(c.batch) * static_cast<uint64_t>(tla::get<0>(tensorDy.stride())) +
            static_cast<uint64_t>(c.od) * static_cast<uint64_t>(tla::get<2>(tensorDy.stride())) +
            static_cast<uint64_t>(c.rowBegin) * static_cast<uint64_t>(tla::get<3>(tensorDy.stride())) +
            static_cast<uint64_t>(c.colBegin) * static_cast<uint64_t>(tla::get<4>(tensorDy.stride()));
        auto srcDy = tla::MakeTensor(tensorDy.data()[dyBase], layoutSrcDy, tla::MakeCoord(0, 0, 0), Arch::PositionGM{});

        auto layoutL1X = tla::MakeLayoutFmap<ElementInput>(uint32_t(1), channelBlocks, c.validRows, c.validCols);
        auto tensorL1X = tla::MakeTensor(l1X[buf * xSlotElems], layoutL1X, Arch::PositionL1{});
        auto layoutSrcX = tla::MakeLayout(
            tla::MakeShape(c.validRows, channelCount, c.validCols),
            tla::MakeStride(tla::get<3>(tensorX.stride()), tla::get<1>(tensorX.stride()), int64_t(1)));
        uint64_t const xBase =
            static_cast<uint64_t>(tensorX.layout()(tensorX.coord())) +
            static_cast<uint64_t>(c.batch) * static_cast<uint64_t>(tla::get<0>(tensorX.stride())) +
            static_cast<uint64_t>(c.i0) * static_cast<uint64_t>(tla::get<2>(tensorX.stride())) +
            static_cast<uint64_t>(channelBegin) * static_cast<uint64_t>(tla::get<1>(tensorX.stride())) +
            static_cast<uint64_t>(c.validHiStart) * static_cast<uint64_t>(tla::get<3>(tensorX.stride())) +
            static_cast<uint64_t>(c.validWiStart);
        auto srcX = tla::MakeTensor(tensorX.data()[xBase], layoutSrcX, tla::MakeCoord(0, 0, 0), Arch::PositionGM{});

        CopyGmToL1A{}(tensorL1Dy, srcDy);
        CopyGmToL1B{}(tensorL1X, srcX);
        // The cube consumes whole fractal rows, so the K tail a carried part reads
        // is defined as zero instead of whatever the slot held before.
        WgradZeroPixelTail(tensorL1Dy.data(), kRound, (mCount + MMAD_N - 1) / MMAD_N, c.kPixels);
    }

    /// Write one task's accumulators into the OIDHW slab of the gradWeight.
    template <class TDw>
    CATLASS_DEVICE static void Writeback(
        TDw const& tensorDw, AscendC::LocalTensor<float> const& l0C, WgradWindowStorePlan const& plan, bool atomic)
    {
        WgradWindowStore<TileCopy_, BASE_M, TAP_TILE, MMAD_N>(tensorDw, l0C, plan, atomic);
    }
};

template <
    class ArchTag, uint32_t L1A, uint32_t L1B, uint32_t L0A, uint32_t L0B, uint32_t L0C, bool Unit, bool HighPrecision,
    class Tiling, class ElementInput, class ElementOutput, class TileCopy, class TileMmad>
struct BlockConvWgradTla<
    ConvPingpong<ArchTag, L1A, L1B, L0A, L0B, L0C, Unit, HighPrecision>, Tiling, ElementInput, ElementOutput, TileCopy,
    TileMmad>
    : public BlockConvWgradWindowTla<
          Wgrad3dWindowGeometry<
              ConvPingpong<ArchTag, L1A, L1B, L0A, L0B, L0C, Unit, HighPrecision>, typename Tiling::DyL1Tile,
              typename Tiling::XL1Tile, typename Tiling::ChunkTile, typename Tiling::L0Tile, ElementInput,
              ElementOutput, TileCopy, Tiling::TAP_TILE>,
          ConvPingpong<ArchTag, L1A, L1B, L0A, L0B, L0C, Unit, HighPrecision>, typename Tiling::DyL1Tile,
          typename Tiling::XL1Tile, typename Tiling::L0Tile, ElementInput, ElementOutput, TileCopy, TileMmad,
          Tiling::TAP_TILE> {
    static_assert(Tiling::RANK == 3, "the 3d wgrad instance requires a 3d tiling bundle");
    using Base = BlockConvWgradWindowTla<
        Wgrad3dWindowGeometry<
            ConvPingpong<ArchTag, L1A, L1B, L0A, L0B, L0C, Unit, HighPrecision>, typename Tiling::DyL1Tile,
            typename Tiling::XL1Tile, typename Tiling::ChunkTile, typename Tiling::L0Tile, ElementInput, ElementOutput,
            TileCopy, Tiling::TAP_TILE>,
        ConvPingpong<ArchTag, L1A, L1B, L0A, L0B, L0C, Unit, HighPrecision>, typename Tiling::DyL1Tile,
        typename Tiling::XL1Tile, typename Tiling::L0Tile, ElementInput, ElementOutput, TileCopy, TileMmad,
        Tiling::TAP_TILE>;

public:
    using Base::Base;
    using Base::operator();
};

} // namespace Catlass::Conv::Block

#endif // CATLASS_CONV_BLOCK_BLOCK_CONV_WGRAD_3D_TLA_HPP
