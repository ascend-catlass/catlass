/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_CONV_BLOCK_BLOCK_CONV_WGRAD_WINDOW_TLA_HPP
#define CATLASS_CONV_BLOCK_BLOCK_CONV_WGRAD_WINDOW_TLA_HPP

#include <type_traits>

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/conv_coord.hpp"
#include "catlass/conv/block/block_swizzle.hpp"
#include "catlass/gemm/helper.hpp"
#include "catlass/conv/dispatch_policy.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

namespace Catlass::Conv::Block {

/// Round an extent up to one fractal row, the granularity every landing and
/// every descriptor pitch of the wgrad pipelines is aligned to.
CATLASS_HOST_DEVICE constexpr uint32_t WgradAlign16(uint32_t v)
{
    return (v + Catlass::C0_NUM_PER_FRACTAL - 1) / Catlass::C0_NUM_PER_FRACTAL * Catlass::C0_NUM_PER_FRACTAL;
}

/// Stage/arch constraints shared by the dense and the window wgrad blocks.
/// Keeping them here makes a change to the supported stage combination a single
/// edit instead of two copies that can silently drift apart.
template <class DispatchPolicy, class L0TileShape, class ArchTag, class Element, uint32_t BaseM, uint32_t L0BWidth>
struct WgradBlockConstraints {
    static constexpr uint32_t L1A_STAGES = DispatchPolicy::L1A_STAGES;
    static constexpr uint32_t L1B_STAGES = DispatchPolicy::L1B_STAGES;
    static constexpr uint32_t L0A_STAGES = DispatchPolicy::L0A_STAGES;
    static constexpr uint32_t L0B_STAGES = DispatchPolicy::L0B_STAGES;
    static constexpr uint32_t L0C_STAGES = DispatchPolicy::L0C_STAGES;

    static_assert(std::is_same_v<ArchTag, Arch::Ascend950>, "conv wgrad TLA block only supports Ascend950");
    static_assert(sizeof(Element) == 2, "conv wgrad supports 16-bit inputs only");
    // BASE_M is a row count.  L0A/L0C stage strides address rows directly, so
    // requiring fractal-row alignment keeps the capacity check and every stage
    // offset on the same physical M.  ELE_NUM_PER_FRACTAL counts elements in a
    // whole 16x16 fractal and is not a row-alignment unit.
    static_assert(BaseM > 0, "conv wgrad BASE_M must be positive");
    static_assert(
        BaseM % Catlass::C0_NUM_PER_FRACTAL == 0, "conv wgrad BASE_M must be a multiple of the C0 fractal width");
    static_assert(L0TileShape::K > 0, "conv wgrad L0 K must be positive");
    static_assert(
        L0TileShape::K % Catlass::C0_NUM_PER_FRACTAL == 0,
        "conv wgrad L0 K must be a multiple of the C0 fractal width");
    static_assert(!DispatchPolicy::ENABLE_UNIT_FLAG, "the wgrad pipeline orders MMAD and FIX with explicit events");
    static_assert(L1A_STAGES == L1B_STAGES, "conv wgrad stages dY and X as one L1 slot");
    static_assert(L1A_STAGES == 2, "conv wgrad mainloop requires double-buffered L1 staging");
    static_assert(L0A_STAGES == 2, "conv wgrad mainloop requires double-buffered L0A");
    static_assert(L0B_STAGES >= 1 && L0B_STAGES <= 4, "conv wgrad supports one to four L0B buffers");
    static_assert(L0C_STAGES == 1, "conv wgrad owns one accumulator plane");
    static_assert(
        static_cast<uint64_t>(L0TileShape::K) * L0BWidth * sizeof(Element) * L0B_STAGES <= ArchTag::L0B_SIZE,
        "conv wgrad L0B stages exceed the available space");
    static_assert(
        static_cast<uint64_t>(BaseM) * L0TileShape::K * sizeof(Element) * L0A_STAGES <= ArchTag::L0A_SIZE,
        "conv wgrad L0A stages exceed the available space");
};

/// Zero an L1 staging block.  The window and dense stageings both write only the
/// valid part of a fractal-aligned landing, so the tail columns of the landing
/// must be defined before any L0 load can read them.
template <class Element>
CATLASS_DEVICE void WgradZeroL1(AscendC::LocalTensor<Element> const& dst, uint32_t elementCount)
{
    AscendC::InitConstValueParams<Element> params;
    params.repeatTimes = 1;
    params.blockNum = static_cast<uint16_t>((elementCount * sizeof(Element)) >> 5);
    params.dstGap = 0;
    params.initValue = 0;
    AscendC::InitConstValue(dst, params);
    AscendC::PipeBarrier<PIPE_MTE2>();
}

/// Zero the fractal-column tail a landing holds beyond `pixels`.  A K part whose
/// extent is not a whole fractal row would otherwise read whatever the staging
/// left there, so that tail is defined as zero.
template <class Element>
CATLASS_DEVICE void WgradZeroPixelTail(
    AscendC::LocalTensor<Element> const& landing, uint32_t groupPitchPixels, uint32_t groupCount, uint32_t pixels)
{
    uint32_t const aligned = WgradAlign16(pixels);
    if (aligned == pixels) {
        return;
    }
    uint32_t const tail = (aligned - pixels) * Catlass::C0_NUM_PER_FRACTAL;
    for (uint32_t g = 0; g < groupCount; ++g) {
        WgradZeroL1(
            landing[g * groupPitchPixels * Catlass::C0_NUM_PER_FRACTAL + pixels * Catlass::C0_NUM_PER_FRACTAL], tail);
    }
}

/// Filter positions one MMAD accumulates along N.  The default derives the tap
/// tile from the L0 N extent; a non-zero override lets an instance state it, which
/// is what the 3d block exposes as its `TapTile` template argument.
template <uint32_t L0N, uint32_t Override = 0u>
struct WgradTapTile {
    static constexpr uint32_t RAW = L0N / Catlass::C0_NUM_PER_FRACTAL;
    static constexpr uint32_t value = (Override != 0u) ? Override : (RAW == 0u ? 1u : RAW);
};

/// One 2d wgrad task handed from the kernel to the block.
///
/// The reduction ranges come straight from the scheduler (which owns the
/// chunk -> batch/spatial decode), so the block never re-derives task
/// arithmetic; it only turns them into tile coordinates and descriptors.
struct Wgrad2dBlockParams {
    Conv2dWgradParams const& problem;
    Conv2dFilterParams const& filterParams;
    Wgrad2dTaskCoord task;
    bool atomic;
};

/// One 3d wgrad task handed from the kernel to the block.
struct Wgrad3dBlockParams {
    Conv3dWgradParams const& problem;
    Conv2dFilterParams const& filterParams;
    Wgrad3dTaskCoord task;
    bool atomic;
};

/// One reduction chunk of either rank's window pipeline: an output rectangle of
/// one (batch, depth plane), the receptive rectangle it reads, and the padding
/// Load3D has to synthesise at the image border.  `usable` is false when the
/// chunk's input plane lies outside the padded volume or its whole receptive
/// window is padding, so it contributes nothing to the reduction.
struct WgradWindowChunk {
    uint32_t batch{0};
    uint32_t od{0};
    uint32_t rowBegin{0};
    uint32_t rows{0};
    uint32_t colBegin{0};
    uint32_t cols{0};
    uint32_t kPixels{0};
    int64_t i0{0};
    uint32_t validHiStart{0};
    uint32_t validRows{0};
    uint32_t validWiStart{0};
    uint32_t validCols{0};
    uint8_t pads[4]{0, 0, 0, 0};
    bool usable{false};
};

/// Lane plan of one task's accumulator groups, the only state the shared fixpipe
/// store needs.  `folded` means one group spans every channel block of the task
/// (one wide accumulator); otherwise every group is one
/// channel block that owns `lanesPerBlock` lanes of an `nGroupAligned`-wide tile.
struct WgradWindowStorePlan {
    uint32_t mCount{0};
    uint32_t channelCount{0};
    uint32_t tapCount{0};
    uint32_t tapStart{0};
    uint32_t groups{0};
    uint32_t channelBlocks{0};
    uint32_t lanesPerBlock{0};
    uint32_t nGroupAligned{0};
    bool folded{false};
};

/// Fixpipe writeback of one task's accumulator groups into the OIHW/OIDHW
/// gradWeight slab.  Every group writes its own lane range of the same
/// (cout, cin) slab, and the filter positions of a task are contiguous there, so
/// the store loop is written once for both ranks.
template <class TileCopy, uint32_t BaseM, uint32_t TapTile, uint32_t MmadN, class TDw>
CATLASS_DEVICE void WgradWindowStore(
    TDw const& tensorDw, AscendC::LocalTensor<float> const& l0C, WgradWindowStorePlan const& plan, bool atomic)
{
    uint64_t const dwLaneStride = static_cast<uint64_t>(tla::get<1>(tensorDw.stride()));
    uint64_t const dwBase = static_cast<uint64_t>(tensorDw.layout()(tensorDw.coord())) + plan.tapStart;
    for (uint32_t g = 0; g < plan.groups; ++g) {
        uint32_t const blockBegin = plan.folded ? 0u : g;
        uint32_t const blocksHere = plan.folded ? plan.channelBlocks : 1u;
        uint32_t const laneWidth = plan.folded ? blocksHere * plan.lanesPerBlock : plan.nGroupAligned;
        // The accumulator spans `laneWidth` columns, but one group only OWNS
        // `blocksHere * lanesPerBlock` of them; the rest belong to the taps.
        uint32_t const groupLanes = blocksHere * plan.lanesPerBlock;
        uint32_t const laneOffset = blockBegin * plan.lanesPerBlock;
        // An L0C tile of N columns stores each 16-lane group `RoundUp(M, 16)`
        // elements apart, so a sub-tile of a folded group starts there.
        uint32_t const l0cOffset = plan.folded ?
                                       blockBegin * plan.lanesPerBlock * ((plan.mCount + MmadN - 1u) / MmadN * MmadN) :
                                       blockBegin * (BaseM * TapTile * MmadN);
        uint32_t lanes = plan.channelCount > laneOffset ? plan.channelCount - laneOffset : 0u;
        if (lanes > groupLanes) {
            lanes = groupLanes;
        }
        if (lanes == 0u) {
            continue;
        }
        auto layoutStore = tla::MakeLayout(
            tla::MakeShape(plan.mCount, lanes, plan.tapCount),
            tla::MakeStride(tla::get<0>(tensorDw.stride()), tla::get<1>(tensorDw.stride()), int64_t(1)));
        auto storeTile = tla::MakeTensor(
            tensorDw.data()[dwBase + laneOffset * dwLaneStride], layoutStore, tla::MakeCoord(0, 0, 0),
            Arch::PositionGM{});
        // The fixpipe reads the accumulator as `RoundUp(mCount, 16)` rows per C0
        // lane group, so only the row extent and the base offset of this layout
        // reach the descriptor; the published width comes from the destination
        // tile.  The accumulator does span `laneWidth` columns (a folded group
        // owns every lane of it, i.e. `groupLanes == laneWidth`), so that is the
        // honest source layout for both forms.
        auto layoutL0C = tla::MakeLayoutL0C(plan.mCount, laneWidth);
        auto tensorL0C = tla::MakeTensor(l0C[l0cOffset], layoutL0C, Arch::PositionL0C{});
        typename TileCopy::template CopyL0CToGm<decltype(storeTile)>{}(storeTile, tensorL0C, atomic);
    }
}

/// Whole-window weight-gradient block shared by the 2d and the 3d pipeline.
///
/// The geometry policy owns everything rank-specific -- the problem and task
/// types, the chunk decode, the staging and the tap/lane plan -- while the
/// pipeline itself lives here once: a task owns one (m, n) accumulator tile,
/// walks its reduction chunk range through two alternating L1 slots, feeds each
/// chunk's K parts through L0, and writes the finished accumulators back once.
///
/// The geometry is a base, so the block publishes the host interface the kernel
/// reads (problem and task types, layouts, tile slices) by inheriting it from the
/// rank's half of that interface, which the geometry itself derives from.
template <
    class Geometry_, class DispatchPolicy_, class DyL1TileShape_, class XL1TileShape_, class L0TileShape_,
    class ElementInput_, class ElementOutput_, class TileCopy_, class TileMmad_, uint32_t TapTile_>
class BlockConvWgradWindowTla : public Geometry_ {
public:
    /// Re-bound from the dependent base, which unqualified lookup does not search.
    using ElementInput = typename Geometry_::ElementInput;
    using ElementOutput = typename Geometry_::ElementOutput;
    using ElementAccumulator = typename Geometry_::ElementAccumulator;
    using Problem = typename Geometry_::Problem;
    using TaskCoord = typename Geometry_::TaskCoord;
    using BlockParams = typename Geometry_::BlockParams;
    using Chunk = typename Geometry_::Chunk;

    using ArchTag = typename DispatchPolicy_::ArchTag;
    using DispatchPolicy = DispatchPolicy_;
    using DyL1TileShape = DyL1TileShape_;
    using XL1TileShape = XL1TileShape_;
    using L0TileShape = L0TileShape_;
    using TileCopy = TileCopy_;
    using TileMmad = TileMmad_;
    using Geometry = Geometry_;
    /// The pipeline reads its copies through the bundle's forward-style surface:
    /// dY is A, X is B, and a window walk never takes the 1x1 form of L0B.
    using CopyGmToL1A = typename TileCopy::CopyGmToL1A;
    using CopyGmToL1B = typename TileCopy::CopyGmToL1B;
    using CopyL1ToL0A = typename TileCopy::CopyL1ToL0A;
    template <bool Dense>
    using CopyL1ToL0B = typename TileCopy::template CopyL1ToL0B<Dense>;
    static constexpr bool DENSE_L0B = false;

    using Constraints = WgradBlockConstraints<
        DispatchPolicy, L0TileShape, ArchTag, ElementInput, DyL1TileShape::M, Geometry::L0B_WIDTH>;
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
    /// gradWeight columns per task: `TAP_TILE` filter positions on the window path.
    static constexpr uint32_t BASE_N = L0TileShape::N;
    static constexpr uint32_t TAP_TILE = TapTile_;
    static_assert(TapTile_ == Geometry::TAP_TILE, "the window block and its geometry must agree on the tap tile");
    static constexpr uint32_t CHANNEL_BLOCKS = Geometry::CHANNEL_BLOCKS;
    /// N columns of one L0B buffer, per the instance's lane plan.
    static constexpr uint32_t L0B_WIDTH = Geometry::L0B_WIDTH;
    /// Window path reduction chunk: an output rectangle of row x col positions.
    static constexpr uint32_t ROW_CHUNK = Geometry::ROW_CHUNK;
    static constexpr uint32_t COL_CHUNK = Geometry::COL_CHUNK;
    static constexpr uint32_t L0B_BYTES_PER_BUFFER = L0TileShape::K * L0B_WIDTH * sizeof(ElementInput);
    static constexpr uint32_t L0B_BUFFERS = L0B_STAGES;
    using LayoutTagL0A = typename Gemm::helper::L0ALayoutSelector<ArchTag>::Layout;

    /// L1 staging contract of one task.  The host calls this through
    /// CanImplement so an instance is only selected when its staging fits.
    static bool FitsProblem(Problem const& problem)
    {
        return Geometry::FitsProblem(problem);
    }

    CATLASS_DEVICE
    BlockConvWgradWindowTla(Arch::Resource<ArchTag>& resource, Problem const& problem)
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
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    }

    CATLASS_DEVICE
    ~BlockConvWgradWindowTla()
    {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    }

    /// One task: stage the reduction chunks into L1, walk their K parts into L0,
    /// accumulate them into the task's L0C tile(s), and write those back once.
    template <class TDy, class TX, class TDw>
    CATLASS_DEVICE void operator()(
        TDy const& tensorDy, TX const& tensorX, TDw const& tensorDw, BlockParams const& params)
    {
        RunWindowMainloop(tensorDy, tensorX, tensorDw, params);
    }

private:
    /// Allocate the L1 and L0 staging this block owns.  The input window is the
    /// only runtime-sized buffer: its extent follows the filter geometry.
    CATLASS_DEVICE void MakeLocalTensors()
    {
        dySlotElems_ = Geometry::DySlotElements(problem_);
        xSlotElems_ = Geometry::XSlotElements(problem_);
        uint32_t const dySlotBytes = dySlotElems_ * static_cast<uint32_t>(sizeof(ElementInput));

        l1Dy_ = resource.l1Buf.template GetBufferByByte<ElementInput>(0);
        l1X_ = resource.l1Buf.template GetBufferByByte<ElementInput>(STAGE_SLOTS * dySlotBytes);

        l0A_ = resource.l0ABuf.template GetBufferByByte<ElementInput>(0);
        l0B_ = resource.l0BBuf.template GetBufferByByte<ElementInput>(0);
        l0C_ = resource.l0CBuf.template GetBufferByByte<ElementAccumulator>(0);
    }

    /// WholeWindow reduction: one task owns its (m, n) accumulator tile(s) and
    /// walks the whole chunk range of its phase.  Every chunk stages its dY rows
    /// and its receptive window and contributes its pixels to the same
    /// accumulators, so the gradWeight tile is written once at the end.  The two
    /// L1 slots alternate so the staging of a chunk overlaps the cube work of the
    /// previous one.
    template <class TDy, class TX, class TDw>
    CATLASS_DEVICE void RunWindowMainloop(
        TDy const& tensorDy, TX const& tensorX, TDw const& tensorDw, BlockParams const& params)
    {
        TileMmad tileMmad;
        TaskCoord const& task = params.task;
        Problem const& p = params.problem;

        uint32_t const mCount = static_cast<uint32_t>(tla::get<1>(tensorDy.shape()));
        uint32_t const channelCount = static_cast<uint32_t>(tla::get<1>(tensorDw.shape()));
        uint32_t const hwTaps = static_cast<uint32_t>(p.kh) * p.kw;
        uint32_t const tapCount = task.tapCount;
        if (!Geometry::TaskValid(p, task, mCount, channelCount, hwTaps)) {
            return;
        }
        uint32_t const nGroupAligned = tapCount * MMAD_N;

        // Chunk decomposition of the reduction axis: the same shape the host
        // scheduler counts, so a task's chunk range maps onto one thread only.
        uint32_t const rowBands = (p.ho + ROW_CHUNK - 1) / ROW_CHUNK;
        uint32_t const colBands = (p.wo + COL_CHUNK - 1) / COL_CHUNK;
        uint32_t const chunksPerBatch = Geometry::ChunksPerBatch(p, rowBands, colBands);
        uint32_t const depthTap = Geometry::DepthTap(task);
        uint32_t const channelBlocks = Geometry::ChannelBlocks(p, channelCount);
        uint32_t const lanesPerBlock = Geometry::LanesPerBlock(p, task, hwTaps);
        bool const folded = Geometry::FoldBlocks(p, hwTaps);
        // One accumulator per channel block, or one folded accumulator for all of
        // them; the store and the MMAD read the same plan.
        uint32_t const groups = folded ? 1u : channelBlocks;
        uint32_t const tapStart = Geometry::TapStart(task, hwTaps);
        uint32_t const kStart = tapStart * MMAD_N;
        uint32_t const kPartMax = L0TileShape::K;
        uint32_t const slotCount = task.kCount;

        bool accumulated = false;
        // The prologue consumes the fixpipe token when it stages, so only a
        // mainloop that did consume it may hand it back.
        bool fixWaited = false;
        bool staged[STAGE_SLOTS] = {};

        // Prologue: stage the first chunk so the loop body only ever prefetches.
        // Without it the first staging of every task is exposed, and the cube can
        // never run ahead of the next chunk's GM traffic.
        Chunk cur = Geometry::DecodeChunk(p, task.kBegin, rowBands, colBands, chunksPerBatch, depthTap);
        if (Geometry::ChunkStageable(cur)) {
            // The fixpipe of the previous task owns the accumulators until it is done.
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
            fixWaited = true;
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
            Geometry::template StageChunk<TDy, TX>(
                cur, 0u, task.channelBegin, channelCount, channelBlocks, p, l1Dy_, l1X_, dySlotElems_, xSlotElems_,
                tensorDy, tensorX);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
            staged[0] = true;
        }

        for (uint32_t slot = 0; slot < slotCount; ++slot) {
            uint32_t const buf = slot % STAGE_SLOTS;
            uint32_t const nextBuf = (slot + 1u) % STAGE_SLOTS;
            uint16_t const bufEvent = static_cast<uint16_t>(EVENT_ID0 + buf);
            bool const hasNext = (slot + 1u < slotCount);

            Chunk nxt;
            if (hasNext) {
                nxt = Geometry::DecodeChunk(p, task.kBegin + slot + 1u, rowBands, colBands, chunksPerBatch, depthTap);
            }
            // Prefetch the next chunk into the other slot once its consumer has
            // released it: the staging rides the MTE2 pipe while the cube below
            // consumes the chunk that is already in L1.
            if (hasNext && Geometry::ChunkStageable(nxt)) {
                if (!fixWaited) {
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                    fixWaited = true;
                }
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<uint16_t>(EVENT_ID0 + nextBuf));
                Geometry::template StageChunk<TDy, TX>(
                    nxt, nextBuf, task.channelBegin, channelCount, channelBlocks, p, l1Dy_, l1X_, dySlotElems_,
                    xSlotElems_, tensorDy, tensorX);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<uint16_t>(EVENT_ID0 + nextBuf));
                staged[nextBuf] = true;
            }

            // A chunk whose input box lies outside the padded volume contributes
            // nothing: it was never staged, so nothing is computed and the slot it
            // would have used was never taken.
            if (!Geometry::ChunkComputable(cur) || !staged[buf]) {
                cur = nxt;
                continue;
            }

            auto layoutL1Dy = tla::MakeLayout<ElementInput, layout::nZ>(mCount, cur.kPixels);
            auto tensorL1Dy = tla::MakeTensor(l1Dy_[buf * dySlotElems_], layoutL1Dy, Arch::PositionL1{});
            auto layoutL1X =
                tla::MakeLayoutFmap<ElementInput>(uint32_t(1), channelBlocks, cur.validRows, cur.validCols);
            auto tensorL1X = tla::MakeTensor(l1X_[buf * xSlotElems_], layoutL1X, Arch::PositionL1{});
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(bufEvent);

            // Accumulate this chunk's pixels in L0-sized K parts.  The dY part is
            // staged into L0A once and consumed by every group, so the reduction
            // tile pays for its dY feed only once per sweep.
            uint32_t const kParts = Geometry::ChunkKParts(cur, kPartMax);
            for (uint32_t kp = 0; kp < kParts; ++kp) {
                uint32_t const kPartStart = kp * kPartMax;
                // TLA aligns the physical fractals. Load3D and MMAD need the logical pixel count.
                uint32_t const kPart = (kp + 1 < kParts) ? kPartMax : (cur.kPixels - kPartStart);
                uint8_t const l0Buf = static_cast<uint8_t>(kp & 1u);

                auto tensorL0A = tla::MakeTensor(
                    l0A_[l0Buf * (BASE_M * kPartMax)], tla::MakeLayout<ElementInput, LayoutTagL0A>(mCount, kPart),
                    Arch::PositionL0A{});
                auto tileL1A =
                    GetTile(tensorL1Dy, tla::MakeCoord(uint32_t(0), kPartStart), tla::MakeShape(mCount, kPart));
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0Buf);
                CopyL1ToL0A{}(tensorL0A, tileL1A);

                // Every group owns its own accumulator, so a group that has not
                // contributed yet must take the initialising MMAD.  Keying this off
                // `accumulated` rather than the chunk index keeps it right when a
                // chunk is empty and its MMADs are skipped.
                bool const firstContribution = !accumulated;
                for (uint32_t g = 0; g < groups; ++g) {
                    // Without folding, group g is channel block g alone; with folding
                    // the single group spans every block of the task.
                    uint32_t const blockBegin = folded ? 0u : g;
                    uint32_t const blocksHere = folded ? channelBlocks : 1u;
                    uint32_t const laneWidth = folded ? blocksHere * lanesPerBlock : nGroupAligned;
                    // Select the channel group in L1 so Load3D's K offset only selects filter taps.
                    auto tileL1X = GetTile(
                        tensorL1X, tla::MakeCoord(0u, blockBegin, 0u, 0u, 0u),
                        tla::MakeShape(1u, blocksHere, cur.validRows, cur.validCols, MMAD_N));
                    uint8_t const bBuf = static_cast<uint8_t>((kp * groups + g) % L0B_BUFFERS);
                    uint16_t const bEvent = static_cast<uint16_t>(EVENT_ID2 + bBuf);
                    auto tensorL0B = tla::MakeTensor(
                        l0B_[bBuf * (kPartMax * L0B_WIDTH)],
                        tla::MakeLayout<ElementInput, layout::nZ>(kPart, laneWidth), Arch::PositionL0B{});
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(bEvent);
                    CopyL1ToL0B<DENSE_L0B>{}(tensorL0B, tileL1X, params.filterParams, cur.pads, kStart, kPartStart);
                    // The MTE1 -> M handshake has a single flag register, so every
                    // group shares EVENT_ID0; the issue is serialised anyway.
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                    // Fused: the group writes the whole wide accumulator.  Otherwise
                    // every block owns a BASE_M x TAP_TILE x 16 tile.
                    auto tensorL0C = tla::MakeTensor(
                        l0C_[folded ? 0u : blockBegin * (BASE_M * TAP_TILE * MMAD_N)],
                        tla::MakeLayoutL0C(mCount, laneWidth), Arch::PositionL0C{});
                    tileMmad(tensorL0C, tensorL0A, tensorL0B, mCount, laneWidth, kPart, firstContribution);
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(bEvent);
                }
                accumulated = true;
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0Buf);
            }
            // Every L0 load of this slot is queued: the slot can be restaged.
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(bufEvent);
            staged[buf] = false;
            cur = nxt;
        }

        // No pixel was accumulated, so nothing may be written: the accumulator
        // still holds the previous task's values.  Hand the fixpipe token back
        // that the prologue consumed.
        if (!accumulated) {
            if (fixWaited) {
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
            }
            return;
        }

        WgradWindowStorePlan plan;
        plan.mCount = mCount;
        plan.channelCount = channelCount;
        plan.tapCount = tapCount;
        plan.tapStart = tapStart;
        plan.groups = groups;
        plan.channelBlocks = channelBlocks;
        plan.lanesPerBlock = lanesPerBlock;
        plan.nGroupAligned = nGroupAligned;
        plan.folded = folded;

        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
        Geometry::template Writeback<TDw>(tensorDw, l0C_, plan, params.atomic);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    }

    Arch::Resource<ArchTag>& resource;
    Problem problem_;
    AscendC::LocalTensor<ElementInput> l1Dy_;
    AscendC::LocalTensor<ElementInput> l1X_;
    /// Elements per L1 staging slot (STAGE_SLOTS of each).
    uint32_t dySlotElems_{0};
    uint32_t xSlotElems_{0};
    AscendC::LocalTensor<ElementInput> l0A_;
    AscendC::LocalTensor<ElementInput> l0B_;
    AscendC::LocalTensor<ElementAccumulator> l0C_;
};

} // namespace Catlass::Conv::Block

#endif // CATLASS_CONV_BLOCK_BLOCK_CONV_WGRAD_WINDOW_TLA_HPP
