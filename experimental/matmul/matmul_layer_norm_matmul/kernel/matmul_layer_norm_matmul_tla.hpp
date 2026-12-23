/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_EXPERIMENTAL_MATMUL_MATMUL_LAYER_NORM_MATMUL_KERNEL_TLA_HPP
#define CATLASS_EXPERIMENTAL_MATMUL_MATMUL_LAYER_NORM_MATMUL_KERNEL_TLA_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/detail/alignment.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/kernel/splitk_matmul.hpp"

#include "../block/block_layer_norm_tla.hpp"

namespace Catlass::Gemm::Kernel {

/// C1 = LayerNorm(A0 * B0) * B1, computed by one mix-kernel launch.
///
/// Three phases run inside a single kernel:
///   phase 1  C0 = A0 * B0            on AIC,  C0 lands in an internal fp32 workspace
///   phase 2  C0n = LayerNorm(C0)     on AIV,  row-parallel, fp16 result into a second workspace
///   phase 3  C1 = C0n * B1           on AIC
/// The two full-grid barriers are the only cross-core coordination the operator needs; both
/// workspaces are private to the kernel and never surface in the API.
///
/// \tparam BlockMmad1_       first Matmul block (A0 x B0 -> fp32 C0)
/// \tparam BlockLayerNorm_   Epilogue::Block::BlockLayerNormTla
/// \tparam BlockMmad2_       second Matmul block (C0n x B1 -> C1)
/// \tparam BlockScheduler1_  tile scheduler of phase 1
/// \tparam BlockScheduler2_  tile scheduler of phase 3
template <class BlockMmad1_, class BlockLayerNorm_, class BlockMmad2_, class BlockScheduler1_, class BlockScheduler2_>
class MatmulLayerNormMatmulTla {
public:
    using BlockMmad1 = BlockMmad1_;
    using BlockMmad2 = BlockMmad2_;
    using BlockLayerNorm = BlockLayerNorm_;
    using BlockScheduler1 = BlockScheduler1_;
    using BlockScheduler2 = BlockScheduler2_;

    using ArchTag = typename BlockMmad1::ArchTag;
    using L1TileShape1 = typename BlockMmad1::L1TileShape;
    using L1TileShape2 = typename BlockMmad2::L1TileShape;

    using ElementA0 = typename BlockMmad1::ElementA;
    using LayoutA0 = typename BlockMmad1::LayoutA;
    using ElementB0 = typename BlockMmad1::ElementB;
    using LayoutB0 = typename BlockMmad1::LayoutB;
    using ElementC0 = typename BlockMmad1::ElementC;   // fp16: phase 1 drains L0C as fp16
    using LayoutC0 = typename BlockMmad1::LayoutC;
    /// Everything the kernel accumulates in GM stays fp32: the split-K partial slices of C1, the
    /// phase-2 tail slots and the phase-1 tail slots of C0. Summing fp16 partials would lose two
    /// bits per add on every fold, so only the final store casts.
    using ElementAcc = float;

    using ElementB1 = typename BlockMmad2::ElementB;
    using LayoutB1 = typename BlockMmad2::LayoutB;
    using ElementC1 = typename BlockMmad2::ElementC;
    using LayoutC1 = typename BlockMmad2::LayoutC;
    using ElementC0n = typename BlockMmad2::ElementA;
    using LayoutC0n = typename BlockMmad2::LayoutA;

    using ElementGamma = typename BlockLayerNorm::ElementParam;
    using ElementBeta = typename BlockLayerNorm::ElementParam;

    static_assert(
        std::is_same_v<ArchTag, typename BlockMmad2::ArchTag>, "The two Matmul blocks must target the same arch");
    static_assert(
        std::is_same_v<typename BlockLayerNorm::ElementOut, ElementC0n> &&
            std::is_same_v<typename BlockLayerNorm::ElementIn, ElementC0>,
        "BlockLayerNorm output must be the second Matmul operand A");
    static_assert(
        tla::detail::isRowMajor<LayoutC0>::value && tla::detail::isRowMajor<LayoutC0n>::value,
        "The internal workspace must be RowMajor so that rows are contiguous for LayerNorm");

    static constexpr uint32_t L1_TILE_M1 = tla::get<0>(L1TileShape1{});
    static constexpr uint32_t L1_TILE_N1 = tla::get<1>(L1TileShape1{});
    static constexpr uint32_t L1_TILE_K1 = tla::get<2>(L1TileShape1{});
    static constexpr uint32_t L1_TILE_M2 = tla::get<0>(L1TileShape2{});
    static constexpr uint32_t L1_TILE_N2 = tla::get<1>(L1TileShape2{});
    static constexpr uint32_t L1_TILE_K2 = tla::get<2>(L1TileShape2{});

    static constexpr uint32_t ALIGN_BYTES = 512;

    struct Arguments {
        GemmCoord problemShape0;
        GemmCoord problemShape1;
        uint32_t aicCoreNum{0};
        uint8_t* ptrA0{nullptr};
        LayoutA0 layoutA0;
        uint8_t* ptrB0{nullptr};
        LayoutB0 layoutB0;
        uint8_t* ptrB1{nullptr};
        LayoutB1 layoutB1;
        uint8_t* ptrGamma{nullptr};
        uint8_t* ptrBeta{nullptr};
        uint8_t* ptrC1{nullptr};
        LayoutC1 layoutC1;
        uint8_t* ptrWorkspace{nullptr};
        float eps{1e-6f};   // fp32 whatever the workspace element type is
        /// Split the K extent of the second Matmul (= N0) over this many core groups, so a shape
        /// that only forms a few M/N tiles can still occupy every AI Core. Partials land in a
        /// kernel-private fp32 workspace and the AIV side folds them into C1. 1 = plain mapping.
        uint32_t splitkFactor2{1};
        /// Phase-2 tail split-K instead of the uniform one. Non-zero means "on" and carries the
        /// number of AI Cores, which is what sizes the per-core fp32 slots (the split factor itself
        /// is derived on device, from the block count and the core count). 0 = plain mapping.
        uint32_t tailKCoreNum{0};
        /// Phase-1 tail split-K: split the r tiles of the last (partial) wave along K over the
        /// min(coreNum, tasks) blocks that would idle in it. 1 = off, byte-identical to before.
        /// Each piece writes one fp32 L1-tile slot of the private workspace; the vector side folds
        /// the slots of a tile back into C0 between the existing grid barriers.
        uint32_t tailSplitFactor1{1};
        uint32_t tailBlocks1{0};     // r, the number of split tiles
        uint32_t tailSlotCount1{0};  // r * tailSplitFactor1, one slot per producing core
        uint32_t tailFold1{1};       // 0 = bisect arm: split, but do not fold the slots back
    };

    struct Params {
        GemmCoord problemShape0;
        GemmCoord problemShape1;
        GM_ADDR ptrA0;
        LayoutA0 layoutA0;
        GM_ADDR ptrB0;
        LayoutB0 layoutB0;
        GM_ADDR ptrB1;
        LayoutB1 layoutB1;
        GM_ADDR ptrGamma;
        GM_ADDR ptrBeta;
        GM_ADDR ptrC1;
        LayoutC1 layoutC1;
        GM_ADDR ptrC0;
        LayoutC0 layoutC0;
        GM_ADDR ptrC0n;
        LayoutC0n layoutC0n;
        typename BlockLayerNorm::Params lnParams;
        uint32_t splitkFactor2{1};
        GM_ADDR ptrC1p{nullptr};    // fp32 partial slices of C1, splitkFactor2 of them
        uint64_t c1pSliceElems{0};  // element stride of one slice, 512B aligned
        GM_ADDR ptrTailW{nullptr};  // one fp32 C1 tile slot per AI Core, phase-2 tail split-K only
        uint32_t tailKCoreNum{0};
        uint32_t tailSplitFactor1{1};
        uint32_t tailBlocks1{0};
        uint32_t tailSlotCount1{0};
        uint32_t tailFold1{1};
        GM_ADDR ptrC0t{nullptr};    // fp32 tail slots: tailSlotCount1 of L1_TILE_M1 x L1_TILE_N1
    };

    CATLASS_HOST_DEVICE
    static uint32_t AlignUp(uint32_t value, uint32_t alignment)
    {
        return RoundUp(value, alignment);
    }

    /// 64-bit variant: the workspace sizes multiply M0 * N0 * bytes, which must not wrap at 2^32.
    CATLASS_HOST_DEVICE
    static uint64_t AlignUp64(uint64_t value, uint64_t alignment)
    {
        return RoundUp(value, alignment);
    }

    static bool CanImplement(const Arguments& args)
    {
        uint32_t const m0 = args.problemShape0.m();
        uint32_t const n0 = args.problemShape0.n();
        uint32_t const k0 = args.problemShape0.k();
        uint32_t const m1 = args.problemShape1.n();
        if (m0 == 0 || n0 == 0 || k0 == 0 || m1 == 0) {
            return false;
        }
        // LayerNorm keeps two in-flight batches of a whole row, plus the gamma / beta caches, in
        // UB. UbBudget is the share of UB it may claim; the rest covers transfer descriptors.
        if (BlockLayerNorm::UbSize(n0) > BlockLayerNorm::UbBudget()) {
            return false;
        }
        // The LayerNorm row loop is vector-granular: a row whose length is not a whole number of
        // fp32 vectors (VectorLen = 64 floats) is normalised against statistics that leak in from
        // the neighbouring vectors, so the shape domain stops at the vector boundary. Measured
        // 2026-09-19: n0 = 64 / 192 / 256 are exact, n0 = 80 / 96 / 112 / 176 / 240 are not.
        if (n0 % BlockLayerNorm::VECTOR_COLS != 0) {
            return false;
        }
        // C0n is addressed as m0 x n0 and phase 3 walks shape1.m() / shape1.k(): the second shape
        // must describe the same intermediate.
        if (args.problemShape1.m() != m0 || args.problemShape1.k() != n0) {
            return false;
        }
        return true;
    }

    CATLASS_HOST_DEVICE
    static uint64_t SliceElems(uint32_t m, uint32_t n)
    {
        return AlignUp64(static_cast<uint64_t>(m) * n * sizeof(ElementAcc), ALIGN_BYTES) / sizeof(ElementAcc);
    }

    CATLASS_HOST_DEVICE
    static size_t SliceBytes(uint32_t m, uint32_t n, uint32_t splitkFactor2)
    {
        return static_cast<size_t>(SliceElems(m, n)) * sizeof(ElementAcc) * ((splitkFactor2 > 1u) ? splitkFactor2 : 0u);
    }

    /// One C1 tile slot per AI Core: what makes the tail mapping cheap -- the partial storage does
    /// not depend on the split factor or on the output size (that is the whole difference to
    /// SliceBytes, which priced out on traffic).
    CATLASS_HOST_DEVICE
    static size_t TailBytes(uint32_t coreNum)
    {
        return static_cast<size_t>(AlignUp(L1_TILE_M2 * L1_TILE_N2 * sizeof(ElementAcc), ALIGN_BYTES)) * coreNum;
    }

    static size_t GetWorkspaceSize(const Arguments& args)
    {
        size_t const m0 = args.problemShape0.m();
        size_t const n0 = args.problemShape0.n();
        size_t const c0Bytes = AlignUp64(m0 * n0 * sizeof(ElementC0), ALIGN_BYTES);
        size_t const c0nBytes = AlignUp64(m0 * n0 * sizeof(ElementC0n), ALIGN_BYTES);
        size_t const c1pBytes = SliceBytes(args.problemShape1.m(), args.problemShape1.n(), args.splitkFactor2);
        size_t const c0tBytes = static_cast<size_t>(args.tailSlotCount1) * L1_TILE_M1 * L1_TILE_N1 *
                                sizeof(ElementAcc);
        return c0Bytes + c0nBytes + c1pBytes + c0tBytes + TailBytes(args.tailKCoreNum);
    }

    static Params ToUnderlyingArguments(const Arguments& args, uint8_t* workspace)
    {
        uint8_t* const userWs = (workspace != nullptr) ? workspace : args.ptrWorkspace;
        size_t const m0 = args.problemShape0.m();
        size_t const n0 = args.problemShape0.n();
        size_t const c0Bytes = AlignUp64(m0 * n0 * sizeof(ElementC0), ALIGN_BYTES);
        size_t const c0nBytes = AlignUp64(m0 * n0 * sizeof(ElementC0n), ALIGN_BYTES);
        GM_ADDR ptrC0 = userWs;
        GM_ADDR ptrC0n = userWs + c0Bytes;

        Params params;
        params.problemShape0 = args.problemShape0;
        params.problemShape1 = args.problemShape1;
        params.ptrA0 = args.ptrA0;
        params.layoutA0 = args.layoutA0;
        params.ptrB0 = args.ptrB0;
        params.layoutB0 = args.layoutB0;
        params.ptrB1 = args.ptrB1;
        params.layoutB1 = args.layoutB1;
        params.ptrGamma = args.ptrGamma;
        params.ptrBeta = args.ptrBeta;
        params.ptrC1 = args.ptrC1;
        params.layoutC1 = args.layoutC1;
        params.ptrC0 = ptrC0;
        params.layoutC0 = tla::MakeLayout<ElementC0, layout::RowMajor>(
            static_cast<uint32_t>(m0), static_cast<uint32_t>(n0));
        params.ptrC0n = ptrC0n;
        params.layoutC0n = tla::MakeLayout<ElementC0n, layout::RowMajor>(
            static_cast<uint32_t>(m0), static_cast<uint32_t>(n0));
        params.splitkFactor2 = args.splitkFactor2;
        if (args.splitkFactor2 > 1u) {
            params.c1pSliceElems = SliceElems(args.problemShape1.m(), args.problemShape1.n());
            params.ptrC1p = userWs + c0Bytes + c0nBytes;
        }
        params.tailSplitFactor1 = args.tailSplitFactor1;
        params.tailBlocks1 = args.tailBlocks1;
        params.tailSlotCount1 = args.tailSlotCount1;
        params.tailFold1 = args.tailFold1;
        params.ptrC0t = userWs + c0Bytes + c0nBytes +
                        SliceBytes(args.problemShape1.m(), args.problemShape1.n(), args.splitkFactor2);
        params.tailKCoreNum = args.tailKCoreNum;
        if (args.tailKCoreNum > 0u) {
            params.ptrTailW = params.ptrC0t + static_cast<size_t>(args.tailSlotCount1) * L1_TILE_M1 *
                                                    L1_TILE_N1 * sizeof(ElementAcc);
        }
        params.lnParams = typename BlockLayerNorm::Params(
            ptrC0, ptrC0n, args.ptrGamma, args.ptrBeta, static_cast<uint32_t>(m0), static_cast<uint32_t>(n0),
            args.eps);
        return params;
    }

    CATLASS_DEVICE
    MatmulLayerNormMatmulTla()
    {}

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params);

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const& params)
    {
        Arch::Resource<ArchTag> resource;
        Mad1(resource, params);
        AscendC::PipeBarrier<PIPE_ALL>();

        // Barrier #1: C0 is complete for every AIV. Idle cores still take part, the pairing
        // between the AIC and the AIV side must stay identical.
        AscendC::SyncAll<false>();
        if (params.tailSplitFactor1 > 1u && params.tailFold1 > 0u) {
            // Barrier #1b: every tail slot of C0 is in GM, the vector side can fold them.
            AscendC::SyncAll<false>();
        }
        // Barrier #2: LayerNorm has written C0n back.
        AscendC::SyncAll<false>();

        if (params.tailKCoreNum > 0u) {
            Mad2Tail(resource, params);
            AscendC::PipeBarrier<PIPE_ALL>();
            // Barrier #3: every fp32 slot of the tail wave is in GM, the AIV side folds them.
            AscendC::SyncAll<false>();
        } else if (params.splitkFactor2 > 1u) {
            Mad2Splitk(resource, params);
            AscendC::PipeBarrier<PIPE_ALL>();
            // Barrier #3: all fp32 partial slices of C1 are in GM, the AIV side folds them.
            AscendC::SyncAll<false>();
        } else {
            Mad2(resource, params);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const& params)
    {
        Arch::Resource<ArchTag> resource;
        bool const foldC0 = params.tailSplitFactor1 > 1u && params.tailFold1 > 0u;
        // H1: the vector side idles from kernel start until barrier #1 (phase 1 is AIC-only), so the
        // gamma / beta fetch is issued here instead of at the front of the LayerNorm window. Only
        // when no C0 tail fold follows: that fold owns UB[0, ~UB_SIZE/2) and would clobber it.
        if (!foldC0) {
            BlockLayerNorm::PrefetchParams(params.lnParams, resource);
        }
        AscendC::SyncAll<false>();

        if (foldC0) {
            FoldC0Tail(resource, params);
            AscendC::PipeBarrier<PIPE_ALL>();
            // H1: the fold just overwrote the gamma / beta slots, so stage them again here -- after
            // its last UB access (drained by the barrier above) and before barrier #1b. MTE2 stays
            // in order, so the LayerNorm's existing MTE2 -> V flag still covers these two copies.
            BlockLayerNorm::PrefetchParams(params.lnParams, resource);
            AscendC::SyncAll<false>();  // pairs with barrier #1b on the AIC side
        }
        BlockLayerNorm blockLayerNorm;
        blockLayerNorm(params.lnParams, resource);

        AscendC::SyncAll<false>();

        if (params.tailKCoreNum > 0u) {
            AscendC::SyncAll<false>();  // pairs with barrier #3 on the AIC side
            FoldTailSlots(resource, params);
            AscendC::PipeBarrier<PIPE_ALL>();
        } else if (params.splitkFactor2 > 1u) {
            AscendC::SyncAll<false>();  // pairs with barrier #3 on the AIC side
            FoldPartialSlices(resource, params);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

private:
    CATLASS_DEVICE void Mad1(Arch::Resource<ArchTag>& resource, Params const& params)
    {
        if (params.tailSplitFactor1 > 1u) {
            Mad1Tail(resource, params);
            return;
        }
        BlockScheduler1 blockScheduler(params.problemShape0, MakeCoord(L1_TILE_M1, L1_TILE_N1));
        uint32_t const coreLoops = blockScheduler.GetCoreLoops();

        BlockMmad1 blockMmad1(resource);

        AscendC::GlobalTensor<ElementA0> gmA0;
        gmA0.SetGlobalBuffer((__gm__ ElementA0*)params.ptrA0);
        AscendC::GlobalTensor<ElementB0> gmB0;
        gmB0.SetGlobalBuffer((__gm__ ElementB0*)params.ptrB0);
        AscendC::GlobalTensor<ElementC0> gmC0;
        gmC0.SetGlobalBuffer((__gm__ ElementC0*)params.ptrC0);
        // B0 is intentionally left cacheable even when the M extent is a single tile, unlike
        // BasicMatmulTla: B is the weight matrix, which every launch of a decode-shaped call reads
        // again, and bypassing L2 for it measured 10.8% slower on the M0=128 bucket (Ascend950PR).
        if (CeilDiv(params.problemShape0.n(), L1_TILE_N1) == 1) {
            gmA0.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }

        auto tensorA0 = tla::MakeTensor(gmA0, params.layoutA0, Arch::PositionGM{});
        auto tensorB0 = tla::MakeTensor(gmB0, params.layoutB0, Arch::PositionGM{});
        auto tensorC0 = tla::MakeTensor(gmC0, params.layoutC0, Arch::PositionGM{});

        for (uint32_t loopIdx = AscendC::GetBlockIdx(); loopIdx < coreLoops; loopIdx += AscendC::GetBlockNum()) {
            GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
            GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord);

            auto tensorBlockA = GetTile(
                tensorA0, tla::MakeCoord(blockCoord.m() * L1_TILE_M1, 0),
                tla::MakeShape(actualBlockShape.m(), params.problemShape0.k()));
            auto tensorBlockB = GetTile(
                tensorB0, tla::MakeCoord(0, blockCoord.n() * L1_TILE_N1),
                tla::MakeShape(params.problemShape0.k(), actualBlockShape.n()));
            auto tensorBlockC = GetTile(
                tensorC0, tla::MakeCoord(blockCoord.m() * L1_TILE_M1, blockCoord.n() * L1_TILE_N1),
                tla::MakeShape(actualBlockShape.m(), actualBlockShape.n()));

            blockMmad1(tensorBlockA, tensorBlockB, tensorBlockC, actualBlockShape);
        }
    }

    /// Phase 1 under the tail-split mapping: normal tiles land in C0 exactly as Mad1 puts them,
    /// the r leftover tiles of the last wave are split along K and each piece is parked in the slot
    /// of the core that produced it. Tail task `blockIdx` (blockIdx < r*s) owns tile
    /// normalBlockNum + blockIdx/s, slice blockIdx%s -- which is what FoldC0Tail reads back.
    CATLASS_DEVICE void Mad1Tail(Arch::Resource<ArchTag>& resource, Params const& params)
    {
        using TailScheduler = Gemm::Block::TailSplitkGemmIdentityBlockSwizzle<3, 1>;
        TailScheduler blockScheduler(
            params.problemShape0, GemmCoord(L1_TILE_M1, L1_TILE_N1, L1_TILE_K1), AscendC::GetBlockNum());
        uint32_t const normalBlocks = blockScheduler.GetNormalBlockNum();
        uint32_t const coreLoops = blockScheduler.GetCoreLoops();
        uint32_t const tailCores = coreLoops - normalBlocks;
        uint32_t const blockIdx = AscendC::GetBlockIdx();
        uint32_t const blockDim = AscendC::GetBlockNum();

        BlockMmad1 blockMmad1(resource);

        AscendC::GlobalTensor<ElementA0> gmA0;
        gmA0.SetGlobalBuffer((__gm__ ElementA0*)params.ptrA0);
        AscendC::GlobalTensor<ElementB0> gmB0;
        gmB0.SetGlobalBuffer((__gm__ ElementB0*)params.ptrB0);
        AscendC::GlobalTensor<ElementC0> gmC0;
        gmC0.SetGlobalBuffer((__gm__ ElementC0*)params.ptrC0);
        AscendC::GlobalTensor<ElementAcc> gmC0t;
        gmC0t.SetGlobalBuffer((__gm__ ElementAcc*)params.ptrC0t);

        auto tensorA0 = tla::MakeTensor(gmA0, params.layoutA0, Arch::PositionGM{});
        auto tensorB0 = tla::MakeTensor(gmB0, params.layoutB0, Arch::PositionGM{});
        auto tensorC0 = tla::MakeTensor(gmC0, params.layoutC0, Arch::PositionGM{});

        for (uint32_t loopIdx = blockIdx; loopIdx < normalBlocks; loopIdx += blockDim) {
            GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
            GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord, loopIdx);

            auto tensorBlockA = GetTile(
                tensorA0, tla::MakeCoord(blockCoord.m() * L1_TILE_M1, 0),
                tla::MakeShape(actualBlockShape.m(), params.problemShape0.k()));
            auto tensorBlockB = GetTile(
                tensorB0, tla::MakeCoord(0, blockCoord.n() * L1_TILE_N1),
                tla::MakeShape(params.problemShape0.k(), actualBlockShape.n()));
            auto tensorBlockC = GetTile(
                tensorC0, tla::MakeCoord(blockCoord.m() * L1_TILE_M1, blockCoord.n() * L1_TILE_N1),
                tla::MakeShape(actualBlockShape.m(), actualBlockShape.n()));

            blockMmad1(tensorBlockA, tensorBlockB, tensorBlockC, actualBlockShape);
        }

        if (blockIdx >= tailCores) {
            return;
        }
        uint32_t const tailTask = normalBlocks + blockIdx;
        GemmCoord blockCoord = blockScheduler.GetBlockCoord(tailTask);
        GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord, tailTask);
        uint32_t const kStart = blockCoord.k() * L1_TILE_K1;

        auto tensorBlockA = GetTile(
            tensorA0, tla::MakeCoord(blockCoord.m() * L1_TILE_M1, kStart),
            tla::MakeShape(actualBlockShape.m(), actualBlockShape.k()));
        auto tensorBlockB = GetTile(
            tensorB0, tla::MakeCoord(kStart, blockCoord.n() * L1_TILE_N1),
            tla::MakeShape(actualBlockShape.k(), actualBlockShape.n()));
        // one slot per producing core, addressed exactly like the fold reads it back
        auto layoutSlot = tla::MakeLayout<ElementAcc, layout::RowMajor>(L1_TILE_M1, L1_TILE_N1);
        auto tensorSlot = tla::MakeTensor(
            gmC0t[static_cast<uint64_t>(blockIdx) * L1_TILE_M1 * L1_TILE_N1], layoutSlot, Arch::PositionGM{});
        auto tensorBlockW = GetTile(
            tensorSlot, tla::MakeCoord(0, 0), tla::MakeShape(actualBlockShape.m(), actualBlockShape.n()));

        blockMmad1(tensorBlockA, tensorBlockB, tensorBlockW, actualBlockShape);
    }

    /// Sum the fp32 tail slots back into C0. Runs on the vector side, which is otherwise idle
    /// between the C0 barrier and the LayerNorm. Work is chunked by rows of a tail tile so a chunk
    /// never straddles two tiles and never exceeds the per-slice UB buffers; chunk -> worker is a
    /// plain stride. Every slice sits in its own UB buffer: on 3510 PipeBarrier<PIPE_V> does not mean
    /// the vector operand reads have drained, so a slice buffer that an Add has just read must not be
    /// reloaded (measured: the reused-buffer form lost 390 of 1024 rows on the 3x8 tail of
    /// 512x768x2048x2048). Event ids 0..3 belong to the LayerNorm that runs next, so the fold
    /// takes 4..7.
    CATLASS_DEVICE void FoldC0Tail(Arch::Resource<ArchTag>& resource, Params const& params)
    {
        using TailScheduler = Gemm::Block::TailSplitkGemmIdentityBlockSwizzle<3, 1>;
        TailScheduler blockScheduler(
            params.problemShape0, GemmCoord(L1_TILE_M1, L1_TILE_N1, L1_TILE_K1), AscendC::GetBlockNum());
        uint32_t const s = blockScheduler.GetSplitkFactor();
        uint32_t const r = blockScheduler.GetTailBlockNum();
        uint32_t const normalBlocks = blockScheduler.GetNormalBlockNum();
        if (r == 0u || s <= 1u) {
            return;
        }

        uint32_t const aivNum = AscendC::GetBlockNum() * AscendC::GetSubBlockNum();
        uint32_t const aivId = AscendC::GetBlockIdx();

        AscendC::GlobalTensor<ElementC0> gmC0;
        gmC0.SetGlobalBuffer((__gm__ ElementC0*)params.ptrC0);
        AscendC::GlobalTensor<ElementAcc> gmC0t;
        gmC0t.SetGlobalBuffer((__gm__ ElementAcc*)params.ptrC0t);

        // s UB buffers, one per slice; pick the widest row chunk that fits, then shrink it so the r
        // tiles spread over every vector core. The slots stay fp32 -- the fold IS the accumulation --
        // and only the sum handed back to the fp16 C0 is cast.
        uint32_t const ubBudget = ArchTag::UB_SIZE / 2;
        uint32_t rowsPerChunk = ubBudget / (s * L1_TILE_N1 * sizeof(ElementAcc));
        if (rowsPerChunk > L1_TILE_M1) {
            rowsPerChunk = L1_TILE_M1;
        }
        uint32_t const totalRows = r * L1_TILE_M1;
        uint32_t const want = (totalRows + aivNum - 1) / aivNum;
        if (want < rowsPerChunk) {
            rowsPerChunk = want < 1u ? 1u : want;
        }
        uint32_t const chunksPerTile = (L1_TILE_M1 + rowsPerChunk - 1) / rowsPerChunk;
        uint32_t const chunks = r * chunksPerTile;
        uint64_t const slotElems = static_cast<uint64_t>(L1_TILE_M1) * L1_TILE_N1;
        uint32_t const cols0 = params.problemShape0.n();

        constexpr AscendC::TEventID EV_LOAD = static_cast<AscendC::TEventID>(4);   // MTE2 -> V
        constexpr AscendC::TEventID EV_STORE = static_cast<AscendC::TEventID>(5);  // V -> MTE3
        constexpr AscendC::TEventID EV_ACC = static_cast<AscendC::TEventID>(6);    // MTE3 -> MTE2
        constexpr AscendC::TEventID EV_READS = static_cast<AscendC::TEventID>(7);  // V -> MTE2

        // prime both back edges so the first chunk does not wait on a flag nothing has set; every
        // SetFlag below has exactly one matching WaitFlag.
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EV_ACC);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EV_READS);

        for (uint32_t chunk = aivId; chunk < chunks; chunk += aivNum) {
            uint32_t const tile = chunk / chunksPerTile;
            uint32_t const rowOff = (chunk % chunksPerTile) * rowsPerChunk;
            GemmCoord blockCoord = blockScheduler.GetBlockCoord(normalBlocks + tile * s);
            GemmCoord shape = blockScheduler.GetActualBlockShape(blockCoord, normalBlocks + tile * s);
            // The chunks are laid out over the full tile height, but the last M tile can be shorter
            // than L1_TILE_M1: skip the row chunks above its actual height before any flag is taken,
            // otherwise shape.m() - rowOff wraps and the fold reads / writes outside its slot.
            if (rowOff >= static_cast<uint32_t>(shape.m())) {
                continue;
            }
            uint32_t const rowsAvail = static_cast<uint32_t>(shape.m()) - rowOff;
            uint32_t const rows = rowsPerChunk < rowsAvail ? rowsPerChunk : rowsAvail;
            uint32_t const cols = static_cast<uint32_t>(shape.n());
            uint32_t const count = rows * cols;
            uint64_t const rowBase = static_cast<uint64_t>(tile) * s * slotElems +
                                     static_cast<uint64_t>(rowOff) * L1_TILE_N1;

            AscendC::DataCopyExtParams slotCopy(
                rows, cols * sizeof(ElementAcc), (L1_TILE_N1 - cols) * sizeof(ElementAcc), 0, 0);
            AscendC::DataCopyPadExtParams<ElementAcc> padParams(false, 0, 0, 0);

            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EV_ACC);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EV_READS);
            for (uint32_t p = 0; p < s; ++p) {
                AscendC::LocalTensor<ElementAcc> sliceUb =
                    resource.ubBuf.template GetBufferByByte<ElementAcc>(p * count * sizeof(ElementAcc));
                AscendC::DataCopyPad(
                    sliceUb, gmC0t[rowBase + static_cast<uint64_t>(p) * slotElems], slotCopy, padParams);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EV_LOAD);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EV_LOAD);

            AscendC::LocalTensor<ElementAcc> accUb = resource.ubBuf.template GetBufferByByte<ElementAcc>(0);
            for (uint32_t p = 1; p < s; ++p) {
                AscendC::LocalTensor<ElementAcc> sliceUb =
                    resource.ubBuf.template GetBufferByByte<ElementAcc>(p * count * sizeof(ElementAcc));
                AscendC::Add(accUb, accUb, sliceUb, count);
                AscendC::PipeBarrier<PIPE_V>();
            }
            // the Adds read every slice buffer; the next chunk's loads write them again
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EV_READS);

            // The sum goes back into C0. On the fp16 arm that is one narrowing cast, out of a buffer
            // past the s slice buffers (bounded by ubBudget). On the fp32 arm the fold is already in
            // C0's element type: AscendC::Cast is a dtype conversion and float -> float has no
            // intrinsic, which handed the tail back as garbage (measured on the fp32 arm: k0=256,
            // n0=8192, m1=768, tail1=2x8 lost 96917 of 98304 elements, while the same shape with the
            // tail off compares exactly), so that arm stores the accumulator buffer itself.
            constexpr bool kNarrow = !std::is_same_v<ElementC0, ElementAcc>;
            AscendC::LocalTensor<ElementC0> outUb = resource.ubBuf.template GetBufferByByte<ElementC0>(
                kNarrow ? s * rowsPerChunk * L1_TILE_N1 * sizeof(ElementAcc) : 0u);
            if constexpr (kNarrow) {
                AscendC::Cast(outUb, accUb, AscendC::RoundMode::CAST_NONE, count);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EV_STORE);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EV_STORE);
            uint64_t const dstRow = static_cast<uint64_t>(blockCoord.m()) * L1_TILE_M1 + rowOff;
            uint64_t const dstCol = static_cast<uint64_t>(blockCoord.n()) * L1_TILE_N1;
            // arg3 = source(UB) stride, arg4 = destination(GM) stride in bytes: the chunks were loaded
            // packed, so only the GM side is strided.
            AscendC::DataCopyExtParams outCopy(
                rows, cols * sizeof(ElementC0), 0, (cols0 - cols) * sizeof(ElementC0), 0);
            AscendC::DataCopyPad(gmC0[dstRow * cols0 + dstCol], outUb, outCopy);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EV_ACC);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EV_ACC);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EV_READS);
    }

    CATLASS_DEVICE void Mad2(Arch::Resource<ArchTag>& resource, Params const& params)
    {
        BlockScheduler2 blockScheduler(params.problemShape1, MakeCoord(L1_TILE_M2, L1_TILE_N2));
        uint32_t const coreLoops = blockScheduler.GetCoreLoops();

        BlockMmad2 blockMmad2(resource);

        AscendC::GlobalTensor<ElementC0n> gmC0n;
        gmC0n.SetGlobalBuffer((__gm__ ElementC0n*)params.ptrC0n);
        AscendC::GlobalTensor<ElementB1> gmB1;
        gmB1.SetGlobalBuffer((__gm__ ElementB1*)params.ptrB1);
        AscendC::GlobalTensor<ElementC1> gmC1;
        gmC1.SetGlobalBuffer((__gm__ ElementC1*)params.ptrC1);
        // B1 stays cacheable for the same reason as B0 in Mad1.
        if (CeilDiv(params.problemShape1.n(), L1_TILE_N2) == 1) {
            gmC0n.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        auto tensorA = tla::MakeTensor(gmC0n, params.layoutC0n, Arch::PositionGM{});
        auto tensorB = tla::MakeTensor(gmB1, params.layoutB1, Arch::PositionGM{});
        auto tensorC = tla::MakeTensor(gmC1, params.layoutC1, Arch::PositionGM{});

        for (uint32_t loopIdx = AscendC::GetBlockIdx(); loopIdx < coreLoops; loopIdx += AscendC::GetBlockNum()) {
            GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
            GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord);

            auto tensorBlockA = GetTile(
                tensorA, tla::MakeCoord(blockCoord.m() * L1_TILE_M2, 0),
                tla::MakeShape(actualBlockShape.m(), params.problemShape1.k()));
            auto tensorBlockB = GetTile(
                tensorB, tla::MakeCoord(0, blockCoord.n() * L1_TILE_N2),
                tla::MakeShape(params.problemShape1.k(), actualBlockShape.n()));
            auto tensorBlockC = GetTile(
                tensorC, tla::MakeCoord(blockCoord.m() * L1_TILE_M2, blockCoord.n() * L1_TILE_N2),
                tla::MakeShape(actualBlockShape.m(), actualBlockShape.n()));

            blockMmad2(tensorBlockA, tensorBlockB, tensorBlockC, actualBlockShape);
        }
    }

    /// Alternative mapping for phase 3: one task owns a single K slice of one M/N tile and writes
    /// its fp32 partial into its own slice of the private workspace. Used only where the plain
    /// mapping cannot fill the AI Cores (host-side gate on the task count).
    CATLASS_DEVICE void Mad2Splitk(Arch::Resource<ArchTag>& resource, Params const& params)
    {
        using SplitkScheduler = Gemm::Block::SplitkGemmIdentityBlockSwizzle<3, 1>;
        SplitkScheduler blockScheduler(
            params.problemShape1, MakeCoord(L1_TILE_M2, L1_TILE_N2, L1_TILE_K2), params.splitkFactor2);
        uint32_t const coreLoops = blockScheduler.GetCoreLoops();

        BlockMmad2 blockMmad2(resource);

        AscendC::GlobalTensor<ElementC0n> gmC0n;
        gmC0n.SetGlobalBuffer((__gm__ ElementC0n*)params.ptrC0n);
        AscendC::GlobalTensor<ElementB1> gmB1;
        gmB1.SetGlobalBuffer((__gm__ ElementB1*)params.ptrB1);
        AscendC::GlobalTensor<ElementAcc> gmC1p;
        gmC1p.SetGlobalBuffer((__gm__ ElementAcc*)params.ptrC1p);

        if (CeilDiv(params.problemShape1.n(), L1_TILE_N2) == 1) {
            gmC0n.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }

        auto tensorA = tla::MakeTensor(gmC0n, params.layoutC0n, Arch::PositionGM{});
        auto tensorB = tla::MakeTensor(gmB1, params.layoutB1, Arch::PositionGM{});
        auto layoutC1p = tla::MakeLayout<ElementAcc, layout::RowMajor>(
            static_cast<uint32_t>(params.problemShape1.m()), static_cast<uint32_t>(params.problemShape1.n()));

        for (uint32_t loopIdx = AscendC::GetBlockIdx(); loopIdx < coreLoops; loopIdx += AscendC::GetBlockNum()) {
            GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
            uint32_t const sliceIdx = blockScheduler.GetSplitkSliceIdx(loopIdx);
            GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord, sliceIdx);
            uint32_t const kBase = blockCoord.k() * L1_TILE_K2;

            auto tensorBlockA = GetTile(
                tensorA, tla::MakeCoord(blockCoord.m() * L1_TILE_M2, kBase),
                tla::MakeShape(actualBlockShape.m(), actualBlockShape.k()));
            auto tensorBlockB = GetTile(
                tensorB, tla::MakeCoord(kBase, blockCoord.n() * L1_TILE_N2),
                tla::MakeShape(actualBlockShape.k(), actualBlockShape.n()));
            auto tensorSlice = tla::MakeTensor(
                gmC1p[static_cast<uint64_t>(sliceIdx) * params.c1pSliceElems], layoutC1p, Arch::PositionGM{});
            auto tensorBlockC = GetTile(
                tensorSlice, tla::MakeCoord(blockCoord.m() * L1_TILE_M2, blockCoord.n() * L1_TILE_N2),
                tla::MakeShape(actualBlockShape.m(), actualBlockShape.n()));

            blockMmad2(tensorBlockA, tensorBlockB, tensorBlockC, actualBlockShape);
        }
    }

    /// Phase 2, tail-wave mapping (example 69): the blocks of the last wave are cut along K and the
    /// pieces spread over the cores that would otherwise idle, each piece into its own core's fp32
    /// slot. Every other block writes C1 straight through, so C1 traffic does not grow with the
    /// split factor -- that is the whole difference to Mad2Splitk, which priced out on traffic.
    CATLASS_DEVICE void Mad2Tail(Arch::Resource<ArchTag>& resource, Params const& params)
    {
        using TailScheduler = Gemm::Block::TailSplitkGemmIdentityBlockSwizzle<3, 0>;
        uint32_t const blockDim = AscendC::GetBlockNum();
        uint32_t const blockIdx = AscendC::GetBlockIdx();

        TailScheduler blockScheduler(
            params.problemShape1, MakeCoord(L1_TILE_M2, L1_TILE_N2, L1_TILE_K2), blockDim);
        uint32_t const coreLoops = blockScheduler.GetCoreLoops();
        uint32_t const normalBlockNum = blockScheduler.GetNormalBlockNum();
        uint32_t const tailCores = coreLoops - normalBlockNum;

        BlockMmad2 blockMmad2(resource);

        AscendC::GlobalTensor<ElementC0n> gmC0n;
        gmC0n.SetGlobalBuffer((__gm__ ElementC0n*)params.ptrC0n);
        AscendC::GlobalTensor<ElementB1> gmB1;
        gmB1.SetGlobalBuffer((__gm__ ElementB1*)params.ptrB1);
        AscendC::GlobalTensor<ElementC1> gmC1;
        gmC1.SetGlobalBuffer((__gm__ ElementC1*)params.ptrC1);
        AscendC::GlobalTensor<ElementAcc> gmW;
        gmW.SetGlobalBuffer((__gm__ ElementAcc*)params.ptrTailW);

        if (CeilDiv(params.problemShape1.n(), L1_TILE_N2) == 1) {
            gmC0n.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }

        auto tensorA = tla::MakeTensor(gmC0n, params.layoutC0n, Arch::PositionGM{});
        auto tensorB = tla::MakeTensor(gmB1, params.layoutB1, Arch::PositionGM{});
        auto tensorC = tla::MakeTensor(gmC1, params.layoutC1, Arch::PositionGM{});
        auto layoutW = tla::MakeLayout<ElementAcc, layout::RowMajor>(L1_TILE_M2, L1_TILE_N2);
        uint32_t const slotElems = L1_TILE_M2 * L1_TILE_N2;
        auto tensorW = tla::MakeTensor(gmW[static_cast<uint64_t>(blockIdx) * slotElems], layoutW, Arch::PositionGM{});

        for (uint32_t loopIdx = blockIdx; loopIdx < coreLoops; loopIdx += blockDim) {
            // The core that owns a tail task takes it in the middle of its schedule and hands the
            // normal block it would have done to the next core; both halves stay load balanced.
            uint32_t actualLoopIdx = loopIdx;
            if (loopIdx == normalBlockNum - blockDim + blockIdx && blockIdx < tailCores && normalBlockNum > 0) {
                actualLoopIdx = normalBlockNum + blockIdx;
            } else if (loopIdx >= normalBlockNum && normalBlockNum > 0) {
                actualLoopIdx = normalBlockNum - blockDim + blockIdx;
            }

            GemmCoord blockCoord = blockScheduler.GetBlockCoord(actualLoopIdx);
            GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord, actualLoopIdx);

            auto tensorBlockA = GetTile(
                tensorA, tla::MakeCoord(blockCoord.m() * L1_TILE_M2, blockCoord.k() * L1_TILE_K2),
                tla::MakeShape(actualBlockShape.m(), actualBlockShape.k()));
            auto tensorBlockB = GetTile(
                tensorB, tla::MakeCoord(blockCoord.k() * L1_TILE_K2, blockCoord.n() * L1_TILE_N2),
                tla::MakeShape(actualBlockShape.k(), actualBlockShape.n()));

            if (!blockScheduler.IsTailBlock(actualLoopIdx)) {
                auto tensorBlockC = GetTile(
                    tensorC, tla::MakeCoord(blockCoord.m() * L1_TILE_M2, blockCoord.n() * L1_TILE_N2),
                    tla::MakeShape(actualBlockShape.m(), actualBlockShape.n()));
                blockMmad2(tensorBlockA, tensorBlockB, tensorBlockC, actualBlockShape);
            } else {
                auto tensorBlockW = GetTile(
                    tensorW, tla::MakeCoord(0, 0),
                    tla::MakeShape(actualBlockShape.m(), actualBlockShape.n()));
                blockMmad2(tensorBlockA, tensorBlockB, tensorBlockW, actualBlockShape);
            }
        }
    }

    /// AIV side of the tail mapping: the splitkFactor slots of one tail block belong to consecutive
    /// AI Cores, so the vector cores of those cores fold that block and nobody else touches it.
    /// Barrier #3 has already ordered every slot write, which is what lets this replace the
    /// upstream kernel's one-way FFTS flag.
    CATLASS_DEVICE void FoldTailSlots(Arch::Resource<ArchTag>& resource, Params const& params)
    {
        using TailScheduler = Gemm::Block::TailSplitkGemmIdentityBlockSwizzle<3, 0>;
        uint32_t const blockDim = AscendC::GetBlockNum();
        uint32_t const subBlockNum = AscendC::GetSubBlockNum();
        // In a mix kernel the vector side's GetBlockIdx() is ALREADY the global AIV id (0..2*cores-1);
        // multiplying it again claims two workers per id and leaves half the tail blocks unfolded.
        uint32_t const aivId = AscendC::GetBlockIdx();
        uint32_t const aicId = aivId / subBlockNum;

        TailScheduler blockScheduler(
            params.problemShape1, MakeCoord(L1_TILE_M2, L1_TILE_N2, L1_TILE_K2), blockDim);
        uint32_t const tailBlockNum = blockScheduler.GetTailBlockNum();
        uint32_t const normalBlockNum = blockScheduler.GetNormalBlockNum();
        uint32_t const splitkFactor = blockScheduler.GetSplitkFactor();
        uint32_t const slotElems = L1_TILE_M2 * L1_TILE_N2;

        if (aicId >= tailBlockNum * splitkFactor) {
            return;
        }

        // Ids 5 / 6 are outside the range the LayerNorm row pipeline claims (0..3).
        constexpr event_t EV_FOLD = static_cast<event_t>(5);

        AscendC::GlobalTensor<ElementC1> gmC;
        gmC.SetGlobalBuffer((__gm__ ElementC1*)params.ptrC1);
        AscendC::GlobalTensor<ElementAcc> gmWorkspace;
        gmWorkspace.SetGlobalBuffer((__gm__ ElementAcc*)params.ptrTailW);

        uint32_t const spaceCapacity = ArchTag::UB_SIZE / sizeof(ElementAcc);
        AscendC::LocalTensor<ElementAcc> accumulatorBuffer =
            resource.ubBuf.template GetBufferByByte<ElementAcc>(0);
        AscendC::LocalTensor<ElementC1> outputBuffer = resource.ubBuf.template GetBufferByByte<ElementC1>(0);

        constexpr uint32_t ELE_NUM_ALIGN = BYTE_PER_BLK / sizeof(ElementC1);

        uint32_t const startCoreIdx = aicId / splitkFactor * splitkFactor;
        uint32_t const laborCoreNum = splitkFactor * subBlockNum;

        GemmCoord blockCoord = blockScheduler.GetBlockCoord(normalBlockNum + aicId);
        GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord, normalBlockNum + aicId);
        uint32_t const tileNum = actualBlockShape.m();
        uint32_t const tileLen = actualBlockShape.n();
        uint32_t tilePerCoreMax = (spaceCapacity / laborCoreNum) / RoundUp(tileLen, ELE_NUM_ALIGN);
        uint32_t tilePerCore = CeilDiv(tileNum, laborCoreNum);
        if (tilePerCore > tilePerCoreMax) {
            tilePerCore = tilePerCoreMax;
        }

        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EV_FOLD);

        uint32_t const loopsNum = CeilDiv(tileNum, tilePerCore);
        uint32_t loopStart = aivId - startCoreIdx * subBlockNum;
        for (uint32_t loopIdx = loopStart; loopIdx < loopsNum; loopIdx += laborCoreNum) {
            uint32_t tilesActual = tilePerCore;
            uint32_t computeNum = tilesActual * RoundUp(tileLen, ELE_NUM_ALIGN);
            if (loopIdx == loopsNum - 1) {
                tilesActual = tileNum - loopIdx * tilePerCore;
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EV_FOLD);
            AscendC::DataCopyExtParams copyIn(
                tilesActual, tileLen * sizeof(ElementAcc), (L1_TILE_N2 - tileLen) * sizeof(ElementAcc),
                (RoundUp(tileLen, ELE_NUM_ALIGN) - tileLen) * sizeof(ElementAcc) / BYTE_PER_BLK, 0);
            AscendC::DataCopyPadExtParams<ElementAcc> padIn(false, 0, 0, 0);

            uint64_t srcOffset = static_cast<uint64_t>(startCoreIdx) * slotElems +
                                 static_cast<uint64_t>(loopIdx) * tilePerCore * L1_TILE_N2;
            for (uint32_t sliceIdx = 0; sliceIdx < splitkFactor; ++sliceIdx) {
                AscendC::DataCopyPad(
                    accumulatorBuffer[computeNum * sliceIdx],
                    gmWorkspace[srcOffset + static_cast<uint64_t>(sliceIdx) * slotElems], copyIn, padIn);
            }

            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EV_FOLD);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EV_FOLD);

            for (uint32_t sliceIdx = 1; sliceIdx < splitkFactor; ++sliceIdx) {
                AscendC::Add(
                    accumulatorBuffer, accumulatorBuffer, accumulatorBuffer[computeNum * sliceIdx], computeNum);
                AscendC::PipeBarrier<PIPE_V>();
            }

            AscendC::Cast(outputBuffer, accumulatorBuffer, AscendC::RoundMode::CAST_NONE, computeNum);

            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EV_FOLD);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EV_FOLD);

            // layoutC1 is RowMajor: the row stride is what separates two output rows in GM.
            uint64_t dstStride = tla::get<0>(params.layoutC1.stride());
            uint64_t dstOffset = (static_cast<uint64_t>(blockCoord.m()) * L1_TILE_M2 +
                                  static_cast<uint64_t>(loopIdx) * tilePerCore) * dstStride +
                                 static_cast<uint64_t>(blockCoord.n()) * L1_TILE_N2;
            // Cast wrote tilesActual rows of RoundUp(tileLen, ELE_NUM_ALIGN) fp16 elements, and a
            // UB row always starts on a 32B block, so consecutive rows are exactly the span
            // DataCopyPad uses with stride 0: the extra UA-side stride is 0 and only GM is strided.
            AscendC::DataCopyExtParams copyOut(
                tilesActual, tileLen * sizeof(ElementC1), 0,
                (dstStride - tileLen) * sizeof(ElementC1), 0);
            AscendC::DataCopyPad(gmC[dstOffset], outputBuffer, copyOut);

            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EV_FOLD);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EV_FOLD);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    /// AIV side of phase 3: sum the fp32 partial slices into the fp16 C1 the caller sees.
    /// The slices are written at the 512B-aligned c1pSliceElems span, so this reduce reads them
    /// with that same span. The vector blocking follows the upstream split-k reduce, but the
    /// component itself lives here: the public header assumes tightly packed slices and stays
    /// untouched.
    CATLASS_DEVICE void FoldPartialSlices(Arch::Resource<ArchTag>& resource, Params const& params)
    {
        constexpr uint32_t COMPUTE_LENGTH = 192 * 1024 / sizeof(ElementAcc);
        constexpr event_t EV_REDUCE = static_cast<event_t>(5);

        uint64_t const elementCount = static_cast<uint64_t>(params.problemShape1.m()) *
                                      static_cast<uint64_t>(params.problemShape1.n());
        uint32_t const splitkFactor = params.splitkFactor2;
        if (splitkFactor <= 1u || elementCount == 0u) {
            return;
        }
        uint64_t sliceStride = params.c1pSliceElems;
        if (sliceStride < elementCount) {
            sliceStride = elementCount;   // never read less than the tight layout
        }

        AscendC::GlobalTensor<ElementC1> gmC1;
        gmC1.SetGlobalBuffer((__gm__ ElementC1*)params.ptrC1);
        AscendC::GlobalTensor<ElementAcc> gmC1p;
        gmC1p.SetGlobalBuffer((__gm__ ElementAcc*)params.ptrC1p);

        AscendC::LocalTensor<ElementAcc> accumulatorBuffer =
            resource.ubBuf.template GetBufferByByte<ElementAcc>(0);
        AscendC::LocalTensor<ElementC1> outputBuffer = resource.ubBuf.template GetBufferByByte<ElementC1>(0);

        constexpr uint32_t ELE_NUM_ALIGN = BYTE_PER_BLK / sizeof(ElementC1);
        constexpr uint32_t ELE_PER_VECTOR_BLOCK = 256 / sizeof(ElementAcc);
        uint32_t const aivNum = AscendC::GetBlockNum() * AscendC::GetSubBlockNum();
        uint32_t const aivId = AscendC::GetBlockIdx();

        uint64_t taskPerAiv =
            (elementCount / aivNum + ELE_PER_VECTOR_BLOCK - 1) / ELE_PER_VECTOR_BLOCK * ELE_PER_VECTOR_BLOCK;
        if (taskPerAiv == 0u) {
            taskPerAiv = ELE_PER_VECTOR_BLOCK;
        }
        uint32_t const taskPerAivMax = COMPUTE_LENGTH / splitkFactor / ELE_PER_VECTOR_BLOCK * ELE_PER_VECTOR_BLOCK;
        if (taskPerAiv > taskPerAivMax) {
            taskPerAiv = taskPerAivMax;
        }

        uint32_t const loops = static_cast<uint32_t>((elementCount + taskPerAiv - 1) / taskPerAiv);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EV_REDUCE);
        for (uint32_t loopIdx = aivId; loopIdx < loops; loopIdx += aivNum) {
            uint32_t actualTileLen = static_cast<uint32_t>(taskPerAiv);
            if (loopIdx == loops - 1) {
                actualTileLen = static_cast<uint32_t>(elementCount - static_cast<uint64_t>(loopIdx) * taskPerAiv);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EV_REDUCE);
            uint64_t const srcOffset = static_cast<uint64_t>(loopIdx) * taskPerAiv;
            AscendC::DataCopyPadExtParams<ElementAcc> padParams(false, 0, 0, 0);
            AscendC::DataCopyExtParams dataCopyParams(
                splitkFactor, actualTileLen * sizeof(ElementAcc),
                (sliceStride - actualTileLen) * sizeof(ElementAcc),
                (RoundUp(actualTileLen, ELE_NUM_ALIGN) - actualTileLen) * sizeof(ElementAcc) / BYTE_PER_BLK, 0);
            AscendC::DataCopyPad(accumulatorBuffer, gmC1p[srcOffset], dataCopyParams, padParams);

            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EV_REDUCE);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EV_REDUCE);

            for (uint32_t sliceIdx = 1; sliceIdx < splitkFactor; ++sliceIdx) {
                uint64_t const offset = static_cast<uint64_t>(RoundUp(actualTileLen, ELE_NUM_ALIGN)) * sliceIdx;
                AscendC::Add(accumulatorBuffer, accumulatorBuffer, accumulatorBuffer[offset], actualTileLen);
                AscendC::PipeBarrier<PIPE_V>();
            }

            AscendC::Cast(outputBuffer, accumulatorBuffer, AscendC::RoundMode::CAST_NONE, actualTileLen);

            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EV_REDUCE);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EV_REDUCE);

            uint64_t const dstOffset = static_cast<uint64_t>(loopIdx) * taskPerAiv;
            AscendC::DataCopyExtParams outParams(1, actualTileLen * sizeof(ElementC1), 0, 0, 0);
            AscendC::DataCopyPad(gmC1[dstOffset], outputBuffer, outParams);

            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EV_REDUCE);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EV_REDUCE);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
};

} // namespace Catlass::Gemm::Kernel

#endif // CATLASS_EXPERIMENTAL_MATMUL_MATMUL_LAYER_NORM_MATMUL_KERNEL_TLA_HPP
