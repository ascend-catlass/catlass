/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "catlass/arch/arch.hpp"
#include "catlass/catlass.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/status.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

#include "../common/common.h"
#include "catlass_kernel.h"
#include "common/kernel_runner.h"

// The fused Kernel / BlockLayerNorm live with the sample they come from; tests/optest/CMakeLists.txt
// installs them next to the catlass headers that the JIT compiler sees.
#include "experimental/matmul/matmul_layer_norm_matmul/kernel/matmul_layer_norm_matmul_tla.hpp"

// The operand dtypes are fixed by the task (fp16 A0 / B0 / B1 / C1); the fp32 gamma / beta and the
// fp32 LayerNorm statistics are part of the kernel itself. C0 is fp16 on the m0 >= 512 arm (what
// torch's mm returns) and fp32 below it, while every fold / split-K accumulation stays fp32.
#ifndef CATLASS_JIT_ELEMENT_A
#define CATLASS_JIT_ELEMENT_A half
#endif
#ifndef CATLASS_JIT_ELEMENT_B
#define CATLASS_JIT_ELEMENT_B half
#endif
#ifndef CATLASS_JIT_ELEMENT_C
#define CATLASS_JIT_ELEMENT_C half
#endif

using namespace Catlass;
using namespace tla;

using ElementInput = CATLASS_JIT_ELEMENT_A;
using ElementParam = float;
using ElementOutput = CATLASS_JIT_ELEMENT_C;
using ArchTag = Arch::Ascend950;

using LayoutTagA0 = layout::RowMajor;
using LayoutTagB0 = layout::ColumnMajor;
using LayoutTagC0 = layout::RowMajor;
using LayoutTagB1 = layout::ColumnMajor;
using LayoutTagC1 = layout::RowMajor;

// ── Tile selection ────────────────────────────────────────────────────────────────────────────
// Same cost model as the sample driver (experimental/matmul/matmul_layer_norm_matmul): keep the
// two in sync when a tile is added or the measured efficiencies are refit.
struct TileChoice {
    uint32_t tm, tn, tk, l0k;
    uint32_t effPct;
};
static constexpr TileChoice kTiles[4] = {
    {256, 256, 128, 64, 125}, {128, 256, 128, 64, 115}, {128, 128, 128, 128, 95},
    {64, 128, 128, 64, 70}
};

template <uint32_t TM_, uint32_t TN_, uint32_t TK_, uint32_t L0K_, uint32_t L1S_ = 2>
struct TileCfg {
    static constexpr uint32_t tm = TM_;
    static constexpr uint32_t tn = TN_;
    static constexpr uint32_t tk = TK_;
    static constexpr uint32_t l0k = L0K_;
    static constexpr uint32_t l1s = L1S_;
};
using TileBig = TileCfg<256, 256, 128, 64, 2>;
using TileMid = TileCfg<128, 256, 128, 64, 3>;
using TileSmall = TileCfg<128, 128, 128, 128, 4>;
/// TileSmall with tm halved: promotes a task-starved phase to twice the blocks at no extra wave.
using TileNarrow = TileCfg<64, 128, 128, 64, 4>;

/// Wide-N tile for the thin-M phase 3 (same rule as the sample driver): per-core L1->L0 is
/// A(M*K*2)+B(K*TN*2); at m1=4096 TN=256 costs 3MB/core over 16 tasks and TN=160 costs
/// 2.25MB over 26 tasks, which still fits the 28 AIC without a second wave.
using TileWide = TileCfg<256, 160, 128, 64, 2>;

/// The same wide tile for the thin-M phase 1: TN=256 leaves ceil(n0/256) tasks (16 at n0=4096),
/// which runs 12 of the 28 cores idle; TN=160 with the fat K lands 26. tm=128 is free here.
using TileWideK = TileCfg<128, 160, 256, 64, 2>;

/// Fat-K twins, same rule as the sample driver: the doubled L1 K tile halves the GM->L1 / Mmad /
/// SetFlag round trips a phase pays, and pays for it in prefetch depth, so they are only reached
/// through FatKPaysOff. TileBig has no twin: its tk=256 stage buffers would take the entire L1
/// with no headroom, and that configuration was never measured.
using TileMidK = TileCfg<128, 256, 256, 64, 2>;
using TileSmallK = TileCfg<128, 128, 256, 128, 2>;
using TileNarrowK = TileCfg<64, 128, 256, 64, 4>;

static uint64_t PhaseCost(uint32_t m, uint32_t n, uint32_t k, uint32_t coreNum, const TileChoice& t)
{
    uint64_t const tasks = static_cast<uint64_t>(CeilDiv(m, t.tm)) * CeilDiv(n, t.tn);
    uint64_t const waves = (tasks + coreNum - 1) / coreNum;
    uint64_t const rows = (m < t.tm) ? m : t.tm;
    uint64_t const cols = (n < t.tn) ? n : t.tn;
    uint64_t const kK = static_cast<uint64_t>(CeilDiv(k, t.l0k)) * t.l0k;
    return waves * rows * cols * kK * 100 / t.effPct;
}

static uint32_t PickTile(uint32_t m, uint32_t n, uint32_t k, uint32_t coreNum)
{
    uint32_t best = 0;
    uint64_t bestCost = PhaseCost(m, n, k, coreNum, kTiles[0]);
    for (uint32_t i = 1; i < 3; ++i) {
        uint64_t const cost = PhaseCost(m, n, k, coreNum, kTiles[i]);
        if (cost < bestCost) {
            bestCost = cost;
            best = i;
        }
    }
    return best;
}

static uint32_t TaskCount(uint32_t m, uint32_t n, uint32_t tileIdx)
{
    return CeilDiv(m, kTiles[tileIdx].tm) * CeilDiv(n, kTiles[tileIdx].tn);
}

/// Launch uses min(coreNum, max(tasks1, tasks2)) blocks, so the task-starved phase leaves blocks
/// idle and may split its M tile for free. Same rule as the sample driver -- keep the two in sync.
static bool NarrowPaysOff(uint32_t tasks, uint32_t launched)
{
    return 2 * tasks <= launched;
}

/// Whether this shape's phase set is task-starved enough to pay for the fat-K twins. Fitted on
/// paired full-116 msprof passes on Ascend 950PR (see the performance section of the sample's
/// README.md); the two limits and the min() over both phases' trip savings must stay identical to
/// the sample driver.
/// Cut the second phase's K extent (= N0) across the cores when the plain mapping would fill less
/// than half of them. Same rule as the sample driver -- keep the two in sync, or the two entry
/// points report different numbers for one shape.
static uint32_t PickSplitk2(uint32_t tasks2, uint32_t kLen, uint32_t coreNum, uint32_t l1TileK2,
                            uint32_t k0, bool bigTile2)
{
    /// Phase 1 streams k0*n0*2B of B1 through L2 before phase 2 starts; at k0 >= 4096 that is
    /// >=16MB, which evicts B2 and leaves phase 2 streaming cold (~half throughput).  A 2-way K
    /// split then pays: measured -7.5..-12.9us on m0=128/k0=4096/m1=4096, while k0 <= 2048
    /// cases regress +1.9..+4.5us, so the old gate stays in force for them.
    if (tasks2 == 0u) {
        return 1u;   // empty M / M1: no tasks to split, and this keeps coreNum / tasks2 defined
    }
    bool const coldB2 = (k0 >= 4096u) && bigTile2 && (tasks2 <= 16u) && (kLen <= 4096u);
    uint32_t const taskCap = coldB2 ? 2u * coreNum : coreNum;
    if (tasks2 * 2 > taskCap || kLen <= 1024) {
        return 1u;
    }
    uint32_t sf = coreNum / tasks2;
    if (coldB2 && sf < 2u) {
        sf = 2u;
    }
    if (sf < 2u) {
        return 1u;
    }
    uint32_t const kSlices = (kLen + l1TileK2 - 1) / l1TileK2;   // cannot split K below one L1 tile
    return (sf < kSlices) ? sf : kSlices;
}

/// A tail wave is worth splitting when its remainder is small enough that every core still gets a
/// piece (2*remainder <= coreNum) and K is deep enough to cut. Same predicate as the sample driver.
static uint32_t TailRemainder(uint32_t blocks, uint32_t kLen, uint32_t coreNum)
{
    if (kLen <= 1024 || coreNum < 4u || blocks <= coreNum) {
        return 0u;
    }
    uint32_t const r = blocks % coreNum;
    if (r == 0u || 2u * r > coreNum) {
        return 0u;
    }
    return r;
}

/// Phase-2 tile for the tail mapping: the delivered tile must already leave a splittable tail wave,
/// and a wider tile is only taken when it does NOT add a wave and shrinks that tail. ~0u = keep the
/// delivered mapping byte-for-byte.
static uint32_t PickTailTile(uint32_t m, uint32_t n, uint32_t kLen, uint32_t coreNum, uint32_t delivered)
{
    uint32_t const bDel = TaskCount(m, n, delivered);
    uint32_t bestR = TailRemainder(bDel, kLen, coreNum);
    if (bestR == 0u) {
        return ~0u;
    }
    uint32_t best = delivered;
    uint32_t const wDel = (bDel + coreNum - 1u) / coreNum;
    for (uint32_t i = 0; i < 4u; ++i) {
        uint32_t const b = TaskCount(m, n, i);
        uint32_t const r = TailRemainder(b, kLen, coreNum);
        uint32_t const w = (b + coreNum - 1u) / coreNum;
        if (r != 0u && w <= wDel && r < bestR) {
            bestR = r;
            best = i;
        }
    }
    return best;
}

static bool FatKPaysOff(uint32_t minTasks, uint32_t k0, uint32_t n0)
{
    if (minTasks > 16) {
        return false;
    }
    uint32_t const trips0 = CeilDiv(k0, 128) - CeilDiv(k0, 256);   // phase 1 walks K0
    uint32_t const trips1 = CeilDiv(n0, 128) - CeilDiv(n0, 256);   // phase 2 walks N0
    return std::min(trips0, trips1) >= 4;
}

// ── Kernel assembly ───────────────────────────────────────────────────────────────────────────
template <class Cfg1, class Cfg2, bool HALF_C0>
struct FusedOpFor {
    /// Same compile-time switch as the sample driver's Run<...>: C0 is fp16 or fp32 per
    /// instantiation, and run() below picks the one m0 asks for.
    using ElementC0 = std::conditional_t<HALF_C0, half, float>;
    // UnitFlag on pins L0C to one stage; measured on the sample that freeing it does not pay.
    using DispatchPolicy1 = Gemm::MmadPingpong<ArchTag, true, false, 1u, false, Cfg1::l1s, Cfg1::l1s, 2, 2>;
    using DispatchPolicy2 = Gemm::MmadPingpong<ArchTag, true, false, 1u, false, Cfg2::l1s, Cfg2::l1s, 2, 2>;

    using L1TileShape1 = Shape<Int<Cfg1::tm>, Int<Cfg1::tn>, Int<Cfg1::tk>>;
    using L0TileShape1 = Shape<Int<Cfg1::tm>, Int<Cfg1::tn>, Int<Cfg1::l0k>>;
    using L1TileShape2 = Shape<Int<Cfg2::tm>, Int<Cfg2::tn>, Int<Cfg2::tk>>;
    using L0TileShape2 = Shape<Int<Cfg2::tm>, Int<Cfg2::tn>, Int<Cfg2::l0k>>;

    using TileCopy1 = Gemm::Tile::PackedTileCopyTla<
        ArchTag, ElementInput, LayoutTagA0, ElementInput, LayoutTagB0, ElementC0, LayoutTagC0, void>;
    using BlockMmad1 = Gemm::Block::BlockMmadTla<
        DispatchPolicy1, L1TileShape1, L0TileShape1, ElementInput, ElementInput, ElementC0, void, TileCopy1>;

    using TileCopy2 = Gemm::Tile::PackedTileCopyTla<
        ArchTag, ElementOutput, LayoutTagC0, ElementInput, LayoutTagB1, ElementOutput, LayoutTagC1, void>;
    using BlockMmad2 = Gemm::Block::BlockMmadTla<
        DispatchPolicy2, L1TileShape2, L0TileShape2, ElementOutput, ElementInput, ElementOutput, void, TileCopy2>;

    using LnPolicy = std::conditional_t<
        HALF_C0, Epilogue::Block::LayerNormRowPolicy<4u>, Epilogue::Block::LayerNormRowPolicy<2u>>;
    using BlockLayerNorm =
        Epilogue::Block::BlockLayerNormTla<ArchTag, ElementC0, ElementParam, ElementOutput, LnPolicy>;
    using BlockScheduler = Gemm::Block::GemmIdentityBlockSwizzle<3, 1>;

    using Kernel = Gemm::Kernel::MatmulLayerNormMatmulTla<
        BlockMmad1, BlockLayerNorm, BlockMmad2, BlockScheduler, BlockScheduler>;
};

template <class Cfg1, class Cfg2, bool HALF_C0>
static void Launch(const CatlassKernel::MatmulLayerNormMatmulParams* params, uint32_t coreNum,
    aclrtStream stream, bool tailOn)
{
    using Kernel = typename FusedOpFor<Cfg1, Cfg2, HALF_C0>::Kernel;
    uint32_t const m0 = params->m;
    uint32_t const n0 = params->n0;
    uint32_t const k0 = params->k;
    uint32_t const m1 = params->n;
    if (m0 == 0u || n0 == 0u || k0 == 0u || m1 == 0u) {
        // Reject before the tile / split-K selection: it divides by the task count.
        throw std::runtime_error(
            "matmul_layer_norm_matmul: empty dimension in (M0=" + std::to_string(m0) + ", K0=" + std::to_string(k0) +
            ", N0=" + std::to_string(n0) + ", M1=" + std::to_string(m1) + ")");
    }

    uint32_t const taskNum1 = CeilDiv(m0, Cfg1::tm) * CeilDiv(n0, Cfg1::tn);
    uint32_t const taskNum2 = CeilDiv(m0, Cfg2::tm) * CeilDiv(m1, Cfg2::tn);
    /// See the sample driver: the uniform split's fold gives the per-slice destination gap in
    /// 32B blocks, so a last tile that is not a multiple of 8 fp32 elements mis-aligns the
    /// slices.  Gate it exactly as the driver does (M0*M1 % 64 == 0 is the aligned set).
    // The wide tile changes taskNum2 and would turn the delivery split-K gate off; the gate was
    // fitted on the 256-wide task count and on "big tile", so it keeps seeing both.
    uint32_t const taskNum2Ref =
        (Cfg2::tn == 160u) ? CeilDiv(m0, 256u) * CeilDiv(m1, 256u) : taskNum2;
    uint32_t splitk2 = PickSplitk2(taskNum2Ref, n0, coreNum, Cfg2::tk, k0,
                                   Cfg2::tm >= 256u && Cfg2::tn >= 160u);
    if ((static_cast<uint64_t>(m0) * static_cast<uint64_t>(m1)) % 64u != 0u) {
        splitk2 = 1u;
    }
    // The tail mapping replaces the uniform split: its partial storage is one tile slot per core
    // instead of splitkFactor whole tiles, so its traffic does not grow with the split factor.
    uint32_t const splitk2Eff = tailOn ? 1u : splitk2;
    // The split slices are what occupy the otherwise idle cores, so the grid has to cover them too.
    // The tail scheduler derives its split factor from the grid it sees, so it gets the whole chip.
    uint32_t const aicCoreUsed =
        tailOn ? coreNum : std::min(coreNum, std::max(taskNum1, taskNum2 * splitk2Eff));

    /// Tail split-K of phase 1: the cores that would idle for a whole tile time in the last wave take
    /// one K slice of the leftover tiles instead, and the vector side folds those fp32 slices back into
    /// C0 while it is waiting between the grid barriers. Same rule as the sample driver -- keep the two
    /// in sync, or the two entry points report different numbers for one shape.
    uint32_t tailS = 0u, tailR = 0u, tailSlots = 0u;
    if (taskNum1 > aicCoreUsed) {
        uint32_t const r = taskNum1 - (CeilDiv(taskNum1, aicCoreUsed) - 1u) * aicCoreUsed;
        uint32_t s = aicCoreUsed / r;
        uint32_t const kSteps1 = CeilDiv(k0, Cfg1::tk);   // K cannot be split below one L1 tile
        if (s > kSteps1) {
            s = kSteps1;
        }
        if (s >= 2u) {
            tailS = s;
            tailR = r;
            tailSlots = r * s;
        }
    }

    auto layoutA0 = tla::MakeLayout<ElementInput, LayoutTagA0>(m0, k0);
    auto layoutB0 = tla::MakeLayout<ElementInput, LayoutTagB0>(k0, n0);
    auto layoutB1 = tla::MakeLayout<ElementInput, LayoutTagB1>(n0, m1);
    auto layoutC1 = tla::MakeLayout<ElementOutput, LayoutTagC1>(m0, m1);

    typename Kernel::Arguments arguments{
        GemmCoord{m0, n0, k0},
        GemmCoord{m0, m1, n0},
        aicCoreUsed,
        params->inputAddr[0],
        layoutA0,
        params->inputAddr[1],
        layoutB0,
        params->inputAddr[2],
        layoutB1,
        params->inputAddr[3],
        params->inputAddr[4],
        params->outputAddr[0],
        layoutC1,
        nullptr,
        1e-6f};

    // RunKernel() returns silently when the shape is out of domain, which would leave the output
    // buffer untouched; say so instead of handing back garbage.
    if (!Kernel::CanImplement(arguments)) {
        throw std::runtime_error(
            "matmul_layer_norm_matmul: (M0=" + std::to_string(m0) + ", K0=" + std::to_string(k0) +
            ", N0=" + std::to_string(n0) + ", M1=" + std::to_string(m1) +
            ") is outside the supported domain: N0 must be a multiple of 64 and fit the LayerNorm UB budget");
    }

    // Set before RunKernel queries the workspace size: the fp32 slices live in the private workspace.
    arguments.splitkFactor2 = splitk2Eff;
    arguments.tailKCoreNum = tailOn ? coreNum : 0u;
    arguments.tailSplitFactor1 = tailS != 0u ? tailS : 1u;
    arguments.tailBlocks1 = tailR;
    arguments.tailSlotCount1 = tailSlots;
    arguments.tailFold1 = tailS != 0u ? 1u : 0u;
    Catlass::RunKernel<Kernel>(arguments, stream, aicCoreUsed);
}

template <uint32_t I, bool Fat>
using TileAtT = typename std::conditional<Fat,
    typename std::conditional<I == 0, TileBig,
        typename std::conditional<I == 1, TileMidK,
            typename std::conditional<I == 2, TileSmallK,
                typename std::conditional<I == 4, TileWide,
                    typename std::conditional<I == 5, TileWideK, TileNarrowK>::type>::type>::type>::type>::type,
    typename std::conditional<I == 0, TileBig,
        typename std::conditional<I == 1, TileMid,
            typename std::conditional<I == 2, TileSmall,
                typename std::conditional<I == 4, TileWide,
                    typename std::conditional<I == 5, TileWideK, TileNarrow>::type>::type>::type>::type>::type>::type;

template <class Cfg1, bool Fat, bool HALF_C0>
static void LaunchSecond(uint32_t i2, const CatlassKernel::MatmulLayerNormMatmulParams* params,
    uint32_t coreNum, aclrtStream stream, bool tailOn)
{
    switch (i2) {
        case 0: return Launch<Cfg1, TileAtT<0, Fat>, HALF_C0>(params, coreNum, stream, tailOn);
        case 1: return Launch<Cfg1, TileAtT<1, Fat>, HALF_C0>(params, coreNum, stream, tailOn);
        case 2: return Launch<Cfg1, TileAtT<2, Fat>, HALF_C0>(params, coreNum, stream, tailOn);
        case 4: return Launch<Cfg1, TileAtT<4, Fat>, HALF_C0>(params, coreNum, stream, tailOn);
        default: return Launch<Cfg1, TileAtT<3, Fat>, HALF_C0>(params, coreNum, stream, tailOn);
    }
}

/// Resolves the compile-time C0 switch at run time; both arms are instantiated.
template <class Cfg1, bool Fat>
static void LaunchC0(uint32_t i2, const CatlassKernel::MatmulLayerNormMatmulParams* params,
    uint32_t coreNum, aclrtStream stream, bool tailOn, bool halfC0)
{
    if (halfC0) {
        LaunchSecond<Cfg1, Fat, true>(i2, params, coreNum, stream, tailOn);
    } else {
        LaunchSecond<Cfg1, Fat, false>(i2, params, coreNum, stream, tailOn);
    }
}

/**
 * @brief C1 = LayerNorm(A0 @ B0, gamma, beta) @ B1, one launch.
 *
 * ``inputAddr`` = [A0, B0, B1, gamma, beta]; ``m`` = M0, ``n0`` = N0, ``k`` = K0, ``n`` = M1.
 */
extern "C" void run(
    uint32_t blockNum, aclrtStream stream, const CatlassKernel::MatmulLayerNormMatmulParams* params)
{
    uint32_t const m0 = params->m;
    uint32_t const n0 = params->n0;
    uint32_t const k0 = params->k;
    uint32_t const m1 = params->n;
    uint32_t const i1p = PickTile(m0, n0, k0, blockNum);
    uint32_t const i2p = PickTile(m0, m1, n0, blockNum);
    uint32_t const t1 = TaskCount(m0, n0, i1p);
    uint32_t const t2 = TaskCount(m0, m1, i2p);
    uint32_t const launched = std::min(blockNum, std::max(t1, t2));
    uint32_t const i1 = NarrowPaysOff(t1, launched) ? 3 : i1p;
    uint32_t const i2 = NarrowPaysOff(t2, launched) ? 3 : i2p;

    // task counts of the tiles this shape actually runs on (post narrow gate), on the tighter phase
    uint32_t const minTasks = std::min(TaskCount(m0, n0, i1), TaskCount(m0, m1, i2));
    bool const fatK0 = FatKPaysOff(minTasks, k0, n0) && (i1 != 0 || i2 != 0);
    // Both gates attack the same under-utilisation; the tail arm replaces fatK rather than stacking.
    uint32_t const iTail = PickTailTile(m0, m1, n0, blockNum, i2);
    bool const tailOn = (iTail != ~0u);
    bool const fatK = fatK0 && !tailOn;
    uint32_t i2run = tailOn ? iTail : i2;
    // WIDE arm: thin-M phase 3 takes the 160-wide tile when N is large enough to fill the grid.
    if (m0 <= 128u && m1 >= 4096u && !tailOn) {
        i2run = 4u;
    }
    /// C0 element type, decided per shape. fp32 on the thin-M band (the LayerNorm's fp16 unpack is
    /// pure overhead there, +3.05us at m0 = 128) and fp16 from m0 = 512 up (C0 traffic 6MB -> 4MB
    /// per case, -8.5us at 2048). The wide tile above needs m0 <= 128, so it never pairs with fp16.
    bool const halfC0 = (m0 >= 512u) || (m0 == 128u && n0 >= 3072u);
    /// Phase 1 additionally takes the fat K width whenever that costs nothing in occupancy: with
    /// m0 <= 128 the 256-row tile is half empty, so Big -> Mid keeps the task count identical and
    /// only halves the serial K chunks. The gain tracks the chunks saved, so the floor is 32
    /// (k0 >= 4096): +4.0..+6.4us there in two windows, +0.1..+2.9 and irreproducible at k0 = 2048.
    /// This is the example driver's gate (matmul_layer_norm_matmul.cpp), kept in step.
    uint32_t const i1use =
        (i1 == 0u && TaskCount(m0, n0, 0) == TaskCount(m0, n0, 1) && CeilDiv(k0, kTiles[0].tk) >= 32u)
            ? 1u
            : i1;
    /// Thin-M phase 1 is short of tasks too: 16 tasks at n0=4096 leave 12 of 28 cores idle and
    /// TN=160 lands 26. At n0=3072 the same tile is a loss (20 tasks against 24), hence the floor.
    uint32_t const i1run = (m0 <= 128u && n0 >= 4096u && !tailOn) ? 5u : i1use;
    if (fatK) {
        switch (i1run) {
            case 0: return LaunchC0<TileAtT<0, true>, true>(i2run, params, blockNum, stream, tailOn, halfC0);
            case 1: return LaunchC0<TileAtT<1, true>, true>(i2run, params, blockNum, stream, tailOn, halfC0);
            case 2: return LaunchC0<TileAtT<2, true>, true>(i2run, params, blockNum, stream, tailOn, halfC0);
            case 5: return LaunchC0<TileAtT<5, true>, true>(i2run, params, blockNum, stream, tailOn, halfC0);
            default: return LaunchC0<TileAtT<3, true>, true>(i2run, params, blockNum, stream, tailOn, halfC0);
        }
    }
    if (i1run != i1) {
        /// The gate fired on a shape whose second Matmul stays on its own decision.
        if (i1run == 5u) {
            return LaunchC0<TileAtT<5, true>, false>(i2run, params, blockNum, stream, tailOn, halfC0);
        }
        return LaunchC0<TileAtT<1, true>, false>(i2run, params, blockNum, stream, tailOn, halfC0);
    }
    switch (i1) {
        case 0: return LaunchC0<TileAtT<0, false>, false>(i2run, params, blockNum, stream, tailOn, halfC0);
        case 1: return LaunchC0<TileAtT<1, false>, false>(i2run, params, blockNum, stream, tailOn, halfC0);
        case 2: return LaunchC0<TileAtT<2, false>, false>(i2run, params, blockNum, stream, tailOn, halfC0);
        default: return LaunchC0<TileAtT<3, false>, false>(i2run, params, blockNum, stream, tailOn, halfC0);
    }
}
