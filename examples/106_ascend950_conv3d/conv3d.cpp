/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#include <cstdint>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "catlass/arch/arch.hpp"
#include "catlass/catlass.hpp"
#include "catlass/conv/device/device_conv.hpp"
#include "catlass/conv_coord.hpp"
#include "catlass/status.hpp"

#include "catlass/conv/block/block_conv3d_ascend950_tla.hpp"
#include "catlass/conv/block/block_swizzle.hpp"
#include "catlass/conv/dispatch_policy.hpp"
#include "catlass/conv/kernel/conv3d_bias_ascend950.hpp"
#include "catlass/conv/tile/tile_copy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemm/helper.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "catlass/layout/layout.hpp"
#include "golden/compare_data.hpp"
#include "helper.hpp"

namespace Conv3dExample {

using Load3dLimits = Catlass::Conv3dLoad3dLimits;

using namespace Catlass;

enum class Conv3dMode
{
    GeneralFlatM,
    GeneralHw
};

// 根据静态配置处理优化参数
struct Conv3dConfigurationResult : Conv3dTileParams {
    Conv::Conv3dL1Residency residency = Conv::Conv3dL1Residency::StreamAB;
    Conv::ConvIterateOrder iterateOrder = Conv::ConvIterateOrder::Auto;
    uint32_t dWork = 0, mWork = 0;
    uint32_t aStages = 0, bStages = 0;
    uint64_t taskCount = 0;
    bool valid = false;
    const char* error = nullptr;
};

template <class Config>
class Conv3dConfiguration {
public:
    using Result = Conv3dConfigurationResult;
    static_assert(Config::CORE_N > 0 && Config::CORE_N % 16 == 0, "CORE_N must be a positive multiple of 16");
    using L0 = typename Config::L0Tile;
    using CoreTile = Conv3dOutputTileShape<
        1, 1, Config::CORE_N / 16, Config::MODE == Conv3dMode::GeneralHw ? Config::OUTPUT_H : 1,
        Config::MODE == Conv3dMode::GeneralHw ? Config::OUTPUT_W : L0::mL0>;

    template <class ElementFmap, class ElementFilter, class ElementBias>
    static Result Make(Conv3dNcdhwParams const& problem, uint32_t coreCount)
    {
        using Core = CoreTile;
        using A = typename Config::FmapL1Tile;
        using B = typename Config::FilterL1Tile;
        using ElementAccumulator =
            typename Gemm::helper::ElementAccumulatorSelector<ElementFmap, ElementFilter>::ElementAccumulator;
        constexpr bool FLAT_M = Config::MODE == Conv3dMode::GeneralFlatM;
        static_assert(Core::nTile == 1 && Core::doTile == 1, "Current pipeline requires N/D tile = 1");

        static_assert(
            A::mAL1 > 0 && A::Kd > 0 && A::Ci1 > 0 && B::Kd > 0 && B::Ci1 > 0 && B::nBL1 > 0 && L0::mL0 > 0 &&
                L0::kL0 > 0 && L0::nL0 > 0,
            "Tile extents must be positive");
        static_assert(
            A::mAL1 % L0::mL0 == 0 && B::nBL1 % L0::nL0 == 0 && A::mAL1 % 16 == 0 && L0::mL0 % 16 == 0 &&
                L0::kL0 % 16 == 0 && L0::nL0 % 16 == 0,
            "Invalid tile alignment");
        Result plan;
        plan.error = "Invalid problem dimensions or AI Core count.";
        plan.coreTile = {Core::nTile, Core::doTile, Core::co1Tile, Core::hoTile, Core::woTile};
        plan.mAL1 = A::mAL1;
        plan.aKPlanes = Min(uint64_t(A::Kd) * A::Ci1, uint64_t(problem.kdcin1()));
        plan.bKPlanes = Min(uint64_t(B::Kd) * B::Ci1, uint64_t(problem.kdcin1()));
        plan.nBL1 = B::nBL1;
        plan.mL0 = L0::mL0;
        plan.kL0 = L0::kL0;
        plan.nL0 = L0::nL0;
        const uint32_t planes = problem.kdcin1();
        const uint32_t planeK = problem.khkwcin0();
        const uint32_t totalK = problem.alignCinKhKwKd();
        if (coreCount == 0 || planes == 0 || planeK == 0 || problem.ho() == 0 || problem.wo() == 0 ||
            problem.dout() == 0) {
            return plan;
        }
        plan.error = "Output tile or convolution parameters do not match the selected mode.";
        if constexpr (Config::MODE != Conv3dMode::GeneralHw) {
            if (Core::hoTile != 1 || Core::woTile != plan.mL0)
                return plan;
        }
        if constexpr (!FLAT_M) {
            if (plan.mAL1 != plan.mL0 || uint64_t(Core::hoTile) * Core::woTile > plan.mL0)
                return plan;
        }

        plan.error = "K plane limit cannot form an aligned L0 K segment.";
        // K 平面数是上限。中间分段对齐 L0 K；覆盖整个归约时允许最后一个 K 尾块。
        uint32_t divisor = planeK, remainder = plan.kL0;
        while (remainder != 0) {
            const uint32_t next = divisor % remainder;
            divisor = remainder;
            remainder = next;
        }
        const uint32_t planeAlignment = plan.kL0 / divisor;
        const auto alignPlanes = [&](uint64_t limit) -> uint32_t {
            return limit >= planes ? planes : static_cast<uint32_t>(limit / planeAlignment * planeAlignment);
        };
        plan.aKPlanes =
            alignPlanes(Min(uint64_t(plan.aKPlanes), uint64_t(Load3dLimits::MAX_L1_CHANNELS / Conv3dNcdhwParams::N0)));
        plan.bKPlanes = alignPlanes(plan.bKPlanes);
        if (plan.aKPlanes == 0 || plan.bKPlanes == 0)
            return plan;

        plan.error = "L1 cannot hold the minimum aligned A/B segments and bias.";
        uint64_t aBytesPerPlane;
        if constexpr (FLAT_M) {
            const uint64_t rows =
                Min(CeilDiv(uint64_t(plan.mAL1) + problem.wo() - 1, uint64_t(problem.wo())), uint64_t(problem.ho()));
            const uint64_t height = Min((rows - 1) * problem.sH() + problem.dilatedKernelH(), uint64_t(problem.hi()));
            // LoadDataWithStride may read a physical guard window after the logical M tail.
            constexpr uint64_t load3dPhysicalM = 128;
            aBytesPerPlane =
                CeilDiv(height * problem.wi(), uint64_t{16}) * load3dPhysicalM * problem.cin0() * sizeof(ElementFmap);
        } else {
            const uint64_t height =
                Min(uint64_t(Core::hoTile - 1) * problem.sH() + problem.dilatedKernelH(), uint64_t(problem.hi()));
            const uint64_t width =
                Min(uint64_t(Core::woTile - 1) * problem.sW() + problem.dilatedKernelW(), uint64_t(problem.wi()));
            // Keep the same physical guard reservation for the HW planner.
            constexpr uint64_t load3dPhysicalM = 128;
            aBytesPerPlane =
                CeilDiv(height * width, uint64_t{16}) * load3dPhysicalM * problem.cin0() * sizeof(ElementFmap);
        }
        using ArchTag = Arch::Ascend950;
        const uint64_t fullBias =
            CeilDiv(uint64_t(Config::CORE_N) * sizeof(ElementBias), uint64_t{BYTE_PER_C0}) * BYTE_PER_C0;
        const uint64_t tiledBias =
            CeilDiv(uint64_t(plan.nL0) * sizeof(ElementBias), uint64_t{BYTE_PER_C0}) * BYTE_PER_C0;
        const uint64_t reservedBias = tiledBias;
        plan.aStages = 1;
        plan.bStages = 1;
        // 先保留单缓冲和最小 Bias 空间，再按后续规则增加双缓冲。
        const uint64_t aPlaneBytes = aBytesPerPlane * plan.aStages;
        const uint64_t bPlaneBytes = uint64_t(planeK) * plan.nBL1 * sizeof(ElementFilter) * plan.bStages;
        if (aPlaneBytes == 0 || bPlaneBytes == 0 || reservedBias >= ArchTag::L1_SIZE)
            return plan;
        const uint64_t operandBudget = ArchTag::L1_SIZE - reservedBias;
        if (aPlaneBytes * plan.aKPlanes + bPlaneBytes * plan.bKPlanes > operandBudget) {
            // 容量不足时先为 B 保留一个合法分段，再取 A 上限，最后用剩余空间确定 B。
            const uint32_t minimumPlanes = Min(planes, planeAlignment);
            const uint64_t minimumBBytes = bPlaneBytes * minimumPlanes;
            if (minimumBBytes >= operandBudget)
                return plan;
            plan.aKPlanes = alignPlanes(Min(uint64_t(plan.aKPlanes), (operandBudget - minimumBBytes) / aPlaneBytes));
            if (plan.aKPlanes == 0)
                return plan;
            plan.bKPlanes =
                alignPlanes(Min(uint64_t(plan.bKPlanes), (operandBudget - aPlaneBytes * plan.aKPlanes) / bPlaneBytes));
            if (plan.bKPlanes == 0)
                return plan;
        }
        const uint64_t aBytes = aBytesPerPlane * plan.aKPlanes;
        const uint64_t bBytes = uint64_t(planeK) * plan.bKPlanes * plan.nBL1 * sizeof(ElementFilter);

        plan.error = "Derived D/M partition or task count is invalid.";
        ResolveTaskPartition(problem, plan, coreCount);
        const uint64_t spatial = uint64_t(problem.ho()) * problem.wo();
        const uint64_t nTiles = CeilDiv(uint64_t(problem.cout1()), uint64_t(Core::co1Tile));
        uint64_t singleCoreM = uint64_t(Core::hoTile) * Core::woTile;
        if constexpr (FLAT_M) {
            if (plan.dWork > problem.dout() || plan.mWork > CeilDiv(spatial, uint64_t{16}))
                return plan;
            singleCoreM = CeilDiv(spatial, uint64_t(plan.mWork));
            plan.taskCount = uint64_t(problem.batch()) * nTiles * plan.dWork * plan.mWork;
        } else {
            const uint64_t mTiles = CeilDiv(uint64_t(problem.ho()), uint64_t(Core::hoTile)) *
                                    CeilDiv(uint64_t(problem.wo()), uint64_t(Core::woTile));
            if (plan.dWork > problem.dout() || plan.mWork > mTiles)
                return plan;
            plan.taskCount = uint64_t(problem.batch()) * nTiles *
                             CeilDiv(uint64_t(problem.dout()), uint64_t(plan.dWork)) *
                             CeilDiv(mTiles, uint64_t(plan.mWork));
        }
        if (plan.taskCount == 0 || plan.taskCount > UINT32_MAX)
            return plan;
        const bool retainA = plan.aKPlanes == planes && plan.mAL1 >= singleCoreM && (FLAT_M || plan.mWork == 1);
        const bool retainB = plan.bKPlanes == planes && plan.nBL1 >= Config::CORE_N;
        plan.residency = retainA ?
                             (retainB ? Conv::Conv3dL1Residency::ResidentAB : Conv::Conv3dL1Residency::ResidentA) :
                             (retainB ? Conv::Conv3dL1Residency::ResidentB : Conv::Conv3dL1Residency::StreamAB);

        plan.error = "Derived buffers exceed L1, L0, bias or Load3D limits.";
        uint64_t operandBytes = aBytes * plan.aStages + bBytes * plan.bStages;
        if (operandBytes + reservedBias > ArchTag::L1_SIZE)
            return plan;
        const uint64_t mLoops = CeilDiv(singleCoreM, uint64_t(plan.mAL1));
        const uint64_t nLoops = CeilDiv(uint64_t(Min(Config::CORE_N, problem.cout())), uint64_t(plan.nBL1));
        const uint64_t aTraffic = aBytes * CeilDiv(uint64_t(planes), uint64_t(plan.aKPlanes)) * mLoops;
        const uint64_t bTraffic = bBytes * CeilDiv(uint64_t(planes), uint64_t(plan.bKPlanes)) * nLoops;
        auto addA = [&]() {
            if (!retainA && operandBytes + reservedBias + aBytes <= ArchTag::L1_SIZE) {
                plan.aStages = 2;
                operandBytes += aBytes;
            }
        };
        auto addB = [&]() {
            if (!retainB && operandBytes + reservedBias + bBytes <= ArchTag::L1_SIZE) {
                plan.bStages = 2;
                operandBytes += bBytes;
            }
        };
        if (aTraffic >= bTraffic) {
            addA();
            addB();
        } else {
            addB();
            addA();
        }
        plan.biasFullLoad = operandBytes + fullBias <= ArchTag::L1_SIZE;
        const uint64_t biasBytes = plan.biasFullLoad ? fullBias : tiledBias;
        const uint64_t l1Bytes = operandBytes + biasBytes;
        plan.iterateOrder = ResolveIterateOrder<ElementFmap, ElementFilter>(problem, plan, singleCoreM);
        constexpr uint32_t L0_OPERAND_STAGES = 2;
        const uint64_t l0ABytes = uint64_t(plan.mL0) * plan.kL0 * sizeof(ElementFmap) * L0_OPERAND_STAGES;
        const uint64_t l0BBytes = uint64_t(plan.kL0) * plan.nL0 * sizeof(ElementFilter) * L0_OPERAND_STAGES;
        const uint64_t l0CBytes = uint64_t(plan.mL0) * plan.nL0 * sizeof(ElementAccumulator);
        const uint64_t btBytes = uint64_t(plan.nL0) * sizeof(ElementAccumulator);
        if (l1Bytes > ArchTag::L1_SIZE || l0ABytes > ArchTag::L0A_SIZE || l0BBytes > ArchTag::L0B_SIZE ||
            l0CBytes > ArchTag::L0C_SIZE || btBytes > ArchTag::BIAS_SIZE ||
            uint64_t(plan.aKPlanes) * Conv3dNcdhwParams::N0 > Load3dLimits::MAX_L1_CHANNELS) {
            return plan;
        }
        plan.al1StageBytes = static_cast<uint32_t>(aBytes);
        plan.bl1StageBytes = static_cast<uint32_t>(bBytes);
        plan.biasBytes = static_cast<uint32_t>(biasBytes);
        plan.allocatedL1Bytes = static_cast<uint32_t>(l1Bytes);

        const auto last = [](uint32_t total, uint32_t tile) { return (total - 1) % tile + 1; };
        plan.kL0Loops = CeilDiv(totalK, plan.kL0);
        plan.kL0Tail = last(totalK, plan.kL0);
        plan.aSegments = CeilDiv(planes, plan.aKPlanes);
        plan.aKElements = plan.aKPlanes * planeK;
        plan.aSegmentL0Loops = CeilDiv(plan.aKElements, plan.kL0);
        plan.aKTailElements = last(totalK, plan.aKElements);
        plan.bSegments = CeilDiv(planes, plan.bKPlanes);
        plan.bKElements = plan.bKPlanes * planeK;
        plan.bSegmentL0Loops = CeilDiv(plan.bKElements, plan.kL0);
        plan.bKTailElements = last(totalK, plan.bKElements);
        plan.mAL1DivmL0 = CeilDiv(plan.mAL1, plan.mL0);
        plan.nBL1DivnL0 = CeilDiv(plan.nBL1, plan.nL0);
        plan.error = nullptr;
        plan.valid = true;
        return plan;
    }

private:
    static void ResolveTaskPartition(Conv3dNcdhwParams const& problem, Result& plan, uint32_t coreCount)
    {
        const uint64_t nTiles = CeilDiv(uint64_t(problem.cout1()), uint64_t(plan.coreTile.c1()));
        const uint64_t baseGroups = uint64_t(problem.batch()) * nTiles;
        const uint64_t spatial = uint64_t(problem.ho()) * problem.wo();
        const uint64_t maxM = CeilDiv(spatial, uint64_t{16});
        constexpr bool FLAT_M = Config::MODE == Conv3dMode::GeneralFlatM;
        if constexpr (FLAT_M) {
            const uint64_t waveGroups = Max(uint64_t{1}, uint64_t(coreCount) / Max(uint64_t{1}, baseGroups));
            const uint64_t limitD = Min(uint64_t(problem.dout()), waveGroups);
            const uint64_t beginD = 1;
            uint64_t bestWork = UINT64_MAX, bestPadding = UINT64_MAX, bestIdle = UINT64_MAX;
            for (uint64_t d = beginD; d <= limitD; ++d) {
                const uint64_t nonM = baseGroups * d;
                const uint64_t beginM = 1;
                const uint64_t limitM = Min(maxM, Max(uint64_t{1}, waveGroups / d));
                for (uint64_t m = beginM; m <= limitM; ++m) {
                    const uint64_t tasks = nonM * m;
                    const uint64_t idle = CeilDiv(tasks, uint64_t(coreCount)) * coreCount - tasks;
                    const uint64_t depth = CeilDiv(uint64_t(problem.dout()), d);
                    const uint64_t work = depth * CeilDiv(CeilDiv(spatial, m), uint64_t{16}) * 16;
                    const uint64_t padded = d * m * work;
                    const bool better =
                        work < bestWork || (work == bestWork && padded < bestPadding) ||
                        (work == bestWork && padded == bestPadding && idle < bestIdle) ||
                        (work == bestWork && padded == bestPadding && idle == bestIdle && d > plan.dWork);
                    if (better) {
                        bestWork = work;
                        bestPadding = padded;
                        bestIdle = idle;
                        plan.dWork = static_cast<uint32_t>(d);
                        plan.mWork = static_cast<uint32_t>(m);
                    }
                }
            }
        } else {
            const uint64_t mTiles = CeilDiv(uint64_t(problem.ho()), uint64_t(plan.coreTile.h())) *
                                    CeilDiv(uint64_t(problem.wo()), uint64_t(plan.coreTile.w()));
            plan.dWork = 1;
            plan.mWork = 1;
            const bool canReuseB = plan.bKPlanes == problem.kdcin1() && plan.nBL1 >= plan.coreTile.c1() * 16U;
            if (!canReuseB)
                return;
            constexpr uint64_t MAX_HW_D_GROUP = 4;
            constexpr uint64_t MAX_HW_M_GROUP = 8;
            constexpr uint64_t MIN_HW_TASK_WAVES = 2;
            const uint64_t limitD = Min(MAX_HW_D_GROUP, uint64_t(problem.dout()));
            const uint64_t limitM = Min(MAX_HW_M_GROUP, mTiles);
            uint64_t bestReuse = uint64_t(plan.dWork) * plan.mWork;
            for (uint64_t d = 1; d <= limitD; ++d) {
                for (uint64_t m = 1; m <= limitM; ++m) {
                    const uint64_t tasks = baseGroups * CeilDiv(uint64_t(problem.dout()), d) * CeilDiv(mTiles, m);
                    if (tasks >= uint64_t(coreCount) * MIN_HW_TASK_WAVES && d * m > bestReuse) {
                        bestReuse = d * m;
                        plan.dWork = static_cast<uint32_t>(d);
                        plan.mWork = static_cast<uint32_t>(m);
                    }
                }
            }
        }
    }

    template <class ElementFmap, class ElementFilter>
    static Conv::ConvIterateOrder ResolveIterateOrder(
        Conv3dNcdhwParams const& problem, Result const& plan, uint64_t singleCoreM)
    {
        if (plan.residency == Conv::Conv3dL1Residency::ResidentA)
            return Conv::ConvIterateOrder::NFirst;
        if (plan.residency == Conv::Conv3dL1Residency::ResidentB)
            return Conv::ConvIterateOrder::MFirst;
        constexpr bool FLAT_M = Config::MODE == Conv3dMode::GeneralFlatM;
        const uint64_t representativeM = Min(singleCoreM, uint64_t(plan.mAL1));
        uint64_t patchH, patchW, mLoads, dRegions, dTile;
        if constexpr (FLAT_M) {
            const uint64_t spatial = uint64_t(problem.ho()) * problem.wo();
            // 分别统计两种 M 组长度的搬运次数。
            const uint64_t baseM = spatial / plan.mWork;
            const uint64_t extraMGroups = spatial % plan.mWork;
            mLoads = (plan.mWork - extraMGroups) * CeilDiv(baseM, uint64_t(plan.mAL1)) +
                     extraMGroups * CeilDiv(baseM + 1, uint64_t(plan.mAL1));
            dRegions = plan.dWork;
            dTile = CeilDiv(uint64_t(problem.dout()), dRegions);
            const uint64_t rows =
                Min(CeilDiv(representativeM + problem.wo() - 1, uint64_t(problem.wo())), uint64_t(problem.ho()));
            patchH = Min((rows - 1) * problem.sH() + problem.dilatedKernelH(), uint64_t(problem.hi()));
            patchW = problem.wi();
        } else {
            const uint64_t tiles = CeilDiv(uint64_t(problem.ho()), uint64_t(plan.coreTile.h())) *
                                   CeilDiv(uint64_t(problem.wo()), uint64_t(plan.coreTile.w()));
            mLoads = tiles * CeilDiv(singleCoreM, uint64_t(plan.mAL1));
            dRegions = problem.dout();
            dTile = 1;
            patchH =
                Min(uint64_t(plan.coreTile.h() - 1) * problem.sH() + problem.dilatedKernelH(), uint64_t(problem.hi()));
            patchW =
                Min(uint64_t(plan.coreTile.w() - 1) * problem.sW() + problem.dilatedKernelW(), uint64_t(problem.wi()));
        }
        const uint64_t coreN = Config::CORE_N;
        const uint64_t nGroups =
            problem.cout() / coreN * CeilDiv(coreN, uint64_t(plan.nBL1)) +
            CeilDiv(CeilDiv(uint64_t(problem.cout()) % coreN, uint64_t{16}) * 16, uint64_t(plan.nBL1));
        const uint64_t aBytes = uint64_t(problem.kdcin1()) * patchH * patchW * problem.cin0() * sizeof(ElementFmap);
        const uint64_t bBytes =
            uint64_t(problem.alignCinKhKwKd()) * problem.cout1() * problem.cout0() * sizeof(ElementFilter);
        const uint64_t mRegions = uint64_t(problem.batch()) * dRegions * dTile * mLoads;
        const uint64_t nFirstBytes = aBytes * mRegions + bBytes * mRegions * nGroups;
        const uint64_t mFirstBytes = aBytes * mRegions * nGroups + bBytes * nGroups;
        return mFirstBytes < nFirstBytes ? Conv::ConvIterateOrder::MFirst : Conv::ConvIterateOrder::NFirst;
    }
};

} // namespace Conv3dExample

using namespace Catlass;
using Conv3dExample::Conv3dConfiguration;
using Conv3dExample::Conv3dMode;

namespace {

struct StaticTiling {
    // GeneralHw 的输出块高、宽，单位为输出空间点；GeneralFlatM 不使用，填写 0。
    static constexpr uint32_t OUTPUT_H = 0;
    static constexpr uint32_t OUTPUT_W = 0;
    // GeneralFlatM 将输出 H/W 展平后按 M 分块；GeneralHw 按二维 H/W 分块。
    static constexpr Conv3dMode MODE = Conv3dMode::GeneralFlatM;
    // 每个核心工作项的输出通道分块大小，单位为通道数；一般情况下与L1中N相同。
    static constexpr uint32_t CORE_N = 32;

    // ConvFmapL1Shape<M, Kd, Ci1>：M 为输入 L1 分块对应的输出空间点数。
    // 当前实现仅使用 Kd * Ci1，作为 AL1 每段的 K 平面数上限，统一填写 <M, 1, 上限>。
    // 此处的 Kd/Ci1 不要求分别等于实际卷积核深度或输入通道组数。
    // 一个 K 平面包含 Kh * Kw * 16 个规约元素；16 为 FP16/BF16 的通道分组大小。
    // 实际 K 平面数还会根据问题大小、L0K 对齐及 L1 容量约束派生。
    using FmapL1Tile = ConvFmapL1Shape<128, 1, 1>;

    // ConvFilterL1Shape<Kd, Ci1, N>：前两项乘积为 BL1 每段的 K 平面数上限，
    // 含义与 AL1 相同；N 为权重 L1 分块覆盖的输出通道数，统一填写 <1, 上限, N>。
    using FilterL1Tile = ConvFilterL1Shape<1, 1, 32>;

    // ConvL0Shape<M, K, N>：单个 L0 分块的输出空间点数、规约元素数、输出通道数。
    // 参数顺序为 M/K/N；这里的 K 是元素数，不是上面的 K 平面数。
    using L0Tile = ConvL0Shape<128, 16, 32>;
};

// GeneralHw 参考配置：
// static constexpr uint32_t OUTPUT_H = 16;
// static constexpr uint32_t OUTPUT_W = 32;
// static constexpr Conv3dMode MODE = Conv3dMode::GeneralHw;
// static constexpr uint32_t CORE_N = 128;
// using FmapL1Tile = ConvFmapL1Shape<512, 1, 4>;
// using FilterL1Tile = ConvFilterL1Shape<1, 4, 128>;
// using L0Tile = ConvL0Shape<512, 32, 128>;

constexpr uint32_t C0 = Conv3dNcdhwParams::N0;
using Conv3dExample::Load3dLimits;

struct Options {
    const std::string HELPER =
        "106_ascend950_conv3d batch cin di hi wi cout kd kh kw sD sH sW dD dH dW pD pH pW "
        "{float16|bfloat16} [device_id] [warmup] [iterations]";

    std::vector<uint32_t> fmap = {1, 16, 3, 8, 8};    // N、Cin、D、H、W
    std::vector<uint32_t> filter = {16, 16, 3, 3, 3}; // Cout、Cin、Kd、Kh、Kw
    std::vector<uint32_t> strides = {1, 1, 1};
    std::vector<uint32_t> dilations = {1, 1, 1};
    std::vector<uint32_t> pads = {1, 1, 1};
    std::string dtype = "float16";
    uint32_t deviceId = 0;
    uint32_t warmup = 5;
    uint32_t iterations = 20;

    static bool ParseUint(const char* text, uint32_t& value, bool allowZero = false)
    {
        if (text == nullptr || text[0] == '\0' || text[0] == '-') {
            return false;
        }
        errno = 0;
        char* end = nullptr;
        const unsigned long long parsed = std::strtoull(text, &end, 10);
        if (errno != 0 || *end != '\0' || parsed > std::numeric_limits<uint32_t>::max()) {
            return false;
        }
        value = static_cast<uint32_t>(parsed);
        return allowZero || value != 0;
    }

    bool Parse(int argc, const char** argv)
    {
        enum class ArgsIndex : uint32_t
        {
            BATCH_INDEX = 1,
            CIN_INDEX,
            DI_INDEX,
            HI_INDEX,
            WI_INDEX,
            COUT_INDEX,
            KD_INDEX,
            KH_INDEX,
            KW_INDEX,
            SD_INDEX,
            SH_INDEX,
            SW_INDEX,
            DD_INDEX,
            DH_INDEX,
            DW_INDEX,
            PD_INDEX,
            PH_INDEX,
            PW_INDEX,
            DTYPE_INDEX,
            DEVICE_ID_INDEX,
            WARMUP_INDEX,
            ITERATIONS_INDEX,
            ARGS_MAX
        };

        if (argc < static_cast<int>(ArgsIndex::DEVICE_ID_INDEX) || argc > static_cast<int>(ArgsIndex::ARGS_MAX)) {
            std::cerr << HELPER << std::endl;
            return false;
        }
        bool valid = true;
        valid &= ParseUint(argv[static_cast<uint32_t>(ArgsIndex::BATCH_INDEX)], fmap[0]);
        valid &= ParseUint(argv[static_cast<uint32_t>(ArgsIndex::CIN_INDEX)], fmap[1]);
        valid &= ParseUint(argv[static_cast<uint32_t>(ArgsIndex::DI_INDEX)], fmap[2]);
        valid &= ParseUint(argv[static_cast<uint32_t>(ArgsIndex::HI_INDEX)], fmap[3]);
        valid &= ParseUint(argv[static_cast<uint32_t>(ArgsIndex::WI_INDEX)], fmap[4]);
        valid &= ParseUint(argv[static_cast<uint32_t>(ArgsIndex::COUT_INDEX)], filter[0]);
        filter[1] = fmap[1];
        valid &= ParseUint(argv[static_cast<uint32_t>(ArgsIndex::KD_INDEX)], filter[2]);
        valid &= ParseUint(argv[static_cast<uint32_t>(ArgsIndex::KH_INDEX)], filter[3]);
        valid &= ParseUint(argv[static_cast<uint32_t>(ArgsIndex::KW_INDEX)], filter[4]);
        valid &= ParseUint(argv[static_cast<uint32_t>(ArgsIndex::SD_INDEX)], strides[0]);
        valid &= ParseUint(argv[static_cast<uint32_t>(ArgsIndex::SH_INDEX)], strides[1]);
        valid &= ParseUint(argv[static_cast<uint32_t>(ArgsIndex::SW_INDEX)], strides[2]);
        valid &= ParseUint(argv[static_cast<uint32_t>(ArgsIndex::DD_INDEX)], dilations[0]);
        valid &= ParseUint(argv[static_cast<uint32_t>(ArgsIndex::DH_INDEX)], dilations[1]);
        valid &= ParseUint(argv[static_cast<uint32_t>(ArgsIndex::DW_INDEX)], dilations[2]);
        valid &= ParseUint(argv[static_cast<uint32_t>(ArgsIndex::PD_INDEX)], pads[0], true);
        valid &= ParseUint(argv[static_cast<uint32_t>(ArgsIndex::PH_INDEX)], pads[1], true);
        valid &= ParseUint(argv[static_cast<uint32_t>(ArgsIndex::PW_INDEX)], pads[2], true);
        dtype = argv[static_cast<uint32_t>(ArgsIndex::DTYPE_INDEX)];
        valid &= dtype == "float16" || dtype == "bfloat16";
        if (argc > static_cast<int>(ArgsIndex::DEVICE_ID_INDEX)) {
            valid &= ParseUint(argv[static_cast<uint32_t>(ArgsIndex::DEVICE_ID_INDEX)], deviceId, true);
        }
        if (argc > static_cast<int>(ArgsIndex::WARMUP_INDEX)) {
            valid &= ParseUint(argv[static_cast<uint32_t>(ArgsIndex::WARMUP_INDEX)], warmup, true);
        }
        if (argc > static_cast<int>(ArgsIndex::ITERATIONS_INDEX)) {
            valid &= ParseUint(argv[static_cast<uint32_t>(ArgsIndex::ITERATIONS_INDEX)], iterations);
        }
        if (!valid) {
            std::cerr << "[ERROR] Invalid command-line argument.\n" << HELPER << std::endl;
        }
        return valid;
    }

    bool Validate() const
    {
        if (filter[1] != fmap[1]) {
            std::cerr << "[ERROR] NCDHW input and weight Cin must match." << std::endl;
            return false;
        }
        if (strides[1] > Load3dLimits::MAX_STRIDE_HW || strides[2] > Load3dLimits::MAX_STRIDE_HW ||
            dilations[1] > Load3dLimits::MAX_DILATION_HW || dilations[2] > Load3dLimits::MAX_DILATION_HW ||
            pads[1] > Load3dLimits::MAX_PADDING_HW || pads[2] > Load3dLimits::MAX_PADDING_HW) {
            std::cerr << "[ERROR] H/W stride, dilation or padding exceeds the Load3D limit." << std::endl;
            return false;
        }
        if (filter[3] > Load3dLimits::MAX_FILTER_HW || filter[4] > Load3dLimits::MAX_FILTER_HW ||
            static_cast<uint64_t>(filter[3]) * filter[4] * C0 > Load3dLimits::MAX_K_PER_PLANE) {
            std::cerr << "[ERROR] Filter H/W exceeds the Load3D limit." << std::endl;
            return false;
        }
        if (fmap[3] > Load3dLimits::MAX_L1_SPATIAL || fmap[4] > Load3dLimits::MAX_L1_SPATIAL ||
            fmap[1] > Load3dLimits::MAX_L1_CHANNELS / C0 * C0) {
            std::cerr << "[ERROR] Input tile exceeds the Load3D field width." << std::endl;
            return false;
        }
        return true;
    }
};

template <class Element>
bool WriteTensor(const std::string& path, const std::vector<Element>& tensor)
{
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        std::cerr << "Failed to open output dump: " << path << std::endl;
        return false;
    }
    output.write(reinterpret_cast<const char*>(tensor.data()), tensor.size() * sizeof(Element));
    if (!output) {
        std::cerr << "Failed to write output dump: " << path << std::endl;
        return false;
    }
    return true;
}

// 比较设备输出与 golden.bin 中的 CPU 参考结果。
template <class HostElement>
bool CheckResult(
    const std::vector<HostElement>& hostOut, const std::vector<float>& hostGolden,
    Conv3dNcdhwParams const& problemShape, double averageUs)
{
    const auto errors = golden::CompareData(hostOut, hostGolden, problemShape.kdc1khkw() * problemShape.cin0());
    std::cout << "CATLASS average time: " << averageUs << " us" << std::endl;
    std::cout << (errors.empty() ? "Compare success." : "Compare failed.") << std::endl;
    if (!errors.empty()) {
        std::cerr << "Error count: " << errors.size() << std::endl;
    }
    return errors.empty();
}

template <class Element, class HostElement, class ElementBias, uint32_t AStages, uint32_t BStages>
bool RunConv3d(
    const Options& options, Conv3dNcdhwParams const& problemShape,
    Conv3dConfiguration<StaticTiling>::Result const& tilePlan, uint32_t coreNum)
{
    // GM 缓冲按原始张量布局分配。
    const size_t lenFmap = static_cast<size_t>(problemShape.batch()) * problemShape.cin() * problemShape.di() *
                           problemShape.hi() * problemShape.wi();
    const size_t lenFilter = static_cast<size_t>(problemShape.cout()) * problemShape.cin() * problemShape.kd() *
                             problemShape.kh() * problemShape.kw();
    const size_t lenOut = static_cast<size_t>(problemShape.batch()) * problemShape.cout() * problemShape.dout() *
                          problemShape.ho() * problemShape.wo();
    const size_t sizeFmap = lenFmap * sizeof(HostElement);
    const size_t sizeFilter = lenFilter * sizeof(HostElement);
    const size_t sizeOut = lenOut * sizeof(HostElement);
    const size_t sizeBias = static_cast<size_t>(problemShape.cout()) * sizeof(ElementBias);

    std::vector<HostElement> hostFmap(lenFmap);
    std::vector<HostElement> hostFilter(lenFilter);
    std::vector<float> hostGolden(lenOut);
    std::vector<uint8_t> hostBias(sizeBias);
    if (!ReadFile("./data/fmap.bin", hostFmap.data(), sizeFmap) ||
        !ReadFile("./data/weight.bin", hostFilter.data(), sizeFilter) ||
        !ReadFile("./data/bias.bin", hostBias.data(), sizeBias) ||
        !ReadFile("./data/golden.bin", hostGolden.data(), lenOut * sizeof(float))) {
        return false;
    }

    aclrtStream stream{nullptr};
    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(options.deviceId));
    ACL_CHECK(aclrtCreateStream(&stream));

    uint8_t* deviceFmap = nullptr;
    uint8_t* deviceFilter = nullptr;
    uint8_t* deviceOut = nullptr;
    uint8_t* deviceBias = nullptr;
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceFmap), sizeFmap, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceFilter), sizeFilter, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceOut), sizeOut, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceBias), sizeBias, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(deviceFmap, sizeFmap, hostFmap.data(), sizeFmap, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(deviceFilter, sizeFilter, hostFilter.data(), sizeFilter, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(deviceBias, sizeBias, hostBias.data(), sizeBias, ACL_MEMCPY_HOST_TO_DEVICE));

    using namespace Catlass::Conv;
    using ArchTag = Arch::Ascend950;
    using CoreTileShape = typename Conv3dConfiguration<StaticTiling>::CoreTile;
    using FmapL1TileShape = typename StaticTiling::FmapL1Tile;
    using FilterL1TileShape = typename StaticTiling::FilterL1Tile;
    using L0TileShape = typename StaticTiling::L0Tile;

    static constexpr Conv3dDataflowMode CONFIG_DATAFLOW_MODE =
        StaticTiling::MODE == Conv3dMode::GeneralHw ? Conv3dDataflowMode::Hw : Conv3dDataflowMode::M;
    // Block 根据分块容量选择一个或两个实际 L0C 缓冲。
    using DispatchPolicy = Conv3dDispatchPolicy<
        ArchTag, CONFIG_DATAFLOW_MODE, Conv3dResidencyPolicy::Auto, AStages, BStages, 2, 2, 2, false,
        ConvIterateOrder::Auto>;
    static constexpr bool USE_M_DATAFLOW = DispatchPolicy::DATAFLOW_MODE == Conv3dDataflowMode::M;

    using FmapType = Gemm::GemmType<Element, layout::NCDHW>;
    using FilterType = Gemm::GemmType<Element, layout::NCDHWFilter>;
    using OutType = Gemm::GemmType<Element, layout::NCDHW>;
    using BiasType = Gemm::GemmType<ElementBias, layout::VectorLayout>;

    using TileCopy = Tile::Conv3dTileCopy<
        ArchTag, FmapType, FilterType, OutType, BiasType,
        USE_M_DATAFLOW ? Tile::Conv3dL1LoadMode::M : Tile::Conv3dL1LoadMode::Hw>;
    using TileMmad = Gemm::Tile::TileMmad<ArchTag, FmapType, FilterType, BiasType>;
    using BlockConv = Block::BlockConv3dAscend950<
        DispatchPolicy, CoreTileShape, FmapL1TileShape, FilterL1TileShape, L0TileShape, FmapType, FilterType, OutType,
        BiasType, TileCopy, TileMmad>;

    using BlockScheduler = std::conditional_t<
        StaticTiling::MODE == Conv3dMode::GeneralFlatM, Block::Conv3dMModeBlockSwizzle<4>,
        Block::Conv3dTileBlockSwizzle<3, 0, 8, 2, 4>>;

    using ConvKernel = ::Catlass::Conv::Kernel::Conv3dBiasAscend950<BlockConv, void, BlockScheduler>;
    using ConvAdapter = Conv::Device::DeviceConv<ConvKernel>;

    uint8_t* workspace = nullptr;
    double averageUs = 0.0;
    bool success = false;
    // 失败时退出执行段，统一释放本次分配的资源。
    do {
        typename BlockConv::Params blockParams;
        static_cast<Conv3dTileParams&>(blockParams) = static_cast<Conv3dTileParams const&>(tilePlan);
        blockParams.residency = tilePlan.residency;
        blockParams.iterateOrder = tilePlan.iterateOrder;
        typename ConvKernel::Arguments arguments{problemShape, deviceFmap,  deviceFilter,   deviceOut,
                                                 deviceBias,   blockParams, tilePlan.dWork, tilePlan.mWork};
        ConvAdapter convOp;
        if (convOp.CanImplement(arguments) != Status::kSuccess) {
            std::cerr << "[ERROR] Conv3D configuration cannot be implemented." << std::endl;
            break;
        }
        const uint32_t launchBlocks = static_cast<uint32_t>(Min(static_cast<uint64_t>(coreNum), tilePlan.taskCount));
        if (launchBlocks == 0) {
            std::cerr << "[ERROR] Conv3D Host tiling produced no work item." << std::endl;
            break;
        }
        const size_t workspaceSize = convOp.GetWorkspaceSize(arguments);
        if (workspaceSize != 0) {
            ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&workspace), workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
        }
        convOp.Initialize(arguments, workspace);
        for (uint32_t i = 0; i < options.warmup; ++i) {
            convOp(stream, launchBlocks);
        }
        if (const aclError error = aclrtSynchronizeStream(stream); error != ACL_ERROR_NONE) {
            std::cerr << "[ERROR] Conv3D stream synchronization failed: " << error << std::endl;
            break;
        }
        const auto begin = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < options.iterations; ++i) {
            convOp(stream, launchBlocks);
        }
        if (const aclError error = aclrtSynchronizeStream(stream); error != ACL_ERROR_NONE) {
            std::cerr << "[ERROR] Conv3D stream synchronization failed: " << error << std::endl;
            break;
        }
        const auto end = std::chrono::steady_clock::now();
        averageUs =
            std::chrono::duration<double, std::micro>(end - begin).count() / static_cast<double>(options.iterations);
        std::vector<HostElement> hostOut(lenOut);
        ACL_CHECK(aclrtMemcpy(hostOut.data(), sizeOut, deviceOut, sizeOut, ACL_MEMCPY_DEVICE_TO_HOST));
        bool outputSaved = true;
        if (const char* dumpPath = std::getenv("CATLASS_DUMP_OUTPUT"); dumpPath != nullptr) {
            outputSaved = WriteTensor(dumpPath, hostOut);
            if (outputSaved) {
                std::cout << "Output dump: " << dumpPath << std::endl;
            }
        }
        if (outputSaved) {
            success = CheckResult(hostOut, hostGolden, problemShape, averageUs);
        }
    } while (false);

    if (workspace != nullptr) {
        ACL_CHECK(aclrtFree(workspace));
    }
    ACL_CHECK(aclrtFree(deviceFmap));
    ACL_CHECK(aclrtFree(deviceFilter));
    ACL_CHECK(aclrtFree(deviceOut));
    ACL_CHECK(aclrtFree(deviceBias));
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(options.deviceId));
    ACL_CHECK(aclFinalize());
    return success;
}

template <class Element, class HostElement, class ElementBias>
bool Run(const Options& options)
{
    // 根据问题形状派生执行参数，再分派到对应的缓冲组合。
    Conv3dNcdhwParams problemShape;
    if (!Conv3dNcdhwParams::TryMakeConvCoordNcdhw(
            options.fmap.data(), options.filter.data(), options.pads.data(), options.strides.data(),
            options.dilations.data(), problemShape)) {
        std::cerr << "[ERROR] Invalid Conv3D output dimensions." << std::endl;
        return false;
    }

    const uint32_t coreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    const auto tilePlan = Conv3dConfiguration<StaticTiling>::Make<Element, Element, ElementBias>(problemShape, coreNum);
    if (!tilePlan.valid) {
        std::cerr << "[ERROR] " << tilePlan.error << std::endl;
        return false;
    }

    if (tilePlan.aStages == 1 && tilePlan.bStages == 1)
        return RunConv3d<Element, HostElement, ElementBias, 1, 1>(options, problemShape, tilePlan, coreNum);
    if (tilePlan.aStages == 1 && tilePlan.bStages == 2)
        return RunConv3d<Element, HostElement, ElementBias, 1, 2>(options, problemShape, tilePlan, coreNum);
    if (tilePlan.aStages == 2 && tilePlan.bStages == 1)
        return RunConv3d<Element, HostElement, ElementBias, 2, 1>(options, problemShape, tilePlan, coreNum);
    if (tilePlan.aStages == 2 && tilePlan.bStages == 2)
        return RunConv3d<Element, HostElement, ElementBias, 2, 2>(options, problemShape, tilePlan, coreNum);
    std::cerr << "[ERROR] Invalid L1 buffer stages." << std::endl;
    return false;
}

} // namespace

int main(int argc, const char** argv)
{
    Options options;
    if (!options.Parse(argc, argv) || !options.Validate()) {
        return 1;
    }
    if (options.dtype == "float16") {
        return Run<half, fp16_t, half>(options) ? 0 : 1;
    }
    return Run<bfloat16_t, bfloat16, float>(options) ? 0 : 1;
}
