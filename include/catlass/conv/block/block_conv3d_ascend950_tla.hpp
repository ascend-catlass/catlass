/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_CONV_BLOCK_BLOCK_CONV3D_ASCEND950_TLA_HPP
#define CATLASS_CONV_BLOCK_BLOCK_CONV3D_ASCEND950_TLA_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/conv_coord.hpp"
#include "catlass/conv/dispatch_policy.hpp"
#include "catlass/gemm/helper.hpp"
#include "catlass/conv/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"

namespace Catlass::Conv::Block {

// 每个缓冲阶段独立同步。就绪事件允许下一级读取，释放事件允许上一级覆写。
// 构造时发出初始可用事件，析构时等待各阶段释放。
//
// AL1/BL1：GM→L1 搬入后发 MTE2_MTE1，L1→L0 最后一次读取后发 MTE1_MTE2。
// ReleaseInputL1Buffer / ReleaseWeightL1Buffer 发出释放事件后设置标记。
// l1AReleasePublished / l1BReleasePublished 防止重复释放，等待释放事件后清除。
// 预取已等待释放，下一块沿用 prefetchedL1AListId，只等 MTE2_MTE1。
//
// L0A/L0B：AccumulateKTile 等 MTE1_M 后执行 MMAD，MMAD 用完操作数后发 M_MTE1。
//
// L0C（UnitFlag 关闭）：首次写入前由 AcquireOutputBuffer 等 FIX_M，搬入可先行。
// 普通归约、全 padding 和输入复用路径都通过该函数取得阶段，outputOwned 防止重复等待。
// operator() / RunChannelGroupsWithInputReuse 以 M_FIX 衔接累加与写回，
// 写回后发 FIX_M 并清除 outputOwned。L0C 的两个事件必须使用同一阶段的 l0CEventList。
//
// Bias 使用独立事件。Bias 可驻留 L1，BT 在首次 MMAD 使用后释放。

template <
    class DispatchPolicy_, class CoreTileShape_, class FmapL1TileShape_, class FilterL1TileShape_, class L0TileShape_,
    class FmapType_, class FilterType_, class OutType_, class BiasType_, class TileCopy_, class TileMmad_>
struct BlockConv3dAscend950 {
public:
    struct Params : Conv3dTileParams {
        Conv3dL1Residency residency = Conv3dL1Residency::StreamAB;
        ConvIterateOrder iterateOrder = ConvIterateOrder::Auto;
    };

    using DispatchPolicy = DispatchPolicy_;
    using ArchTag = typename DispatchPolicy::ArchTag;
    static_assert(std::is_same_v<ArchTag, Arch::Ascend950>, "This Block requires Ascend 950");
    using CoreTileShape = CoreTileShape_;
    using FmapL1TileShape = FmapL1TileShape_;
    using FilterL1TileShape = FilterL1TileShape_;
    using L0TileShape = L0TileShape_;
    using ElementFmap = typename FmapType_::Element;
    using LayoutFmap = typename FmapType_::Layout;
    using ElementFilter = typename FilterType_::Element;
    using LayoutFilter = typename FilterType_::Layout;
    using ElementAccumulator =
        typename Gemm::helper::ElementAccumulatorSelector<ElementFmap, ElementFilter>::ElementAccumulator;
    using ElementOut = typename OutType_::Element;
    using LayoutOut = typename OutType_::Layout;
    using ElementBias = typename BiasType_::Element;
    using LayoutBias = typename BiasType_::Layout;
    using TileMmad = TileMmad_;
    using CopyL1ToL0B = typename TileCopy_::CopyL1ToL0B;
    using CopyL1ToBT = typename TileCopy_::CopyL1ToBT;

    using LayoutFmapInL1 = layout::NDC1HWC0;
    using LayoutFilterInL1 = typename CopyL1ToL0B::LayoutSrc;
    using LayoutAInL0 = layout::zZ;
    using LayoutBInL0 = typename CopyL1ToL0B::LayoutDst;
    using LayoutCInL0 = layout::zN;
    static constexpr bool ENABLE_UNIT_FLAG = DispatchPolicy::ENABLE_UNIT_FLAG;
    static constexpr uint32_t L1A_STAGES = DispatchPolicy::L1A_STAGES;
    static constexpr uint32_t L1B_STAGES = DispatchPolicy::L1B_STAGES;
    static constexpr uint32_t L0A_STAGES = DispatchPolicy::L0A_STAGES;
    static constexpr uint32_t L0B_STAGES = DispatchPolicy::L0B_STAGES;
    static constexpr uint32_t L0C_STAGES = DispatchPolicy::L0C_STAGES;

    static constexpr uint32_t BLOCK_L0_M = 16;
    static constexpr uint32_t BLOCK_L0_N = 16;
    static constexpr uint32_t PAD_SIZE = 4;
    static constexpr uint32_t PAD_IDX_T = 2;
    static constexpr uint32_t PAD_IDX_B = 3;
    static constexpr uint32_t PAD_IDX_L = 0;
    static constexpr uint32_t PAD_IDX_R = 1;
    static constexpr bool IS_FIXED_OUTPUT_TILE = CoreTileShape::IS_FIXED_OUTPUT_TILE;
    static constexpr bool ENABLE_AL1_PERSISTENT_N = L1A_STAGES == 2 && L0C_STAGES > 1;

    static_assert(IS_FIXED_OUTPUT_TILE, "This Block requires fixed NCDHW output tiles");
    static_assert(
        TileCopy_::USE_M_MODE == (DispatchPolicy::DATAFLOW_MODE == Conv3dDataflowMode::M),
        "Conv3D dispatch policy and TileCopy dataflow must match");

    // 检查各级双缓冲的阶段数与配置约束
    static_assert(L0C_STAGES == 1 || L0C_STAGES == 2, "L0C PingPong stages must be 1 or 2!");
    static_assert(
        L0C_STAGES == 1 || !ENABLE_UNIT_FLAG, "Conv3D L0C ping-pong currently uses explicit M/Fixpipe events");
    static_assert(L0A_STAGES == 2, "L0A PingPong must be 2!");
    static_assert(L0B_STAGES == 2, "L0B PingPong must be 2!");
    static_assert(L1A_STAGES == 1 || L1A_STAGES == 2, "L1A stages must be 1 or 2!");
    static_assert(L1B_STAGES == 1 || L1B_STAGES == 2, "L1B stages must be 1 or 2!");

    CATLASS_HOST_DEVICE
    static uint32_t GetOutputBufferCount(Params const& plan)
    {
        const uint64_t bytes = uint64_t(plan.mL0) * plan.nL0 * sizeof(ElementAccumulator);
        return L0C_STAGES == 2 && bytes <= ArchTag::L0C_SIZE / 2 ? 2 : 1;
    }

    CATLASS_HOST_DEVICE
    static bool CanImplement(Conv3dNcdhwParams const& problem, Params const& tilePlan)
    {
        constexpr uint32_t C0 = 16;
        using Load3dLimits = Conv3dLoad3dLimits;

        if (problem.batch() == 0 || problem.cin() == 0 || problem.cout() == 0 || problem.di() == 0 ||
            problem.hi() == 0 || problem.wi() == 0 || problem.kd() == 0 || problem.kh() == 0 || problem.kw() == 0 ||
            problem.sD() == 0 || problem.sH() == 0 || problem.sW() == 0 || problem.dD() == 0 || problem.dH() == 0 ||
            problem.dW() == 0 || problem.cin0() != C0 || problem.n0() != C0 || problem.cout0() != C0 ||
            problem.cin1() != CeilDiv(problem.cin(), C0) || problem.cout1() != CeilDiv(problem.cout(), C0)) {
            return false;
        }

        const uint64_t paddedD = static_cast<uint64_t>(problem.di()) + 2ULL * problem.padhead();
        const uint64_t paddedH = static_cast<uint64_t>(problem.hi()) + 2ULL * problem.padtop();
        const uint64_t paddedW = static_cast<uint64_t>(problem.wi()) + 2ULL * problem.padleft();
        if (paddedD < problem.dilatedKernelD() || paddedH < problem.dilatedKernelH() ||
            paddedW < problem.dilatedKernelW() ||
            problem.dout() != (paddedD - problem.dilatedKernelD()) / problem.sD() + 1 ||
            problem.ho() != (paddedH - problem.dilatedKernelH()) / problem.sH() + 1 ||
            problem.wo() != (paddedW - problem.dilatedKernelW()) / problem.sW() + 1) {
            return false;
        }

        if (problem.sH() > Load3dLimits::MAX_STRIDE_HW || problem.sW() > Load3dLimits::MAX_STRIDE_HW ||
            problem.dH() > Load3dLimits::MAX_DILATION_HW || problem.dW() > Load3dLimits::MAX_DILATION_HW ||
            problem.padtop() > Load3dLimits::MAX_PADDING_HW || problem.padleft() > Load3dLimits::MAX_PADDING_HW ||
            problem.kh() > Load3dLimits::MAX_FILTER_HW || problem.kw() > Load3dLimits::MAX_FILTER_HW ||
            static_cast<uint64_t>(problem.khkwcin0()) > Load3dLimits::MAX_K_PER_PLANE ||
            static_cast<uint64_t>(tilePlan.aKPlanes) * problem.cin0() > Load3dLimits::MAX_L1_CHANNELS) {
            return false;
        }

        if constexpr (TileCopy_::USE_M_MODE) {
            if (!IS_FIXED_OUTPUT_TILE) {
                return false;
            }
        }
        if constexpr (TileCopy_::PRESERVE_DEPTH_CHANNEL) {
            if (tilePlan.aKPlanes != problem.cin1() || tilePlan.bKPlanes != problem.kdcin1()) {
                return false;
            }
        }
        if (tilePlan.coreTile.n() != 1 || tilePlan.coreTile.d() == 0 || tilePlan.coreTile.c1() == 0 ||
            tilePlan.coreTile.h() == 0 || tilePlan.coreTile.w() == 0 || tilePlan.mAL1 == 0 || tilePlan.aKPlanes == 0 ||
            tilePlan.bKPlanes == 0 || tilePlan.nBL1 == 0 || tilePlan.mL0 == 0 || tilePlan.kL0 == 0 ||
            tilePlan.nL0 == 0 || tilePlan.kL0Loops == 0 || tilePlan.aSegments == 0 || tilePlan.aSegmentL0Loops == 0 ||
            tilePlan.bSegments == 0 || tilePlan.bSegmentL0Loops == 0 || tilePlan.mAL1DivmL0 == 0 ||
            tilePlan.nBL1DivnL0 == 0) {
            return false;
        }

        const uint64_t l0ABytes = static_cast<uint64_t>(tilePlan.mL0) * tilePlan.kL0 * sizeof(ElementFmap) * L0A_STAGES;
        const uint64_t l0BBytes =
            static_cast<uint64_t>(tilePlan.kL0) * tilePlan.nL0 * sizeof(ElementFilter) * L0B_STAGES;
        const uint64_t l0CBytes = static_cast<uint64_t>(tilePlan.mL0) * tilePlan.nL0 * sizeof(ElementAccumulator) *
                                  GetOutputBufferCount(tilePlan);
        const uint64_t allocatedL1Bytes = static_cast<uint64_t>(tilePlan.al1StageBytes) * L1A_STAGES +
                                          static_cast<uint64_t>(tilePlan.bl1StageBytes) * L1B_STAGES +
                                          tilePlan.biasBytes;
        const uint64_t minimumBiasBytes =
            tilePlan.biasBytes == 0 ? 0 :
                                      RoundUp<BYTE_PER_C0>(static_cast<uint64_t>(tilePlan.nL0) * sizeof(ElementBias));
        const uint64_t fullBiasBytes =
            RoundUp<BYTE_PER_C0>(static_cast<uint64_t>(tilePlan.coreTile.c1()) * problem.cout0() * sizeof(ElementBias));
        const bool aSegmentAligned =
            tilePlan.aKPlanes >= problem.kdcin1() ||
            (static_cast<uint64_t>(tilePlan.aKPlanes) * problem.khkwcin0()) % tilePlan.kL0 == 0;
        const bool bSegmentAligned =
            tilePlan.bKPlanes >= problem.kdcin1() ||
            (static_cast<uint64_t>(tilePlan.bKPlanes) * problem.khkwcin0()) % tilePlan.kL0 == 0;
        return tilePlan.mAL1 % tilePlan.mL0 == 0 && tilePlan.nBL1 % tilePlan.nL0 == 0 &&
               tilePlan.mAL1 % BLOCK_L0_M == 0 && tilePlan.mL0 % BLOCK_L0_M == 0 && tilePlan.kL0 % BLOCK_L0_N == 0 &&
               tilePlan.nBL1 % BLOCK_L0_N == 0 && tilePlan.nL0 % BLOCK_L0_N == 0 && aSegmentAligned &&
               bSegmentAligned && allocatedL1Bytes == tilePlan.allocatedL1Bytes &&
               tilePlan.biasBytes >= minimumBiasBytes &&
               (!tilePlan.biasFullLoad || tilePlan.biasBytes >= fullBiasBytes) &&
               allocatedL1Bytes <= ArchTag::L1_SIZE && l0ABytes <= ArchTag::L0A_SIZE && l0BBytes <= ArchTag::L0B_SIZE &&
               l0CBytes <= ArchTag::L0C_SIZE && tilePlan.nL0 * sizeof(ElementAccumulator) <= ArchTag::BIAS_SIZE;
    }

    /// 每个 Block 实例只绑定一次核内缓冲并初始化流水事件。
    CATLASS_DEVICE
    BlockConv3dAscend950(
        Arch::Resource<ArchTag>& resource, Conv3dNcdhwParams const& conv3dParams_, Params const& tilePlan_,
        uint32_t l1BufAddrStart = 0)
        : conv3dParams(conv3dParams_), tilePlan(tilePlan_)
    {
        // K 循环参数由问题形状和 Host 分块方案决定。
        // 同一 Block 实例在一个 AI Core 上处理多个输出任务，因此这些不变量只在构造时计算一次。
        activeL0CStages = GetOutputBufferCount(tilePlan);
        InitKLoopState();
        uint32_t bl1Spacesize = tilePlan.bl1StageBytes;
        uint32_t al1Spacesize = tilePlan.al1StageBytes;
        uint32_t l0ASpacesize = tilePlan.mL0 * tilePlan.kL0 * sizeof(ElementFmap);
        uint32_t l0BSpacesize = tilePlan.kL0 * tilePlan.nL0 * sizeof(ElementFilter);
        uint32_t l0CSpacesize = tilePlan.mL0 * tilePlan.nL0 * sizeof(ElementAccumulator);

        for (uint32_t i = 0; i < L0A_STAGES; i++) {
            l0ATensorList[i] = resource.l0ABuf.template GetBufferByByte<ElementFmap>(l0ASpacesize * i);
            l0AEventList[i] = i;
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[i]);
        }
        for (uint32_t i = 0; i < L0B_STAGES; i++) {
            l0BTensorList[i] = resource.l0BBuf.template GetBufferByByte<ElementFilter>(l0BSpacesize * i);
            l0BEventList[i] = i + L0A_STAGES;
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[i]);
        }
        for (uint32_t i = 0; i < activeL0CStages; i++) {
            l0CTensorList[i] = resource.l0CBuf.template GetBufferByByte<ElementAccumulator>(l0CSpacesize * i);
            l0CEventList[i] = i;
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CEventList[i]);
        }

        uint32_t l1AOffset = l1BufAddrStart;
        for (uint32_t i = 0; i < L1A_STAGES; i++) {
            l1ATensorList[i] = resource.l1Buf.template GetBufferByByte<ElementFmap>(l1AOffset + al1Spacesize * i);
            l1AEventList[i] = i;
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[i]);
            l1AReleasePublished[i] = true;
        }
        uint32_t l1BOffset = l1BufAddrStart + al1Spacesize * L1A_STAGES;
        for (uint32_t i = 0; i < L1B_STAGES; i++) {
            l1BTensorList[i] = resource.l1Buf.template GetBufferByByte<ElementFilter>(l1BOffset + bl1Spacesize * i);
            l1BEventList[i] = i + L1A_STAGES;
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[i]);
            l1BReleasePublished[i] = true;
        }
        uint32_t l1BiasOffset = l1BufAddrStart + al1Spacesize * L1A_STAGES + bl1Spacesize * L1B_STAGES;
        l1BiasTensor = resource.l1Buf.template GetBufferByByte<ElementBias>(l1BiasOffset);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(L1A_STAGES + L1B_STAGES);
        l0BiasTensor = resource.btBuf.template GetBufferByByte<ElementAccumulator>(0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(L0A_STAGES + L0B_STAGES);
    }

    CATLASS_DEVICE
    ~BlockConv3dAscend950()
    {
        // 仅等待本 Block 管理的物理缓冲阶段完成。
        // 通过各阶段事件完成 MTE1/M、M/Fixpipe 和 MTE1/MTE2 同步，避免 PIPE_ALL 串行化无关流水。
        for (uint32_t i = 0; i < L0A_STAGES; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[i]);
        }
        for (uint32_t i = 0; i < L0B_STAGES; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[i]);
        }
        for (uint32_t i = 0; i < activeL0CStages; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CEventList[i]);
        }
        for (uint32_t i = 0; i < L1A_STAGES; i++) {
            ReleaseInputL1Buffer(i);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[i]);
        }
        for (uint32_t i = 0; i < L1B_STAGES; i++) {
            ReleaseWeightL1Buffer(i);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[i]);
        }
        ReleaseBiasBuffer();
        ReleaseBiasL1Buffer();
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(L1A_STAGES + L1B_STAGES);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(L0A_STAGES + L0B_STAGES);
    }

    /// 完成一个工作项：输入指针位于当前 batch 起点，权重、输出和 bias 指针已偏移到当前任务。
    CATLASS_DEVICE
    void operator()(
        AscendC::GlobalTensor<ElementFmap> const& fmapGm, LayoutFmap const& layoutFmap,
        AscendC::GlobalTensor<ElementFilter> const& filterGm, LayoutFilter const& layoutFilter,
        AscendC::GlobalTensor<ElementOut> const& outGm, LayoutOut const& layoutOut,
        AscendC::GlobalTensor<ElementBias> const& biasGm, Conv3dOutputCoord const& actualTile,
        Conv3dOutputCoord const& dimStart, bool prefetchNext = false,
        Conv3dOutputCoord const& nextActual = Conv3dOutputCoord{},
        Conv3dOutputCoord const& nextStart = Conv3dOutputCoord{})
    {
        // 初始化当前工作项；保留上一工作项留下的驻留数据和缓冲区所有权。
        const bool reusePersistentOperands =
            previousWeightsValid && previousCStart == dimStart.c1() && previousCCount == actualTile.c1();
        InitOutputTileState(actualTile, dimStart);
        PrepareTaskBias(biasGm, tiledParams.actualC, reusePersistentOperands);
        // 输入驻留路径交错计算多个 N 块，其 K/N 遍历由专用函数维护。
        const bool useAl1PersistentN = CanReuseInputAcrossChannelGroups(actualTile);
        if constexpr (ENABLE_AL1_PERSISTENT_N) {
            if (useAl1PersistentN) {
                RunChannelGroupsWithInputReuse(
                    fmapGm, layoutFmap, filterGm, layoutFilter, outGm, layoutOut, biasGm, actualTile);
            }
        }
        if (!useAl1PersistentN) {
            InitOutputTraversal(actualTile, dimStart, reusePersistentOperands, prefetchNext, nextActual, nextStart);
            while (OutputIterator::Next(iterParams, tilePlan, conv3dParams.wo())) {
                if (forceReloadBL1) {
                    iterParams.loadBL1Flag = true;
                    forceReloadBL1 = false;
                }
                // M 表示输出空间位置，N 表示输出通道；尾块保留实际长度，L0 尺寸另行对齐。
                uint32_t n =
                    (iterParams.nBL1Iter == iterParams.maxNBL1Iter && iterParams.nBL0Iter == iterParams.maxNL0Iter) ?
                        iterParams.nL0Tail :
                        tilePlan.nL0;
                uint32_t m =
                    (iterParams.mAL1Iter == iterParams.maxMAL1Iter && iterParams.mAL0Iter == iterParams.maxML0Iter) ?
                        iterParams.mAL0Tail :
                        tilePlan.mL0;

                tileParams.l0CurrentM = CeilDiv(m, BLOCK_L0_M) * BLOCK_L0_M;
                tileParams.l0ActualM = m;
                tileParams.l0CurrentN = CeilDiv(n, BLOCK_L0_N) * BLOCK_L0_N;

                const uint32_t biasOffset = iterParams.nBL1Iter * tilePlan.nBL1 + iterParams.nBL0Iter * tilePlan.nL0;
                SetOutputTileBias(biasGm, biasOffset, n, tileParams.l0CurrentN);

                // HW 和 Flat-M 均在首次有效 MMAD 前获取 L0C 所有权。
                // 此处只重置当前输出块的累加标记，让输入和权重搬运先行。
                l0CTileStateList[l0CListId].hasMmad = false;

                // 按既定策略完成整个 K 归约：A/B 独立分段、输入双缓冲或普通流水。
                if (iterParams.preloadABL1IndependentDbFlag) {
                    RunKLoopWithIndependentPrefetch(fmapGm, layoutFmap, filterGm, layoutFilter);
                } else if (iterParams.preloadAL1DbFlag) {
                    RunKLoopWithInputPrefetch(fmapGm, layoutFmap, filterGm, layoutFilter);
                } else {
                    RunKLoop(fmapGm, layoutFmap, filterGm, layoutFilter);
                }
                // 若整个感受野均为 padding，没有执行 MMAD，也必须生成正确的零值或 bias 输出。
                if (!l0CTileStateList[l0CListId].hasMmad)
                    InitializeFullyPaddedOutput();
                if constexpr (IS_FIXED_OUTPUT_TILE) {
                    if constexpr (L1A_STAGES == 2) {
                        // 先预取当前工作项内的下一输出块；到达末尾后再尝试预取下一工作项。
                        bool prefetchedInternal = TryPrefetchNextInputTile(fmapGm, layoutFmap);
                        if (!prefetchedInternal && prefetchNextOutputTile && !OutputIterator::HasNext(iterParams)) {
                            // MTE1 已释放对应 AL1 缓冲，此时可启动下一块的 MTE2 搬运。
                            // 预取临时切换几何参数，随后恢复当前块的写回位置。
                            auto currentTiledParams = tiledParams;
                            uint32_t currentDOutIter = iterParams.dOutIter;
                            PrefetchInputForOutputTile(fmapGm, layoutFmap, nextActualTile, nextDimStart);
                            tiledParams = currentTiledParams;
                            iterParams.dOutIter = currentDOutIter;
                            prefetchNextOutputTile = false;
                        }
                    }
                }
                // 计算当前输出块的 GM 位置，完成写回同步，再切换 L0C 阶段。
                iterParams.kIter = 0;
                auto layoutCInL0 = LayoutCInL0::MakeLayoutInL0C(MakeCoord(m, n));
                LayoutOut layoutOutGm = layoutOut.GetTileLayout(MakeCoord(
                    (uint32_t)1, conv3dParams.dout(), conv3dParams.cout1(), conv3dParams.ho(), conv3dParams.wo(),
                    conv3dParams.cout0()));
                uint32_t cout1L1Idx =
                    (tilePlan.nBL1 * iterParams.nBL1Iter + tilePlan.nL0 * iterParams.nBL0Iter) / conv3dParams.cout0();
                uint32_t howoIdx = tilePlan.mAL1 * iterParams.mAL1Iter + tilePlan.mL0 * iterParams.mAL0Iter;
                Conv3d6HdCoord gmTileOutOffset{0, iterParams.dOutIter, cout1L1Idx, howoIdx};
                auto gmTileOut = outGm[layoutOut.GetOffset(gmTileOutOffset)];
                if constexpr (!ENABLE_UNIT_FLAG) {
                    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(l0CEventList[l0CListId]);
                    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(l0CEventList[l0CListId]);
                    if constexpr (IS_FIXED_OUTPUT_TILE) {
                        if constexpr (TileCopy_::USE_M_MODE) {
                            StoreOutputToGm(gmTileOut, l0CTensorList[l0CListId], layoutOutGm, layoutCInL0, 1, m);
                        } else {
                            StoreOutputToGm(
                                gmTileOut, l0CTensorList[l0CListId], layoutOutGm, layoutCInL0, tiledParams.actualH,
                                tiledParams.actualW);
                        }
                    } else {
                        static_assert(
                            DEPENDENT_FALSE<TileCopy_>, "This Conv3D copy policy requires fixed NCDHW tiles.");
                    }
                    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CEventList[l0CListId]);
                    outputOwned[l0CListId] = false;
                    l0CListId = l0CListId + 1 < activeL0CStages ? l0CListId + 1 : 0;
                } else {
                    if constexpr (IS_FIXED_OUTPUT_TILE) {
                        if constexpr (TileCopy_::USE_M_MODE) {
                            StoreOutputToGm(gmTileOut, l0CTensorList[l0CListId], layoutOutGm, layoutCInL0, 1, m, 0b11);
                        } else {
                            StoreOutputToGm(
                                gmTileOut, l0CTensorList[l0CListId], layoutOutGm, layoutCInL0, tiledParams.actualH,
                                tiledParams.actualW, 0b11);
                        }
                    } else {
                        static_assert(
                            DEPENDENT_FALSE<TileCopy_>, "This Conv3D copy policy requires fixed NCDHW tiles.");
                    }
                }
            }
            iterParams.isFirstIterate = true;
            iterParams.nBL0Iter = 0;
            iterParams.nBL1Iter = 0;
        }
        // 仅当整个 K/N 权重窗口都驻留在 BL1 时，下一工作项才可复用。
        previousWeightsValid = tilePlan.bSegments == 1 && actualTile.c1() * conv3dParams.cout0() <= tilePlan.nBL1;
        previousCStart = dimStart.c1();
        previousCCount = actualTile.c1();
    }

protected:
    struct OutputIterator {
        template <class State, class TilePlan>
        CATLASS_HOST_DEVICE static bool Next(State& iterParams, TilePlan const& tilePlan, uint32_t outputWidth)
        {
            // 首次迭代时重新初始化当前工作项的遍历参数。
            if (iterParams.isFirstIterate) {
                iterParams.nBL0Iter = 0;
                iterParams.mAL0Iter = 0;
                iterParams.mAL1Iter = 0;
                iterParams.nBL1Iter = 0;
                iterParams.dOutIter = 0;
                iterParams.loadAL1Flag = true;
                iterParams.loadBL1Flag = !iterParams.reuseFilterOnFirstIterate;
                iterParams.loadAL0Flag = true;
                iterParams.loadBL0Flag = true;
                iterParams.isFirstIterate = false;
                iterParams.reuseFilterOnFirstIterate = false;
                if (tilePlan.mL0 % outputWidth == 0) {
                    iterParams.mL0IsDivisibleByWo = true;
                }
            } else if (!Advance(iterParams)) {
                return false;
            }
            // 按当前 L1 块的实际大小更新内部 L0 循环次数。
            iterParams.l12l0LoopM = iterParams.mAL1Iter == iterParams.maxMAL1Iter ?
                                        CeilDiv(iterParams.mAL1Tail, tilePlan.mL0) :
                                        iterParams.mAL1DivmL0;
            iterParams.maxML0Iter = iterParams.l12l0LoopM - 1;
            iterParams.l12l0LoopN = iterParams.nBL1Iter == iterParams.maxNBL1Iter ?
                                        CeilDiv(iterParams.nBL1Tail, tilePlan.nL0) :
                                        iterParams.nBL1DivnL0;
            iterParams.maxNL0Iter = iterParams.l12l0LoopN - 1;
            return true;
        }

        // 使用与 Next 相同的状态转移检查后继，不修改实际运行状态。
        // 只有当前工作项的所有内部输出块完成后，才允许跨工作项预取。
        template <class State>
        CATLASS_HOST_DEVICE static bool HasNext(State const& iterParams)
        {
            State next = iterParams;
            return Advance(next);
        }

        template <class State>
        CATLASS_HOST_DEVICE static bool Advance(State& iterParams)
        {
            return iterParams.iterateMFirst ? IterateMFirst(iterParams) : IterateNFirst(iterParams);
        }

        template <class State>
        CATLASS_HOST_DEVICE static bool IterateNFirst(State& iterParams)
        {
            // 先遍历 N，再推进 M。
            iterParams.nBL0Iter++;
            if (iterParams.nBL0Iter == iterParams.l12l0LoopN) {
                iterParams.nBL0Iter = 0;
                iterParams.mAL0Iter++;
            }
            if (iterParams.mAL0Iter == iterParams.l12l0LoopM) {
                iterParams.mAL0Iter = 0;
                iterParams.nBL1Iter++;
                iterParams.loadBL1Flag = true;
            }
            if (iterParams.nBL1Iter == iterParams.ddr2l1LoopN) {
                iterParams.nBL1Iter = 0;
                iterParams.mAL1Iter++;
                iterParams.loadAL1Flag = true;
            }
            if (iterParams.mAL1Iter == iterParams.ddr2l1LoopM) {
                iterParams.mAL1Iter = 0;
                iterParams.dOutIter++;
            }
            if (iterParams.dOutIter == iterParams.ddr2l1LoopD) {
                return false;
            }
            return true;
        }

        template <class State>
        CATLASS_HOST_DEVICE static bool IterateMFirst(State& iterParams)
        {
            // M 优先的遍历顺序：M-L0 → N-L0 → M-L1 → D → N-L1。
            // 同一 N 分段的所有 M/D 块计算期间，权重保持驻留在 BL1。
            ++iterParams.mAL0Iter;
            if (iterParams.mAL0Iter == iterParams.l12l0LoopM) {
                iterParams.mAL0Iter = 0;
                ++iterParams.nBL0Iter;
            }
            if (iterParams.nBL0Iter == iterParams.l12l0LoopN) {
                iterParams.nBL0Iter = 0;
                ++iterParams.mAL1Iter;
                iterParams.loadAL1Flag = true;
            }
            if (iterParams.mAL1Iter == iterParams.ddr2l1LoopM) {
                iterParams.mAL1Iter = 0;
                ++iterParams.dOutIter;
            }
            if (iterParams.dOutIter == iterParams.ddr2l1LoopD) {
                iterParams.dOutIter = 0;
                ++iterParams.nBL1Iter;
                iterParams.loadBL1Flag = true;
            }
            return iterParams.nBL1Iter != iterParams.ddr2l1LoopN;
        }
    };

    struct IterParams {
        uint8_t isFirstIterate = true;
        uint8_t loadAL1Flag = true;
        uint8_t loadBL1Flag = true;
        uint8_t loadAL0Flag = true;
        uint8_t loadBL0Flag = true;
        uint8_t kAL1fullload = false;
        uint8_t kBL1fullload = false;
        Conv3dL1Residency l1Residency = Conv3dL1Residency::StreamAB;
        uint8_t preloadAL1DbFlag = false;
        uint8_t preloadABL1IndependentDbFlag = false;
        uint8_t mL0IsDivisibleByWo = false;
        uint8_t reuseFilterOnFirstIterate = false;
        uint8_t iterateMFirst = false;

        uint8_t isGroupOptDimTail = false;

        uint32_t kAL1Iter = 0;
        uint32_t kBL1Iter = 0;
        uint32_t mAL1Iter = 0;
        uint32_t nBL1Iter = 0;
        uint32_t dOutIter = 0;
        uint32_t kIter = 0;
        uint32_t kAL0Iter = 0;
        uint32_t kBL0Iter = 0;
        uint32_t mAL0Iter = 0;
        uint32_t nBL0Iter = 0;
        uint32_t groupOptIter = 0;

        uint32_t maxKAL1Iter = 0;
        uint32_t maxMAL1Iter = 0;
        uint32_t maxNBL1Iter = 0;
        uint32_t maxKBL1Iter = 0;
        uint32_t maxNL0Iter = 0;
        uint32_t maxML0Iter = 0;
        uint32_t maxKL0Iter = 0;
        uint32_t maxDOutIter = 0;
        uint32_t maxGroupOptIter = 0;

        uint32_t ddr2l1LoopM = 0;
        uint32_t ddr2l1LoopN = 0;
        uint32_t l12l0LoopN = 0;
        uint32_t ddr2l1LoopD = 0;
        uint32_t l12l0LoopM = 0;
        uint32_t ddr2l0LoopK = 0;

        uint32_t kL0Tail = 0;
        uint32_t kAL1Tail = 0;
        uint32_t kBL1Tail = 0;
        uint32_t mAL1Tail = 0;
        uint32_t mAL0Tail = 0;
        uint32_t nL0Tail = 0;
        uint32_t nBL1Tail = 0;
        uint32_t multiKAL1 = 1;
        uint32_t multiKBL1 = 1;

        uint32_t hwStartPos = 0;
        uint32_t diStartPos = 0;

        uint32_t orgCoAlignK0 = 0;
        uint32_t orgCoAlignN0 = 0;
        uint32_t nBL1TailAlign = 0;
        uint32_t mAL1DivmL0 = 0;
        uint32_t nBL1DivnL0 = 0;

        CATLASS_DEVICE
        IterParams() = default;
    };

    struct TileParams {
        uint32_t l0CurrentM = 0;
        uint32_t l0ActualM = 0;
        uint32_t l0CurrentN = 0;
        uint32_t l0NumN = 0;

        CATLASS_DEVICE
        TileParams() = default;
    };

    struct TiledParams {
        uint32_t outputD = 0;
        uint32_t outputH = 0;
        uint32_t outputW = 0;
        uint32_t actualH = 0;
        uint32_t actualW = 0;
        uint32_t actualC = 0;
        uint32_t patchH = 0;
        uint32_t patchW = 0;
        uint32_t inputH = 0;
        uint32_t inputW = 0;
        uint32_t flatMStart = 0;
        uint32_t flatMSize = 0;
        // Load3D 的四侧 padding 字段各为 8 位；CanImplement 校验 H/W padding 上限。
        // 合法输出块裁剪后的各侧补零量不会超过对应轴的输入 padding。
        uint8_t padList[PAD_SIZE] = {0};
        bool spatialFullPad = false;
    };

    /// 元数据属于具体的 AL1 缓冲阶段，而不是整个 Block 共享的状态。
    /// 生产者同时发布缓冲与对应描述，MTE1 必须消费这一对数据。
    struct AL1TileState {
        LayoutFmapInL1 layout;
        uint32_t hiLoad = 0;
        uint32_t l1W = 0;
        // Physical spatial extent of one C1 plane. Load3D rounds M to a
        // 16-point fractal, and the stage also contains the initialized guard
        // window consumed by its read-ahead path.
        uint32_t storageM = 0;
        uint8_t padList[PAD_SIZE] = {0};
        bool allPad = false;
    };

    struct BL1TileState {
        LayoutFilterInL1 layout;
    };

    /// 累加状态属于具体的 L0C 阶段。输入驻留路径交错使用多个独立累加器；
    /// 若只使用一个 Block 级标记，第一阶段执行初次 MMAD 后，第二阶段可能错误累加旧的 L0C 数据。
    struct L0CTileState {
        bool hasMmad = false;
    };

    /// A/B 独立流水共用的逻辑 K 分段游标。
    /// End() 将分段终点限制在总归约长度内，使尾段和完整分段遵循相同的状态转移。
    struct KSegmentCursor {
        uint32_t index = 0;
        uint32_t count = 0;
        uint32_t width = 0;
        uint32_t total = 0;

        CATLASS_DEVICE
        uint32_t End() const
        {
            return Min((index + 1) * width, total);
        }

        CATLASS_DEVICE
        bool HasCurrent() const
        {
            return index < count;
        }

        CATLASS_DEVICE
        bool HasLookahead() const
        {
            return index + 1 < count;
        }

        CATLASS_DEVICE
        void Advance()
        {
            ++index;
        }
    };

    // 问题参数和分块方案在构造时确定，在本核的 Block 实例存活期间保持不变。
    Conv3dNcdhwParams conv3dParams;
    Params tilePlan;
    // 工作项几何与遍历状态由 InitOutputTileState/InitOutputLoopState 初始化。
    // operator() 在工作项结束时重置输出遍历，K 归约函数负责重置归约游标。
    IterParams iterParams;
    TileParams tileParams;
    TiledParams tiledParams;

    // 跨工作项保留的权重状态：仅在 operator() 完成当前工作项后更新。
    bool previousWeightsValid = false;
    uint32_t previousCStart = 0;
    uint32_t previousCCount = 0;

    // 流水所有权跨工作项延续，不能像循环游标一样直接清零。
    bool forceReloadBL1 = false;
    uint32_t activeL0CStages = 1;
    bool outputOwned[L0C_STAGES] = {};

    AscendC::LocalTensor<ElementFmap> l1ATensorList[L1A_STAGES];
    AscendC::LocalTensor<ElementFilter> l1BTensorList[L1B_STAGES];
    AscendC::LocalTensor<ElementFmap> l0ATensorList[L0A_STAGES];
    AscendC::LocalTensor<ElementFilter> l0BTensorList[L0B_STAGES];
    AscendC::LocalTensor<ElementAccumulator> l0CTensorList[L0C_STAGES];
    AscendC::LocalTensor<ElementBias> l1BiasTensor;
    AscendC::LocalTensor<ElementAccumulator> l0BiasTensor;
    // 布局、padding 和累加状态跟随对应缓冲阶段，直到下一次生产者更新。
    AL1TileState al1TileStateList[L1A_STAGES];
    BL1TileState bl1TileStateList[L1B_STAGES];
    L0CTileState l0CTileStateList[L0C_STAGES];

    int32_t l1AEventList[L1A_STAGES];
    int32_t l1BEventList[L1B_STAGES];
    int32_t l0AEventList[L0A_STAGES];
    int32_t l0BEventList[L0B_STAGES];
    int32_t l0CEventList[L0C_STAGES];
    bool l1AReleasePublished[L1A_STAGES] = {};
    bool l1BReleasePublished[L1B_STAGES] = {};
    bool biasL1Owned{false};
    bool biasBTInUse{false};
    AscendC::GlobalTensor<ElementBias> currentBiasGm;
    uint32_t biasOffsetList[L0C_STAGES] = {};
    uint32_t biasActualNList[L0C_STAGES] = {};
    uint32_t biasAlignedNList[L0C_STAGES] = {};
    bool biasTilePending[L0C_STAGES] = {};

    uint32_t l1AListId{0};
    uint32_t l1BListId{0};
    uint32_t l0CListId{0};
    // 已发出的 AL1 预取跨工作项保留，直到下一次计算消费该数据。
    uint32_t prefetchedL1AListId{0};
    bool hasPrefetchedAL1{false};
    bool prefetchNextOutputTile{false};
    Conv3dOutputCoord nextActualTile;
    Conv3dOutputCoord nextDimStart;

    TileMmad tileMmad;

    CATLASS_DEVICE
    bool CanReuseInputAcrossChannelGroups(Conv3dOutputCoord const& actualTile) const
    {
        if constexpr (ENABLE_AL1_PERSISTENT_N) {
            const uint32_t residentNGroups = CeilDiv(tiledParams.actualC, tilePlan.nBL1);
            const bool compatibleGeometry = actualTile.d() == 1 && actualTile.h() * actualTile.w() <= tilePlan.mL0 &&
                                            tilePlan.coreTile.d() == 1 && tilePlan.mAL1 == tilePlan.mL0 &&
                                            tilePlan.nBL1 == tilePlan.nL0 && tilePlan.aKPlanes == tilePlan.bKPlanes;
            return compatibleGeometry && residentNGroups > 1 && residentNGroups <= activeL0CStages &&
                   !iterParams.kAL1fullload;
        }
        return false;
    }

    /// 设置当前工作项的输出遍历和后继坐标，不清空驻留缓冲及事件所有权。
    CATLASS_DEVICE
    void InitOutputTraversal(
        Conv3dOutputCoord const& actualTile, Conv3dOutputCoord const& dimStart, bool reusePersistentOperands,
        bool prefetchNext, Conv3dOutputCoord const& nextActual, Conv3dOutputCoord const& nextStart)
    {
        // 仅当当前任务的完整 K/N 权重块驻留在 BL1 时才可复用。
        // 若输出范围跨越多个 nBL1 块，上一 M 块完成后，BL1 中只剩最后一个 N 块。
        iterParams.reuseFilterOnFirstIterate =
            reusePersistentOperands && iterParams.kBL1fullload && tiledParams.actualC <= tilePlan.nBL1;
        prefetchNextOutputTile = prefetchNext && CanPrefetchInputForOutputTile(nextActual);
        nextActualTile = nextActual;
        nextDimStart = nextStart;
        Conv3d6HdCoord actualBlockShape{1, actualTile.d(), actualTile.c1(), actualTile.h() * actualTile.w()};
        Conv3d6HdCoord localStart{0, dimStart.d() * conv3dParams.sD(), 0, 0};
        InitOutputLoopState(actualBlockShape);
        iterParams.diStartPos = localStart.d();
        iterParams.hwStartPos = localStart.hw();
    }

    /// 判断能否将下一 M 块的首次 GM→AL1 搬运，与当前块末尾的 MMAD/Fixpipe 重叠。
    CATLASS_DEVICE
    bool CanPrefetchInputForOutputTile(Conv3dOutputCoord const& actualTile) const
    {
        static_assert(IS_FIXED_OUTPUT_TILE, "Cross-M AL1 prefetch requires fixed Conv3D output tiles");
        uint32_t actualC = Min(actualTile.c1() * conv3dParams.cout0(), conv3dParams.cout());
        return L1A_STAGES == 2 && !iterParams.kAL1fullload && iterParams.kBL1fullload && actualC <= tilePlan.nBL1;
    }

    /// 预取当前工作区域内下一输出块的第一个 K 分段。
    /// Flat-M 将连续的大 M 区间分配给一个工作项，预取与实际遍历使用相同的后继规则。
    /// 仅在一个 L1 空间块对应一个 L0 空间块时启用，保证输出块切换同时也是 AL1 切换。
    CATLASS_DEVICE
    bool TryPrefetchNextInputTile(AscendC::GlobalTensor<ElementFmap> const& fmapGm, LayoutFmap const& layoutFmap)
    {
        if constexpr (L1A_STAGES == 2 && IS_FIXED_OUTPUT_TILE && TileCopy_::USE_M_MODE) {
            if (iterParams.kAL1fullload || !iterParams.kBL1fullload) {
                return false;
            }

            IterParams currentIter = iterParams;
            TiledParams currentTile = tiledParams;
            if (!OutputIterator::Advance(iterParams) || !iterParams.loadAL1Flag ||
                iterParams.nBL1Iter != currentIter.nBL1Iter) {
                iterParams = currentIter;
                tiledParams = currentTile;
                return false;
            }

            prefetchedL1AListId = l1AListId + 1 < L1A_STAGES ? l1AListId + 1 : 0;
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[prefetchedL1AListId]);
            l1AReleasePublished[prefetchedL1AListId] = false;

            LoadInputKSegment(fmapGm, 0, layoutFmap, prefetchedL1AListId);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[prefetchedL1AListId]);
            hasPrefetchedAL1 = true;

            iterParams = currentIter;
            tiledParams = currentTile;
            return true;
        }
        return false;
    }

    /// 预取紧邻的下一 M 块的第一个 K 分段。
    /// 目标 AL1 阶段已由上一 K 归约通过 MTE1_MTE2 释放；下一块开始时等待 MTE2_MTE1 就绪事件。
    CATLASS_DEVICE
    void PrefetchInputForOutputTile(
        AscendC::GlobalTensor<ElementFmap> const& fmapGm, LayoutFmap const& layoutFmap,
        Conv3dOutputCoord const& actualTile, Conv3dOutputCoord const& dimStart)
    {
        static_assert(L1A_STAGES == 2, "Cross-M AL1 prefetch requires two AL1 stages");
        InitOutputTileState(actualTile, dimStart);
        // 当前输出块完成后，dOutIter 已超出其局部范围。
        // 预取块需要从新的局部 D 循环起点开始，与 operator() 消费首个 AL1 分段前的状态一致。
        iterParams.dOutIter = 0;
        prefetchedL1AListId = l1AListId + 1 < L1A_STAGES ? l1AListId + 1 : 0;
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[prefetchedL1AListId]);
        l1AReleasePublished[prefetchedL1AListId] = false;

        LoadInputKSegment(fmapGm, 0, layoutFmap, prefetchedL1AListId);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[prefetchedL1AListId]);
        hasPrefetchedAL1 = true;
    }

    CATLASS_HOST_DEVICE
    static bool IsInputResident(Conv3dL1Residency residency)
    {
        return residency == Conv3dL1Residency::ResidentA || residency == Conv3dL1Residency::ResidentAB;
    }

    CATLASS_HOST_DEVICE
    static bool IsWeightResident(Conv3dL1Residency residency)
    {
        return residency == Conv3dL1Residency::ResidentB || residency == Conv3dL1Residency::ResidentAB;
    }

    // 实际执行和预取检查使用同一套状态转移。
    /// 构造物理 Tensor 视图；调度与缓冲所有权仍由调用方管理。
    CATLASS_DEVICE
    void CopyInputToL1(
        AscendC::LocalTensor<ElementFmap> const& dstData, AscendC::GlobalTensor<ElementFmap> const& srcData, uint32_t h,
        uint32_t w, uint32_t channels, uint32_t channelPlanes, uint32_t depth, uint32_t storageM,
        Conv::Tile::Conv3dL1Source source = Conv::Tile::Conv3dL1Source::Gm)
    {
        // GM 搬运视图按 N、C、D、H、W 排列，C 的步长对应单个通道。
        auto srcShape = tla::MakeShape(uint32_t(1), channels, depth, h, w);
        auto srcLayout = tla::MakeLayout(
            srcShape, tla::MakeStride(
                          int64_t(0), int64_t(conv3dParams.di()) * conv3dParams.hiwi(),
                          int64_t(conv3dParams.hiwi()) * conv3dParams.dD(), int64_t(conv3dParams.wi()), tla::Int<1>{}));
        auto dstShape = tla::MakeShape(uint32_t(1), depth, channelPlanes, h, w, tla::Int<16>{});
        auto dstLayout = tla::MakeLayout(
            dstShape, tla::MakeStride(
                          int64_t(0), int64_t(channelPlanes) * storageM * 16, int64_t(storageM) * 16, int64_t(w) * 16,
                          tla::Int<16>{}, tla::Int<1>{}));
        auto dst = tla::MakeTensor(dstData, dstLayout, Arch::PositionL1{});
        auto src = tla::MakeTensor(srcData, srcLayout, Arch::PositionGM{});
        typename TileCopy_::template CopyGmToL1A<decltype(src), decltype(dst)>{}(dst, src, source);
    }

    CATLASS_DEVICE
    void CopyBiasToL1(
        AscendC::LocalTensor<ElementBias> const& dstData, AscendC::GlobalTensor<ElementBias> const& srcData,
        uint32_t storageElements, uint32_t validElements)
    {
        auto dst = tla::MakeTensor(
            dstData,
            tla::MakeLayout(
                tla::MakeShape(storageElements), tla::MakeStride(tla::Int<1>{}), tla::MakeShape(validElements)),
            Arch::PositionL1{});
        auto src = tla::MakeTensor(srcData, tla::MakeLayout(validElements), Arch::PositionGM{});
        typename TileCopy_::template CopyGmToL1Bias<decltype(src), decltype(dst)>{}(dst, src);
    }

    CATLASS_DEVICE
    void StoreOutputToGm(
        AscendC::GlobalTensor<ElementOut> const& dstData, AscendC::LocalTensor<ElementAccumulator> const& srcData,
        LayoutOut const& dstLayout, LayoutCInL0 const& srcLayout, uint32_t h, uint32_t w, uint8_t unitFlag = 0)
    {
        if constexpr (std::is_same_v<LayoutOut, layout::NCDHW>) {
            const uint32_t validCout = srcLayout.orgShape(1);
            // GM 指针已指向输出块，五维视图保留当前块的有效通道数和 H/W。
            auto dstView = tla::MakeLayout(
                tla::MakeShape(uint32_t(1), validCout, uint32_t(1), h, w),
                tla::MakeStride(
                    int64_t(0), int64_t(dstLayout.orgShape(1)) * dstLayout.orgShape(3) * dstLayout.orgShape(4),
                    int64_t(dstLayout.orgShape(3)) * dstLayout.orgShape(4), int64_t(dstLayout.orgShape(4)),
                    tla::Int<1>{}));
            auto srcView = tla::MakeLayout<ElementAccumulator, layout::L0C>(srcLayout.orgShape(0), validCout);
            auto dst = tla::MakeTensor(dstData, dstView, Arch::PositionGM{});
            auto src = tla::MakeTensor(srcData, srcView, Arch::PositionL0C{});
            typename TileCopy_::template CopyL0CToGm<decltype(src), decltype(dst)>{}(dst, src, unitFlag);
        } else {
            static_assert(DEPENDENT_FALSE<TileCopy_>, "This Conv3D copy policy requires fixed NCDHW tiles.");
        }
    }

    CopyL1ToL0B copyL1ToL0B;
    CopyL1ToBT copyL1ToBT;

    /// 每次重新取得 L0C 所有权时只等待一次 Fixpipe 完成事件，避免重复等待。
    CATLASS_DEVICE
    void AcquireOutputBuffer(uint32_t stage)
    {
        if (!outputOwned[stage]) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CEventList[stage]);
            outputOwned[stage] = true;
        }
    }

    // 释放事件每个阶段只发送一次；重复发送会使下一轮错误消费旧事件。
    CATLASS_DEVICE
    void ReleaseInputL1Buffer(uint32_t stage)
    {
        if (!l1AReleasePublished[stage]) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[stage]);
            l1AReleasePublished[stage] = true;
        }
    }

    CATLASS_DEVICE
    void ReleaseWeightL1Buffer(uint32_t stage)
    {
        if (!l1BReleasePublished[stage]) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[stage]);
            l1BReleasePublished[stage] = true;
        }
    }

    CATLASS_DEVICE
    bool HasBias() const
    {
        return tilePlan.biasBytes != 0;
    }

    CATLASS_DEVICE
    void ReleaseBiasL1Buffer()
    {
        if (biasL1Owned) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(L1A_STAGES + L1B_STAGES);
            biasL1Owned = false;
        }
    }

    CATLASS_DEVICE
    void ReleaseBiasBuffer()
    {
        if (biasBTInUse) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(L0A_STAGES + L0B_STAGES);
            biasBTInUse = false;
        }
    }

    /// 沿用优先将本核完整 Cout bias 向量驻留 L1 的策略，Host 通过 biasFullLoad 给出决策。
    /// 同组 M/D 工作项可跨 Block 调用保留该向量，与 BL1 权重复用方式一致。
    CATLASS_DEVICE
    void PrepareTaskBias(
        AscendC::GlobalTensor<ElementBias> const& biasGm, uint32_t actualChannels, bool reusePersistentOperands)
    {
        if (!HasBias()) {
            return;
        }
        currentBiasGm = biasGm;
        if (!tilePlan.biasFullLoad) {
            return;
        }
        if (reusePersistentOperands && biasL1Owned) {
            return;
        }
        ReleaseBiasL1Buffer();
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(L1A_STAGES + L1B_STAGES);
        biasL1Owned = true;

        const uint32_t alignedChannels = RoundUp<BLOCK_L0_N>(actualChannels);
        auto layoutBiasInL1 = layout::VectorLayout(alignedChannels);
        auto layoutBiasInGm = layout::VectorLayout(actualChannels);
        CopyBiasToL1(l1BiasTensor, biasGm, layoutBiasInL1.shape(0), actualChannels);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(L1A_STAGES + L1B_STAGES);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(L1A_STAGES + L1B_STAGES);
    }

    /// 登记当前 L0C 阶段所需的 bias 向量，将实际搬运推迟到首次有效 MMAD 前。
    /// 前面的 K 分段可能全部落在深度 padding 中，不应提前占用 BT。
    CATLASS_DEVICE
    void SetOutputTileBias(
        AscendC::GlobalTensor<ElementBias> const&, uint32_t biasOffset, uint32_t actualN, uint32_t alignedN)
    {
        if (!HasBias()) {
            return;
        }
        biasOffsetList[l0CListId] = biasOffset;
        biasActualNList[l0CListId] = actualN;
        biasAlignedNList[l0CListId] = alignedN;
        biasTilePending[l0CListId] = true;
    }

    /// 在当前 N 块首次 MMAD 前，将待使用的 bias 搬入 BT。
    /// 若完整 bias 已驻留 L1，只执行 L1→BT；否则先从 GM 搬运当前 nL0 向量。
    /// bias 使用独立事件，不改变 AL1/BL1 双缓冲的阶段状态。
    CATLASS_DEVICE
    void LoadBiasToBuffer()
    {
        if (!HasBias() || !biasTilePending[l0CListId]) {
            return;
        }

        const uint32_t biasOffset = biasOffsetList[l0CListId];
        const uint32_t actualN = biasActualNList[l0CListId];
        const uint32_t alignedN = biasAlignedNList[l0CListId];
        uint32_t l1Offset = biasOffset;
        if (!tilePlan.biasFullLoad) {
            ReleaseBiasL1Buffer();
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(L1A_STAGES + L1B_STAGES);
            biasL1Owned = true;

            auto layoutBiasInL1 = layout::VectorLayout(alignedN);
            auto layoutBiasInGm = layout::VectorLayout(actualN);
            CopyBiasToL1(l1BiasTensor, currentBiasGm[biasOffset], layoutBiasInL1.shape(0), actualN);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(L1A_STAGES + L1B_STAGES);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(L1A_STAGES + L1B_STAGES);
            l1Offset = 0;
        }

        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(L0A_STAGES + L0B_STAGES);
        auto layoutBiasInL0 = layout::VectorLayout(alignedN);
        auto layoutBiasInL1 = layout::VectorLayout(alignedN);
        copyL1ToBT(l0BiasTensor, l1BiasTensor[l1Offset], layoutBiasInL0, layoutBiasInL1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(L0A_STAGES + L0B_STAGES);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(L0A_STAGES + L0B_STAGES);
        biasBTInUse = true;
        biasTilePending[l0CListId] = false;
        if (!tilePlan.biasFullLoad) {
            ReleaseBiasL1Buffer();
        }
    }

    // 同一输入K分段依次服务多个输出通道组，各组累加结果保留在L0C。
    CATLASS_DEVICE
    void RunChannelGroupsWithInputReuse(
        AscendC::GlobalTensor<ElementFmap> const& fmapGm, LayoutFmap const& layoutFmap,
        AscendC::GlobalTensor<ElementFilter> const& filterGm, LayoutFilter const& layoutFilter,
        AscendC::GlobalTensor<ElementOut> const& outGm, LayoutOut const& layoutOut,
        AscendC::GlobalTensor<ElementBias> const& biasGm, Conv3dOutputCoord const& actualTile)
    {
        static_assert(ENABLE_AL1_PERSISTENT_N, "AL1 persistent-N requires L0C-resident N tiles");
        static_assert(L1A_STAGES == 2, "AL1 persistent-N requires two AL1 stages");

        Conv3d6HdCoord actualBlockShape{1, actualTile.d(), actualTile.c1(), actualTile.h() * actualTile.w()};
        InitOutputLoopState(actualBlockShape);
        iterParams.mAL1Iter = 0;
        iterParams.mAL0Iter = 0;
        iterParams.nBL0Iter = 0;
        iterParams.dOutIter = 0;
        iterParams.kIter = 0;
        iterParams.loadAL1Flag = true;
        iterParams.loadBL1Flag = true;

        uint32_t actualM = actualTile.h() * actualTile.w();
        tileParams.l0CurrentM = CeilDiv(actualM, BLOCK_L0_M) * BLOCK_L0_M;
        tileParams.l0ActualM = actualM;
        const uint32_t nGroups = CeilDiv(tiledParams.actualC, tilePlan.nBL1);
        for (uint32_t nGroup = 0; nGroup < nGroups; ++nGroup) {
            AcquireOutputBuffer(nGroup);
            l0CTileStateList[nGroup].hasMmad = false;
        }

        l1AListId = 0;
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[l1AListId]);
        l1AReleasePublished[l1AListId] = false;

        LoadInputKSegment(fmapGm, 0, layoutFmap, l1AListId);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1AListId]);

        for (uint32_t kL1Iter = 0; kL1Iter <= iterParams.maxKAL1Iter; ++kL1Iter) {
            // 当前 AL1 阶段可能已在上一分段的第一个 N 组执行期间准备好，此处只等待就绪事件。
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1AListId]);

            uint32_t kBegin = kL1Iter * iterParams.multiKAL1;
            uint32_t kEnd = Min(kBegin + iterParams.multiKAL1, iterParams.ddr2l0LoopK);
            uint32_t nextAListId = l1AListId;
            for (uint32_t nGroup = 0; nGroup < nGroups; ++nGroup) {
                uint32_t nStart = nGroup * tilePlan.nBL1;
                uint32_t actualN = Min(tilePlan.nBL1, tiledParams.actualC - nStart);
                tileParams.l0CurrentN = CeilDiv(actualN, BLOCK_L0_N) * BLOCK_L0_N;
                iterParams.nBL1Iter = nGroup;
                iterParams.nBL0Iter = 0;
                l0CListId = nGroup;
                if (kL1Iter == 0) {
                    SetOutputTileBias(biasGm, nStart, actualN, tileParams.l0CurrentN);
                }

                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[l1BListId]);
                l1BReleasePublished[l1BListId] = false;

                LoadWeightKSegment(filterGm, kL1Iter, layoutFilter, l1BListId);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[l1BListId]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[l1BListId]);

                if (nGroup == 0 && kL1Iter < iterParams.maxKAL1Iter) {
                    // MTE2 将下一 AL1 分段搬入备用阶段，同时 MTE1/M 消费当前 A/B 数据。
                    // 阶段描述与对应缓冲同时发布，避免 padding 和 K 尾段元数据发生竞争。
                    nextAListId = l1AListId + 1 < L1A_STAGES ? l1AListId + 1 : 0;
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[nextAListId]);
                    l1AReleasePublished[nextAListId] = false;

                    LoadInputKSegment(fmapGm, kL1Iter + 1, layoutFmap, nextAListId);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[nextAListId]);
                }

                l0CListId = nGroup;
                iterParams.kAL0Iter = 0;
                iterParams.kBL0Iter = 0;
                for (iterParams.kIter = kBegin; iterParams.kIter < kEnd; ++iterParams.kIter) {
                    AccumulateKTile(iterParams.kIter & 0x1, l1AListId, l1BListId);
                }
                // 当前 N 组最后一次 L1→L0B 搬运进入 MTE1 流水后，才发送 BL1 释放事件。
                // 下一组覆盖共享 BL1 缓冲之前，必须等待该事件。
                ReleaseWeightL1Buffer(l1BListId);
            }
            // 本 K 分段的各 N 组共用 AL1，所以应在 N 循环外、最后一组 L1→L0A 消费之后释放。
            // 不能在下一次获取缓冲时补发释放事件。
            ReleaseInputL1Buffer(l1AListId);
            l1AListId = nextAListId;
        }
        LayoutOut layoutOutGm = layoutOut.GetTileLayout(MakeCoord(
            (uint32_t)1, conv3dParams.dout(), conv3dParams.cout1(), conv3dParams.ho(), conv3dParams.wo(),
            conv3dParams.cout0()));
        for (uint32_t nGroup = 0; nGroup < nGroups; ++nGroup) {
            uint32_t nStart = nGroup * tilePlan.nBL1;
            uint32_t actualN = Min(tilePlan.nBL1, tiledParams.actualC - nStart);
            l0CListId = nGroup;
            tileParams.l0CurrentN = RoundUp<BLOCK_L0_N>(actualN);
            if (!l0CTileStateList[nGroup].hasMmad)
                InitializeFullyPaddedOutput();
            auto layoutCInL0 = LayoutCInL0::MakeLayoutInL0C(MakeCoord(actualM, actualN));
            Conv3d6HdCoord gmTileOutOffset{0, 0, nStart / conv3dParams.cout0(), 0};
            auto gmTileOut = outGm[layoutOut.GetOffset(gmTileOutOffset)];
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(l0CEventList[nGroup]);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(l0CEventList[nGroup]);
            StoreOutputToGm(
                gmTileOut, l0CTensorList[nGroup], layoutOutGm, layoutCInL0, tiledParams.actualH, tiledParams.actualW);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CEventList[nGroup]);
            outputOwned[nGroup] = false;
        }
        l0CListId = 0;
        iterParams.isFirstIterate = true;
    }

    CATLASS_DEVICE
    void InitOutputTileState(Conv3dOutputCoord const& actualTile, Conv3dOutputCoord const& dimStart)
    {
        tiledParams.outputD = dimStart.d();
        tiledParams.outputH = dimStart.h();
        tiledParams.outputW = dimStart.w();
        tiledParams.flatMStart = dimStart.h() * conv3dParams.wo() + dimStart.w();
        tiledParams.flatMSize = actualTile.h() * actualTile.w();
        tiledParams.actualH = actualTile.h();
        tiledParams.actualW = actualTile.w();
        tiledParams.actualC =
            Min(actualTile.c1() * conv3dParams.cout0(), conv3dParams.cout() - dimStart.c1() * conv3dParams.cout0());

        uint32_t actualM = tiledParams.flatMSize;
        if constexpr (TileCopy_::USE_M_MODE) {
            // 本核负责的输出范围大于 AL1 容量，每次 mAL1 迭代的 GM→L1 搬运前都要更新空间参数。
            tiledParams.actualH = 1;
            tiledParams.actualW = actualM;
            // InitOutputTileState 先于 InitOutputLoopState 执行，不能沿用上一任务结束时的 M 阶段索引。
            iterParams.mAL1Iter = 0;
            UpdateInputRegionForFlatM();
            return;
        }
        uint32_t loadOutputH = actualTile.h();
        int64_t wantedHBegin = static_cast<int64_t>(dimStart.h()) * conv3dParams.sH() - conv3dParams.padtop();
        int64_t wantedWBegin = static_cast<int64_t>(dimStart.w()) * conv3dParams.sW() - conv3dParams.padleft();
        int64_t wantedHEnd =
            wantedHBegin + static_cast<int64_t>(loadOutputH - 1) * conv3dParams.sH() + conv3dParams.dilatedKernelH();
        int64_t wantedWEnd =
            wantedWBegin + static_cast<int64_t>(actualTile.w() - 1) * conv3dParams.sW() + conv3dParams.dilatedKernelW();
        int64_t validHBegin = wantedHBegin > 0 ? wantedHBegin : 0;
        int64_t validWBegin = wantedWBegin > 0 ? wantedWBegin : 0;
        int64_t validHEnd = wantedHEnd < conv3dParams.hi() ? wantedHEnd : conv3dParams.hi();
        int64_t validWEnd = wantedWEnd < conv3dParams.wi() ? wantedWEnd : conv3dParams.wi();

        tiledParams.spatialFullPad = validHEnd <= validHBegin || validWEnd <= validWBegin;
        tiledParams.inputH = static_cast<uint32_t>(validHBegin);
        tiledParams.inputW = static_cast<uint32_t>(validWBegin);
        tiledParams.patchH = tiledParams.spatialFullPad ? 1 : static_cast<uint32_t>(validHEnd - validHBegin);
        tiledParams.patchW = tiledParams.spatialFullPad ? 1 : static_cast<uint32_t>(validWEnd - validWBegin);
        tiledParams.padList[PAD_IDX_T] = static_cast<uint8_t>(validHBegin - wantedHBegin);
        tiledParams.padList[PAD_IDX_B] = static_cast<uint8_t>(wantedHEnd - validHEnd);
        tiledParams.padList[PAD_IDX_L] = static_cast<uint8_t>(validWBegin - wantedWBegin);
        tiledParams.padList[PAD_IDX_R] = static_cast<uint8_t>(wantedWEnd - validWEnd);
    }

    CATLASS_DEVICE
    void UpdateInputRegionForFlatM()
    {
        static_assert(TileCopy_::USE_M_MODE, "Flat-M spatial update requires the flat-M copy policy");
        uint32_t currentM = tiledParams.flatMStart + iterParams.mAL1Iter * tilePlan.mAL1;
        uint32_t consumedM = iterParams.mAL1Iter * tilePlan.mAL1;
        uint32_t remainingM = tiledParams.flatMSize - consumedM;
        uint32_t currentML1 = Min(remainingM, tilePlan.mAL1);

        uint32_t hoStart = currentM / conv3dParams.wo();
        uint32_t hoEnd = CeilDiv(currentM + currentML1, conv3dParams.wo());
        uint32_t outputRows = hoEnd - hoStart;

        int64_t wantedHBegin = static_cast<int64_t>(hoStart) * conv3dParams.sH() - conv3dParams.padtop();
        int64_t wantedHEnd =
            wantedHBegin + static_cast<int64_t>(outputRows - 1) * conv3dParams.sH() + conv3dParams.dilatedKernelH();
        int64_t validHBegin = wantedHBegin > 0 ? wantedHBegin : 0;
        int64_t validHEnd = wantedHEnd < conv3dParams.hi() ? wantedHEnd : conv3dParams.hi();

        tiledParams.spatialFullPad = validHEnd <= validHBegin;
        tiledParams.inputH = static_cast<uint32_t>(validHBegin);
        tiledParams.inputW = 0;
        tiledParams.patchH = tiledParams.spatialFullPad ? 1 : static_cast<uint32_t>(validHEnd - validHBegin);
        tiledParams.patchW = conv3dParams.wi();
        tiledParams.padList[PAD_IDX_T] = static_cast<uint8_t>(validHBegin - wantedHBegin);
        tiledParams.padList[PAD_IDX_B] = static_cast<uint8_t>(wantedHEnd - validHEnd);
        tiledParams.padList[PAD_IDX_L] = static_cast<uint8_t>(conv3dParams.padleft());
        tiledParams.padList[PAD_IDX_R] = static_cast<uint8_t>(conv3dParams.padright());
    }

    CATLASS_DEVICE
    void InitKLoopState()
    {
        // K 分段及尾块参数由 Host 生成，Block 仅将启动方案复制到循环状态。
        iterParams.ddr2l0LoopK = tilePlan.kL0Loops;
        iterParams.maxKL0Iter = iterParams.ddr2l0LoopK - 1;
        iterParams.kL0Tail = tilePlan.kL0Tail;

        // B 矩阵的 K 方向循环参数
        iterParams.maxKBL1Iter = tilePlan.bSegments - 1;
        iterParams.multiKBL1 = tilePlan.bSegmentL0Loops;
        iterParams.l1Residency = tilePlan.residency;
        iterParams.kBL1fullload = IsWeightResident(iterParams.l1Residency);
        iterParams.kBL1Tail = tilePlan.bKTailElements;

        // A 矩阵的 K 方向循环参数
        iterParams.maxKAL1Iter = tilePlan.aSegments - 1;
        iterParams.multiKAL1 = tilePlan.aSegmentL0Loops;
        iterParams.kAL1fullload = IsInputResident(iterParams.l1Residency);
        iterParams.kAL1Tail = tilePlan.aKTailElements;
        // 首个 L1 块不足完整大小并不意味着可以预取；只有实际存在第二个 K 块时才启用流水。
        bool hasNextKAL1Tile = iterParams.maxKAL1Iter > 0;
        bool hasNextKBL1Tile = iterParams.maxKBL1Iter > 0;
        // A/B 分别维护当前与备用阶段、分段索引及边界事件，只共享全局 L0-K 游标。
        // 因此两侧可以使用不同分段大小，并独立处理尾块。
        // B 全量驻留时保留仅预取 A 的跨输出块路径，否则使用 A/B 独立流水。
        iterParams.preloadABL1IndependentDbFlag = L1B_STAGES == 2 && hasNextKBL1Tile;
        iterParams.preloadAL1DbFlag = L1A_STAGES == 2 && hasNextKAL1Tile;
    }

    CATLASS_DEVICE
    void InitOutputLoopState(Conv3d6HdCoord const& actualBlockShape)
    {
        // M 方向循环参数
        iterParams.mAL1Tail = actualBlockShape.hw() % tilePlan.mAL1;
        iterParams.mAL1Tail = iterParams.mAL1Tail == 0 ? tilePlan.mAL1 : iterParams.mAL1Tail;
        iterParams.mAL1DivmL0 = tilePlan.mAL1DivmL0;
        iterParams.ddr2l1LoopM = CeilDiv(actualBlockShape.hw(), tilePlan.mAL1);
        iterParams.maxMAL1Iter = iterParams.ddr2l1LoopM - 1;
        iterParams.mAL0Tail = iterParams.mAL1Tail % tilePlan.mL0;
        iterParams.mAL0Tail = iterParams.mAL0Tail == 0 ? tilePlan.mL0 : iterParams.mAL0Tail;
        iterParams.l12l0LoopM = iterParams.mAL1DivmL0;
        iterParams.maxML0Iter = iterParams.l12l0LoopM - 1;

        // 输出通道 Cout 方向循环参数
        const uint32_t actualChannels =
            IS_FIXED_OUTPUT_TILE ? tiledParams.actualC : actualBlockShape.c1() * conv3dParams.cout0();
        iterParams.maxNBL1Iter = CeilDiv(actualChannels, tilePlan.nBL1) - 1;
        iterParams.nBL1Tail = actualChannels % tilePlan.nBL1;
        iterParams.nBL1Tail = iterParams.nBL1Tail == 0 ? tilePlan.nBL1 : iterParams.nBL1Tail;
        iterParams.nBL1DivnL0 = tilePlan.nBL1DivnL0;
        iterParams.nBL1TailAlign = CeilDiv(iterParams.nBL1Tail, BLOCK_L0_N) * BLOCK_L0_N;
        iterParams.nL0Tail = iterParams.nBL1Tail % tilePlan.nL0;
        iterParams.nL0Tail = iterParams.nL0Tail == 0 ? tilePlan.nL0 : iterParams.nL0Tail;
        iterParams.ddr2l1LoopN = iterParams.maxNBL1Iter + 1;
        iterParams.l12l0LoopN = iterParams.nBL1DivnL0;
        iterParams.maxNL0Iter = iterParams.l12l0LoopN - 1;

        // 输出深度 D 方向循环参数
        iterParams.ddr2l1LoopD = actualBlockShape.d();

        iterParams.iterateMFirst = tilePlan.iterateOrder == ConvIterateOrder::MFirst;
    }

    // 普通K循环：按需装入输入和权重分段，不提前预取下一L1分段。
    CATLASS_DEVICE
    void RunKLoop(
        AscendC::GlobalTensor<ElementFmap> const& gmBatchFmap, LayoutFmap const& layoutFmap,
        AscendC::GlobalTensor<ElementFilter> const& filterGm, LayoutFilter const& layoutFilter)
    {
        if (!hasPrefetchedAL1 && !iterParams.loadAL1Flag && iterParams.maxKAL1Iter == 0) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[l1AListId]);
            l1AReleasePublished[l1AListId] = false;
        }

        if (!iterParams.loadBL1Flag && iterParams.maxKBL1Iter == 0) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[l1BListId]);
            l1BReleasePublished[l1BListId] = false;
        }

        iterParams.kIter = 0;
        iterParams.kAL0Iter = 0;
        iterParams.kBL0Iter = 0;
        uint16_t isOdd = 0;
        uint32_t nextKAL1Load = 0;
        uint32_t nextKBL1Load = 0;
        uint32_t kAL1LoadIter = 0;
        uint32_t kBL1LoadIter = 0;
        if (hasPrefetchedAL1) {
            l1AListId = prefetchedL1AListId;
            hasPrefetchedAL1 = false;
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1AListId]);
            iterParams.loadAL1Flag = false;
            kAL1LoadIter = 1;
            nextKAL1Load = iterParams.multiKAL1;
        }

        while (iterParams.kIter < iterParams.ddr2l0LoopK) {
            if (iterParams.loadAL1Flag || (iterParams.maxKAL1Iter > 0 && iterParams.kIter == nextKAL1Load)) {
                if constexpr (L1A_STAGES == 2) {
                    if (kAL1LoadIter != 0) {
                        l1AListId = l1AListId + 1 < L1A_STAGES ? l1AListId + 1 : 0;
                    }
                }
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[l1AListId]);
                l1AReleasePublished[l1AListId] = false;

                LoadInputKSegment(gmBatchFmap, kAL1LoadIter, layoutFmap, l1AListId);
                iterParams.loadAL1Flag = false;
                if (!iterParams.kAL1fullload) {
                    ++kAL1LoadIter;
                    nextKAL1Load += iterParams.multiKAL1;
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1AListId]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1AListId]);
            }
            if (iterParams.loadBL1Flag || (iterParams.maxKBL1Iter > 0 && iterParams.kIter == nextKBL1Load)) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[l1BListId]);
                l1BReleasePublished[l1BListId] = false;

                LoadWeightKSegment(filterGm, kBL1LoadIter, layoutFilter, l1BListId);
                iterParams.loadBL1Flag = false;
                if (!iterParams.kBL1fullload) {
                    ++kBL1LoadIter;
                    nextKBL1Load += iterParams.multiKBL1;
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[l1BListId]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[l1BListId]);
            }
            AccumulateKTile(isOdd, l1AListId, l1BListId);
            bool isLastK = iterParams.kIter + 1 == iterParams.ddr2l0LoopK;
            if (isLastK || (!iterParams.kAL1fullload && iterParams.kIter + 1 == nextKAL1Load)) {
                ReleaseInputL1Buffer(l1AListId);
            }
            if (isLastK || (!iterParams.kBL1fullload && iterParams.kIter + 1 == nextKBL1Load)) {
                ReleaseWeightL1Buffer(l1BListId);
            }
            iterParams.kIter++;
            isOdd = iterParams.kIter & 0x1;
        }
    }

    // 输入双缓冲K循环：提前装入下一输入分段，权重驻留或按需更新。
    CATLASS_DEVICE
    void RunKLoopWithInputPrefetch(
        AscendC::GlobalTensor<ElementFmap> const& gmBatchFmap, LayoutFmap const& layoutFmap,
        AscendC::GlobalTensor<ElementFilter> const& filterGm, LayoutFilter const& layoutFilter)
    {
        if (!iterParams.loadBL1Flag && iterParams.kBL1fullload) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[l1BListId]);
            l1BReleasePublished[l1BListId] = false;
        }

        iterParams.kAL0Iter = 0;
        iterParams.kBL0Iter = 0;
        if (hasPrefetchedAL1) {
            l1AListId = prefetchedL1AListId;
            hasPrefetchedAL1 = false;
        } else {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[l1AListId]);
            l1AReleasePublished[l1AListId] = false;

            LoadInputKSegment(gmBatchFmap, 0, layoutFmap, l1AListId);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1AListId]);
        }

        if (iterParams.loadBL1Flag || !(iterParams.kBL1fullload)) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[l1BListId]);
            l1BReleasePublished[l1BListId] = false;

            LoadWeightKSegment(filterGm, 0, layoutFilter, l1BListId);
            iterParams.loadBL1Flag = false;
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[l1BListId]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[l1BListId]);
        }

        // 在首次 Cube 计算之前发出下一 A 分段的预取。
        // 若放在 AccumulateKTile 之后，首次 MMAD 就无法与后续 GM→AL1 搬运重叠。
        uint32_t l1AListIdNext = (l1AListId + 1 < L1A_STAGES) ? (l1AListId + 1) : 0;
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[l1AListIdNext]);
        l1AReleasePublished[l1AListIdNext] = false;

        LoadInputKSegment(gmBatchFmap, 1, layoutFmap, l1AListIdNext);
        iterParams.loadAL1Flag = false;
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1AListIdNext]);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1AListId]);

        AccumulateKTile(event_t::EVENT_ID0, l1AListId, l1BListId);

        iterParams.kIter = 1;
        uint16_t isOdd = 1;
        // 最后一个 L1 块的 L0 迭代次数可能小于 multiKAL1，应在实际尾块边界切换缓冲。
        // ddr2l0LoopK - multiKAL1 仅在 K 恰好整除时才表示正确边界。
        uint64_t maxKAL1PreloadIter = static_cast<uint64_t>(iterParams.maxKAL1Iter) * iterParams.multiKAL1;
        uint32_t nextKAL1Load = iterParams.multiKAL1;
        uint32_t nextKBL1Load = iterParams.multiKBL1;
        uint32_t nextKAL1LoadIter = 2;
        uint32_t nextKBL1LoadIter = 1;
        while (iterParams.kIter < iterParams.ddr2l0LoopK) {
            if (iterParams.kIter == maxKAL1PreloadIter) {
                l1AListId = l1AListIdNext;
                l1AListIdNext = (l1AListId + 1 < L1A_STAGES) ? (l1AListId + 1) : 0;
                ReleaseInputL1Buffer(l1AListIdNext);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1AListId]);
            } else if (
                iterParams.kIter < maxKAL1PreloadIter && !iterParams.kAL1fullload && iterParams.kIter == nextKAL1Load) {
                l1AListId = l1AListIdNext;
                l1AListIdNext = (l1AListId + 1 < L1A_STAGES) ? (l1AListId + 1) : 0;
                // 下一生产者即将复用前两个 K 分段使用的阶段。
                // 等待可写事件之前，先发布该阶段最后一批 MTE1 消费完成后的释放事件。
                ReleaseInputL1Buffer(l1AListIdNext);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[l1AListIdNext]);
                l1AReleasePublished[l1AListIdNext] = false;

                LoadInputKSegment(gmBatchFmap, nextKAL1LoadIter, layoutFmap, l1AListIdNext);
                ++nextKAL1LoadIter;
                nextKAL1Load += iterParams.multiKAL1;
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1AListIdNext]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1AListId]);
            }

            if (iterParams.loadBL1Flag || (!iterParams.kBL1fullload && iterParams.kIter == nextKBL1Load)) {
                // 该 AL1 预取策略复用单个 BL1 阶段，覆盖前必须先发布上一轮消费者的释放事件。
                ReleaseWeightL1Buffer(l1BListId);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[l1BListId]);
                l1BReleasePublished[l1BListId] = false;

                LoadWeightKSegment(filterGm, nextKBL1LoadIter, layoutFilter, l1BListId);
                iterParams.loadBL1Flag = false;
                ++nextKBL1LoadIter;
                nextKBL1Load += iterParams.multiKBL1;
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[l1BListId]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[l1BListId]);
            }
            AccumulateKTile(isOdd, l1AListId, l1BListId);
            iterParams.kIter++;
            isOdd = iterParams.kIter & 0x1;
        }
        ReleaseInputL1Buffer(l1AListId);
        ReleaseWeightL1Buffer(l1BListId);
    }

    // 独立分段K循环：权重双缓冲预取；输入按自身单双缓冲和分段边界推进。
    CATLASS_DEVICE
    void RunKLoopWithIndependentPrefetch(
        AscendC::GlobalTensor<ElementFmap> const& gmBatchFmap, LayoutFmap const& layoutFmap,
        AscendC::GlobalTensor<ElementFilter> const& filterGm, LayoutFilter const& layoutFilter)
    {
        // A/B 沿同一全局 L0-K 归约独立推进，各自只发布自身阶段的就绪与释放事件。
        // A 到达分段边界不会强制 B 切换，反之亦然。
        iterParams.kAL0Iter = 0;
        iterParams.kBL0Iter = 0;
        const bool reloadA = iterParams.loadAL1Flag || iterParams.maxKAL1Iter > 0;
        iterParams.loadAL1Flag = false;
        iterParams.loadBL1Flag = false;

        uint32_t currentA = l1AListId;
        uint32_t currentB = l1BListId;
        uint32_t spareA = currentA + 1 < L1A_STAGES ? currentA + 1 : 0;
        uint32_t spareB = currentB + 1 < L1B_STAGES ? currentB + 1 : 0;
        KSegmentCursor aCursor{0, iterParams.maxKAL1Iter + 1, iterParams.multiKAL1, iterParams.ddr2l0LoopK};
        KSegmentCursor bCursor{0, iterParams.maxKBL1Iter + 1, iterParams.multiKBL1, iterParams.ddr2l0LoopK};

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[currentA]);
        l1AReleasePublished[currentA] = false;

        if (reloadA) {
            LoadInputKSegment(gmBatchFmap, 0, layoutFmap, currentA);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[currentA]);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[currentB]);
        l1BReleasePublished[currentB] = false;

        LoadWeightKSegment(filterGm, 0, layoutFilter, currentB);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[currentB]);

        // 首次 MMAD 前分别为两个生产者预取一个分段，使 MTE2 搬运与当前 A/B 向 L0 供数重叠。
        if (L1A_STAGES == 2 && aCursor.HasLookahead()) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[spareA]);
            l1AReleasePublished[spareA] = false;

            LoadInputKSegment(gmBatchFmap, 1, layoutFmap, spareA);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[spareA]);
        }
        if (bCursor.HasLookahead()) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[spareB]);
            l1BReleasePublished[spareB] = false;

            LoadWeightKSegment(filterGm, 1, layoutFilter, spareB);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[spareB]);
        }
        if (reloadA)
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[currentA]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[currentB]);

        iterParams.kIter = 0;
        while (iterParams.kIter < iterParams.ddr2l0LoopK) {
            AccumulateKTile(iterParams.kIter & 0x1, currentA, currentB);
            ++iterParams.kIter;

            if (iterParams.kIter == aCursor.End()) {
                ReleaseInputL1Buffer(currentA);
                aCursor.Advance();
                if (aCursor.HasCurrent()) {
                    if constexpr (L1A_STAGES == 1) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[spareA]);
                        l1AReleasePublished[spareA] = false;

                        LoadInputKSegment(gmBatchFmap, aCursor.index, layoutFmap, spareA);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[spareA]);
                    }
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[spareA]);
                    uint32_t releasedA = currentA;
                    currentA = spareA;
                    spareA = releasedA;
                    if (L1A_STAGES == 2 && aCursor.HasLookahead()) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[spareA]);
                        l1AReleasePublished[spareA] = false;

                        LoadInputKSegment(gmBatchFmap, aCursor.index + 1, layoutFmap, spareA);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[spareA]);
                    }
                }
            }

            if (iterParams.kIter == bCursor.End()) {
                ReleaseWeightL1Buffer(currentB);
                bCursor.Advance();
                if (bCursor.HasCurrent()) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[spareB]);
                    uint32_t releasedB = currentB;
                    currentB = spareB;
                    spareB = releasedB;
                    if (bCursor.HasLookahead()) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[spareB]);
                        l1BReleasePublished[spareB] = false;

                        LoadWeightKSegment(filterGm, bCursor.index + 1, layoutFilter, spareB);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[spareB]);
                    }
                }
            }
        }
        l1AListId = currentA;
        l1BListId = currentB;
    }

    // 装入指定输入K分段，更新对应L1缓冲的布局、padding和有效范围。
    CATLASS_DEVICE
    void LoadInputKSegment(
        AscendC::GlobalTensor<ElementFmap> const& gmBatchFmap, uint32_t kAL1Iter, LayoutFmap const& layoutFmap,
        uint32_t l1ListId)
    {
        auto& al1State = al1TileStateList[l1ListId];
        iterParams.kAL1Iter = kAL1Iter;
        if constexpr (TileCopy_::USE_M_MODE) {
            UpdateInputRegionForFlatM();
        }
        const uint32_t PLANES_PER_AL1 = tilePlan.aKPlanes;
        uint32_t firstPlane = kAL1Iter * PLANES_PER_AL1;
        uint32_t remainingPlanes = conv3dParams.kdcin1() - firstPlane;
        uint32_t currentPlanes = remainingPlanes < PLANES_PER_AL1 ? remainingPlanes : PLANES_PER_AL1;
        const uint32_t storageM = CeilDiv(tiledParams.patchH * tiledParams.patchW, 16U) * 16U;
        uint32_t planeElements = storageM * conv3dParams.cin0();
        bool hasValidFmap = false;
        for (uint32_t plane = 0; plane < currentPlanes; ++plane) {
            uint32_t kd = (firstPlane + plane) / conv3dParams.cin1();
            int64_t inputD = static_cast<int64_t>(tiledParams.outputD + iterParams.dOutIter) * conv3dParams.sD() -
                             conv3dParams.padhead() + static_cast<int64_t>(kd) * conv3dParams.dD();
            if (!tiledParams.spatialFullPad && inputD >= 0 && inputD < conv3dParams.di()) {
                hasValidFmap = true;
                break;
            }
        }
        // 全 padding 分段跳过 Load3D/MMAD，缓冲描述与流水事件仍需更新。
        if (!hasValidFmap) {
            al1State.allPad = true;
            al1State.storageM = storageM;
            al1State.layout = LayoutFmapInL1::MakeLayout(
                1, 1, currentPlanes, tiledParams.patchH, tiledParams.patchW, conv3dParams.cin0());
            al1State.hiLoad = tiledParams.patchH;
            al1State.l1W = tiledParams.patchW;
            for (uint32_t i = 0; i < PAD_SIZE; ++i) {
                al1State.padList[i] = tiledParams.padList[i];
            }
            const uint32_t stageElements = tilePlan.al1StageBytes / sizeof(ElementFmap);
            const uint32_t validElements = currentPlanes * planeElements;
            if (stageElements > validElements) {
                // LOAD3D may read the aligned physical tail after the logical
                // payload. Initialize only that guard so the copied payload is
                // left untouched.
                AscendC::InitConstValueParams<ElementFmap> guardParams;
                guardParams.repeatTimes = 1;
                guardParams.blockNum = (stageElements - validElements) * sizeof(ElementFmap) / BYTE_PER_C0;
                guardParams.dstGap = 0;
                guardParams.initValue = 0;
                InitConstValue(l1ATensorList[l1ListId][validElements], guardParams);
            }
            return;
        }

        if constexpr (std::is_same_v<LayoutFmap, layout::NCDHW>) {
            uint32_t plane = 0;
            while (plane < currentPlanes) {
                uint32_t flatPlane = firstPlane + plane;
                uint32_t kd = flatPlane / conv3dParams.cin1();
                uint32_t cin1 = flatPlane % conv3dParams.cin1();
                uint32_t channelPlanes = Min(currentPlanes - plane, conv3dParams.cin1() - cin1);
                uint32_t actualChannels =
                    Min(channelPlanes * conv3dParams.cin0(), conv3dParams.cin() - cin1 * conv3dParams.cin0());
                int64_t inputD = static_cast<int64_t>(tiledParams.outputD + iterParams.dOutIter) * conv3dParams.sD() -
                                 conv3dParams.padhead() + static_cast<int64_t>(kd) * conv3dParams.dD();
                auto l1Plane = l1ATensorList[l1ListId][plane * planeElements];
                // 能否合并完整深度切片由描述中的几何参数决定，与消费端模式无关。
                // padding 将搬运范围划分为有效数据段和补零段。
                uint32_t depthSlices = 1;
                if (tiledParams.patchW == conv3dParams.wi() && cin1 == 0 && channelPlanes == conv3dParams.cin1() &&
                    inputD >= 0 && inputD < conv3dParams.di()) {
                    uint32_t maxDepthSlices =
                        Min((currentPlanes - plane) / conv3dParams.cin1(), static_cast<uint32_t>(65535));
                    depthSlices = 0;
                    while (depthSlices < maxDepthSlices) {
                        int64_t candidateD = inputD + static_cast<int64_t>(depthSlices) * conv3dParams.dD();
                        if (candidateD < 0 || candidateD >= conv3dParams.di()) {
                            break;
                        }
                        ++depthSlices;
                    }
                }
                if (!tiledParams.spatialFullPad && inputD >= 0 && inputD < conv3dParams.di()) {
                    hasValidFmap = true;
                    Conv3d6HdCoord gmOffset{
                        0, static_cast<uint32_t>(inputD), cin1,
                        tiledParams.inputH * conv3dParams.wi() + tiledParams.inputW};
                    CopyInputToL1(
                        l1Plane, gmBatchFmap[layoutFmap.GetOffset(gmOffset)], tiledParams.patchH, tiledParams.patchW,
                        actualChannels, channelPlanes, depthSlices, storageM);
                } else {
                    CopyInputToL1(
                        l1Plane, gmBatchFmap, tiledParams.patchH, tiledParams.patchW, actualChannels, channelPlanes, 1,
                        storageM, Conv::Tile::Conv3dL1Source::Zero);
                }
                plane += depthSlices * channelPlanes;
            }
        } else {
            for (uint32_t plane = 0; plane < currentPlanes; ++plane) {
                uint32_t flatPlane = firstPlane + plane;
                uint32_t kd = flatPlane / conv3dParams.cin1();
                uint32_t cin1 = flatPlane % conv3dParams.cin1();
                int64_t inputD = static_cast<int64_t>(tiledParams.outputD + iterParams.dOutIter) * conv3dParams.sD() -
                                 conv3dParams.padhead() + static_cast<int64_t>(kd) * conv3dParams.dD();
                auto l1Plane = l1ATensorList[l1ListId][plane * planeElements];
                if (!tiledParams.spatialFullPad && inputD >= 0 && inputD < conv3dParams.di()) {
                    hasValidFmap = true;
                    Conv3d6HdCoord gmOffset{
                        0, static_cast<uint32_t>(inputD), cin1,
                        tiledParams.inputH * conv3dParams.wi() + tiledParams.inputW};
                    static_assert(DEPENDENT_FALSE<TileCopy_>, "This Conv3D copy policy requires fixed NCDHW tiles.");
                } else {
                    AscendC::InitConstValueParams<ElementFmap> zeroParams;
                    zeroParams.repeatTimes = 1;
                    zeroParams.blockNum = storageM;
                    zeroParams.dstGap = 0;
                    zeroParams.initValue = 0;
                    InitConstValue(l1Plane, zeroParams);
                }
            }
        }
        const uint32_t stageElements = tilePlan.al1StageBytes / sizeof(ElementFmap);
        const uint32_t validElements = currentPlanes * planeElements;
        if (stageElements > validElements) {
            // LOAD3D may read the aligned physical tail after the logical
            // payload. Initialize only that guard so the copied payload is
            // left untouched.
            AscendC::InitConstValueParams<ElementFmap> guardParams;
            guardParams.repeatTimes = 1;
            guardParams.blockNum = (stageElements - validElements) * sizeof(ElementFmap) / BYTE_PER_C0;
            guardParams.dstGap = 0;
            guardParams.initValue = 0;
            InitConstValue(l1ATensorList[l1ListId][validElements], guardParams);
        }
        al1State.allPad = false;

        al1State.layout = LayoutFmapInL1::MakeLayout(
            1, 1, currentPlanes, tiledParams.patchH, tiledParams.patchW, conv3dParams.cin0());
        al1State.hiLoad = tiledParams.patchH;
        al1State.l1W = tiledParams.patchW;
        al1State.storageM = storageM;
        for (uint32_t i = 0; i < PAD_SIZE; ++i) {
            al1State.padList[i] = tiledParams.padList[i];
        }
    }

    // 装入指定权重K分段，更新对应L1缓冲的布局。
    CATLASS_DEVICE
    void LoadWeightKSegment(
        AscendC::GlobalTensor<ElementFilter> const& filterGm, uint32_t kBL1Iter, LayoutFilter const& layoutFilter,
        uint32_t l1ListId)
    {
        auto& bl1State = bl1TileStateList[l1ListId];
        iterParams.kBL1Iter = kBL1Iter;
        uint32_t currentNBL1 = iterParams.nBL1Iter == iterParams.maxNBL1Iter ? iterParams.nBL1TailAlign : tilePlan.nBL1;
        uint32_t currentKBL1 = iterParams.kBL1Iter == iterParams.maxKBL1Iter ?
                                   iterParams.kBL1Tail :
                                   tilePlan.bKPlanes * conv3dParams.khkwcin0();
        bl1State.layout = LayoutFilterInL1::template MakeLayout<ElementFilter>(currentKBL1, currentNBL1);
        if constexpr (std::is_same_v<LayoutFilter, layout::NCDHWFilter>) {
            const uint32_t firstPlane = iterParams.kBL1Iter * tilePlan.bKPlanes;
            const uint32_t coutStart = iterParams.nBL1Iter * tilePlan.nBL1;
            const uint32_t actualN = Min(currentNBL1, tiledParams.actualC - coutStart);
            const uint32_t cin = layoutFilter.orgShape(1);
            const uint32_t kd = layoutFilter.orgShape(2);
            const uint32_t kh = layoutFilter.orgShape(3);
            const uint32_t kw = layoutFilter.orgShape(4);
            auto srcLayout = tla::MakeLayout(
                tla::MakeShape(layoutFilter.orgShape(0), cin, kd, kh, kw),
                tla::MakeStride(
                    int64_t(cin) * kd * kh * kw, int64_t(kd) * kh * kw, int64_t(kh) * kw, int64_t(kw), tla::Int<1>{}));
            auto dstStorage = tla::MakeLayout<ElementFilter, layout::nZ>(currentKBL1, currentNBL1);
            auto dstLayout =
                tla::MakeLayout(dstStorage.shape(), dstStorage.stride(), tla::MakeShape(currentKBL1, actualN));
            auto src = tla::MakeTensor(
                filterGm, srcLayout,
                tla::MakeCoord(
                    coutStart, (firstPlane % conv3dParams.cin1()) * conv3dParams.cin0(),
                    firstPlane / conv3dParams.cin1(), uint32_t(0), uint32_t(0)),
                Arch::PositionGM{});
            auto dst = tla::MakeTensor(l1BTensorList[l1ListId], dstLayout, Arch::PositionL1{});
            typename TileCopy_::template CopyGmToL1B<decltype(src), decltype(dst)>{}(dst, src);
        } else {
            Conv3dFracZ3dCoord gmTileFilterOffset{
                iterParams.kBL1Iter * tilePlan.bKPlanes * conv3dParams.khkw(), iterParams.nBL1Iter * tilePlan.nBL1};
            auto gmTileFiler = filterGm[layoutFilter.GetOffset(gmTileFilterOffset)];
            static_assert(DEPENDENT_FALSE<TileCopy_>, "This Conv3D copy policy requires fixed NCDHW tiles.");
        }
    }

    // 累加一个L0-K块：L1→L0A/L0B搬运、同步及MMAD；首次有效累加时处理Bias。
    CATLASS_DEVICE
    void AccumulateKTile(const uint16_t& l0abFlag, uint32_t l1aListId, uint32_t l1bListId)
    {
        auto const& al1State = al1TileStateList[l1aListId];
        auto const& bl1State = bl1TileStateList[l1bListId];

        if (al1State.allPad) {
            AdvanceKTileIndices();
            return;
        }

        auto l0ATile = l0ATensorList[l0abFlag];
        auto l0BTile = l0BTensorList[l0abFlag];
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[l0abFlag]);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[l0abFlag]);
        uint32_t currentKL0 = iterParams.kIter == iterParams.maxKL0Iter ? iterParams.kL0Tail : tilePlan.kL0;
        uint32_t kStartPt = iterParams.kAL0Iter * tilePlan.kL0;
        uint32_t mStartPt = 0;
        uint32_t l1W = tiledParams.patchW;
        if constexpr (IS_FIXED_OUTPUT_TILE && TileCopy_::USE_M_MODE) {
            // M-mode 将完整输入行保留在 AL1；多个 L0 M 块通过推进 Load3D 的 M 起点消费该行。
            mStartPt = iterParams.mAL0Iter * tilePlan.mL0;
            mStartPt += (tiledParams.flatMStart + iterParams.mAL1Iter * tilePlan.mAL1) % conv3dParams.wo();
        } else if constexpr (!IS_FIXED_OUTPUT_TILE) {
            mStartPt = iterParams.mL0IsDivisibleByWo ?
                           iterParams.mAL0Iter * tilePlan.mL0 + iterParams.hwStartPos % conv3dParams.wo() :
                           iterParams.mAL0Iter * tilePlan.mL0 +
                               (iterParams.hwStartPos + iterParams.mAL1Iter * tilePlan.mAL1) % conv3dParams.wo();
            l1W = conv3dParams.wi();
        }
        LayoutAInL0 layoutAInL0 = LayoutAInL0::template MakeLayout<ElementFilter>(tileParams.l0CurrentM, currentKL0);
        auto aDstStorage = tla::MakeLayout<ElementFmap, LayoutAInL0>(tileParams.l0CurrentM, currentKL0);
        // 当前 AL1 布局的 D 维为 1，跨深度的平面已计入 C1 维。
        auto aSrcShape = tla::MakeShape(
            uint32_t(1), al1State.layout.orgShape(1), al1State.layout.orgShape(2), al1State.hiLoad, al1State.l1W,
            tla::Int<16>{});
        auto aSrcLayout = tla::MakeLayout(
            aSrcShape, tla::MakeStride(
                           int64_t(0), int64_t(al1State.layout.orgShape(2)) * al1State.storageM * 16,
                           int64_t(al1State.storageM) * 16, int64_t(al1State.l1W) * 16, tla::Int<16>{}, tla::Int<1>{}));
        auto aDstLayout = tla::MakeLayout(
            aDstStorage.shape(), aDstStorage.stride(),
            tla::MakeShape(tileParams.l0ActualM == 0 ? tileParams.l0CurrentM : tileParams.l0ActualM, currentKL0));
        auto src = tla::MakeTensor(l1ATensorList[l1aListId], aSrcLayout, Arch::PositionL1{});
        auto dst = tla::MakeTensor(l0ATile, aDstLayout, Arch::PositionL0A{});
        typename TileCopy_::template CopyL1ToL0A<decltype(src), decltype(dst)> copyL1ToL0A(
            conv3dParams.sW(), conv3dParams.sH(), conv3dParams.kw(), conv3dParams.kh(), conv3dParams.dW(),
            conv3dParams.dH());
        copyL1ToL0A(dst, src, al1State.padList, tla::MakeCoord(mStartPt, kStartPt));

        MatrixCoord l1TileFilterOffset{iterParams.kBL0Iter * tilePlan.kL0, iterParams.nBL0Iter * tilePlan.nL0};
        auto l1BTile = l1BTensorList[l1bListId][bl1State.layout.GetOffset(l1TileFilterOffset)];
        LayoutBInL0 layoutBInL0 = LayoutBInL0::template MakeLayout<ElementFilter>(currentKL0, tileParams.l0CurrentN);
        auto bSrc = tla::MakeTensor(
            l1BTile,
            tla::MakeLayout<ElementFilter, layout::nZ>(bl1State.layout.orgShape(0), bl1State.layout.orgShape(1)),
            tla::MakeCoord(uint32_t(0), uint32_t(0)), Arch::PositionL1{});
        auto bDst = tla::MakeTensor(
            l0BTile, tla::MakeLayout<ElementFilter, layout::nZ>(currentKL0, tileParams.l0CurrentN),
            Arch::PositionL0B{});
        Gemm::Tile::TileCopyTla<ArchTag, decltype(bSrc), decltype(bDst)>{}(bDst, bSrc);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0AEventList[l0abFlag]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0BEventList[l0abFlag]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0AEventList[l0abFlag]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0BEventList[l0abFlag]);
        auto l0CTile = l0CTensorList[l0CListId];
        auto& l0CState = l0CTileStateList[l0CListId];
        if constexpr (!ENABLE_UNIT_FLAG) {
            // 各空间模式统一在首次有效 MMAD 前等待，避免覆盖仍由 Fixpipe 读取的 L0C。
            // 全 padding 的 K 段已提前返回；若驻留路径已取得所有权，AcquireOutputBuffer 不重复等待。
            if (!l0CState.hasMmad) {
                AcquireOutputBuffer(l0CListId);
            }
        }
        uint8_t unitFlag = 0b00;
        if constexpr (ENABLE_UNIT_FLAG) {
            if (iterParams.kIter == iterParams.ddr2l0LoopK - 1) {
                unitFlag = 0b11;
            } else {
                unitFlag = 0b10;
            }
        }
        if (!l0CState.hasMmad) {
            if (HasBias()) {
                LoadBiasToBuffer();
                tileMmad(
                    l0CTile, l0ATile, l0BTile, l0BiasTensor, tileParams.l0CurrentM, tileParams.l0CurrentN, currentKL0,
                    true, unitFlag);
                ReleaseBiasBuffer();
            } else {
                tileMmad(
                    l0CTile, l0ATile, l0BTile, tileParams.l0CurrentM, tileParams.l0CurrentN, currentKL0, true,
                    unitFlag);
            }
        } else {
            tileMmad(
                l0CTile, l0ATile, l0BTile, tileParams.l0CurrentM, tileParams.l0CurrentN, currentKL0, false, unitFlag);
        }
        l0CState.hasMmad = true;
        // 两个 M_MTE1 事件槽限制尚未完成的 L0A/B 使用者数量，只有 MMAD 完成后才能复用槽位。
        // 额外周期性等待 PIPE_M 不会增加缓冲依赖保障，反而会打断流水重叠。
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[l0abFlag]);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[l0abFlag]);
        AdvanceKTileIndices();
    }

    // 处理少见的全 padding 输出：BL1 至少容纳一个 16×16 分形块。
    // 仅在其消费者释放后借用该空间，随后将 B 标记为失效；不额外预留 L1，也不借用未检查的 AL1 空间。
    CATLASS_DEVICE
    void InitializeFullyPaddedOutput()
    {
        static_assert(std::is_same_v<ElementFmap, ElementFilter>);
        ReleaseWeightL1Buffer(l1BListId);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[l1BListId]);
        l1BReleasePublished[l1BListId] = false;

        AscendC::InitConstValueParams<ElementFilter> zero;
        zero.repeatTimes = 1;
        zero.blockNum = 16;
        zero.dstGap = 0;
        zero.initValue = 0;
        AscendC::InitConstValue(l1BTensorList[l1BListId], zero);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[l1BListId]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[l1BListId]);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[0]);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[0]);
        AscendC::LoadData2DParamsV2 load;
        load.mStartPosition = 0;
        load.kStartPosition = 0;
        load.mStep = 1;
        load.kStep = 1;
        load.srcStride = 1;
        load.dstStride = 1;
        load.ifTranspose = false;
        for (uint32_t i = 0; i < tileParams.l0CurrentM / 16; ++i)
            AscendC::LoadData(l0ATensorList[0][i * 256], l1BTensorList[l1BListId], load);
        for (uint32_t i = 0; i < tileParams.l0CurrentN / 16; ++i)
            AscendC::LoadData(l0BTensorList[0][i * 256], l1BTensorList[l1BListId], load);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0AEventList[0]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0AEventList[0]);
        // 全 padding 输出也会通过 MMAD 写 L0C，必须先取得该阶段的所有权。
        if constexpr (!ENABLE_UNIT_FLAG)
            AcquireOutputBuffer(l0CListId);
        if (HasBias()) {
            LoadBiasToBuffer();
            tileMmad(
                l0CTensorList[l0CListId], l0ATensorList[0], l0BTensorList[0], l0BiasTensor, tileParams.l0CurrentM,
                tileParams.l0CurrentN, 16, true);
            ReleaseBiasBuffer();
        } else {
            tileMmad(
                l0CTensorList[l0CListId], l0ATensorList[0], l0BTensorList[0], tileParams.l0CurrentM,
                tileParams.l0CurrentN, 16, true);
        }
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[0]);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[0]);
        ReleaseWeightL1Buffer(l1BListId);
        forceReloadBL1 = true;
        l0CTileStateList[l0CListId].hasMmad = true;
    }

    CATLASS_DEVICE
    void AdvanceKTileIndices()
    {
        ++iterParams.kAL0Iter;
        if (iterParams.kAL0Iter == iterParams.multiKAL1) {
            iterParams.kAL0Iter = 0;
        }
        ++iterParams.kBL0Iter;
        if (iterParams.kBL0Iter == iterParams.multiKBL1) {
            iterParams.kBL0Iter = 0;
        }
    }
};
} // namespace Catlass::Conv::Block

#endif // 头文件保护：CATLASS_CONV_BLOCK_BLOCK_CONV3D_ASCEND950_TLA_HPP
