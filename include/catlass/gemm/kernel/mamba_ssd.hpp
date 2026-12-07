/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_GEMM_KERNEL_MAMBA_SSD_HPP
#define CATLASS_GEMM_KERNEL_MAMBA_SSD_HPP

#include <type_traits>

#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/epilogue/tile/copy_gm_to_ub_tla.hpp"
#include "catlass/epilogue/tile/copy_ub_to_l1_tla.hpp"
#include "catlass/layout/layout.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

// 每个 AI Core 顺序处理一个 head：AIC 完成四次矩阵乘，两个 AIV 按行处理向量和递推。
namespace Catlass::Gemm::Kernel {

// B/EH/G/NC 为运行时维度，L/D/N 为编译期维度。
struct Mamba2SsdParams {
    GM_ADDR x{nullptr};                  // [B,EH,D,NC,L]，ElementInput
    GM_ADDR b{nullptr};                  // [B,G,N,NC,L]，ElementInput
    GM_ADDR c{nullptr};                  // [B,G,N,NC,L]，ElementInput
    GM_ADDR delta{nullptr};              // [B,EH,NC,L]，ElementInput
    GM_ADDR cumsumDelta{nullptr};        // [B,EH,NC,L]，float
    GM_ADDR d{nullptr};                  // [EH,1] 或 [EH,D]，ElementInput
    GM_ADDR z{nullptr};                  // [B,EH,D,NC,L]，ElementInput
    GM_ADDR initialState{nullptr};       // [B,EH,D,N]，ElementInitialState
    GM_ADDR y{nullptr};                  // [B,EH,D,NC,L]，ElementOutput
    GM_ADDR intermediateStates{nullptr}; // [B,EH,NC,D,N]，ElementIntermediateState
    GM_ADDR fState{nullptr};             // [B,EH,D,N]，ElementFState
    uint32_t batch{0};
    uint32_t expandedHeads{0};
    uint32_t groupCount{0};
    uint32_t chunkCount{0};
};

// FP32 状态常驻 UB，L1 低精度快照供 StateC 读取。
template <
    class BlockMmadBC, class BlockMmadStateC, class BlockMmadWX, class BlockMmadXB, class BlockEpilogueIntra,
    class BlockPrologueState, class BlockEpilogueStateOutput, class BlockEpilogueStateUpdate, class BlockEpilogueOutput,
    bool HAS_INITIAL_STATE = false, class ElementInitialState_ = typename BlockMmadBC::ElementA,
    class ElementIntermediateState_ = typename BlockMmadBC::ElementA,
    class ElementFState_ = typename BlockMmadBC::ElementA>
class Mamba2SsdKernel950 {
public:
    using ArchTag = typename BlockMmadBC::ArchTag;
    using OutputPolicy = typename BlockEpilogueOutput::DispatchPolicy;
    using StateUpdatePolicy = typename BlockEpilogueStateUpdate::DispatchPolicy;
    using ElementInput = typename BlockMmadBC::ElementA;
    using ElementOutput = typename BlockEpilogueOutput::ElementOutput;
    using ElementCompute = float;
    using ElementInitialState = ElementInitialState_;
    using ElementIntermediateState = ElementIntermediateState_;
    using ElementFState = ElementFState_;

    static constexpr bool HAS_D = OutputPolicy::HAS_D;
    static constexpr bool D_HAS_HDIM = OutputPolicy::D_HAS_HDIM;
    static constexpr bool HAS_Z = OutputPolicy::HAS_Z;
    static constexpr bool STORE_INTERMEDIATE_STATE = StateUpdatePolicy::STORE_INTERMEDIATE_STATE;

    static constexpr uint32_t L = BlockMmadBC::M;
    static constexpr uint32_t D = BlockMmadStateC::M;
    static constexpr uint32_t N = BlockMmadBC::K;
    static constexpr uint32_t AIV_NUM = Gemm::MAMBA2_SSD_AIV_NUM;
    static constexpr uint32_t LOCAL_L = L / AIV_NUM;
    static constexpr uint32_t LOCAL_D = D / AIV_NUM;
    static constexpr uint32_t LOCAL_N = N / AIV_NUM;
    static constexpr uint32_t L1_STAGES = Gemm::MAMBA2_SSD_L1_STAGES;

    // 分片后的 L1 zN 行数仍须按 16 对齐。
    static_assert(L > 0 && D > 0 && N > 0 && L % 32 == 0 && D % 32 == 0 && N % 32 == 0);
    static_assert(BlockMmadBC::N == L && BlockMmadStateC::N == L && BlockMmadStateC::K == N);
    static_assert(BlockMmadWX::M == D && BlockMmadWX::N == L && BlockMmadWX::K == L);
    static_assert(BlockMmadXB::M == D && BlockMmadXB::N == N && BlockMmadXB::K == L);
    static_assert(BlockEpilogueIntra::ROWS == LOCAL_L && BlockEpilogueIntra::COLS == L);
    static_assert(BlockPrologueState::ROWS == LOCAL_N && BlockPrologueState::COLS == L);
    static_assert(BlockEpilogueStateOutput::ROWS == LOCAL_D && BlockEpilogueStateOutput::COLS == L);
    static_assert(BlockEpilogueOutput::ROWS == LOCAL_D && BlockEpilogueOutput::COLS == L);
    static_assert(BlockEpilogueStateUpdate::ROWS == LOCAL_D && BlockEpilogueStateUpdate::COLS == N);

    static_assert(std::is_same_v<ArchTag, Arch::Ascend950>);
    static_assert(std::is_same_v<ElementInput, half> || std::is_same_v<ElementInput, bfloat16_t>);
    static_assert(std::is_same_v<ElementOutput, half> || std::is_same_v<ElementOutput, bfloat16_t>);
    static_assert(std::is_same_v<ElementInitialState, half> || std::is_same_v<ElementInitialState, bfloat16_t>);
    static_assert(
        std::is_same_v<ElementIntermediateState, half> || std::is_same_v<ElementIntermediateState, bfloat16_t>);
    static_assert(std::is_same_v<ElementFState, half> || std::is_same_v<ElementFState, bfloat16_t>);

    using Params = Mamba2SsdParams;

    static bool CanImplement(Params const& params)
    {
        if (params.batch == 0 || params.expandedHeads == 0 || params.groupCount == 0 || params.chunkCount == 0) {
            return false;
        }
        return params.expandedHeads % params.groupCount == 0;
    }

    CATLASS_DEVICE
    Mamba2SsdKernel950() = default;

    // 分配片上视图，按 head/chunk 编排 Block，并在结束前排空同步。
    CATLASS_DEVICE void operator()(Params const& params)
    {
        // MIX_AIC_1_2 中两个 AIV 与对应 AIC 使用同一任务编号。
        uint64_t taskCount = uint64_t(params.batch) * params.expandedHeads;
        uint32_t coreNum = AscendC::GetBlockNum();
        uint32_t coreIdx = AscendC::GetBlockIdx();
#ifdef __DAV_VEC__
        coreIdx /= AscendC::GetSubBlockNum();
#endif
        if (coreIdx >= taskCount) {
            return;
        }

        AscendC::GlobalTensor<ElementInput> gX, gB, gC, gDelta, gD, gZ;
        AscendC::GlobalTensor<float> gCumsumDelta;
        AscendC::GlobalTensor<ElementOutput> gY;
        AscendC::GlobalTensor<ElementInitialState> gInitialState;
        AscendC::GlobalTensor<ElementIntermediateState> gIntermediateStates;
        AscendC::GlobalTensor<ElementFState> gFState;
        gX.SetGlobalBuffer(reinterpret_cast<__gm__ ElementInput*>(params.x));
        gB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementInput*>(params.b));
        gC.SetGlobalBuffer(reinterpret_cast<__gm__ ElementInput*>(params.c));
        gDelta.SetGlobalBuffer(reinterpret_cast<__gm__ ElementInput*>(params.delta));
        gCumsumDelta.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.cumsumDelta));
        gY.SetGlobalBuffer(reinterpret_cast<__gm__ ElementOutput*>(params.y));
        gFState.SetGlobalBuffer(reinterpret_cast<__gm__ ElementFState*>(params.fState));
        if constexpr (HAS_D) {
            gD.SetGlobalBuffer(reinterpret_cast<__gm__ ElementInput*>(params.d));
        }
        if constexpr (HAS_Z) {
            gZ.SetGlobalBuffer(reinterpret_cast<__gm__ ElementInput*>(params.z));
        }
        if constexpr (HAS_INITIAL_STATE) {
            gInitialState.SetGlobalBuffer(reinterpret_cast<__gm__ ElementInitialState*>(params.initialState));
        }
        if constexpr (STORE_INTERMEDIATE_STATE) {
            gIntermediateStates.SetGlobalBuffer(
                reinterpret_cast<__gm__ ElementIntermediateState*>(params.intermediateStates));
        }

        // C/B/X 使用双槽预取，state/W/BTilde 各占一个共享 L1 槽。
        constexpr uint32_t L1_C_STAGE_BYTES = N * L * sizeof(ElementInput);
        constexpr uint32_t L1_B_STAGE_BYTES = N * L * sizeof(ElementInput);
        constexpr uint32_t L1_X_STAGE_BYTES = D * L * sizeof(ElementInput);
        constexpr uint32_t L1_STATE_BYTES = D * N * sizeof(ElementInput);
        constexpr uint32_t L1_W_BYTES = L * L * sizeof(ElementInput);
        constexpr uint32_t L1_TILDE_B_BYTES = N * L * sizeof(ElementInput);

        constexpr uint32_t L1_C_OFFSET = 0;
        constexpr uint32_t L1_B_OFFSET = L1_C_OFFSET + L1_STAGES * L1_C_STAGE_BYTES;
        constexpr uint32_t L1_X_OFFSET = L1_B_OFFSET + L1_STAGES * L1_B_STAGE_BYTES;
        constexpr uint32_t L1_STATE_OFFSET = L1_X_OFFSET + L1_STAGES * L1_X_STAGE_BYTES;
        constexpr uint32_t L1_W_OFFSET = L1_STATE_OFFSET + L1_STATE_BYTES;
        constexpr uint32_t L1_TILDE_B_OFFSET = L1_W_OFFSET + L1_W_BYTES;
        constexpr uint32_t L1_USED_BYTES = L1_TILDE_B_OFFSET + L1_TILDE_B_BYTES;
        static_assert(L1_USED_BYTES <= ArchTag::L1_SIZE);

        AscendC::LocalTensor<ElementInput> l1CTensorList[L1_STAGES];
        AscendC::LocalTensor<ElementInput> l1BTensorList[L1_STAGES];
        AscendC::LocalTensor<ElementInput> l1XTensorList[L1_STAGES];
        for (uint32_t stage = 0; stage < L1_STAGES; ++stage) {
            l1CTensorList[stage] =
                resource.l1Buf.template GetBufferByByte<ElementInput>(L1_C_OFFSET + stage * L1_C_STAGE_BYTES);
            l1BTensorList[stage] =
                resource.l1Buf.template GetBufferByByte<ElementInput>(L1_B_OFFSET + stage * L1_B_STAGE_BYTES);
            l1XTensorList[stage] =
                resource.l1Buf.template GetBufferByByte<ElementInput>(L1_X_OFFSET + stage * L1_X_STAGE_BYTES);
        }
        auto l1StateTensor = resource.l1Buf.template GetBufferByByte<ElementInput>(L1_STATE_OFFSET);
        auto l1WTensor = resource.l1Buf.template GetBufferByByte<ElementInput>(L1_W_OFFSET);
        auto l1TildeBTensor = resource.l1Buf.template GetBufferByByte<ElementInput>(L1_TILDE_B_OFFSET);

        // M/W 按 LOCAL_L 行分片，B 按 LOCAL_N 行分片，Y/state 按 LOCAL_D 行分片。
        constexpr uint32_t UB_M_BYTES = LOCAL_L * L * sizeof(ElementCompute);
        constexpr uint32_t UB_Y_COMPUTE_BYTES = LOCAL_D * L * sizeof(ElementCompute);
        constexpr uint32_t UB_STATE_COMPUTE_BYTES = LOCAL_D * N * sizeof(ElementCompute);
        constexpr uint32_t UB_B_BYTES = LOCAL_N * L * sizeof(ElementInput);
        // 每个 NZ 列块增加 32B padding，打散向量散写的 UB bank 映射。
        constexpr uint32_t UB_W_MMAD_BYTES = (LOCAL_L + 1) * L * sizeof(ElementInput);
        constexpr uint32_t UB_TILDE_B_MMAD_BYTES = (LOCAL_N + 1) * L * sizeof(ElementInput);
        constexpr uint32_t UB_X_BYTES = HAS_D ? LOCAL_D * L * sizeof(ElementInput) : 0;
        constexpr uint32_t UB_Z_BYTES = HAS_Z ? LOCAL_D * L * sizeof(ElementInput) : 0;
        // 状态 IO 共用一片 UB，RowMajor 用于初始化和末块输出，带 padding 的 NZ 用于 L1 快照。
        constexpr uint32_t UB_STATE_IO_BYTES = (LOCAL_D + 1) * N * sizeof(ElementInput);
        constexpr uint32_t UB_Y_OUTPUT_BYTES = LOCAL_D * L * sizeof(ElementOutput);
        constexpr uint32_t UB_FLOAT_VECTOR_BYTES = RoundUp<BYTE_PER_BLK>(L * sizeof(ElementCompute));
        constexpr uint32_t UB_DELTA_BYTES = RoundUp<BYTE_PER_BLK>(L * sizeof(ElementInput));
        constexpr uint32_t UB_STATE_DECAY_BYTES = RoundUp<BYTE_PER_BLK>(sizeof(ElementCompute));
        constexpr uint32_t UB_D_BYTES = HAS_D ? RoundUp<BYTE_PER_BLK>(LOCAL_D * sizeof(ElementInput)) : 0;

        // YStateRaw 与 StateChunk 共用结果槽；M、YState、YIntra 各自独立。
        constexpr uint32_t UB_M_OFFSET = 0;
        constexpr uint32_t UB_Y_STATE_RAW_OFFSET = UB_M_OFFSET + UB_M_BYTES;
        constexpr uint32_t UB_STATE_OFFSET = UB_Y_STATE_RAW_OFFSET + Max(UB_Y_COMPUTE_BYTES, UB_STATE_COMPUTE_BYTES);
        constexpr uint32_t UB_Y_STATE_OFFSET = UB_STATE_OFFSET + UB_STATE_COMPUTE_BYTES;
        constexpr uint32_t UB_Y_INTRA_OFFSET = UB_Y_STATE_OFFSET + UB_Y_COMPUTE_BYTES;
        constexpr uint32_t UB_B_OFFSET = UB_Y_INTRA_OFFSET + UB_Y_COMPUTE_BYTES;
        constexpr uint32_t UB_W_MMAD_OFFSET = UB_B_OFFSET + UB_B_BYTES;
        constexpr uint32_t UB_TILDE_B_MMAD_OFFSET = UB_W_MMAD_OFFSET + UB_W_MMAD_BYTES;
        constexpr uint32_t UB_X_OFFSET = UB_TILDE_B_MMAD_OFFSET + UB_TILDE_B_MMAD_BYTES;
        constexpr uint32_t UB_Z_OFFSET = UB_X_OFFSET + UB_X_BYTES;
        constexpr uint32_t UB_STATE_IO_OFFSET = UB_Z_OFFSET + UB_Z_BYTES;
        constexpr uint32_t UB_Y_OUTPUT_OFFSET = UB_STATE_IO_OFFSET + UB_STATE_IO_BYTES;
        constexpr uint32_t UB_CUMSUM_DELTA_OFFSET = UB_Y_OUTPUT_OFFSET + UB_Y_OUTPUT_BYTES;
        constexpr uint32_t UB_DELTA_OFFSET = UB_CUMSUM_DELTA_OFFSET + UB_FLOAT_VECTOR_BYTES;
        constexpr uint32_t UB_DELTA_FLOAT_OFFSET = UB_DELTA_OFFSET + UB_DELTA_BYTES;
        constexpr uint32_t UB_STATE_SCALE_OFFSET = UB_DELTA_FLOAT_OFFSET + UB_FLOAT_VECTOR_BYTES;
        constexpr uint32_t UB_STATE_DECAY_OFFSET = UB_STATE_SCALE_OFFSET + UB_FLOAT_VECTOR_BYTES;
        constexpr uint32_t UB_D_OFFSET = UB_STATE_DECAY_OFFSET + UB_STATE_DECAY_BYTES;
        constexpr uint32_t UB_USED_BYTES = UB_D_OFFSET + UB_D_BYTES;
        static_assert(UB_USED_BYTES <= ArchTag::UB_SIZE);

        auto ubMTensor = resource.ubBuf.template GetBufferByByte<ElementCompute>(UB_M_OFFSET);
        auto ubYStateRawTensor = resource.ubBuf.template GetBufferByByte<ElementCompute>(UB_Y_STATE_RAW_OFFSET);
        auto ubStateChunkTensor = resource.ubBuf.template GetBufferByByte<ElementCompute>(UB_Y_STATE_RAW_OFFSET);
        auto ubYIntraTensor = resource.ubBuf.template GetBufferByByte<ElementCompute>(UB_Y_INTRA_OFFSET);

#ifdef __DAV_VEC__
        uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        uint32_t dRowOffset = subBlockIdx * LOCAL_D;
        uint32_t nRowOffset = subBlockIdx * LOCAL_N;

        auto ubStateTensor = resource.ubBuf.template GetBufferByByte<ElementCompute>(UB_STATE_OFFSET);
        auto ubYStateTensor = resource.ubBuf.template GetBufferByByte<ElementCompute>(UB_Y_STATE_OFFSET);
        auto ubBTensor = resource.ubBuf.template GetBufferByByte<ElementInput>(UB_B_OFFSET);
        auto ubWMmadTensor = resource.ubBuf.template GetBufferByByte<ElementInput>(UB_W_MMAD_OFFSET);
        auto ubTildeBMmadTensor = resource.ubBuf.template GetBufferByByte<ElementInput>(UB_TILDE_B_MMAD_OFFSET);
        auto ubXTensor = resource.ubBuf.template GetBufferByByte<ElementInput>(UB_X_OFFSET);
        auto ubZTensor = resource.ubBuf.template GetBufferByByte<ElementInput>(UB_Z_OFFSET);
        auto ubInitialStateTensor = resource.ubBuf.template GetBufferByByte<ElementInitialState>(UB_STATE_IO_OFFSET);
        auto ubStateMmadTensor = resource.ubBuf.template GetBufferByByte<ElementInput>(UB_STATE_IO_OFFSET);
        auto ubIntermediateStateTensor =
            resource.ubBuf.template GetBufferByByte<ElementIntermediateState>(UB_STATE_IO_OFFSET);
        auto ubFStateTensor = resource.ubBuf.template GetBufferByByte<ElementFState>(UB_STATE_IO_OFFSET);
        auto ubYOutputTensor = resource.ubBuf.template GetBufferByByte<ElementOutput>(UB_Y_OUTPUT_OFFSET);
        auto ubCumsumDeltaTensor = resource.ubBuf.template GetBufferByByte<ElementCompute>(UB_CUMSUM_DELTA_OFFSET);
        auto ubDeltaTensor = resource.ubBuf.template GetBufferByByte<ElementInput>(UB_DELTA_OFFSET);
        auto ubDeltaFloatTensor = resource.ubBuf.template GetBufferByByte<ElementCompute>(UB_DELTA_FLOAT_OFFSET);
        auto ubStateScaleTensor = resource.ubBuf.template GetBufferByByte<ElementCompute>(UB_STATE_SCALE_OFFSET);
        auto ubStateDecayTensor = resource.ubBuf.template GetBufferByByte<ElementCompute>(UB_STATE_DECAY_OFFSET);
        auto ubDTensor = resource.ubBuf.template GetBufferByByte<ElementInput>(UB_D_OFFSET);
#endif

        auto l1StateLayout = tla::MakeLayout<ElementInput, layout::zN>(D, N);
        auto l1StateTensorTla = tla::MakeTensor(l1StateTensor, l1StateLayout, Arch::PositionL1{});

#ifdef __DAV_CUBE__
        // Fixpipe 使用完整输出形状和 SPLIT_M，每个 AIV 只分配半矩阵。
        auto fullMLayout = tla::MakeLayout<ElementCompute, layout::RowMajor>(L, L);
        auto fullYLayout = tla::MakeLayout<ElementCompute, layout::RowMajor>(D, L);
        auto fullStateLayout = tla::MakeLayout<ElementCompute, layout::RowMajor>(D, N);
        auto ubMTensorFull = tla::MakeTensor(ubMTensor, fullMLayout, Arch::PositionUB{});
        auto ubYStateRawTensorFull = tla::MakeTensor(ubYStateRawTensor, fullYLayout, Arch::PositionUB{});
        auto ubYIntraTensorFull = tla::MakeTensor(ubYIntraTensor, fullYLayout, Arch::PositionUB{});
        auto ubStateChunkTensorFull = tla::MakeTensor(ubStateChunkTensor, fullStateLayout, Arch::PositionUB{});
        auto l1CLayout = tla::MakeLayout<ElementInput, layout::zN>(N, L);
        auto l1XLayout = tla::MakeLayout<ElementInput, layout::zN>(D, L);
        auto l1WReadLayout = tla::MakeLayout<ElementInput, layout::nZ>(L, L);
        auto l1TildeBReadLayout = tla::MakeLayout<ElementInput, layout::nZ>(L, N);
        auto l1WReadTensor = tla::MakeTensor(l1WTensor, l1WReadLayout, Arch::PositionL1{});
        auto l1TildeBReadTensor = tla::MakeTensor(l1TildeBTensor, l1TildeBReadLayout, Arch::PositionL1{});
#endif

#ifdef __DAV_VEC__
        auto localMRowMajorLayout =
            tla::MakeLayout(tla::MakeShape(LOCAL_L, L), tla::MakeStride(int64_t(L), tla::Int<1>{}));
        auto localBRowMajorLayout =
            tla::MakeLayout(tla::MakeShape(LOCAL_N, L), tla::MakeStride(int64_t(L), tla::Int<1>{}));
        auto localYRowMajorLayout =
            tla::MakeLayout(tla::MakeShape(LOCAL_D, L), tla::MakeStride(int64_t(L), tla::Int<1>{}));
        auto localStateRowMajorLayout =
            tla::MakeLayout(tla::MakeShape(LOCAL_D, N), tla::MakeStride(int64_t(N), tla::Int<1>{}));
        auto chunkVectorLayout = tla::MakeLayout(tla::MakeShape(L), tla::MakeStride(tla::Int<1>{}));
        auto stateDecayLayout = tla::MakeLayout(tla::MakeShape(uint32_t(1)), tla::MakeStride(tla::Int<1>{}));
        auto dVectorLayout =
            tla::MakeLayout(tla::MakeShape(uint32_t(D_HAS_HDIM ? LOCAL_D : 1)), tla::MakeStride(tla::Int<1>{}));

        auto ubMTensorTla = tla::MakeTensor(ubMTensor, localMRowMajorLayout, Arch::PositionUB{});
        // 列块 padding 由 Copy 跳过，L1 保持紧密布局。
        auto wNzLayout = tla::MakeLayout<ElementInput, layout::zN>(LOCAL_L, L);
        auto wPaddedLayout = tla::MakeLayout(
            wNzLayout.shape(),
            tla::MakeStride(
                tla::get<0>(wNzLayout.stride()),
                tla::MakeStride(tla::Int<1>{}, tla::Int<(LOCAL_L + 1) * BYTE_PER_BLK / sizeof(ElementInput)>{})),
            wNzLayout.originShape());
        auto ubWMmadTensorTla = tla::MakeTensor(ubWMmadTensor, wPaddedLayout, Arch::PositionUB{});
        auto ubDeltaTensorTla = tla::MakeTensor(ubDeltaTensor, chunkVectorLayout, Arch::PositionUB{});
        auto ubDeltaFloatTensorTla = tla::MakeTensor(ubDeltaFloatTensor, chunkVectorLayout, Arch::PositionUB{});
        auto ubCumsumDeltaTensorTla = tla::MakeTensor(ubCumsumDeltaTensor, chunkVectorLayout, Arch::PositionUB{});

        auto ubBTensorTla = tla::MakeTensor(ubBTensor, localBRowMajorLayout, Arch::PositionUB{});
        auto bTildeNzLayout = tla::MakeLayout<ElementInput, layout::zN>(LOCAL_N, L);
        auto bTildePaddedLayout = tla::MakeLayout(
            bTildeNzLayout.shape(),
            tla::MakeStride(
                tla::get<0>(bTildeNzLayout.stride()),
                tla::MakeStride(tla::Int<1>{}, tla::Int<(LOCAL_N + 1) * BYTE_PER_BLK / sizeof(ElementInput)>{})),
            bTildeNzLayout.originShape());
        auto ubTildeBMmadTensorTla = tla::MakeTensor(ubTildeBMmadTensor, bTildePaddedLayout, Arch::PositionUB{});
        auto ubStateScaleTensorTla = tla::MakeTensor(ubStateScaleTensor, chunkVectorLayout, Arch::PositionUB{});
        auto ubStateDecayTensorTla = tla::MakeTensor(ubStateDecayTensor, stateDecayLayout, Arch::PositionUB{});

        auto ubYStateRawTensorTla = tla::MakeTensor(ubYStateRawTensor, localYRowMajorLayout, Arch::PositionUB{});
        auto ubYStateTensorTla = tla::MakeTensor(ubYStateTensor, localYRowMajorLayout, Arch::PositionUB{});
        auto ubYIntraTensorTla = tla::MakeTensor(ubYIntraTensor, localYRowMajorLayout, Arch::PositionUB{});

        auto ubStateChunkTensorTla = tla::MakeTensor(ubStateChunkTensor, localStateRowMajorLayout, Arch::PositionUB{});
        auto ubStateTensorTla = tla::MakeTensor(ubStateTensor, localStateRowMajorLayout, Arch::PositionUB{});
        auto ubInitialStateTensorTla =
            tla::MakeTensor(ubInitialStateTensor, localStateRowMajorLayout, Arch::PositionUB{});
        auto ubStateMmadTensorTla = tla::MakeTensor(ubStateMmadTensor, localStateRowMajorLayout, Arch::PositionUB{});
        auto stateNzLayout = tla::MakeLayout<ElementInput, layout::zN>(LOCAL_D, N);
        auto statePaddedLayout = tla::MakeLayout(
            stateNzLayout.shape(),
            tla::MakeStride(
                tla::get<0>(stateNzLayout.stride()),
                tla::MakeStride(tla::Int<1>{}, tla::Int<(LOCAL_D + 1) * BYTE_PER_BLK / sizeof(ElementInput)>{})),
            stateNzLayout.originShape());
        auto ubStateMmadNzTensorTla = tla::MakeTensor(ubStateMmadTensor, statePaddedLayout, Arch::PositionUB{});
        auto ubIntermediateStateTensorTla =
            tla::MakeTensor(ubIntermediateStateTensor, localStateRowMajorLayout, Arch::PositionUB{});
        auto ubFStateTensorTla = tla::MakeTensor(ubFStateTensor, localStateRowMajorLayout, Arch::PositionUB{});

        auto ubXTensorTla = tla::MakeTensor(ubXTensor, localYRowMajorLayout, Arch::PositionUB{});
        auto ubZTensorTla = tla::MakeTensor(ubZTensor, localYRowMajorLayout, Arch::PositionUB{});
        auto ubYOutputTensorTla = tla::MakeTensor(ubYOutputTensor, localYRowMajorLayout, Arch::PositionUB{});
        auto ubDTensorTla = tla::MakeTensor(ubDTensor, dVectorLayout, Arch::PositionUB{});

        // L1 写视图保留完整 zN 跨度，AIC 以共享字节的 nZ 转置视图读取。
        auto l1WWriteLayout = tla::MakeLayout<ElementInput, layout::zN>(L, L);
        auto l1TildeBWriteLayout = tla::MakeLayout<ElementInput, layout::zN>(N, L);
        auto l1WWriteTensor = tla::MakeTensor(l1WTensor, l1WWriteLayout, Arch::PositionL1{});
        auto l1TildeBWriteTensor = tla::MakeTensor(l1TildeBTensor, l1TildeBWriteLayout, Arch::PositionL1{});
#endif

#ifdef __DAV_CUBE__
        // BC/XB 复用 L0 槽 0，StateC/WX 复用槽 1。
        BlockMmadBC blockMmadBC(resource);
        BlockMmadStateC blockMmadStateC(resource);
        BlockMmadWX blockMmadWX(resource);
        BlockMmadXB blockMmadXB(resource);
#endif
#ifdef __DAV_VEC__
        BlockEpilogueIntra epilogueIntra;
        BlockPrologueState prologueState;
        BlockEpilogueStateOutput epilogueStateOutput;
        BlockEpilogueStateUpdate epilogueStateUpdate;
        BlockEpilogueOutput epilogueOutput;
#endif

        InitSyncFlags();

        uint64_t rowStride = uint64_t(params.chunkCount) * L;
        uint32_t headsPerGroup = params.expandedHeads / params.groupCount;
        // 按 batch/head 展平分派任务，同组 head 共用 GM B/C。
        for (uint64_t taskIdx = coreIdx; taskIdx < taskCount; taskIdx += coreNum) {
            uint64_t batchIdx = taskIdx / params.expandedHeads;
            uint32_t headIdx = taskIdx % params.expandedHeads;
            uint32_t groupIdx = headIdx / headsPerGroup;
            uint64_t xHeadOffset = taskIdx * D * rowStride;
            uint64_t bcHeadOffset = (batchIdx * params.groupCount + groupIdx) * N * rowStride;
            uint64_t deltaHeadOffset = taskIdx * rowStride;

#ifdef __DAV_VEC__
            uint64_t stateLocalOffset = taskIdx * D * N + uint64_t(dRowOffset) * N;
            decltype(tla::MakeTensor(gInitialState, localStateRowMajorLayout, Arch::PositionGM{})) gInitialStateLocal;
            if constexpr (HAS_INITIAL_STATE) {
                gInitialStateLocal =
                    tla::MakeTensor(gInitialState[stateLocalOffset], localStateRowMajorLayout, Arch::PositionGM{});
            }
            auto gFStateLocal =
                tla::MakeTensor(gFState[stateLocalOffset], localStateRowMajorLayout, Arch::PositionGM{});
            InitStateStorage(
                gInitialStateLocal, ubInitialStateTensorTla, ubStateTensorTla, ubStateMmadTensorTla, l1StateTensorTla);

            if constexpr (HAS_D) {
                // D 每个 head 加载一次，在全部 chunk 消费完后归还覆盖权。
                uint64_t dOffset = D_HAS_HDIM ? uint64_t(headIdx) * D + dRowOffset : headIdx;
                auto gDLocal = tla::MakeTensor(gD[dOffset], dVectorLayout, Arch::PositionGM{});
                Epilogue::Tile::CopyGm2UbTla<ArchTag, decltype(gDLocal), decltype(ubDTensorTla)> copyGmToUbD;
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(D_INPUT_EVENT_ID);
                copyGmToUbD(ubDTensorTla, gDLocal);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(D_INPUT_EVENT_ID);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(D_INPUT_EVENT_ID);
            }
#endif

            // AIC：BC -> StateC -> XB -> WX；AIV：Prologue -> Intra -> StateOutput -> StateUpdate -> Output。
            for (uint32_t chunkIdx = 0; chunkIdx < params.chunkCount; ++chunkIdx) {
                bool isFirstChunk = chunkIdx == 0;
                bool isLastChunk = chunkIdx + 1 == params.chunkCount;
                uint32_t currentStage = chunkIdx % L1_STAGES;
                uint64_t chunkOffset = uint64_t(chunkIdx) * L;
#ifdef __DAV_CUBE__
                // 末 chunk 复用当前地址构造 next 视图，Block 跳过预取。
                uint64_t nextChunkOffset = isLastChunk ? chunkOffset : chunkOffset + L;
                auto gmBCTransLayout =
                    tla::MakeLayout(tla::MakeShape(L, N), tla::MakeStride(tla::Int<1>{}, int64_t(rowStride)));
                auto gmXLayout =
                    tla::MakeLayout(tla::MakeShape(D, L), tla::MakeStride(int64_t(rowStride), tla::Int<1>{}));
                auto gCTrans = tla::MakeTensor(gC[bcHeadOffset + chunkOffset], gmBCTransLayout, Arch::PositionGM{});
                auto gBTrans = tla::MakeTensor(gB[bcHeadOffset + chunkOffset], gmBCTransLayout, Arch::PositionGM{});
                auto gNextCTrans =
                    tla::MakeTensor(gC[bcHeadOffset + nextChunkOffset], gmBCTransLayout, Arch::PositionGM{});
                auto gNextBTrans =
                    tla::MakeTensor(gB[bcHeadOffset + nextChunkOffset], gmBCTransLayout, Arch::PositionGM{});
                auto gXChunk = tla::MakeTensor(gX[xHeadOffset + chunkOffset], gmXLayout, Arch::PositionGM{});
                auto gNextX = tla::MakeTensor(gX[xHeadOffset + nextChunkOffset], gmXLayout, Arch::PositionGM{});
                auto l1CForState = tla::MakeTensor(l1CTensorList[currentStage], l1CLayout, Arch::PositionL1{});
                auto l1XTensorTla = tla::MakeTensor(l1XTensorList[currentStage], l1XLayout, Arch::PositionL1{});

                blockMmadBC(
                    gCTrans, gBTrans, gNextCTrans, gNextBTrans, l1CTensorList, l1BTensorList, ubMTensorFull, chunkIdx,
                    isFirstChunk, isLastChunk, mFlag);

                blockMmadStateC(
                    l1StateTensorTla, l1CForState, ubYStateRawTensorFull, currentStage, stateMmadFlag, stateResultFlag);

                blockMmadXB(
                    gXChunk, gNextX, l1XTensorList, l1TildeBReadTensor, ubStateChunkTensorFull, chunkIdx, isFirstChunk,
                    isLastChunk, bTildeFlag, stateResultFlag);

                blockMmadWX(l1XTensorTla, l1WReadTensor, ubYIntraTensorFull, currentStage, wFlag, yIntraFlag);

#endif
#ifdef __DAV_VEC__
                auto gmYLocalLayout =
                    tla::MakeLayout(tla::MakeShape(LOCAL_D, L), tla::MakeStride(int64_t(rowStride), tla::Int<1>{}));
                auto gmBLocalLayout =
                    tla::MakeLayout(tla::MakeShape(LOCAL_N, L), tla::MakeStride(int64_t(rowStride), tla::Int<1>{}));
                uint64_t xLocalOffset = xHeadOffset + uint64_t(dRowOffset) * rowStride + chunkOffset;
                uint64_t bLocalOffset = bcHeadOffset + uint64_t(nRowOffset) * rowStride + chunkOffset;
                auto gBLocal = tla::MakeTensor(gB[bLocalOffset], gmBLocalLayout, Arch::PositionGM{});
                auto gYLocal = tla::MakeTensor(gY[xLocalOffset], gmYLocalLayout, Arch::PositionGM{});
                auto gDeltaChunk =
                    tla::MakeTensor(gDelta[deltaHeadOffset + chunkOffset], chunkVectorLayout, Arch::PositionGM{});
                auto gCumsumDeltaChunk =
                    tla::MakeTensor(gCumsumDelta[deltaHeadOffset + chunkOffset], chunkVectorLayout, Arch::PositionGM{});
                decltype(tla::MakeTensor(gX, gmYLocalLayout, Arch::PositionGM{})) gXLocal;
                decltype(tla::MakeTensor(gZ, gmYLocalLayout, Arch::PositionGM{})) gZLocal;
                if constexpr (HAS_D) {
                    gXLocal = tla::MakeTensor(gX[xLocalOffset], gmYLocalLayout, Arch::PositionGM{});
                }
                if constexpr (HAS_Z) {
                    gZLocal = tla::MakeTensor(gZ[xLocalOffset], gmYLocalLayout, Arch::PositionGM{});
                }
                decltype(tla::MakeTensor(
                    gIntermediateStates, localStateRowMajorLayout, Arch::PositionGM{})) gIntermediateStateLocal;
                if constexpr (STORE_INTERMEDIATE_STATE) {
                    uint64_t stateOffset = (taskIdx * params.chunkCount + chunkIdx) * D * N + uint64_t(dRowOffset) * N;
                    gIntermediateStateLocal =
                        tla::MakeTensor(gIntermediateStates[stateOffset], localStateRowMajorLayout, Arch::PositionGM{});
                }

                prologueState(
                    l1TildeBWriteTensor, ubTildeBMmadTensorTla, ubBTensorTla, ubStateScaleTensorTla,
                    ubStateDecayTensorTla, ubDeltaFloatTensorTla, ubCumsumDeltaTensorTla, gBLocal, ubDeltaTensorTla,
                    gDeltaChunk, gCumsumDeltaChunk, bTildeFlag);

                epilogueIntra(
                    l1WWriteTensor, ubMTensorTla, ubWMmadTensorTla, ubDeltaFloatTensorTla, ubCumsumDeltaTensorTla,
                    mFlag, wFlag);

                // StateOutput 读完 YStateRaw 后归还共享结果槽，供 XB 写 StateChunk。
                epilogueStateOutput(ubYStateTensorTla, ubYStateRawTensorTla, ubStateScaleTensorTla, stateResultFlag);

                epilogueStateUpdate(
                    ubStateTensorTla, l1StateTensorTla, ubStateMmadNzTensorTla, ubIntermediateStateTensorTla,
                    ubFStateTensorTla, gIntermediateStateLocal, gFStateLocal, ubStateChunkTensorTla,
                    ubStateDecayTensorTla, chunkIdx, params.chunkCount, stateResultFlag, stateMmadFlag);

                epilogueOutput(
                    gYLocal, ubYStateTensorTla, ubYIntraTensorTla, ubXTensorTla, ubDTensorTla, ubZTensorTla,
                    ubYOutputTensorTla, gXLocal, gZLocal, yIntraFlag);
#endif
            }
#ifdef __DAV_VEC__
            if constexpr (HAS_D) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(D_INPUT_EVENT_ID);
            }
#endif
        }

        // 排空最终 Free，包括未使用预取槽的初始令牌。
        ReleaseSyncFlags();
    }

private:
    static constexpr uint32_t STATE_IO_EVENT_ID = BlockEpilogueStateUpdate::STATE_IO_EVENT_ID;
    // D 与 W 的本地事件编号同为 4，但使用不同 HardEvent 类型。
    static constexpr uint32_t D_INPUT_EVENT_ID = 4;

    // mode 4：AIV1 的 AIC 侧编号为基础 ID + 16；Free 与 Ready 共用双向通道。
    // M 与 YIntra 独占结果通道，StateC/XB 共用 stateResult 通道。
    // W、BTilde 和 stateMmad 从 AIV 交给 AIC，消费后归还覆盖权。
    static constexpr Arch::FlagID FLAG_M = 0;
    static constexpr Arch::FlagID FLAG_STATE_RESULT = 1;
    static constexpr Arch::FlagID FLAG_W = 2;
    static constexpr Arch::FlagID FLAG_B_TILDE = 3;
    static constexpr Arch::FlagID FLAG_STATE_MMAD = 4;
    static constexpr Arch::FlagID FLAG_Y_INTRA = 5;
    Arch::CrossCoreFlag mFlag{FLAG_M};
    Arch::CrossCoreFlag stateResultFlag{FLAG_STATE_RESULT};
    Arch::CrossCoreFlag wFlag{FLAG_W};
    Arch::CrossCoreFlag bTildeFlag{FLAG_B_TILDE};
    Arch::CrossCoreFlag stateMmadFlag{FLAG_STATE_MMAD};
    Arch::CrossCoreFlag yIntraFlag{FLAG_Y_INTRA};
    Arch::Resource<ArchTag> resource;

    // 只初始化缓冲区 Free，数据 Ready 由生产者在计算或搬运完成后发布。
    CATLASS_DEVICE void InitSyncFlags()
    {
#ifdef __DAV_CUBE__
        // L1 C/B/X 的槽 Free。
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID5);
        // L0A、L0B 和 L0C 的覆盖权。
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
        // 分别向两个 AIV 发布共享 L1 的初始 Free。
        Arch::CrossCoreSetFlag<4, PIPE_MTE1>(wFlag);
        Arch::CrossCoreSetFlag<4, PIPE_MTE1>(bTildeFlag);
        Arch::CrossCoreSetFlag<4, PIPE_MTE1>(stateMmadFlag);
        Arch::CrossCoreFlag wFlagAiv1{static_cast<Arch::FlagID>(wFlag.id + 16)};
        Arch::CrossCoreFlag bTildeFlagAiv1{static_cast<Arch::FlagID>(bTildeFlag.id + 16)};
        Arch::CrossCoreFlag stateFlagAiv1{static_cast<Arch::FlagID>(stateMmadFlag.id + 16)};
        Arch::CrossCoreSetFlag<4, PIPE_MTE1>(wFlagAiv1);
        Arch::CrossCoreSetFlag<4, PIPE_MTE1>(bTildeFlagAiv1);
        Arch::CrossCoreSetFlag<4, PIPE_MTE1>(stateFlagAiv1);
#endif
#ifdef __DAV_VEC__
        // 未启用 Z 时，初始 Free 留到收尾时消费。
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID7);
        if constexpr (HAS_D) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(D_INPUT_EVENT_ID);
        }
        // 状态 IO 槽还承载末块输出，下一 head 初始化须等待 MTE3_V。
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(STATE_IO_EVENT_ID);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID6);
        Arch::CrossCoreSetFlag<4, PIPE_V>(mFlag);
        Arch::CrossCoreSetFlag<4, PIPE_V>(stateResultFlag);
        Arch::CrossCoreSetFlag<4, PIPE_V>(yIntraFlag);
#endif
    }

#ifdef __DAV_VEC__
    // 每个 head 初始化一次 FP32 递推状态和低精度 L1 快照。
    template <
        class TensorInitialStateGm, class TensorInitialStateUb, class TensorState, class TensorStateMmad,
        class TensorStateL1>
    CATLASS_DEVICE void InitStateStorage(
        TensorInitialStateGm const& gInitialStateLocal, TensorInitialStateUb const& ubInitialStateTensorTla,
        TensorState const& ubStateTensorTla, TensorStateMmad const& ubStateMmadTensorTla,
        TensorStateL1 const& l1StateTensorTla)
    {
        constexpr uint32_t STATE_ELEMENTS = LOCAL_D * N;
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(STATE_IO_EVENT_ID);
        if constexpr (HAS_INITIAL_STATE) {
            // 等待上一 head 的状态输出完成后，才能加载当前初态。
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(STATE_IO_EVENT_ID);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(STATE_IO_EVENT_ID);
            Epilogue::Tile::CopyGm2UbTla<ArchTag, TensorInitialStateGm, TensorInitialStateUb> copyGmToUb;
            copyGmToUb(ubInitialStateTensorTla, gInitialStateLocal);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(STATE_IO_EVENT_ID);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(STATE_IO_EVENT_ID);
            AscendC::Cast(
                ubStateTensorTla.data(), ubInitialStateTensorTla.data(), AscendC::RoundMode::CAST_NONE, STATE_ELEMENTS);
            // 初态升精度完成后，才允许覆盖共址的低精度槽。
            AscendC::PipeBarrier<PIPE_V>();
            if constexpr (!std::is_same_v<ElementInitialState, ElementInput>) {
                AscendC::Cast(
                    ubStateMmadTensorTla.data(), ubStateTensorTla.data(), AscendC::RoundMode::CAST_RINT,
                    STATE_ELEMENTS);
            }
        } else {
            AscendC::Duplicate(ubStateTensorTla.data(), 0.0f, STATE_ELEMENTS);
            // fp16/bf16 的正零位模式相同。
            auto ubStateBits = ubStateMmadTensorTla.data().template ReinterpretCast<uint16_t>();
            AscendC::Duplicate(ubStateBits, uint16_t(0), STATE_ELEMENTS);
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(STATE_IO_EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(STATE_IO_EVENT_ID);
        uint32_t dOffset = AscendC::GetSubBlockIdx() * LOCAL_D;
        auto l1StateLocal =
            tla::GetTile(l1StateTensorTla, tla::MakeCoord(dOffset, uint32_t(0)), tla::MakeShape(LOCAL_D, N));
        Arch::CrossCoreWaitFlag<4, PIPE_MTE3>(stateMmadFlag);
        Epilogue::Tile::CopyUb2L1Tla<ArchTag, TensorStateMmad, decltype(l1StateLocal)> copyUbToL1;
        copyUbToL1(l1StateLocal, ubStateMmadTensorTla);
        Arch::CrossCoreSetFlag<4, PIPE_MTE3>(stateMmadFlag);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(STATE_IO_EVENT_ID);
    }
#endif

    // 收齐最终 Free；PIPE_ALL 只同步本核流水线。
    CATLASS_DEVICE void ReleaseSyncFlags()
    {
#ifdef __DAV_CUBE__
        Arch::CrossCoreWaitFlag<4, PIPE_FIX>(mFlag);
        Arch::CrossCoreWaitFlag<4, PIPE_FIX>(stateResultFlag);
        Arch::CrossCoreWaitFlag<4, PIPE_FIX>(yIntraFlag);
        Arch::CrossCoreFlag mFlagAiv1{static_cast<Arch::FlagID>(mFlag.id + 16)};
        Arch::CrossCoreFlag stateResultFlagAiv1{static_cast<Arch::FlagID>(stateResultFlag.id + 16)};
        Arch::CrossCoreFlag yIntraFlagAiv1{static_cast<Arch::FlagID>(yIntraFlag.id + 16)};
        Arch::CrossCoreWaitFlag<4, PIPE_FIX>(mFlagAiv1);
        Arch::CrossCoreWaitFlag<4, PIPE_FIX>(stateResultFlagAiv1);
        Arch::CrossCoreWaitFlag<4, PIPE_FIX>(yIntraFlagAiv1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
#endif
#ifdef __DAV_VEC__
        // 中间 head 的 state Free 留给下一次初始化，最后统一排空。
        Arch::CrossCoreWaitFlag<4, PIPE_MTE3>(wFlag);
        Arch::CrossCoreWaitFlag<4, PIPE_MTE3>(bTildeFlag);
        Arch::CrossCoreWaitFlag<4, PIPE_MTE3>(stateMmadFlag);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID7);
        if constexpr (HAS_D) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(D_INPUT_EVENT_ID);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(STATE_IO_EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID6);
#endif
        AscendC::PipeBarrier<PIPE_ALL>();
    }
};

template <class Kernel>
CATLASS_GLOBAL void Mamba2Ssd(typename Kernel::Params params)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    Kernel kernel;
    kernel(params);
}

} // namespace Catlass::Gemm::Kernel

#endif // CATLASS_GEMM_KERNEL_MAMBA_SSD_HPP
