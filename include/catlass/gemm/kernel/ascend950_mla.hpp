/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_GEMM_KERNEL_ASCEND950_MLA_HPP
#define CATLASS_GEMM_KERNEL_ASCEND950_MLA_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/layout/layout.hpp"

#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"

#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/epilogue/block/block_epilogue.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

#include "catlass/gemm/kernel/ascend950_mla_params.hpp"

namespace Catlass::Gemm::Kernel {

template <
    class BlockMmadQK, class BlockMmadPV, class EpilogueMLASoftmax, class EpilogueMLARescaleO,
    class EpilogueMLAFDRescaleO>
class Ascend950Mla {
public:
    static constexpr uint32_t MLA_UB_BLOCK_BYTES = 16384;
    static constexpr uint32_t CV_SYNC_MODE = 4;
    static constexpr uint32_t S_READY_EVENT[2] = {0, 1};
    static constexpr uint32_t P_READY_EVENT[2] = {2, 3};
    static constexpr uint32_t OTMP_READY_EVENT[2] = {4, 5};
    static constexpr uint32_t OTMP_FREE_EVENT[2] = {9, 10};
    static constexpr uint32_t P_L1_BUF_START = 27 * MLA_UB_BLOCK_BYTES;
    static constexpr uint32_t OTMP_UB_BUF_START[2] = {4 * MLA_UB_BLOCK_BYTES, 12 * MLA_UB_BLOCK_BYTES};
    static constexpr uint32_t MLA_EMBED_SPLIT_LOOP = 4;
    static constexpr uint32_t BLOCK_SIZE = 16;
    static constexpr uint32_t TMP_SIZE = 65536;

    using ArchTag = typename BlockMmadQK::ArchTag;
    static constexpr uint32_t P_L1_PAIR_FREE_EVENT = BlockMmadPV::P_L1_PAIR_FREE_EVENT;
    static_assert(
        P_L1_PAIR_FREE_EVENT == EpilogueMLASoftmax::P_L1_PAIR_FREE_EVENT,
        "PV and Softmax must use the same L1 P pair ownership event");
    using L1TileShape = typename BlockMmadQK::L1TileShape;
    using ElementQ = typename BlockMmadQK::ElementA;
    using LayoutQ = typename BlockMmadQK::LayoutA;
    using ElementK = typename BlockMmadQK::ElementB;
    using LayoutK = typename BlockMmadQK::LayoutB;
    using ElementS = typename BlockMmadQK::ElementC;
    using LayoutS = typename BlockMmadQK::LayoutC;

    using ElementP = typename BlockMmadPV::ElementA;
    using LayoutP = typename BlockMmadPV::LayoutA;
    using ElementV = typename BlockMmadPV::ElementB;
    using LayoutV = typename BlockMmadPV::LayoutB;

    using ElementMask = half;

    using ElementO = typename EpilogueMLARescaleO::ElementOutput;
    using LayoutO = typename EpilogueMLARescaleO::LayoutOutput;

    using ElementOTmp = typename EpilogueMLARescaleO::ElementInput;
    using LayoutOTmp = typename EpilogueMLARescaleO::LayoutInput;

    using ElementUpdate = typename EpilogueMLARescaleO::ElementUpdate;
    using LayoutUpdate = typename EpilogueMLARescaleO::LayoutUpdate;

    static constexpr uint32_t KV_SPLIT_MAX = EpilogueMLAFDRescaleO::KV_SPLIT_MAX;
    static constexpr uint32_t HEADS_PROCESS_MAX = EpilogueMLAFDRescaleO::HEADS_PROCESS_MAX;
    static constexpr uint32_t COMPUTE_ELE_NUM = EpilogueMLAFDRescaleO::COMPUTE_ELE_NUM;

    /// Parameters structure
    struct Params {
        // Data members
        GM_ADDR q;
        GM_ADDR qRope;
        GM_ADDR k;
        GM_ADDR kRope;
        GM_ADDR blockTables;
        GM_ADDR o;
        GM_ADDR s;
        GM_ADDR p;
        GM_ADDR oTmp;
        GM_ADDR oUpdate;
        GM_ADDR oCoreTmp;
        GM_ADDR l;
        GM_ADDR tiling;

        // Methods
        CATLASS_DEVICE
        Params()
        {}

        CATLASS_DEVICE
        Params(
            GM_ADDR q_, GM_ADDR qRope_, GM_ADDR k_, GM_ADDR kRope_, GM_ADDR blockTables_, GM_ADDR o_, GM_ADDR s_,
            GM_ADDR p_, GM_ADDR oTmp_, GM_ADDR oUpdate_, GM_ADDR oCoreTmp_, GM_ADDR l_, GM_ADDR tiling_)
            : q(q_),
              qRope(qRope_),
              k(k_),
              kRope(kRope_),
              blockTables(blockTables_),
              o(o_),
              s(s_),
              p(p_),
              oTmp(oTmp_),
              oUpdate(oUpdate_),
              oCoreTmp(oCoreTmp_),
              l(l_),
              tiling(tiling_)
        {}
    };

    // Methods
    CATLASS_DEVICE
    Ascend950Mla()
    {}

    CATLASS_DEVICE void operator()(Params const& params)
    {
        using namespace Mla;
#ifdef __DAV_CUBE__
        // The P_hi/P_lo pair is initially free, including on idle cores.
        AscendC::CrossCoreSetFlag<CV_SYNC_MODE, PIPE_MTE1>(P_L1_PAIR_FREE_EVENT);
        AscendC::CrossCoreSetFlag<CV_SYNC_MODE, PIPE_MTE1>(P_L1_PAIR_FREE_EVENT + 16);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID5);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID6);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID7);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID5);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID6);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID7);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID5);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_FIX>(EVENT_ID0);
#endif
#ifdef __DAV_VEC__
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID5);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID6);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID7);

        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);

        AscendC::CrossCoreSetFlag<CV_SYNC_MODE, PIPE_V>(OTMP_FREE_EVENT[0]);
        AscendC::CrossCoreSetFlag<CV_SYNC_MODE, PIPE_V>(OTMP_FREE_EVENT[1]);
#endif

        AscendC::GlobalTensor<uint32_t> gTiling;
        gTiling.SetGlobalBuffer((__gm__ uint32_t*)params.tiling);

#ifdef __DAV_CUBE__
        // Get the memory offset address of the input on Global Memory
        AscendC::GlobalTensor<ElementQ> gQ;
        gQ.SetGlobalBuffer((__gm__ ElementQ*)params.q);
        AscendC::GlobalTensor<ElementQ> gQRope;
        gQRope.SetGlobalBuffer((__gm__ ElementQ*)params.qRope);
        AscendC::GlobalTensor<ElementK> gK;
        gK.SetGlobalBuffer((__gm__ ElementK*)params.k);
        AscendC::GlobalTensor<ElementK> gKRope;
        gKRope.SetGlobalBuffer((__gm__ ElementK*)params.kRope);
        AscendC::GlobalTensor<int32_t> gblockTable;
        gblockTable.SetGlobalBuffer((__gm__ int32_t*)(params.blockTables));

        BlockMmadQK blockMmadQK(resource);
        BlockMmadPV blockMmadPV(resource, 0, P_L1_BUF_START, OTMP_UB_BUF_START[0], OTMP_UB_BUF_START[1]);
#endif
#ifdef __DAV_VEC__
        AscendC::GlobalTensor<ElementO> gO;
        gO.SetGlobalBuffer((__gm__ ElementO*)params.o);
        AscendC::GlobalTensor<ElementOTmp> gOUpdate;
        gOUpdate.SetGlobalBuffer((__gm__ ElementOTmp*)params.oUpdate);
        AscendC::GlobalTensor<ElementOTmp> gOCoreTmp;
        gOCoreTmp.SetGlobalBuffer((__gm__ ElementOTmp*)params.oCoreTmp);
        AscendC::GlobalTensor<ElementOTmp> gl;
        gl.SetGlobalBuffer((__gm__ ElementOTmp*)params.l);
        AscendC::GlobalTensor<float> gTilingFloat;
        gTilingFloat.SetGlobalBuffer((__gm__ float*)params.tiling);
#endif

        // Get tiling parameters
        uint32_t batch = gTiling.GetValue(TILING_BATCH);
        uint32_t qHeads = gTiling.GetValue(TILING_NUMHEADS);
        uint32_t embed = gTiling.GetValue(TILING_HEADDIM);
        uint32_t blockSize = gTiling.GetValue(TILING_BLOCKSIZE);
        uint32_t tilingHeadSize = gTiling.GetValue(TILING_HEADSIZE);
        uint32_t tilingParaSize = gTiling.GetValue(TILING_PARASIZE);
        const TaskTiling taskTiling{
            batch,
            qHeads,
            blockSize,
            tilingHeadSize,
            tilingParaSize,
            gTiling.GetValue(TILING_HEAD_SPLIT_SIZE),
            gTiling.GetValue(TILING_HEAD_SPLIT_NUM)};
        uint32_t maxKvSplitCoreNum = gTiling.GetValue(TILING_KVCORENUM);

        uint32_t strideQO = qHeads * embed;
        uint32_t embedRound = RoundUp<BLOCK_SIZE>(embed);
#ifdef __DAV_VEC__
        float tor = gTilingFloat.GetValue(TILING_TOR);
        uint32_t glFlag[2] = {1, 1};

        // Both epilogues use the batch-wide split count. On a mixed batch,
        // even a one-split sequence must write partial O and LSE for the merge.
        const bool useFlashDecoding = maxKvSplitCoreNum > 1;
        EpilogueMLASoftmax epilogueMLASoftmax(resource, tor, maxKvSplitCoreNum, P_L1_BUF_START);
        EpilogueMLARescaleO epilogueMLARescaleO(
            resource, maxKvSplitCoreNum, OTMP_UB_BUF_START[0], OTMP_UB_BUF_START[1]);
#endif

#ifdef __DAV_CUBE__
        uint32_t embedRope = gTiling.GetValue(TILING_HEADDIM_ROPE);
        uint32_t maxNumBlocksPerQuery = gTiling.GetValue(TILING_MAXBLOCKS);
        uint32_t kvHeads = gTiling.GetValue(TILING_KVHEADS);
        uint32_t strideQORope = qHeads * embedRope;
        uint32_t strideKV = static_cast<uint64_t>(kvHeads) * embed;
        uint32_t strideKVRope = static_cast<uint64_t>(kvHeads) * embedRope;
#endif

        uint32_t coreIdx = 0;
#ifdef __DAV_CUBE__
        coreIdx = AscendC::GetBlockIdx();
#endif
#ifdef __DAV_VEC__
        coreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
#endif
        uint32_t coreNum = AscendC::GetBlockNum();
        // Each sequence contributes a fixed head-tile / KV-partition task grid.
        uint32_t processNum = gTiling.GetValue(TILING_PROCESSNUM);

        uint32_t pingpongIdx = 0;
        bool isFirstTask = true;
        uint32_t taskIdx = 0;
#ifdef __DAV_CUBE__
        uint32_t locPingPongIdx = 0;
#endif
#ifdef __DAV_VEC__
        uint32_t taskPingPongFlag = 0;
#endif

        // Cube and vector share the same task traversal; stage bodies stay in macro branches.
        for (uint32_t process = coreIdx; process < processNum; process += uint32_t(coreNum)) {
            const Task task = ReadTask(gTiling, taskTiling, process, taskIdx);
            const uint32_t nLoop = task.nLoop;
            if (nLoop == 0) {
                continue;
            }

            // Short partitions favor the original double-buffered spill path.
            // Gate by this task's actual partition, including split-KV tails.
#ifdef __DAV_VEC__
            epilogueMLARescaleO.SetPartialResidency(nLoop >= 16);
#endif
            uint32_t kSeqTile = blockSize;
            uint32_t kSeqTileRound = RoundUp<BLOCK_SIZE>(kSeqTile);
            uint32_t vSeqTile = blockSize;

#ifdef __DAV_CUBE__
            uint32_t realCurBatch = gTiling.GetValue(task.tilingOffset + SEQ_BATCH_INDEX);
            uint64_t qAddr = ReadSequenceOffset(gTiling, task.tilingOffset, SEQ_QO_OFFSET_HIGH);
            uint64_t qRopeAddr = ReadSequenceOffset(gTiling, task.tilingOffset, SEQ_Q_ROPE_OFFSET_HIGH);
            uint64_t gQOffset = qAddr + task.headStart * embed;
            uint64_t gQRopeOffset = qRopeAddr + task.headStart * embedRope;
#endif
#ifdef __DAV_VEC__
            uint64_t oAddr = ReadSequenceOffset(gTiling, task.tilingOffset, SEQ_QO_OFFSET_HIGH);
            uint64_t gmOffsetO = oAddr + task.headStart * embed;
            uint32_t oFdOffset = 0;
            uint32_t lOffset = 0;
            if (useFlashDecoding) {
                uint64_t lAddr = ReadSequenceOffset(gTiling, task.tilingOffset, SEQ_LSE_OFFSET_HIGH);
                uint64_t oFdAddr = ReadSequenceOffset(gTiling, task.tilingOffset, SEQ_PARTIAL_O_OFFSET_HIGH);
                uint32_t headIdx = task.headStart + AscendC::GetSubBlockIdx() * task.headCount / 2;
                oFdOffset = oFdAddr * maxKvSplitCoreNum + headIdx * embed * maxKvSplitCoreNum + task.kvSplitIdx * embed;
                lOffset = lAddr + headIdx * maxKvSplitCoreNum + task.kvSplitIdx;
            }
#endif

            if (isFirstTask) {
                uint32_t nIdx = 0;
                kSeqTile = task.firstTileLength;
                kSeqTileRound = task.firstTileLengthRound;
#ifdef __DAV_CUBE__
                LayoutQ layoutQ(task.rowCount, embed);
                LayoutQ layoutQRope(task.rowCount, embedRope);
                LayoutK layoutK(embed, kSeqTile);
                LayoutK layoutKRope(embedRope, kSeqTile);
                LayoutS layoutS(task.rowCountRound, kSeqTileRound);
                GemmCoord actualBlockShapeQK{task.rowCount, kSeqTile, embed + embedRope};
                MatrixCoord qShapeSingleNd{task.headCount, embed};
                uint32_t qkPingPongFlag = pingpongIdx % 2;
                int32_t blockTableId =
                    gblockTable.GetValue(realCurBatch * maxNumBlocksPerQuery + task.kvStart / blockSize + nIdx);
                uint64_t kvOffset = (uint64_t)blockTableId * blockSize * strideKV;
                uint64_t kvOffsetRope = (uint64_t)blockTableId * blockSize * strideKVRope;
                blockMmadQK(
                    gQ[gQOffset], gQRope[gQRopeOffset], gK[kvOffset], gKRope[kvOffsetRope], layoutQ, layoutQRope,
                    layoutK, layoutKRope, layoutS, actualBlockShapeQK, qShapeSingleNd, qHeads, nIdx, pingpongIdx,
                    S_READY_EVENT[qkPingPongFlag]);

                pingpongIdx++;
                isFirstTask = false;
#endif
#ifdef __DAV_VEC__
                uint32_t softmaxPingPongFlag = pingpongIdx % 2;

                LayoutP layoutP(task.rowCount, kSeqTile, kSeqTileRound);
                LayoutS layoutS(task.rowCountRound, kSeqTile, kSeqTileRound);
                GemmCoord actualBlockShapeQK{task.rowCount, kSeqTile, embedRound};
                epilogueMLASoftmax(
                    layoutP, layoutS, actualBlockShapeQK, nIdx, task.headCount, softmaxPingPongFlag, glFlag,
                    taskPingPongFlag, S_READY_EVENT[softmaxPingPongFlag], P_READY_EVENT[softmaxPingPongFlag]);

                pingpongIdx++;
                isFirstTask = false;
#endif
            }

            for (uint32_t nIdx = 1; nIdx < nLoop + 1; nIdx++, pingpongIdx++) {
                if (nIdx != nLoop) {
                    if (nIdx == (nLoop - 1)) {
                        kSeqTile = (task.kvLength - nIdx * blockSize);
                        kSeqTileRound = RoundUp<BLOCK_SIZE>(kSeqTile);
                    }
#ifdef __DAV_CUBE__
                    LayoutQ layoutQ(task.rowCount, embed);
                    LayoutQ layoutQRope(task.rowCount, embedRope);
                    LayoutK layoutK(embed, kSeqTile);
                    LayoutK layoutKRope(embedRope, kSeqTile);
                    LayoutS layoutS(task.rowCountRound, kSeqTileRound);
                    GemmCoord actualBlockShapeQK{task.rowCount, kSeqTile, embed + embedRope};
                    MatrixCoord qShapeSingleNd{task.headCount, embed};
                    uint32_t qkPingPongFlag = pingpongIdx % 2;
                    int32_t blockTableId =
                        gblockTable.GetValue(realCurBatch * maxNumBlocksPerQuery + task.kvStart / blockSize + nIdx);
                    uint64_t kvOffset = (uint64_t)blockTableId * blockSize * strideKV;
                    uint64_t kvOffsetRope = (uint64_t)blockTableId * blockSize * strideKVRope;
                    blockMmadQK(
                        gQ[gQOffset], gQRope[gQRopeOffset], gK[kvOffset], gKRope[kvOffsetRope], layoutQ, layoutQRope,
                        layoutK, layoutKRope, layoutS, actualBlockShapeQK, qShapeSingleNd, qHeads, nIdx, pingpongIdx,
                        S_READY_EVENT[qkPingPongFlag]);
#endif
#ifdef __DAV_VEC__
                    LayoutP layoutP(task.rowCount, kSeqTile, kSeqTileRound);
                    LayoutS layoutS(task.rowCountRound, kSeqTile, kSeqTileRound);
                    GemmCoord actualBlockShapeQK{task.rowCount, kSeqTile, embedRound};
                    uint32_t softmaxPingPongFlag = pingpongIdx % 2;
                    epilogueMLASoftmax(
                        layoutP, layoutS, actualBlockShapeQK, nIdx, task.headCount, softmaxPingPongFlag, glFlag,
                        taskPingPongFlag, S_READY_EVENT[softmaxPingPongFlag], P_READY_EVENT[softmaxPingPongFlag]);

#endif
                }

                if (nIdx == nLoop) {
                    uint32_t nextTaskIdx = taskIdx;
                    for (uint32_t nextProcess = uint32_t(coreNum) + process; nextProcess < processNum;
                         nextProcess += uint32_t(coreNum)) {
                        const Task nextTask = ReadTask(gTiling, taskTiling, nextProcess, nextTaskIdx);
                        if (nextTask.nLoop == 0) {
                            continue;
                        }
                        uint32_t nextNIdx = 0;

#ifdef __DAV_CUBE__
                        uint32_t nextRealBatch = gTiling.GetValue(nextTask.tilingOffset + SEQ_BATCH_INDEX);
                        uint64_t nextQAddr = ReadSequenceOffset(gTiling, nextTask.tilingOffset, SEQ_QO_OFFSET_HIGH);
                        uint64_t nextQRopeAddr =
                            ReadSequenceOffset(gTiling, nextTask.tilingOffset, SEQ_Q_ROPE_OFFSET_HIGH);
                        uint64_t nextGQOffset = nextQAddr + nextTask.headStart * embed;
                        uint64_t nextGQRopeOffset = nextQRopeAddr + nextTask.headStart * embedRope;
                        LayoutQ nextLayoutQ(nextTask.rowCount, embed);
                        LayoutQ nextLayoutQRope(nextTask.rowCount, embedRope);
                        LayoutK nextLayoutK(embed, nextTask.firstTileLength);
                        LayoutK nextLayoutKRope(embedRope, nextTask.firstTileLength);
                        LayoutS nextLayoutS(nextTask.rowCountRound, nextTask.firstTileLengthRound);
                        GemmCoord nextActualBlockShapeQK{
                            nextTask.rowCount, nextTask.firstTileLength, embed + embedRope};
                        MatrixCoord nextQShapeSingleNd{nextTask.headCount, embed};
                        uint32_t qkPingPongFlag = pingpongIdx % 2;
                        int32_t nextBlockTableId = gblockTable.GetValue(
                            nextRealBatch * maxNumBlocksPerQuery + nextTask.kvStart / blockSize + nextNIdx);
                        uint64_t nextKvOffset = (uint64_t)nextBlockTableId * blockSize * strideKV;
                        uint64_t nextKvOffsetRope = (uint64_t)nextBlockTableId * blockSize * strideKVRope;
                        blockMmadQK(
                            gQ[nextGQOffset], gQRope[nextGQRopeOffset], gK[nextKvOffset], gKRope[nextKvOffsetRope],
                            nextLayoutQ, nextLayoutQRope, nextLayoutK, nextLayoutKRope, nextLayoutS,
                            nextActualBlockShapeQK, nextQShapeSingleNd, qHeads, nextNIdx, pingpongIdx,
                            S_READY_EVENT[qkPingPongFlag]);
#endif
#ifdef __DAV_VEC__
                        uint32_t softmaxPingPongFlag = pingpongIdx % 2;
                        uint32_t nextTaskPingPongFlag = 1 - taskPingPongFlag;

                        LayoutP nextLayoutP(nextTask.rowCount, nextTask.firstTileLength, nextTask.firstTileLengthRound);
                        LayoutS nextLayoutS(
                            nextTask.rowCountRound, nextTask.firstTileLength, nextTask.firstTileLengthRound);
                        GemmCoord nextActualBlockShapeQK{nextTask.rowCount, nextTask.firstTileLength, embedRound};
                        epilogueMLASoftmax(
                            nextLayoutP, nextLayoutS, nextActualBlockShapeQK, nextNIdx, nextTask.headCount,
                            softmaxPingPongFlag, glFlag, nextTaskPingPongFlag, S_READY_EVENT[softmaxPingPongFlag],
                            P_READY_EVENT[softmaxPingPongFlag]);

#endif
                        break;
                    }
                }

                if (nIdx == nLoop) {
                    vSeqTile = (task.kvLength - (nIdx - 1) * blockSize);
                }

                for (uint32_t embedSplitIdx = 0; embedSplitIdx < MLA_EMBED_SPLIT_LOOP; embedSplitIdx++) {
#ifdef __DAV_CUBE__
                    GemmCoord actualBlockShapePV{task.rowCount, embed, vSeqTile};
                    uint32_t pvPingPongFlag = (pingpongIdx - 1) % 2;
                    blockMmadPV(
                        actualBlockShapePV, pingpongIdx, locPingPongIdx, embedSplitIdx, P_READY_EVENT[pvPingPongFlag],
                        OTMP_READY_EVENT[embedSplitIdx % 2], OTMP_FREE_EVENT[embedSplitIdx % 2]);
#endif
#ifdef __DAV_VEC__
                    LayoutO layoutO(task.qLength, strideQO);
                    LayoutOTmp layoutOTmp(task.rowCount, embed, embedRound);
                    LayoutUpdate layoutUpdate(task.rowCount, embed, embedRound);
                    GemmCoord actualBlockShapePV{task.rowCount, embed, vSeqTile};
                    uint32_t rescaleOPingPongFlag = (pingpongIdx - 1) % 2;
                    uint64_t gmOffsetUpdate = (uint64_t)(coreIdx * TMP_SIZE);
                    uint32_t isLastNTile = (nIdx == nLoop) ? 1 : 0;
                    epilogueMLARescaleO(
                        gOUpdate[gmOffsetUpdate], gO[gmOffsetO], gOCoreTmp[oFdOffset], gl[lOffset], layoutOTmp, layoutO,
                        layoutUpdate, actualBlockShapePV, nIdx, isLastNTile, task.headCount, rescaleOPingPongFlag,
                        glFlag, taskPingPongFlag, embedSplitIdx, OTMP_READY_EVENT[embedSplitIdx % 2],
                        OTMP_FREE_EVENT[embedSplitIdx % 2]);
#endif
                }
            }

#ifdef __DAV_VEC__
            taskPingPongFlag = 1 - taskPingPongFlag;
#endif
        }

#ifdef __DAV_CUBE__
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID7);

        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID7);

        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_FIX>(EVENT_ID0);
#endif
#ifdef __DAV_VEC__

        // Each tile consumes one FREE token and PV returns it after reading
        // the pair. Drain the remaining token, also when this core had no work.
        AscendC::CrossCoreWaitFlag<CV_SYNC_MODE, PIPE_MTE3>(P_L1_PAIR_FREE_EVENT);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID7);

        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);

        // flash decoding
        if (useFlashDecoding) {
            Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();

            AscendC::SetAtomicNone();
            AscendC::SetMaskNorm();
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);

            EpilogueMLAFDRescaleO epilogueMLAFDRescaleO(resource, maxKvSplitCoreNum);

            uint32_t aivNum = AscendC::GetBlockNum() * AscendC::GetSubBlockNum();
            uint32_t aivId = AscendC::GetBlockIdx();

            uint32_t headsProcess =
                (COMPUTE_ELE_NUM / embed) > HEADS_PROCESS_MAX ? HEADS_PROCESS_MAX : (COMPUTE_ELE_NUM / embed);
            uint32_t loopsPerBatch = (qHeads + headsProcess - 1) / headsProcess;
            uint32_t loopsTotal = batch * loopsPerBatch;

            for (uint32_t loopIdx = aivId; loopIdx < loopsTotal; loopIdx += aivNum) {
                uint32_t batchIdx = loopIdx / loopsPerBatch;
                uint32_t loopIdxInBatch = loopIdx % loopsPerBatch;

                uint32_t offsetTiling = tilingHeadSize + tilingParaSize * batchIdx;
                uint32_t kvSeqlen = gTiling.GetValue(offsetTiling + SEQ_KV_LENGTH);
                uint32_t qSeqlen = gTiling.GetValue(offsetTiling + SEQ_Q_LENGTH);
                uint32_t kvSplitCoreNum = gTiling.GetValue(offsetTiling + SEQ_KV_SPLIT_COUNT);

                if (kvSeqlen == 0) {
                    continue;
                }

                uint64_t oAddr = ReadSequenceOffset(gTiling, offsetTiling, SEQ_QO_OFFSET_HIGH);
                uint64_t lOffset = ReadSequenceOffset(gTiling, offsetTiling, SEQ_LSE_OFFSET_HIGH);
                uint64_t oFdOffset = ReadSequenceOffset(gTiling, offsetTiling, SEQ_PARTIAL_O_OFFSET_HIGH);

                uint32_t actualHeads = headsProcess;
                if (loopIdxInBatch == loopsPerBatch - 1) {
                    actualHeads = qHeads - loopIdxInBatch * headsProcess;
                }

                for (uint32_t qSeqIdx = 0; qSeqIdx < qSeqlen; qSeqIdx++) {
                    epilogueMLAFDRescaleO(
                        gO[oAddr + qSeqIdx * qHeads * embed + loopIdxInBatch * headsProcess * embed],
                        gOCoreTmp
                            [oFdOffset * maxKvSplitCoreNum + qSeqIdx * qHeads * embed * maxKvSplitCoreNum +
                             loopIdxInBatch * headsProcess * maxKvSplitCoreNum * embed],
                        gl[lOffset + qSeqIdx * qHeads * maxKvSplitCoreNum +
                           loopIdxInBatch * headsProcess * maxKvSplitCoreNum],
                        actualHeads, headsProcess, embed, kvSplitCoreNum);
                }
            }
        }
#endif
    }

private:
    struct TaskTiling {
        uint32_t batch;
        uint32_t qHeads;
        uint32_t blockSize;
        uint32_t headSize;
        uint32_t sequenceSize;
        uint32_t headSplitSize;
        uint32_t headSplitCount;
    };

    struct Task {
        uint32_t tilingOffset;
        uint32_t qLength;
        uint32_t headStart;
        uint32_t headCount;
        uint32_t kvSplitIdx;
        uint32_t kvStart;
        uint32_t kvLength;
        uint32_t nLoop;
        uint32_t rowCount;
        uint32_t rowCountRound;
        uint32_t firstTileLength;
        uint32_t firstTileLengthRound;
    };

    struct SequenceLengths {
        uint32_t q;
        uint32_t kv;
        uint32_t kvSplitLength;
        uint32_t kvSplitCount;
    };

    CATLASS_DEVICE static SequenceLengths ReadSequenceLengths(
        const AscendC::GlobalTensor<uint32_t>& metadata, uint32_t offset)
    {
        return {
            metadata.GetValue(offset + Mla::SEQ_Q_LENGTH), metadata.GetValue(offset + Mla::SEQ_KV_LENGTH),
            metadata.GetValue(offset + Mla::SEQ_KV_SPLIT_LENGTH), metadata.GetValue(offset + Mla::SEQ_KV_SPLIT_COUNT)};
    }

    CATLASS_DEVICE static Task ReadTask(
        const AscendC::GlobalTensor<uint32_t>& metadata, const TaskTiling& tiling, uint32_t process, uint32_t& batchIdx)
    {
        using namespace Mla;
        while (batchIdx < tiling.batch && process >= metadata.GetValue(CUTASK_START_OFFSET + batchIdx + 1)) {
            ++batchIdx;
        }
        if (batchIdx == tiling.batch) {
            return {};
        }

        Task task{};
        task.tilingOffset = tiling.headSize + tiling.sequenceSize * batchIdx;
        const auto lengths = ReadSequenceLengths(metadata, task.tilingOffset);
        if (lengths.kv == 0 || lengths.kvSplitCount == 0) {
            return {};
        }

        const uint32_t localProcess = process - metadata.GetValue(CUTASK_START_OFFSET + batchIdx);
        const uint32_t headSplitIdx = localProcess / lengths.kvSplitCount;
        task.qLength = lengths.q;
        task.headStart = headSplitIdx * tiling.headSplitSize;
        task.headCount =
            headSplitIdx == tiling.headSplitCount - 1 ? tiling.qHeads - task.headStart : tiling.headSplitSize;
        task.kvSplitIdx = localProcess % lengths.kvSplitCount;
        task.kvStart = task.kvSplitIdx * lengths.kvSplitLength;
        task.kvLength = task.kvSplitIdx == lengths.kvSplitCount - 1 ? lengths.kv - task.kvStart : lengths.kvSplitLength;
        task.nLoop = (task.kvLength + tiling.blockSize - 1) / tiling.blockSize;
        task.rowCount = task.headCount * task.qLength;
        task.rowCountRound = RoundUp<BLOCK_SIZE>(task.rowCount);
        task.firstTileLength = task.nLoop == 1 ? task.kvLength : tiling.blockSize;
        task.firstTileLengthRound = RoundUp<BLOCK_SIZE>(task.firstTileLength);
        return task;
    }

    CATLASS_DEVICE static uint64_t ReadSequenceOffset(
        const AscendC::GlobalTensor<uint32_t>& metadata, uint32_t offset, Mla::SequenceField highField)
    {
        const uint32_t high = metadata.GetValue(offset + highField);
        const uint32_t low = metadata.GetValue(offset + highField + 1);
        return Mla::JoinOffset(high, low);
    }

    Arch::Resource<ArchTag> resource;
};

} // namespace Catlass::Gemm::Kernel

#endif // CATLASS_GEMM_KERNEL_ASCEND950_MLA_HPP
