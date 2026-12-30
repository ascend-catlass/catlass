/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_GEMM_KERNEL_OPTIMIZED_MATMUL_TLA_HPP
#define CATLASS_GEMM_KERNEL_OPTIMIZED_MATMUL_TLA_HPP

#include <cstdint>
#include <limits>
#include "catlass/catlass.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/gemm/tile/tile_copy_tla.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

namespace Catlass::Gemm::Kernel {

template <class ArchTag_, class TensorIn_, class TensorOut_, uint32_t COMPUTE_LENGTH>
struct PaddingMatrixBlockND {
public:
    using ArchTag = ArchTag_;
    using TensorIn = TensorIn_;
    using TensorOut = TensorOut_;
    using Element = typename TensorIn::Element;
    using LayoutIn = typename TensorIn::Layout;
    using LayoutOut = typename TensorOut::Layout;

    using LayoutInner = tla::Layout<tla::Shape<uint32_t, uint32_t>, tla::Stride<int64_t, tla::Int<1>>>;
    using TensorInnerUb = tla::Tensor<
        AscendC::LocalTensor<Element>, LayoutInner, tla::Coord<tla::_0, tla::_0>, AscendC::TPosition::VECCALC>;
    using TensorInnerSrcGm =
        tla::Tensor<AscendC::GlobalTensor<Element>, LayoutInner, tla::Coord<tla::_0, tla::_0>, AscendC::TPosition::GM>;

    using LayoutInnerDstGm = tla::Layout<
        tla::Shape<tla::Shape<uint32_t, uint32_t>, tla::Shape<uint32_t, uint32_t>>,
        tla::Stride<tla::Stride<int64_t, int64_t>, tla::Stride<tla::Int<1>, int64_t>>>;
    using TensorInnerDstGm = tla::Tensor<
        AscendC::GlobalTensor<Element>, LayoutInnerDstGm, tla::Coord<tla::_0, tla::_0>, AscendC::TPosition::GM>;

    using CopyGm2Ub = Catlass::Gemm::Tile::TileCopyTla<ArchTag, TensorInnerSrcGm, TensorInnerUb>;
    using CopyUb2Gm = Catlass::Gemm::Tile::TileCopyTlaExt<
        ArchTag, TensorInnerUb, TensorInnerDstGm, layout::RowMajor, layout::PaddingRowMajor>;

    static constexpr uint32_t ELE_NUM_PER_C0 = BYTE_PER_C0 / sizeof(Element);

    CopyGm2Ub copyGm2Ub;
    CopyUb2Gm copyUb2Gm;

    CATLASS_DEVICE
    PaddingMatrixBlockND(Arch::Resource<ArchTag>& resource)
    {
        int64_t bufferOffset = 0;
        for (uint32_t i = 0; i < BUFFER_NUM; i++) {
            // 在ub上分配空间
            inputBuffer[i] = resource.ubBuf.template GetBufferByByte<Element>(bufferOffset * sizeof(Element));
            // 每一片UB上的开均分到BUFFER_NUM的空间
            bufferOffset += COMPUTE_LENGTH;
        }
    }

    template <class Tensor>
    CATLASS_DEVICE auto GetPaddingTensorSrc(Tensor const& tensor)
    {
        if constexpr (std::is_same_v<typename Tensor::Layout, LayoutInner>) {
            return tensor;
        } else {
            auto shape = tla::MakeShape(tla::get<1>(tensor.shape()), tla::get<0>(tensor.shape()));
            auto stride = tla::MakeStride(tla::get<1>(tensor.stride()), tla::get<0>(tensor.stride()));
            return tla::MakeTensor(tensor.data(), MakeLayout(shape, stride), Arch::PositionGM{});
        }
    }

    template <class Tensor>
    CATLASS_DEVICE auto GetPaddingTensorDst(Tensor const& tensor)
    {
        if constexpr (std::is_same_v<typename Tensor::Layout, LayoutInnerDstGm>) {
            return tensor;
        } else {
            auto shape = tla::MakeShape(tla::get<1>(tensor.shape()), tla::get<0>(tensor.shape()));
            auto stride = tla::MakeStride(tla::get<1>(tensor.stride()), tla::get<0>(tensor.stride()));
            return tla::MakeTensor(tensor.data(), MakeLayout(shape, stride), Arch::PositionGM{});
        }
    }

    template <class TensorDst, class TensorSrc>
    CATLASS_DEVICE void operator()(TensorDst& tensorDst, TensorSrc const& tensorSrc)
    {
        uint32_t aivNum = AscendC::GetBlockNum() * AscendC::GetSubBlockNum();
        uint32_t aivId = AscendC::GetBlockIdx();
        if (static_cast<uint64_t>(tla::get<0>(tensorSrc.shape())) == 0ULL ||
            static_cast<uint64_t>(tla::get<1>(tensorSrc.shape())) == 0ULL || aivNum == 0U || aivId >= aivNum) {
            return;
        }
        // Fail loudly on invalid non-empty block geometry instead of silently signaling padding completion.
        if (static_cast<uint64_t>(tla::get<0, 0>(tensorDst.shape())) == 0ULL ||
            static_cast<uint64_t>(tla::get<1, 0>(tensorDst.shape())) == 0ULL) {
            AscendC::Trap();
            return;
        }
        auto paddingTensorSrc = GetPaddingTensorSrc(tensorSrc);
        auto paddingTensorDst = GetPaddingTensorDst(tensorDst);

        // 按照行切块，每行为一个tile块
        uint32_t tilesNum = tla::get<0>(paddingTensorSrc.shape());
        uint32_t tileLen = tla::get<1>(paddingTensorSrc.shape());
        uint32_t blockCols = tla::get<1, 0>(paddingTensorDst.shape());
        if (tilesNum == 0U || tileLen == 0U) {
            return;
        }
        if (blockCols == 0U || blockCols > COMPUTE_LENGTH || blockCols > static_cast<uint32_t>(UINT16_MAX)) {
            AscendC::Trap();
            return;
        }
        uint32_t roundTileLen = 0;
        uint32_t maxRowRead = 0;
        bool useChunkedLoop = (tileLen > COMPUTE_LENGTH) || (tileLen > static_cast<uint32_t>(UINT16_MAX));
        if (!useChunkedLoop) {
            roundTileLen = RoundUp<BYTE_PER_BLK / sizeof(Element)>(tileLen);
            uint32_t padTileLen = RoundUp(tileLen, blockCols);
            // Trailing [tileLen, padTileLen) in GM workspace is don't-care padding (downstream Nd2Nz/Mmad strictly
            // bounds reads and MACs to actualShape), so UB rows stay densely packed at stride roundTileLen while
            // maxRowRead keeps the last tile's copyUb2Gm read strictly within [0, COMPUTE_LENGTH).
            maxRowRead = Max(roundTileLen, padTileLen);
            uint64_t singleTransferBlocks = 1ULL + (static_cast<uint64_t>(tileLen) - 1U) / blockCols;
            useChunkedLoop = (maxRowRead > COMPUTE_LENGTH) || (singleTransferBlocks > 4095ULL);
        }
        // 计算每一个aiv要计算的大小，对于剩余的工作从前向后增加
        uint32_t tilesPerAiv = tilesNum / aivNum;
        uint32_t tileRemain = tilesNum % aivNum;
        if (aivId < tileRemain) {
            tilesPerAiv++;
        }
        // 因为前面进行了工作重分配，所以相应后面的aiv处理的偏移量要后移
        uint32_t mIdx = aivId * tilesPerAiv;
        if (aivId >= tileRemain) {
            mIdx += tileRemain;
        }
        MatrixCoord blockOffset(mIdx, 0);
        // 配置UB到GM的信号量
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventIds[0]);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventIds[1]);
        uint64_t coreLoops{0};
        if (useChunkedLoop) {
            // Handle the same tile on multiple loops; cap chunk width at UINT16_MAX and DMA blocks <= 4095.
            uint64_t capByDma = static_cast<uint64_t>(blockCols) * 4095ULL;
            uint64_t baseCap = (COMPUTE_LENGTH < static_cast<uint32_t>(UINT16_MAX)) ? COMPUTE_LENGTH :
                                                                                      static_cast<uint32_t>(UINT16_MAX);
            uint32_t chunkLimit = static_cast<uint32_t>((baseCap < capByDma) ? baseCap : capByDma);
            uint32_t maxChunkLen = RoundDown(chunkLimit, blockCols);
            uint32_t loopsPerTile = 1U + (tileLen - 1U) / maxChunkLen;
            coreLoops = static_cast<uint64_t>(tilesPerAiv) * loopsPerTile;
            for (uint64_t loopIdx = 0; loopIdx < coreLoops; ++loopIdx) {
                uint32_t tileIdx = static_cast<uint32_t>(loopIdx / loopsPerTile);
                uint32_t inTileLoopIdx = static_cast<uint32_t>(loopIdx % loopsPerTile);
                auto offset = tla::MakeCoord(mIdx + tileIdx, inTileLoopIdx * maxChunkLen);
                uint32_t actualDataNum = maxChunkLen;
                if (tileLen - inTileLoopIdx * maxChunkLen < maxChunkLen) {
                    actualDataNum = tileLen - inTileLoopIdx * maxChunkLen;
                }

                auto tensorTileSrc =
                    GetTile(paddingTensorSrc, offset, tla::MakeShape(static_cast<uint32_t>(1), actualDataNum));
                // Skip chunks entirely beyond originShape to avoid 0-byte DataCopyPad calls.
                if (static_cast<uint64_t>(tla::get<0>(tensorTileSrc.originShape())) == 0ULL ||
                    static_cast<uint64_t>(tla::get<1>(tensorTileSrc.originShape())) == 0ULL) {
                    continue;
                }

                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventIds[bufferIndex]);
                auto tensorTileDst =
                    GetTile(paddingTensorDst, offset, tla::MakeShape(static_cast<uint32_t>(1), actualDataNum));

                auto layoutDstUb = MakeLayout(
                    tla::MakeShape(static_cast<uint32_t>(1), actualDataNum),
                    tla::MakeStride(static_cast<int64_t>(COMPUTE_LENGTH), tla::Int<1>{}));
                auto tensorDstUb = tla::MakeTensor(inputBuffer[bufferIndex], layoutDstUb, Arch::PositionUB{});

                copyGm2Ub(tensorDstUb, tensorTileSrc);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(eventIds[bufferIndex]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(eventIds[bufferIndex]);

                auto layoutSrcUb = MakeLayout(
                    tla::MakeShape(1U + (actualDataNum - 1U) / blockCols, tla::get<1, 0>(paddingTensorDst.shape())),
                    tla::MakeStride(static_cast<int64_t>(tla::get<1, 0>(paddingTensorDst.shape())), tla::Int<1>{}));
                auto tensorSrcUb = tla::MakeTensor(inputBuffer[bufferIndex], layoutSrcUb, Arch::PositionUB{});
                copyUb2Gm(tensorTileDst, tensorSrcUb);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventIds[bufferIndex]);

                bufferIndex = (bufferIndex + 1) % BUFFER_NUM;
            }
        } else {
            // Handle multiple tile each loop.
            uint32_t tilesPerLoop = (COMPUTE_LENGTH - maxRowRead) / roundTileLen + 1U;
            if (tilesPerLoop > 4095U) {
                tilesPerLoop = 4095U;
            }
            int64_t srcStride = static_cast<int64_t>(tla::get<0>(paddingTensorSrc.stride()));
            constexpr uint64_t maxGapElems = std::numeric_limits<uint32_t>::max() / sizeof(Element);
            if ((srcStride < static_cast<int64_t>(tileLen)) ||
                ((srcStride > static_cast<int64_t>(tileLen)) &&
                 (static_cast<uint64_t>(srcStride - static_cast<int64_t>(tileLen)) > maxGapElems))) {
                tilesPerLoop = 1U;
            }
            coreLoops = (tilesPerAiv == 0U) ? 0ULL : (static_cast<uint64_t>(tilesPerAiv) - 1U) / tilesPerLoop + 1U;
            for (uint64_t loopIdx = 0; loopIdx < coreLoops; ++loopIdx) {
                uint32_t tileIdx = static_cast<uint32_t>(loopIdx) * tilesPerLoop;
                uint32_t actualTilesNum = tilesPerLoop;
                if (tilesPerAiv - tileIdx < tilesPerLoop) {
                    actualTilesNum = tilesPerAiv - tileIdx;
                }
                auto offset = tla::MakeCoord(mIdx + tileIdx, static_cast<uint32_t>(0));

                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventIds[bufferIndex]);
                auto tensorTileSrc = GetTile(paddingTensorSrc, offset, tla::MakeShape(actualTilesNum, tileLen));

                auto layoutDstUb = MakeLayout(
                    tla::MakeShape(actualTilesNum, tileLen),
                    tla::MakeStride(static_cast<int64_t>(roundTileLen), tla::Int<1>{}));
                auto tensorDstUb = tla::MakeTensor(inputBuffer[bufferIndex], layoutDstUb, Arch::PositionUB{});

                copyGm2Ub(tensorDstUb, tensorTileSrc);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(eventIds[bufferIndex]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(eventIds[bufferIndex]);

                auto layoutSrcUb = MakeLayout(
                    tla::MakeShape(1U + (tileLen - 1U) / blockCols, tla::get<1, 0>(paddingTensorDst.shape())),
                    tla::MakeStride(static_cast<int64_t>(tla::get<1, 0>(paddingTensorDst.shape())), tla::Int<1>{}));
                for (uint32_t i = 0; i < actualTilesNum; ++i) {
                    auto tensorTileDst = GetTile(
                        paddingTensorDst, tla::MakeCoord(mIdx + tileIdx + i, static_cast<uint32_t>(0)),
                        tla::MakeShape(static_cast<uint32_t>(1), tileLen));
                    auto tensorSrcUb =
                        tla::MakeTensor(inputBuffer[bufferIndex][i * roundTileLen], layoutSrcUb, Arch::PositionUB{});
                    copyUb2Gm(tensorTileDst, tensorSrcUb);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventIds[bufferIndex]);

                bufferIndex = (bufferIndex + 1) % BUFFER_NUM;
            }
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventIds[0]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventIds[1]);
    }

    CATLASS_DEVICE
    ~PaddingMatrixBlockND()
    {}

private:
    static const uint32_t BUFFER_NUM = 2;
    AscendC::LocalTensor<Element> inputBuffer[BUFFER_NUM];
    AscendC::TEventID eventIds[BUFFER_NUM] = {EVENT_ID0, EVENT_ID1};
    uint32_t bufferIndex{0};
    static_assert(
        static_cast<uint64_t>(BUFFER_NUM) * COMPUTE_LENGTH <= ArchTag::UB_SIZE / sizeof(Element),
        "Excedding the UB space!");
    static_assert(
        (ELE_NUM_PER_C0 > 0U) && (COMPUTE_LENGTH >= ELE_NUM_PER_C0) && ((COMPUTE_LENGTH % ELE_NUM_PER_C0) == 0U),
        "COMPUTE_LENGTH must be a positive multiple of C0 elements.");
};

template <class BlockMmad_, class BlockEpilogue_, class BlockScheduler_, class PaddingA, class PaddingB>
class OptimizedMatmulTla {
public:
    using BlockMmad = BlockMmad_;
    using ArchTag = typename BlockMmad::ArchTag;
    using ElementA = typename BlockMmad::ElementA;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutWA = typename BlockMmad::LayoutA;
    using LayoutWB = typename BlockMmad::LayoutB;

    template <class T>
    struct LayoutHelper {
        using type = typename T::LayoutIn;
    };
    template <>
    struct LayoutHelper<void> {
        using type = void;
    };
    using LayoutA = std::conditional_t<std::is_void_v<PaddingA>, LayoutWA, typename LayoutHelper<PaddingA>::type>;
    using LayoutB = std::conditional_t<std::is_void_v<PaddingB>, LayoutWB, typename LayoutHelper<PaddingB>::type>;

    using L1TileShape = typename BlockMmad::L1TileShape;
    using ElementC = typename BlockMmad::ElementC;
    using LayoutC = typename BlockMmad::LayoutC;

    using BlockScheduler = BlockScheduler_;

    static constexpr uint32_t L1_TILE_M = tla::get<0>(L1TileShape{});
    static constexpr uint32_t L1_TILE_N = tla::get<1>(L1TileShape{});
    static constexpr uint32_t L1_TILE_K = tla::get<2>(L1TileShape{});

    /// Parameters structure
    struct Params {
        // Data members
        GemmCoord problemShape;
        GM_ADDR ptrA;
        LayoutA layoutA;
        GM_ADDR ptrB;
        LayoutB layoutB;
        GM_ADDR ptrC;
        LayoutC layoutC;
        GM_ADDR ptrWA;
        LayoutWA layoutWA;
        GM_ADDR ptrWB;
        LayoutWB layoutWB;

        // Methods
        CATLASS_HOST_DEVICE
        Params()
        {}

        CATLASS_HOST_DEVICE
        Params(
            GemmCoord const& problemShape_, GM_ADDR ptrA_, LayoutA layoutA_, GM_ADDR ptrB_, LayoutB layoutB_,
            GM_ADDR ptrC_, LayoutC layoutC_, GM_ADDR ptrWA_, LayoutWA layoutWA_, GM_ADDR ptrWB_, LayoutWB layoutWB_)
            : problemShape(problemShape_),
              ptrA(ptrA_),
              layoutA(layoutA_),
              ptrB(ptrB_),
              layoutB(layoutB_),
              ptrC(ptrC_),
              layoutC(layoutC_),
              ptrWA(ptrWA_),
              layoutWA(layoutWA_),
              ptrWB(ptrWB_),
              layoutWB(layoutWB_)
        {}
    };

    struct Arguments {
        GemmCoord problemShape;
        uint8_t* ptrA;
        LayoutA layoutA;
        uint8_t* ptrB;
        LayoutB layoutB;
        uint8_t* ptrC;
        LayoutC layoutC;
        uint8_t* ptrWA;
        LayoutWA layoutWA;
        uint8_t* ptrWB;
        LayoutWB layoutWB;
    };

    static bool CanImplement(const Arguments& args)
    {
        return true;
    }

    static size_t GetWorkspaceSize(const Arguments& args)
    {
        return 0;
    }

    static Params ToUnderlyingArguments(const Arguments& args, uint8_t* workspace)
    {
        Params params{args.problemShape, args.ptrA,  args.layoutA,  args.ptrB,  args.layoutB, args.ptrC,
                      args.layoutC,      args.ptrWA, args.layoutWA, args.ptrWB, args.layoutWB};
        return params;
    }

    // Methods
    CATLASS_DEVICE
    OptimizedMatmulTla()
    {}

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params);

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const& params)
    {
        if constexpr (!std::is_void_v<PaddingA>) {
            AscendC::GlobalTensor<ElementA> gmA;
            AscendC::GlobalTensor<ElementA> gmWA;
            gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA*>(params.ptrA));
            gmWA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA*>(params.ptrWA));
            auto tensorA = tla::MakeTensor(gmA, params.layoutA, Arch::PositionGM{});
            auto tensorWA = tla::MakeTensor(gmWA, params.layoutWA, Arch::PositionGM{});
            PaddingA paddingA(resource);
            paddingA(tensorWA, tensorA);
        }

        if constexpr (!std::is_void_v<PaddingB>) {
            AscendC::GlobalTensor<ElementB> gmB;
            AscendC::GlobalTensor<ElementB> gmWB;
            gmB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB*>(params.ptrB));
            gmWB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB*>(params.ptrWB));
            auto tensorB = tla::MakeTensor(gmB, params.layoutB, Arch::PositionGM{});
            auto tensorWB = tla::MakeTensor(gmWB, params.layoutWB, Arch::PositionGM{});
            PaddingB paddingB(resource);
            paddingB(tensorWB, tensorB);
            // 0x0 synchronization control between AI Core
        }
        if constexpr (!std::is_void_v<PaddingA> || !std::is_void_v<PaddingB>) {
            Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
            Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(flagAivFinishPadding);
        }

        AscendC::PipeBarrier<PIPE_ALL>();
    }

    /// Executes matmul
    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const& params)
    {
        if (!std::is_void_v<PaddingA> || !std::is_void_v<PaddingB>) {
            Catlass::Arch::CrossCoreWaitFlag(flagAivFinishPadding);
        }

        BlockScheduler matmulBlockScheduler(params.problemShape, MakeCoord(L1_TILE_M, L1_TILE_N));
        uint32_t coreLoops = matmulBlockScheduler.GetCoreLoops();

        // Represent the full gm
        AscendC::GlobalTensor<ElementA> gmA;
        gmA.SetGlobalBuffer((__gm__ ElementA*)params.ptrWA);
        AscendC::GlobalTensor<ElementB> gmB;
        gmB.SetGlobalBuffer((__gm__ ElementB*)params.ptrWB);
        AscendC::GlobalTensor<ElementC> gmC;
        gmC.SetGlobalBuffer((__gm__ ElementC*)params.ptrC);

        auto tensorA = tla::MakeTensor(gmA, params.layoutWA, Arch::PositionGM{});
        auto tensorB = tla::MakeTensor(gmB, params.layoutWB, Arch::PositionGM{});
        auto tensorC = tla::MakeTensor(gmC, params.layoutC, Arch::PositionGM{});

        BlockMmad blockMmad(resource);

        for (uint32_t loopIdx = AscendC::GetBlockIdx(); loopIdx < coreLoops; loopIdx += AscendC::GetBlockNum()) {
            // Compute block location
            GemmCoord blockCoord = matmulBlockScheduler.GetBlockCoord(loopIdx);
            GemmCoord actualBlockShape = matmulBlockScheduler.GetActualBlockShape(blockCoord);

            // Compute initial location in logical coordinates
            auto tensorBlockA = GetTile(
                tensorA, tla::MakeCoord(blockCoord.m() * L1_TILE_M, blockCoord.k() * L1_TILE_K),
                tla::MakeShape(actualBlockShape.m(), actualBlockShape.k()));
            auto tensorBlockB = GetTile(
                tensorB, tla::MakeCoord(blockCoord.k() * L1_TILE_K, blockCoord.n() * L1_TILE_N),
                tla::MakeShape(actualBlockShape.k(), actualBlockShape.n()));
            auto tensorBlockC = GetTile(
                tensorC, tla::MakeCoord(blockCoord.m() * L1_TILE_M, blockCoord.n() * L1_TILE_N),
                tla::MakeShape(actualBlockShape.m(), actualBlockShape.n()));

            bool isFirstBlock = (loopIdx == AscendC::GetBlockIdx());
            bool hasNextBlock = false;
            GemmCoord nextBlockCoord;
            GemmCoord nextActualBlockShape;
            if (loopIdx + AscendC::GetBlockNum() < coreLoops) {
                hasNextBlock = true;
                nextBlockCoord = matmulBlockScheduler.GetBlockCoord(loopIdx + AscendC::GetBlockNum());
                nextActualBlockShape = matmulBlockScheduler.GetActualBlockShape(nextBlockCoord);
            }

            auto nextTensorBlockA = GetTile(
                tensorA, tla::MakeCoord(nextBlockCoord.m() * L1_TILE_M, nextBlockCoord.k() * L1_TILE_K),
                tla::MakeShape(nextActualBlockShape.m(), nextActualBlockShape.k()));
            auto nextTensorBlockB = GetTile(
                tensorB, tla::MakeCoord(nextBlockCoord.k() * L1_TILE_K, nextBlockCoord.n() * L1_TILE_N),
                tla::MakeShape(nextActualBlockShape.k(), nextActualBlockShape.n()));

            // Compute block-scoped matrix multiply-add
            blockMmad(
                tensorBlockA, tensorBlockB, tensorBlockC, nextTensorBlockA, nextTensorBlockB, actualBlockShape,
                nextActualBlockShape, isFirstBlock, hasNextBlock);
        }

        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    static constexpr Arch::FlagID FLAG_AIV_FINISH_STORE = 0;
    Arch::CrossCoreFlag flagAivFinishPadding{FLAG_AIV_FINISH_STORE};
    Arch::Resource<ArchTag> resource;
};

} // namespace Catlass::Gemm::Kernel

#endif // CATLASS_GEMM_KERNEL_OPTIMIZED_MATMUL_TLA_HPP
