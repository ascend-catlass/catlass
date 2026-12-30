/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_CONV_KERNEL_CONV3D_BIAS_ASCEND950_HPP
#define CATLASS_CONV_KERNEL_CONV3D_BIAS_ASCEND950_HPP

#include <type_traits>

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/conv_coord.hpp"
#include "catlass/coord.hpp"
#include "catlass/matrix_coord.hpp"

namespace Catlass::Conv::Kernel {

// Template for conv3d with bias kernel.
template <class BlockConv_, class BlockEpilogue_, class BlockScheduler_>
class Conv3dBiasAscend950 {
public:
    using BlockConv = BlockConv_;
    using ArchTag = typename BlockConv::ArchTag;
    static_assert(std::is_same_v<ArchTag, Arch::Ascend950>, "This Kernel requires Ascend 950");
    using CoreTileShape = typename BlockConv::CoreTileShape;
    using ElementFmap = typename BlockConv::ElementFmap;
    using LayoutFmap = typename BlockConv::LayoutFmap;
    using ElementFilter = typename BlockConv::ElementFilter;
    using LayoutFilter = typename BlockConv::LayoutFilter;
    using ElementOut = typename BlockConv::ElementOut;
    using LayoutOut = typename BlockConv::LayoutOut;
    using ElementBias = typename BlockConv::ElementBias;
    using ElementAccumulator = typename BlockConv::ElementAccumulator;

    using BlockParams = typename BlockConv::Params;

    using BlockScheduler = BlockScheduler_;

    struct Params {
        // Data members
        Conv3dNcdhwParams problemShape;
        GM_ADDR ptrFmap;
        LayoutFmap layoutFmap;
        GM_ADDR ptrFilter;
        LayoutFilter layoutFilter;
        GM_ADDR ptrOut;
        LayoutOut layoutOut;
        GM_ADDR ptrBias;
        BlockParams blockParams;
        uint32_t dWork = 1;
        uint32_t mWork = 1;

        // Methods
        CATLASS_HOST_DEVICE
        Params()
        {}

        CATLASS_HOST_DEVICE
        Params(
            Conv3dNcdhwParams const& problemShape_, GM_ADDR ptrFmap_, LayoutFmap const& layoutFmap_, GM_ADDR ptrFilter_,
            LayoutFilter const& layoutFilter_, GM_ADDR ptrOut_, LayoutOut const& layoutOut_, GM_ADDR ptrBias_,
            BlockParams const& blockParams_, uint32_t dWork_, uint32_t mWork_)
            : problemShape(problemShape_),
              ptrFmap(ptrFmap_),
              layoutFmap(layoutFmap_),
              ptrFilter(ptrFilter_),
              layoutFilter(layoutFilter_),
              ptrOut(ptrOut_),
              layoutOut(layoutOut_),
              ptrBias(ptrBias_),
              blockParams(blockParams_),
              dWork(dWork_),
              mWork(mWork_)
        {}
    };

    struct Arguments {
        Conv3dNcdhwParams problemShape;
        GM_ADDR ptrFmap;
        GM_ADDR ptrFilter;
        GM_ADDR ptrOut;
        GM_ADDR ptrBias;
        BlockParams blockParams;
        uint32_t dWork = 1;
        uint32_t mWork = 1;
    };

    static bool CanImplement(const Arguments& args)
    {
        return args.dWork != 0 && args.mWork != 0 && args.ptrFmap != nullptr && args.ptrFilter != nullptr &&
               args.ptrOut != nullptr && (args.blockParams.biasBytes == 0 || args.ptrBias != nullptr) &&
               BlockConv::CanImplement(args.problemShape, args.blockParams);
    }

    static size_t GetWorkspaceSize(const Arguments& args)
    {
        return 0;
    }

    // 调用方须先通过 CanImplement 校验，再生成启动参数。
    static Params ToUnderlyingArguments(const Arguments& args, uint8_t* workspace)
    {
        LayoutFmap layoutFmap = MakeFmapLayout(args.problemShape);
        LayoutFilter layoutFilter = MakeFilterLayout(args.problemShape);
        LayoutOut layoutOut = MakeOutputLayout(args.problemShape);
        Params params{args.problemShape, args.ptrFmap, layoutFmap,       args.ptrFilter, layoutFilter, args.ptrOut,
                      layoutOut,         args.ptrBias, args.blockParams, args.dWork,     args.mWork};
        return params;
    }

    // Methods
    CATLASS_DEVICE
    Conv3dBiasAscend950()
    {}

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params);

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const& params)
    {
        static_assert(BlockScheduler::USE_FIXED_OUTPUT_TILE, "This Kernel requires fixed output tiles");
        RunFixedOutputTiles(params);
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const& params)
    {}

private:
    CATLASS_HOST_DEVICE
    static LayoutFmap MakeFmapLayout(Conv3dNcdhwParams const& problem)
    {
        if constexpr (std::is_same_v<LayoutFmap, layout::NCDHW>) {
            return LayoutFmap::MakeLayout(problem.batch(), problem.cin(), problem.di(), problem.hi(), problem.wi());
        } else {
            return LayoutFmap::MakeLayout(
                problem.batch(), problem.di(), problem.cin1(), problem.hi(), problem.wi(), problem.cin0());
        }
    }

    CATLASS_HOST_DEVICE
    static LayoutFilter MakeFilterLayout(Conv3dNcdhwParams const& problem)
    {
        if constexpr (std::is_same_v<LayoutFilter, layout::NCDHWFilter>) {
            return LayoutFilter::MakeLayout(problem.cout(), problem.cin(), problem.kd(), problem.kh(), problem.kw());
        } else {
            return LayoutFilter::MakeLayout(problem.kdc1khkw(), problem.n1(), problem.n0(), problem.cin0());
        }
    }

    CATLASS_HOST_DEVICE
    static LayoutOut MakeOutputLayout(Conv3dNcdhwParams const& problem)
    {
        if constexpr (std::is_same_v<LayoutOut, layout::NCDHW>) {
            return LayoutOut::MakeLayout(problem.batch(), problem.cout(), problem.dout(), problem.ho(), problem.wo());
        } else {
            return LayoutOut::MakeLayout(
                problem.batch(), problem.dout(), problem.cout1(), problem.ho(), problem.wo(), problem.cout0());
        }
    }

    CATLASS_DEVICE
    void RunFixedOutputTiles(Params const& params)
    {
        BlockScheduler convBlockScheduler(
            Conv3dOutputCoord{
                params.problemShape.batch(), params.problemShape.dout(), params.problemShape.cout1(),
                params.problemShape.ho(), params.problemShape.wo()},
            params.blockParams.coreTile, params.dWork, params.mWork);
        uint32_t coreLoops = convBlockScheduler.GetCoreLoops();

        Arch::Resource<ArchTag> resource;
        BlockConv blockConv(resource, params.problemShape, params.blockParams);
        AscendC::GlobalTensor<ElementFmap> fmapGm;
        fmapGm.SetGlobalBuffer((__gm__ ElementFmap*)params.ptrFmap);
        AscendC::GlobalTensor<ElementFilter> filterGm;
        filterGm.SetGlobalBuffer((__gm__ ElementFilter*)params.ptrFilter);
        AscendC::GlobalTensor<ElementOut> outGm;
        outGm.SetGlobalBuffer((__gm__ ElementOut*)params.ptrOut);
        AscendC::GlobalTensor<ElementBias> biasGm;
        biasGm.SetGlobalBuffer((__gm__ ElementBias*)params.ptrBias);

        for (uint32_t loopIdx = AscendC::GetBlockIdx(); loopIdx < coreLoops; loopIdx += AscendC::GetBlockNum()) {
            uint32_t workRegionSize = convBlockScheduler.GetWorkRegionSize(loopIdx);
            for (uint32_t workItemIdx = 0; workItemIdx < workRegionSize; ++workItemIdx) {
                auto blockCoord = convBlockScheduler.GetWorkItemCoord(loopIdx, workItemIdx);
                auto dimStart = convBlockScheduler.GetDimStartIdx(blockCoord);
                auto actualTile = convBlockScheduler.GetActualBlockShape(blockCoord, dimStart);

                uint32_t outputHwStart = dimStart.h() * params.problemShape.wo() + dimStart.w();

                Conv3d6HdCoord offsetFmap{dimStart.n(), 0, 0, 0};
                const uint32_t filterElementOffset = dimStart.c1() * params.problemShape.cout0();
                const uint32_t filterN1Coord = std::is_same_v<LayoutFilter, layout::KDC1KHKWN1N0C0> ?
                                                   filterElementOffset / params.problemShape.n0() :
                                                   filterElementOffset;
                Conv3dFracZ3dCoord offsetFilter{0, filterN1Coord};
                Conv3d6HdCoord offsetOut{dimStart.n(), dimStart.d(), dimStart.c1(), outputHwStart};

                bool hasNextWorkItem = workItemIdx + 1 < workRegionSize;
                Conv3dOutputCoord nextDimStart;
                Conv3dOutputCoord nextActualTile;
                if (hasNextWorkItem) {
                    auto nextBlockCoord = convBlockScheduler.GetWorkItemCoord(loopIdx, workItemIdx + 1);
                    nextDimStart = convBlockScheduler.GetDimStartIdx(nextBlockCoord);
                    nextActualTile = convBlockScheduler.GetActualBlockShape(nextBlockCoord, nextDimStart);
                }

                // Look ahead across round-robin tasks only within the same batch:
                // the Block receives a batch-relative fmap pointer.
                const uint32_t nextTask = loopIdx + AscendC::GetBlockNum();
                if (!hasNextWorkItem && nextTask < coreLoops) {
                    auto nextCoord = convBlockScheduler.GetWorkItemCoord(nextTask, 0);
                    auto nextStart = convBlockScheduler.GetDimStartIdx(nextCoord);
                    if (nextStart.n() == dimStart.n() && nextStart.c1() == dimStart.c1()) {
                        nextDimStart = nextStart;
                        nextActualTile = convBlockScheduler.GetActualBlockShape(nextCoord, nextStart);
                        hasNextWorkItem = true;
                    }
                }
                // Block owns all intra-work-item traversal, residency and pipeline state.
                auto workFmap = fmapGm[params.layoutFmap.GetOffset(offsetFmap)];
                auto workFilter = filterGm[params.layoutFilter.GetOffset(offsetFilter)];
                auto workOut = outGm[params.layoutOut.GetOffset(offsetOut)];
                auto workBias = biasGm[dimStart.c1() * params.problemShape.cout0()];
                blockConv(
                    workFmap, params.layoutFmap, workFilter, params.layoutFilter, workOut, params.layoutOut, workBias,
                    actualTile, dimStart, hasNextWorkItem, nextActualTile, nextDimStart);
            }
        }
    }
};

} // namespace Catlass::Conv::Kernel
#endif // CATLASS_CONV_KERNEL_CONV3D_BIAS_ASCEND950_HPP
