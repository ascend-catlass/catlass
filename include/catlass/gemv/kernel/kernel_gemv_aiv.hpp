/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_GEMV_KERNEL_GEMV_AIV_HPP
#define CATLASS_GEMV_KERNEL_GEMV_AIV_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/gemv_coord.hpp"
#include "catlass/gemv/helper.hpp"

namespace Catlass::Gemv::Kernel {

// template for gemv kernel, Compute z = αAx + βy
template <class BlockGemv_, class BlockEpilogue_>
class KernelGemvAiv {
public:
    using BlockGemv = BlockGemv_;
    using ArchTag = typename BlockGemv::ArchTag;
    using UBTileShape = typename BlockGemv::UBTileShape;
    using ElementA = typename BlockGemv::ElementA;
    using LayoutA = typename BlockGemv::LayoutA;
    using ElementX = typename BlockGemv::ElementX;
    using LayoutX = typename BlockGemv::LayoutX;
    using ElementY = typename BlockGemv::ElementY;
    using LayoutY = typename BlockGemv::LayoutY;
    using ElementAccumulator = typename BlockGemv::ElementAccumulator;
    using VecCopyUbToGm = typename BlockGemv::VecCopyUbToGm;

    /// Parameters structure
    struct Params {
        // Data members
        GemvCoord problemShape;
        GM_ADDR ptrA;
        LayoutA layoutA;
        GM_ADDR ptrX;
        LayoutX layoutX;
        GM_ADDR ptrY;
        LayoutY layoutY;
        GM_ADDR ptrZ;
        float alpha;
        float beta;
        uint32_t split{1U};

        // Methods
        CATLASS_HOST_DEVICE
        Params()
        {}

        CATLASS_HOST_DEVICE
        Params(
            GemvCoord const& problemShape_, GM_ADDR ptrA_, LayoutA layoutA_, GM_ADDR ptrX_, LayoutX layoutX_,
            GM_ADDR ptrY_, LayoutY layoutY_, GM_ADDR ptrZ_, float alpha_, float beta_, uint32_t split_)
            : problemShape(problemShape_),
              ptrA(ptrA_),
              layoutA(layoutA_),
              ptrX(ptrX_),
              layoutX(layoutX_),
              ptrY(ptrY_),
              layoutY(layoutY_),
              ptrZ(ptrZ_),
              alpha(alpha_),
              beta(beta_),
              split(split_)
        {}
    };

    // TODO: add arguments
    struct Arguments {
        GemvCoord problemShape;
        GM_ADDR ptrA;
        GM_ADDR ptrX;
        GM_ADDR ptrY;
        GM_ADDR ptrZ;
        float alpha;
        float beta;
        uint32_t split{1U};
    };

    static bool CanImplement(const Arguments& args)
    {
        return helper::IsValidGemvSplit<LayoutA, VecCopyUbToGm>(
            args.split, args.problemShape.m(), args.problemShape.n());
    }

    static size_t GetWorkspaceSize(const Arguments& args)
    {
        return sizeof(ElementY) * args.problemShape.m();
    }

    static Params ToUnderlyingArguments(const Arguments& args, uint8_t* workspace)
    {
        (void)workspace;
        GemvCoord problemShape = args.problemShape;
        uint32_t m = problemShape.m();
        uint32_t n = problemShape.n();
        LayoutA layoutA{m, n};
        LayoutX layoutX{n};
        LayoutY layoutY{m};
        Params params{problemShape, args.ptrA, layoutA,    args.ptrX, layoutX,   args.ptrY,
                      layoutY,      args.ptrZ, args.alpha, args.beta, args.split};
        return params;
    }

    // Methods
    CATLASS_DEVICE
    KernelGemvAiv()
    {}

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params) {};

    /// Executes one Matmul
    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const& params)
    {}

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const& params)
    {
        if (!helper::IsValidGemvSplit<LayoutA, VecCopyUbToGm>(
                params.split, params.problemShape.m(), params.problemShape.n())) {
            return;
        }
        const uint32_t m = params.problemShape.m();
        const uint32_t n = params.problemShape.n();
        constexpr bool isColumnMajor = std::is_same_v<LayoutA, Catlass::layout::ColumnMajor>;
        constexpr bool isAtomicAdd = VecCopyUbToGm::IS_ATOMIC_ADD;

        AscendC::SetAtomicNone();
        Arch::Resource<ArchTag> resource;
        BlockGemv blockGemv(resource);
        uint32_t align = helper::UBAlignHelper<ElementA>::ALIGN;
        uint32_t maxmPerBlock_round = RoundUp(UBTileShape::M, align);

        // add split k
        uint64_t effectiveSplit = isColumnMajor ? static_cast<uint64_t>(params.split) : 1ULL;
        uint64_t nSplit = static_cast<uint64_t>(n) / effectiveSplit;
        uint64_t mLoopNum = CeilDiv(static_cast<uint64_t>(m), static_cast<uint64_t>(maxmPerBlock_round));
        uint64_t loopNum = mLoopNum * effectiveSplit;
        float realBetaBase = params.beta;
        if constexpr (isColumnMajor) {
            if constexpr (isAtomicAdd) {
                realBetaBase = params.beta - 1.0f;
            }
        }

        // Represent the full gm
        AscendC::GlobalTensor<ElementA> gmA;
        gmA.SetGlobalBuffer((__gm__ ElementA*)params.ptrA);
        AscendC::GlobalTensor<ElementX> gmX;
        gmX.SetGlobalBuffer((__gm__ ElementX*)params.ptrX);
        AscendC::GlobalTensor<ElementY> gmY;
        gmY.SetGlobalBuffer((__gm__ ElementY*)params.ptrY);
        AscendC::GlobalTensor<ElementY> gmZ;
        gmZ.SetGlobalBuffer((__gm__ ElementY*)params.ptrZ);

        uint64_t aivNum =
            static_cast<uint64_t>(AscendC::GetBlockNum()) * static_cast<uint64_t>(AscendC::GetTaskRation());
        uint64_t aivId = static_cast<uint64_t>(AscendC::GetBlockIdx());
        if (aivNum == 0ULL || aivId >= aivNum) {
            return;
        }

        for (uint64_t loopId = aivId; loopId < loopNum; loopId += aivNum) {
            uint64_t mBlockIdx = loopId / effectiveSplit;
            uint64_t splitIdx = loopId % effectiveSplit;
            uint64_t mStart = mBlockIdx * static_cast<uint64_t>(maxmPerBlock_round);
            uint32_t m_actual = (mStart + static_cast<uint64_t>(maxmPerBlock_round) > static_cast<uint64_t>(m)) ?
                                    static_cast<uint32_t>(static_cast<uint64_t>(m) - mStart) :
                                    maxmPerBlock_round;
            uint32_t n_actual = n;
            int64_t offset_matrix = 0;
            int64_t offset_vector_out = static_cast<int64_t>(mStart);
            int64_t offset_vector_in = 0;

            if constexpr (isColumnMajor) {
                uint64_t nStart = splitIdx * nSplit;
                offset_matrix = static_cast<int64_t>(nStart * static_cast<uint64_t>(params.layoutA.stride(1)) + mStart);
                offset_vector_in = static_cast<int64_t>(nStart);
                if (splitIdx == effectiveSplit - 1ULL) {
                    n_actual = static_cast<uint32_t>(static_cast<uint64_t>(n) - nStart);
                } else {
                    n_actual = static_cast<uint32_t>(nSplit);
                }
            } else {
                offset_matrix = static_cast<int64_t>(mStart * static_cast<uint64_t>(params.layoutA.stride(0)));
            }
            GemvCoord actualBlockShape = GemvCoord{m_actual, n_actual};

            float realbeta = (splitIdx == 0ULL) ? realBetaBase : 0.0f;

            blockGemv(
                gmA[offset_matrix], params.layoutA, gmX[offset_vector_in], params.layoutX, gmY[offset_vector_out],
                params.layoutY, gmZ[offset_vector_out], actualBlockShape, params.alpha, realbeta);
        }

        AscendC::PipeBarrier<PIPE_ALL>();
    }
};

} // namespace Catlass::Gemv::Kernel

#endif // CATLASS_GEMV_KERNEL_GEMV_AIV_HPP
