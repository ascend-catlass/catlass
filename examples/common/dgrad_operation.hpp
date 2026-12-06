/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef EXAMPLES_COMMON_DGRAD_OPERATION_HPP
#define EXAMPLES_COMMON_DGRAD_OPERATION_HPP

#include <type_traits>

#include "acl/acl.h"
#include "tiling/platform/platform_ascendc.h"
#include "catlass/conv/block/block_conv3d_dgrad.hpp"
#include "catlass/conv/block/block_swizzle.hpp"
#include "catlass/conv/kernel/basic_conv3d_dgrad.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/device/device_gemm.hpp"
#include "catlass/gemm/kernel/basic_matmul_tla.hpp"
#include "dgrad_geometry.hpp"
#include "catlass/conv/device/device_conv.hpp"

namespace DgradExample {
namespace ConvBlock = Catlass::Conv::Block;
namespace ConvKernel = Catlass::Conv::Kernel;

template <int Rank, class Config>
struct Operation {
    static_assert(Rank == 2 || Rank == 3);
    using Problem = DgradExample::Problem;
    using Sizes = DgradExample::Sizes;
    using PackedPlan = DgradExample::PackedPlan;
    using Mode = DgradExample::Mode;

    static Geometry Parse(int argc, const char** argv)
    {
        return DgradExample::Parse(argc, argv, Rank);
    }
#ifdef CATLASS_DGRAD_LIBRARY_ONLY
    static Problem FromTorch(const CatlassKernel::ConvDgradParams& params)
    {
        return DgradExample::FromTorch<Rank>(params);
    }
#endif

    template <class Kernel>
    static void Launch(typename Kernel::Arguments const& args, uint32_t cores, aclrtStream stream)
    {
        using Device = Catlass::Conv::Device::DeviceConv<Kernel>;
        Device op;
        if (Device::CanImplement(args) != Catlass::Status::kSuccess ||
            op.Initialize(args, nullptr, stream) != Catlass::Status::kSuccess ||
            op.Run(stream, cores, 0) != Catlass::Status::kSuccess)
            throw std::runtime_error("Dgrad DeviceConv launch failed");
    }
    static Sizes FallbackSizes(Sizes sizes)
    {
        if constexpr (Config::StrictMode)
            throw std::invalid_argument("Forced Packed mode exceeds the selected configuration");
        return sizes;
    }
    static const char* Path(const Problem& p)
    {
        const auto sizes = Query(p);
        if constexpr (Config::MODE == Mode::Packed) {
            if (sizes.workspace)
                return "Packed";
        }
        if constexpr (Config::MODE == Mode::Pointwise) {
            if (DgradExample::FitsPointwise(p))
                return "Pointwise";
        }
        return "Gather";
    }
    template <class Element>
    struct PackedAssembly {
        using Fmap = typename Config::FmapL1;
        using Filter = typename Config::FilterL1;
        using L0 = typename Config::ConvL0;
        using Arch = Catlass::Arch::Ascend950;
        static_assert(Fmap::Ho > 0 && Fmap::Wo > 0 && Fmap::Cin1 > 0 && Filter::Cin1 > 0);
        static_assert(Filter::Cout > 0 && Filter::Cout % 16 == 0 && L0::M > 0 && L0::N > 0 && L0::K > 0);
        static_assert(L0::M % 16 == 0 && L0::N % 16 == 0 && L0::K % 16 == 0);
        static_assert(uint64_t(Fmap::Ho) * Fmap::Wo == L0::M && Filter::Cout == L0::N);
        static_assert(uint64_t(L0::M) * L0::K * sizeof(Element) * 2 <= Arch::L0A_SIZE);
        static_assert(uint64_t(L0::K) * L0::N * sizeof(Element) * 2 <= Arch::L0B_SIZE);
        static_assert(uint64_t(L0::M) * L0::N * sizeof(float) <= Arch::L0C_SIZE);
        using Copy = ConvBlock::DgradDetail::TileCopy<Catlass::Conv::Tile::PackedTileCopyTla<
            Catlass::Arch::Ascend950, Element, Catlass::layout::NC1HWC0, Element, Catlass::layout::CI1KHKWCOCI0,
            Element, Catlass::layout::NC1HWC0>>;
        using Base = ConvBlock::BlockConv2dTla<
            Catlass::Conv::ConvPingpong<Catlass::Arch::Ascend950, 2, 2, 2, 2, 1, false>, typename Config::FmapL1,
            typename Config::FilterL1, typename Config::ConvL0, Element, Element, Element, void, void, Copy>;
        using Block = ConvBlock::Conv3dDgrad::LiftBlock<Base, ConvBlock::Conv3dDgrad::PackedDgradStorage>;
        using Scheduler = ConvBlock::Conv2dIdentityBlockSwizzle<3, 0>;
        using Kernel = ConvKernel::BasicConv3dDgradPacked<Block, void, Scheduler>;
    };

    static Sizes Query(const Problem& p)
    {
        auto sizes = DgradExample::Validate(p);
        if constexpr (Config::MODE == Mode::Pointwise && Config::StrictMode) {
            if (!DgradExample::FitsPointwise(p))
                throw std::invalid_argument("Forced Pointwise mode cannot implement this shape");
        }
        if constexpr (Config::MODE == Mode::Packed) {
            PackedPlan plan;
            if (DgradExample::MakePackedPlan(p, plan)) {
                using Assembly = PackedAssembly<half>;
                if (!Assembly::Kernel::CanImplement({plan.shape, nullptr, nullptr, nullptr, nullptr}))
                    return FallbackSizes(sizes);
                if (!Assembly::Block::ResourcesFit(plan.shape))
                    return FallbackSizes(sizes);
                sizes.workspace = plan.bytes;
            }
        }
        if constexpr (Config::MODE == Mode::Packed && Config::StrictMode) {
            if (!sizes.workspace)
                throw std::invalid_argument("Forced Packed mode cannot implement this shape");
        }
        return sizes;
    }

    template <class Element, class Tile>
    static void RunGather(const Problem& p, uint8_t* dy, uint8_t* w, uint8_t* dx, uint32_t cores, aclrtStream stream)
    {
        static_assert(Tile::M == 1 || (Tile::M > 0 && Tile::M <= 256 && Tile::M % 16 == 0));
        static_assert(Tile::K > 0 && Tile::K % 16 == 0);
        using Kernel = ConvKernel::GeneralDgrad<Element, Tile::M, Tile::K, Tile::N>;
        const typename Kernel::Arguments args{dy, w, dx, p};
        Launch<Kernel>(args, cores, stream);
    }

    template <class Element>
    static void RunPointwise(const Problem& p, uint8_t* dy, uint8_t* w, uint8_t* dx, uint32_t cores, aclrtStream stream)
    {
        using namespace Catlass;
        using L1 = typename Config::GemmL1;
        using L0 = typename Config::GemmL0;
        using Policy = Gemm::MmadPingpong<Arch::Ascend950, true, false, 1, false, 2, 2, 2, 2>;
        using Copy = Gemm::Tile::PackedTileCopyTla<
            Arch::Ascend950, Element, layout::ColumnMajor, Element, layout::RowMajor, Element, layout::RowMajor, void>;
        using Block = Gemm::Block::BlockMmadTla<Policy, L1, L0, Element, Element, Element, void, Copy>;
        using Kernel = Gemm::Kernel::BasicMatmulTla<Block, void, Gemm::Block::GemmIdentityBlockSwizzle<3, 1>>;
        using Device = Gemm::Device::DeviceGemm<Kernel>;
        const uint32_t m = p.cin, k = p.cout, n = p.axis[0].input * p.axis[1].input * p.axis[2].input;
        const auto la = tla::MakeLayout<Element, layout::ColumnMajor>(m, k);
        const auto lb = tla::MakeLayout<Element, layout::RowMajor>(k, n);
        const auto lc = tla::MakeLayout<Element, layout::RowMajor>(m, n);
        for (uint64_t batch = 0; batch < p.batch; ++batch) {
            const typename Kernel::Arguments args{GemmCoord(m, n, k),     w,  la,     dy + batch * k * n * 2, lb,
                                                  dx + batch * m * n * 2, lc, nullptr};
            Device op;
            if (Device::CanImplement(args) != Status::kSuccess || op.Initialize(args, nullptr) != Status::kSuccess)
                throw std::invalid_argument("Invalid Pointwise GEMM configuration");
            if (op.Run(stream, cores, 0) != Status::kSuccess)
                throw std::runtime_error("Pointwise launch failed");
        }
    }

    template <class Element>
    static void RunPacked(
        const Problem& p, const PackedPlan& plan, uint8_t* dy, uint8_t* w, uint8_t* dx, uint8_t* workspace,
        uint32_t aic, uint32_t aiv, aclrtStream stream)
    {
        namespace Layout = ConvKernel::Layout;
        const uint32_t n = p.batch, c = p.cout, ci = p.cin;
        const auto& d = p.axis[0];
        const auto& h = p.axis[1];
        const auto& x = p.axis[2];
        if (plan.expand) {
            using Pack = ConvKernel::Conv3dDgradPackExpandedFmap<Layout::Conv3dDgradPackExpandedFmapNcdhw>;
            typename Pack::Params args{
                dy,
                workspace,
                {n, c, uint32_t(d.output), uint32_t(h.output), uint32_t(x.output), uint32_t(plan.expanded[0]),
                 uint32_t(plan.expanded[1]), uint32_t(plan.expanded[2]), uint32_t(d.stride), uint32_t(h.stride),
                 uint32_t(x.stride)}};
            Launch<Pack>(args, aiv, stream);
        } else {
            using Pack = ConvKernel::Conv3dDgradPackFmap<Layout::Conv3dDgradFmapPack>;
            typename Pack::Params args{dy, workspace, n, c, uint32_t(d.output), uint32_t(h.output), uint32_t(x.output)};
            Launch<Pack>(args, aiv, stream);
        }
        using FilterPack = ConvKernel::Conv3dDgradPackFilter<Layout::Conv3dDgradFilterPackPolicy<true>>;
        typename FilterPack::Params filter{
            w, workspace + plan.filterOffset, ci, c, uint32_t(d.kernel), uint32_t(h.kernel), uint32_t(x.kernel)};
        Launch<FilterPack>(filter, aiv, stream);
        DgradExample::Check(
            aclrtMemsetAsync(
                workspace + plan.biasOffset, plan.bytes - plan.biasOffset, 0, plan.bytes - plan.biasOffset, stream),
            "clear bias");
        using Kernel = typename PackedAssembly<Element>::Kernel;
        const bool reverse =
            std::is_same_v<Element, bfloat16_t> && p.cout % 16 == 0 && (d.stride > 1 || h.stride > 1 || x.stride > 1);
        typename Kernel::Params args{
            plan.shape, workspace, workspace + plan.filterOffset, dx, workspace + plan.biasOffset, reverse};
        Launch<Kernel>(args, aic, stream);
    }

    template <class Element>
    static void Run(const Problem& p, void* dy, void* w, void* dx, void* workspace, size_t bytes, aclrtStream stream)
    {
        const auto sizes = Query(p);
        if (!dy || !w || !dx || bytes < sizes.workspace ||
            (sizes.workspace && (!workspace || reinterpret_cast<uintptr_t>(workspace) % 512)))
            throw std::invalid_argument("Invalid dgrad buffers or workspace");
        auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
        if (!platform || !platform->GetCoreNumAic() || !platform->GetCoreNumAiv())
            throw std::runtime_error("Ascend 950 cores unavailable");
        const uint32_t aic = platform->GetCoreNumAic(), aiv = platform->GetCoreNumAiv();
        auto* a = static_cast<uint8_t*>(dy);
        auto* b = static_cast<uint8_t*>(w);
        auto* c = static_cast<uint8_t*>(dx);
        if constexpr (Config::MODE == Mode::Packed) {
            if (sizes.workspace) {
                PackedPlan plan;
                DgradExample::MakePackedPlan(p, plan);
                RunPacked<Element>(p, plan, a, b, c, static_cast<uint8_t*>(workspace), aic, aiv, stream);
                return;
            }
        }
        if constexpr (Config::MODE == Mode::Pointwise) {
            if (DgradExample::FitsPointwise(p)) {
                RunPointwise<Element>(p, a, b, c, aic, stream);
                return;
            }
        }
        // Geometry decides only address safety. The numerical tile stays a compile-time choice.
        if (DgradExample::FitsVectorGather(p))
            RunGather<Element, typename Config::GatherTile>(p, a, b, c, aic, stream);
        else
            RunGather<Element, Catlass::GemmShape<1, 16, 16>>(p, a, b, c, aic, stream);
    }
    static int Run(
        const Problem& p, bool bf16, void* dy, void* w, void* dx, void* workspace, size_t bytes, aclrtStream stream)
    {
        if (bf16)
            Run<bfloat16_t>(p, dy, w, dx, workspace, bytes, stream);
        else
            Run<half>(p, dy, w, dx, workspace, bytes, stream);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    }
};
} // namespace DgradExample
#endif
