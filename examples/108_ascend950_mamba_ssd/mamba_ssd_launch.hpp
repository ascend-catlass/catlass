/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_EXAMPLES_MAMBA_SSD_LAUNCH_HPP
#define CATLASS_EXAMPLES_MAMBA_SSD_LAUNCH_HPP

#include <stdexcept>

// 组装四个 Mmad Block 和五个向量 Block，按功能开关分派设备 kernel。
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/epilogue/block/block_epilogue.hpp"
#include "catlass/gemm/kernel/mamba_ssd.hpp"

using namespace Catlass;

// Host 与所有 Block 共用编译期 L/D/N。
#ifndef MAMBA_SSD_L
constexpr uint32_t MAMBA_SSD_L = 128;
#endif
#ifndef MAMBA_SSD_D
constexpr uint32_t MAMBA_SSD_D = 64;
#endif
#ifndef MAMBA_SSD_N
constexpr uint32_t MAMBA_SSD_N = 128;
#endif

// 组装确定类型的 Block，在调用方 stream 上异步启动一次 SSD。
template <class Element, class OutputPolicy, bool HAS_INITIAL_STATE, bool STORE_INTERMEDIATE_STATE>
void LaunchMamba2Ssd(Gemm::Kernel::Mamba2SsdParams const& params, uint32_t blockDim, aclrtStream stream)
{
    // 四个 BMM 的 Shape 按 M/N/K 排列。
    constexpr uint32_t L = MAMBA_SSD_L, D = MAMBA_SSD_D, N = MAMBA_SSD_N;
    constexpr uint32_t AIV_NUM = Gemm::MAMBA2_SSD_AIV_NUM;
    using ArchTag = Arch::Ascend950;
    using BcShape = tla::Shape<tla::Int<L>, tla::Int<L>, tla::Int<N>>;
    using StateCShape = tla::Shape<tla::Int<D>, tla::Int<L>, tla::Int<N>>;
    using WxShape = tla::Shape<tla::Int<D>, tla::Int<L>, tla::Int<L>>;
    using XbShape = tla::Shape<tla::Int<D>, tla::Int<N>, tla::Int<L>>;
    using LocalYShape = tla::Shape<tla::Int<D / AIV_NUM>, tla::Int<L>>;
    using LocalStateShape = tla::Shape<tla::Int<D / AIV_NUM>, tla::Int<N>>;
    using FloatMatrix = Gemm::GemmType<float, layout::RowMajor>;
    using InputMatrix = Gemm::GemmType<Element, layout::RowMajor>;

    // SPLIT_M 将 FP32 结果按行切给两个 AIV。
    using BcCopy = Gemm::Tile::PackedTileCopyTlaToUB<
        ArchTag, Element, layout::ColumnMajor, Element, layout::RowMajor, float, layout::RowMajor, void,
        Gemm::Tile::CopyL0CToUBMode::SPLIT_M>;
    using StateCopy = Gemm::Tile::PackedTileCopyTlaToUB<
        ArchTag, Element, layout::RowMajor, Element, layout::RowMajor, float, layout::RowMajor, void,
        Gemm::Tile::CopyL0CToUBMode::SPLIT_M>;
    using XCopy = Gemm::Tile::PackedTileCopyTlaToUB<
        ArchTag, Element, layout::RowMajor, Element, layout::ColumnMajor, float, layout::RowMajor, void,
        Gemm::Tile::CopyL0CToUBMode::SPLIT_M>;

    // 每次 BMM 覆盖一个完整 tile，L1/L0 Shape 相同。
    using BC = Gemm::Block::BlockMmadTla<
        Gemm::MmadAscend950Mamba2SsdBC<ArchTag>, BcShape, BcShape, Element, Element, float, void, BcCopy>;
    using StateC = Gemm::Block::BlockMmadTla<
        Gemm::MmadAscend950Mamba2SsdStateC<ArchTag>, StateCShape, StateCShape, Element, Element, float, void,
        StateCopy>;
    using WX = Gemm::Block::BlockMmadTla<
        Gemm::MmadAscend950Mamba2SsdWX<ArchTag>, WxShape, WxShape, Element, Element, float, void, XCopy>;
    using XB = Gemm::Block::BlockMmadTla<
        Gemm::MmadAscend950Mamba2SsdXB<ArchTag>, XbShape, XbShape, Element, Element, float, void, XCopy>;

    using Intra = Epilogue::Block::BlockEpilogue<
        Epilogue::EpilogueAscend950Mamba2SsdIntra, Element, float, tla::Shape<tla::Int<L / AIV_NUM>, tla::Int<L>>>;

    using State = Gemm::Block::BlockPrologue<
        Gemm::PrologueAscend950Mamba2SsdState, Gemm::GemmType<Element, layout::RowMajor, AscendC::TPosition::VECCALC>,
        Gemm::GemmType<Element, layout::zN, AscendC::TPosition::A1>, tla::Shape<tla::Int<N>, tla::Int<L>>, void>;

    using StateOutput = Epilogue::Block::BlockEpilogue<
        Epilogue::EpilogueAscend950Mamba2SsdStateOutput, FloatMatrix, FloatMatrix, LocalYShape>;
    using StateUpdate = Epilogue::Block::BlockEpilogue<
        Epilogue::EpilogueAscend950Mamba2SsdStateUpdate<STORE_INTERMEDIATE_STATE>, FloatMatrix, LocalStateShape>;
    using Output = Epilogue::Block::BlockEpilogue<OutputPolicy, InputMatrix, InputMatrix, LocalYShape>;

    using Kernel = Gemm::Kernel::Mamba2SsdKernel950<
        BC, StateC, WX, XB, Intra, State, StateOutput, StateUpdate, Output, HAS_INITIAL_STATE>;

    if (!Kernel::CanImplement(params)) {
        throw std::invalid_argument("SSD requires positive batch/EH/G/NC and EH divisible by G");
    }
    Gemm::Kernel::Mamba2Ssd<Kernel><<<blockDim, nullptr, stream>>>(params);
}

// 按初态和中间状态开关选择编译期实例。
template <class Element, class OutputPolicy>
void DispatchMamba2SsdState(
    Gemm::Kernel::Mamba2SsdParams const& params, bool hasInitial, bool store, uint32_t blockDim, aclrtStream stream)
{
    if (hasInitial) {
        if (store) {
            LaunchMamba2Ssd<Element, OutputPolicy, true, true>(params, blockDim, stream);
        } else {
            LaunchMamba2Ssd<Element, OutputPolicy, true, false>(params, blockDim, stream);
        }
    } else {
        if (store) {
            LaunchMamba2Ssd<Element, OutputPolicy, false, true>(params, blockDim, stream);
        } else {
            LaunchMamba2Ssd<Element, OutputPolicy, false, false>(params, blockDim, stream);
        }
    }
}

// 按 D 广播方式和 Z 开关选择输出策略。
template <class Element>
void DispatchMamba2Ssd(
    Gemm::Kernel::Mamba2SsdParams const& params, bool hasD, bool dHasHdim, bool hasZ, bool hasInitial, bool store,
    uint32_t blockDim, aclrtStream stream)
{
    if (!hasD) {
        if (hasZ) {
            DispatchMamba2SsdState<Element, Epilogue::EpilogueAscend950Mamba2SsdOutput<false, false, true>>(
                params, hasInitial, store, blockDim, stream);
        } else {
            DispatchMamba2SsdState<Element, Epilogue::EpilogueAscend950Mamba2SsdOutput<>>(
                params, hasInitial, store, blockDim, stream);
        }
    } else if (dHasHdim) {
        if (hasZ) {
            DispatchMamba2SsdState<Element, Epilogue::EpilogueAscend950Mamba2SsdOutput<true, true, true>>(
                params, hasInitial, store, blockDim, stream);
        } else {
            DispatchMamba2SsdState<Element, Epilogue::EpilogueAscend950Mamba2SsdOutput<true, true, false>>(
                params, hasInitial, store, blockDim, stream);
        }
    } else {
        if (hasZ) {
            DispatchMamba2SsdState<Element, Epilogue::EpilogueAscend950Mamba2SsdOutput<true, false, true>>(
                params, hasInitial, store, blockDim, stream);
        } else {
            DispatchMamba2SsdState<Element, Epilogue::EpilogueAscend950Mamba2SsdOutput<true, false, false>>(
                params, hasInitial, store, blockDim, stream);
        }
    }
}
#endif
