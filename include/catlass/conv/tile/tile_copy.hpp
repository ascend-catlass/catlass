/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_CONV_TILE_TILE_COPY_HPP
#define CATLASS_CONV_TILE_TILE_COPY_HPP

#include <type_traits>

#include "catlass/catlass.hpp"
#include "catlass/detail/tag_to_layout.hpp"
#if (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510)
#include "catlass/conv/tile/tile_copy_tla.hpp"
#include "catlass/conv/tile/ascend950/copy_gm_to_l1.hpp"
#include "catlass/conv/tile/ascend950/copy_l0c_to_gm.hpp"
#include "catlass/conv/tile/ascend950/copy_l1_to_l0a.hpp"
#else
#include "catlass/conv/tile/copy_gm_to_l1.hpp"
#include "catlass/conv/tile/copy_l0c_to_gm.hpp"
#include "catlass/conv/tile/copy_l1_to_l0a.hpp"
#endif
#include "catlass/conv/tile/copy_l1_to_l0b.hpp"
#include "catlass/gemm/helper.hpp"
#include "catlass/gemm/tile/copy_gm_to_l1.hpp"
#include "catlass/gemm/tile/copy_l0c_to_gm.hpp"
#include "catlass/gemm/tile/copy_l1_to_bt.hpp"
#include "catlass/gemm/tile/copy_l1_to_l0b.hpp"
#include "catlass/gemm/tile/copy_l1_to_l0a.hpp"
#include "tla/tensor.hpp"

namespace Catlass::Conv::Tile {

#if (defined(CATLASS_ARCH) && CATLASS_ARCH == 2201)
template <
    /// Tag indicating architecture
    class ArchTag,
    /// ConvType for Fmap operand
    class FmapType,
    /// ConvType type for Filter operand
    class FilterType,
    /// ConvType type for Output operand
    class OutputType,
    /// ConvType type for Bias operand
    class BiasType = void,
    /// 卷积累加类型：默认void表示按输入类型自动推导；可显式指定half启用fp16累加特化
    class ElementAccumulator_ = void>
struct TileCopy {
    using ElementFmap = typename FmapType::Element;
    using ElementFilter = typename FilterType::Element;
    using ElementAccumulator = std::conditional_t<
        !std::is_void_v<ElementAccumulator_>, ElementAccumulator_,
        typename Gemm::helper::ElementAccumulatorSelector<ElementFmap, ElementFilter>::ElementAccumulator>;

    using CopyGmToL1A = Conv::Tile::CopyGmToL1<ArchTag, FmapType>;
    using CopyGmToL1B = Conv::Tile::CopyGmToL1<ArchTag, FilterType>;
    using CopyL1ToL0A = Conv::Tile::CopyL1ToL0A<ArchTag, typename Gemm::helper::L1ATypeSelector<FmapType>::L1AType>;
    using CopyL1ToL0B = Conv::Tile::CopyL1ToL0B<ArchTag, typename Gemm::helper::L1BTypeSelector<FilterType>::L1BType>;
    using CopyL0CToGm = Conv::Tile::CopyL0CToGm<ArchTag, ElementAccumulator, OutputType>;
};
#endif

#if (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510)
/// Conv3D copy policy. Conv layout transformations stay in Conv::Tile while
/// layout-independent matrix and bias transfers reuse the GEMM primitives.
template <
    class ArchTag, class FmapType, class FilterType, class OutputType, class BiasType = void,
    Conv3dL1LoadMode L1LoadMode = Conv3dL1LoadMode::Hw, bool PreserveDepthChannel = false>
struct Conv3dTileCopy {
    static_assert(
        std::is_same_v<typename FmapType::Layout, layout::NCDHW> &&
            std::is_same_v<typename FilterType::Layout, layout::NCDHWFilter> &&
            std::is_same_v<typename OutputType::Layout, layout::NCDHW>,
        "Conv3dTileCopy requires NCDHW input/output and NCDHWFilter weights.");
    static constexpr bool USE_M_MODE = L1LoadMode == Conv3dL1LoadMode::M;
    static constexpr bool PRESERVE_DEPTH_CHANNEL = PreserveDepthChannel;
    using ElementFmap = typename FmapType::Element;
    using ElementFilter = typename FilterType::Element;
    using ElementAccumulator =
        typename Gemm::helper::ElementAccumulatorSelector<ElementFmap, ElementFilter>::ElementAccumulator;

    using L1AType = Gemm::GemmType<ElementFmap, layout::NDC1HWC0, AscendC::TPosition::A1>;
    using L1BType = Gemm::GemmType<ElementFilter, layout::nZ, AscendC::TPosition::A1>;
    template <class TensorSrc, class TensorDst>
    using CopyGmToL1A = Conv::Tile::TileCopyTlaExt<ArchTag, TensorSrc, TensorDst, layout::NCDHW, layout::NDC1HWC0>;
    template <class TensorSrc, class TensorDst>
    using CopyGmToL1B = Conv::Tile::TileCopyTlaExt<ArchTag, TensorSrc, TensorDst, layout::NCDHWFilter, layout::nZ>;
    template <class TensorSrc, class TensorDst>
    using CopyL1ToL0A = Conv::Tile::TileCopyTlaExt<ArchTag, TensorSrc, TensorDst, layout::NDC1HWC0, layout::zZ>;
    using CopyL1ToL0B = Gemm::Tile::CopyL1ToL0B<ArchTag, L1BType>;
    template <class TensorSrc, class TensorDst>
    using CopyL0CToGm = Conv::Tile::TileCopyTlaExt<ArchTag, TensorSrc, TensorDst, layout::L0C, layout::NCDHW>;
    using BiasTypeSelector = Gemm::helper::L1BiasTypeSelector<BiasType, ElementAccumulator>;
    template <class TensorSrc, class TensorDst>
    using CopyGmToL1Bias =
        Conv::Tile::TileCopyTlaExt<ArchTag, TensorSrc, TensorDst, layout::VectorLayout, layout::VectorLayout>;
    using CopyL1ToBT = std::conditional_t<
        std::is_same_v<BiasType, void>, void,
        Gemm::Tile::CopyL1ToBT<ArchTag, typename BiasTypeSelector::L1BiasType, typename BiasTypeSelector::L0BiasType>>;
};
#endif

template <
    /// Tag indicating architecture
    class ArchTag, class ElementFmap_, class LayoutTagFmap_, class ElementFilter_, class LayoutTagFilter_,
    class ElementOutput_, class LayoutTagOutput_, class ElementBias = void, bool ReluEnable_ = false,
    ScaleGranularity DEQUANT_GRANULARITY_ = ScaleGranularity::NO_QUANT,
    /// 卷积累加类型：默认void表示按输入类型自动推导；可显式指定half启用fp16累加特化
    class ElementAccumulator_ = void>
struct PackedTileCopyTla {
    using ElementFmap = ElementFmap_;
    using ElementFilter = ElementFilter_;
    using ElementOutput = ElementOutput_;
    using LayoutTagFmap = LayoutTagFmap_;
    using LayoutTagFilter = LayoutTagFilter_;
    using LayoutTagOutput = LayoutTagOutput_;
    using ElementAccumulator = std::conditional_t<
        !std::is_void_v<ElementAccumulator_>, ElementAccumulator_,
        typename Gemm::helper::ElementAccumulatorSelector<ElementFmap, ElementFilter>::ElementAccumulator>;
    static constexpr bool ReluEnable = ReluEnable_;
    static constexpr ScaleGranularity DEQUANT_GRANULARITY = DEQUANT_GRANULARITY_;

    using LayoutTagL1A =
        typename Gemm::helper::L1ATypeSelector<Gemm::GemmType<ElementFmap, LayoutTagFmap>>::L1AType::Layout;
    using LayoutTagL1B =
        typename Gemm::helper::L1BTypeSelector<Gemm::GemmType<ElementFilter, LayoutTagFilter>>::L1BType::Layout;
    using LayoutTagL0A = typename Gemm::helper::L0ALayoutSelector<ArchTag>::Layout;
    using LayoutTagL0B = layout::nZ;

    using LayoutFmap = detail::TagToLayout_t<ElementFmap, LayoutTagFmap>;
    using LayoutFilter = detail::TagToLayout_t<ElementFilter, LayoutTagFilter>;
    using LayoutOutput = detail::TagToLayout_t<ElementOutput, LayoutTagOutput>;

    using LayoutL1A = detail::TagToLayout_t<ElementFmap, LayoutTagL1A>;
    using LayoutL1B = detail::TagToLayout_t<ElementFilter, LayoutTagL1B>;
    using LayoutL0A = detail::TagToLayout_t<ElementFmap, LayoutTagL0A>;
    using LayoutL0B = detail::TagToLayout_t<ElementFilter, LayoutTagL0B>;
    using LayoutL0C = typename detail::LayoutL0C;

    using TensorL0C = tla::Tensor<
        AscendC::LocalTensor<ElementAccumulator>, LayoutL0C, tla::Coord<tla::_0, tla::_0>, AscendC::TPosition::CO1>;

    using L1AAlignHelper = Gemm::helper::L1AlignHelper<ElementFmap, LayoutTagFmap>;
    using L1BAlignHelper = Gemm::helper::L1AlignHelper<ElementFilter, LayoutTagFilter>;

    using CopyGmToL1A = Conv::Tile::CopyGmToL1ATla<ElementFmap>;
    using CopyGmToL1B = Conv::Tile::CopyGmToL1BTla<ElementFilter>;
    using CopyL1ToL0A = Conv::Tile::CopyL1ToL0ATla<ElementFmap>;
    using CopyL1ToL0B = Conv::Tile::CopyL1ToL0BTla<ElementFilter>;

#if (defined(CATLASS_ARCH) && (CATLASS_ARCH == 3510 || CATLASS_ARCH == 9201 || CATLASS_ARCH == 9202))
    template <class TensorOut>
    using CopyL0CToDst = Conv::Tile::CopyL0CToGmTla<ArchTag, TensorL0C, TensorOut, DEQUANT_GRANULARITY, ReluEnable>;
#endif
#if (defined(CATLASS_ARCH) && CATLASS_ARCH == 2201)
    template <class TensorOut>
    using CopyL0CToGm = Conv::Tile::CopyL0CToGmTla<ArchTag, TensorL0C, TensorOut, DEQUANT_GRANULARITY, ReluEnable>;
#endif
};

#if (defined(CATLASS_ARCH) && (CATLASS_ARCH == 3510 || CATLASS_ARCH == 9201 || CATLASS_ARCH == 9202))
/// Tile-copy bundle of the weight-gradient pipeline.
///
/// The bundle mirrors `PackedTileCopyTla`: the four copy directions of the
/// pipeline under the names the forward blocks use, so a wgrad block reads the
/// same way as a forward block.  A is the gradient tile (dY), B the input tile
/// (X); both take the one GM->L1 staging direction the reduction has (DN: one
/// matrix per output row or depth slice, C0 lanes carried by the source pitch),
/// and the writeback is gradWeight's OIHW/OIDHW column-major burst.
///
/// The two loads differ in what the L1 tensor already says: L0A carries no
/// filter window, L0B walks it, so `Dense` picks the 1x1 form of that walk (the
/// pixel run is the K axis) over the windowed one.  Every descriptor is derived
/// here from the tensor shape/stride/coord plus the policy arguments no Tensor
/// can express: the filter geometry (stride/dilation) and the task's padding
/// list for the windowed load, the atomic flag of the writeback.
template <class ArchTag_, class ElementInput_, class ElementAccumulator_ = float>
struct WgradTileCopyTla {
    using ArchTag = ArchTag_;
    using ElementInput = ElementInput_;
    using ElementAccumulator = ElementAccumulator_;
    static constexpr uint32_t ELE_NUM_PER_C0 = Catlass::BYTE_PER_C0 / sizeof(ElementInput);

    /// dY staged into L1 from a rank-3 [matrix][d][n] source view (DN form: the n
    /// axis is contiguous).  Lands either in a nZ dY tile or in the CI1HWC0 map
    /// Load3D reads, which is a property of the destination tensor.
    using CopyGmToL1A = Conv::Tile::CopyGmToL1DnWgrad<ArchTag>;
    /// X staged into L1 through the same DN walk; only the destination differs.
    using CopyGmToL1B = Conv::Tile::CopyGmToL1DnWgrad<ArchTag>;
    /// dY tile L1 -> L0A.
    using CopyL1ToL0A = Conv::Tile::CopyL1ToL0AWgrad<ArchTag>;
    /// X tile L1 -> L0B; `Dense` picks the 1x1 walk over the windowed one.
    template <bool Dense = false>
    using CopyL1ToL0B = Conv::Tile::CopyL1ToL0BWgrad<ArchTag, Dense>;
    /// gradWeight writeback: the OIHW/OIDHW column-major burst, accumulating into
    /// gradWeight when `atomic` says this is a split-K partition after the first.
    template <class TensorOut>
    using CopyL0CToGm = Conv::Tile::CopyL0CToGmWgrad<ArchTag, typename TensorOut::Element>;
};
#endif

} // namespace Catlass::Conv::Tile

#endif // CATLASS_CONV_TILE_TILE_COPY_HPP
