/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_CONV_BLOCK_CONV3D_DGRAD_HPP
#define CATLASS_CONV_BLOCK_CONV3D_DGRAD_HPP

#if defined(CATLASS_ARCH) && CATLASS_ARCH == 3510

#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <type_traits>

#include "catlass/conv_coord.hpp"
#include "catlass/conv/tile/tile_copy.hpp"
#include "catlass/epilogue/tile/copy_gm_to_ub.hpp"
#include "catlass/epilogue/tile/copy_ub_to_gm.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/conv/block/block_conv.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/conv/dispatch_policy.hpp"
#include "catlass/gemm/helper.hpp"
#include "catlass/conv/tile/ascend950/copy_l1_to_l0b.hpp"
#include "catlass/conv/block/block_swizzle.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/conv/tile/ascend950/copy_l0c_to_dst.hpp"
#include "catlass/conv/tile/ascend950/copy_l0c_to_gm.hpp"
#include "catlass/conv/tile/ascend950/copy_l1_to_l0a.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "catlass/epilogue/tile/tile_elemwise_mul.hpp"
#include "catlass/epilogue/tile/tile_cast.hpp"
#include "catlass/epilogue/tile/tile_elemwise_add.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/ascend950/copy_l0c_to_dst.hpp"
#include "catlass/epilogue/tile/copy_ub_to_l1_tla.hpp"
#include "catlass/gemm/tile/ascend950/copy_l0c_to_ub.hpp"

// Rank-independent transport, resource checks and tap ranges shared by 2D/3D.
namespace Catlass::Conv::Block::DgradDetail {

// Shared Block assembly; all physical transfers remain delegated to Tile.
template <class Base, class PhysicalOutputLayout = layout::NCDHW>
struct TileCopy : Base {
    using Element = typename Base::ElementFmap;
    using CopyGmToL1ADirect =
        Catlass::Conv::Tile::CopyGmToL1View<Element, Catlass::Conv::Tile::GmToL1ViewKind::CompactSpatialTla>;
    using CopyGmToL1AExpand =
        Catlass::Conv::Tile::CopyGmToL1View<Element, Catlass::Conv::Tile::GmToL1ViewKind::ExpandedSpatialTla, 0, 0>;
    using CopyGmToL1BRectangle =
        Catlass::Conv::Tile::CopyGmToL1View<Element, Catlass::Conv::Tile::GmToL1ViewKind::FilterTla, false, true>;
    using CopyGmToL1BRect =
        Catlass::Conv::Tile::CopyGmToL1View<Element, Catlass::Conv::Tile::GmToL1ViewKind::FilterTla>;
    using CopyGmToL1BTranspose =
        Catlass::Conv::Tile::CopyGmToL1View<Element, Catlass::Conv::Tile::GmToL1ViewKind::FilterTla, true>;
    using CopyL1ToL0AFlat = Catlass::Conv::Tile::CopyL1ToL0AView<Element>;
    using CopyL1ToL0BFlat = Catlass::Conv::Tile::CopyL1ToL0BView<Element>;
    using CopyL1ToL0BReverse = Catlass::Conv::Tile::CopyL1ToL0BView<Element, true, true>;
    using CopyL1ToL0BReversePacked = Catlass::Conv::Tile::CopyL1ToL0BView<Element, true, false>;
    template <class Out>
    using CopyL0CToDst = std::conditional_t<
        std::is_same_v<PhysicalOutputLayout, layout::NCDHW>,
        Catlass::Conv::Tile::CopyL0CToGmView<typename Base::ElementAccumulator, typename Out::Element>,
        typename Base::template CopyL0CToDst<Out>>;
};

} // namespace Catlass::Conv::Block::DgradDetail

namespace Catlass::Conv::Block {
template <class Element>
struct C0TensorCopy {
    static_assert(sizeof(Element) == 2, "C0 tensor conversion requires a 16-bit element");
    static constexpr uint32_t kC0 = 16;
    template <uint8_t Rank>
    CATLASS_DEVICE static void Axis(
        AscendC::NdDmaParams<Element, Rank>& p, uint8_t axis, uint32_t count, uint64_t srcStride, uint32_t dstStride,
        uint32_t right = 0)
    {
        Epilogue::Tile::CopyGm2UbNd<Arch::Ascend950, Element, Rank>::Axis(p, axis, count, srcStride, dstStride, right);
    }
    CATLASS_DEVICE static void Store(
        AscendC::GlobalTensor<Element> const& dst, AscendC::LocalTensor<Element> const& src, uint32_t elements)
    {
        using Copy = Epilogue::Tile::CopyUb2Gm<Arch::Ascend950, Gemm::GemmType<Element, layout::VectorLayout>>;
        Copy{}(dst, src, layout::VectorLayout(elements), layout::VectorLayout(elements));
    }
};

} // namespace Catlass::Conv::Block
namespace Catlass::Conv::Block {

/// Wide geometry for the functional fallback, independent of Load3D descriptor limits.
namespace detail {

// Host-only arithmetic: reject oversized storage before a product can wrap.
inline bool RuntimeTileProduct(uint64_t limit, std::initializer_list<uint64_t> factors, uint64_t& result)
{
    result = 1;
    for (const uint64_t factor : factors) {
        if (factor == 0 || result > limit / factor) {
            return false;
        }
        result *= factor;
    }
    return true;
}

inline bool RuntimeTileExtent(uint32_t tile, uint32_t stride, uint32_t kernel, uint32_t dilation, uint64_t& extent)
{
    constexpr uint64_t limit = std::numeric_limits<uint32_t>::max();
    const uint64_t step = static_cast<uint64_t>(tile - 1) * stride;
    const uint64_t taps = static_cast<uint64_t>(kernel - 1) * dilation;
    if (step >= limit || taps >= limit - step) {
        return false;
    }
    extent = step + taps + 1;
    return true;
}

// Validate the compiled Flat-K tile against descriptor and physical buffer limits.
template <class BlockTraits, class FilterParams>
inline bool CanImplementStaticKSplit(const FilterParams& filter)
{
    using ArchTag = typename BlockTraits::ArchTag;
    constexpr uint32_t c0A = BlockTraits::kC0A;
    constexpr uint32_t c0B = BlockTraits::kC0B;
    static_assert(c0A != 0 && c0A == c0B, "matching nonzero C0 required");

    if (filter.kh() == 0 || filter.kw() == 0 || filter.strideH() == 0 || filter.strideW() == 0 ||
        filter.dilationH() == 0 || filter.dilationW() == 0 || BlockTraits::FmapL1TileShape::Ho == 0 ||
        BlockTraits::FmapL1TileShape::Wo == 0 || BlockTraits::FmapL1TileShape::Cin1 == 0 ||
        BlockTraits::FilterL1TileShape::Cout == 0 || BlockTraits::kBaseM == 0 || BlockTraits::kBaseN == 0 ||
        BlockTraits::kBaseK == 0 || BlockTraits::kBaseK > 512 || BlockTraits::kBaseK % c0A != 0 ||
        BlockTraits::FilterL1TileShape::Cout % c0B != 0 ||
        static_cast<uint64_t>(BlockTraits::FmapL1TileShape::Ho) * BlockTraits::FmapL1TileShape::Wo >
            BlockTraits::kBaseM ||
        BlockTraits::FilterL1TileShape::Cout > BlockTraits::kBaseN) {
        return false;
    }
    uint64_t hiBlock, wiBlock;
    if (!RuntimeTileExtent(
            BlockTraits::FmapL1TileShape::Ho, filter.strideH(), filter.kh(), filter.dilationH(), hiBlock) ||
        !RuntimeTileExtent(
            BlockTraits::FmapL1TileShape::Wo, filter.strideW(), filter.kw(), filter.dilationW(), wiBlock)) {
        return false;
    }
    constexpr uint64_t bytesPerC0 = c0A * sizeof(typename BlockTraits::ElementFmap);
    const uint64_t coutRound = ((static_cast<uint64_t>(BlockTraits::FilterL1TileShape::Cout) + c0B - 1) / c0B) * c0B;
    constexpr uint32_t l1BSlots = BlockTraits::L1B_STAGES;
    uint64_t aStage, bStage, aAll, bAll, l0A, l0B, l0C;
    if (!RuntimeTileProduct(
            ArchTag::L1_SIZE, {BlockTraits::FmapL1TileShape::Cin1, hiBlock, wiBlock, bytesPerC0}, aStage) ||
        !RuntimeTileProduct(
            ArchTag::L1_SIZE, {BlockTraits::FmapL1TileShape::Cin1, filter.kh(), filter.kw(), coutRound, bytesPerC0},
            bStage) ||
        !RuntimeTileProduct(ArchTag::L1_SIZE, {aStage, BlockTraits::L1A_STAGES}, aAll) ||
        !RuntimeTileProduct(ArchTag::L1_SIZE, {bStage, l1BSlots}, bAll) || aAll > ArchTag::L1_SIZE - bAll ||
        !RuntimeTileProduct(
            ArchTag::L0A_SIZE,
            {BlockTraits::kBaseM, BlockTraits::kBaseK, sizeof(typename BlockTraits::ElementFmap),
             BlockTraits::L0A_STAGES},
            l0A) ||
        !RuntimeTileProduct(
            ArchTag::L0B_SIZE,
            {BlockTraits::kBaseN, BlockTraits::kBaseK, sizeof(typename BlockTraits::ElementFilter),
             BlockTraits::L0B_STAGES},
            l0B) ||
        !RuntimeTileProduct(
            ArchTag::L0C_SIZE,
            {BlockTraits::kBaseM, BlockTraits::kBaseN, sizeof(typename BlockTraits::ElementAccumulator)}, l0C)) {
        return false;
    }
    return true;
}

} // namespace detail

} // namespace Catlass::Conv::Block
namespace Catlass::Conv::Block {
template <class Element, class Copy, uint32_t Stages = 2>
struct BlockC0TensorTransform {
    AscendC::GlobalTensor<Element> src, dst;
    AscendC::TPipe pipe;
    AscendC::TQueBind<AscendC::TPosition::VECIN, AscendC::TPosition::VECOUT, 1> queue;
    CATLASS_DEVICE BlockC0TensorTransform(GM_ADDR source, GM_ADDR destination, uint32_t bytes)
    {
        src.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(source));
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(destination));
        pipe.InitBuffer(queue, Stages, bytes);
        if constexpr (g_coreType == AscendC::AIV)
            AscendC::NdDmaDci();
    }
    template <bool Filter, class WorkItem>
    CATLASS_DEVICE void Pack(WorkItem const& w)
    {
        auto local = queue.template AllocTensor<Element>();
        Copy{}.template Load<Filter>(local, src, w);
        queue.EnQue(local);
        local = queue.template DeQue<Element>();
        Copy{}.template Store<Filter>(dst, local, w);
        queue.FreeTensor(local);
    }
};

} // namespace Catlass::Conv::Block
namespace Catlass::Conv::Block::DgradShared::detail {
template <class Copy, class Output, class Accumulator>
CATLASS_DEVICE void WriteOutput(Copy& copy, const Output& output, const Accumulator& accumulator, int32_t eventId)
{
    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(eventId);
    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(eventId);
    copy(output, accumulator);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(eventId);
}
} // namespace Catlass::Conv::Block::DgradShared::detail
namespace Catlass::Conv::Block::DgradShared {
struct GatherTapRange {
    uint64_t first{}, end{}, step{1};
};
CATLASS_DEVICE uint64_t GatherMultiplyMod(uint64_t a, uint64_t b, uint64_t modulus)
{
    if (modulus <= UINT32_MAX) {
        return uint64_t(uint32_t(a)) * uint32_t(b) % modulus;
    }
    uint64_t result = 0;
    while (b != 0) {
        if (b & 1) {
            result = (result + a) % modulus;
        }
        a = (a + a) % modulus;
        b >>= 1;
    }
    return result;
}
CATLASS_DEVICE GatherTapRange GatherAxisTaps(
    uint64_t sum, uint64_t output, uint64_t kernel, uint64_t stride, uint64_t dilation, uint64_t gcd, uint64_t step,
    uint64_t inverse)
{
    if (sum % gcd != 0) {
        return {};
    }
    const uint64_t upper = sum / dilation < kernel - 1 ? sum / dilation : kernel - 1;
    uint64_t lower = 0;
    if (output - 1 <= sum / stride) {
        const uint64_t difference = sum - (output - 1) * stride;
        lower = difference / dilation + (difference % dilation != 0);
    }
    const uint64_t residue = GatherMultiplyMod(sum / gcd % step, inverse, step);
    const uint64_t first = lower + (residue + step - lower % step) % step;
    return first <= upper ? GatherTapRange{first, upper + 1, step} : GatherTapRange{};
}

/// A fixed spatial tile owns the full FP32 reduction; numerical resources are static.

} // namespace Catlass::Conv::Block::DgradShared

namespace Catlass::Conv::Block::DgradPlaneTransport {

template <class Element>
CATLASS_DEVICE void InitializeNdDma2D(
    AscendC::NdDmaParams<Element, 2>& params, uint64_t rowStride, uint64_t columnStride,
    uint64_t destinationColumnStride, uint32_t rows, uint32_t columns, uint32_t rightPadRows)
{
    params.constantValue = static_cast<Element>(0.0f);
    Block::C0TensorCopy<Element>::Axis(params, 0, rows, rowStride, 1, rightPadRows);
    Block::C0TensorCopy<Element>::Axis(params, 1, columns, columnStride, destinationColumnStride);
}

// Kernel assigns each transfer to a task; Block owns its queued execution.
// Tile applies only this address and extent descriptor.
struct CopyTask {
    uint64_t source, target, sourceRowStride, sourceColumnStride;
    uint32_t rows, columns, paddedRows, outputBytes;
    uint32_t copies = 1;
    uint64_t sourceCopyStride = 0, targetCopyStride = 0;
    uint32_t rightPadColumns = 0;
    uint32_t destinationColumnStride = 0, destinationBegin = 0;
    uint32_t planes = 1, destinationPlaneStride = 0;
    uint64_t sourcePlaneStride = 0;
};

template <class Element, bool Expanded = false, uint32_t Rank = 2>
struct CopyTaskTile {
    template <bool Filter, class Source>
    CATLASS_DEVICE void Load(
        AscendC::LocalTensor<Element> const& local, Source const& source, CopyTask const& task) const
    {
        if constexpr (Rank == 1) {
            AscendC::NdDmaParams<Element, 1> params;
            params.constantValue = Element(0);
            Block::C0TensorCopy<Element>::Axis(params, 0, task.rows, task.sourceRowStride, 1);
            Epilogue::Tile::CopyGm2UbNd<Arch::Ascend950, Element, 1>{}(local, source[task.source], params);
            return;
        }
        AscendC::NdDmaParams<Element, 2> params;
        if constexpr (Expanded) {
            InitializeNdDma2D(params, 0, 0, task.outputBytes / 32, task.outputBytes / 32, 1, 0);
            params.loopInfo.loopLpSize[1] = 16;
            Epilogue::Tile::CopyGm2UbNd<Arch::Ascend950, Element, 2>{}(local, source[0], params);
            AscendC::PipeBarrier<PIPE_MTE2>();
            if (task.rows == 0)
                return;
            if (task.planes > 1) {
                AscendC::NdDmaParams<Element, 3> batch;
                batch.constantValue = Element(0);
                Block::C0TensorCopy<Element>::Axis(
                    batch, 0, task.rows, task.sourceRowStride, 1, task.paddedRows - task.rows);
                Block::C0TensorCopy<Element>::Axis(
                    batch, 1, task.columns, task.sourceColumnStride, task.destinationColumnStride);
                Block::C0TensorCopy<Element>::Axis(
                    batch, 2, task.planes, task.sourcePlaneStride, task.destinationPlaneStride);
                Epilogue::Tile::CopyGm2UbNd<Arch::Ascend950, Element, 3>{}(
                    local[task.destinationBegin], source[task.source], batch);
                return;
            }
        }
        InitializeNdDma2D(
            params, task.sourceRowStride, task.sourceColumnStride,
            Expanded ? task.destinationColumnStride : task.paddedRows, task.rows, task.columns,
            task.paddedRows - task.rows);
        params.loopInfo.loopRpSize[1] = task.rightPadColumns;
        Epilogue::Tile::CopyGm2UbNd<Arch::Ascend950, Element, 2>{}(
            local[Expanded ? task.destinationBegin : 0], source[task.source], params);
    }
    template <bool Filter, class Destination>
    CATLASS_DEVICE void Store(
        Destination const& destination, AscendC::LocalTensor<Element> const& local, CopyTask const& task) const
    {
        Block::C0TensorCopy<Element>::Store(destination[task.target], local, task.outputBytes / sizeof(Element));
    }
};

} // namespace Catlass::Conv::Block::DgradPlaneTransport

namespace Catlass::Conv::Block {
// Only 3D address adaptation belongs here; 106's producer owns raw-channel padding.

template <class Element>
struct DgradLiftFilterCopy : Tile::CopyGmToL1View<Element> {
    using Tile::CopyGmToL1View<Element>::Clear;
    template <class Src>
    CATLASS_DEVICE void Raw(
        AscendC::LocalTensor<Element> const& dst, Src const& src, uint32_t coBegin, uint32_t coCount, uint32_t ciBegin,
        uint32_t ciCount, uint32_t channels, uint32_t cin, uint32_t volume, uint32_t area, uint32_t sourceDepth,
        uint32_t stageElements) const
    {
        constexpr uint32_t c0 = BYTE_PER_C0 / sizeof(Element);
        coCount = channels - coBegin < coCount ? channels - coBegin : coCount;
        const uint32_t rounded = RoundUp(coCount, c0);
        const uint64_t offset = (uint64_t(coBegin) * cin + ciBegin) * volume + uint64_t(sourceDepth) * area;
        Tile::CopyGmToL1View<Element>{}(
            dst, src.data()[offset],
            {coCount, ciCount, area, uint64_t(cin) * volume, volume, c0, area * rounded, rounded,
             coCount != rounded ? stageElements : 0});
    }
    template <class Src>
    CATLASS_DEVICE void Compact(
        AscendC::LocalTensor<Element> const& dst, Src const& src, uint32_t plane, uint32_t ciBegin, uint32_t ciCount,
        uint32_t stageElements) const
    {
        // Retained C04 storage is nZ(48,64) per depth. Expand each existing
        // three-channel row into the common C16 panel, without reading its padding.
        constexpr uint32_t area = 9, sourceN = 64, sourceRows = 48, c0 = 16;
        Clear(dst, stageElements);
        const typename Tile::CopyGmToL1View<Element>::Rectangle copy{1, ciCount, 1, 0, 16, 16, area * c0, c0, 0};
        for (uint32_t tap = 0; tap < area; ++tap) {
            for (uint32_t co = 0; co < 3; ++co) {
                const uint32_t row = (area - 1 - tap) * 4 + co;
                const uint64_t source = uint64_t(plane) * sourceRows * sourceN + uint64_t(row / 16) * sourceN * 16 +
                                        ciBegin * 16 + row % 16;
                const uint32_t target = (tap * c0 + co) * c0;
                Tile::CopyGmToL1View<Element>{}(dst[target], src.data()[source], copy);
            }
        }
    }
};
} // namespace Catlass::Conv::Block

namespace Catlass::Conv::Block::Conv3dDgrad {
template <class Tensor, class ChannelCoord, class ChannelShape, class Height, class Width, class ChannelBlock>
CATLASS_DEVICE auto MakeConv3dDgradFmapSlice(
    Tensor const& tensor, ChannelCoord firstChannel, ChannelShape channels, Height height, Width width, ChannelBlock c0)
{
    return GetTile(
        tensor, tla::MakeCoord(0, firstChannel, 0, 0, 0),
        tla::MakeShape(static_cast<uint32_t>(1), channels, height, width, c0));
}

} // namespace Catlass::Conv::Block::Conv3dDgrad

namespace Catlass::Conv::Block::Conv3dDgrad {

template <class Element, uint32_t Bytes, bool Expanded = false, uint32_t Rank = 2>
struct TransformCopyBlock
    : BlockC0TensorTransform<Element, Block::DgradPlaneTransport::CopyTaskTile<Element, Expanded, Rank>, 1> {
    using Base = BlockC0TensorTransform<Element, Block::DgradPlaneTransport::CopyTaskTile<Element, Expanded, Rank>, 1>;
    static_assert(Bytes <= Arch::Ascend950::UB_SIZE);
    CATLASS_DEVICE TransformCopyBlock(GM_ADDR source, GM_ADDR destination, uint32_t bytes = Bytes)
        : Base(source, destination, bytes)
    {}
    CATLASS_DEVICE void operator()(Block::DgradPlaneTransport::CopyTask task)
    {
        for (uint32_t copy = 0; copy < task.copies; ++copy) {
            Base::template Pack<false>(task);
            task.source += task.sourceCopyStride;
            task.target += task.targetCopyStride;
        }
    }
};
// The shared Block owns the complete reduction and retains L0C
// across depth calls. Raw input and direct-filter storage are typed policies;
// the same execution body handles their events, tails and final writeback.
template <class BaseBlock_, bool RawNcdhwA = false, bool DirectFilter = false>
class KSplitBlockConv3dTla : public BaseBlock_ {
public:
    using Base = BaseBlock_;
    using ArchTag = typename Base::ArchTag;
    using FmapL1TileShape = typename Base::FmapL1TileShape;
    using FilterL1TileShape = typename Base::FilterL1TileShape;
    using L0TileShape = typename Base::L0TileShape;
    using TileCopy = typename Base::TileCopy;
    using ElementFmap = typename Base::ElementFmap;
    using ElementFilter = typename Base::ElementFilter;
    using ElementOutput = typename Base::ElementOutput;
    using ElementAccumulator = typename Base::ElementAccumulator;
    using LayoutTagL0A = typename Base::LayoutTagL0A;
    using LayoutTagL0B = typename Base::LayoutTagL0B;

    static constexpr uint32_t kC0A = Catlass::BYTE_PER_C0 / sizeof(ElementFmap);
    static constexpr uint32_t kC0B = Catlass::BYTE_PER_C0 / sizeof(ElementFilter);
    static constexpr uint32_t kBaseM = L0TileShape::M;
    static constexpr uint32_t kBaseN = L0TileShape::N;
    static constexpr uint32_t kBaseK = L0TileShape::K;

    using Base::Base;
    static constexpr uint32_t kL1BStages = Base::L1B_STAGES;
    static_assert(DirectFilter || (kC0A == kC0B && FmapL1TileShape::Cin1 == FilterL1TileShape::Cin1));
    static_assert(DirectFilter || (FmapL1TileShape::Ho * FmapL1TileShape::Wo <= kBaseM));
    static_assert(DirectFilter || FilterL1TileShape::Cout <= kBaseN);
    static_assert(DirectFilter || (kBaseK % kC0A == 0 && Base::L0A_STAGES == 2 && Base::L0B_STAGES == 2));
    static_assert(
        DirectFilter || uint64_t(kBaseM) * kBaseK * sizeof(ElementFmap) * Base::L0A_STAGES <= ArchTag::L0A_SIZE);
    static_assert(
        DirectFilter || uint64_t(kBaseN) * kBaseK * sizeof(ElementFilter) * Base::L0B_STAGES <= ArchTag::L0B_SIZE);
    static_assert(DirectFilter || uint64_t(kBaseM) * kBaseN * sizeof(ElementAccumulator) <= ArchTag::L0C_SIZE);
    static bool CanImplement(const Catlass::Conv2dFilterParams& filter)
    {
        return Catlass::Conv::Block::detail::CanImplementStaticKSplit<KSplitBlockConv3dTla>(filter);
    }

    CATLASS_DEVICE void SetReverseReduction(bool enabled)
    {
        reverseReduction_ = enabled;
    }
    // A lifted forward-correlation call carries only its 3D source views.
    CATLASS_DEVICE void SetLiftViews(
        uint32_t channels, uint32_t depth, uint32_t plane, uint32_t filterPlane, uint32_t filterDepth, uint32_t cin,
        bool empty, bool compact, bool reverse)
    {
        lift_ = {true, empty, compact, reverse, channels, depth, plane, filterPlane, filterDepth, cin};
    }
    CATLASS_DEVICE void SetLiftBias(AscendC::LocalTensor<float> const& bias)
    {
        liftBias_ = bias;
    }

private:
    struct LiftViews {
        bool enabled{false}, empty{false}, compact{false}, reverse{false};
        uint32_t channels{}, depth{}, plane{}, filterPlane{}, filterDepth{}, cin{};
    } lift_;
    AscendC::LocalTensor<float> liftBias_;
    template <class Destination, class Source>
    CATLASS_DEVICE void CopyLiftFmap(
        Destination const& dst, Source const& src, uint32_t channelBegin, uint32_t channelCount)
    {
        if (lift_.empty) {
            Catlass::Conv::Block::DgradLiftFilterCopy<ElementFmap>::Clear(
                dst.data(),
                FmapL1TileShape::Cin1 * uint32_t(tla::get<2>(dst.shape())) * uint32_t(tla::get<3>(dst.shape())) * kC0A);
        } else if constexpr (RawNcdhwA) {
            Catlass::Conv::Tile::CopyGmToL1View<
                ElementFmap, Catlass::Conv::Tile::GmToL1ViewKind::CompactSpatialTla, 1>{}(
                dst, src, channelBegin, channelCount, lift_.channels, lift_.depth, lift_.plane);
        } else {
            const auto part = Catlass::Conv::Block::Conv3dDgrad::MakeConv3dDgradFmapSlice(
                src, channelBegin / kC0A, channelCount / kC0A, tla::get<2>(src.shape()), tla::get<3>(src.shape()),
                kC0A);
            this->copyGmToL1A(dst, part);
        }
    }

private:
    bool reverseReduction_ = false;
    struct FilterTileKey {
        const __gm__ typename AscendC::GlobalTensor<ElementFilter>::PrimType* address;
        uint32_t channel, output;
    };
    FilterTileKey lastFilter_[Base::L1B_STAGES]{};
    template <class Tensor>
    CATLASS_DEVICE bool ShouldLoadFilter(const Tensor& tile, uint32_t slot)
    {
        const FilterTileKey key{
            tile.data().GetPhyAddr(), uint32_t(tla::get<0>(tile.coord())), uint32_t(tla::get<3>(tile.coord()))};
        auto& previous = lastFilter_[slot];
        if (previous.address == key.address && previous.channel == key.channel && previous.output == key.output) {
            return false;
        }
        previous = key;
        return true;
    }

    CATLASS_DEVICE static uint32_t GroupChannels(uint32_t cin1, uint32_t group)
    {
        const uint32_t left = cin1 - group * FmapL1TileShape::Cin1;
        return left < FmapL1TileShape::Cin1 ? left : FmapL1TileShape::Cin1;
    }

    template <class TensorA, class TensorFmap>
    CATLASS_DEVICE void LoadGroupA(
        TensorA const& a, TensorFmap const& tensorFmap, uint32_t group, uint32_t channels, uint32_t aSlot, uint32_t hi,
        uint32_t wi, uint32_t cin1Lo, uint32_t dyGod, uint32_t dyPlane)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(this->l1AEventList[aSlot]);
        if (lift_.enabled) {
            CopyLiftFmap(a, tensorFmap, group * FmapL1TileShape::Cin1 * kC0A, channels * kC0A);
        } else if constexpr (DirectFilter) {
            Catlass::Conv::Tile::CopyGmToL1View<ElementFmap, Catlass::Conv::Tile::GmToL1ViewKind::SpatialTla, true>{}(
                a, tensorFmap, group * FmapL1TileShape::Cin1 * kC0A, channels * kC0A, dyGod, dyPlane);
        } else {
            CopyPackedAl1(a, tensorFmap, group, channels, hi, wi, dyGod, dyPlane, group == cin1Lo);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(this->l1AEventList[aSlot]);
    }

    template <class LayoutA, class LayoutB, class TensorFmap, class TensorFilter>
    CATLASS_DEVICE void LoadGroup(
        LayoutA const& layoutA, LayoutB const& layoutB, TensorFmap const& tensorFmap, TensorFilter const& tensorFilter,
        Catlass::Conv2dCoord const& actualShape, uint32_t group, uint32_t aSlot, uint32_t bSlot, uint32_t cin1Lo,
        uint32_t dyGod, uint32_t dyPlane)
    {
        const uint32_t channels = GroupChannels(actualShape.cin1(), group);
        const uint32_t n = actualShape.cout();
        const uint32_t area = this->filterParams.kh() * this->filterParams.kw();
        auto a = tla::MakeTensor(this->l1ATensorList[aSlot], layoutA, Catlass::Arch::PositionL1{});
        auto b = tla::MakeTensor(this->l1BTensorList[bSlot], layoutB, Catlass::Arch::PositionL1{});
        LoadGroupA(a, tensorFmap, group, channels, aSlot, actualShape.h(), actualShape.w(), cin1Lo, dyGod, dyPlane);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(this->l1BEventList[bSlot]);
        if (lift_.enabled && lift_.compact) {
            Catlass::Conv::Block::DgradLiftFilterCopy<ElementFilter>{}.Compact(
                this->l1BTensorList[bSlot], tensorFilter, lift_.filterPlane,
                uint32_t(tla::get<3>(tensorFilter.coord())), n,
                FilterL1TileShape::Cin1 * area * RoundUp(FilterL1TileShape::Cout, kC0B) * kC0B);
        } else if constexpr (DirectFilter) {
            CopyDirectBl1(tensorFilter, bSlot, group * FmapL1TileShape::Cin1 * kC0B, channels * kC0B, n);
        } else {
            const uint32_t start = lift_.enabled || RawNcdhwA || group != cin1Lo ? group * FilterL1TileShape::Cin1 : 0u;
            const auto filter = GetTile(
                tensorFilter, tla::MakeCoord(start, 0, 0, 0, 0),
                tla::MakeShape(
                    channels, uint32_t(this->filterParams.kh()), uint32_t(this->filterParams.kw()), n, kC0B));
            if (ShouldLoadFilter(filter, bSlot))
                this->copyGmToL1B(b, filter);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(this->l1BEventList[bSlot]);
    }

public:
    template <class TensorDst, class TensorFmap>
    CATLASS_DEVICE void CopyPackedAl1(
        TensorDst const& destination, TensorFmap const& tensorFmap, uint32_t cin1Tile, uint32_t cin1Actual,
        uint32_t hiActual, uint32_t wiActual, uint32_t dyGod, uint32_t dyPlane, bool first)
    {
        auto fmapSlice = Catlass::Conv::Block::Conv3dDgrad::MakeConv3dDgradFmapSlice(
            tensorFmap, first ? 0u : cin1Tile * FmapL1TileShape::Cin1, cin1Actual, hiActual, wiActual, kC0A);
        if constexpr (RawNcdhwA) {
            Catlass::Conv::Tile::CopyGmToL1View<ElementFmap, Catlass::Conv::Tile::GmToL1ViewKind::SpatialTla, true>
                planeCopy;
            planeCopy(
                destination, tensorFmap, cin1Tile * FmapL1TileShape::Cin1 * kC0A, cin1Actual * kC0A, dyGod, dyPlane);
        } else {
            this->copyGmToL1A(destination, fmapSlice);
        }
    }

    // Packed and raw filter paths retain the same direct-copy descriptor.
    template <class TensorFilter>
    CATLASS_DEVICE void CopyDirectBl1(
        TensorFilter const& tensorFilter, uint32_t slot, uint32_t channelBegin, uint32_t channelActual,
        uint32_t coutActual)
    {
        if (lift_.enabled) {
            Catlass::Conv::Block::DgradLiftFilterCopy<ElementFilter>{}.Raw(
                this->l1BTensorList[slot], tensorFilter, channelBegin, channelActual,
                uint32_t(tla::get<3>(tensorFilter.coord())), coutActual, lift_.channels, lift_.cin,
                lift_.filterDepth * this->filterParams.kh() * this->filterParams.kw(),
                this->filterParams.kh() * this->filterParams.kw(), lift_.filterDepth - 1 - lift_.filterPlane,
                FilterL1TileShape::Cin1 * this->filterParams.kh() * this->filterParams.kw() *
                    RoundUp(FilterL1TileShape::Cout, kC0B) * kC0B);
            return;
        }
        Catlass::Conv::Tile::CopyGmToL1View<ElementFilter, Catlass::Conv::Tile::GmToL1ViewKind::FilterTla, false, true>
            ddvBCopy;
        const uint32_t filterArea = this->filterParams.kh() * this->filterParams.kw();
        const uint32_t filterCoutRound = ((FilterL1TileShape::Cout + kC0B - 1) / kC0B) * kC0B;
        ddvBCopy(
            this->l1BTensorList[slot], tensorFilter, channelBegin, channelActual,
            static_cast<uint32_t>(tla::get<3>(tensorFilter.coord())), coutActual,
            static_cast<uint32_t>(tla::get<2>(tensorFilter.stride()) / kC0B), filterArea,
            FilterL1TileShape::Cin1 * filterArea * filterCoutRound * kC0B);
    }

    // One full-K loop owns L0C across depth calls, as in example 108.
    // Operand producers carry the packed/direct distinction; scheduling,
    // matrix loads and output ownership no longer have separate bodies.
    template <class TensorFmap, class TensorFilter, class TensorOutput>
    CATLASS_DEVICE void operator()(
        TensorFmap const& tensorFmap, TensorFilter const& tensorFilter, TensorOutput const& tensorOutput,
        Catlass::Conv2dCoord const& actualShape, uint8_t* blockPadList, bool firstJ, bool lastJ,
        uint32_t filterSlotHint = 0xFFFFFFFFu, uint32_t cin1Lo = 0, uint32_t cin1Hi = 0xFFFFFFFFu, uint32_t dyGod = 1,
        uint32_t dyPlane = 0)
    {
        typename TileCopy::template CopyL0CToDst<TensorOutput> copyOutput;
        Catlass::Conv::Tile::CopyL1ToL0AView<ElementFmap> copyA(this->filterParams);
        Catlass::Conv::Tile::CopyL1ToL0BView<ElementFilter, true, true> copyDirectB;
        Catlass::Conv::Tile::CopyL1ToL0BView<ElementFilter> copyPackedB;
        const uint32_t hi = actualShape.h();
        const uint32_t wi = actualShape.w();
        const uint32_t n = actualShape.cout();
        const uint32_t area = this->filterParams.kh() * this->filterParams.kw();
        const int32_t paddedH = hi + blockPadList[2] + blockPadList[3];
        const int32_t paddedW = wi + blockPadList[0] + blockPadList[1];
        const uint32_t ho = (paddedH - 1 - (this->filterParams.kh() - 1) * this->filterParams.dilationH()) /
                                this->filterParams.strideH() +
                            1;
        const uint32_t wo = (paddedW - 1 - (this->filterParams.kw() - 1) * this->filterParams.dilationW()) /
                                this->filterParams.strideW() +
                            1;
        const uint32_t m = ho * wo;
        const auto layoutA = tla::MakeLayoutFmap<ElementFmap>(uint32_t(1), FmapL1TileShape::Cin1, hi, wi);
        const auto layoutB = tla::MakeLayoutFilter<ElementFilter, Catlass::Arch::PositionL1>(
            FilterL1TileShape::Cin1, this->filterParams.kh(), this->filterParams.kw(), n);
        const auto tensorC = tla::MakeTensor(this->l0CTensor, tla::MakeLayoutL0C(m, n), Catlass::Arch::PositionL0C{});
        if constexpr (DirectFilter) {
            cin1Lo = 0;
            cin1Hi = CeilDiv<FmapL1TileShape::Cin1>(actualShape.cin1());
        } else {
            if (filterSlotHint != 0xFFFFFFFFu)
                this->l1BListId = filterSlotHint % Base::L1B_STAGES;
            if (cin1Hi == 0xFFFFFFFFu)
                cin1Hi = cin1Lo + CeilDiv<FmapL1TileShape::Cin1>(actualShape.cin1());
        }
        if (firstJ)
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        static_assert(Base::L1A_STAGES >= 2 && Base::L1B_STAGES >= 2);
        if (cin1Lo < cin1Hi)
            LoadGroup(
                layoutA, layoutB, tensorFmap, tensorFilter, actualShape, cin1Lo, this->l1AListId, this->l1BListId,
                cin1Lo, dyGod, dyPlane);
        for (uint32_t channelTile = cin1Lo; channelTile < cin1Hi; ++channelTile) {
            if (channelTile + 1 < cin1Hi)
                LoadGroup(
                    layoutA, layoutB, tensorFmap, tensorFilter, actualShape, channelTile + 1,
                    (this->l1AListId + 1) % Base::L1A_STAGES, (this->l1BListId + 1) % Base::L1B_STAGES, cin1Lo, dyGod,
                    dyPlane);
            const uint32_t channels = GroupChannels(actualShape.cin1(), channelTile);
            auto tensorA = tla::MakeTensor(this->l1ATensorList[this->l1AListId], layoutA, Catlass::Arch::PositionL1{});
            auto tensorB = tla::MakeTensor(this->l1BTensorList[this->l1BListId], layoutB, Catlass::Arch::PositionL1{});
            uint32_t parts = CeilDiv(channels * area * kC0A, kBaseK);
            const bool reverse = (lift_.enabled && lift_.reverse) || (!DirectFilter && reverseReduction_);
            for (uint32_t part = 0; part < parts; ++part) {
                const uint32_t begin = (reverse ? parts - 1 - part : part) * kBaseK;
                const uint32_t left = channels * area * kC0A - begin;
                const uint32_t k = left < kBaseK ? left : kBaseK;
                auto tensorL0B = tla::MakeTensor(
                    this->l0BTensorList[this->l0BListId], tla::MakeLayout<ElementFilter, LayoutTagL0B>(k, n),
                    Catlass::Arch::PositionL0B{});
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(this->l0BEventList[this->l0BListId]);
                if (part == 0)
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(this->l1BEventList[this->l1BListId]);
                if (DirectFilter || (lift_.enabled && lift_.compact)) {
                    copyDirectB(tensorL0B, this->l1BTensorList[this->l1BListId], n, channels * kC0B, area, begin, k);
                } else {
                    copyPackedB(tensorL0B, tensorB, begin, k);
                }
                if (part + 1 == parts)
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(this->l1BEventList[this->l1BListId]);
                auto tensorL0A = tla::MakeTensor(
                    this->l0ATensorList[this->l0AListId], tla::MakeLayout<ElementFmap, LayoutTagL0A>(m, k),
                    Catlass::Arch::PositionL0A{});
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(this->l0AEventList[this->l0AListId]);
                if (part == 0)
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(this->l1AEventList[this->l1AListId]);
                copyA(tensorL0A, tensorA, blockPadList, channels * kC0A, begin, k);
                if (part + 1 == parts)
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(this->l1AEventList[this->l1AListId]);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                const bool initialize = firstJ && channelTile == cin1Lo && part == 0;
                if (lift_.enabled && initialize) {
                    using A = Catlass::Gemm::GemmType<ElementFmap, LayoutTagL0A>;
                    using B = Catlass::Gemm::GemmType<ElementFilter, LayoutTagL0B>;
                    using Bias = Catlass::Gemm::GemmType<float, Catlass::layout::VectorLayout>;
                    Catlass::Gemm::Tile::TileMmad<ArchTag, A, B, Bias>{}(
                        tensorC.data(), tensorL0A.data(), tensorL0B.data(), liftBias_, m, n, k, true);
                } else {
                    this->tileMmad(tensorC, tensorL0A, tensorL0B, m, n, k, initialize);
                }
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(this->l0AEventList[this->l0AListId]);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(this->l0BEventList[this->l0BListId]);
                this->l0AListId = (this->l0AListId + 1) % Base::L0A_STAGES;
                this->l0BListId = (this->l0BListId + 1) % Base::L0B_STAGES;
            }
            this->l1AListId = (this->l1AListId + 1) % Base::L1A_STAGES;
            this->l1BListId = (this->l1BListId + 1) % Base::L1B_STAGES;
        }
        if (lastJ)
            DgradShared::detail::WriteOutput(copyOutput, tensorOutput, tensorC, EVENT_ID0);
    }
};

// The main Packed path consumes channel-blocked depth slices, with C0 padding.
// Historical raw/SmallC0 contracts belong to the separate performance implementation.
struct PackedDgradStorage {
    using FmapPlaneLayout = layout::NC1HWC0;
    using FilterPlaneLayout = layout::CI1KHKWCOCI0;
    using OutputLayout = layout::NCDHW;
    static constexpr bool kRawFmap = false;
    static constexpr bool kDirectFilter = false;
    static constexpr bool kCompactFilter = false;
    CATLASS_HOST_DEVICE static uint32_t ReductionChannels(const Conv3dParams& shape)
    {
        return shape.cin1() * shape.cin0();
    }
};

template <class Base, class StoragePolicy_ = PackedDgradStorage>
class LiftBlock : public KSplitBlockConv3dTla<Base, StoragePolicy_::kRawFmap, StoragePolicy_::kDirectFilter> {
    static_assert(
        std::is_same_v<StoragePolicy_, PackedDgradStorage>,
        "The main Packed dgrad kernel requires the channel-blocked storage contract.");
    using Engine = KSplitBlockConv3dTla<Base, StoragePolicy_::kRawFmap, StoragePolicy_::kDirectFilter>;
    using BiasShape = typename Engine::FilterL1TileShape;
    static constexpr uint32_t kBiasBytes = BiasShape::Cout * sizeof(float);
    AscendC::LocalTensor<float> l1Bias_, btBias_;

public:
    using ElementOut = typename Engine::ElementOutput;
    static_assert(sizeof(ElementOut) == 2, "Live dgrad output storage is FP16/BF16.");
    using ElementBias = float;
    using StoragePolicy = StoragePolicy_;
    CATLASS_DEVICE LiftBlock(Arch::Resource<Arch::Ascend950>& resource, Conv2dFilterParams const& filter)
        : Engine(resource, filter),
          l1Bias_(resource.l1Buf.template GetBufferByByte<float>(Arch::Ascend950::L1_SIZE - kBiasBytes)),
          btBias_(resource.btBuf.template GetBufferByByte<float>(0))
    {
        this->SetLiftBias(btBias_);
    }
    static bool ResourcesFit(const Conv3dParams& p)
    {
        using Fmap = typename Engine::FmapL1TileShape;
        using Filter = typename Engine::FilterL1TileShape;
        if (!p.sH() || !p.sW() || !p.dH() || !p.dW() || !p.kh() || !p.kw())
            return false;
        const uint64_t h = uint64_t(Fmap::Ho - 1) * p.sH() + uint64_t(p.kh() - 1) * p.dH() + 1;
        const uint64_t w = uint64_t(Fmap::Wo - 1) * p.sW() + uint64_t(p.kw() - 1) * p.dW() + 1;
        return h <= Arch::Ascend950::L1_SIZE / BYTE_PER_C0 / Fmap::Cin1 / w &&
               (h * w * Fmap::Cin1 * Engine::L1A_STAGES +
                uint64_t(p.kh()) * p.kw() * Filter::Cout * Filter::Cin1 * Engine::L1B_STAGES) *
                       BYTE_PER_C0 <=
                   Arch::Ascend950::L1_SIZE - kBiasBytes;
    }
    CATLASS_DEVICE void LoadBias(GM_ADDR pointer, uint32_t start, uint32_t count, uint32_t channels)
    {
        using Bias = Gemm::helper::L1BiasTypeSelector<Gemm::GemmType<float, layout::VectorLayout>, float>;
        AscendC::GlobalTensor<float> bias;
        bias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pointer));
        const auto tile = layout::VectorLayout(RoundUp(count, 16u));
        Gemm::Tile::CopyGmToL1<Arch::Ascend950, typename Bias::GMBiasType, typename Bias::L1BiasType>{}(
            l1Bias_, bias[start], tile, layout::VectorLayout(channels));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(2);
        Gemm::Tile::CopyL1ToBT<Arch::Ascend950, typename Bias::L1BiasType, typename Bias::L0BiasType>{}(
            btBias_, l1Bias_, tile, tile);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(4);
    }
};

} // namespace Catlass::Conv::Block::Conv3dDgrad

namespace Catlass::Conv::Block {
/// One output pixel/channel tile owns the full FP32 reduction; scratch capacity is constant.
template <class Element, uint32_t Rows = 1, uint32_t Reduction = 16, uint32_t Columns = 16>
struct GeneralDgradCube {
    static constexpr uint32_t MatrixColumns = Columns;
    static_assert(Columns == 16 || (Rows > 1 && Columns == 32));
    static constexpr uint32_t MatrixRows = Rows == 1 ? 16 : Rows;
    static constexpr uint32_t Slots = Rows == 1 ? 1 : (Rows <= 128 ? 4 : 2);
    static constexpr uint32_t MatrixK = Reduction * Slots;
    static_assert(MatrixRows * MatrixK * sizeof(Element) <= Arch::Ascend950::L0A_SIZE);
    static_assert(MatrixK * Columns * sizeof(Element) <= Arch::Ascend950::L0B_SIZE);
    static_assert(MatrixRows * Columns * sizeof(float) <= Arch::Ascend950::L0C_SIZE);
    using ArchTag = Arch::Ascend950;
    using Resource = Arch::Resource<ArchTag>;
    using CopyInput = Tile::CopyGmToL1View<Element, Catlass::Conv::Tile::GmToL1ViewKind::Gather>;
    using CopyOutput = Tile::CopyL0CToGmView<float, Element>;
    struct Params {
        GM_ADDR dy;
        GM_ADDR filter;
        GM_ADDR output;
        Detail::GeneralDgrad::Geometry geometry;
    };
    using Axis = Detail::GeneralDgrad::Axis;
    CATLASS_DEVICE static DgradShared::GatherTapRange AxisTaps(const Axis& a, uint64_t x, bool transposed)
    {
        if (!transposed) {
            return DgradShared::GatherAxisTaps(
                x + a.padding, a.output, a.kernel, a.stride, a.dilation, a.gcd, a.step, a.inverse);
        }
        // Bound the multiplication before forming x*stride, even for very large padding.
        if (x > (a.padding + a.output - 1) / a.stride)
            return {};
        const uint64_t base = x * a.stride;
        const uint64_t distance = base < a.padding ? a.padding - base : 0;
        const uint64_t first = distance / a.dilation + (distance % a.dilation != 0);
        const uint64_t last = (a.padding + a.output - 1 - base) / a.dilation;
        const uint64_t end = (last < a.kernel - 1 ? last : a.kernel - 1) + 1;
        return first < end ? DgradShared::GatherTapRange{first, end, 1} : DgradShared::GatherTapRange{};
    }
    CATLASS_DEVICE static uint64_t OutputCoordinate(const Axis& a, uint64_t x, uint64_t tap, bool transposed)
    {
        if (!transposed)
            return (x + a.padding - tap * a.dilation) / a.stride;
        const uint64_t base = x * a.stride;
        return base < a.padding ? tap * a.dilation - (a.padding - base) : base - a.padding + tap * a.dilation;
    }
    template <class TensorL1A, class TensorL1B, class TensorL0A, class TensorL0B, class TensorL0C>
    CATLASS_DEVICE void Multiply(
        TensorL1A& l1a, TensorL1B& l1b, TensorL0A& a, TensorL0B& b, TensorL0C& c, AscendC::GlobalTensor<Element>& dy,
        AscendC::GlobalTensor<Element>& weight, Detail::GeneralDgrad::Geometry const& p,
        Detail::GeneralDgrad::WorkItem const& item, uint64_t cig, uint64_t cog, uint64_t outputSpatial, uint64_t taps,
        uint64_t ys, uint64_t tap, uint64_t coBegin, uint32_t coCount, uint32_t& buffered, bool& init,
        uint32_t first = 0, uint32_t count = 1)
    {
        const uint64_t ciBegin = item.ciBegin, group = item.group, batch = item.batch;
        const uint32_t ciCount = item.ciCount;
        const uint64_t co = group * cog + coBegin;
        if constexpr (Rows == 1) {
            CopyInput{}.CopyGmToL1(
                l1a.data(), l1b.data(), dy, weight, (batch * p.cout + co) * outputSpatial + ys,
                (p.transposed ? ((group * cig + ciBegin) * cog + coBegin) : (co * cig + ciBegin)) * taps + tap,
                outputSpatial, taps, p.transposed ? cog : cig, coCount, ciCount, p.transposed);
        } else {
            // A and B occupy adjacent L1 slices. Initialize all tap slots once per MMAD batch.
            if (buffered == 0)
                Tile::CopyGmToL1View<Element>::Clear(l1a.data(), MatrixRows * MatrixK + MatrixK * Columns);
            Tile::CopyGmToL1View<Element, Catlass::Conv::Tile::GmToL1ViewKind::Lattice, Rows, Reduction>{}(
                l1a.data()[buffered * MatrixRows * Reduction], dy, (batch * p.cout + co) * outputSpatial + ys,
                outputSpatial, coCount, first, count, uint32_t(p.axis[2].stride), false);
            if (coCount) {
                Tile::CopyGmToL1View<Element>{}(
                    l1b.data()[buffered * Reduction * 16], weight[(co * cig + ciBegin) * taps + tap],
                    {coCount, ciCount, 1, cig * taps, taps, 16, MatrixK, 1, 0});
            }
        }
        if (++buffered != Slots)
            return;
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(0);
        Gemm::Tile::TileCopyTla<ArchTag, TensorL1A, TensorL0A>{}(a, l1a);
        Gemm::Tile::TileCopyTla<ArchTag, TensorL1B, TensorL0B>{}(b, l1b);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);
        Gemm::Tile::TileMmadTla<ArchTag, Element, layout::zN>{}(
            c, a, b, MatrixRows, Columns, MatrixK, init, uint8_t(0));
        init = false;
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(0);
        buffered = 0;
    }
    template <class Params>
    CATLASS_DEVICE void operator()(Params const& params, Resource& resource, Detail::GeneralDgrad::WorkItem const& item)
    {
        auto const& p = params.geometry;
        const auto &d = p.axis[0], &h = p.axis[1], &w = p.axis[2];
        const uint64_t cig = p.cin / p.groups, cog = p.cout / p.groups;
        const uint64_t spatial = d.input * h.input * w.input;
        const uint64_t outputSpatial = d.output * h.output * w.output;
        const uint64_t taps = d.kernel * h.kernel * w.kernel;
        const uint64_t pixel = item.pixel, ciBegin = item.ciBegin, group = item.group, batch = item.batch;
        const uint32_t ciCount = item.ciCount;
        const uint64_t coords[] = {pixel / (h.input * w.input), pixel / w.input % h.input, pixel % w.input};
        const auto dr = AxisTaps(d, coords[0], p.transposed);
        const auto hr = AxisTaps(h, coords[1], p.transposed);
        const auto wr = Rows == 1 ? AxisTaps(w, coords[2], p.transposed) : DgradShared::GatherTapRange{0, w.kernel, 1};
        auto l1a = tla::MakeTensor(
            resource.l1Buf.template GetBufferByByte<Element>(0),
            tla::MakeLayout<Element, layout::zN>(MatrixRows, MatrixK), tla::MakeCoord(0U, 0U), Arch::PositionL1{});
        auto l1b = tla::MakeTensor(
            resource.l1Buf.template GetBufferByByte<Element>(MatrixRows * MatrixK * sizeof(Element)),
            tla::MakeLayout<Element, layout::zN>(MatrixK, Columns), tla::MakeCoord(0U, 0U), Arch::PositionL1{});
        auto a = tla::MakeTensor(
            resource.l0ABuf.template GetBufferByByte<Element>(0),
            tla::MakeLayout<Element, layout::zN>(MatrixRows, MatrixK), tla::MakeCoord(0U, 0U), Arch::PositionL0A{});
        auto b = tla::MakeTensor(
            resource.l0BBuf.template GetBufferByByte<Element>(0),
            tla::MakeLayout<Element, layout::nZ>(MatrixK, Columns), tla::MakeCoord(0U, 0U), Arch::PositionL0B{});
        auto c = tla::MakeTensor(
            resource.l0CBuf.template GetBufferByByte<float>(0), tla::MakeLayoutL0C(MatrixRows, Columns),
            tla::MakeCoord(0U, 0U), Arch::PositionL0C{});
        AscendC::GlobalTensor<Element> dy, weight, dx;
        dy.SetGlobalBuffer((__gm__ Element*)params.dy);
        weight.SetGlobalBuffer((__gm__ Element*)params.filter);
        dx.SetGlobalBuffer((__gm__ Element*)params.output);
        bool init = true;
        uint32_t buffered = 0;
        for (uint64_t td = dr.first; td < dr.end; td += dr.step) {
            const uint64_t od = OutputCoordinate(d, coords[0], td, p.transposed);
            for (uint64_t th = hr.first; th < hr.end; th += hr.step) {
                const uint64_t oh = OutputCoordinate(h, coords[1], th, p.transposed);
                for (uint64_t tw = wr.first; tw < wr.end; tw += wr.step) {
                    uint64_t ow;
                    uint32_t first = 0, count = 1;
                    if constexpr (Rows == 1) {
                        ow = OutputCoordinate(w, coords[2], tw, p.transposed);
                    } else {
                        Detail::GenericDgrad::TapAxis bound{};
                        const Detail::GenericDgrad::AxisProblem axis{uint32_t(w.input),   uint32_t(w.output),
                                                                     uint32_t(w.kernel),  uint32_t(w.stride),
                                                                     uint32_t(w.padding), uint32_t(w.dilation)};
                        if (!Detail::GenericDgrad::MakeTapAxis(
                                axis, uint32_t(tw), uint32_t(coords[2]), item.width, &bound) ||
                            !bound.count)
                            continue;
                        ow = bound.dyBegin;
                        first = bound.dxBegin - uint32_t(coords[2]);
                        count = bound.count;
                    }
                    for (uint64_t co = 0; co < cog; co += Reduction) {
                        Multiply(
                            l1a, l1b, a, b, c, dy, weight, p, item, cig, cog, outputSpatial, taps,
                            (od * h.output + oh) * w.output + ow, (td * h.kernel + th) * w.kernel + tw, co,
                            uint32_t(cog - co < Reduction ? cog - co : Reduction), buffered, init, first, count);
                    }
                }
            }
        }
        if (buffered != 0 || init) {
            do {
                Multiply(
                    l1a, l1b, a, b, c, dy, weight, p, item, cig, cog, outputSpatial, taps, 0, 0, 0, 0, buffered, init);
            } while (buffered != 0);
        }
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
        const uint64_t offset = (batch * p.cin + group * cig + ciBegin) * spatial + pixel;
        if constexpr (Rows == 1)
            CopyOutput{}.CopyL0CToGm(dx, c, offset, spatial, ciCount);
        else
            Tile::CopyL0CToGmView<float, Element>{}.Store(dx, c, offset, uint32_t(spatial), ciCount, item.width);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
    }
};
} // namespace Catlass::Conv::Block

#endif // CATLASS_ARCH == 3510

#endif // CATLASS_CONV_BLOCK_CONV3D_DGRAD_HPP
