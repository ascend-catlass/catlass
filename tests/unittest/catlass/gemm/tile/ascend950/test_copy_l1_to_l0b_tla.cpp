/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "stub/ascendc_test_fixture.h"
#include "stub/kernel_operator.h"

#include "catlass/catlass.hpp"
#include "catlass/numeric_size.hpp"
#include "catlass/layout/layout.hpp"

#include "tla/tensor.hpp"
#include "catlass/detail/tag_to_layout.hpp"

#include "catlass/gemm/tile/copy_l1_to_l0b.hpp"
#include "stub/ascendc_logger.h"

#include "catlass/gemm/tile/common/helper.hpp"
#include "catlass/gemm/tile/common/shape.hpp"

#if defined(CATLASS_ARCH) && CATLASS_ARCH == 3510

using namespace Catlass;
using namespace Catlass::Gemm::Tile;
using namespace Catlass::Test;
using namespace Catlass::Test::Helper;

class TileCopyL1ToL0BTlaAscend950Test : public TileCopyTlaTest, public testing::WithParamInterface<TestMatrixShape> {
protected:
    void SetUp() override
    {
        AscendCTest::SetUp();
    }

    template <class Element, bool isSrcTrans = false, bool isDstTrans = true>
    void setShape()
    {
        const auto& param = GetParam();
        _row = param.row;
        _col = param.col;
        _dst_row = param.row;
        _dst_col = param.col;
        TileCopyTlaTest::_setShape<Element, isSrcTrans, isDstTrans>(_row, _col);
    }

    template <class Element>
    void BaseCheck(const AscendCCallLog& logTileCopy)
    {
        ASSERT_EQ(logTileCopy.name, "LoadData");
        ASSERT_EQ(logTileCopy.args.size(), 3);
        ASSERT_EQ(logTileCopy.GetArgsTAt(0).Type(), typeid(Element));
    }
};

using L1ToL0B950CoordZero = tla::Coord<uint32_t, uint32_t>;
template <class Element, class LayoutSrc>
using L1ToL0B950TensorSrc =
    tla::Tensor<AscendC::LocalTensor<Element>, LayoutSrc, L1ToL0B950CoordZero, AscendC::TPosition::A1>;
template <class Element, class LayoutDst>
using L1ToL0B950TensorDst =
    tla::Tensor<AscendC::LocalTensor<Element>, LayoutDst, L1ToL0B950CoordZero, AscendC::TPosition::B2>;

// ============================================================================
// Testsuite from **zN**
// ============================================================================

// Data-path: zN (L1) → nZ (L0B)
// Element-type: half
// Speciality: Half (TLA single LoadData with ifTranspose enabled)
TEST_P(TileCopyL1ToL0BTlaAscend950Test, zNTonZTestHalf)
{
    using Element = half;
    using LayoutSrcTag = layout::zN;
    using LayoutDstTag = layout::nZ;
    using LayoutSrc = detail::TagToLayout_t<Element, LayoutSrcTag>;
    using LayoutDst = detail::TagToLayout_t<Element, LayoutDstTag>;
    constexpr uint32_t ELE_NUM_PER_FRACTAL = BytesToBits(BYTE_PER_FRACTAL) / SizeOfBits<Element>::value;

    AscendC::LocalTensor<Element> l1Src;
    AscendC::LocalTensor<Element> l0bDst;

    setShape<Element, false, true>();
    auto layoutSrc = tla::MakeLayout<Element, LayoutSrcTag>(_row, _col);
    auto layoutDst = tla::MakeLayout<Element, LayoutDstTag>(_dst_row, _dst_col);
    L1ToL0B950TensorSrc<Element, LayoutSrc> tensorL1(l1Src, layoutSrc, tla::MakeCoord(0U, 0U));
    L1ToL0B950TensorDst<Element, LayoutDst> tensorL0B(l0bDst, layoutDst, tla::MakeCoord(0U, 0U));

    TileCopyTla<Arch::Ascend950, decltype(tensorL1), decltype(tensorL0B)> copyL1ToL0B;
    copyL1ToL0B(tensorL0B, tensorL1);

    auto logs = AscendCCallLogger::Instance().GetLogs();
    ASSERT_EQ(logs.size(), 1);
    const auto& logTileCopy = logs[0];
    BaseCheck<Element>(logTileCopy);
    ASSERT_EQ(logTileCopy.GetArgsAt(0).GetInstAddr(), l0bDst.GetAddr());
    ASSERT_EQ(logTileCopy.GetArgsAt(1).GetInstAddr(), l1Src.GetAddr());

    const auto* loadDataArg = logTileCopy.GetArgsAt(2).Value<AscendC::LoadData2DParamsV2>();
    ASSERT_EQ(loadDataArg->mStartPosition, _0);
    ASSERT_EQ(loadDataArg->kStartPosition, _0);
    ASSERT_EQ(loadDataArg->mStep, _dst_row_by_fractal);
    ASSERT_EQ(loadDataArg->kStep, _dst_cols_by_fractal);
    ASSERT_EQ(loadDataArg->srcStride, _row_round * GetEleNumPerC0<Element>() / ELE_NUM_PER_FRACTAL);
    ASSERT_EQ(loadDataArg->dstStride, _dst_col_round * C0_NUM_PER_FRACTAL / ELE_NUM_PER_FRACTAL);
    ASSERT_EQ(loadDataArg->ifTranspose, true);
    ASSERT_EQ(loadDataArg->sid, _0);
}

// Data-path: zN (L1) → nZ (L0B)
// Element-type: no-except (float)
// Speciality: Float (TLA single LoadData transpose, float kStep rounded up to even)
TEST_P(TileCopyL1ToL0BTlaAscend950Test, zNTonZTestFloat)
{
    using Element = float;
    using LayoutSrcTag = layout::zN;
    using LayoutDstTag = layout::nZ;
    using LayoutSrc = detail::TagToLayout_t<Element, LayoutSrcTag>;
    using LayoutDst = detail::TagToLayout_t<Element, LayoutDstTag>;
    constexpr uint32_t ELE_NUM_PER_FRACTAL = BytesToBits(BYTE_PER_FRACTAL) / SizeOfBits<Element>::value;

    AscendC::LocalTensor<Element> l1Src;
    AscendC::LocalTensor<Element> l0bDst;

    setShape<Element, false, true>();
    auto layoutSrc = tla::MakeLayout<Element, LayoutSrcTag>(_row, _col);
    auto layoutDst = tla::MakeLayout<Element, LayoutDstTag>(_dst_row, _dst_col);
    L1ToL0B950TensorSrc<Element, LayoutSrc> tensorL1(l1Src, layoutSrc, tla::MakeCoord(0U, 0U));
    L1ToL0B950TensorDst<Element, LayoutDst> tensorL0B(l0bDst, layoutDst, tla::MakeCoord(0U, 0U));

    TileCopyTla<Arch::Ascend950, decltype(tensorL1), decltype(tensorL0B)> copyL1ToL0B;
    copyL1ToL0B(tensorL0B, tensorL1);

    auto logs = AscendCCallLogger::Instance().GetLogs();
    ASSERT_EQ(logs.size(), 1);
    const auto& logTileCopy = logs[0];
    BaseCheck<Element>(logTileCopy);
    ASSERT_EQ(logTileCopy.GetArgsAt(0).GetInstAddr(), l0bDst.GetAddr());
    ASSERT_EQ(logTileCopy.GetArgsAt(1).GetInstAddr(), l1Src.GetAddr());

    const auto* loadDataArg = logTileCopy.GetArgsAt(2).Value<AscendC::LoadData2DParamsV2>();
    ASSERT_EQ(loadDataArg->mStartPosition, _0);
    ASSERT_EQ(loadDataArg->kStartPosition, _0);
    ASSERT_EQ(loadDataArg->mStep, _rows_by_fractal);
    ASSERT_EQ(loadDataArg->kStep, RoundUp<2>(_cols_by_fractal));
    ASSERT_EQ(loadDataArg->srcStride, _rows_by_fractal);
    ASSERT_EQ(loadDataArg->dstStride, _dst_row_by_fractal);
    ASSERT_EQ(loadDataArg->ifTranspose, true);
    ASSERT_EQ(loadDataArg->sid, _0);
}

// Data-path: zN (L1) → nZ (L0B)
// Element-type: int8
// Speciality: Int8 (TLA single LoadData transpose, aligned N)
TEST_P(TileCopyL1ToL0BTlaAscend950Test, zNTonZTestInt8)
{
    using Element = int8_t;
    using LayoutSrcTag = layout::zN;
    using LayoutDstTag = layout::nZ;
    using LayoutSrc = detail::TagToLayout_t<Element, LayoutSrcTag>;
    using LayoutDst = detail::TagToLayout_t<Element, LayoutDstTag>;
    constexpr uint32_t ELE_NUM_PER_FRACTAL = BytesToBits(BYTE_PER_FRACTAL) / SizeOfBits<Element>::value;

    AscendC::LocalTensor<Element> l1Src;
    AscendC::LocalTensor<Element> l0bDst;

    setShape<Element, false, true>();
    auto layoutSrc = tla::MakeLayout<Element, LayoutSrcTag>(_row, _col);
    auto layoutDst = tla::MakeLayout<Element, LayoutDstTag>(_dst_row, _dst_col);
    L1ToL0B950TensorSrc<Element, LayoutSrc> tensorL1(l1Src, layoutSrc, tla::MakeCoord(0U, 0U));
    L1ToL0B950TensorDst<Element, LayoutDst> tensorL0B(l0bDst, layoutDst, tla::MakeCoord(0U, 0U));

    TileCopyTla<Arch::Ascend950, decltype(tensorL1), decltype(tensorL0B)> copyL1ToL0B;
    copyL1ToL0B(tensorL0B, tensorL1);

    auto logs = AscendCCallLogger::Instance().GetLogs();
    ASSERT_EQ(logs.size(), 1);
    const auto& logTileCopy = logs[0];
    BaseCheck<Element>(logTileCopy);
    ASSERT_EQ(logTileCopy.GetArgsAt(0).GetInstAddr(), l0bDst.GetAddr());
    ASSERT_EQ(logTileCopy.GetArgsAt(1).GetInstAddr(), l1Src.GetAddr());

    const auto* loadDataArg = logTileCopy.GetArgsAt(2).Value<AscendC::LoadData2DParamsV2>();
    ASSERT_EQ(loadDataArg->mStartPosition, _0);
    ASSERT_EQ(loadDataArg->kStartPosition, _0);
    ASSERT_EQ(loadDataArg->mStep, RoundUp<2>(_rows_by_fractal));
    ASSERT_EQ(loadDataArg->kStep, _cols_by_fractal);
    ASSERT_EQ(loadDataArg->srcStride, _cols_by_fractal);
    ASSERT_EQ(loadDataArg->dstStride, _dst_cols_by_fractal);
    ASSERT_EQ(loadDataArg->ifTranspose, true);
    ASSERT_EQ(loadDataArg->sid, _0);
}

// Data-path: zN (L1) → nZ (L0B)
// Element-type: int8
// Speciality: Int8NonAlignedN (RoundUp(N) % 32 != 0, per-k multi-LoadData split)
TEST_P(TileCopyL1ToL0BTlaAscend950Test, zNTonZTestInt8NonAlignedN)
{
    using Element = int8_t;
    using LayoutSrcTag = layout::zN;
    using LayoutDstTag = layout::nZ;
    using LayoutSrc = detail::TagToLayout_t<Element, LayoutSrcTag>;
    using LayoutDst = detail::TagToLayout_t<Element, LayoutDstTag>;
    constexpr uint32_t ELE_NUM_PER_C0 = GetEleNumPerC0<Element>();
    constexpr uint32_t ELE_NUM_PER_FRACTAL = BytesToBits(BYTE_PER_FRACTAL) / SizeOfBits<Element>::value;

    AscendC::LocalTensor<Element> l1Src;
    AscendC::LocalTensor<Element> l0bDst;

    setShape<Element, false, true>();
    // Override _dst_col to trigger RoundUp<16>(N) % 32 != 0 for int8
    uint32_t nonAlignedN = 112;
    _dst_col = nonAlignedN;
    _dst_col_round = RoundUp<C0_NUM_PER_FRACTAL>(_dst_col);
    _dst_cols_by_fractal = CeilDiv<C0_NUM_PER_FRACTAL>(_dst_col);

    auto layoutSrc = tla::MakeLayout<Element, LayoutSrcTag>(_row, _col);
    auto layoutDst = tla::MakeLayout<Element, LayoutDstTag>(_dst_row, _dst_col);
    L1ToL0B950TensorSrc<Element, LayoutSrc> tensorL1(l1Src, layoutSrc, tla::MakeCoord(0U, 0U));
    L1ToL0B950TensorDst<Element, LayoutDst> tensorL0B(l0bDst, layoutDst, tla::MakeCoord(0U, 0U));

    TileCopyTla<Arch::Ascend950, decltype(tensorL1), decltype(tensorL0B)> copyL1ToL0B;
    copyL1ToL0B(tensorL0B, tensorL1);

    auto logs = AscendCCallLogger::Instance().GetLogs();
    uint32_t kLoops = CeilDiv<ELE_NUM_PER_C0>(_dst_row);
    uint32_t srcOuterStrideCol = _row_round * ELE_NUM_PER_C0;
    uint32_t dstOuterStrideRow = _dst_col_round * ELE_NUM_PER_C0;
    ASSERT_EQ(logs.size(), kLoops);

    for (uint32_t kIdx = 0; kIdx < kLoops; ++kIdx) {
        const auto& logTileCopy = logs[kIdx];
        BaseCheck<Element>(logTileCopy);
        ASSERT_EQ(logTileCopy.GetArgsAt(0).GetInstAddr(), (kIdx * dstOuterStrideRow) * sizeof(Element));
        ASSERT_EQ(logTileCopy.GetArgsAt(1).GetInstAddr(), 0);

        const auto* loadDataArg = logTileCopy.GetArgsAt(2).Value<AscendC::LoadData2DParamsV2>();
        ASSERT_EQ(loadDataArg->mStartPosition, kIdx * 2);
        ASSERT_EQ(loadDataArg->kStartPosition, _0);
        ASSERT_EQ(loadDataArg->mStep, 2);
        ASSERT_EQ(loadDataArg->kStep, CeilDiv<ELE_NUM_PER_C0>(_dst_col));
        ASSERT_EQ(loadDataArg->srcStride, CeilDiv<ELE_NUM_PER_FRACTAL>(srcOuterStrideCol));
        ASSERT_EQ(loadDataArg->dstStride, CeilDiv<ELE_NUM_PER_FRACTAL>(dstOuterStrideRow));
        ASSERT_EQ(loadDataArg->ifTranspose, true);
        ASSERT_EQ(loadDataArg->sid, _0);
    }
}

// ---------------------------------------------------------------------------
// TileView negative cases.
//
// tla::TileView crops a tensor to the tile a block owns: coord() moves to the tile
// origin and originShape() shrinks to the extent that is really left of the tensor from
// there, while shape()/stride() keep describing the *requested* tile. A tail tile
// therefore reports a shape() that is wider than the data it holds, and a copy that
// takes its transfer lengths, step counts or start offsets from shape() moves too much,
// from the wrong address. The assertions below pin the correct value next to the value a
// shape()-based implementation would produce for the same call.
// ---------------------------------------------------------------------------

// B tile cut in N: the view starts at N = 128 and holds 120 of the requested 128 columns,
// K is a full 320. The fractal-rounded extent RoundUp<16>(120) = 128 is a multiple of
// ELE_NUM_PER_C0 (32), so the MX transposed branch takes the aligned single-LoadData path
// and transfers the real origin extent: mStep = ceil(320 / 16) = 20, kStep =
// ceil(120 / 32) = 4, and the MX scale xStep = ceil(120 / 16) = 8 with yStep = dstStride =
// ceil(320 / 2) = 160.
TEST(TileCopyL1ToL0BTlaTileViewTest, MxScaleTailN)
{
    AscendCCallLogger::Instance().Clear();

    using Element = float8_e4m3_t;
    using ElementScale = float8_e8m0_t;

    constexpr uint32_t K = 320U;
    constexpr uint32_t N = 248U;
    constexpr uint32_t TileN = 128U;
    constexpr uint32_t TileNIdx = 1U; // N start = 1 * 128 = 128, real extent = 120

    auto layoutSrc = tla::MakeLayout<Element, layout::zN>(K, N);
    auto layoutScale = tla::MakeMxScaleLayout<ElementScale, layout::nN, true>(K, N);

    AscendC::LocalTensor<Element> l1Src;
    AscendC::LocalTensor<Element> l0bDst;
    AscendC::LocalTensor<ElementScale> l1Scale;

    auto srcFull = tla::MakeTensor(l1Src, layoutSrc, tla::MakeCoord(0U, 0U), Arch::PositionL1{});
    auto scaleFull = tla::MakeTensor(l1Scale, layoutScale, tla::MakeCoord(0U, 0U), Arch::PositionL1{});

    auto srcTile = tla::TileView(srcFull, tla::MakeCoord(0U, TileNIdx), tla::MakeShape(K, TileN));
    // The dst L0B tile is derived from the cropped source view, never from a full L1
    // tensor: it carries the extent this tile really holds, not a second tile view.
    auto dstTile = tla::MakeTensorLike<layout::nZ>(l0bDst, srcTile, Arch::PositionL0B{});
    auto scaleTile = tla::TileView(scaleFull, tla::MakeCoord(0U, TileNIdx), tla::MakeShape(K, TileN));

    TileCopyTla<Arch::Ascend950, decltype(srcTile), decltype(dstTile)> copyL1ToL0B;
    copyL1ToL0B(dstTile, srcTile, scaleTile);

    const auto logs = AscendCCallLogger::Instance().GetLogs();
    ASSERT_EQ(logs.size(), 1U);
    const auto& log = logs.front();
    ASSERT_EQ(log.name, "LoadData");
    ASSERT_EQ(log.args.size(), 5U); // MX form: dst, src, scale, params, mxParams

    // Both tiles start at their own base; the K/N starts ride in mStartPosition/kStartPosition.
    ASSERT_EQ(log.args[0].GetInstAddr(), static_cast<uintptr_t>(0U));
    ASSERT_EQ(log.args[1].GetInstAddr(), static_cast<uintptr_t>(0U));

    const auto* params = log.args[3].Value<AscendC::LoadData2DParamsV2>();
    ASSERT_NE(params, nullptr);
    ASSERT_EQ(static_cast<uint32_t>(params->mStartPosition), 0U);
    ASSERT_EQ(static_cast<uint32_t>(params->kStartPosition), 4U); // N start 128 / 32
    ASSERT_EQ(static_cast<uint32_t>(params->mStep), 20U);         // ceil(320 / 16)
    ASSERT_EQ(static_cast<uint32_t>(params->kStep), 4U);          // ceil(120 / 32)
    ASSERT_EQ(static_cast<uint32_t>(params->srcStride), 20U);
    ASSERT_EQ(static_cast<uint32_t>(params->dstStride), 8U);
    ASSERT_TRUE(params->ifTranspose);

    const auto* mx = log.args[4].Value<AscendC::LoadData2DMxParams>();
    ASSERT_NE(mx, nullptr);
    ASSERT_EQ(static_cast<uint32_t>(mx->xStartPosition), 8U); // N start 128 / 16
    ASSERT_EQ(static_cast<uint32_t>(mx->yStartPosition), 0U);
    ASSERT_EQ(static_cast<uint32_t>(mx->xStep), 8U);   // ceil(120 / 16)
    ASSERT_EQ(static_cast<uint32_t>(mx->yStep), 160U); // ceil(320 / 2)
    ASSERT_EQ(static_cast<uint32_t>(mx->srcStride), 160U);
    ASSERT_EQ(static_cast<uint32_t>(mx->dstStride), 160U);
}

// Same N tail with 112 real columns: RoundUp<16>(112) = 112 is not a multiple of
// ELE_NUM_PER_C0 (32), so the MX transposed branch takes the K-blocked path: 10 LoadData
// calls of 32 K elements each, mStep = 2, kStartPosition = N start 128 / 32 = 4, kStep =
// ceil(112 / 32) = 4, and one load_cbuf_to_cb_mx with xStep = ceil(112 / 16) = 7 and
// yStep = dstStride = 160.
TEST(TileCopyL1ToL0BTlaTileViewTest, MxScaleTailNNonAligned)
{
    AscendCCallLogger::Instance().Clear();

    using Element = float8_e4m3_t;
    using ElementScale = float8_e8m0_t;

    constexpr uint32_t K = 320U;
    constexpr uint32_t N = 240U;
    constexpr uint32_t TileN = 128U;
    constexpr uint32_t TileNIdx = 1U; // N start = 1 * 128 = 128, real extent = 112
    constexpr uint32_t KBlocks = 10U; // ceil(320 / 32)

    auto layoutSrc = tla::MakeLayout<Element, layout::zN>(K, N);
    auto layoutScale = tla::MakeMxScaleLayout<ElementScale, layout::nN, true>(K, N);

    AscendC::LocalTensor<Element> l1Src;
    AscendC::LocalTensor<Element> l0bDst;
    AscendC::LocalTensor<ElementScale> l1Scale;

    auto srcFull = tla::MakeTensor(l1Src, layoutSrc, tla::MakeCoord(0U, 0U), Arch::PositionL1{});
    auto scaleFull = tla::MakeTensor(l1Scale, layoutScale, tla::MakeCoord(0U, 0U), Arch::PositionL1{});

    auto srcTile = tla::TileView(srcFull, tla::MakeCoord(0U, TileNIdx), tla::MakeShape(K, TileN));
    auto dstTile = tla::MakeTensorLike<layout::nZ>(l0bDst, srcTile, Arch::PositionL0B{});
    auto scaleTile = tla::TileView(scaleFull, tla::MakeCoord(0U, TileNIdx), tla::MakeShape(K, TileN));

    TileCopyTla<Arch::Ascend950, decltype(srcTile), decltype(dstTile)> copyL1ToL0B;
    copyL1ToL0B(dstTile, srcTile, scaleTile);

    const auto logs = AscendCCallLogger::Instance().GetLogs();
    // One ReinterpretCast + one 3-arg LoadData per K block, then the MX scale helper.
    ASSERT_EQ(logs.size(), 2U * KBlocks + 1U);

    for (uint32_t kIdx = 0U; kIdx < KBlocks; ++kIdx) {
        const auto& cast = logs[2U * kIdx];
        ASSERT_EQ(cast.name, "ReinterpretCast");
        ASSERT_EQ(cast.args.size(), 1U);

        const auto& load = logs[2U * kIdx + 1U];
        ASSERT_EQ(load.name, "LoadData");
        ASSERT_EQ(load.args.size(), 3U); // no scale on the per-block path
        ASSERT_EQ(load.args[0].GetInstAddr(), static_cast<uintptr_t>(kIdx * 3584U));
        ASSERT_EQ(load.args[1].GetInstAddr(), static_cast<uintptr_t>(0U));

        const auto* params = load.args[2].Value<AscendC::LoadData2DParamsV2>();
        ASSERT_NE(params, nullptr);
        ASSERT_EQ(static_cast<uint32_t>(params->mStartPosition), 2U * kIdx);
        ASSERT_EQ(static_cast<uint32_t>(params->kStartPosition), 4U); // N start 128 / 32
        ASSERT_EQ(static_cast<uint32_t>(params->mStep), 2U);
        ASSERT_EQ(static_cast<uint32_t>(params->kStep), 4U); // ceil(112 / 32)
        ASSERT_EQ(static_cast<uint32_t>(params->srcStride), 20U);
        ASSERT_EQ(static_cast<uint32_t>(params->dstStride), 7U);
        ASSERT_TRUE(params->ifTranspose);
    }

    const auto& mxLog = logs.back();
    ASSERT_EQ(mxLog.name, "load_cbuf_to_cb_mx");
    ASSERT_EQ(mxLog.args.size(), 8U);
    ASSERT_EQ(*mxLog.args[0].Value<uint64_t>(), 0U); // dst tile starts at its base
    ASSERT_EQ(*mxLog.args[2].Value<uint16_t>(), 8U); // N start 128 / 16
    ASSERT_EQ(*mxLog.args[3].Value<uint16_t>(), 0U);
    ASSERT_EQ(static_cast<uint32_t>(*mxLog.args[4].Value<uint8_t>()), 7U); // ceil(112 / 16)
    ASSERT_EQ(static_cast<uint32_t>(*mxLog.args[5].Value<uint8_t>()), 160U);
    ASSERT_EQ(*mxLog.args[6].Value<uint16_t>(), 160U);
    ASSERT_EQ(*mxLog.args[7].Value<uint16_t>(), 160U);
}

// B tile cut in K: the view starts at K = 256 and holds 64 of the requested 128 rows,
// N is a full 128. The dst L0B tile is derived from the already-cropped source view
// (MakeTensorLike), as the block does, so its base is the buffer start and its origin is
// the real 64-row extent.
// shape()-based: kStartPosition = 8 (the K start delivered as an N position), the source
// pointer left at the tensor base (0 elements), scale yStep = dstStride =
// ceil(128 / 2) = 64 over the requested 128-row tile.
// origin-based: the K start rides in kStartPosition = 256 / 32 = 8 with the source
// pointer at the tensor base, kStep = ceil(64 / 32) = 2 and the MX scale walks
// 32 K groups of the 64-row tail.
TEST(TileCopyL1ToL0BTlaTileViewTest, MxScaleTailK)
{
    AscendCCallLogger::Instance().Clear();

    using Element = float8_e4m3_t;
    using ElementScale = float8_e8m0_t;

    constexpr uint32_t K = 320U;
    constexpr uint32_t N = 128U;
    constexpr uint32_t TileK = 128U;
    constexpr uint32_t TileKIdx = 2U; // K start = 2 * 128 = 256, real extent = 64

    auto layoutSrc = tla::MakeLayout<Element, layout::nZ>(K, N);
    auto layoutScale = tla::MakeMxScaleLayout<ElementScale, layout::nN, true>(K, N);

    AscendC::LocalTensor<Element> l1Src;
    AscendC::LocalTensor<Element> l0bDst;
    AscendC::LocalTensor<ElementScale> l1Scale;

    auto srcFull = tla::MakeTensor(l1Src, layoutSrc, tla::MakeCoord(0U, 0U), Arch::PositionL1{});
    auto scaleFull = tla::MakeTensor(l1Scale, layoutScale, tla::MakeCoord(0U, 0U), Arch::PositionL1{});

    auto srcTile = tla::TileView(srcFull, tla::MakeCoord(TileKIdx, 0U), tla::MakeShape(TileK, N));
    // The dst L0B tile is derived from the cropped source view: its origin is the real
    // 64 rows and its base is the buffer start.
    auto dstTile = tla::MakeTensorLike<layout::nZ>(l0bDst, srcTile, Arch::PositionL0B{});
    auto scaleTile = tla::TileView(scaleFull, tla::MakeCoord(TileKIdx, 0U), tla::MakeShape(TileK, N));

    TileCopyTla<Arch::Ascend950, decltype(srcTile), decltype(dstTile)> copyL1ToL0B;
    copyL1ToL0B(dstTile, srcTile, scaleTile);

    const auto logs = AscendCCallLogger::Instance().GetLogs();
    ASSERT_EQ(logs.size(), 1U);
    const auto& log = logs.front();
    ASSERT_EQ(log.name, "LoadData");
    ASSERT_EQ(log.args.size(), 5U); // MX form: dst, src, scale, params, mxParams

    // The dst tile starts at its base and the src stays at its tensor base: the K start
    // rides in kStartPosition (256 / 32 = 8), not in the pointer.
    ASSERT_EQ(log.args[0].GetInstAddr(), static_cast<uintptr_t>(0U));
    ASSERT_EQ(log.args[1].GetInstAddr(), static_cast<uintptr_t>(0U));

    const auto* params = log.args[3].Value<AscendC::LoadData2DParamsV2>();
    ASSERT_NE(params, nullptr);
    ASSERT_EQ(static_cast<uint32_t>(params->mStartPosition), 0U);
    ASSERT_EQ(static_cast<uint32_t>(params->kStartPosition), 8U); // K start 256 / 32
    ASSERT_EQ(static_cast<uint32_t>(params->mStep), 8U);          // ceil(128 / 16)
    ASSERT_EQ(static_cast<uint32_t>(params->kStep), 2U);          // ceil(64 / 32), not ceil(128 / 32) = 4
    ASSERT_EQ(static_cast<uint32_t>(params->srcStride), 8U);
    ASSERT_EQ(static_cast<uint32_t>(params->dstStride), 8U);
    ASSERT_FALSE(params->ifTranspose);

    const auto* mx = log.args[4].Value<AscendC::LoadData2DMxParams>();
    ASSERT_NE(mx, nullptr);
    ASSERT_EQ(static_cast<uint32_t>(mx->xStartPosition), 0U);
    ASSERT_EQ(static_cast<uint32_t>(mx->yStartPosition), 128U);
    ASSERT_EQ(static_cast<uint32_t>(mx->xStep), 8U);
    ASSERT_EQ(static_cast<uint32_t>(mx->yStep), 32U); // ceil(64 / 2), not ceil(320 / 2) = 160
    ASSERT_EQ(static_cast<uint32_t>(mx->srcStride), 160U);
    ASSERT_EQ(static_cast<uint32_t>(mx->dstStride), 32U); // same as yStep, not 160
}

// Both axes cut at once, landing on the *aligned* branch: the view starts at
// (K, N) = (256, 256) and holds a 32 x 32 corner of the requested 128 x 128 tile. The real
// N extent 32 keeps N % ELE_NUM_PER_C0 == 0, so a single MX-form LoadData covers the tile,
// and both requested extents are fractal-rounded while the origin is not:
// shape()-based: the requested 128 x 128 tile reports ceil(128 / 16) = 8 K fractals and
// ceil(128 / 32) = 4 N blocks, i.e. 8 x 4 fractals over a tile that holds 2 x 1, and MX
// scale xStep 8 / yStep 64 where the corner holds 2 / 16.
// origin-based: mStep = ceil(32 / 16) = 2, kStep = ceil(32 / 32) = 1, MX scale xStep = 2,
// yStep = 16 and dstStride = 16.
TEST(TileCopyL1ToL0BTlaTileViewTest, MxScaleAlignedTailKN)
{
    AscendCCallLogger::Instance().Clear();

    using Element = float8_e4m3_t;
    using ElementScale = float8_e8m0_t;

    constexpr uint32_t K = 288U;
    constexpr uint32_t N = 288U;
    constexpr uint32_t TileK = 128U;
    constexpr uint32_t TileN = 128U;
    constexpr uint32_t TileKIdx = 2U; // K start = 2 * 128 = 256, real extent = 32
    constexpr uint32_t TileNIdx = 2U; // N start = 2 * 128 = 256, real extent = 32

    auto layoutSrc = tla::MakeLayout<Element, layout::zN>(K, N);
    auto layoutScale = tla::MakeMxScaleLayout<ElementScale, layout::nN, true>(K, N);

    AscendC::LocalTensor<Element> l1Src;
    AscendC::LocalTensor<Element> l0bDst;
    AscendC::LocalTensor<ElementScale> l1Scale;

    auto srcFull = tla::MakeTensor(l1Src, layoutSrc, tla::MakeCoord(0U, 0U), Arch::PositionL1{});
    auto scaleFull = tla::MakeTensor(l1Scale, layoutScale, tla::MakeCoord(0U, 0U), Arch::PositionL1{});

    auto srcTile = tla::TileView(srcFull, tla::MakeCoord(TileKIdx, TileNIdx), tla::MakeShape(TileK, TileN));
    // The dst L0B tile is laid out for the requested 128 x 128 tile but inherits the real
    // 32 x 32 origin from the view: the block allocates L0B for the whole tile and the copy
    // must transfer only what the tile holds.
    auto dstTile = tla::MakeTensorLike<layout::nZ>(
        l0bDst, srcTile, Arch::PositionL0B{}, tla::MakeLayout<Element, layout::nZ>(TileK, TileN));
    auto scaleTile = tla::TileView(scaleFull, tla::MakeCoord(TileKIdx, TileNIdx), tla::MakeShape(TileK, TileN));

    TileCopyTla<Arch::Ascend950, decltype(srcTile), decltype(dstTile)> copyL1ToL0B;
    copyL1ToL0B(dstTile, srcTile, scaleTile);

    const auto logs = AscendCCallLogger::Instance().GetLogs();
    ASSERT_EQ(logs.size(), 1U); // aligned path: a single MX-form LoadData for the whole tile
    const auto& log = logs.front();
    ASSERT_EQ(log.name, "LoadData");
    ASSERT_EQ(log.args.size(), 5U); // MX form: dst, src, scale, params, mxParams

    // Both tiles start at their own base; the K/N starts ride in mStartPosition/kStartPosition.
    ASSERT_EQ(log.args[0].GetInstAddr(), static_cast<uintptr_t>(0U));
    ASSERT_EQ(log.args[1].GetInstAddr(), static_cast<uintptr_t>(0U));

    const auto* params = log.args[3].Value<AscendC::LoadData2DParamsV2>();
    ASSERT_NE(params, nullptr);
    ASSERT_EQ(static_cast<uint32_t>(params->mStartPosition), 16U); // K start 256 / 16
    ASSERT_EQ(static_cast<uint32_t>(params->kStartPosition), 8U);  // N start 256 / 32
    ASSERT_EQ(static_cast<uint32_t>(params->mStep), 2U);           // ceil(32 / 16), not ceil(128 / 16) = 8
    ASSERT_EQ(static_cast<uint32_t>(params->kStep), 1U);           // ceil(32 / 32), not ceil(128 / 32) = 4
    ASSERT_EQ(static_cast<uint32_t>(params->srcStride), 18U);      // 288 * 32 / 512
    ASSERT_EQ(static_cast<uint32_t>(params->dstStride), 8U);       // 128 * 32 / 512
    ASSERT_TRUE(params->ifTranspose);

    const auto* mx = log.args[4].Value<AscendC::LoadData2DMxParams>();
    ASSERT_NE(mx, nullptr);
    ASSERT_EQ(static_cast<uint32_t>(mx->xStartPosition), 16U);  // N start 256 / 16
    ASSERT_EQ(static_cast<uint32_t>(mx->yStartPosition), 128U); // K start 256 / 2
    ASSERT_EQ(static_cast<uint32_t>(mx->xStep), 2U);            // ceil(32 / 16), not ceil(128 / 16) = 8
    ASSERT_EQ(static_cast<uint32_t>(mx->yStep), 16U);           // ceil(32 / 2), not ceil(128 / 2) = 64
    ASSERT_EQ(static_cast<uint32_t>(mx->srcStride), 144U);      // 288 * 16 / 32
    ASSERT_EQ(static_cast<uint32_t>(mx->dstStride), 16U);       // same as yStep, not 64
}

INSTANTIATE_TEST_SUITE_P(
    CopyL1ToL0BTlaAscend950, TileCopyL1ToL0BTlaAscend950Test,
    ::testing::Values(TestMatrixShape{128U, 256U}, TestMatrixShape{64U, 128U}));

#endif // CATLASS_ARCH == 3510
