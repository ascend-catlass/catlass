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

#include "catlass/gemm/tile/copy_l1_to_l0a.hpp"
#include "stub/ascendc_logger.h"

#include "catlass/gemm/tile/common/helper.hpp"
#include "catlass/gemm/tile/common/shape.hpp"

#if defined(CATLASS_ARCH) && CATLASS_ARCH == 3510

using namespace Catlass;
using namespace Catlass::Gemm::Tile;
using namespace Catlass::Test;
using namespace Catlass::Test::Helper;

class TileCopyL1ToL0ATlaAscend950Test : public TileCopyTlaTest, public testing::WithParamInterface<TestMatrixShape> {
protected:
    void SetUp() override
    {
        AscendCTest::SetUp();
    }

    template <class Element, bool isSrcTrans = false, bool isDstTrans = false>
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

using L1ToL0A950CoordZero = tla::Coord<uint32_t, uint32_t>;
template <class Element, class LayoutSrc>
using L1ToL0A950TensorSrc =
    tla::Tensor<AscendC::LocalTensor<Element>, LayoutSrc, L1ToL0A950CoordZero, AscendC::TPosition::A1>;
template <class Element, class LayoutDst>
using L1ToL0A950TensorDst =
    tla::Tensor<AscendC::LocalTensor<Element>, LayoutDst, L1ToL0A950CoordZero, AscendC::TPosition::A2>;

// ============================================================================
// Testsuite from **zN**
// ============================================================================

// Data-path: zN (L1) → zN (L0A)
// Element-type: half
// Speciality: Basic (TLA single LoadData, no transpose)
TEST_P(TileCopyL1ToL0ATlaAscend950Test, zNTozNTestBasic)
{
    using Element = half;
    using LayoutSrcTag = layout::zN;
    using LayoutDstTag = layout::zN;
    using LayoutSrc = detail::TagToLayout_t<Element, LayoutSrcTag>;
    using LayoutDst = detail::TagToLayout_t<Element, LayoutDstTag>;
    constexpr uint32_t ELE_NUM_PER_FRACTAL = BytesToBits(BYTE_PER_FRACTAL) / SizeOfBits<Element>::value;

    AscendC::LocalTensor<Element> l1Src;
    AscendC::LocalTensor<Element> l0aDst;

    setShape<Element>();
    auto layoutSrc = tla::MakeLayout<Element, LayoutSrcTag>(_row, _col);
    auto layoutDst = tla::MakeLayout<Element, LayoutDstTag>(_dst_row, _dst_col);
    L1ToL0A950TensorSrc<Element, LayoutSrc> tensorL1(l1Src, layoutSrc, tla::MakeCoord(0U, 0U));
    L1ToL0A950TensorDst<Element, LayoutDst> tensorL0A(l0aDst, layoutDst, tla::MakeCoord(0U, 0U));

    TileCopyTla<Arch::Ascend950, decltype(tensorL1), decltype(tensorL0A)> copyL1ToL0A;
    copyL1ToL0A(tensorL0A, tensorL1);

    auto logs = AscendCCallLogger::Instance().GetLogs();
    ASSERT_EQ(logs.size(), 1);
    const auto& logTileCopy = logs[0];
    BaseCheck<Element>(logTileCopy);
    ASSERT_EQ(logTileCopy.GetArgsAt(0).GetInstAddr(), l0aDst.GetAddr());
    ASSERT_EQ(logTileCopy.GetArgsAt(1).GetInstAddr(), l1Src.GetAddr());

    const auto* loadDataArg = logTileCopy.GetArgsAt(2).Value<AscendC::LoadData2DParamsV2>();
    ASSERT_EQ(loadDataArg->mStartPosition, _0);
    ASSERT_EQ(loadDataArg->kStartPosition, _0);
    ASSERT_EQ(loadDataArg->mStep, _dst_row_by_fractal);
    ASSERT_EQ(loadDataArg->kStep, _dst_cols_by_fractal);
    ASSERT_EQ(loadDataArg->srcStride, _row_round * GetEleNumPerC0<Element>() / ELE_NUM_PER_FRACTAL);
    ASSERT_EQ(loadDataArg->dstStride, _dst_row_round * GetEleNumPerC0<Element>() / ELE_NUM_PER_FRACTAL);
    ASSERT_EQ(loadDataArg->ifTranspose, false);
    ASSERT_EQ(loadDataArg->sid, _0);
}

// ============================================================================
// Testsuite from **nZ**
// ============================================================================

// Data-path: nZ (L1) → zN (L0A)
// Element-type: half
// Speciality: Half (TLA single LoadData with ifTranspose enabled)
TEST_P(TileCopyL1ToL0ATlaAscend950Test, nZTozNTestHalf)
{
    using Element = half;
    using LayoutSrcTag = layout::nZ;
    using LayoutDstTag = layout::zN;
    using LayoutSrc = detail::TagToLayout_t<Element, LayoutSrcTag>;
    using LayoutDst = detail::TagToLayout_t<Element, LayoutDstTag>;
    constexpr uint32_t ELE_NUM_PER_FRACTAL = BytesToBits(BYTE_PER_FRACTAL) / SizeOfBits<Element>::value;

    AscendC::LocalTensor<Element> l1Src;
    AscendC::LocalTensor<Element> l0aDst;

    setShape<Element, true, false>();
    auto layoutSrc = tla::MakeLayout<Element, LayoutSrcTag>(_row, _col);
    auto layoutDst = tla::MakeLayout<Element, LayoutDstTag>(_dst_row, _dst_col);
    L1ToL0A950TensorSrc<Element, LayoutSrc> tensorL1(l1Src, layoutSrc, tla::MakeCoord(0U, 0U));
    L1ToL0A950TensorDst<Element, LayoutDst> tensorL0A(l0aDst, layoutDst, tla::MakeCoord(0U, 0U));

    TileCopyTla<Arch::Ascend950, decltype(tensorL1), decltype(tensorL0A)> copyL1ToL0A;
    copyL1ToL0A(tensorL0A, tensorL1);

    auto logs = AscendCCallLogger::Instance().GetLogs();
    ASSERT_EQ(logs.size(), 1);
    const auto& logTileCopy = logs[0];
    BaseCheck<Element>(logTileCopy);
    ASSERT_EQ(logTileCopy.GetArgsAt(0).GetInstAddr(), l0aDst.GetAddr());
    ASSERT_EQ(logTileCopy.GetArgsAt(1).GetInstAddr(), l1Src.GetAddr());

    const auto* loadDataArg = logTileCopy.GetArgsAt(2).Value<AscendC::LoadData2DParamsV2>();
    ASSERT_EQ(loadDataArg->mStartPosition, _0);
    ASSERT_EQ(loadDataArg->kStartPosition, _0);
    ASSERT_EQ(loadDataArg->mStep, _dst_cols_by_fractal);
    ASSERT_EQ(loadDataArg->kStep, _dst_row_by_fractal);
    ASSERT_EQ(loadDataArg->srcStride, _col_round * GetEleNumPerC0<Element>() / ELE_NUM_PER_FRACTAL);
    ASSERT_EQ(loadDataArg->dstStride, _dst_row_round * GetEleNumPerC0<Element>() / ELE_NUM_PER_FRACTAL);
    ASSERT_EQ(loadDataArg->ifTranspose, true);
    ASSERT_EQ(loadDataArg->sid, _0);
}

// Data-path: nZ (L1) → zN (L0A)
// Element-type: no-except (float)
// Speciality: Float (TLA single LoadData transpose, float kStep rounded up to even)
TEST_P(TileCopyL1ToL0ATlaAscend950Test, nZTozNTestFloat)
{
    using Element = float;
    using LayoutSrcTag = layout::nZ;
    using LayoutDstTag = layout::zN;
    using LayoutSrc = detail::TagToLayout_t<Element, LayoutSrcTag>;
    using LayoutDst = detail::TagToLayout_t<Element, LayoutDstTag>;
    constexpr uint32_t ELE_NUM_PER_FRACTAL = BytesToBits(BYTE_PER_FRACTAL) / SizeOfBits<Element>::value;

    AscendC::LocalTensor<Element> l1Src;
    AscendC::LocalTensor<Element> l0aDst;

    setShape<Element, true, false>();
    auto layoutSrc = tla::MakeLayout<Element, LayoutSrcTag>(_row, _col);
    auto layoutDst = tla::MakeLayout<Element, LayoutDstTag>(_dst_row, _dst_col);
    L1ToL0A950TensorSrc<Element, LayoutSrc> tensorL1(l1Src, layoutSrc, tla::MakeCoord(0U, 0U));
    L1ToL0A950TensorDst<Element, LayoutDst> tensorL0A(l0aDst, layoutDst, tla::MakeCoord(0U, 0U));

    TileCopyTla<Arch::Ascend950, decltype(tensorL1), decltype(tensorL0A)> copyL1ToL0A;
    copyL1ToL0A(tensorL0A, tensorL1);

    auto logs = AscendCCallLogger::Instance().GetLogs();
    ASSERT_EQ(logs.size(), 1);
    const auto& logTileCopy = logs[0];
    BaseCheck<Element>(logTileCopy);
    ASSERT_EQ(logTileCopy.GetArgsAt(0).GetInstAddr(), l0aDst.GetAddr());
    ASSERT_EQ(logTileCopy.GetArgsAt(1).GetInstAddr(), l1Src.GetAddr());

    const auto* loadDataArg = logTileCopy.GetArgsAt(2).Value<AscendC::LoadData2DParamsV2>();
    ASSERT_EQ(loadDataArg->mStartPosition, _0);
    ASSERT_EQ(loadDataArg->kStartPosition, _0);
    ASSERT_EQ(loadDataArg->mStep, _cols_by_fractal);
    ASSERT_EQ(loadDataArg->kStep, RoundUp<2>(_rows_by_fractal));
    ASSERT_EQ(loadDataArg->srcStride, _col_round * GetEleNumPerC0<Element>() / ELE_NUM_PER_FRACTAL);
    ASSERT_EQ(loadDataArg->dstStride, _dst_row_round * GetEleNumPerC0<Element>() / ELE_NUM_PER_FRACTAL);
    ASSERT_EQ(loadDataArg->ifTranspose, true);
    ASSERT_EQ(loadDataArg->sid, _0);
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

// A is cut in K only: the view starts at K = 256 and holds 64 of the requested 128
// columns, M is a full 128 rows. The dst L0A tile is derived from the already-cropped
// source view (MakeTensorLike), as the block does, so its base is the buffer start and
// its origin is the real 64-column extent.
// shape()-based: mStep = ceil(128 / 16) = 8, MX scale yStep = dstStride =
// ceil(128 / 2) = 64 over the requested 128-column tile.
// origin-based: mStartPosition = 256 / 16 = 16, mStep = ceil(64 / 16) = 4 and
// the MX scale walks 32 K groups of the 64-column tail.
TEST(TileCopyL1ToL0ATlaTileViewTest, MxScaleTailK)
{
    AscendCCallLogger::Instance().Clear();

    using Element = float8_e4m3_t;
    using ElementScale = float8_e8m0_t;

    constexpr uint32_t M = 128U;
    constexpr uint32_t K = 320U;
    constexpr uint32_t TileK = 128U;
    constexpr uint32_t TileKIdx = 2U; // K start = 2 * 128 = 256, real extent = 64

    auto layoutSrc = tla::MakeLayout<Element, layout::nZ>(M, K);
    auto layoutScale = tla::MakeMxScaleLayout<ElementScale, layout::zZ, false>(M, K);

    AscendC::LocalTensor<Element> l1Src;
    AscendC::LocalTensor<Element> l0aDst;
    AscendC::LocalTensor<ElementScale> l1Scale;

    auto srcFull = tla::MakeTensor(l1Src, layoutSrc, tla::MakeCoord(0U, 0U), Arch::PositionL1{});
    auto scaleFull = tla::MakeTensor(l1Scale, layoutScale, tla::MakeCoord(0U, 0U), Arch::PositionL1{});

    auto srcTile = tla::TileView(srcFull, tla::MakeCoord(0U, TileKIdx), tla::MakeShape(M, TileK));
    // The dst L0A tile is derived from the cropped source view, never from a full L1
    // tensor: it carries the extent this tile really holds, not a second tile view.
    auto dstTile = tla::MakeTensorLike<layout::zN>(l0aDst, srcTile, Arch::PositionL0A{});
    auto scaleTile = tla::TileView(scaleFull, tla::MakeCoord(0U, TileKIdx), tla::MakeShape(M, TileK));

    TileCopyTla<Arch::Ascend950, decltype(srcTile), decltype(dstTile)> copyL1ToL0A;
    copyL1ToL0A(dstTile, srcTile, scaleTile);

    const auto logs = AscendCCallLogger::Instance().GetLogs();
    ASSERT_EQ(logs.size(), 1U);
    const auto& log = logs.front();
    ASSERT_EQ(log.name, "LoadData");
    ASSERT_EQ(log.args.size(), 5U); // MX form: dst, src, scale, params, mxParams

    // Both tiles start at their own base; the K start rides in mStartPosition:
    // 256 / 16 = 16.
    ASSERT_EQ(log.args[0].GetInstAddr(), static_cast<uintptr_t>(0U));
    ASSERT_EQ(log.args[1].GetInstAddr(), static_cast<uintptr_t>(0U));

    const auto* params = log.args[3].Value<AscendC::LoadData2DParamsV2>();
    ASSERT_NE(params, nullptr);
    ASSERT_EQ(static_cast<uint32_t>(params->mStartPosition), 16U); // K start 256 / 16
    ASSERT_EQ(static_cast<uint32_t>(params->kStartPosition), 0U);
    ASSERT_EQ(static_cast<uint32_t>(params->mStep), 4U); // ceil(64 / 16), not ceil(128 / 16) = 8
    ASSERT_EQ(static_cast<uint32_t>(params->kStep), 4U); // ceil(128 / 32)
    ASSERT_EQ(static_cast<uint32_t>(params->srcStride), 20U);
    ASSERT_EQ(static_cast<uint32_t>(params->dstStride), 8U);
    ASSERT_TRUE(params->ifTranspose);

    const auto* mx = log.args[4].Value<AscendC::LoadData2DMxParams>();
    ASSERT_NE(mx, nullptr);
    ASSERT_EQ(static_cast<uint32_t>(mx->xStartPosition), 0U);
    ASSERT_EQ(static_cast<uint32_t>(mx->yStartPosition), 128U);
    ASSERT_EQ(static_cast<uint32_t>(mx->xStep), 8U);
    ASSERT_EQ(static_cast<uint32_t>(mx->yStep), 32U); // ceil(64 / 2), not ceil(320 / 2) = 160
    ASSERT_EQ(static_cast<uint32_t>(mx->srcStride), 160U);
    ASSERT_EQ(static_cast<uint32_t>(mx->dstStride), 32U); // same as yStep, not 160
}

// A is cut in M: the view starts at M = 128 and holds 120 of the requested 128 rows, K
// is a full 320. The fractal-rounded extent RoundUp<16>(120) = 128 is a multiple of
// ELE_NUM_PER_C0 (32), so the MX transposed branch takes the aligned single-LoadData
// path and transfers the real origin extent: mStep = ceil(320 / 16) = 20, kStep =
// ceil(120 / 32) = 4, and the MX scale xStep = ceil(120 / 16) = 8 with yStep = dstStride
// = ceil(320 / 2) = 160.
TEST(TileCopyL1ToL0ATlaTileViewTest, MxScaleTailM)
{
    AscendCCallLogger::Instance().Clear();

    using Element = float8_e4m3_t;
    using ElementScale = float8_e8m0_t;

    constexpr uint32_t M = 248U;
    constexpr uint32_t K = 320U;
    constexpr uint32_t TileM = 128U;
    constexpr uint32_t TileMIdx = 1U; // M start = 1 * 128 = 128, real extent = 120

    auto layoutSrc = tla::MakeLayout<Element, layout::nZ>(M, K);
    auto layoutScale = tla::MakeMxScaleLayout<ElementScale, layout::zZ, false>(M, K);

    AscendC::LocalTensor<Element> l1Src;
    AscendC::LocalTensor<Element> l0aDst;
    AscendC::LocalTensor<ElementScale> l1Scale;

    auto srcFull = tla::MakeTensor(l1Src, layoutSrc, tla::MakeCoord(0U, 0U), Arch::PositionL1{});
    auto scaleFull = tla::MakeTensor(l1Scale, layoutScale, tla::MakeCoord(0U, 0U), Arch::PositionL1{});

    auto srcTile = tla::TileView(srcFull, tla::MakeCoord(TileMIdx, 0U), tla::MakeShape(TileM, K));
    // The dst L0A tile is derived from the cropped source view: its origin is the real
    // 120 rows, its shape only rounds that up to the fractal granularity.
    auto dstTile = tla::MakeTensorLike<layout::zN>(l0aDst, srcTile, Arch::PositionL0A{});
    auto scaleTile = tla::TileView(scaleFull, tla::MakeCoord(TileMIdx, 0U), tla::MakeShape(TileM, K));

    TileCopyTla<Arch::Ascend950, decltype(srcTile), decltype(dstTile)> copyL1ToL0A;
    copyL1ToL0A(dstTile, srcTile, scaleTile);

    const auto logs = AscendCCallLogger::Instance().GetLogs();
    ASSERT_EQ(logs.size(), 1U);
    const auto& log = logs.front();
    ASSERT_EQ(log.name, "LoadData");
    ASSERT_EQ(log.args.size(), 5U); // MX form: dst, src, scale, params, mxParams

    // Both tiles start at their own base; the M/K starts ride in mStartPosition/kStartPosition.
    ASSERT_EQ(log.args[0].GetInstAddr(), static_cast<uintptr_t>(0U));
    ASSERT_EQ(log.args[1].GetInstAddr(), static_cast<uintptr_t>(0U));

    const auto* params = log.args[3].Value<AscendC::LoadData2DParamsV2>();
    ASSERT_NE(params, nullptr);
    ASSERT_EQ(static_cast<uint32_t>(params->mStartPosition), 0U);
    ASSERT_EQ(static_cast<uint32_t>(params->kStartPosition), 4U); // M start 128 / 32
    ASSERT_EQ(static_cast<uint32_t>(params->mStep), 20U);         // ceil(320 / 16)
    ASSERT_EQ(static_cast<uint32_t>(params->kStep), 4U);          // ceil(120 / 32)
    ASSERT_EQ(static_cast<uint32_t>(params->srcStride), 20U);
    ASSERT_EQ(static_cast<uint32_t>(params->dstStride), 8U);
    ASSERT_TRUE(params->ifTranspose);

    const auto* mx = log.args[4].Value<AscendC::LoadData2DMxParams>();
    ASSERT_NE(mx, nullptr);
    ASSERT_EQ(static_cast<uint32_t>(mx->xStartPosition), 8U); // M start 128 / 16
    ASSERT_EQ(static_cast<uint32_t>(mx->yStartPosition), 0U);
    ASSERT_EQ(static_cast<uint32_t>(mx->xStep), 8U);   // ceil(120 / 16)
    ASSERT_EQ(static_cast<uint32_t>(mx->yStep), 160U); // ceil(320 / 2)
    ASSERT_EQ(static_cast<uint32_t>(mx->srcStride), 160U);
    ASSERT_EQ(static_cast<uint32_t>(mx->dstStride), 160U);
}

// Same M tail with 112 real rows: RoundUp<16>(112) = 112 is not a multiple of
// ELE_NUM_PER_C0 (32), so the MX transposed branch takes the K-blocked path: 10 LoadData
// calls of 32 K elements each, mStep = 2, kStartPosition = M start 128 / 32 = 4, kStep =
// ceil(112 / 32) = 4, and one load_cbuf_to_ca_mx with xStep = ceil(112 / 16) = 7 and
// yStep = dstStride = 160.
TEST(TileCopyL1ToL0ATlaTileViewTest, MxScaleTailMNonAligned)
{
    AscendCCallLogger::Instance().Clear();

    using Element = float8_e4m3_t;
    using ElementScale = float8_e8m0_t;

    constexpr uint32_t M = 240U;
    constexpr uint32_t K = 320U;
    constexpr uint32_t TileM = 128U;
    constexpr uint32_t TileMIdx = 1U; // M start = 1 * 128 = 128, real extent = 112
    constexpr uint32_t KBlocks = 10U; // ceil(320 / 32)

    auto layoutSrc = tla::MakeLayout<Element, layout::nZ>(M, K);
    auto layoutScale = tla::MakeMxScaleLayout<ElementScale, layout::zZ, false>(M, K);

    AscendC::LocalTensor<Element> l1Src;
    AscendC::LocalTensor<Element> l0aDst;
    AscendC::LocalTensor<ElementScale> l1Scale;

    auto srcFull = tla::MakeTensor(l1Src, layoutSrc, tla::MakeCoord(0U, 0U), Arch::PositionL1{});
    auto scaleFull = tla::MakeTensor(l1Scale, layoutScale, tla::MakeCoord(0U, 0U), Arch::PositionL1{});

    auto srcTile = tla::TileView(srcFull, tla::MakeCoord(TileMIdx, 0U), tla::MakeShape(TileM, K));
    auto dstTile = tla::MakeTensorLike<layout::zN>(l0aDst, srcTile, Arch::PositionL0A{});
    auto scaleTile = tla::TileView(scaleFull, tla::MakeCoord(TileMIdx, 0U), tla::MakeShape(TileM, K));

    TileCopyTla<Arch::Ascend950, decltype(srcTile), decltype(dstTile)> copyL1ToL0A;
    copyL1ToL0A(dstTile, srcTile, scaleTile);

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
        ASSERT_EQ(static_cast<uint32_t>(params->kStartPosition), 4U); // M start 128 / 32
        ASSERT_EQ(static_cast<uint32_t>(params->mStep), 2U);
        ASSERT_EQ(static_cast<uint32_t>(params->kStep), 4U); // ceil(112 / 32)
        ASSERT_EQ(static_cast<uint32_t>(params->srcStride), 20U);
        ASSERT_EQ(static_cast<uint32_t>(params->dstStride), 7U);
        ASSERT_TRUE(params->ifTranspose);
    }

    const auto& mxLog = logs.back();
    ASSERT_EQ(mxLog.name, "load_cbuf_to_ca_mx");
    ASSERT_EQ(mxLog.args.size(), 8U);
    ASSERT_EQ(*mxLog.args[0].Value<uint64_t>(), 0U); // dst tile starts at its base
    ASSERT_EQ(*mxLog.args[2].Value<uint16_t>(), 8U); // M start 128 / 16
    ASSERT_EQ(*mxLog.args[3].Value<uint16_t>(), 0U);
    ASSERT_EQ(static_cast<uint32_t>(*mxLog.args[4].Value<uint8_t>()), 7U); // ceil(112 / 16)
    ASSERT_EQ(static_cast<uint32_t>(*mxLog.args[5].Value<uint8_t>()), 160U);
    ASSERT_EQ(*mxLog.args[6].Value<uint16_t>(), 160U);
    ASSERT_EQ(*mxLog.args[7].Value<uint16_t>(), 160U);
}

// Both axes are cut at once, and the dst tile keeps the requested 128 x 128 shape while carrying
// the real 112 x 64 origin: this is the only construction that reaches the zN -> zN MX branch
// with an over-stated shape. 112 % 32 != 0 but the fractal-rounded shape is a clean multiple, so
// shape()-based stepping reports ceil(128 / 16) = 8 and ceil(128 / 32) = 4 fractals where the tile
// holds 7 and 2, and the MX scale reports xStep 8 / yStep 64 instead of 7 / 32.
TEST(TileCopyL1ToL0ATlaTileViewTest, MxScaleTailMK)
{
    AscendCCallLogger::Instance().Clear();

    using Element = float8_e4m3_t;
    using ElementScale = float8_e8m0_t;

    constexpr uint32_t M = 240U;
    constexpr uint32_t K = 320U;
    constexpr uint32_t TileM = 128U;
    constexpr uint32_t TileK = 128U;
    constexpr uint32_t TileMIdx = 1U; // M start = 1 * 128 = 128, real extent = 112
    constexpr uint32_t TileKIdx = 2U; // K start = 2 * 128 = 256, real extent = 64

    auto layoutSrc = tla::MakeLayout<Element, layout::zN>(M, K);
    auto layoutScale = tla::MakeMxScaleLayout<ElementScale, layout::zZ, false>(M, K);

    AscendC::LocalTensor<Element> l1Src;
    AscendC::LocalTensor<Element> l0aDst;
    AscendC::LocalTensor<ElementScale> l1Scale;

    auto srcFull = tla::MakeTensor(l1Src, layoutSrc, tla::MakeCoord(0U, 0U), Arch::PositionL1{});
    auto scaleFull = tla::MakeTensor(l1Scale, layoutScale, tla::MakeCoord(0U, 0U), Arch::PositionL1{});

    auto srcTile = tla::TileView(srcFull, tla::MakeCoord(TileMIdx, TileKIdx), tla::MakeShape(TileM, TileK));
    // The dst L0A tile is laid out for the requested 128 x 128 tile but inherits the real 112 x 64
    // origin from the view: shape and origin disagree, exactly what the copy must not conflate.
    auto dstTile = tla::MakeTensorLike<layout::zN>(
        l0aDst, srcTile, Arch::PositionL0A{}, tla::MakeLayout<Element, layout::zN>(TileM, TileK));
    auto scaleTile = tla::TileView(scaleFull, tla::MakeCoord(TileMIdx, TileKIdx), tla::MakeShape(TileM, TileK));

    TileCopyTla<Arch::Ascend950, decltype(srcTile), decltype(dstTile)> copyL1ToL0A;
    copyL1ToL0A(dstTile, srcTile, scaleTile);

    const auto logs = AscendCCallLogger::Instance().GetLogs();
    ASSERT_EQ(logs.size(), 1U);
    const auto& log = logs.front();
    ASSERT_EQ(log.name, "LoadData");
    ASSERT_EQ(log.args.size(), 5U); // MX form: dst, src, scale, params, mxParams

    // Both tiles start at their own base; the M/K starts ride in mStartPosition/kStartPosition.
    ASSERT_EQ(log.args[0].GetInstAddr(), static_cast<uintptr_t>(0U));
    ASSERT_EQ(log.args[1].GetInstAddr(), static_cast<uintptr_t>(0U));

    const auto* params = log.args[3].Value<AscendC::LoadData2DParamsV2>();
    ASSERT_NE(params, nullptr);
    ASSERT_EQ(static_cast<uint32_t>(params->mStartPosition), 8U); // M start 128 / 16
    ASSERT_EQ(static_cast<uint32_t>(params->kStartPosition), 8U); // K start 256 / 32
    ASSERT_EQ(static_cast<uint32_t>(params->mStep), 7U);          // ceil(112 / 16), not ceil(128 / 16) = 8
    ASSERT_EQ(static_cast<uint32_t>(params->kStep), 2U);          // ceil(64 / 32), not ceil(128 / 32) = 4
    ASSERT_EQ(static_cast<uint32_t>(params->srcStride), 15U);     // 240 * 32 / 512
    ASSERT_EQ(static_cast<uint32_t>(params->dstStride), 8U);      // 4096 / 512
    ASSERT_FALSE(params->ifTranspose);

    const auto* mx = log.args[4].Value<AscendC::LoadData2DMxParams>();
    ASSERT_NE(mx, nullptr);
    ASSERT_EQ(static_cast<uint32_t>(mx->xStartPosition), 8U);   // M start 128 / 16
    ASSERT_EQ(static_cast<uint32_t>(mx->yStartPosition), 128U); // K start 256 / 2
    ASSERT_EQ(static_cast<uint32_t>(mx->xStep), 7U);            // ceil(112 / 16), not ceil(128 / 16) = 8
    ASSERT_EQ(static_cast<uint32_t>(mx->yStep), 32U);           // ceil(64 / 2), not ceil(128 / 2) = 64
    ASSERT_EQ(static_cast<uint32_t>(mx->srcStride), 160U);      // 5120 / 32
    ASSERT_EQ(static_cast<uint32_t>(mx->dstStride), 32U);       // same as yStep, not 64
}

INSTANTIATE_TEST_SUITE_P(
    CopyL1ToL0ATlaAscend950, TileCopyL1ToL0ATlaAscend950Test,
    ::testing::Values(TestMatrixShape{128U, 256U}, TestMatrixShape{64U, 128U}));

#endif // CATLASS_ARCH == 3510
