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

#include "catlass/layout/vector.hpp"

using namespace Catlass;
using namespace Catlass::layout;

TEST(VectorLayoutTest, ConstructionOffsetAndTile)
{
    VectorLayout layout(17);
    EXPECT_EQ(layout.shape(0), 17u);
    EXPECT_EQ(layout.stride(0), 1);
    EXPECT_EQ(layout.GetOffset(MakeCoord(5u)), 5);

    auto tile = layout.GetTileLayout(MakeCoord(8u));
    EXPECT_EQ(tile.shape(0), 8u);
    EXPECT_EQ(tile.stride(0), 1);
}

TEST(VectorLayoutTest, MakeLayoutInUbRoundsUpToBlockElementCount)
{
    // 32B block: 8 floats, 16 uint16, 32 uint8.
    EXPECT_EQ(VectorLayout::MakeLayoutInUb<float>(MakeCoord(64u)).shape(0), 64u);
    EXPECT_EQ(VectorLayout::MakeLayoutInUb<float>(MakeCoord(65u)).shape(0), 72u);
    EXPECT_EQ(VectorLayout::MakeLayoutInUb<uint16_t>(MakeCoord(1u)).shape(0), 16u);
    EXPECT_EQ(VectorLayout::MakeLayoutInUb<uint16_t>(MakeCoord(17u)).shape(0), 32u);
    EXPECT_EQ(VectorLayout::MakeLayoutInUb<uint8_t>(MakeCoord(0u)).shape(0), 0u);
}
