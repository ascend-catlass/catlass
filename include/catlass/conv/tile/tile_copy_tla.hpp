/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_CONV_TILE_TILE_COPY_TLA_HPP
#define CATLASS_CONV_TILE_TILE_COPY_TLA_HPP

#include "catlass/catlass.hpp"
#include "catlass/layout/layout.hpp"
#include "tla/tensor.hpp"

namespace Catlass::Conv::Tile {

/// Tensor-based dispatch with explicit semantic layout tags, matching GEMM's
/// TileCopyTlaExt convention. Memory positions and element types come from tensors.
template <class ArchTag, class TensorSrc, class TensorDst, class LayoutTagSrc, class LayoutTagDst>
struct TileCopyTlaExt {
    static_assert(DEPENDENT_FALSE<ArchTag>, "Unsupported convolution TLA copy.");
};

} // namespace Catlass::Conv::Tile
#endif
