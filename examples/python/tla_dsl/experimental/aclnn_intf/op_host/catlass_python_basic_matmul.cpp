// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include <algorithm>
#include <cstddef>
#include <limits>

#include "../op_kernel/catlass_python_basic_matmul_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr uint64_t kTileM = 256;
constexpr uint64_t kTileN = 256;
constexpr int64_t kMaxDimension = std::numeric_limits<int32_t>::max();

bool IsMatrix(const gert::Shape* shape, bool allowUnknown)
{
    if (shape == nullptr || shape->GetDimNum() != 2) {
        return false;
    }
    for (size_t axis = 0; axis < 2; ++axis) {
        const auto dimension = shape->GetDim(axis);
        if (allowUnknown && dimension == -1) {
            continue;
        }
        if (dimension <= 0 || dimension > kMaxDimension) {
            return false;
        }
    }
    return true;
}

static_assert(
    sizeof(CatlassPythonBasicMatmulTilingData) == 12, "Update compile_kernel.py opParaSize when changing tiling");
static_assert(
    offsetof(CatlassPythonBasicMatmulTilingData, m) == 0 && offsetof(CatlassPythonBasicMatmulTilingData, n) == 4 &&
        offsetof(CatlassPythonBasicMatmulTilingData, k) == 8,
    "Update the device tiling loads when changing field order");
} // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    const auto* a = context->GetInputShape(0);
    const auto* b = context->GetInputShape(1);
    const auto* c = context->GetOutputShape(0);
    if (a == nullptr || b == nullptr || c == nullptr || !IsMatrix(&a->GetStorageShape(), false) ||
        !IsMatrix(&b->GetStorageShape(), false) || !IsMatrix(&c->GetStorageShape(), false)) {
        return ge::GRAPH_FAILED;
    }
    const auto& shapeA = a->GetStorageShape();
    const auto& shapeB = b->GetStorageShape();
    const auto& shapeC = c->GetStorageShape();
    const int64_t m = shapeA.GetDim(0);
    const int64_t k = shapeA.GetDim(1);
    const int64_t n = shapeB.GetDim(1);
    if (k != shapeB.GetDim(0) || shapeC.GetDim(0) != m || shapeC.GetDim(1) != n) {
        return ge::GRAPH_FAILED;
    }
    auto* tiling = context->GetTilingData<CatlassPythonBasicMatmulTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (tiling == nullptr || workspace == nullptr || context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const uint32_t coreCount = platform.GetCoreNumAic();
    if (coreCount == 0) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t tiles =
        ((static_cast<uint64_t>(m) + kTileM - 1) / kTileM) * ((static_cast<uint64_t>(n) + kTileN - 1) / kTileN);
    const auto blockDim = static_cast<uint32_t>(std::min<uint64_t>(tiles, coreCount));
    // tla.range uses an Int32 induction variable, including its final increment.
    if (tiles + blockDim - 1 > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return ge::GRAPH_FAILED;
    }
    tiling->m = static_cast<int32_t>(m);
    tiling->n = static_cast<int32_t>(n);
    tiling->k = static_cast<int32_t>(k);
    context->SetBlockDim(blockDim);
    context->SetTilingKey(1);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext* context)
{
    const auto* a = context->GetInputShape(0);
    const auto* b = context->GetInputShape(1);
    auto* c = context->GetOutputShape(0);
    if (!IsMatrix(a, true) || !IsMatrix(b, true) || c == nullptr) {
        return GRAPH_FAILED;
    }
    const auto kA = a->GetDim(1);
    const auto kB = b->GetDim(0);
    if (kA != -1 && kB != -1 && kA != kB) {
        return GRAPH_FAILED;
    }
    c->SetDimNum(2);
    c->SetDim(0, a->GetDim(0));
    c->SetDim(1, b->GetDim(1));
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context->GetInputDataType(0) != DT_FLOAT16 || context->GetInputDataType(1) != DT_FLOAT16) {
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(0, DT_FLOAT16);
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class CatlassPythonBasicMatmul : public OpDef {
public:
    explicit CatlassPythonBasicMatmul(const char* name) : OpDef(name)
    {
        this->Input("a")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("b")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("c")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc).AddConfig("ascend950");
    }
};

OP_ADD(CatlassPythonBasicMatmul);
} // namespace ops
