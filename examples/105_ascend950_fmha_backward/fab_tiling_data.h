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

#ifndef CATLASS_EXAMPLES_105_ASCEND950_FAG_BACKWARD_TILING_DATA_H
#define CATLASS_EXAMPLES_105_ASCEND950_FAG_BACKWARD_TILING_DATA_H

#include <cstdint>

namespace Catlass::Gemm::Kernel {

constexpr uint32_t FAB_MAX_CORE_NUM = 64;
constexpr int64_t FAB_BLOCK_SIZE = 128;
constexpr int64_t FAB_OUTER_BLOCK = FAB_BLOCK_SIZE;
constexpr int64_t FAB_CHUNK_W_DEFAULT = 64;
constexpr int64_t FAB_OUTER_RATIO = FAB_OUTER_BLOCK / FAB_BLOCK_SIZE;
constexpr int64_t FAB_S1_INNER = FAB_BLOCK_SIZE;
constexpr int64_t FAB_S2_INNER = FAB_BLOCK_SIZE;
constexpr uint64_t FAB_GM_ALIGN = 512;

constexpr uint32_t FAB_NO_MASK = 0;
constexpr uint32_t FAB_BAND_LEFT_UP_CAUSAL = 8;

class FABInputParams {
public:
    int64_t batch;
    int64_t qHeads;
    int64_t kvHeads;
    int64_t gqa;
    int64_t totalQ;
    int64_t totalKv;
    int64_t headSize;
    float scaleValue;
    float maskMinValue;
    uint32_t maskType;
    uint32_t headSizeGroup;

    uint64_t dqWorkSpaceOffset;
    uint64_t dkWorkSpaceOffset;
    uint64_t dvWorkSpaceOffset;
    uint64_t workSpaceSize;
    uint64_t dkPartRows;
};

class FABMultiCoreParams {
public:
    int32_t coreNum;
    int64_t totalS2Blocks;
    int64_t totalValidBlocks;
    int64_t flatStride;
    int64_t chunkW;
    int64_t totalTasks;
    int64_t chunkOrder;
    int64_t chunkAlign;

    int64_t blockStartIdx[FAB_MAX_CORE_NUM + 1];
    int64_t blockEndIdx[FAB_MAX_CORE_NUM + 1];

    int64_t bnAxisStartIdx[FAB_MAX_CORE_NUM + 1];
    int64_t sparseStartIdx[FAB_MAX_CORE_NUM + 1];
};

class FABTilingData {
public:
    FABInputParams inputParams;
    FABMultiCoreParams multiCoreParams;
};

} // namespace Catlass::Gemm::Kernel

#endif
