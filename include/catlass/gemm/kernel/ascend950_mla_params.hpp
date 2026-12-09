/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_GEMM_KERNEL_ASCEND950_MLA_PARAMS_HPP
#define CATLASS_GEMM_KERNEL_ASCEND950_MLA_PARAMS_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "catlass/detail/macros.hpp"

namespace Catlass::Gemm::Kernel::Mla {

// Compile-time policy: 32 heads per task, 128 tokens per tile, 2048 tokens per KV partition.
// Runtime preparation below packs dimensions, offsets and task counts only.
constexpr uint32_t kHeadTile = 32;
constexpr uint32_t kPageSize = 128;
constexpr uint32_t kKvPartition = 2048;
constexpr uint32_t kLatent = 512;
constexpr uint32_t kRope = 64;
// 1 / sqrt(kLatent + kRope), shared by standalone and PyTorch metadata.
constexpr float kSoftmaxScale = 1.0f / 24.0f;
constexpr uint32_t kMaxKvLength = 16384;
constexpr uint32_t kMaxKvSplits = kMaxKvLength / kKvPartition;
constexpr uint32_t kWorkspaceElementsPerCore = 65536;

// The fixed header ends with batch + 1 task-prefix entries. Keep reserved words
// explicit so changes to the layout are visible on both sides of the ABI.
enum MetadataIndex : uint32_t
{
    TILING_BATCH = 0,
    TILING_NUMHEADS,
    TILING_HEADDIM,
    TILING_NUMBLOKS,
    TILING_BLOCKSIZE,
    TILING_MAXBLOCKS,
    TILING_TOR,
    TILING_KVHEADS,
    TILING_HEADSIZE,
    TILING_PARASIZE,
    TILING_HEAD_SPLIT_SIZE,
    TILING_HEAD_SPLIT_NUM,
    TILING_RESERVED_12,
    TILING_HEADDIM_ROPE,
    TILING_MAX_KVSEQLEN,
    TILING_RESERVED_15,
    TILING_KVCORENUM,
    TILING_RESERVED_17,
    TILING_TOTAL_QTOKENS,
    TILING_RESERVED_19,
    TILING_RESERVED_20,
    TILING_PROCESSNUM,
    TILING_RESERVED_22,
    TILING_RESERVED_23,
    TILING_RESERVED_24,
    CUTASK_START_OFFSET
};

enum SequenceField : uint32_t
{
    SEQ_Q_LENGTH = 0,
    SEQ_KV_LENGTH,
    SEQ_BATCH_INDEX,
    SEQ_PAGE_SIZE,
    SEQ_QO_OFFSET_HIGH,
    SEQ_QO_OFFSET_LOW,
    SEQ_Q_ROPE_OFFSET_HIGH,
    SEQ_Q_ROPE_OFFSET_LOW,
    SEQ_RESERVED_8,
    SEQ_RESERVED_9,
    SEQ_RESERVED_10,
    SEQ_LSE_OFFSET_HIGH,
    SEQ_LSE_OFFSET_LOW,
    SEQ_PARTIAL_O_OFFSET_HIGH,
    SEQ_PARTIAL_O_OFFSET_LOW,
    SEQ_KV_SPLIT_LENGTH,
    SEQ_KV_SPLIT_COUNT,
    SEQ_WORD_COUNT
};

constexpr uint32_t kMaxBatch = 374;
constexpr uint32_t kHeaderWords = CUTASK_START_OFFSET + kMaxBatch + 1;
constexpr uint32_t kSequenceWords = SEQ_WORD_COUNT;
static_assert(CUTASK_START_OFFSET == 25 && kHeaderWords == 400 && kSequenceWords == 17);
static_assert(SEQ_QO_OFFSET_LOW == SEQ_QO_OFFSET_HIGH + 1 && SEQ_Q_ROPE_OFFSET_LOW == SEQ_Q_ROPE_OFFSET_HIGH + 1);
static_assert(
    SEQ_LSE_OFFSET_LOW == SEQ_LSE_OFFSET_HIGH + 1 && SEQ_PARTIAL_O_OFFSET_LOW == SEQ_PARTIAL_O_OFFSET_HIGH + 1);
static_assert(sizeof(kSoftmaxScale) == sizeof(uint32_t));

struct Arguments {
    int32_t numTokens = 0;
    int32_t numHeads = 0;
    int32_t embeddingSize = kLatent;
    int32_t embeddingSizeRope = kRope;
    int32_t numBlocks = 0;
    int32_t blockSize = kPageSize;
    int32_t maxKvSeqlen = 0;
    int32_t kvHeads = 1;
    int32_t batch = 0;
    const int32_t* kvSeqLen = nullptr;
    const int32_t* qSeqLen = nullptr;
};

constexpr size_t MetadataWords(uint32_t batch)
{
    return kHeaderWords + static_cast<size_t>(batch) * kSequenceWords;
}

inline uint32_t GetMaxSplits(const uint32_t* metadata)
{
    return metadata[TILING_KVCORENUM];
}

constexpr void StoreOffset(uint32_t* words, uint64_t offset)
{
    words[0] = static_cast<uint32_t>(offset >> 32);
    words[1] = static_cast<uint32_t>(offset);
}

CATLASS_HOST_DEVICE
constexpr uint64_t JoinOffset(uint32_t high, uint32_t low)
{
    return (static_cast<uint64_t>(high) << 32) | low;
}

static_assert([] {
    constexpr uint64_t offset = 0x12345678FEDCBA98ULL;
    uint32_t words[2] = {};
    StoreOffset(words, offset);
    return words[0] == 0x12345678 && words[1] == 0xFEDCBA98 && JoinOffset(words[0], words[1]) == offset;
}());

inline bool MakeMetadata(const Arguments& args, uint32_t* metadata, size_t wordCount)
{
    if (metadata == nullptr || args.qSeqLen == nullptr || args.kvSeqLen == nullptr || args.batch <= 0 ||
        args.batch > static_cast<int32_t>(kMaxBatch) || wordCount < MetadataWords(static_cast<uint32_t>(args.batch)) ||
        (args.numHeads != 16 && args.numHeads != 32 && args.numHeads != 64 && args.numHeads != 128) ||
        args.embeddingSize != static_cast<int32_t>(kLatent) || args.embeddingSizeRope != static_cast<int32_t>(kRope) ||
        args.kvHeads != 1 || args.blockSize != static_cast<int32_t>(kPageSize) || args.numBlocks <= 0 ||
        args.maxKvSeqlen <= 0 || args.maxKvSeqlen > static_cast<int32_t>(kMaxKvLength)) {
        return false;
    }

    uint64_t totalQ = 0;
    uint32_t maxKV = 0;
    for (int32_t sequence = 0; sequence < args.batch; ++sequence) {
        int32_t q = args.qSeqLen[sequence];
        int32_t kv = args.kvSeqLen[sequence];
        if (q < 1 || q > 4 || kv < 1 || kv > args.maxKvSeqlen) {
            return false;
        }
        totalQ += static_cast<uint32_t>(q);
        maxKV = std::max(maxKV, static_cast<uint32_t>(kv));
    }
    if (totalQ != static_cast<uint64_t>(args.numTokens)) {
        return false;
    }

    std::fill_n(metadata, MetadataWords(static_cast<uint32_t>(args.batch)), uint32_t{0});
    const uint32_t heads = static_cast<uint32_t>(args.numHeads);
    const uint32_t headTile = std::min(heads, kHeadTile);
    const uint32_t headTiles = (heads + kHeadTile - 1) / kHeadTile;
    const uint32_t maxSplits = (maxKV + kKvPartition - 1) / kKvPartition;
    metadata[TILING_BATCH] = static_cast<uint32_t>(args.batch);
    metadata[TILING_NUMHEADS] = heads;
    metadata[TILING_HEADDIM] = kLatent;
    metadata[TILING_NUMBLOKS] = static_cast<uint32_t>(args.numBlocks);
    metadata[TILING_BLOCKSIZE] = kPageSize;
    metadata[TILING_MAXBLOCKS] = (static_cast<uint32_t>(args.maxKvSeqlen) + kPageSize - 1) / kPageSize;
    std::memcpy(metadata + TILING_TOR, &kSoftmaxScale, sizeof(kSoftmaxScale));
    metadata[TILING_KVHEADS] = 1;
    metadata[TILING_HEADSIZE] = kHeaderWords;
    metadata[TILING_PARASIZE] = kSequenceWords;
    metadata[TILING_HEAD_SPLIT_SIZE] = headTile;
    metadata[TILING_HEAD_SPLIT_NUM] = headTiles;
    metadata[TILING_HEADDIM_ROPE] = kRope;
    metadata[TILING_MAX_KVSEQLEN] = maxKV;
    metadata[TILING_KVCORENUM] = maxSplits;
    metadata[TILING_TOTAL_QTOKENS] = static_cast<uint32_t>(totalQ);

    uint64_t previousQ = 0;
    uint32_t taskCount = 0;
    for (int32_t sequence = 0; sequence < args.batch; ++sequence) {
        uint32_t q = static_cast<uint32_t>(args.qSeqLen[sequence]);
        uint32_t kv = static_cast<uint32_t>(args.kvSeqLen[sequence]);
        uint32_t splits = (kv + kKvPartition - 1) / kKvPartition;
        uint32_t* words = metadata + kHeaderWords + static_cast<size_t>(sequence) * kSequenceWords;
        words[SEQ_Q_LENGTH] = q;
        words[SEQ_KV_LENGTH] = kv;
        words[SEQ_BATCH_INDEX] = static_cast<uint32_t>(sequence);
        words[SEQ_PAGE_SIZE] = kPageSize;
        StoreOffset(words + SEQ_QO_OFFSET_HIGH, previousQ * heads * kLatent);
        StoreOffset(words + SEQ_Q_ROPE_OFFSET_HIGH, previousQ * heads * kRope);
        StoreOffset(words + SEQ_LSE_OFFSET_HIGH, previousQ * heads * maxSplits);
        StoreOffset(words + SEQ_PARTIAL_O_OFFSET_HIGH, previousQ * heads * kLatent);
        words[SEQ_KV_SPLIT_LENGTH] = kKvPartition;
        words[SEQ_KV_SPLIT_COUNT] = splits;
        metadata[CUTASK_START_OFFSET + sequence] = taskCount;
        taskCount += headTiles * splits;
        previousQ += q;
    }
    metadata[CUTASK_START_OFFSET + args.batch] = taskCount;
    metadata[TILING_PROCESSNUM] = taskCount;
    return true;
}

} // namespace Catlass::Gemm::Kernel::Mla

#endif // CATLASS_GEMM_KERNEL_ASCEND950_MLA_PARAMS_HPP
