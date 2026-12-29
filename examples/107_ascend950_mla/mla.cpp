/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// By setting the K_MAX_SHAPE_DIM macro, the dimension of the AscendC Tensor's ShapeInfo is configured to 0,
// optimizing stack space. If you need to use the ShapeInfo of the AscendC Tensor, please undefine this macro.
#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif
#include <charconv>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>
// Helper methods to check for errors
#include "golden.hpp"
#include "helper.hpp"
#include "catlass/gemm/kernel/ascend950_mla.hpp"
#include "catlass/gemm/kernel/ascend950_mla_params.hpp"

using namespace std;
using namespace Catlass;
namespace Mla = Catlass::Gemm::Kernel::Mla;

template <class Dtype>
CATLASS_GLOBAL void MLA(
    GM_ADDR q, GM_ADDR qRope, GM_ADDR k, GM_ADDR kRope, GM_ADDR blockTables, GM_ADDR o, GM_ADDR s, GM_ADDR p,
    GM_ADDR oTmp, GM_ADDR oUpdate, GM_ADDR oCoreTmp, GM_ADDR l, GM_ADDR tiling)
{
    using ArchTag = Arch::Ascend950;
    using ElementQ = Dtype;
    using LayoutQ = layout::RowMajor;
    using ElementK = Dtype;
    using LayoutK = layout::ColumnMajor;
    using ElementV = Dtype;
    using LayoutV = layout::RowMajor;
    using ElementS = float;
    using LayoutS = layout::RowMajor;
    using ElementP = Dtype;
    using LayoutP = layout::RowMajor;
    using ElementO = Dtype;
    using LayoutO = layout::RowMajor;
    using ElementMask = Dtype;
    using LayoutMask = layout::RowMajor;
    using ElementOTmp = float;
    using LayoutOTmp = layout::RowMajor;
    using ElementUpdate = float;
    using LayoutUpdate = layout::RowMajor;

    // QK uses the full latent and RoPE width.
    using L1TileShape = GemmShape<128, 128, Mla::kLatent + Mla::kRope>;
    using L0TileShape = L1TileShape;

    // GEMM Block模块，实现Flash MLA的Q * K^T
    using DispatchPolicyQK = Gemm::MmadAscend950MLAQK;
    using QType = Gemm::GemmType<ElementQ, LayoutQ>;
    using KType = Gemm::GemmType<ElementK, LayoutK>;
    using SType = Gemm::GemmType<ElementS, LayoutS>;
    using BlockMmadQK = Gemm::Block::BlockMmad<DispatchPolicyQK, L1TileShape, L0TileShape, QType, KType, SType>;

    // Epilogue Block模块，实现Flash MLA中当前S基块的softmax
    using PType = Gemm::GemmType<ElementP, LayoutP>;
    using MaskType = Gemm::GemmType<ElementMask, LayoutMask>;
    using EpilogueMLASoftmax =
        Epilogue::Block::BlockEpilogue<Epilogue::EpilogueAscend950MLASoftmax, PType, SType, MaskType>;

    // GEMM Block模块，实现Flash MLA的P * V
    using DispatchPolicyPV = Gemm::MmadAscend950MLAPV;
    using VType = Gemm::GemmType<ElementV, LayoutV>;
    using OTmpType = Gemm::GemmType<ElementOTmp, LayoutOTmp>;
    using BlockMmadPV = Gemm::Block::BlockMmad<DispatchPolicyPV, L1TileShape, L0TileShape, PType, VType, OTmpType>;

    // Epilogue Block模块，实现Flash MLA中当前O基块的更新
    using OType = Gemm::GemmType<ElementO, LayoutO>;
    using OUpdateType = Gemm::GemmType<ElementUpdate, LayoutUpdate>;
    using EpilogueMLARescaleO =
        Epilogue::Block::BlockEpilogue<Epilogue::EpilogueAscend950MLARescaleO, OType, OUpdateType, OTmpType>;

    // Epilogue Block模块，实现Flash MLA中flash decoding
    using OType = Gemm::GemmType<ElementO, LayoutO>;
    using lType = Gemm::GemmType<ElementUpdate, LayoutUpdate>;
    constexpr uint32_t ComputeEleNum = 6144;
    using EpilogueMLAFDRescaleO =
        Epilogue::Block::BlockEpilogue<Epilogue::EpilogueAscend950MLAFDRescaleO<ComputeEleNum>, OType, lType>;

    // Kernel level
    using MLAKernel = Gemm::Kernel::Ascend950Mla<
        BlockMmadQK, BlockMmadPV, EpilogueMLASoftmax, EpilogueMLARescaleO, EpilogueMLAFDRescaleO>;
    typename MLAKernel::Params params{q, qRope, k, kRope, blockTables, o, s, p, oTmp, oUpdate, oCoreTmp, l, tiling};

    // call kernel
    MLAKernel mla;
    mla(params);
}

static bool ParseUnsigned(string_view text, const char* name, uint32_t min, uint32_t max, uint32_t& value)
{
    constexpr string_view whitespace = " \t\n\r\f\v";
    const auto first = text.find_first_not_of(whitespace);
    if (first != string_view::npos) {
        text = text.substr(first, text.find_last_not_of(whitespace) - first + 1);
        if (text.front() == '+') {
            text.remove_prefix(1);
        }
        const char* end = text.data() + text.size();
        const auto [next, error] = from_chars(text.data(), end, value);
        if (error == errc{} && next == end && value >= min && value <= max) {
            return true;
        }
    }
    cerr << "[ERROR] " << name << " must be an integer in [" << min << ", " << max << "].\n";
    return false;
}

static bool ParseSequenceLengths(
    string_view text, const char* name, uint32_t batch, uint32_t max, vector<uint32_t>& lengths)
{
    lengths.clear();
    lengths.reserve(batch);
    for (uint32_t i = 0; i < batch; ++i) {
        const auto comma = text.find(',');
        if ((comma == string_view::npos) != (i + 1 == batch)) {
            cerr << "[ERROR] " << name << " must contain " << batch << " comma-separated lengths.\n";
            return false;
        }
        uint32_t length = 0;
        if (!ParseUnsigned(text.substr(0, comma), name, 1, max, length)) {
            return false;
        }
        lengths.push_back(length);
        if (comma != string_view::npos) {
            text.remove_prefix(comma + 1);
        }
    }
    return true;
}

struct Options {
    static constexpr auto HELPER =
        "Usage: 107_ascend950_mla batch \"qSeqlenList\" \"kvSeqlenList\" numHeads numBlocks blockSize "
        "[--dtype half|bf16] [--datapath DATA_PATH] [--device DEVICE_ID]\n"
        "Example: ./107_ascend950_mla 4 \"1,2,3,4\" \"128,256,512,1024\" 16 32 128\n";
    static constexpr auto MIN_ARGS = 7;

    uint32_t batch{0};
    vector<uint32_t> qSeqlenList;
    vector<uint32_t> kvSeqlenList;
    uint32_t numHeads{0};
    uint32_t numBlocks{0};
    uint32_t blockSize{0};
    uint32_t deviceId{0};

    uint32_t maskType{0};
    uint32_t kvHeads{1};
    uint32_t embeddingSize{Mla::kLatent};
    uint32_t embeddingSizeRope{Mla::kRope};
    string dataType = "half";
    string dataPath = "../../examples/107_ascend950_mla/data";

    int Parse(int argc, const char** argv)
    {
        if (argc < MIN_ARGS) {
            cerr << HELPER;
            return -1;
        }

        constexpr uint32_t maxInt = numeric_limits<int32_t>::max();
        if (!ParseUnsigned(argv[1], "batch", 1, Mla::kMaxBatch, batch) ||
            !ParseSequenceLengths(argv[2], "qSeqlenList", batch, 4, qSeqlenList) ||
            !ParseSequenceLengths(argv[3], "kvSeqlenList", batch, Mla::kMaxKvLength, kvSeqlenList) ||
            !ParseUnsigned(argv[4], "numHeads", 16, 128, numHeads) ||
            !ParseUnsigned(argv[5], "numBlocks", 1, maxInt, numBlocks) ||
            !ParseUnsigned(argv[6], "blockSize", Mla::kPageSize, Mla::kPageSize, blockSize)) {
            return -1;
        }
        if (numHeads != 16 && numHeads != 32 && numHeads != 64 && numHeads != 128) {
            cerr << "[ERROR] numHeads must be 16, 32, 64 or 128.\n";
            return -1;
        }

        for (int argIndex = MIN_ARGS; argIndex < argc; argIndex += 2) {
            const string_view flag = argv[argIndex];
            if (argIndex + 1 >= argc) {
                cerr << "[ERROR] " << flag << " requires a value.\n";
                return -1;
            }
            const char* value = argv[argIndex + 1];
            if (flag == "--datapath") {
                dataPath = value;
            } else if (flag == "--device") {
                if (!ParseUnsigned(value, "--device", 0, maxInt, deviceId)) {
                    return -1;
                }
            } else if (flag == "--dtype") {
                dataType = value;
            } else {
                cerr << "[ERROR] Unknown option " << flag << ".\n" << HELPER;
                return -1;
            }
        }
        return 0;
    }
};

static void AllocMem(uint8_t** host, uint8_t** device, size_t size)
{
    ACL_CHECK(aclrtMallocHost(reinterpret_cast<void**>(host), size));
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(device), size, ACL_MEM_MALLOC_HUGE_FIRST));
}

static void FreeMem(uint8_t* host, uint8_t* device)
{
    ACL_CHECK(aclrtFreeHost(host));
    ACL_CHECK(aclrtFree(device));
}

// Allocate several matrices in NPU device memory and call a
// CATLASS MLA kernel.
static int Run(const Options& options)
{
    if ((options.dataType != "half") && (options.dataType != "bf16")) {
        cerr << "[ERROR] dtype must be half or bf16." << endl;
        return -1;
    }
    uint64_t totalKvTokens = 0;
    for (auto kvLength : options.kvSeqlenList) {
        totalKvTokens += kvLength;
    }
    if (totalKvTokens > static_cast<uint64_t>(options.numBlocks) * options.blockSize) {
        cerr << "[ERROR] KV tokens exceed paged cache capacity." << endl;
        return -1;
    }

    aclrtStream stream{nullptr};
    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(options.deviceId));
    ACL_CHECK(aclrtCreateStream(&stream));

    // Get the number of cube cores of the current hardware
    auto aicCoreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();

    // Parameters initialization.
    int32_t batch = options.batch;
    int32_t numHeads = options.numHeads;
    int32_t kvHeads = options.kvHeads;
    int32_t embeddingSize = options.embeddingSize;
    int32_t embeddingSizeRope = options.embeddingSizeRope;
    int32_t numBlocks = options.numBlocks;
    int32_t blockSize = options.blockSize;
    int32_t maskType = options.maskType;
    string dataType = options.dataType;
    string dataPath = options.dataPath;
    int32_t maxKvSeqlen = 0;
    if (!options.kvSeqlenList.empty()) {
        maxKvSeqlen = options.kvSeqlenList[0];
        for (size_t i = 1; i < options.kvSeqlenList.size(); ++i) {
            if (options.kvSeqlenList[i] > maxKvSeqlen) {
                maxKvSeqlen = options.kvSeqlenList[i];
            }
        }
    }

    // read qNtokens num
    void* qNtokens = nullptr;
    ACL_CHECK(aclrtMallocHost(&qNtokens, 1 * sizeof(int32_t)));
    ReadFile(dataPath + "/q_ntokens.bin", qNtokens, 1 * sizeof(int32_t));
    int32_t numTokens = static_cast<int32_t*>(qNtokens)[0];

    // read qSeq
    void* qSeq = nullptr;
    ACL_CHECK(aclrtMallocHost(&qSeq, batch * sizeof(int32_t)));
    ReadFile(dataPath + "/q_seqlen.bin", qSeq, batch * sizeof(int32_t));

    // read kvSeq num
    void* kvSeq = nullptr;
    ACL_CHECK(aclrtMallocHost(&kvSeq, batch * sizeof(int32_t)));
    ReadFile(dataPath + "/kv_seqlen.bin", kvSeq, batch * sizeof(int32_t));

    uint64_t qoSize = (uint64_t)numTokens * (uint64_t)numHeads * (uint64_t)embeddingSize * sizeof(fp16_t);
    uint64_t qRopeSize = (uint64_t)numTokens * (uint64_t)numHeads * (uint64_t)embeddingSizeRope * sizeof(fp16_t);
    uint64_t kvSize =
        (uint64_t)numBlocks * (uint64_t)blockSize * (uint64_t)kvHeads * (uint64_t)embeddingSize * sizeof(fp16_t);
    uint64_t kRopeSize =
        (uint64_t)numBlocks * (uint64_t)blockSize * (uint64_t)kvHeads * (uint64_t)embeddingSizeRope * sizeof(fp16_t);
    uint64_t maskSize = (uint64_t)numTokens * (uint64_t)maxKvSeqlen * sizeof(fp16_t);
    uint64_t blockTableSize = static_cast<uint64_t>(batch) *
                              static_cast<uint64_t>((maxKvSeqlen + blockSize - 1) / blockSize) * sizeof(int32_t);
    uint32_t tilingSize = Mla::MetadataWords(batch) * sizeof(uint32_t);

    // Allocate matrices in host and device memory and load Matrix q.
    uint8_t* qHost;
    uint8_t* qDevice;
    AllocMem(&qHost, &qDevice, qoSize);
    ReadFile(dataPath + "/q.bin", qHost, qoSize);
    ACL_CHECK(aclrtMemcpy(qDevice, qoSize, qHost, qoSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // Allocate matrices in host and device memory and load Matrix q_rope.
    uint8_t* qRopeHost;
    uint8_t* qRopeDevice;
    AllocMem(&qRopeHost, &qRopeDevice, qRopeSize);
    ReadFile(dataPath + "/q_rope.bin", qRopeHost, qRopeSize);
    ACL_CHECK(aclrtMemcpy(qRopeDevice, qRopeSize, qRopeHost, qRopeSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // Allocate matrices in host and device memory and load Matrix k.
    uint8_t* kHost;
    uint8_t* kDevice;
    AllocMem(&kHost, &kDevice, kvSize);
    ReadFile(dataPath + "/k.bin", kHost, kvSize);
    ACL_CHECK(aclrtMemcpy(kDevice, kvSize, kHost, kvSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // Allocate matrices in host and device memory and load Matrix k_rope.
    uint8_t* kRopeHost;
    uint8_t* kRopeDevice;
    AllocMem(&kRopeHost, &kRopeDevice, kRopeSize);
    ReadFile(dataPath + "/k_rope.bin", kRopeHost, kRopeSize);
    ACL_CHECK(aclrtMemcpy(kRopeDevice, kRopeSize, kRopeHost, kRopeSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // Allocate matrices in host and device memory and load Matrix block_table.
    uint8_t* blockTableHost;
    uint8_t* blockTableDevice;
    AllocMem(&blockTableHost, &blockTableDevice, blockTableSize);
    ReadFile(dataPath + "/block_table.bin", blockTableHost, blockTableSize);
    ACL_CHECK(aclrtMemcpy(blockTableDevice, blockTableSize, blockTableHost, blockTableSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // Allocate matrices in device memory for workspace.
    uint8_t* sDevice;
    ACL_CHECK(aclrtMalloc(
        (void**)(&sDevice), aicCoreNum * Mla::kWorkspaceElementsPerCore * sizeof(float) * 2,
        ACL_MEM_MALLOC_HUGE_FIRST));

    uint8_t* pDevice;
    ACL_CHECK(aclrtMalloc(
        (void**)(&pDevice), aicCoreNum * Mla::kWorkspaceElementsPerCore * sizeof(fp16_t) * 2,
        ACL_MEM_MALLOC_HUGE_FIRST));

    uint8_t* oTmpDevice;
    ACL_CHECK(aclrtMalloc(
        (void**)(&oTmpDevice), aicCoreNum * Mla::kWorkspaceElementsPerCore * sizeof(float) * 2,
        ACL_MEM_MALLOC_HUGE_FIRST));

    uint8_t* globaloDevice;
    ACL_CHECK(aclrtMalloc(
        (void**)(&globaloDevice), aicCoreNum * Mla::kWorkspaceElementsPerCore * sizeof(float),
        ACL_MEM_MALLOC_HUGE_FIRST));

    uint8_t* oDevice{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&oDevice), static_cast<size_t>(qoSize), ACL_MEM_MALLOC_HUGE_FIRST));

    uint8_t* tilingDevice;
    ACL_CHECK(aclrtMalloc((void**)(&tilingDevice), tilingSize, ACL_MEM_MALLOC_HUGE_FIRST));

    // get tiling
    void* tilingHost = nullptr;
    ACL_CHECK(aclrtMallocHost(&tilingHost, tilingSize));
    uint32_t blockDim = aicCoreNum;

    Mla::Arguments mlaInfo;
    mlaInfo.numTokens = numTokens;
    mlaInfo.numHeads = numHeads;
    mlaInfo.embeddingSize = embeddingSize;
    mlaInfo.embeddingSizeRope = embeddingSizeRope;
    mlaInfo.numBlocks = numBlocks;
    mlaInfo.blockSize = blockSize;
    mlaInfo.maxKvSeqlen = maxKvSeqlen;
    mlaInfo.kvHeads = kvHeads;
    mlaInfo.batch = batch;
    mlaInfo.qSeqLen = static_cast<int32_t*>(qSeq);
    mlaInfo.kvSeqLen = static_cast<int32_t*>(kvSeq);
    if (!Mla::MakeMetadata(mlaInfo, static_cast<uint32_t*>(tilingHost), Mla::MetadataWords(batch))) {
        cerr << "[ERROR] failed to generate MLA tiling parameters." << endl;
        return -1;
    }

    ACL_CHECK(aclrtMemcpy(tilingDevice, tilingSize, tilingHost, tilingSize, ACL_MEMCPY_HOST_TO_DEVICE));

    uint32_t maxKvSplitCoreNum = Mla::GetMaxSplits(static_cast<uint32_t*>(tilingHost));
    uint64_t oFdSize = (uint64_t)embeddingSize * (uint64_t)numHeads * (uint64_t)numTokens *
                       (uint64_t)maxKvSplitCoreNum * sizeof(float);
    uint64_t lSize = (uint64_t)numTokens * (uint64_t)numHeads * (uint64_t)maxKvSplitCoreNum * sizeof(float);

    uint8_t* oCoreTmpDevice;
    ACL_CHECK(aclrtMalloc((void**)(&oCoreTmpDevice), oFdSize, ACL_MEM_MALLOC_HUGE_FIRST));

    uint8_t* lDevice;
    ACL_CHECK(aclrtMalloc((void**)(&lDevice), lSize, ACL_MEM_MALLOC_HUGE_FIRST));

    // Dispatch the common kernel by input type; tile and partition sizes are fixed.
    if (dataType == "half") {
        MLA<half><<<blockDim, nullptr, stream>>>(
            qDevice, qRopeDevice, kDevice, kRopeDevice, blockTableDevice, oDevice, sDevice, pDevice, oTmpDevice,
            globaloDevice, oCoreTmpDevice, lDevice, tilingDevice);
    } else {
        MLA<bfloat16_t><<<blockDim, nullptr, stream>>>(
            qDevice, qRopeDevice, kDevice, kRopeDevice, blockTableDevice, oDevice, sDevice, pDevice, oTmpDevice,
            globaloDevice, oCoreTmpDevice, lDevice, tilingDevice);
    }
    ACL_CHECK(aclrtSynchronizeStream(stream));
    // Copy the result from device to host
    vector<fp16_t> oHostHalf(qoSize / sizeof(fp16_t));
    vector<bfloat16> oHostBf16(qoSize / sizeof(bfloat16), (bfloat16)2.1);
    if (dataType == "half") {
        ACL_CHECK(aclrtMemcpy(oHostHalf.data(), qoSize, oDevice, qoSize, ACL_MEMCPY_DEVICE_TO_HOST));
    } else if (dataType == "bf16") {
        ACL_CHECK(aclrtMemcpy(oHostBf16.data(), qoSize, oDevice, qoSize, ACL_MEMCPY_DEVICE_TO_HOST));
    }

    // Compute the golden result
    vector<float> goldenHost(qoSize / sizeof(fp16_t));
    const size_t goldenSize = qoSize * 2;
    if (!ReadFile(dataPath + "/golden.bin", goldenHost.data(), goldenSize)) {
        cerr << "[ERROR] failed to read golden.bin." << endl;
        return -1;
    }

    // Use the repository's single-golden checks without changing shared tolerances.
    const auto errorIndices = (dataType == "half") ? golden::CompareData(oHostHalf, goldenHost, maxKvSeqlen) :
                                                     golden::CompareDataBfloat16(oHostBf16, goldenHost, maxKvSeqlen);
    bool finite = true;
    for (size_t i = 0; i < goldenHost.size(); ++i) {
        const float actual = dataType == "half" ? static_cast<float>(oHostHalf[i]) : static_cast<float>(oHostBf16[i]);
        finite = finite && std::isfinite(actual) && std::isfinite(goldenHost[i]);
    }
    const int result = finite && errorIndices.empty() ? 0 : -1;
    if (result == 0) {
        cout << "Compare success." << endl;
    } else {
        cerr << "Single-golden comparison failed." << endl;
    }

    // Free host memory allocations.
    FreeMem(qHost, qDevice);
    FreeMem(qRopeHost, qRopeDevice);
    FreeMem(kHost, kDevice);
    FreeMem(kRopeHost, kRopeDevice);
    FreeMem(blockTableHost, blockTableDevice);
    aclrtFree(oDevice);
    aclrtFree(tilingDevice);
    aclrtFree(sDevice);
    aclrtFree(pDevice);
    aclrtFree(oTmpDevice);
    aclrtFree(globaloDevice);
    aclrtFree(oCoreTmpDevice);
    aclrtFree(lDevice);
    aclrtFreeHost(tilingHost);
    aclrtFreeHost(qNtokens);
    aclrtFreeHost(qSeq);
    aclrtFreeHost(kvSeq);

    // Destroy specified Stream and reset device.
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(options.deviceId));
    ACL_CHECK(aclFinalize());
    return result;
}

/// Entry point to mla example.

int main(int argc, const char** argv)
{
    Options options;
    if (options.Parse(argc, argv) != 0) {
        return -1;
    }
    return Run(options);
}
