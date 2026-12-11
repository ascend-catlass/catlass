/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPTEST_ASCEND950_MLA_H
#define OPTEST_ASCEND950_MLA_H

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <vector>

#include <torch/torch.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <tiling/platform/platform_ascendc.h>

#include "catlass/gemm/kernel/ascend950_mla_params.hpp"
#include "catlass_kernel_prebuilt.h"
#include "common/run_npu_func.h"
#include "torch_utils.h"

namespace CatlassKernelWrapper {

struct Ascend950MlaOp {
    static at::Tensor Run(
        const at::Tensor& query, const at::Tensor& queryRope, const at::Tensor& keyCache,
        const at::Tensor& keyRopeCache, const at::Tensor& qLengths, const at::Tensor& kvLengths,
        const at::Tensor& blockTable)
    {
        namespace Mla = Catlass::Gemm::Kernel::Mla;
        TORCH_CHECK(query.device().type() == c10::DeviceType::PrivateUse1, "Query must be on an NPU");
        c10_npu::NPUGuard guard(query.device());
        TORCH_CHECK(
            query.scalar_type() == at::kHalf || query.scalar_type() == at::kBFloat16,
            "Ascend950 MLA supports FP16/BF16");
        for (const auto* input : {&query, &queryRope, &keyCache, &keyRopeCache}) {
            TORCH_CHECK(
                input->device() == query.device() && input->scalar_type() == query.scalar_type() &&
                    input->is_contiguous(),
                "Q/K inputs must be contiguous on the same NPU with the same dtype");
        }
        TORCH_CHECK(
            query.dim() == 3 && queryRope.dim() == 3 && keyCache.dim() == 4 && keyRopeCache.dim() == 4,
            "Expected rank-3 Q and rank-4 paged K");
        const int64_t heads = query.size(1);
        TORCH_CHECK(heads == 16 || heads == 32 || heads == 64 || heads == 128, "H must be 16, 32, 64 or 128");
        TORCH_CHECK(
            query.size(2) == Mla::kLatent && queryRope.size(2) == Mla::kRope && query.size(0) == queryRope.size(0) &&
                queryRope.size(1) == heads,
            "Invalid Q/RoPE shape");
        TORCH_CHECK(
            keyCache.size(0) > 0 && keyCache.size(0) <= std::numeric_limits<int32_t>::max() &&
                keyCache.size(1) == Mla::kPageSize && keyCache.size(2) == 1 && keyCache.size(3) == Mla::kLatent &&
                keyRopeCache.size(0) == keyCache.size(0) && keyRopeCache.size(1) == Mla::kPageSize &&
                keyRopeCache.size(2) == 1 && keyRopeCache.size(3) == Mla::kRope,
            "Invalid paged latent/RoPE cache");

        for (const auto* lengths : {&qLengths, &kvLengths}) {
            TORCH_CHECK(
                lengths->dim() == 1 && (lengths->scalar_type() == at::kInt || lengths->scalar_type() == at::kLong) &&
                    (lengths->device().is_cpu() || lengths->device() == query.device()),
                "Lengths must be int32/int64 vectors on CPU or the input NPU");
        }
        const int64_t batch = qLengths.numel();
        TORCH_CHECK(
            batch > 0 && batch <= Mla::kMaxBatch && kvLengths.numel() == batch, "Invalid sequence-length vectors");
        auto qCpu = qLengths.to(at::kCPU).to(at::kLong).contiguous();
        auto kvCpu = kvLengths.to(at::kCPU).to(at::kLong).contiguous();
        const auto* qData = qCpu.data_ptr<int64_t>();
        const auto* kvData = kvCpu.data_ptr<int64_t>();
        std::vector<int32_t> qSeqLen(batch);
        std::vector<int32_t> kvSeqLen(batch);
        int64_t tokens = 0;
        int64_t maxKv = 0;
        for (int64_t i = 0; i < batch; ++i) {
            TORCH_CHECK(
                qData[i] >= 1 && qData[i] <= 4 && kvData[i] >= 1 && kvData[i] <= Mla::kMaxKvLength,
                "Q lengths must be 1..4 and KV lengths 1..16384");
            tokens += qData[i];
            maxKv = std::max(maxKv, kvData[i]);
            qSeqLen[i] = static_cast<int32_t>(qData[i]);
            kvSeqLen[i] = static_cast<int32_t>(kvData[i]);
        }
        TORCH_CHECK(
            tokens == query.size(0) && tokens <= std::numeric_limits<int32_t>::max(),
            "sum(qLengths) must equal Q token count and fit INT32");
        const int64_t tableColumns = (maxKv + Mla::kPageSize - 1) / Mla::kPageSize;
        TORCH_CHECK(
            blockTable.device() == query.device() && blockTable.scalar_type() == at::kInt &&
                blockTable.is_contiguous() && blockTable.dim() == 2 && blockTable.size(0) == batch &&
                blockTable.size(1) == tableColumns,
            "blockTable must be contiguous NPU int32 [batch, ceil(maxKV / 128)]");
        auto tableCpu = blockTable.cpu();
        const auto* pages = tableCpu.data_ptr<int32_t>();
        for (int64_t i = 0; i < batch; ++i) {
            for (int64_t j = 0; j < (kvData[i] + Mla::kPageSize - 1) / Mla::kPageSize; ++j) {
                const int32_t page = pages[i * tableColumns + j];
                TORCH_CHECK(page >= 0 && page < keyCache.size(0), "Page index is outside the allocated KV cache");
            }
        }
        TORCH_CHECK(CatlassKernel::Ascend950Mla != nullptr, "Ascend950 MLA kernel is unavailable");
        const auto coreCount = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
        TORCH_CHECK(coreCount > 0, "Ascend950 MLA requires at least one cube core");
        const auto npuStream = c10_npu::getCurrentNPUStream();

        Mla::Arguments args;
        args.numTokens = static_cast<int32_t>(tokens);
        args.numHeads = static_cast<int32_t>(heads);
        args.numBlocks = static_cast<int32_t>(keyCache.size(0));
        args.maxKvSeqlen = static_cast<int32_t>(maxKv);
        args.batch = static_cast<int32_t>(batch);
        args.qSeqLen = qSeqLen.data();
        args.kvSeqLen = kvSeqLen.data();
        std::vector<uint32_t> metadata(Mla::MetadataWords(static_cast<uint32_t>(batch)));
        TORCH_CHECK(
            Mla::MakeMetadata(args, metadata.data(), metadata.size()),
            "Invalid Ascend950 MLA dimensions or sequence lengths");

        const auto byteOptions = query.options().dtype(at::kByte);
        const auto metadataBytes = static_cast<int64_t>(metadata.size() * sizeof(uint32_t));
        auto metadataHost = at::empty({metadataBytes}, at::TensorOptions().device(at::kCPU).dtype(at::kByte));
        std::memcpy(metadataHost.data_ptr<uint8_t>(), metadata.data(), metadataBytes);
        auto metadataDevice = metadataHost.to(byteOptions, /*non_blocking=*/false);

        const int64_t coreElements = static_cast<int64_t>(coreCount) * Mla::kWorkspaceElementsPerCore;
        const int64_t partialRows = tokens * heads * Mla::GetMaxSplits(metadata.data());
        constexpr int64_t floatBytes = sizeof(float);
        auto s = at::empty({coreElements * floatBytes * 2}, byteOptions);
        auto p = at::empty({coreElements * query.element_size() * 2}, byteOptions);
        auto oTmp = at::empty({coreElements * floatBytes * 2}, byteOptions);
        auto oUpdate = at::empty({coreElements * floatBytes}, byteOptions);
        auto oCoreTmp = at::empty({partialRows * Mla::kLatent * floatBytes}, byteOptions);
        auto l = at::empty({partialRows * floatBytes}, byteOptions);
        auto output = at::empty({tokens, heads, Mla::kLatent}, query.options());

        CatlassKernel::Ascend950MlaParams params;
        params.dataType = TorchDtypeToAclDtype(query.scalar_type());
        params.inputAddr = {
            static_cast<uint8_t*>(query.data_ptr()), static_cast<uint8_t*>(queryRope.data_ptr()),
            static_cast<uint8_t*>(keyCache.data_ptr()), static_cast<uint8_t*>(keyRopeCache.data_ptr()),
            static_cast<uint8_t*>(blockTable.data_ptr())};
        params.outputAddr = {static_cast<uint8_t*>(output.data_ptr())};
        params.sAddr = s.data_ptr<uint8_t>();
        params.pAddr = p.data_ptr<uint8_t>();
        params.oTmpAddr = oTmp.data_ptr<uint8_t>();
        params.oUpdateAddr = oUpdate.data_ptr<uint8_t>();
        params.oCoreTmpAddr = oCoreTmp.data_ptr<uint8_t>();
        params.lAddr = l.data_ptr<uint8_t>();
        params.metadataAddr = metadataDevice.data_ptr<uint8_t>();

        // Keep tensor storage live through submission and defer its reuse until the stream completes.
        std::array buffers{query, queryRope, keyCache, keyRopeCache, blockTable, output,        s,
                           p,     oTmp,      oUpdate,  oCoreTmp,     l,          metadataDevice};
        for (auto& buffer : buffers) {
            buffer.record_stream(npuStream.unwrap());
        }
        const aclrtStream stream = npuStream.stream(false);
        at_npu::native::OpCommand::RunOpApiV2(
            "CatlassKernel::Ascend950Mla", [buffers, coreCount, stream, params]() -> aclError {
                try {
                    CatlassKernel::Ascend950Mla(coreCount, stream, params);
                } catch (...) {
                    return ACL_ERROR_INTERNAL_ERROR;
                }
                return ACL_SUCCESS;
            });
        return output;
    }
};

} // namespace CatlassKernelWrapper
#endif // OPTEST_ASCEND950_MLA_H
