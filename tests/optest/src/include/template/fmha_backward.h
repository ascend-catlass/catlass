/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPTEST_FMHA_BACKWARD_H
#define OPTEST_FMHA_BACKWARD_H

#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <c10/core/DeviceGuard.h>
#include <torch/torch.h>
#include <tiling/platform/platform_ascendc.h>

#include "catlass_kernel_prebuilt.h"
#include "common/run_npu_func.h"
#include "torch_utils.h"

namespace CatlassKernelWrapper {

// Example 105_ascend950_fmha_backward: Ascend950 FMHA backward (FlashAttentionScoreGrad).
// Signature: (dout, q, k, v, out, softmax_lse, cu_seq_qlen, cu_seq_kvlen,
//             num_heads, num_key_value_heads, mask_type, scale_value, is_deterministic)
//           -> (dq, dk, dv).
//
// Tensors are TND: q/dout/out are (total_q, num_heads, head_dim), k/v are
// (total_kv, num_kv_heads, head_dim) and softmax_lse is fp32 (total_q, num_heads).
// mask_type: 0 = no mask, 8 = left-up causal (example 105 FAB_BAND_LEFT_UP_CAUSAL);
// any other value is rejected before the outputs are allocated.
// scale_value: 0 selects 1/sqrt(head_dim); a positive value is used as given.
// The launch waits for the stream with a 120 s budget (like example 105's
// --sync-timeout); FAB_ENTRY_SYNC_TIMEOUT_MS overrides it in milliseconds.
// Per-batch sequence lengths are arbitrary: the prebuilt entry pads every segment
// to a multiple of 128 on the host (same policy/values as the example host) and
// maps dQ/dK/dV back to the caller's original TND layout through
// cu_seqlens*Orig. Only non-empty segments are refused.
struct Ascend950FmhaBackwardOp {
    using OutputType = std::tuple<at::Tensor, at::Tensor, at::Tensor>;

    static void GetKernelInfo(
        const at::Tensor& dout, const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& out,
        const at::Tensor& softmax_lse, const at::Tensor& cu_seq_qlen, const at::Tensor& cu_seq_kvlen, int64_t num_heads,
        int64_t num_key_value_heads, int64_t mask_type, double scale_value, bool is_deterministic,
        CatlassKernel::FmhaBackwardParams& params)
    {
        // Every input reaches the kernel as a raw device address on a single ACL
        // stream, so a host tensor -- or a tensor on another device -- would be
        // read (and written) through the wrong context. Reject it here, before the
        // prefix sums are copied to the host and before any output allocation.
        const std::pair<const char*, const at::Tensor*> inputs[] = {
            {"dout", &dout},
            {"q", &q},
            {"k", &k},
            {"v", &v},
            {"out", &out},
            {"softmax_lse", &softmax_lse},
            {"cu_seq_qlen", &cu_seq_qlen},
            {"cu_seq_kvlen", &cu_seq_kvlen},
        };
        std::string devices;
        for (const auto& input : inputs) {
            if (!devices.empty()) {
                devices += ", ";
            }
            devices += std::string(input.first) + "=" + input.second->device().str();
        }
        for (const auto& input : inputs) {
            TORCH_CHECK(
                input.second->device().type() == c10::DeviceType::PrivateUse1,
                "ascend950_fmha_backward needs NPU inputs, got ", devices);
        }
        for (const auto& input : inputs) {
            TORCH_CHECK(input.second->device() == q.device(), "all inputs must be on the same device, got ", devices);
        }

        aclDataType dtype = TorchDtypeToAclDtype(q.scalar_type());
        TORCH_CHECK(
            dtype == ACL_FLOAT16 || dtype == ACL_BF16, "ascend950_fmha_backward only supports float16/bfloat16");
        TORCH_CHECK(dtype == TorchDtypeToAclDtype(k.scalar_type()), "q and k must share dtype");
        TORCH_CHECK(dtype == TorchDtypeToAclDtype(v.scalar_type()), "q and v must share dtype");
        TORCH_CHECK(dtype == TorchDtypeToAclDtype(dout.scalar_type()), "q and dout must share dtype");
        TORCH_CHECK(dtype == TorchDtypeToAclDtype(out.scalar_type()), "q and out must share dtype");

        TORCH_CHECK(q.dim() == 3, "q must be (total_q, num_heads, head_dim)");
        TORCH_CHECK(k.dim() == 3 && v.dim() == 3, "k/v must be (total_kv, num_kv_heads, head_dim)");
        const int64_t totalQ = q.size(0);
        const int64_t totalKv = k.size(0);
        const int64_t headDim = q.size(2);
        TORCH_CHECK(
            headDim == 64 || headDim == 128 || headDim == 192 || headDim == 256,
            "head_dim must be 64/128/192/256, got ", headDim);
        TORCH_CHECK(
            k.size(2) == headDim, "k.size(2) must equal q.size(2) (head_dim): expected ", headDim, ", got ", k.size(2));
        TORCH_CHECK(
            v.size(2) == headDim, "v.size(2) must equal q.size(2) (head_dim): expected ", headDim, ", got ", v.size(2));
        TORCH_CHECK(num_heads > 0, "num_heads must be positive, got ", num_heads);
        TORCH_CHECK(num_key_value_heads > 0, "num_key_value_heads must be positive, got ", num_key_value_heads);
        TORCH_CHECK(
            num_heads % num_key_value_heads == 0,
            "num_heads must be a multiple of num_key_value_heads: expected remainder 0, got ", num_heads, " % ",
            num_key_value_heads, " == ", num_heads % num_key_value_heads);
        // Bind the head counts to the tensors: the kernel derives every Q/KV
        // address stride from them, so a mismatch would make it walk memory at
        // the wrong stride (out-of-bounds writes on the padded path).
        TORCH_CHECK(
            q.size(1) == num_heads, "q.size(1) must equal num_heads: expected ", num_heads, ", got ", q.size(1));
        TORCH_CHECK(
            out.dim() == 3 && dout.dim() == 3,
            "out/dout must be 3-D (total_q, num_heads, head_dim), got out.dim()=", out.dim(),
            ", dout.dim()=", dout.dim());
        TORCH_CHECK(
            out.size(0) == totalQ, "out.size(0) must equal q.size(0) (total_q): expected ", totalQ, ", got ",
            out.size(0));
        TORCH_CHECK(
            dout.size(0) == totalQ, "dout.size(0) must equal q.size(0) (total_q): expected ", totalQ, ", got ",
            dout.size(0));
        TORCH_CHECK(
            out.size(1) == num_heads, "out.size(1) must equal num_heads: expected ", num_heads, ", got ", out.size(1));
        TORCH_CHECK(
            dout.size(1) == num_heads, "dout.size(1) must equal num_heads: expected ", num_heads, ", got ",
            dout.size(1));
        TORCH_CHECK(
            out.size(2) == headDim, "out.size(2) must equal head_dim: expected ", headDim, ", got ", out.size(2));
        TORCH_CHECK(
            dout.size(2) == headDim, "dout.size(2) must equal head_dim: expected ", headDim, ", got ", dout.size(2));
        TORCH_CHECK(
            k.size(1) == num_key_value_heads, "k.size(1) must equal num_key_value_heads: expected ",
            num_key_value_heads, ", got ", k.size(1));
        TORCH_CHECK(
            v.size(0) == totalKv, "v.size(0) must equal k.size(0) (total_kv): expected ", totalKv, ", got ", v.size(0));
        TORCH_CHECK(
            v.size(1) == num_key_value_heads, "v.size(1) must equal num_key_value_heads: expected ",
            num_key_value_heads, ", got ", v.size(1));
        TORCH_CHECK(
            softmax_lse.scalar_type() == at::kFloat, "softmax_lse dtype must be float32, got ",
            softmax_lse.scalar_type());
        TORCH_CHECK(
            softmax_lse.dim() == 2, "softmax_lse must be 2-D (total_q, num_heads), got dim ", softmax_lse.dim());
        TORCH_CHECK(
            softmax_lse.size(0) == totalQ, "softmax_lse.size(0) must equal q.size(0) (total_q): expected ", totalQ,
            ", got ", softmax_lse.size(0));
        TORCH_CHECK(
            softmax_lse.size(1) == num_heads, "softmax_lse.size(1) must equal num_heads: expected ", num_heads,
            ", got ", softmax_lse.size(1));
        TORCH_CHECK(cu_seq_qlen.dim() == 1, "cu_seq_qlen must be 1-D, got dim ", cu_seq_qlen.dim());
        TORCH_CHECK(cu_seq_kvlen.dim() == 1, "cu_seq_kvlen must be 1-D, got dim ", cu_seq_kvlen.dim());
        TORCH_CHECK(
            cu_seq_qlen.scalar_type() == at::kLong, "cu_seq_qlen dtype must be int64, got ", cu_seq_qlen.scalar_type());
        TORCH_CHECK(
            cu_seq_kvlen.scalar_type() == at::kLong, "cu_seq_kvlen dtype must be int64, got ",
            cu_seq_kvlen.scalar_type());
        TORCH_CHECK(
            cu_seq_qlen.numel() == cu_seq_kvlen.numel(),
            "cu_seq_qlen and cu_seq_kvlen must have the same numel: expected ", cu_seq_qlen.numel(), ", got ",
            cu_seq_kvlen.numel());
        TORCH_CHECK(
            cu_seq_qlen.numel() >= 2, "cu_seq_qlen must hold batch + 1 prefix sums, got numel ", cu_seq_qlen.numel());

        for (const auto* tensor : {&q, &k, &v, &out, &dout, &softmax_lse, &cu_seq_qlen, &cu_seq_kvlen}) {
            TORCH_CHECK(tensor->is_contiguous(), "all inputs must be contiguous");
        }

        // Prefix sums drive host tiling; the example rejects q != k for self-attention only.
        auto cuQ = cu_seq_qlen.cpu();
        auto cuKv = cu_seq_kvlen.cpu();
        const int64_t batch = cuQ.numel() - 1;
        const int64_t* cuQData = cuQ.data_ptr<int64_t>();
        const int64_t* cuKvData = cuKv.data_ptr<int64_t>();
        // The kernel turns every prefix entry into a token row index and the host
        // padding below uses cuQ[0]/cuKv[0] as the first source row: a negative
        // origin becomes a huge size_t offset (read before the tensor) and a
        // positive one skips leading tokens.
        TORCH_CHECK(cuQData[0] == 0, "cu_seq_qlen[0] must be 0, got ", cuQData[0]);
        TORCH_CHECK(cuKvData[0] == 0, "cu_seq_kvlen[0] must be 0, got ", cuKvData[0]);
        TORCH_CHECK(
            cuQData[batch] == totalQ, "cu_seq_qlen[-1] must equal q.size(0) (total_q): expected ", totalQ, ", got ",
            cuQData[batch]);
        TORCH_CHECK(
            cuKvData[batch] == totalKv, "cu_seq_kvlen[-1] must equal k.size(0) (total_kv): expected ", totalKv,
            ", got ", cuKvData[batch]);
        for (int64_t b = 0; b < batch; ++b) {
            const int64_t lenQ = cuQData[b + 1] - cuQData[b];
            const int64_t lenKv = cuKvData[b + 1] - cuKvData[b];
            //  Host padding (prebuilt entry) removes the 128-alignment requirement:
            //  every segment is rounded up and its tail rows are zeroed there.
            //  Only non-empty segments are required (the tiling needs a >0 grid).
            TORCH_CHECK(lenQ > 0, "per-batch q seq len must be positive, got ", lenQ);
            TORCH_CHECK(lenKv > 0, "per-batch kv seq len must be positive, got ", lenKv);
            TORCH_CHECK(lenQ == lenKv, "example 105 supports self-attention only (q seq len == kv seq len)");
        }

        params.batch = static_cast<uint32_t>(batch);
        params.numHeads = static_cast<uint32_t>(num_heads);
        params.kvHeads = static_cast<uint32_t>(num_key_value_heads);
        params.qkHeadDim = static_cast<uint32_t>(headDim);
        params.vHeadDim = static_cast<uint32_t>(headDim);
        // The kernel maps every non-zero mask type to the causal branch
        // (maskType != 0), so accept only the two values example 105 implements:
        // 0 = FAB_NO_MASK, 8 = FAB_BAND_LEFT_UP_CAUSAL. Checked here, before the
        // outputs are allocated and before any launch.
        TORCH_CHECK(
            mask_type == 0 || mask_type == 8, "mask_type must be 0 (no mask) or 8 (left-up causal), got ", mask_type);
        params.maskType = static_cast<uint32_t>(mask_type);
        // 0 selects the kernel default 1/sqrt(head_dim); every positive value is
        // forwarded to the tiling (FABTiling::FABInfo::scaleValue) and applied to
        // the scores and to dQ/dK.
        params.scaleValue = static_cast<float>(scale_value);
        params.isDeterministic = is_deterministic;
        params.dataType = dtype;

        // data_ptr() is storage base + storage_offset * itemsize; storage().data()
        // is the bare storage base, so a contiguous slice (t[1:] or
        // t.narrow(0, k, n)) would make the kernel read the rows before the view.
        params.inputAddr.resize(8);
        params.inputAddr[0] = static_cast<uint8_t*>(const_cast<void*>(cu_seq_qlen.data_ptr()));
        params.inputAddr[1] = static_cast<uint8_t*>(const_cast<void*>(cu_seq_kvlen.data_ptr()));
        params.inputAddr[2] = static_cast<uint8_t*>(const_cast<void*>(dout.data_ptr()));
        params.inputAddr[3] = static_cast<uint8_t*>(const_cast<void*>(q.data_ptr()));
        params.inputAddr[4] = static_cast<uint8_t*>(const_cast<void*>(k.data_ptr()));
        params.inputAddr[5] = static_cast<uint8_t*>(const_cast<void*>(v.data_ptr()));
        params.inputAddr[6] = static_cast<uint8_t*>(const_cast<void*>(out.data_ptr()));
        params.inputAddr[7] = static_cast<uint8_t*>(const_cast<void*>(softmax_lse.data_ptr()));
    }

    static OutputType Run(
        const at::Tensor& dout, const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& out,
        const at::Tensor& softmax_lse, const at::Tensor& cu_seq_qlen, const at::Tensor& cu_seq_kvlen, int64_t num_heads,
        int64_t num_key_value_heads, int64_t mask_type, double scale_value, bool is_deterministic)
    {
        CatlassKernel::FmhaBackwardParams params;
        GetKernelInfo(
            dout, q, k, v, out, softmax_lse, cu_seq_qlen, cu_seq_kvlen, num_heads, num_key_value_heads, mask_type,
            scale_value, is_deterministic, params);

        // The outputs are allocated on the *current* device and the kernel runs on
        // the current stream, so switch both to the inputs' device (they all share
        // q's device, see GetKernelInfo) before allocating.
        const c10::DeviceGuard deviceGuard(q.device());
        const auto torchDtype = AclDtypeToTorchDtype(params.dataType);
        at::Tensor dq = GetOutputTensor(q.sizes().vec(), torchDtype);
        at::Tensor dk = GetOutputTensor(k.sizes().vec(), torchDtype);
        at::Tensor dv = GetOutputTensor(v.sizes().vec(), torchDtype);

        // data_ptr() keeps the storage offset; a fresh allocation has offset 0, but
        // all 11 addresses go through the same accessor for consistency.
        params.outputAddr.resize(3);
        params.outputAddr[0] = static_cast<uint8_t*>(const_cast<void*>(dq.data_ptr()));
        params.outputAddr[1] = static_cast<uint8_t*>(const_cast<void*>(dk.data_ptr()));
        params.outputAddr[2] = static_cast<uint8_t*>(const_cast<void*>(dv.data_ptr()));

        aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
        uint32_t aicCoreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
        RUN_NPU_FUNC(CatlassKernel::Ascend950FmhaBackward, aicCoreNum, stream, params);

        return std::make_tuple(dq, dk, dv);
    }
};

} // namespace CatlassKernelWrapper

#endif // OPTEST_FMHA_BACKWARD_H
