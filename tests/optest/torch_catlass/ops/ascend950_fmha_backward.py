# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
# BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
# the software repository for the full text of the License.


import torch
from torch import Tensor


def ascend950_fmha_backward(
    dout: Tensor,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    out: Tensor,
    softmax_lse: Tensor,
    cu_seqlens_q: Tensor,
    cu_seqlens_kv: Tensor,
    num_heads: int,
    num_key_value_heads: int,
    mask_type: int = 0,
    scale_value: float = 0.0,
    is_deterministic: bool = False,
):
    """Run CATLASS Ascend950 FMHA backward on NPU tensors.

    Source: example 105_ascend950_fmha_backward.

    Computes the backward pass of flash attention (FlashAttentionScoreGrad):
    given the forward cached results (`out` and `softmax_lse`) and the output
    gradient `dout`, it returns `(dq, dk, dv)`.

    Args:
        dout: Output gradient in TND layout `(total_q_tokens, num_heads, head_dim)`.
        query: Query tensor `(total_q_tokens, num_heads, head_dim)`.
        key: Key tensor `(total_kv_tokens, num_key_value_heads, head_dim)`.
        value: Value tensor `(total_kv_tokens, num_key_value_heads, head_dim)`.
        out: Forward output tensor, same shape as `query`.
        softmax_lse: Forward log-sum-exp, fp32, `(total_q_tokens, num_heads)`
            (token-major; example 105 transposes it inside the PreLse pre-kernel).
        cu_seqlens_q: Prefix sums of the per-batch Q lengths, int64 `(batch + 1,)`.
        cu_seqlens_kv: Prefix sums of the per-batch KV lengths, int64 `(batch + 1,)`.
            Self-attention only: must be element-wise equal to `cu_seqlens_q`.
        num_heads: Number of query heads.
        num_key_value_heads: Number of KV heads (`num_heads` must be a multiple of it).
        mask_type: `0` for no mask, `8` for the left-up causal mask
            (example 105 `FAB_BAND_LEFT_UP_CAUSAL`). Any other value is rejected
            before the outputs are allocated.
        scale_value: Softmax scale; `0` selects `1 / sqrt(head_dim)`, a positive
            value is used as given (it scales the scores and dQ/dK).
        is_deterministic: Use the deterministic dQ/dK/dV reduction path when `True`.

    Returns:
        Tuple `(dq, dk, dv)` with the same shapes as `query`, `key` and `value`.

    Note:
        Per-batch Q/KV sequence lengths are arbitrary. The prebuilt entry pads every
        segment to a multiple of 128 on the host with the same policy/values as the
        example host (Q/K/V/O/dO tail rows zero, softmax_lse tail rows 1e30) and
        writes dq/dk/dv back in the caller's original TND layout.

        The entry waits for the launch stream with a bounded timeout (default
        120000 ms, like example 105's `--sync-timeout`); a timeout aborts the
        stream and raises `RuntimeError`. Set `FAB_ENTRY_SYNC_TIMEOUT_MS` to a
        positive millisecond value to override the budget.
    """
    # The integrated entry builds its host tiling from cu_seqlens
    # (fmha_backward.h does `cu_seq_qlen.cpu()`), and PyTorch's `.cpu()` only
    # synchronizes the *current* stream. If the caller enqueued the H2D copies on
    # another stream (a `.to("npu")` outside the current stream context), that host
    # read can observe stale prefix sums, the tiling is derived from wrong sequence
    # bounds and the kernel hangs. This op is synchronous anyway (it calls
    # aclrtSynchronizeStream after launch), so one extra device-wide sync costs only
    # tens of microseconds.
    torch.npu.synchronize()
    return torch.ops.catlass.ascend950_fmha_backward(
        dout,
        query,
        key,
        value,
        out,
        softmax_lse,
        cu_seqlens_q,
        cu_seqlens_kv,
        num_heads,
        num_key_value_heads,
        mask_type,
        scale_value,
        is_deterministic,
    )
