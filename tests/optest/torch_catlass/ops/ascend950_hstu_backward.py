# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
# BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
# the software repository for the full text of the License.

from __future__ import annotations

import torch
from torch import Tensor


def ascend950_hstu_backward(
    grad: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    seq_offsets_q: Tensor,
    seq_offsets_k: Tensor,
    rab: Tensor | None = None,
    max_seqlen_q: int = 0,
    max_seqlen_k: int = 0,
    mask_type: int = 0,
    alpha: float = 0.5,
    silu_scale: float = 0.25,
) -> tuple[Tensor, Tensor, Tensor] | tuple[Tensor, Tensor, Tensor, Tensor]:
    """Run CATLASS HSTU backward attention on Ascend 950.

    All input tensors must be contiguous and on the same NPU. The head dimensions
    must match the precompiled kernel configuration (64 for each by default).

    Args:
        grad: Output gradient tensor in TND layout ``(total_q_tokens, num_heads, head_dim_v)``.
        q: Query tensor in TND layout ``(total_q_tokens, num_heads, head_dim_qk)``.
        k: Key tensor in TND layout ``(total_k_tokens, num_heads, head_dim_qk)``.
        v: Value tensor in TND layout ``(total_k_tokens, num_heads, head_dim_v)``.
        seq_offsets_q: Cumulative Q sequence lengths, int32, shape ``(batch + 1,)``.
        seq_offsets_k: Cumulative K sequence lengths, int32, shape ``(batch + 1,)``.
        rab: Optional relative attention bias of shape
            ``(batch, num_heads, max_seqlen_q, max_seqlen_k)``.
        max_seqlen_q: Explicit max Q sequence length across batch (0 infers from ``seq_offsets_q``).
        max_seqlen_k: Explicit max K sequence length across batch (0 infers from ``seq_offsets_k``).
        mask_type: ``0`` for no-mask ``(-1, -1)``, ``1`` for bottom-right causal ``(-1, 0)``.
        alpha: Pre-activation score scaling factor.
        silu_scale: Post-SiLU scaling factor.

    Returns:
        ``(q_grad, k_grad, v_grad)`` when ``rab is None``, or
        ``(q_grad, k_grad, v_grad, d_rab)`` when ``rab`` is provided.
    """
    q_grad, k_grad, v_grad, d_rab = torch.ops.catlass.ascend950_hstu_backward(
        grad,
        q,
        k,
        v,
        seq_offsets_q,
        seq_offsets_k,
        rab,
        max_seqlen_q,
        max_seqlen_k,
        mask_type,
        alpha,
        silu_scale,
    )
    if rab is not None:
        return q_grad, k_grad, v_grad, d_rab
    return q_grad, k_grad, v_grad
