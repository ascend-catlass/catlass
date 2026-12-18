# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Independent CPU references for the public BNSD MXFP8 input contract."""

from __future__ import annotations

import math

import torch


def valid_query_mask(inputs, block_shape=(128, 128)):
    """Return [B,Nq,Sq] validity, including holes at every Q block's tail."""
    b, heads, sequence, _ = inputs.q.shape
    tokens = torch.arange(sequence)
    valid = torch.zeros((b, heads, sequence), dtype=torch.bool)
    for batch in range(b):
        length = sequence if inputs.qlens is None else int(inputs.qlens[batch])
        if inputs.effective is None:
            valid[batch] = tokens < length
            continue
        block_size = block_shape[0]
        active_tokens = tokens[: max(0, length)]
        blocks = active_tokens // block_size
        offsets = active_tokens % block_size
        for head in range(heads):
            prefix = inputs.effective[batch, head, blocks, 0].clamp(0, block_size)
            valid[batch, head, : active_tokens.numel()] = offsets < prefix
    return valid


def decode_rows(raw, scales, batch, head, tokens, *, sequence_scales=False):
    """Decode selected E4M3FN/E8M0 rows without expanding the full sequence."""
    values = raw[batch, head, tokens].contiguous().view(torch.float8_e4m3fn).double()
    if sequence_scales:
        exponents = scales[batch, head, tokens // 64, :, (tokens % 64) // 32].int() - 127
    else:
        exponents = (scales[batch, head, tokens].reshape(-1, 4).int() - 127).repeat_interleave(32, -1)
    return torch.ldexp(values, exponents)


def reference_rows(inputs, batch, head, queries, *, block_shape=(128, 128), scale_value=None, valid_queries=None):
    """Compute FP64 attention/LSE; invalid Q rows remain NaN, not zero."""
    queries = torch.as_tensor(queries, dtype=torch.int64)
    output = torch.full((len(queries), 128), float("nan"), dtype=torch.float64)
    lse = torch.full((len(queries),), float("nan"), dtype=torch.float64)
    if valid_queries is None:
        valid_queries = valid_query_mask(inputs, block_shape)[batch, head]
    bx, by = block_shape
    kv_head = head // (inputs.q.shape[1] // inputs.k.shape[1])
    kv_length = inputs.k.shape[2] if inputs.klens is None else int(inputs.klens[batch])
    scale = 1.0 / math.sqrt(128) if scale_value is None else float(scale_value)
    query_blocks = queries // bx
    keep = valid_queries[queries]
    offsets = torch.arange(by)
    for block in torch.unique(query_blocks).tolist():
        positions = ((query_blocks == block) & keep).nonzero().flatten()
        if not len(positions):
            continue
        blocks = inputs.mask[batch, head, block].nonzero().flatten()
        keys = blocks[:, None] * by + offsets
        kept = keys < kv_length
        if inputs.effective is not None:
            prefix = inputs.effective[batch, head, blocks, 1].clamp(0, by)
            kept &= offsets[None, :] < prefix[:, None]
        keys = keys[kept]
        if not len(keys):
            output[positions] = 0
            lse[positions] = -math.inf
            continue
        q = decode_rows(inputs.q, inputs.qs, batch, head, queries[positions])
        k = decode_rows(inputs.k, inputs.ks, batch, kv_head, keys)
        v = decode_rows(inputs.v, inputs.vs, batch, kv_head, keys, sequence_scales=True)
        scores = (q @ k.T) * scale
        output[positions] = torch.softmax(scores, dim=-1) @ v
        lse[positions] = torch.logsumexp(scores, dim=-1)
    return output, lse
