#!/usr/bin/env python3
# -------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -------------------------------------------------------------------------------------------


import torch
from torch import Tensor


def ascend950_mla(
    query_nope: Tensor,
    query_rope: Tensor,
    key_cache: Tensor,
    key_rope_cache: Tensor,
    q_seqlens: Tensor,
    kv_seqlens: Tensor,
    block_table: Tensor,
) -> Tensor:
    """Run example 107's fixed-configuration Ascend 950 MLA kernel.

    Q has shapes [sum(q_seqlens), H, 512] and [sum(q_seqlens), H, 64].
    Paged latent/RoPE caches have shapes [num_blocks, 128, 1, 512/64].
    All four inputs are contiguous FP16/BF16 tensors on the same NPU.
    The latent cache is also V. H is 16/32/64/128; Q lengths are 1..4;
    KV lengths are 1..16384 and batch is 1..374. There is no attention mask; scale is 1/24.

    Lengths are int32/int64 vectors on CPU or the input NPU. block_table
    is contiguous NPU int32 [batch, ceil(max(kv_seqlens) / 128)].
    Returns [sum(q_seqlens), H, 512] on the input NPU with its dtype.
    """
    return torch.ops.catlass.ascend950_mla(
        query_nope,
        query_rope,
        key_cache,
        key_rope_cache,
        q_seqlens,
        kv_seqlens,
        block_table,
    )
