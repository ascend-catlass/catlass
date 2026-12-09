# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Fixed-length sequence information exposed to Flex Attention callbacks."""

from typing import NamedTuple


def create_seqlen_info(seqlen_q, seqlen_k, tile_n=128):
    return SeqlenInfoQK(
        offset_q=0,
        offset_k=0,
        padded_offset_q=0,
        padded_offset_k=0,
        seqlen_q=seqlen_q,
        seqlen_k=seqlen_k,
        m_block_offset=0,
        block_idx_offset=0,
        num_n_blocks=(seqlen_k + tile_n - 1) // tile_n,
    )


class SeqlenInfoQK(NamedTuple):
    """Fixed-length callbacks use seqlen_q, seqlen_k and num_n_blocks.

    For a fixed-length batch, all offsets are zero and all variable-length flags are false.
    """

    offset_q: int
    offset_k: int
    padded_offset_q: int
    padded_offset_k: int
    seqlen_q: int
    seqlen_k: int
    m_block_offset: int
    block_idx_offset: int
    num_n_blocks: int
    has_cu_seqlens_q: bool = False
    has_cu_seqlens_k: bool = False
    has_seqused_q: bool = False
    has_seqused_k: bool = False
    has_cu_block_idx_offsets: bool = False

    create = staticmethod(create_seqlen_info)
