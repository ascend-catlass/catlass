# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Flex Attention block metadata and metadata-only validation.

The public Flex Attention representation describes partial and full 128 x 128 blocks.
Compact index capacities and independent batch/head broadcasting are accepted.
Only entries before each count are meaningful. The kernel consumes partial
then full blocks directly, preserving the order within each caller-owned list.
"""

from __future__ import annotations

from functools import lru_cache
from math import prod
from typing import Any, NamedTuple

import torch


BLOCK_SIZE = 128
_INT32_MAX = 2**31 - 1
_PARTIAL_BLOCK = 0
_FULL_BLOCK = 1


class BlockSparseTensorsTorch(NamedTuple):
    """Flex Attention-compatible field order with fixed-length forward support.

    Forward reads mask_block_cnt and mask_block_idx for partial tiles. The
    optional full_block_cnt and full_block_idx describe tiles that skip mask_mod.
    block_size identifies the 128 x 128 tiling. The other five fields stay None.

    Counts and indices are NPU int32 tensors. Counts have shape [B,Hq,Tq].
    Indices add a capacity dimension from zero to the number of KV blocks.
    Each tensor can broadcast batch and head independently. Only entries before
    each count are read.
    """

    mask_block_cnt: Any
    mask_block_idx: Any
    full_block_cnt: Any = None
    full_block_idx: Any = None
    cu_total_m_blocks: Any = None
    cu_block_idx_offsets: Any = None
    block_size: tuple[int, int] | None = None
    dq_write_order: Any = None
    dq_write_order_full: Any = None
    spt: bool | None = None


class _SparseMetadata(NamedTuple):
    """Original tensors and independent B/H/Q strides for kernel binding.

    Empty indices bind as None, so DLPack never sees a zero-capacity tensor.
    Their strides still describe capacity and batch/head broadcasting.
    """

    tensors: tuple
    strides: tuple


def _tile_grid(batch, heads, sq, sk):
    # Device coordinates round up to whole tiles in signed i32.
    if max(sq, sk) > _INT32_MAX - (BLOCK_SIZE - 1):
        raise ValueError("seqlen_q and seqlen_k must be <= 2**31 - 128")
    q_tiles = (sq + BLOCK_SIZE - 1) // BLOCK_SIZE
    if batch * heads * q_tiles > _INT32_MAX:
        raise ValueError("batch * query heads * query tiles must fit signed int32")
    return q_tiles, (sk + BLOCK_SIZE - 1) // BLOCK_SIZE


def _check_index_capacity(elements, name):
    # Contiguous storage; singleton batch/head dimensions broadcast with stride zero.
    if elements - 1 > _INT32_MAX:
        raise ValueError(f"{name} block table offset must fit signed int32")


def _dimensions(batch_size, num_heads_q, seqlen_q, seqlen_k):
    for name, value in (
        ("batch_size", batch_size),
        ("num_heads_q", num_heads_q),
        ("seqlen_q", seqlen_q),
        ("seqlen_k", seqlen_k),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    return (
        batch_size,
        num_heads_q,
        *_tile_grid(batch_size, num_heads_q, seqlen_q, seqlen_k),
    )


def _require_npu(device):
    device = torch.device(device)
    if device.type != "npu":
        raise ValueError("Flex Attention block sparsity requires an NPU device")
    if device.index is None:
        device = torch.device("npu", torch.npu.current_device())
    return device


def _same_device(actual, requested):
    return actual.type == requested.type and (requested.index is None or actual.index == requested.index)


def _check_pair(counts, indices, name, dimensions, device):
    for suffix, tensor in (("cnt", counts), ("idx", indices)):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name}_block_{suffix} must be a torch.Tensor")
        if tensor.dtype != torch.int32:
            raise TypeError(f"{name}_block_{suffix} must have dtype torch.int32")
        if not _same_device(tensor.device, device):
            raise ValueError(f"{name}_block_{suffix} must be on {device}")
        if not tensor.is_contiguous():
            raise ValueError(f"{name}_block_{suffix} must be contiguous")
    if counts.device != indices.device:
        raise ValueError(f"{name} counts and indices must be on the same NPU device")
    return _pair_layout(counts.shape, indices.shape, dimensions, name)


@lru_cache(maxsize=128)
def _pair_layout(count_shape, index_shape, dimensions, name):
    """Validate immutable extents and derive address strides for contiguous block tables."""
    batch_size, num_heads_q, q_tiles, kv_tiles = dimensions
    if len(count_shape) != 3:
        raise ValueError(f"{name}_block_cnt must have shape [B,Hq,Tq]")
    if count_shape[0] not in (1, batch_size) or count_shape[1] not in (1, num_heads_q) or count_shape[2] != q_tiles:
        raise ValueError(f"{name}_block_cnt has incompatible batch/head/Q extents")
    if len(index_shape) != 4:
        raise ValueError(f"{name}_block_idx must have shape [B,Hq,Tq,capacity]")
    if index_shape[0] not in (1, batch_size) or index_shape[1] not in (1, num_heads_q) or index_shape[2] != q_tiles:
        raise ValueError(f"{name}_block_idx has incompatible batch/head/Q extents")
    _check_index_capacity(prod(index_shape), name)
    capacity = index_shape[-1]
    if capacity > kv_tiles:
        raise ValueError(f"{name}_block_idx capacity must be <= {kv_tiles}")

    def strides(shape, width):
        return (
            shape[1] * q_tiles * width if shape[0] != 1 else 0,
            q_tiles * width if shape[1] != 1 else 0,
            width,
        )

    return strides(count_shape, 1), strides(index_shape, capacity)


def _validate_sparse_options(block_sparse, seqlen_q):
    for name in (
        "cu_total_m_blocks",
        "cu_block_idx_offsets",
        "dq_write_order",
        "dq_write_order_full",
        "spt",
    ):
        if getattr(block_sparse, name) is not None:
            raise NotImplementedError(f"{name} is not supported by fixed-length forward")
    block_size = block_sparse.block_size
    if block_size is None:
        indices = block_sparse.mask_block_idx
        if indices is None or getattr(indices, "ndim", None) != 4:
            raise ValueError("mask_block_idx must have shape [B,Hq,Tq,capacity]")
        num_m_blocks = indices.shape[2]
        if num_m_blocks <= 0:
            raise ValueError("mask_block_idx must have a nonempty Q-block dimension")
        minimum = (seqlen_q + num_m_blocks - 1) // num_m_blocks
        maximum = seqlen_q if num_m_blocks == 1 else (seqlen_q - 1) // (num_m_blocks - 1)
        if minimum != maximum:
            raise ValueError("ambiguous Q block size; provide block_size=(128, 128)")
        block_size = (minimum, BLOCK_SIZE)
    if (
        not isinstance(block_size, (tuple, list))
        or len(block_size) != 2
        or any(type(size) is not int or size <= 0 for size in block_size)
    ):
        raise ValueError("block_size must contain two positive integers")
    if tuple(block_size) != (BLOCK_SIZE, BLOCK_SIZE):
        raise NotImplementedError("only block_size=(128, 128) is supported")


def validate_block_sparse(
    block_sparse: BlockSparseTensorsTorch,
    *,
    batch_size: int,
    num_heads_q: int,
    seqlen_q: int,
    seqlen_k: int,
    device: Any,
) -> _SparseMetadata:
    """Check metadata specifications without reading or changing tensor contents.

    Count bounds, active index bounds, uniqueness within/across lists and mask
    consistency are caller guarantees. No sorting or schedule is materialized.
    """
    if not isinstance(block_sparse, BlockSparseTensorsTorch):
        raise TypeError("block_sparse must be a BlockSparseTensorsTorch, not an opaque adapter")
    dimensions = _dimensions(batch_size, num_heads_q, seqlen_q, seqlen_k)
    _validate_sparse_options(block_sparse, seqlen_q)
    device = _require_npu(device)
    if (block_sparse.full_block_cnt is None) != (block_sparse.full_block_idx is None):
        raise ValueError("full_block_cnt and full_block_idx must both be present or None")
    partial = _check_pair(block_sparse.mask_block_cnt, block_sparse.mask_block_idx, "mask", dimensions, device)
    full = (None, None)
    if block_sparse.full_block_cnt is not None:
        full = _check_pair(block_sparse.full_block_cnt, block_sparse.full_block_idx, "full", dimensions, device)
    strides = (*partial, *full)
    bindings = (
        block_sparse.mask_block_cnt,
        block_sparse.mask_block_idx if partial[1][2] else None,
        block_sparse.full_block_cnt,
        block_sparse.full_block_idx if full[1] is not None and full[1][2] else None,
    )
    return _SparseMetadata(bindings, strides)
