# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Fixed-length BSND attention on Ascend 950."""

import math
import os
from collections import OrderedDict
from functools import lru_cache
from threading import Lock

import torch

import catlass.tla as tla
from catlass.tla.runtime import from_dlpack

from .block_sparsity import _INT32_MAX, _tile_grid, validate_block_sparse
from .flash_fwd import flex_attention_kernel
from .modifiers import validate_modifiers

_TLA_DTYPES = {
    torch.float16: tla.Float16,
    torch.bfloat16: tla.BFloat16,
    torch.float32: tla.Float32,
    torch.int32: tla.Int32,
}

_FLOAT32_MAX = torch.finfo(torch.float32).max
# DLPack element types supported for callback tensors on this frontend.
_AUX_DTYPES = {
    torch.bool,
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
    torch.uint16,
    torch.uint32,
    torch.uint64,
}

_compiled_kernels = OrderedDict()
_compile_lock = Lock()
_TRUTHY = frozenset(("1", "true", "yes", "on", "y"))


@lru_cache(maxsize=None)
def _core_counts(device_index):
    props = torch.npu.get_device_properties(device_index)
    return max(1, int(props.cube_core_num)), max(1, int(props.vector_core_num))


def _cube_cores(device_index):
    return _core_counts(device_index)[0]


def _vector_cores(device_index):
    return _core_counts(device_index)[1]


@lru_cache(maxsize=1)
def _storage_format_query():
    import torch_npu

    return torch_npu.get_npu_format


def _compilation_key(block_tensors, aux_tensors, aux_scalars, constants, device):
    """Describe the static tensor and callback contract.

    Runtime addresses, contents and scalar values are deliberately absent.
    Callback code and captured static values must remain unchanged during reuse.
    """

    # The classifier owns contiguous int32 outputs of known rank and KV width.
    # Forward binds int32 block tables as flat roots; its constants already carry
    # each table's logical strides. Only the root sizes and absent slots vary.
    return (
        device,
        tuple(t.numel() if t is not None else None for t in block_tensors),
        None if aux_tensors is None else tuple((t.shape, t.stride(), t.dtype) for t in aux_tensors),
        None if aux_scalars is None else tuple(map(type, aux_scalars)),
        constants,
    )


def _compile_kernel(kernel, key, compile_args):
    """Reuse only the executable; every call supplies fresh launch arguments."""
    cache_enabled = os.getenv("CATLASS_DSL_CACHE", "1").strip().lower() in _TRUTHY
    force_recompile = os.getenv("CATLASS_DSL_FORCE_RECOMPILE", "0").strip().lower() in _TRUTHY
    if not cache_enabled or force_recompile:
        return tla.compile(kernel, *compile_args(), options="--npu-arch 3510")
    key = (kernel.fn, key)
    with _compile_lock:
        compiled = _compiled_kernels.get(key)
        if compiled is None:
            compiled = tla.compile(kernel, *compile_args(), options="--npu-arch 3510")
            _compiled_kernels[key] = compiled
            if len(_compiled_kernels) > 128:
                _compiled_kernels.popitem(last=False)
        else:
            _compiled_kernels.move_to_end(key)
        return compiled


def _validate_storage(tensor):
    if _storage_format_query()(tensor) not in (0, 2):
        raise ValueError("flex attention requires plain ND/NCHW storage")


def _flat_sample(tensor, span=None):
    if tensor is None:
        return None
    # The static pointer ABI uses a flat, dense GM root at launch.
    return tla.make_fake_tensor(
        _TLA_DTYPES[tensor.dtype],
        (tensor.numel() if span is None else span,),
        (1,),
        layout_tag=tla.arch.RowMajor,
    )


def _validate_aux(aux_tensors, aux_scalars, device):
    if aux_tensors is not None and not isinstance(aux_tensors, (tuple, list)):
        raise TypeError("aux_tensors must be None, a tuple or a list of tensors")
    if aux_scalars is not None and not isinstance(aux_scalars, (tuple, list)):
        raise TypeError("aux_scalars must be None, a tuple or a list of scalars")
    for index, tensor in enumerate(aux_tensors or ()):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"aux_tensors[{index}] must be a Tensor")
        if tensor.ndim == 0:
            raise ValueError(f"aux_tensors[{index}] must have at least one dimension")
        if tensor.dtype not in _AUX_DTYPES:
            raise TypeError(f"aux_tensors[{index}] has unsupported dtype {tensor.dtype}")
        if tensor.device != torch.device(device) or not tensor.is_contiguous():
            raise ValueError(f"aux_tensors[{index}] must be contiguous on {device}")
        _validate_storage(tensor)
        if tensor.numel() == 0:
            raise ValueError(f"aux_tensors[{index}] must be nonempty")
        if tensor.requires_grad:
            raise ValueError("auxiliary tensors are read-only inference inputs")
    for index, value in enumerate(aux_scalars or ()):
        if not isinstance(value, (bool, int, float, tla.Numeric)):
            raise TypeError(f"aux_scalars[{index}] must be a scalar")
        if isinstance(value, int) and not -(2**31) <= value <= _INT32_MAX:
            raise ValueError(f"aux_scalars[{index}] must fit signed int32")
        if isinstance(value, float) and math.isfinite(value) and abs(value) > _FLOAT32_MAX:
            raise ValueError(f"aux_scalars[{index}] exceeds the finite float32 range")
    return (
        None if aux_tensors is None else list(aux_tensors),
        tuple(aux_scalars) if aux_scalars else None,
    )


def _prepare_input(tensor, seq_len, heads, dim):
    """Bind logical BSND with a positive, representable GM-to-L1 row stride."""
    b_stride, s_stride, h_stride, d_stride = tensor.stride()
    # A singleton row has no successor. Its reported stride can even be zero.
    if seq_len == 1:
        s_stride = dim
    if (
        d_stride == 1
        and 0 < s_stride <= 65535  # ND2NZ srcDValue, in elements
        and (b_stride | s_stride | h_stride) % 8 == 0  # FP16/BF16: 16 bytes
        and tensor.data_ptr() % 16 == 0
    ):
        return tensor, (b_stride, s_stride, h_stride)

    # A contiguous slice can have an unaligned start. clone guarantees fresh storage.
    # When H*D exceeds srcDValue, pack sequence rows adjacently in physical BNSD.
    if seq_len > 1 and heads * dim > 65535:
        packed = tensor.transpose(1, 2).clone(memory_format=torch.contiguous_format)
        tensor = packed.transpose(1, 2)
    else:
        tensor = tensor.clone(memory_format=torch.contiguous_format)
    b_stride, s_stride, h_stride, _ = tensor.stride()
    return tensor, (b_stride, dim if seq_len == 1 else s_stride, h_stride)


def _input_sample(tensor, strides):
    # Describe the physical span from data_ptr(), including gaps or overlapping rows.
    b, s, h, d = tensor.shape
    span = (b - 1) * strides[0] + (s - 1) * strides[1] + (h - 1) * strides[2] + d
    return _flat_sample(tensor, span)


def _validate_inputs(q, k, v):
    for name, tensor in (("q", q), ("k", k), ("v", v)):
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 4:
            raise ValueError(f"{name} must be a rank-4 BSND Tensor")
        if tensor.device.type != "npu" or tensor.device != q.device:
            raise ValueError("q, k and v must be on the same NPU")
        _validate_storage(tensor)
        if tensor.requires_grad:
            raise ValueError("this example supports inference forward only")
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("q, k and v must use FP16 or BF16")
    if k.dtype != q.dtype or v.dtype != q.dtype:
        raise TypeError("q, k and v must have the same dtype")
    qs, ks = q.shape, k.shape
    if ks != v.shape or qs[0] != ks[0]:
        raise ValueError("k/v shapes and q/k batch sizes must match")
    if qs[3] not in (64, 96, 128) or min(qs) <= 0 or min(ks) <= 0:
        raise ValueError("head dimension must be 64, 96 or 128 and dimensions nonempty")
    if qs[3] != ks[3]:
        raise ValueError("Q, K and V head dimensions must match")
    if qs[2] % ks[2]:
        raise ValueError("Q head count must be divisible by KV head count")
    return qs, ks


def _resolve_window(causal, window_size, mask_mod, q_len, kv_len):
    if not isinstance(window_size, (tuple, list)):
        raise TypeError("window_size must be a pair (left, right)")
    if len(window_size) != 2:
        raise ValueError("window_size must have exactly two entries (left, right)")
    left, right = window_size
    for bound in window_size:
        if bound is not None and type(bound) is not int:
            raise TypeError("each window_size entry must be None or an integer (excluding bool)")
    if mask_mod is not None:
        return None, None
    if causal:
        right = 0
    # With bottom-right alignment the largest distances to a valid key
    # are Sk - 1 to the left and Sq - 1 to the right.
    if left is not None and (left < 0 or left >= kv_len - 1):
        left = None
    if right is not None and (right < 0 or right >= q_len - 1):
        right = None
    # Check the intermediate sums in both the tile interval and per-token mask.
    if left is not None and q_len - 1 + kv_len > _INT32_MAX:
        raise ValueError("window_size left coordinate exceeds signed int32")
    if right is not None and max(q_len + kv_len, kv_len + right + 127) > _INT32_MAX:
        raise ValueError("window_size right coordinate exceeds signed int32")
    return left, right


def flash_attn_func(
    q,
    k,
    v,
    *,
    softmax_scale=None,
    causal=False,
    window_size=(None, None),
    score_mod=None,
    mask_mod=None,
    aux_tensors=None,
    aux_scalars=None,
    block_sparse_tensors=None,
    return_lse=False,
):
    """Return (O, LSE), with LSE=None when not requested.

    A mask alone applies to all KV blocks; sparse execution requires explicit
    block metadata. Modifiers consume scaled scores and Q-head indices.
    """
    q_shape, k_shape = _validate_inputs(q, k, v)
    batch, q_len, q_heads, head_dim = q_shape
    _, kv_len, kv_heads, _ = k_shape
    q_tiles, _ = _tile_grid(batch, q_heads, q_len, kv_len)
    window_left, window_right = _resolve_window(causal, window_size, mask_mod, q_len, kv_len)
    try:
        scale = float(softmax_scale) if softmax_scale is not None else 1 / math.sqrt(head_dim)
    except OverflowError as exc:
        raise ValueError("softmax_scale exceeds the float32 range") from exc
    if not math.isfinite(scale) or abs(scale) > _FLOAT32_MAX:
        raise ValueError("softmax_scale must be finite and within the float32 range")
    mask_uses_simd, score_uses_simd = validate_modifiers(mask_mod, score_mod)
    aux_tensors, aux_scalars = _validate_aux(aux_tensors, aux_scalars, q.device)
    with torch.npu.device(q.device):
        # Dense/window execution computes its block interval on device.
        sparse = (
            validate_block_sparse(
                block_sparse_tensors,
                batch_size=batch,
                num_heads_q=q_heads,
                seqlen_q=q_len,
                seqlen_k=kv_len,
                device=q.device,
            )
            if block_sparse_tensors is not None
            else None
        )
        sparse_tensors = sparse.tensors if sparse is not None else ()
        for tensor in sparse_tensors:
            if tensor is not None:
                _validate_storage(tensor)
        # Protect the original storage across streams for both raw-pointer reads
        # and asynchronous input copies. Copied buffers are allocated on this stream.
        stream = torch.npu.current_stream(q.device)
        for tensor in (q, k, v, *sparse_tensors, *(aux_tensors or ())):
            if tensor is not None:
                tensor.record_stream(stream)
        q, q_strides = _prepare_input(q, q_len, q_heads, head_dim)
        k, k_strides = _prepare_input(k, kv_len, kv_heads, head_dim)
        v, v_strides = _prepare_input(v, kv_len, kv_heads, head_dim)
        input_strides = (q_strides, k_strides, v_strides)
        out = torch.empty(q_shape, device=q.device, dtype=q.dtype)
        lse = torch.empty((batch, q_heads, q_len), device=q.device, dtype=torch.float32) if return_lse else None
        runtime_args = (
            q,
            k,
            v,
            out,
            lse,
            sparse_tensors if sparse is not None else None,
            aux_tensors,
            aux_scalars,
        )
        constants = (
            batch,
            q_heads,
            kv_heads,
            q_len,
            kv_len,
            scale,
            q.dtype == torch.float16,
            mask_mod,
            score_mod,
            window_left,
            window_right,
            mask_uses_simd,
            score_uses_simd,
            head_dim,
            sparse.strides if sparse is not None else None,
        )
        # Q/K/V extents and dtype are already recorded in constants. Strides and
        # the optional LSE pointer complete the static ABI; addresses vary per call.
        key = (
            _compilation_key(sparse_tensors, aux_tensors, aux_scalars, constants, q.device),
            input_strides,
            lse is not None,
            # The fixed signature canonicalizes constant types. Preserve signed zero in the scale.
            scale == 0 and math.copysign(1.0, scale) < 0,
        )

        def compile_args():
            block_samples = tuple(_flat_sample(t) for t in sparse_tensors) if sparse is not None else None
            aux_samples = (
                [from_dlpack(t, layout_tag=tla.arch.RowMajor) for t in aux_tensors] if aux_tensors is not None else None
            )
            return (
                _input_sample(q, q_strides),
                _input_sample(k, k_strides),
                _input_sample(v, v_strides),
                _flat_sample(out),
                _flat_sample(lse),
                block_samples,
                aux_samples,
                aux_scalars,
                *constants,
                input_strides,
            )

        compiled = _compile_kernel(flex_attention_kernel, key, compile_args)
        tasks = batch * q_heads * q_tiles
        cores = _cube_cores(q.device.index)
        compiled(*runtime_args, block_num=min(tasks, cores), stream=stream)
        return out, lse
