# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Front-end checks for both execution modes and independent score/mask dispatch."""

import pytest

pytest.importorskip("torch")
import catlass.tla as tla
from catlass.base_dsl import BaseDSL
from catlass.execution_lowering import UnsupportedExecutionLowering
from experimental.kernel.attention.flex_attention import simd
from experimental.kernel.attention.flex_attention.interface import _resolve_window
from experimental.kernel.attention.flex_attention.modifiers import uses_simd
from experimental.kernel.attention.flex_attention.flash_fwd import flex_attention_kernel


@pytest.mark.parametrize(
    ("window", "expected"),
    [
        ((-1, 0), (None, 0)),
        ((None, 0), (None, 0)),
        ((3, -7), (3, None)),
        ((-1, -1), (None, None)),
        ([0, 0], (0, 0)),
        ((5, 2), (5, 2)),
        ((6, 3), (None, None)),
        ((2**31 - 1, 2**64), (None, None)),
    ],
)
def test_window_bounds(window, expected):
    assert _resolve_window(False, window, None, q_len=4, kv_len=7) == expected


def test_window_precedence():
    assert _resolve_window(True, (2, -1), None, q_len=4, kv_len=7) == (2, 0)
    assert _resolve_window(True, (2, 1), upper_bound_mask, q_len=4, kv_len=7) == (
        None,
        None,
    )


@pytest.mark.parametrize(
    ("window", "error"),
    [
        (None, TypeError),
        ((1,), ValueError),
        ((1, 2, 3), ValueError),
        ((True, 0), TypeError),
        ((1, 0.5), TypeError),
    ],
)
def test_invalid_window(window, error):
    with pytest.raises(error, match="window_size"):
        _resolve_window(False, window, None, q_len=4, kv_len=7)


def upper_bound_mask(b, h, q_idx, kv_idx, seqlen_info, aux_tensors, aux_scalars):
    return kv_idx <= q_idx + aux_scalars[0]


@simd
def vector_upper_bound_mask(b, h, q_idx, kv_idx, seqlen_info, aux_tensors, aux_scalars):
    return tla.cmp(kv_idx, q_idx + aux_scalars[0], "le")


def scale_score(value, b, h, *, q_idx, kv_idx, seqlen_info, aux_tensors, aux_scalars):
    return value * aux_scalars[1]


@simd
def vector_scale_score(
    value, b, h, *, q_idx, kv_idx, seqlen_info, aux_tensors, aux_scalars
):
    return value * aux_scalars[1]


def lower_modifiers(mask, score):
    def fake(dtype, n):
        return tla.make_fake_tensor(dtype, (n,), (1,), layout_tag=tla.arch.RowMajor)

    q = fake(tla.Float16, 17 * 2 * 64)
    kv = fake(tla.Float16, 129 * 64)
    args = (
        q,
        kv,
        kv,
        q,
        fake(tla.Float32, 34),
        None,
        None,
        (64, 0.75),
        1,
        2,
        1,
        17,
        129,
        64**-0.5,
        True,
        mask,
        score,
        None,
        None,
        uses_simd(mask),
        uses_simd(score),
        64,
        None,
        ((17 * 128, 128, 64), (129 * 64, 64, 64), (129 * 64, 64, 64)),
    )
    mod = BaseDSL()._lower(
        flex_attention_kernel.fn,
        kind="kernel",
        options=dict(flex_attention_kernel.options),
        location=flex_attention_kernel.decorator_location,
        type_args=args,
    )
    return mod.asm()


@pytest.mark.parametrize("mask", [upper_bound_mask, vector_upper_bound_mask])
@pytest.mark.parametrize("score", [scale_score, vector_scale_score])
def test_mixed_modifiers_lower(mask, score):
    assert "flex_attention_kernel" in lower_modifiers(mask, score)


@simd
def short_score(value, b, h, *, q_idx, kv_idx, seqlen_info, aux_tensors, aux_scalars):
    return value.reduce(
        tla.ReductionOp.ADD,
        mask=tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32),
    )


@simd
def integer_score(value, b, h, *, q_idx, kv_idx, seqlen_info, aux_tensors, aux_scalars):
    return kv_idx


@simd
def scalar_mask(b, h, q_idx, kv_idx, seqlen_info, aux_tensors, aux_scalars):
    return True


@simd
def wrong_width_mask(b, h, q_idx, kv_idx, seqlen_info, aux_tensors, aux_scalars):
    return tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float16)


@pytest.mark.parametrize(
    ("mask", "score", "message"),
    [
        (vector_upper_bound_mask, short_score, "Float32 VectorSSA with 64 lanes"),
        (vector_upper_bound_mask, integer_score, "Float32 VectorSSA with 64 lanes"),
        (scalar_mask, vector_scale_score, "MaskSSA with 64 predicate lanes"),
        (wrong_width_mask, vector_scale_score, "MaskSSA with 64 predicate lanes"),
    ],
)
def test_invalid_vector_callback_result(mask, score, message):
    exc_info = pytest.raises(UnsupportedExecutionLowering, lower_modifiers, mask, score)
    assert exc_info.match(message)


def test_wide_dense_sequence_stride_is_packed_per_head():
    import torch
    from experimental.kernel.attention.flex_attention.interface import _prepare_input

    dim = 64
    heads = 1024
    tensor = (
        torch.arange(2 * heads * dim, dtype=torch.float32)
        .half()
        .reshape(1, 2, heads, dim)
    )
    packed, strides = _prepare_input(tensor, *tensor.shape[1:])
    assert packed.data_ptr() != tensor.data_ptr()
    assert strides[1] == dim
    torch.testing.assert_close(packed, tensor)


def test_wide_head_offset_lowering():
    from experimental.kernel.attention.flex_attention.flash_fwd import _head_offset

    @tla.kernel
    def offset_probe(dst: tla.Tensor):
        b = tla.arch.block_idx()
        dst[0] = _head_offset(b, 0, 3, 1, 2**30, 64)

    dst = tla.make_fake_tensor(tla.Int64, (1,), (1,), layout_tag=tla.arch.RowMajor)
    lowered = (
        BaseDSL()
        ._lower(
            offset_probe.fn,
            kind="kernel",
            options=dict(offset_probe.options),
            location=offset_probe.decorator_location,
            type_args=(dst,),
        )
        .asm()
    )
    assert any(
        "arith.muli" in line and ": i64" in line for line in lowered.splitlines()
    )


def test_signed_coordinate_limits():
    from experimental.kernel.attention.flex_attention.block_sparsity import (
        _check_index_capacity,
        _tile_grid,
    )

    limit = 2**31 - 1
    length = 2**31 - 128
    assert _tile_grid(1, 1, length, length) == (length // 128,) * 2
    for q, k in ((length + 1, 1), (1, length + 1)):
        with pytest.raises(ValueError, match="seqlen"):
            _tile_grid(1, 1, q, k)
    assert _tile_grid(limit, 1, 1, 1) == (1, 1)
    with pytest.raises(ValueError, match="query tiles"):
        _tile_grid(limit + 1, 1, 1, 1)
    _check_index_capacity(limit + 1, "full")
    with pytest.raises(ValueError, match="full"):
        _check_index_capacity(limit + 2, "full")
    # Exercise the last representable intermediate, then one element beyond.
    assert _resolve_window(False, (1, None), None, 257, limit - 256) == (1, None)
    with pytest.raises(ValueError, match="left"):
        _resolve_window(False, (1, None), None, 258, limit - 256)
    assert _resolve_window(False, (None, 1), None, 3, limit - 128) == (None, 1)
    with pytest.raises(ValueError, match="right"):
        _resolve_window(False, (None, 1), None, 3, limit - 127)


def test_aux_scalar_abi_bounds():
    from experimental.kernel.attention.flex_attention.interface import _validate_aux
    import torch

    import math

    largest = torch.finfo(torch.float32).max
    values = (
        False,
        -(2**31),
        2**31 - 1,
        tla.Int64(2**40),
        -largest,
        largest,
        float("inf"),
        float("-inf"),
        float("nan"),
    )
    _, checked = _validate_aux(None, values, "cpu")
    assert checked[:-1] == values[:-1] and math.isnan(checked[-1])
    for invalid in (-(2**31) - 1, 2**31, largest * 2, -largest * 2):
        with pytest.raises(ValueError, match=r"aux_scalars\[1\]"):
            _validate_aux(None, [0, invalid], "cpu")


def test_sparse_index_limit_uses_physical_table_capacity():
    import torch
    from experimental.kernel.attention.flex_attention.block_sparsity import _check_pair
    from experimental.kernel.attention.flex_attention import compute_block_sparsity

    # Large logical B/H broadcast from one physical row of heads. Meta tensors
    # exercise both sides of the i32 address limit without allocating storage.
    q_tiles, kv_tiles = 32768, 65537
    counts = torch.empty((1, 1, q_tiles), dtype=torch.int32, device="meta")
    for capacity in (kv_tiles - 1, kv_tiles):
        indices = counts.new_empty((1, 1, q_tiles, capacity))
        args = (counts, indices, "mask", (32, 16, q_tiles, kv_tiles), counts.device)
        if capacity == kv_tiles:
            with pytest.raises(ValueError, match="mask block table offset"):
                _check_pair(*args)
        else:
            _check_pair(*args)

    with pytest.raises(ValueError, match="classifier block table offset"):
        compute_block_sparsity(
            128, 128, 1, 1, 128 * q_tiles, 128 * kv_tiles, upper_bound_mask, None, "cpu"
        )

def test_warm_compile_cache_observes_environment(monkeypatch):
    from collections import OrderedDict
    from experimental.kernel.attention.flex_attention import interface

    monkeypatch.setattr(interface, "_compiled_kernels", OrderedDict())
    monkeypatch.setattr(interface.tla, "compile", lambda *a, **kw: object())
    monkeypatch.setenv("CATLASS_DSL_CACHE", "1")
    monkeypatch.setenv("CATLASS_DSL_FORCE_RECOMPILE", "0")

    def compile_once():
        return interface._compile_kernel(flex_attention_kernel, (), tuple)

    cached = compile_once()
    assert compile_once() is cached
    for var, value, reset in (("CATLASS_DSL_CACHE", "0", "1"), ("CATLASS_DSL_FORCE_RECOMPILE", "1", "0")):
        monkeypatch.setenv(var, value)
        assert compile_once() is not cached
        monkeypatch.setenv(var, reset)
        assert compile_once() is cached


def test_reused_sparse_layout_checks_current_tensor_metadata():
    import torch
    from experimental.kernel.attention.flex_attention.block_sparsity import _check_pair

    device = torch.device("cpu")
    counts = torch.zeros((1, 1, 2), dtype=torch.int32)
    indices = torch.zeros((1, 1, 2, 3), dtype=torch.int32)
    args = (counts, indices, "mask", (2, 4, 2, 3), device)
    _check_pair(*args)
    indices.resize_(1, 1, 3, 2)
    with pytest.raises(ValueError, match="extents"):
        _check_pair(*args)
    indices.transpose_(2, 3)
    with pytest.raises(ValueError, match="contiguous"):
        _check_pair(*args)


def test_score_pitch_matches_cube_and_vector_storage(monkeypatch):
    import re
    from experimental.kernel.attention.flex_attention import flash_fwd, modifiers

    ub_sizes = {}
    for pitch in (64, 72):
        monkeypatch.setattr(modifiers, "SCORE_PITCH", pitch)
        monkeypatch.setattr(flash_fwd, "SCORE_PITCH", pitch)
        ir = lower_modifiers(vector_upper_bound_mask, vector_scale_score)
        assert f"!tla.shape<?,128>, !tla.stride<{pitch},1>" in ir
        assert f"!tla.shape<128,64>, !tla.stride<{pitch},1>" in ir
        ub_sizes[pitch] = sum(int(n) for n in re.findall(r"tla.alloc_ptr\{size_bytes = (\d+)\} -> !tla.ptr<[^,]+, ub,", ir))
    assert ub_sizes[72] - ub_sizes[64] == 2 * 128 * (72 - 64) * 4
