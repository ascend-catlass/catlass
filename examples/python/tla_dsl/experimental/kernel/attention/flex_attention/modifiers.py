# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Explicit scalar/vector callback contracts and score/mask stages."""

import inspect

import catlass.tla as tla
from catlass.core_api import (
    MaskSSA,
    VectorSSA,
    _mask_ssa_type_for_mlir_value,
    _vector_ssa_type_for_mlir_value,
)


def simd(fn):
    """Declare a vector callback without wrapping or vectorizing its body.

    Coordinates are Int32 vectors, scores are Float32 vectors, and masks are
    predicates. Each lane computes its result from its logical coordinates,
    score and auxiliary inputs, independently of lane order and other tokens.
    """
    if not inspect.isfunction(fn):
        raise TypeError("simd expects a Python function or @tla.jit helper")
    fn._use_simd = True
    return fn


def uses_simd(fn) -> bool:
    return getattr(fn, "_use_simd", False) is True


def validate_callback(fn, kind: str) -> None:
    """Admit functions; argument binding follows the actual callback call."""
    if kind not in ("mask", "score"):
        raise ValueError(f"unknown modifier kind: {kind}")
    if fn is None:
        return
    if not inspect.isfunction(fn):
        raise TypeError(f"{kind}_mod must be a Python function or @tla.jit helper")


def validate_modifiers(mask_mod, score_mod) -> tuple[bool, bool]:
    """Validate callbacks and independently select their execution modes."""
    validate_callback(mask_mod, "mask")
    validate_callback(score_mod, "score")
    return uses_simd(mask_mod), uses_simd(score_mod)


@tla.jit
def call_mask_mod(mask_mod, b, h, q_idx, kv_idx, seqlen_info, aux_tensors, aux_scalars):
    if tla.const_expr(aux_scalars is not None):
        return mask_mod(b, h, q_idx, kv_idx, seqlen_info, aux_tensors, aux_scalars)
    return mask_mod(b, h, q_idx, kv_idx, seqlen_info, aux_tensors)


@tla.jit
def call_score_mod(score_mod, score, b, h, q_idx, kv_idx, seqlen_info, aux_tensors, aux_scalars):
    tensors = aux_tensors if aux_tensors is not None else ()
    if tla.const_expr(aux_scalars is not None):
        return score_mod(
            score,
            b,
            h,
            q_idx=q_idx,
            kv_idx=kv_idx,
            seqlen_info=seqlen_info,
            aux_tensors=tensors,
            aux_scalars=aux_scalars,
        )
    return score_mod(
        score,
        b,
        h,
        q_idx=q_idx,
        kv_idx=kv_idx,
        seqlen_info=seqlen_info,
        aux_tensors=tensors,
    )


def _validate_score_vector(score):
    """Inspect real frontend SSA metadata while tracing the vector helper."""
    if isinstance(score, VectorSSA):
        descriptor = _vector_ssa_type_for_mlir_value(score.value)
        # An unspecified valid-lane count uses the physical FP32 register width.
        if descriptor.element_type == "f32" and descriptor.valid_lanes in (None, 64):
            return
    raise TypeError("vector score_mod must return a Float32 VectorSSA with 64 lanes")


def _validate_mask_vector(keep):
    if isinstance(keep, MaskSSA):
        if _mask_ssa_type_for_mlir_value(keep.value).physical_lanes == 64:
            return
    raise TypeError("vector mask_mod must return a MaskSSA with 64 predicate lanes")


@tla.jit
def apply_score_mod_and_mask_mod(
    score,
    b,
    h,
    q_idx,
    kv_idx,
    info,
    aux_tensors,
    aux_scalars,
    mask_mod,
    score_mod,
    apply_mask: tla.Constexpr[bool],
    use_simd: tla.Constexpr[bool],
):
    """Apply score then mask to one scaled scalar or Float32x64 vector.

    The caller owns iteration and coordinate bounds. Full sparse blocks skip
    only the mask callback; execution mode is fixed before entering the VF.
    """
    if tla.const_expr(score_mod is not None):
        score = call_score_mod(score_mod, score, b, h, q_idx, kv_idx, info, aux_tensors, aux_scalars)
        if tla.const_expr(use_simd):
            _validate_score_vector(score)
    if tla.const_expr(mask_mod is not None):
        if tla.const_expr(apply_mask):
            keep = call_mask_mod(mask_mod, b, h, q_idx, kv_idx, info, aux_tensors, aux_scalars)
            if tla.const_expr(use_simd):
                _validate_mask_vector(keep)
                padding = tla.full(float("-inf"), tla.Float32)
            else:
                padding = tla.Float32(float("-inf"))
            score = tla.where(keep, score, padding)
    return score


# Physical score row pitch in FP32 elements.
SCORE_PITCH = 64
MIN_NORMAL_F32 = 2.0**-126


def score_row(scores, key):
    return tla.make_tensor(scores.ptr + key * SCORE_PITCH, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))


def query_coordinates(q_start, rows, q_len):
    valid, _ = tla.update_mask(rows, dtype=tla.Float32)
    q = tla.arange(q_start, dtype=tla.Int32)
    return tla.where(valid, q, tla.full(q_len - 1, tla.Int32)), valid


@tla.jit
def scalar_callbacks(scores, rows, positions, mods, mask_mod, score_mod, apply_scale):
    q0, k0, batch, head = positions
    info = mods.seqlen_info
    with tla.vec.func(mode="simt", thread_block_dim=512):
        tid, _, _ = tla.arch.thread_idx()
        for index in tla.range(tid, 8192, 512):
            row = index % 64
            key = k0 + index // 64
            if (row < rows) & (key < info.seqlen_k):
                value = scores[index // 64, row]
                if tla.const_expr(apply_scale):
                    value = value * mods.scale
                scores[index // 64, row] = apply_score_mod_and_mask_mod(
                    value,
                    batch,
                    head,
                    q0 + row,
                    key,
                    info,
                    mods.aux_tensors,
                    mods.aux_scalars,
                    mask_mod,
                    score_mod,
                    True,
                    False,
                )
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def vector_score_before_scalar_mask(scores, rows, columns, positions, mods):
    """A scalar mask consumes the scores written by this vector pass."""
    q0, k0, batch, head = positions
    with tla.vec.func(mode="simd"):
        q, _ = query_coordinates(q0, rows, mods.seqlen_info.seqlen_q)
        zero = tla.full(0, tla.Int32)
        for key in tla.range(columns):
            line = tla.tile_view(scores, tla.make_shape(1, 64), tla.make_coord(key, 0))
            value = line.load() * mods.scale
            value = call_score_mod(
                mods.score_mod,
                value,
                zero + batch,
                zero + head,
                q,
                zero + (k0 + key),
                mods.seqlen_info,
                mods.aux_tensors,
                mods.aux_scalars,
            )
            _validate_score_vector(value)
            line.store(value)
    tla.pipe_barrier(tla.pipes.ALL)
