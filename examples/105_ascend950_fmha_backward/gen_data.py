#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Data generator for example 105 (Ascend 950 FMHA backward).

Generates one case into <data_path> (default <example_dir>/data):
  shape_info.json + q/k/v/o/d_o/lse/cu_seqlens_q/cu_seqlens_kv + golden_dq/dk/dv

The golden values are computed in FP32 with numpy only (no block tiling), following the
FAv2 backward formulas the example implements:
    S = scale * (Q @ K^T) + mask ; P = exp(S - LSE) ; O = P @ V
    D = rowsum(dO * O) ; dS = P * (dO @ V^T - D)
    dQ = scale * (dS @ K) ; dK = scale * (dS^T @ Q) ; dV = P^T @ dO

O and LSE must come from the forward pass: the kernel recomputes P from the global LSE.

Usage:
  python gen_data.py <batch> <seqlen_list> <num_heads> <kv_heads> <head_size> <mask> <dtype> [data_path]

  seqlen_list: comma separated per-batch sequence lengths (q == kv, self attention only);
               a single value is broadcast to every batch entry.
  mask       : 0 = no mask, 1 = left-up causal mask.
  dtype      : half | bf16.

Example:
  python gen_data.py 2 256,128 8 1 128 1 half
"""

import json
import os
import sys

import numpy as np
from ml_dtypes import bfloat16

WORKSPACE = os.path.dirname(os.path.abspath(__file__))

SUPPORTED_HEAD_SIZE = (64, 128, 192, 256)
# Value used to fill masked positions (-inf approximation), same as ops_transformer FAG.
MASK_MIN_VALUE = -40000.0
# Memory budget for the row-blocked S matrix ([rows, numHeads, seqlen] bytes).
ROW_BLOCK_MEM_BUDGET = 256 * 1024 * 1024
SEED = 1000


def to_dtype(dtype_str):
    if dtype_str == "half":
        return np.float16
    if dtype_str == "bf16":
        return bfloat16
    raise ValueError("unsupported dtype: " + dtype_str + " (must be half or bf16)")


def cast_back(tensor, dtype_np):
    """Quantize a FP32 tensor to the input dtype and back, simulating input quantization."""
    return tensor.astype(dtype_np).astype(np.float32)


def gen_seq(qi, ki, vi, doi, scale, use_mask, dtype_np):
    """Forward + backward of a single sequence, processed in row blocks.

    Args:
        qi/ki/vi/doi: [s, numHeads, D] FP32 (K/V already broadcast over the GQA group)
        scale: softmax scale
        use_mask: apply the left-up causal mask
        dtype_np: input dtype, used to quantize O
    Returns:
        oi [s,N,H], lsei [s,N], dqi [s,N,H], dk_raw [s,N,H], dv_raw [s,N,H]
    """
    slen, num_heads, _ = qi.shape
    rows = max(1, min(256, ROW_BLOCK_MEM_BUDGET // max(1, num_heads * slen * 4)))

    oi = np.zeros_like(qi)
    lsei = np.zeros((slen, num_heads), dtype=np.float32)
    dqi = np.zeros_like(qi)
    dk_raw = np.zeros_like(qi)  # not scaled yet, not reduced over the GQA group
    dv_raw = np.zeros_like(qi)

    kv_offsets = np.arange(slen, dtype=np.int64)  # causal mask: j > i

    def bmm_S(a_rnd, b_snd):  # [R,N,D] x [s,N,D] -> [R,N,s] (per head: a @ b^T)
        return np.matmul(a_rnd.transpose(1, 0, 2), b_snd.transpose(1, 2, 0)).transpose(1, 0, 2)

    def bmm_RHS(p_rns, b_snd):  # [R,N,s] x [s,N,D] -> [R,N,D] (per head: p @ b)
        return np.matmul(p_rns.transpose(1, 0, 2), b_snd.transpose(1, 0, 2)).transpose(1, 0, 2)

    def bmm_TRN(a_rns, b_rnd):  # [R,N,s] x [R,N,D] -> [s,N,D] (per head: a^T @ b)
        r = np.matmul(a_rns.transpose(1, 0, 2).transpose(0, 2, 1), b_rnd.transpose(1, 0, 2))
        return r.transpose(1, 0, 2)

    for start in range(0, slen, rows):
        end = min(start + rows, slen)
        qb = qi[start:end]    # [R, N, D]
        dob = doi[start:end]  # [R, N, D]

        s_mat = bmm_S(qb, ki) * scale  # [R, N, s]
        if use_mask:
            tri = kv_offsets[None, :] > (start + np.arange(end - start))[:, None]
            s_mat = s_mat + np.where(tri[:, None, :], MASK_MIN_VALUE, 0.0)

        # P = exp(S - LSE), LSE = logsumexp(S) including the mask
        row_max = np.max(s_mat, axis=-1, keepdims=True)
        row_sum = np.sum(np.exp(s_mat - row_max), axis=-1, keepdims=True)
        lse_b = (np.log(row_sum) + row_max)[:, :, 0]  # [R, N]
        lsei[start:end] = lse_b
        p_b = np.exp(s_mat - lse_b[:, :, None])  # [R, N, s]

        o_b = bmm_RHS(p_b, vi)  # O = P @ V
        # Quantize O: the device reads the quantized o.bin from GM, and D depends on it.
        o_b_q = o_b.astype(dtype_np).astype(np.float32)
        oi[start:end] = o_b_q

        # Backward pass: FA v2 equations for D, dp, dS, dQ, dK and dV.
        d_b = np.sum(dob * o_b_q, axis=-1, keepdims=True)  # D = rowsum(dO * O)
        dp_b = bmm_S(dob, vi)                              # dp = dO @ V^T
        ds_b = p_b * (dp_b - d_b)                          # dS = P * (dp - D)

        dqi[start:end] = bmm_RHS(ds_b, ki) * scale  # dQ = scale * dS @ K
        dk_raw += bmm_TRN(ds_b, qb)                 # accumulate dS^T @ Q
        dv_raw += bmm_TRN(p_b, dob)                 # accumulate P^T @ dO

    return oi, lsei, dqi, dk_raw, dv_raw


def gen_case(seqlens, headsize, qheadnum, kvheadnum, dtype_np, use_mask, seed):
    """Generate inputs + golden outputs of a single case."""
    np.random.seed(seed)
    batch = len(seqlens)
    total_q = int(seqlens.sum())
    total_kv = total_q  # self attention: kv length == q length
    scale = 1.0 / float(headsize) ** 0.5
    assert qheadnum % kvheadnum == 0, "num_heads must be divisible by kv_heads"
    gqa = qheadnum // kvheadnum

    # random inputs, generated in FP32 and stored in the requested dtype
    q_f32 = np.random.randn(total_q, qheadnum, headsize).astype(np.float32)
    k_f32 = np.random.randn(total_kv, kvheadnum, headsize).astype(np.float32)
    v_f32 = np.random.randn(total_kv, kvheadnum, headsize).astype(np.float32)
    do_f32 = np.random.randn(total_q, qheadnum, headsize).astype(np.float32)

    # quantize the inputs, the golden values see exactly what the kernel loads
    q = cast_back(q_f32, dtype_np)
    k = cast_back(k_f32, dtype_np)
    v = cast_back(v_f32, dtype_np)
    do = cast_back(do_f32, dtype_np)

    # broadcast K/V over the GQA group: K_bcast[t, n, d] = K[t, n // G, d]
    k_bcast = np.repeat(k, gqa, axis=1)
    v_bcast = np.repeat(v, gqa, axis=1)

    cu_q = np.zeros(batch + 1, dtype=np.int64)
    cu_q[1:] = np.cumsum(seqlens)

    o = np.zeros_like(q)
    lse = np.zeros((total_q, qheadnum), dtype=np.float32)
    dq = np.zeros_like(q)
    dk_raw = np.zeros((total_kv, qheadnum, headsize), dtype=np.float32)
    dv_raw = np.zeros((total_kv, qheadnum, headsize), dtype=np.float32)

    for b in range(batch):
        slen = int(seqlens[b])
        if slen == 0:
            continue
        qi = q[cu_q[b]:cu_q[b + 1]]        # [s, N, D]
        ki = k_bcast[cu_q[b]:cu_q[b + 1]]  # [s, N, D] (kv == q)
        vi = v_bcast[cu_q[b]:cu_q[b + 1]]
        doi = do[cu_q[b]:cu_q[b + 1]]

        oi, lsei, dqi, dki_raw, dvi_raw = gen_seq(qi, ki, vi, doi, scale, use_mask, dtype_np)
        o[cu_q[b]:cu_q[b + 1]] = oi
        lse[cu_q[b]:cu_q[b + 1]] = lsei
        dq[cu_q[b]:cu_q[b + 1]] = dqi
        dk_raw[cu_q[b]:cu_q[b + 1]] = dki_raw
        dv_raw[cu_q[b]:cu_q[b + 1]] = dvi_raw

    # GQA reduction + scale: dK = scale * sum_group(dS^T @ Q), dV = sum_group(P^T @ dO)
    dk = dk_raw.reshape(total_kv, kvheadnum, gqa, headsize).sum(axis=2) * scale
    dv = dv_raw.reshape(total_kv, kvheadnum, gqa, headsize).sum(axis=2)

    return {
        "q": q_f32.astype(dtype_np),
        "k": k_f32.astype(dtype_np),
        "v": v_f32.astype(dtype_np),
        "o": o.astype(dtype_np),
        "d_o": do_f32.astype(dtype_np),
        "lse": lse.astype(np.float32),
        "cu_seqlens_q": cu_q.astype(np.int64),
        "cu_seqlens_kv": cu_q.astype(np.int64),
        "golden_dq": dq.astype(dtype_np),
        "golden_dk": dk.astype(dtype_np),
        "golden_dv": dv.astype(dtype_np),
        "scale": scale,
    }


def save_case(out_dir, data, meta):
    os.makedirs(out_dir, exist_ok=True)
    files = {
        "q.bin": "q", "k.bin": "k", "v.bin": "v", "o.bin": "o", "d_o.bin": "d_o",
        "lse.bin": "lse", "cu_seqlens_q.bin": "cu_seqlens_q", "cu_seqlens_kv.bin": "cu_seqlens_kv",
        "golden_dq.bin": "golden_dq", "golden_dk.bin": "golden_dk", "golden_dv.bin": "golden_dv",
    }
    for fname, key in files.items():
        data[key].tofile(os.path.join(out_dir, fname))
    meta["scale"] = data["scale"]  # single source of truth for the golden scale
    meta["mask_min_value"] = MASK_MIN_VALUE
    with open(os.path.join(out_dir, "shape_info.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("[save] " + out_dir)
    for key, value in data.items():
        if isinstance(value, np.ndarray):
            print("  %-16s shape=%-24s dtype=%s" % (key, str(value.shape), value.dtype))
        else:
            print("  %-16s = %s" % (key, value))


def parse_seqlens(text, batch):
    if "," in text:
        seqlens = np.array([int(v) for v in text.split(",")], dtype=np.int64)
        if len(seqlens) != batch:
            raise ValueError("seqlen_list has " + str(len(seqlens)) + " entries, batch is " + str(batch))
    else:
        seqlens = np.array([int(text)] * batch, dtype=np.int64)
    if not (seqlens > 0).all():
        raise ValueError("every sequence length must be > 0")
    return seqlens


def main():
    if len(sys.argv) < 8:
        print(__doc__)
        sys.exit(1)
    batch = int(sys.argv[1])
    if batch <= 0:
        raise ValueError("batch must be > 0")
    seqlens = parse_seqlens(sys.argv[2], batch)
    num_heads = int(sys.argv[3])
    kv_heads = int(sys.argv[4])
    head_size = int(sys.argv[5])
    mask_type = int(sys.argv[6])
    dtype_str = sys.argv[7]
    data_path = sys.argv[8] if len(sys.argv) > 8 else os.path.join(WORKSPACE, "data")

    if head_size not in SUPPORTED_HEAD_SIZE:
        raise ValueError("head_size must be one of " + str(SUPPORTED_HEAD_SIZE))
    if kv_heads <= 0 or num_heads % kv_heads != 0 or kv_heads > num_heads:
        raise ValueError("require 0 < kv_heads <= num_heads and num_heads % kv_heads == 0")
    if mask_type not in (0, 1):
        raise ValueError("mask must be 0 (no mask) or 1 (causal)")

    dtype_np = to_dtype(dtype_str)
    print("[gen] batch=%d seqlens=%s numHeads=%d kvHeads=%d headSize=%d mask=%d dtype=%s" %
          (batch, seqlens.tolist(), num_heads, kv_heads, head_size, mask_type, dtype_str))
    data = gen_case(seqlens, head_size, num_heads, kv_heads, dtype_np, bool(mask_type), SEED)
    meta = {
        "batch": batch,
        "seqlens": seqlens.tolist(),
        "total_q": int(seqlens.sum()),
        "total_kv": int(seqlens.sum()),
        "headsize": head_size,
        "qheadnum": num_heads,
        "kvheadnum": kv_heads,
        "gqa": num_heads // kv_heads,
        "dtype": dtype_str,
        "mask": "causal" if mask_type else "none",
        "cu_seqlens": np.concatenate(([0], np.cumsum(seqlens))).tolist(),
    }
    save_case(data_path, data, meta)


if __name__ == "__main__":
    main()
