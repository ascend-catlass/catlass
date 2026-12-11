# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
# BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
# the software repository for the full text of the License.

from __future__ import annotations

import ctypes
from itertools import accumulate

import pytest
import torch
from torch.nn import functional as F

import torch_catlass
from common import only_on_3510


def _hstu_backward_reference(
    grad: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_offsets_q: torch.Tensor,
    seq_offsets_k: torch.Tensor,
    rab: torch.Tensor | None = None,
    max_seqlen_q: int = 0,
    max_seqlen_k: int = 0,
    mask_type: int = 0,
    alpha: float = 0.5,
    silu_scale: float = 0.25,
):
    """CPU reference for HSTU backward in float32, cast back to input dtype."""
    dtype = q.dtype
    grad_cpu = grad.cpu().float()
    q_cpu = q.cpu().float()
    k_cpu = k.cpu().float()
    v_cpu = v.cpu().float()
    off_q = seq_offsets_q.cpu().tolist()
    off_k = seq_offsets_k.cpu().tolist()
    rab_cpu = rab.cpu().float() if rab is not None else None

    batch = len(off_q) - 1
    heads = q.shape[1]
    resolved_max_q = (
        max_seqlen_q if max_seqlen_q > 0 else max(off_q[b + 1] - off_q[b] for b in range(batch))
    )
    resolved_max_k = (
        max_seqlen_k if max_seqlen_k > 0 else max(off_k[b + 1] - off_k[b] for b in range(batch))
    )

    dq_out = torch.zeros_like(q_cpu)
    dk_out = torch.zeros_like(k_cpu)
    dv_out = torch.zeros_like(v_cpu)
    drab_out = (
        torch.zeros((batch, heads, resolved_max_q, resolved_max_k), dtype=torch.float32)
        if rab_cpu is not None
        else None
    )

    for b in range(batch):
        q0, q1 = off_q[b], off_q[b + 1]
        k0, k1 = off_k[b], off_k[b + 1]
        lq = q1 - q0
        lk = k1 - k0

        # Put the head axis first for per-head matrix multiplication.
        qb = q_cpu[q0:q1].permute(1, 0, 2)
        kb = k_cpu[k0:k1].permute(1, 0, 2)
        vb = v_cpu[k0:k1].permute(1, 0, 2)
        gb = grad_cpu[q0:q1].permute(1, 0, 2)

        scores = torch.matmul(qb, kb.transpose(-1, -2))
        if rab_cpu is not None:
            scores = scores + rab_cpu[b, :, :lq, :lk]
        u = scores * float(alpha)

        sig = torch.sigmoid(u)
        f_u = F.silu(u)
        df_du = sig * (1.0 + u * (1.0 - sig))

        if mask_type == 1:
            q_idx = torch.arange(lq).unsqueeze(1)
            k_idx = torch.arange(lk).unsqueeze(0)
            mask = ((q_idx - k_idx + (lk - lq)) >= 0).to(torch.float32).unsqueeze(0)
        else:
            mask = 1.0

        p = (f_u * float(silu_scale)) * mask
        p_cast = p.to(dtype).float()
        dp = torch.matmul(gb, vb.transpose(-1, -2))
        ds = (dp * float(silu_scale) * df_du * mask) * float(alpha)
        ds_cast = ds.to(dtype).float()

        dv_b = torch.matmul(p_cast.transpose(-1, -2), gb)
        dk_b = torch.matmul(ds_cast.transpose(-1, -2), qb)
        dq_b = torch.matmul(ds_cast, kb)

        dq_out[q0:q1] = dq_b.permute(1, 0, 2)
        dk_out[k0:k1] = dk_b.permute(1, 0, 2)
        dv_out[k0:k1] = dv_b.permute(1, 0, 2)
        if drab_out is not None:
            drab_out[b, :, :lq, :lk] = ds

    if drab_out is not None:
        return dq_out.to(dtype), dk_out.to(dtype), dv_out.to(dtype), drab_out.to(dtype)
    return dq_out.to(dtype), dk_out.to(dtype), dv_out.to(dtype)


def _run_and_verify(
    dtype: torch.dtype,
    q_lens,
    k_lens,
    heads: int,
    mask_type: int,
    has_rab: bool,
    alpha: float = 0.5,
    silu_scale: float = 0.25,
    seed: int = 42,
    infer_max_seqlen: bool = False,
):
    head_dim_qk, head_dim_v = (ctypes.c_uint32 * 2).in_dll(
        ctypes.CDLL(None), "CatlassHstuBackwardHeadDims"
    )
    torch.manual_seed(seed)
    batch = len(q_lens)
    off_q = list(accumulate(q_lens, initial=0))
    off_k = list(accumulate(k_lens, initial=0))

    total_q = off_q[-1]
    total_k = off_k[-1]
    max_q = max(q_lens)
    max_k = max(k_lens)

    # Use contiguous views with nonzero storage offsets for Q and its prefix sums.
    q = (
        (torch.randn(total_q + 1, heads, head_dim_qk, dtype=torch.float32) * 0.3)
        .to(dtype)
        .npu()[1:]
    )
    k = (torch.randn(total_k, heads, head_dim_qk, dtype=torch.float32) * 0.3).to(dtype).npu()
    v = (torch.randn(total_k, heads, head_dim_v, dtype=torch.float32) * 0.3).to(dtype).npu()
    grad = (torch.randn(total_q, heads, head_dim_v, dtype=torch.float32) * 0.3).to(dtype).npu()
    seq_offsets_q = torch.tensor([-1, *off_q], dtype=torch.int32, device="npu")[1:]
    seq_offsets_k = torch.tensor(off_k, dtype=torch.int32, device="npu")
    rab = (
        (torch.randn(batch, heads, max_q, max_k, dtype=torch.float32) * 0.2).to(dtype).npu()
        if has_rab
        else None
    )

    outputs = torch_catlass.ascend950_hstu_backward(
        grad=grad,
        q=q,
        k=k,
        v=v,
        seq_offsets_q=seq_offsets_q,
        seq_offsets_k=seq_offsets_k,
        rab=rab,
        max_seqlen_q=0 if infer_max_seqlen else max_q,
        max_seqlen_k=0 if infer_max_seqlen else max_k,
        mask_type=mask_type,
        alpha=alpha,
        silu_scale=silu_scale,
    )
    refs = _hstu_backward_reference(
        grad=grad,
        q=q,
        k=k,
        v=v,
        seq_offsets_q=seq_offsets_q,
        seq_offsets_k=seq_offsets_k,
        rab=rab,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        mask_type=mask_type,
        alpha=alpha,
        silu_scale=silu_scale,
    )

    rtol, atol = (2e-3, 2e-4) if dtype == torch.float16 else (1.2e-2, 1e-3)
    assert len(outputs) == len(refs) == (4 if has_rab else 3)
    if has_rab:
        drab = outputs[3].cpu()
        q_idx = torch.arange(max_q)[:, None]
        k_idx = torch.arange(max_k)[None, :]
        for b, lq in enumerate(q_lens):
            lk = k_lens[b]
            valid = (q_idx < lq) & (k_idx < lk)
            if mask_type == 1:
                valid &= k_idx <= q_idx + lk - lq
            assert torch.count_nonzero(drab[b, :, ~valid]).item() == 0
    for index, out_tensor in enumerate(outputs):
        ref_tensor = refs[index]
        assert out_tensor.device.type == "npu"
        assert out_tensor.dtype == dtype
        assert out_tensor.shape == ref_tensor.shape
        torch.testing.assert_close(
            out_tensor.cpu().float(), ref_tensor.float(), rtol=rtol, atol=atol
        )


@only_on_3510
def test_hstu_backward_fp16_no_mask_full_len_with_rab():
    _run_and_verify(
        dtype=torch.float16,
        q_lens=[64, 64],
        k_lens=[128, 128],
        heads=2,
        mask_type=0,
        has_rab=True,
        seed=101,
        infer_max_seqlen=False,
    )


@only_on_3510
def test_hstu_backward_fp16_causal_varlen_with_rab():
    _run_and_verify(
        dtype=torch.float16,
        q_lens=[64, 48],
        k_lens=[160, 80],
        heads=2,
        mask_type=1,
        has_rab=True,
        seed=102,
        infer_max_seqlen=True,
    )


@only_on_3510
def test_hstu_backward_bf16_causal_lq_gt_lk():
    _run_and_verify(
        dtype=torch.bfloat16,
        q_lens=[160, 96],
        k_lens=[64, 48],
        heads=2,
        mask_type=1,
        has_rab=False,
        seed=103,
        infer_max_seqlen=True,
    )


@only_on_3510
def test_hstu_backward_rejects_invalid_offset_count():
    x = torch.zeros((2, 1, 64), dtype=torch.float16, device="npu")
    offsets_q = torch.tensor([0, 1, 2], dtype=torch.int32, device="npu")
    offsets_k = torch.tensor([0, 2], dtype=torch.int32, device="npu")
    rab = torch.zeros((1, 1, 1, 1), dtype=x.dtype, device=x.device)
    with pytest.raises(RuntimeError, match=r"length batch \+ 1"):
        torch_catlass.ascend950_hstu_backward(x, x, x, x, offsets_q, offsets_k, None)
    with pytest.raises(RuntimeError, match=r"length batch \+ 1"):
        torch_catlass.ascend950_hstu_backward(x, x, x, x, offsets_q, offsets_q, rab)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
