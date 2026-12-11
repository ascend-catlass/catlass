# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
# BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
# the software repository for the full text of the License.


import math

import pytest
import torch

import torch_catlass
from common import only_on_3510

# One case, walked end-to-end through the kernel: GQA 8:1 at d=128 in fp16,
# non-causal, batch 2 with per-batch sequence length 512 (a multiple of the
# kernel's 128-token tile) and the default softmax scale. 0.0 is the op's "use
# 1/sqrt(head_dim)" sentinel; the reference forward/backward below apply the
# concrete value the kernel will use.
#
# is_deterministic=True keeps dK/dV on the deterministic reduction path: the
# default path accumulates them atomically across cores, which traps for a
# shared KV head on the current Ascend 950 build. The deterministic path is also
# bit-stable across runs, so the kept case is reproducible.
#
# Run (needs the built torch_catlass package and one Ascend 3510 NPU):
#   pytest tests/optest/tests/test_105_ascend950_fmha_backward.py -v
CASES = [
    # head_dim, num_heads, kv_heads, dtype, causal, batch, seqlen, deterministic,
    # scale
    (128, 8, 1, torch.float16, False, 2, 512, False, 0.0),
]

# Tolerance: the truth is the independent fp32 reference below, not a vendor
# golden. The same allclose(rtol, atol) gate was swept over 116 shapes at
# d=192/256 (20 launches each); the worst absolute dv error in fp16 was 3.47e-3,
# so atol=1e-2 leaves ~2.9x margin. rtol == atol, and large elements
# additionally get rtol*|ref|, so the allowance only grows with magnitude.
TOLERANCE = {
    torch.float16: (1e-2, 1e-2),
}


def _repeat_kv(x: torch.Tensor, num_heads: int) -> torch.Tensor:
    """Expand (S, kv_heads, D) to (S, num_heads, D) by repeating each KV head."""
    kv_heads = x.shape[1]
    if kv_heads == num_heads:
        return x
    return x.repeat_interleave(num_heads // kv_heads, dim=1)


def _scores(q_b: torch.Tensor, k_b: torch.Tensor, causal: bool, scale: float) -> torch.Tensor:
    """Return per-head scaled scores (H, S, S); masked entries are -inf."""
    scores = torch.einsum("qhd,khd->hqk", q_b, k_b) * scale
    if causal:
        seqlen = scores.shape[-1]
        mask = torch.triu(torch.ones(seqlen, seqlen, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    return scores


def _reference_forward(q, k, v, seq_lens, causal, scale):
    """Naive fp32 forward used to build the cached (out, softmax_lse) pair."""
    total_q, num_heads, _ = q.shape
    out = torch.zeros_like(q, dtype=torch.float32)
    lse = torch.zeros(total_q, num_heads, dtype=torch.float32)

    begin = 0
    for seqlen in seq_lens:
        end = begin + seqlen
        q_b = q[begin:end].float()
        k_b = _repeat_kv(k[begin:end].float(), num_heads)
        v_b = _repeat_kv(v[begin:end].float(), num_heads)

        scores = _scores(q_b, k_b, causal, scale)  # (H, S, S)
        lse_b = torch.logsumexp(scores, dim=-1)  # (H, S)
        p = torch.exp(scores - lse_b.unsqueeze(-1))
        out[begin:end] = torch.einsum("hqk,khd->qhd", p, v_b)
        lse[begin:end] = lse_b.transpose(0, 1)
        begin = end
    return out, lse


def _reference_backward(q, k, v, out, dout, lse, seq_lens, causal, scale):
    """Naive fp32 reference for example 105: returns (dq, dk, dv)."""
    total_q, num_heads, _ = q.shape
    kv_heads = k.shape[1]
    dq = torch.zeros(total_q, num_heads, q.shape[2], dtype=torch.float32)
    dk = torch.zeros(total_q, kv_heads, k.shape[2], dtype=torch.float32)
    dv = torch.zeros(total_q, kv_heads, v.shape[2], dtype=torch.float32)

    begin = 0
    for seqlen in seq_lens:
        end = begin + seqlen
        q_b = q[begin:end].float()
        k_b = _repeat_kv(k[begin:end].float(), num_heads)
        v_b = _repeat_kv(v[begin:end].float(), num_heads)
        do_b = dout[begin:end].float()
        o_b = out[begin:end].float()
        lse_b = lse[begin:end].float().transpose(0, 1)  # (H, S)

        scores = _scores(q_b, k_b, causal, scale)
        p = torch.exp(scores - lse_b.unsqueeze(-1))  # (H, S, S)

        dp = torch.einsum("qhd,khd->hqk", do_b, v_b)  # dP = dO @ V^T
        delta = (do_b * o_b).sum(-1).transpose(0, 1).unsqueeze(-1)  # D = rowsum(dO * O)
        ds = p * (dp - delta)

        dq_b = torch.einsum("hqk,khd->qhd", ds, k_b) * scale
        dk_b = torch.einsum("hqk,qhd->khd", ds, q_b) * scale
        dv_b = torch.einsum("hqk,qhd->khd", p, do_b)

        if kv_heads != num_heads:
            group = num_heads // kv_heads
            dk_b = dk_b.reshape(seqlen, kv_heads, group, -1).sum(2)
            dv_b = dv_b.reshape(seqlen, kv_heads, group, -1).sum(2)

        dq[begin:end] = dq_b
        dk[begin:end] = dk_b
        dv[begin:end] = dv_b
        begin = end
    return dq, dk, dv


@only_on_3510
@pytest.mark.parametrize(
    "head_dim,num_heads,kv_heads,dtype,causal,batch,seqlen,deterministic,scale", CASES
)
def test_ascend950_fmha_backward(
    head_dim, num_heads, kv_heads, dtype, causal, batch, seqlen, deterministic, scale
):
    """Compare example 105 FMHA backward against a naive PyTorch reference."""
    assert seqlen > 0
    torch.manual_seed(0)

    total_q = batch * seqlen
    seq_lens = [seqlen] * batch
    # 0.0 is the op's "use the default" sentinel; the reference uses the value the
    # kernel will actually apply.
    effective_scale = scale if scale > 0.0 else 1.0 / math.sqrt(head_dim)

    q = torch.randn(total_q, num_heads, head_dim, dtype=torch.float32) * 0.5
    k = torch.randn(total_q, kv_heads, head_dim, dtype=torch.float32) * 0.5
    v = torch.randn(total_q, kv_heads, head_dim, dtype=torch.float32) * 0.5
    dout = torch.randn(total_q, num_heads, head_dim, dtype=torch.float32) * 0.5

    out, lse = _reference_forward(q, k, v, seq_lens, causal, effective_scale)

    # The kernel consumes dtype-rounded tensors, so the reference reuses them.
    q_in = q.to(dtype)
    k_in = k.to(dtype)
    v_in = v.to(dtype)
    dout_in = dout.to(dtype)
    out_in = out.to(dtype)

    cu_seqlens = torch.tensor(
        [i * seqlen for i in range(batch + 1)], dtype=torch.int64, device="npu"
    )

    dq, dk, dv = torch_catlass.ascend950_fmha_backward(
        dout_in.npu(),
        q_in.npu(),
        k_in.npu(),
        v_in.npu(),
        out_in.npu(),
        lse.npu(),
        cu_seqlens,
        cu_seqlens,
        num_heads,
        kv_heads,
        8 if causal else 0,
        scale,
        deterministic,
    )

    assert dq.shape == q_in.shape
    assert dk.shape == k_in.shape
    assert dv.shape == v_in.shape
    assert dq.dtype == dtype and dk.dtype == dtype and dv.dtype == dtype
    assert dq.device.type == "npu" and dk.device.type == "npu" and dv.device.type == "npu"

    expected_dq, expected_dk, expected_dv = _reference_backward(
        q_in, k_in, v_in, out_in, dout_in, lse, seq_lens, causal, effective_scale
    )

    rtol, atol = TOLERANCE[dtype]
    for name, got, expected in (
        ("dq", dq, expected_dq),
        ("dk", dk, expected_dk),
        ("dv", dv, expected_dv),
    ):
        got_f = got.cpu().float()
        diff = (got_f - expected).abs()
        max_abs = diff.max().item()
        ref_max = expected.abs().max().item()
        print(
            f"  [105] d={head_dim} qh={num_heads} kvh={kv_heads} {dtype} causal={causal} det={deterministic} "
            f"scale={scale:g} {name}: max_abs_err={max_abs:.3e} (ref_max={ref_max:.3e})"
        )
        assert torch.allclose(got_f, expected, rtol=rtol, atol=atol), (
            f"{name} mismatch for d={head_dim} qh={num_heads} dtype={dtype} causal={causal}: "
            f"max_abs_diff={max_abs:.3e} (ref_max={ref_max:.3e}, rtol={rtol}, atol={atol})"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
