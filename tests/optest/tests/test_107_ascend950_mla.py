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


import time

import pytest
import torch
import torch_npu

from common import only_on_3510


def reference_mla(query, query_rope, key, key_rope, q_lengths, kv_lengths, table):
    """One FP64 CPU reference, with no probability/output low-precision cast."""
    outputs = []
    q_start = 0
    for batch, (q_len, kv_len) in enumerate(zip(q_lengths, kv_lengths, strict=True)):
        pages = table[batch, : (kv_len + 127) // 128].long()
        latent = key[pages].reshape(-1, 512)[:kv_len].double()
        rope = key_rope[pages].reshape(-1, 64)[:kv_len].double()
        q = query[q_start : q_start + q_len].double()
        qr = query_rope[q_start : q_start + q_len].double()
        score = (q @ latent.T + qr @ rope.T) / 24.0
        outputs.append(torch.softmax(score, dim=-1) @ latent)
        q_start += q_len
    return torch.cat(outputs).float()


def assert_single_golden(actual, golden, dtype, compute_num):
    """Match unchanged CompareData/CompareDataBfloat16 in examples/common/golden."""
    actual = actual.cpu().float()
    assert torch.isfinite(actual).all() and torch.isfinite(golden).all()
    if dtype == torch.float16:
        rtol = 1 / (256 if compute_num < 2048 else 128)
        floor = 1.0
    else:
        rtol = 1 / (128 if compute_num < 2048 else 64)
        floor = 1 / 256
    bound = rtol * golden.abs().clamp_min(floor)
    difference = (actual - golden).abs()
    assert torch.all(difference <= bound), (
        f"max error/tolerance = {(difference / bound).max().item()}"
    )


CASES = [
    # The first sequence has one KV split while the second has two.
    pytest.param(torch.float16, 32, (1, 2), (2048, 2049), id="fp16-mixed-splits"),
    # 72 tasks exercise task reuse on a 64-Cube-Core device.
    pytest.param(torch.bfloat16, 128, (1, 2, 3, 4), (8193, 4097, 2053, 16384), id="bf16-split-kv"),
]


@only_on_3510
@pytest.mark.parametrize("dtype,heads,q_lengths,kv_lengths", CASES)
def test_ascend950_mla(dtype, heads, q_lengths, kv_lengths):
    import torch_catlass

    generator = torch.Generator().manual_seed(107000 + heads)
    batch = len(q_lengths)
    columns = (max(kv_lengths) + 127) // 128
    blocks = batch * columns

    def random(shape):
        return torch.randn(shape, generator=generator).to(dtype)

    q = random((sum(q_lengths), heads, 512))
    qr = random((sum(q_lengths), heads, 64))
    k = random((blocks, 128, 1, 512))
    kr = random((blocks, 128, 1, 64))
    table = (
        torch.randperm(blocks, generator=generator, dtype=torch.int64)
        .to(torch.int32)
        .reshape(batch, columns)
    )
    expected = reference_mla(q, qr, k, kr, q_lengths, kv_lengths, table)
    q_npu, qr_npu, k_npu, kr_npu, table_npu = [tensor.to("npu") for tensor in (q, qr, k, kr, table)]
    q_lengths_cpu = torch.tensor(q_lengths, dtype=torch.int32)
    kv_lengths_cpu = torch.tensor(kv_lengths, dtype=torch.int64)

    def run():
        return torch_catlass.ascend950_mla(
            q_npu,
            qr_npu,
            k_npu,
            kr_npu,
            q_lengths_cpu,
            kv_lengths_cpu,
            table_npu,
        )

    result = run()
    torch_npu.npu.synchronize()
    assert result.shape == (sum(q_lengths), heads, 512)
    assert result.dtype == dtype
    assert result.device == q_npu.device
    assert_single_golden(result, expected, dtype, max(kv_lengths))

    # After the first call, live allocations must return to the same baseline.
    del result
    torch_npu.npu.synchronize()
    baseline = torch_npu.npu.memory_allocated(q_npu.device)
    allocated = []
    for _ in range(8):
        result = run()
        assert result.shape == expected.shape
        del result
        torch_npu.npu.synchronize()
        # TorchNPU releases queued callbacks on a separate thread after device work completes.
        deadline = time.monotonic() + 1.0
        current = torch_npu.npu.memory_allocated(q_npu.device)
        while current > baseline and time.monotonic() < deadline:
            time.sleep(0.001)
            current = torch_npu.npu.memory_allocated(q_npu.device)
        allocated.append(current)
    assert max(allocated) <= baseline, (
        f"Workspace allocations were retained: baseline={baseline}, after calls={allocated}"
    )


@only_on_3510
def test_ascend950_mla_max_batch():
    import torch_catlass

    batch = 374
    heads = 16
    q = torch.zeros((batch, heads, 512), dtype=torch.float16, device="npu")
    qr = torch.zeros((batch, heads, 64), dtype=torch.float16, device="npu")
    values = torch.tensor([-1.0, 1.0], dtype=torch.float16)
    k = values.view(2, 1, 1, 1).expand(2, 128, 1, 512).contiguous().to("npu")
    kr = torch.zeros((2, 128, 1, 64), dtype=torch.float16, device="npu")
    lengths = torch.ones(batch, dtype=torch.int32)
    table = (torch.arange(batch, dtype=torch.int32) % 2).reshape(batch, 1)

    actual = torch_catlass.ascend950_mla(q, qr, k, kr, lengths, lengths, table.to("npu"))

    # Each sequence attends to one token from its assigned shared page.
    expected = values[table.long()].view(batch, 1, 1).expand(batch, heads, 512)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@only_on_3510
def test_ascend950_mla_invalid_page():
    import torch_catlass

    q = torch.zeros((1, 16, 512), dtype=torch.float16, device="npu")
    qr = torch.zeros((1, 16, 64), dtype=torch.float16, device="npu")
    k = torch.zeros((1, 128, 1, 512), dtype=torch.float16, device="npu")
    kr = torch.zeros((1, 128, 1, 64), dtype=torch.float16, device="npu")
    lengths = torch.ones(1, dtype=torch.int32)
    table = torch.ones((1, 1), dtype=torch.int32, device="npu")

    with pytest.raises(RuntimeError, match="Page index is outside the allocated KV cache"):
        torch_catlass.ascend950_mla(q, qr, k, kr, lengths, lengths, table)
