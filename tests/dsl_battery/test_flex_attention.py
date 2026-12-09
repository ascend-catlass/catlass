# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""On-device regressions for data-dependent block tables and launch rebinding."""

from pathlib import Path
from unittest.mock import patch

import pytest

tla = pytest.importorskip("catlass.tla")

pytestmark = pytest.mark.npu


@pytest.fixture
def flex(monkeypatch):
    import torch_npu  # noqa: F401

    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "examples/python/tla_dsl"))
    from experimental.kernel.attention import flex_attention

    return flex_attention


@pytest.mark.parametrize("use_simd", [False, True])
def test_flex_attention_classifier_grid(flex, device, use_simd):
    import torch
    from experimental.kernel.attention.flex_attention.example import (
        causal_sliding_window_mask,
        vector_causal_sliding_window_mask,
    )

    target = torch.device(f"npu:{device}")
    heads = int(torch.npu.get_device_properties(target).vector_core_num) + 3
    fn = vector_causal_sliding_window_mask if use_simd else causal_sliding_window_mask
    # Each head has one query row, attending to only key 128. Force the
    # classifier to visit a second logical row on at least three workers.
    blocks = flex.compute_block_sparsity(
        128, 128, 1, heads, 1, 129, fn, None, target, aux_scalars=(1, 1.0)
    )
    pc, _, fc, fi = (x.cpu() for x in blocks[:4])
    assert pc.eq(0).all() and fc.eq(1).all()
    assert fi[..., 0].eq(1).all()


def test_flex_attention_rebind_aux_and_zero_capacity(flex, device):
    import torch

    def score(value, b, h, *, q_idx, kv_idx, seqlen_info, aux_tensors):
        return value + aux_tensors[0][kv_idx]

    target = torch.device(f"npu:{device}")
    q = torch.zeros(1, 1, 2, 64, device=target, dtype=torch.float16)
    k = torch.zeros(1, 2, 1, 64, device=target, dtype=q.dtype)
    v = torch.zeros_like(k)
    v[:, 1] = 1
    pc = torch.zeros(1, 1, 1, device=target, dtype=torch.int32)
    pi = torch.empty(1, 1, 1, 0, device=target, dtype=torch.int32)
    fc, fi = torch.ones_like(pc), torch.zeros_like(pc).unsqueeze(-1)
    blocks = flex.BlockSparseTensorsTorch(pc, pi, fc, fi, block_size=(128, 128))
    import example_runner

    entry = example_runner.load_example(
        example_runner.resolve_script(
            "experimental/kernel/attention/flex_attention/example.py"
        )
    )
    assert entry.flash_attn_func is flex.flash_attn_func
    bias = torch.zeros(2, dtype=torch.float32, device=target)
    for i, (value, full) in enumerate(((0.0, 1), (2.0, 0), (-2.0, 1), (1.0, 1))):
        if i == 2:
            bias, q, k, v = (t.clone() for t in (bias, q, k, v))
        bias[1] = value
        fc.fill_(full)
        out, lse = entry.flash_attn_func(
            q,
            k,
            v,
            score_mod=score,
            aux_tensors=(bias,),
            block_sparse_tensors=blocks,
            return_lse=True,
        )
        weights = torch.tensor([0.0, value])
        expected = weights.softmax(0)[1].item() if full else 0.0
        torch.testing.assert_close(
            out.cpu().float(), torch.full(out.shape, expected), atol=0.002, rtol=0
        )
        torch.testing.assert_close(
            lse.cpu(),
            torch.full(lse.shape, weights.logsumexp(0).item() if full else -torch.inf),
            atol=1e-4,
            rtol=0,
        )


@pytest.mark.parametrize(
    "modes",
    [
        ("transpose", "packed", "padded"),
        ("overlap", "batch", "head"),
        ("seq-broadcast", "strided-d", "offset"),
        ("single-row", "wide-row", "transpose"),
    ],
)
def test_flex_attention_input_layouts(flex, device, modes):
    import torch
    from experimental.kernel.attention.flex_attention.interface import _prepare_input

    target = f"npu:{device}"
    generator = torch.Generator().manual_seed(47)

    def storage(*shape):
        return torch.randn(shape, generator=generator).half().to(target)

    def make_view(mode, heads):
        b, s, d = 2, 17, 64
        if mode == "transpose":
            return storage(b, heads, s, d).transpose(1, 2)
        if mode == "packed":
            return storage(b, s, 3 * heads, d).view(b, s, 3, heads, d)[:, :, 1]
        if mode == "padded":
            return storage(b, s, heads, d + 8)[..., :d]
        if mode == "batch":
            return storage(1, s, heads, d).expand(b, s, heads, d)
        if mode == "head":
            return storage(b, s, 1, d).expand(b, s, heads, d)
        if mode == "seq-broadcast":
            return storage(b, 1, heads, d).expand(b, s, heads, d)
        if mode == "strided-d":
            return storage(b, s, heads, d * 2)[..., ::2]
        if mode == "offset":
            return storage(b * s * heads * d + 1)[1:].view(b, s, heads, d)
        if mode == "single-row":
            base = storage(b, 1, heads, d)
            return base.as_strided(base.shape, (heads * d, 0, d, 1))
        step = 8 if mode == "overlap" else 65536
        extent = (s - 1) * step + d
        return storage(b * heads * extent).as_strided(
            (b, s, heads, d), (heads * extent, step, extent, 1)
        )

    q, k, v = tensors = [make_view(mode, h) for mode, h in zip(modes, (4, 2, 2))]
    for x, mode in zip(tensors, modes):
        bound, strides = _prepare_input(x, *x.shape[1:])
        assert (bound.data_ptr() == x.data_ptr()) == (
            mode not in ("seq-broadcast", "strided-d", "offset", "wide-row")
        )
        assert 0 < strides[1] <= 65535
    q0, k0, v0 = [x.cpu().float().transpose(1, 2) for x in tensors]
    scores = (q0 @ k0.repeat_interleave(2, dim=1).transpose(-1, -2)) / 8
    expected = (scores.softmax(-1) @ v0.repeat_interleave(2, dim=1)).transpose(1, 2)
    out, lse = flex.flash_attn_func(q, k, v, return_lse=True)
    assert out.is_contiguous()
    torch.testing.assert_close(out.cpu().float(), expected, atol=0.05, rtol=0)
    torch.testing.assert_close(lse.cpu(), scores.logsumexp(-1), atol=0.05, rtol=0)


@pytest.mark.parametrize(
    "q_len,kv_len,dim,options",
    [
        (17, 13, 64, {}),
        (17, 13, 64, {"causal": True}),
        (17, 13, 64, {"window_size": (2, 1)}),
        (17, 13, 64, {"window_size": (-1, 0)}),
        (17, 13, 64, {"window_size": (2**31 - 1, 2**31 - 1)}),
        (385, 641, 128, {"causal": True}),
        (641, 385, 96, {"causal": True}),
        (385, 641, 64, {"window_size": (384, 127)}),
        (641, 385, 128, {"window_size": (256, -1)}),
    ],
)
def test_flex_attention_builtin_forward(flex, device, q_len, kv_len, dim, options):
    import torch

    generator = torch.Generator().manual_seed(19)
    q, k, v = [
        torch.randn((1, s, 1, dim), generator=generator).half()
        for s in (q_len, kv_len, kv_len)
    ]
    q_row = torch.arange(q_len)[:, None] + kv_len - q_len
    kv_col = torch.arange(kv_len)[None, :]
    keep = torch.ones(q_len, kv_len, dtype=torch.bool)
    if options.get("causal"):
        keep = kv_col <= q_row
    if "window_size" in options:
        left, right = options["window_size"]
        if left >= 0:
            keep &= kv_col >= q_row - left
        if right >= 0:
            keep &= kv_col <= q_row + right
    logits = q[0, :, 0].float() @ k[0, :, 0].float().T / dim**0.5
    logits.masked_fill_(~keep, -torch.inf)
    expected_lse = logits.logsumexp(-1)
    denom = expected_lse.masked_fill(~keep.any(-1), 0)
    expected_out = (logits - denom[:, None]).exp() @ v[0, :, 0].float()

    tensors = [t.to(f"npu:{device}") for t in (q, k, v)]
    out, lse = flex.flash_attn_func(*tensors, return_lse=True, **options)
    torch.testing.assert_close(
        out[0, :, 0].cpu().float(), expected_out, atol=0.05, rtol=0
    )
    torch.testing.assert_close(lse[0, 0].cpu(), expected_lse, atol=0.05, rtol=0)
    assert out[0, :, 0].cpu()[~keep.any(-1)].eq(0).all()
    out2, lse2 = flex.flash_attn_func(*tensors, return_lse=True, **options)
    assert torch.equal(out.cpu(), out2.cpu()) and torch.equal(lse.cpu(), lse2.cpu())


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "full-tail"])
def test_flex_attention_one_column_tail(flex, device, sparse):
    import torch

    def skip_first_key(b, h, q_idx, kv_idx, seqlen_info, aux_tensors):
        return kv_idx != 0

    q = torch.ones(1, 1, 1, 64, dtype=torch.float16, device=f"npu:{device}")
    k = q.new_zeros((1, 129, 1, 64))
    v = torch.zeros_like(k)
    k[:, -1] = 0.5
    v[:, -1] = 1
    scores = torch.zeros(129)
    scores[-1] = 4.0  # (64 * 0.5) / sqrt(64)
    options = {}
    if sparse:
        blocks = flex.compute_block_sparsity(
            128, 128, 1, 1, 1, 129, skip_first_key, None, q.device
        )
        assert blocks.mask_block_cnt.item() == blocks.full_block_cnt.item() == 1
        assert blocks.full_block_idx[..., 0].item() == 1
        options = dict(mask_mod=skip_first_key, block_sparse_tensors=blocks)
        scores[0] = -torch.inf
    out, lse = flex.flash_attn_func(q, k, v, return_lse=True, **options)
    torch.testing.assert_close(
        out.cpu().float(), scores.softmax(0)[-1].expand(out.shape), atol=0.002, rtol=0
    )
    torch.testing.assert_close(
        lse.cpu(), scores.logsumexp(0).expand(lse.shape), atol=1e-4, rtol=0
    )


@pytest.mark.parametrize("dynamic", [True, False], ids=["aux-scalars", "builtin"])
def test_flex_attention_window_rebinding(flex, device, monkeypatch, dynamic):
    import torch
    from experimental.kernel.attention.flex_attention import interface
    from experimental.kernel.attention.flex_attention.example import (
        causal_sliding_window_mask,
    )

    def double_score(
        value, b, h, *, q_idx, kv_idx, seqlen_info, aux_tensors, aux_scalars=None
    ):
        return value * 2.0

    monkeypatch.setenv("CATLASS_DSL_CACHE", "1")
    monkeypatch.setenv("CATLASS_DSL_FORCE_RECOMPILE", "0")
    keys = torch.arange(8, dtype=torch.float32)
    rows = keys.view(1, 8, 1, 1).expand(1, 8, 1, 64)
    target = f"npu:{device}"
    q = torch.ones(1, 2, 1, 64, device=target, dtype=torch.float16)
    v = rows.contiguous().to(target, dtype=q.dtype)
    k = v / 64
    with patch.object(
        interface.tla, "compile", wraps=interface.tla.compile
    ) as compile_kernel:
        for width, expected_compiles in zip(
            (4, 2, 4), (1, 1, 1) if dynamic else (1, 2, 2)
        ):
            if dynamic:
                options = dict(
                    mask_mod=causal_sliding_window_mask, aux_scalars=(width,)
                )
            else:
                options = dict(causal=True, window_size=(width - 1, None))
            out, lse = flex.flash_attn_func(
                q, k, v, score_mod=double_score, return_lse=True, **options
            )
            assert compile_kernel.call_count == expected_compiles
            # The two queries align with keys 6 and 7. V stores the key index.
            for row, end in enumerate((6, 7)):
                visible = keys[end - width + 1 : end + 1]
                logits = visible / 4  # scaled QK is key / 8 before double_score
                expected = (logits.softmax(0) * visible).sum()
                torch.testing.assert_close(
                    out[0, row, 0].cpu().float(), expected.expand(64), atol=0.01, rtol=0
                )
                torch.testing.assert_close(
                    lse[0, 0, row].cpu(), logits.logsumexp(0), atol=0.001, rtol=0
                )


@pytest.mark.parametrize("q_len,kv_len,window_left", [(5, 259, 129), (257, 515, 384)])
def test_flex_attention_simd_score_with_builtin_window(flex, device, q_len, kv_len, window_left):
    import torch

    @flex.simd
    def double_score(value, b, h, *, q_idx, kv_idx, seqlen_info, aux_tensors):
        return value * 2.0

    def outer_blocks(b, h, q_idx, kv_idx, seqlen_info, aux_tensors):
        return (kv_idx < 128) | (kv_idx >= 256)

    # Nonadjacent full blocks, with three valid keys in the last block.
    dim = 64
    pos = torch.arange(kv_len)
    values = (pos % 7).float()
    target = f"npu:{device}"
    q = torch.ones(1, q_len, 1, dim, dtype=torch.float16, device=target)
    v = values.view(1, kv_len, 1, 1).expand(-1, -1, -1, dim).contiguous().to(q)
    k = v / dim
    blocks = flex.compute_block_sparsity(
        128, 128, 1, 1, q_len, kv_len, outer_blocks, None, q.device
    )
    end = torch.arange(q_len)[:, None] + kv_len - q_len
    window = (pos >= end - window_left) & (pos <= end + 1)
    for table in (None, blocks):
        out, lse = flex.flash_attn_func(
            q,
            k,
            v,
            score_mod=double_score,
            window_size=(window_left, 1),
            block_sparse_tensors=table,
            return_lse=True,
        )
        keep = window if table is None else window & ((pos < 128) | (pos >= 256))
        logits = (values / 4).expand(q_len, -1).masked_fill(~keep, -torch.inf)
        expected = (logits.softmax(-1) @ values)[:, None].expand(-1, dim)
        torch.testing.assert_close(
            out[0, :, 0].float().cpu(), expected, atol=0.01, rtol=0
        )
        torch.testing.assert_close(
            lse[0, 0].cpu(), logits.logsumexp(-1), atol=0.001, rtol=0
        )


def test_flex_attention_records_original_storage_before_copy(flex, device, monkeypatch):
    import torch

    target = torch.device(f"npu:{device}")
    with torch.npu.device(target):
        producer = torch.npu.current_stream()
        consumer = torch.npu.Stream()
        q = torch.zeros(1, 3, 2, 64, device=target, dtype=torch.float16)
        k = torch.zeros_like(q)
        v = torch.ones(1, 3, 2, 128, device=target, dtype=q.dtype)[..., ::2]
        original_ids = {id(x) for x in (q, k, v)}
        recorded = set()
        record_stream = torch.Tensor.record_stream

        def observe(tensor, stream):
            if id(tensor) in original_ids and stream == consumer:
                recorded.add(id(tensor))
            return record_stream(tensor, stream)

        monkeypatch.setattr(torch.Tensor, "record_stream", observe)
        consumer.wait_stream(producer)
        with torch.npu.stream(consumer):
            out, _ = flex.flash_attn_func(q, k, v)
        producer.wait_stream(consumer)
        assert recorded == original_ids
        assert out.cpu().eq(1).all()


def test_flex_attention_inputs_survive_allocator_reuse(flex, device):
    import weakref
    import torch

    target = torch.device(f"npu:{device}")
    producer = torch.npu.Stream(device=target)
    consumer = torch.npu.Stream(device=target)
    rng = torch.Generator().manual_seed(142)
    shape = (1, 257, 2, 64)
    q_cpu, k_cpu = (torch.randn(shape, generator=rng).half() for _ in range(2))
    v_cpu = torch.randn((*shape[:-1], 128), generator=rng).half()
    scores = (
        q_cpu.float().transpose(1, 2)
        @ k_cpu.float().transpose(1, 2).transpose(-2, -1)
        / 8
    )
    expected = (scores.softmax(-1) @ v_cpu[..., ::2].float().transpose(1, 2)).transpose(
        1, 2
    )

    def inputs():
        q, k, base = (t.to(target) for t in (q_cpu, k_cpu, v_cpu))
        return q, k, base, base[..., ::2]

    with torch.npu.stream(consumer):
        delay = torch.ones((4096, 4096), dtype=torch.float32, device=target)
        scratch = torch.empty_like(delay)
        torch.mm(delay, delay, out=scratch)
        q, k, base, v = inputs()
        flex.flash_attn_func(q, k, v, return_lse=True)
        del q, k, base, v
    torch.npu.synchronize(target)
    for steps in (32, 128, 512):
        with torch.npu.stream(producer):
            q, k, base, v = inputs()
        refs = [weakref.ref(t) for t in (q, k, base, v)]
        pointers = {t.data_ptr() for t in (q, k, base)}
        with torch.npu.stream(consumer):
            consumer.wait_stream(producer)
            for _ in range(steps):
                torch.mm(delay, delay, out=scratch)
            queued = torch.npu.Event()
            queued.record(consumer)
            out, lse = flex.flash_attn_func(q, k, v, return_lse=True)
        del q, k, base, v
        assert all(ref() is None for ref in refs)
        with torch.npu.stream(producer):
            # V is copied from a view. Challenge reuse of the entire source allocation.
            pressure = [
                torch.full(t.shape, 99, dtype=t.dtype, device=target)
                for _ in range(8)
                for t in (q_cpu, v_cpu)
            ]
        overlapped = not queued.query()
        torch.npu.synchronize(target)
        torch.testing.assert_close(out.float().cpu(), expected, atol=0.05, rtol=0)
        torch.testing.assert_close(lse.cpu(), scores.logsumexp(-1), atol=0.05, rtol=0)
        if overlapped:
            assert pointers.isdisjoint(t.data_ptr() for t in pressure)
            return
        del pressure
    pytest.fail(
        "consumer finished the delay before producer allocation pressure in all three attempts"
    )


@pytest.mark.parametrize("dtype_name", ["int8", "uint8"])
def test_flex_attention_byte_mask_inputs(flex, device, dtype_name):
    import catlass.tla as tla
    import torch

    def mask(b, h, q_idx, kv_idx, info, aux_tensors):
        return aux_tensors[0][kv_idx].to(tla.Int32) != 0

    target = torch.device(f"npu:{device}")
    keep = torch.tensor([1, 0], device=target, dtype=getattr(torch, dtype_name))
    q = torch.zeros(1, 1, 1, 64, dtype=torch.float16, device=target)
    k = q.repeat(1, 2, 1, 1)
    v = torch.ones_like(k)
    v[:, 1] = 7
    blocks = flex.compute_block_sparsity(128, 128, 1, 1, 1, 2, mask, [keep], target)
    assert blocks.mask_block_cnt.cpu().item() == 1
    for table in (None, blocks):
        out, lse = flex.flash_attn_func(
            q,
            k,
            v,
            mask_mod=mask,
            aux_tensors=[keep],
            block_sparse_tensors=table,
            return_lse=True,
        )
        assert out.cpu().eq(1).all() and lse.cpu().eq(0).all()


def test_flex_attention_invalid_aux_before_compile(flex, device):
    import torch
    from importlib import import_module
    from experimental.kernel.attention.flex_attention import interface

    classifier = import_module(flex.compute_block_sparsity.__module__)
    target = torch.device(f"npu:{device}")
    q = torch.ones(1, 1, 1, 64, dtype=torch.float16, device=target)

    def keep(b, h, q_idx, kv_idx, info, aux_tensors):
        return kv_idx == 0

    with (
        patch.object(interface, "_compile_kernel", side_effect=AssertionError),
        patch.object(classifier, "_compile_kernel", side_effect=AssertionError),
    ):
        for value, error in [
            (q.reshape(-1)[0], ValueError),
            (torch.empty(1, dtype=torch.float64, device=target), TypeError),
        ]:
            with pytest.raises(error, match=r"aux_tensors\[0\]"):
                flex.flash_attn_func(q, q, q, aux_tensors=[value])
            with pytest.raises(error, match=r"aux_tensors\[0\]"):
                flex.compute_block_sparsity(128, 128, 1, 1, 1, 1, keep, [value], target)
        for scale in (float("inf"), float("nan"), 2.0**128, -(2.0**128), 2**1024):
            with pytest.raises(ValueError, match="softmax_scale"):
                flex.flash_attn_func(q, q, q, softmax_scale=scale)


@pytest.mark.parametrize("sq", [1, 63, 64, 65, 129])
@pytest.mark.parametrize("sk", [1, 65, 129])
def test_flex_attention_query_halves_and_kv_lanes(flex, device, sq, sk):
    import torch
    import catlass.tla as tla

    @flex.simd
    def lane_mask(b, h, q_idx, kv_idx, info, aux_tensors):
        lane = tla.bitwise_and(kv_idx, tla.full(63, tla.Int32))
        return tla.bitwise_and(tla.cmp(lane, 16, "lt"), tla.cmp(q_idx, 0, "gt"))

    @flex.simd
    def lane_score(value, b, h, *, q_idx, kv_idx, seqlen_info, aux_tensors):
        lane = tla.bitwise_and(kv_idx, tla.full(63, tla.Int32))
        return value + tla.where(tla.cmp(lane, 2, "lt"), tla.full(1.0, tla.Float32), tla.full(-1.0, tla.Float32))

    dim = {1: 64, 65: 96, 129: 128}[sk]
    dtype = torch.bfloat16 if sq in (64, 129) else torch.float16
    gen = torch.Generator().manual_seed(sq + sk)
    q, k, v = [torch.randn(1, n, 1, dim, generator=gen).to(dtype) for n in (sq, sk, sk)]
    target = torch.device(f"npu:{device}")
    dev = [x.to(target) for x in (q, k, v)]
    lane = torch.arange(sk) % 64
    logits = (q[0, :, 0].float() @ k[0, :, 0].float().T) * dim**-0.5 + torch.where(lane < 2, 1.0, -1.0)
    logits.masked_fill_(~((torch.arange(sq)[:, None] > 0) & (lane < 16)), -torch.inf)
    ref_lse = logits.logsumexp(-1)
    ref = logits.softmax(-1).nan_to_num() @ v[0, :, 0].float()
    blocks = flex.compute_block_sparsity(128, 128, 1, 1, sq, sk, lane_mask, None, target)
    for table in (None, blocks):
        o, l = flex.flash_attn_func(
            *dev, mask_mod=lane_mask, score_mod=lane_score, block_sparse_tensors=table, return_lse=True
        )
        of = o.cpu()[0, :, 0].float()
        torch.testing.assert_close(of, ref, rtol=0, atol=0.025)
        torch.testing.assert_close(l.cpu()[0, 0], ref_lse, rtol=0, atol=0.004)
        assert torch.equal(of[0], torch.zeros_like(of[0]))


@pytest.mark.parametrize("scale", [0.0, -0.5, 1e-60])
def test_flex_attention_scale_before_mask(flex, device, scale):
    import torch
    import catlass.tla as tla

    @flex.simd
    def first_half(b, h, q_idx, kv_idx, info, aux_tensors):
        return tla.cmp(kv_idx, 64, "lt")

    gen = torch.Generator().manual_seed(719)
    q, k, v = [torch.randn(1, 128, 1, 64, generator=gen).half() for _ in range(3)]
    tensors = [x.to(f"npu:{device}") for x in (q, k, v)]
    logits = (q[0, :, 0].float() @ k[0, :, 0].float().T) * scale
    for mask in (None, first_half):
        scores = logits if mask is None else logits.masked_fill(torch.arange(128) >= 64, -torch.inf)
        ref = scores.softmax(-1) @ v[0, :, 0].float()
        out, lse = flex.flash_attn_func(*tensors, softmax_scale=scale, mask_mod=mask, return_lse=True)
        torch.testing.assert_close(out.cpu()[0, :, 0].float(), ref, rtol=0, atol=0.009)
        torch.testing.assert_close(lse.cpu()[0, 0], scores.logsumexp(-1), rtol=0, atol=0.004)

def test_flex_attention_q_lane_auxiliary_tail(flex, device):
    import torch
    import catlass.tla as tla

    @flex.simd
    def position_score(value, b, h, *, q_idx, kv_idx, seqlen_info, aux_tensors):
        cutoff = tla.bitwise_and(q_idx, tla.full(3, tla.Int32))
        return value + tla.where(
            tla.cmp(kv_idx, cutoff, "eq"),
            tla.full(1.0, tla.Float32),
            tla.full(0.0, tla.Float32),
        )

    def position_mask(b, h, q_idx, kv_idx, info, aux_tensors):
        return kv_idx <= aux_tensors[0][q_idx]

    target = torch.device(f"npu:{device}")
    cutoffs = torch.arange(65, dtype=torch.int32) % 5
    q = torch.zeros(1, 65, 1, 64, dtype=torch.float16, device=target)
    k = torch.zeros_like(q[:, :5]).contiguous()
    values = torch.arange(5, dtype=torch.float16)
    v = values.view(1, 5, 1, 1).expand(1, 5, 1, 64).contiguous().to(target)
    keys = torch.arange(5)
    aux = [cutoffs.to(target)]
    blocks = flex.compute_block_sparsity(128, 128, 1, 1, 65, 5, position_mask, aux, target)
    logits = (keys == (torch.arange(65) % 4)[:, None]).float()
    logits.masked_fill_(keys > cutoffs[:, None], -torch.inf)
    expected = (logits.softmax(-1) @ values.float())[:, None].expand(65, 64)
    for table in (None, blocks):
        out, lse = flex.flash_attn_func(q, k, v, score_mod=position_score, mask_mod=position_mask,
                                       aux_tensors=aux, block_sparse_tensors=table, return_lse=True)
        torch.testing.assert_close(out.cpu()[0, :, 0].float(), expected, atol=0.004, rtol=0)
        torch.testing.assert_close(lse.cpu()[0, 0], logits.logsumexp(-1), atol=0.001, rtol=0)

def test_flex_attention_clamps_auxiliary_gather_in_inactive_lanes(flex, device):
    import torch
    from catlass.tla.runtime import from_dlpack
    from experimental.kernel.attention.flex_attention.modifiers import query_coordinates

    @tla.kernel
    def gather_tail(aux: tla.Tensor, result: tla.Tensor):
        src = tla.allocate(64, tla.Int32, tla.AddressSpace.ub, 256)
        dst = tla.allocate(64, tla.Int32, tla.AddressSpace.ub, 256)
        table = tla.make_tensor_like(src, aux, tla.arch.RowMajor)
        out = tla.make_tensor_like(dst, result, tla.arch.RowMajor)
        loaded = tla.flag("loaded", tla.pipes.MTE2, tla.pipes.VECTOR)
        ready = tla.flag("ready", tla.pipes.VECTOR, tla.pipes.MTE3)
        with tla.vector():
            if tla.arch.sub_block_idx() == 0:
                tla.copy(table, aux)
                tla.set_flag(loaded)
                tla.wait_flag(loaded)
                with tla.vec.func(mode="simd"):
                    q, _ = query_coordinates(64, 17, 81)
                    out.store(tla.gather(table, q - 64))
                tla.set_flag(ready)
                tla.wait_flag(ready)
                tla.copy(result, out)

    table = torch.arange(64, dtype=torch.int32) * 3 + 1
    src = table.to(f"npu:{device}")
    dst = torch.empty_like(src)
    args = [from_dlpack(t, layout_tag=tla.arch.RowMajor) for t in (src, dst)]
    compiled = tla.compile(gather_tail, *args, options="--npu-arch 3510")
    compiled(*args, block_num=1)
    torch.testing.assert_close(dst.cpu(), table[torch.arange(64).clamp_max(16)])
