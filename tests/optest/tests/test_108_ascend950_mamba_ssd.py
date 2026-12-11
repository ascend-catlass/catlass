# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
# BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See the License
# root for the full text of the License.

import pytest
import torch

import torch_catlass
from common import only_on_3510


def recurrent_reference(x, b, c, delta, prefix, initial):
    """逐 token FP64 递推，独立检查分块计算。"""
    batch, heads, width, chunks, length = x.shape
    state = initial.double().clone()
    output = torch.empty_like(x, dtype=torch.float64)
    states = []
    mapping = torch.arange(heads) // (heads // b.shape[1])
    for chunk in range(chunks):
        previous = torch.zeros(batch, heads, dtype=torch.float64)
        for token in range(length):
            p = prefix[:, :, chunk, token].double()
            xt = x[:, :, :, chunk, token].double()
            bt = b[:, mapping, :, chunk, token].double()
            ct = c[:, mapping, :, chunk, token].double()
            state *= (p - previous).exp()[..., None, None]
            state += (
                xt.unsqueeze(-1) * bt.unsqueeze(-2) * delta[:, :, chunk, token, None, None].double()
            )
            output[:, :, :, chunk, token] = (state * ct.unsqueeze(-2)).sum(-1)
            previous = p
        states.append(state.clone())
    return output, state, torch.stack(states, dim=2)


@only_on_3510
@pytest.mark.parametrize(
    "dtype,d_mode,has_z,has_initial,store",
    [
        (torch.float16, 0, False, False, False),
        (torch.bfloat16, 0, False, False, False),
        (torch.float16, 1, True, True, True),
        (torch.bfloat16, 2, True, True, True),
    ],
)
def test_mamba_ssd_features(dtype, d_mode, has_z, has_initial, store):
    torch.manual_seed(108)
    batch, heads, groups, width, chunks, length, state_dim = 2, 4, 2, 64, 2, 128, 128
    x = (torch.randn(batch, heads, width, chunks, length) * 0.1).to(dtype)
    b, c = [
        (torch.randn(batch, groups, state_dim, chunks, length) * 0.1).to(dtype)
        for _ in range(2)
    ]
    delta = (torch.rand(batch, heads, chunks, length) * 0.02).to(dtype)
    prefix = (-delta.float()).cumsum(-1)
    initial = (torch.randn(batch, heads, width, state_dim) * 0.1).to(dtype)
    d = torch.randn(heads, width if d_mode == 2 else 1).to(dtype) if d_mode else None
    z = torch.randn_like(x) if has_z else None
    inputs = (x, b, c, delta, prefix, d, z, initial if has_initial else None)
    device_inputs = tuple(t.npu().contiguous() if t is not None else None for t in inputs)
    actual = torch_catlass.ascend950_mamba_ssd(*device_inputs, store_intermediate=store)
    y, final, intermediate = recurrent_reference(
        x, b, c, delta, prefix, initial if has_initial else torch.zeros_like(initial)
    )
    if d is not None:
        y += x.double() * d.double()[None, :, :, None, None]
    if z is not None:
        y *= z.double() * torch.sigmoid(z.double())
    expected = (y, final, intermediate) if store else (y, final)
    tolerance = torch.finfo(dtype).eps
    assert len(actual) == len(expected)
    for result, reference in zip(actual, expected):
        assert result.shape == reference.shape
        assert result.dtype == dtype
        assert result.device == device_inputs[0].device
        torch.testing.assert_close(result.cpu().double(), reference, rtol=tolerance, atol=tolerance)
    if store:
        assert torch.equal(actual[1], actual[2][:, :, -1])
