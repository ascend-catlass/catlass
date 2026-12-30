# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
# BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
# the software repository for the full text of the License.

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import torch_npu

import torch_catlass
from common import only_on_3510
from wgrad_common import check_precision


CASES = [
    pytest.param(
        torch.float16, (3, 3, 3), (1, 1, 1), (0, 1, 1), (1, 1, 1), (1, 96, 4, 9, 11), 1, False,
        id="fp16_regular",
    ),
    pytest.param(
        torch.bfloat16, (3, 3, 3), (1, 2, 2), (0, 1, 1), (1, 1, 1), (1, 96, 4, 9, 11), 1, False,
        id="bf16_strided",
    ),
    pytest.param(
        torch.float16, (3, 3, 3), (1, 1, 1), (0, 1, 1), (1, 1, 1), (1, 96, 4, 9, 11), 3, False,
        id="fp16_splitk",
    ),
    pytest.param(
        torch.bfloat16, (3, 3, 3), (1, 1, 1), (0, 1, 1), (1, 1, 1), (1, 17, 4, 9, 11), 2, False,
        id="bf16_folded_cin17",
    ),
    pytest.param(
        torch.float16, (3, 3, 3), (1, 1, 1), (0, 1, 1), (1, 1, 1), (1, 32, 4, 9, 11), 1, False,
        id="fp16_folded_cin32",
    ),
    # The 2 x 54 window spans multiple K parts. The last column band is one pixel wide.
    pytest.param(
        torch.bfloat16, (3, 3, 3), (1, 1, 1), (1, 1, 1), (1, 1, 1), (1, 17, 3, 5, 55), 1, False,
        id="bf16_multi_k_tail",
    ),
    pytest.param(
        torch.float16, (3, 3, 3), (1, 1, 1), (1, 0, 0), (1, 1, 1), (1, 17, 1, 5, 5), 1, True,
        id="fp16_depth_padding",
    ),
    pytest.param(
        torch.float16, (5, 5, 5), (1, 1, 1), (0, 0, 0), (1, 1, 1), (1, 17, 5, 5, 7), 1, False,
        id="fp16_large_tap",
    ),
    pytest.param(
        torch.float16, (12, 12, 12), (1, 1, 1), (0, 0, 0), (1, 1, 1), (1, 17, 12, 14, 14), 2, False,
        id="fp16_multi_tap",
    ),
    pytest.param(
        torch.float16, (1, 1, 1), (1, 63, 63), (0, 0, 0), (1, 1, 1), (1, 4, 1, 4, 4), 1, False,
        id="fp16_max_load3d_stride",
    ),
]


@only_on_3510
@pytest.mark.parametrize(
    "dtype,kernel,stride,padding,dilation,shape,splitk,zero_depth", CASES)
def test_ascend950_conv3d_wgrad(
        dtype, kernel, stride, padding, dilation, shape, splitk, zero_depth):
    torch.manual_seed(109)
    input = torch.randn(shape).to(dtype)
    weight_shape = (19, shape[1], *kernel)
    output_shape = F.conv3d(
        input.float(), torch.zeros(weight_shape), stride=stride,
        padding=padding, dilation=dilation).shape
    dy = torch.randn(output_shape).to(dtype)
    golden = torch.nn.grad.conv3d_weight(
        input.double(), weight_shape, dy.double(), stride, padding, dilation)
    device = torch.device("npu", torch.npu.current_device())
    with torch.npu.stream(torch.npu.Stream()):
        # Nonzero storage_offset exercises the adapter's real storage contract.
        input_npu = torch.cat((torch.zeros_like(input), input)).to(device)[shape[0]:]
        dy_npu = torch.cat((torch.zeros_like(dy), dy)).to(device)[shape[0]:]
        input_npu.add_(0)
        dy_npu.add_(0)
        actual = torch_catlass.ascend950_conv3d_wgrad(
            dy_npu, input_npu, kernel, stride, padding, dilation, splitk, False)
        assert actual.shape == weight_shape and actual.dtype == dtype
        assert actual.device == device
        assert torch_npu.get_npu_format(actual) == 2
        check_precision(actual, golden)
        if zero_depth:
            zero_slices = torch.cat(
                (actual[..., 0, :, :].flatten(), actual[..., kernel[0] - 1, :, :].flatten()))
            assert torch.allclose(zero_slices, torch.zeros_like(zero_slices), atol=1e-3)


@only_on_3510
@pytest.mark.parametrize("seed,shape,dtype,splitk", [
    (298, (7, 2, 255, 255, 8), torch.float16, 1),
    (1475, (3, 2, 255, 4, 1024), torch.bfloat16, 3),
])
def test_ascend950_conv3d_wgrad_long_reduction(seed, shape, dtype, splitk):
    # Match ATK's input order and initial FP16 quantization, including for BF16.
    rng = np.random.RandomState(seed)
    dy = torch.from_numpy(rng.uniform(-5, 5, shape).astype(np.float16)).to(dtype)
    x = torch.from_numpy(rng.uniform(-5, 5, shape).astype(np.float16)).to(dtype)
    # A 1x1x1 filter reduces the spatial dot products over the batch.
    golden = (dy.flatten(2).double() @ x.flatten(2).double().transpose(1, 2)).sum(0)
    actual = torch_catlass.ascend950_conv3d_wgrad(
        dy.npu(), x.npu(), (1, 1, 1), splitk=splitk, enable_high_prec=True)
    check_precision(actual[:, :, 0, 0, 0], golden)


@only_on_3510
def test_ascend950_conv3d_wgrad_rejects_invalid_inputs():
    device = torch.device("npu", torch.npu.current_device())
    input = torch.ones((1, 17, 4, 9, 11), dtype=torch.float16, device=device)
    dy = torch.ones((1, 19, *input.shape[2:]), dtype=torch.float16, device=device)
    op = torch_catlass.ascend950_conv3d_wgrad
    with pytest.raises((RuntimeError, ValueError)):
        op(dy.float(), input, (1, 1, 1))
    with pytest.raises((RuntimeError, ValueError)):
        op(dy, input.cpu(), (1, 1, 1))
    with pytest.raises((RuntimeError, ValueError)):
        op(dy, input.transpose(-1, -2), (1, 1, 1))
    with pytest.raises((RuntimeError, ValueError)):
        op(dy, input, (1, 1, 1), splitk=0)
    with pytest.raises((RuntimeError, ValueError)):
        op(dy, input, (1, 1, 1), stride=(1,))
    with pytest.raises((RuntimeError, ValueError)):
        op(dy, input, (1, 1, 1), identity=True)
    with pytest.raises((RuntimeError, ValueError)):
        op(dy, input, (1, 1, 1), stride=(1, 64, 1))
    with pytest.raises((RuntimeError, ValueError)):
        op(dy, input, (1, 1, 1), stride=(1, 1, 255))

    padded_dy = torch.ones((1, 19, 4, 13, 11), dtype=torch.float16, device=device)
    with pytest.raises((RuntimeError, ValueError)):
        op(padded_dy, input, (1, 1, 1), padding=(0, 2, 0))
    huge_input = torch.ones((1, 17, 12, 12, 14), dtype=torch.float16, device=device)
    huge_dy = torch.ones((1, 19, 1, 3, 5), dtype=torch.float16, device=device)
    with pytest.raises((RuntimeError, ValueError)):
        op(huge_dy, huge_input, (12, 12, 12), padding=(0, 1, 1))
