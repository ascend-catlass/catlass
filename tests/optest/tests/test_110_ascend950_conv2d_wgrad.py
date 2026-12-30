# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
# BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
# the software repository for the full text of the License.

import pytest
import torch
import torch.nn.functional as F
import torch_npu

import torch_catlass
from common import only_on_3510
from wgrad_common import check_precision


CASES = [
    pytest.param("window", torch.float16, id="fp16_window"),
    pytest.param("identity", torch.bfloat16, id="bf16_identity"),
    pytest.param("padding_stride", torch.float16, id="fp16_padding_stride"),
]


@only_on_3510
@pytest.mark.parametrize("kind,dtype", CASES)
def test_ascend950_conv2d_wgrad(kind, dtype):
    device = torch.device("npu", torch.npu.current_device())

    def run_case(kernel, stride, padding, dilation, shape, splitk, identity):
        torch.manual_seed(110)
        input = torch.randn(shape).to(dtype)
        weight_shape = (19, shape[1], *kernel)
        output_shape = F.conv2d(
            input.float(), torch.zeros(weight_shape), stride=stride,
            padding=padding, dilation=dilation).shape
        dy = torch.randn(output_shape).to(dtype)
        golden = torch.nn.grad.conv2d_weight(
            input.double(), weight_shape, dy.double(), stride, padding, dilation)
        with torch.npu.stream(torch.npu.Stream()):
            input_npu = torch.cat((torch.zeros_like(input), input)).to(device)[shape[0]:]
            dy_npu = torch.cat((torch.zeros_like(dy), dy)).to(device)[shape[0]:]
            input_npu.add_(0)
            dy_npu.add_(0)
            actual = torch_catlass.ascend950_conv2d_wgrad(
                dy_npu, input_npu, kernel, stride, padding, dilation, splitk, identity)
            assert actual.shape == weight_shape and actual.dtype == dtype
            assert actual.device == device and actual.is_contiguous()
            assert torch_npu.get_npu_format(actual) in (0, 2)
            check_precision(actual, golden)

    if kind == "window":
        run_case((3, 3), (1, 1), (1, 1), (1, 1), (1, 96, 9, 11), 3, False)
    elif kind == "identity":
        run_case((1, 1), (1, 1), (0, 0), (1, 1), (1, 96, 9, 11), 1, True)
    else:
        # A padded top edge leaves a fully empty last row band.
        run_case((1, 7), (1, 1), (1, 0), (2, 2), (1, 8, 9, 13), 1, False)
        run_case((1, 7), (1, 1), (1, 0), (2, 2), (1, 8, 9, 13), 3, False)
        # 63 is the largest H/W stride the LoadData3D descriptor can encode.
        run_case((1, 1), (63, 63), (0, 0), (1, 1), (1, 4, 9, 11), 1, False)


@only_on_3510
@pytest.mark.parametrize("identity", [False, True])
def test_ascend950_conv2d_wgrad_long_reduction(identity):
    # A single long FP32 sum loses the unit contribution between +2**25
    # and -2**25. The last pixel also exercises a partial reduction chunk.
    x = torch.ones((1, 1, 1, 65537), dtype=torch.float16)
    dy = torch.zeros_like(x)
    dy[..., :16384] = 2048
    dy[..., 16384] = 1
    dy[..., 32768:49152] = -2048
    dy[..., -1] = 2
    actual = torch_catlass.ascend950_conv2d_wgrad(
        dy.npu(), x.npu(), (1, 1), identity=identity, enable_high_prec=True)
    assert actual.item() == 3


@only_on_3510
def test_ascend950_conv2d_wgrad_rejects_invalid_inputs():
    device = torch.device("npu", torch.npu.current_device())
    input = torch.ones((1, 17, 9, 11), dtype=torch.float16, device=device)
    dy = torch.ones((1, 19, *input.shape[2:]), dtype=torch.float16, device=device)
    op = torch_catlass.ascend950_conv2d_wgrad
    with pytest.raises((RuntimeError, ValueError)):
        op(dy.float(), input, (1, 1))
    with pytest.raises((RuntimeError, ValueError)):
        op(dy, input.cpu(), (1, 1))
    with pytest.raises((RuntimeError, ValueError)):
        op(dy, input.transpose(-1, -2), (1, 1))
    with pytest.raises((RuntimeError, ValueError)):
        op(dy, input, (1, 1), splitk=0)
    with pytest.raises((RuntimeError, ValueError)):
        op(dy, input, (1, 1), stride=(1,))
    with pytest.raises((RuntimeError, ValueError)):
        op(dy, input, (3, 3), padding=(1, 1), identity=True)
    wide = torch.ones((1, 4, 9, 11), dtype=torch.float16, device=device)
    wide_dy = torch.ones((1, 19, 1, 1), dtype=torch.float16, device=device)
    for stride_hw in ((64, 64), (255, 1)):
        with pytest.raises((RuntimeError, ValueError)):
            op(wide_dy, wide, (1, 1), stride=stride_hw)
