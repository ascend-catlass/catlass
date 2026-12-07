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

import torch_catlass
from common import only_on_3510

CASES = [
    ([1, 16, 2, 8, 8], 16, [1, 1, 1], [1, 1, 1], [0, 0, 0, 0, 0, 0], [1, 1, 1], 1),
    ([1, 16, 4, 12, 16], 32, [3, 3, 3], [1, 1, 1], [1, 1, 1, 1, 1, 1], [1, 1, 1], 1),
    ([1, 3, 3, 9, 11], 16, [3, 3, 3], [1, 1, 1], [1, 1, 1, 1, 1, 1], [1, 1, 1], 1),
    ([1, 6, 4, 11, 13], 10, [2, 3, 2], [2, 1, 2], [1, 0, 2, 1, 1, 2], [1, 2, 2], 2),
    ([1, 16, 4, 8, 10], 32, [3, 3, 3], [2, 2, 2], [1, 1, 1, 1, 1, 1], [1, 1, 1], 1),
    ([1, 17, 5, 9, 11], 32, [3, 3, 3], [2, 2, 2], [1, 1, 1, 1, 1, 1], [1, 1, 1], 1),
]


@only_on_3510
@pytest.mark.parametrize(
    "input_size,output_channels,kernel_size,stride,padding,dilation,groups", CASES
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_ascend950_conv3d_dgrad(
    input_size, output_channels, kernel_size, stride, padding, dilation, groups, dtype
):
    torch.manual_seed(109 + 3)
    grad_output_size = [input_size[0], output_channels] + [
        (
            input_size[axis + 2]
            + padding[2 * axis]
            + padding[2 * axis + 1]
            - dilation[axis] * (kernel_size[axis] - 1)
            - 1
        )
        // stride[axis]
        + 1
        for axis in range(3)
    ]
    grad_output = torch.randn(grad_output_size, dtype=dtype)
    weights = torch.randn([output_channels, input_size[1] // groups, *kernel_size], dtype=dtype)
    padded_size = input_size[:2] + [
        input_size[axis + 2] + padding[2 * axis] + padding[2 * axis + 1] for axis in range(3)
    ]
    golden = torch.nn.grad.conv3d_input(
        padded_size, weights.double(), grad_output.double(), stride, 0, dilation, groups
    )
    crop = (slice(None), slice(None)) + tuple(
        slice(padding[2 * axis], padding[2 * axis] + input_size[axis + 2]) for axis in range(3)
    )
    golden = golden[crop].to(dtype)
    result = torch_catlass.ascend950_conv3d_dgrad(
        grad_output.npu(), weights.npu(), input_size, stride, padding, dilation, groups
    )
    torch.npu.synchronize()
    assert (
        list(result.shape) == input_size and result.dtype == dtype and result.device.type == "npu"
    )
    tolerance = torch.finfo(dtype).eps
    torch.testing.assert_close(result.cpu(), golden, rtol=tolerance, atol=tolerance)

    # Device-side Torch producers must be submitted before the native launch.
    device_grad = grad_output.npu()
    device_weight = weights.npu()
    produced = torch_catlass.ascend950_conv3d_dgrad(
        device_grad + 0, device_weight * 1, input_size, stride, padding, dilation, groups
    )
    torch.testing.assert_close(produced.cpu(), golden, rtol=tolerance, atol=tolerance)


@only_on_3510
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_conv3d_dgrad_input_device_guard(dtype):
    if torch.npu.device_count() < 2:
        pytest.skip("requires two NPU devices")
    previous = torch.npu.current_device()
    target = (previous + 1) % torch.npu.device_count()
    input_size = [1, 16] + [3] * 3
    grad_output = torch.ones(input_size, dtype=dtype, device=f"npu:{target}")
    weights = torch.ones([16, 16] + [1] * 3, dtype=dtype, device=f"npu:{target}")
    assert torch.npu.current_device() == previous
    result = torch_catlass.ascend950_conv3d_dgrad(
        grad_output, weights, input_size, [1] * 3, [0] * 6, [1] * 3, 1
    )
    assert torch.npu.current_device() == previous
    assert result.device == grad_output.device
    torch.testing.assert_close(result.cpu(), torch.full(input_size, 16, dtype=dtype))
