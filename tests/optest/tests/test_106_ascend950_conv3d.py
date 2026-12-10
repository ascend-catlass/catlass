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


# 输入 N/C/D/H/W、输出通道、卷积核、stride、padding、dilation。
CASES = [
    pytest.param(
        ((2, 16, 4, 8, 8), 32, (3, 3, 3), (1, 1, 1), (1, 1, 1), (1, 1, 1)),
        torch.float16,
        id="fp16_regular",
    ),
    pytest.param(
        ((1, 17, 7, 9, 11), 31, (3, 3, 3), (2, 1, 2), (2, 2, 2), (2, 2, 2)),
        torch.bfloat16,
        id="bf16_channel_tail_strided_dilated",
    ),
]


def assert_precision(actual, expected):
    # ATK experimental_standard.md: 1 ULP 混合容差，99% 匹配率，另检查最大误差。
    tolerance = 2 ** (-10 if actual.dtype == torch.float16 else -7)
    error = (actual.float() - expected).abs()
    matched = error <= tolerance + tolerance * expected.abs()
    assert matched.float().mean().item() >= 0.99
    rounded = expected.to(actual.dtype).abs()
    ulp = (torch.nextafter(rounded, torch.full_like(rounded, float("inf"))) - rounded).float()
    assert torch.all((error <= 0.1) | (error <= 32 * ulp)), error.max().item()


@only_on_3510
@pytest.mark.parametrize("case,dtype", CASES)
def test_ascend950_conv3d(case, dtype):
    shape, channels, kernel, stride, padding, dilation = case
    torch.manual_seed(106)
    fmap = torch.rand(shape, dtype=dtype) * 2 - 1
    weight = torch.rand((channels, shape[1], *kernel), dtype=dtype) * 2 - 1
    bias_dtype = torch.float16 if dtype == torch.float16 else torch.float32
    bias = torch.rand(channels, dtype=bias_dtype) * 2 - 1
    expected = F.conv3d(fmap.float(), weight.float(), bias.float(), stride, padding, dilation)
    # 连续切片具有非零 storage_offset，防止适配器错误使用 storage().data()。
    fmap_npu = torch.cat((torch.zeros_like(fmap), fmap), dim=0).npu()[shape[0]:]
    result = torch_catlass.ascend950_conv3d(fmap_npu, weight.npu(), bias.npu(), stride, padding, dilation)
    assert result.shape == expected.shape
    assert result.dtype == dtype and result.device == fmap_npu.device
    assert_precision(result.cpu(), expected)


@only_on_3510
def test_ascend950_conv3d_current_stream():
    with torch.npu.stream(torch.npu.Stream()):
        fmap = torch.ones((1, 3, 2, 3, 5), dtype=torch.float16, device="npu")
        weight = torch.ones((7, 3, 1, 1, 1), dtype=torch.float16, device="npu")
        bias = torch.ones(7, dtype=torch.float16, device="npu")
        output = torch_catlass.ascend950_conv3d(fmap, weight, bias)
        assert torch.equal(output.cpu(), torch.full((1, 7, 2, 3, 5), 4, dtype=torch.float16))


@only_on_3510
def test_ascend950_conv3d_invalid_inputs():
    fmap = torch.ones((1, 16, 3, 3, 3), dtype=torch.float16, device="npu")
    weight = torch.ones((16, 16, 1, 1, 1), dtype=torch.float16, device="npu")
    bias = torch.ones(16, dtype=torch.float16, device="npu")
    for attribute in ("stride", "padding", "dilation"):
        with pytest.raises(RuntimeError, match="D/H/W"):
            torch_catlass.ascend950_conv3d(fmap, weight, bias, **{attribute: (1, 1)})

    blocked = torch_npu.empty_with_format(fmap.shape, dtype=fmap.dtype, device=fmap.device, acl_format=32)
    assert torch_npu.get_npu_format(blocked) == 32
    with pytest.raises(RuntimeError, match="unblocked"):
        torch_catlass.ascend950_conv3d(blocked, weight, bias)
