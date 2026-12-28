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
import torch_npu
import torch_catlass

from common import only_on_3510


@only_on_3510
def test_ascend950_batched_matmul():
    """Compare CATLASS Ascend950 batched matmul TLA against torch.bmm."""
    B, m, n, k = 5, 256, 512, 1024
    a = torch.randn(B, m, k, dtype=torch.float32, device="npu")
    b = torch.randn(B, k, n, dtype=torch.float32, device="npu")

    result = torch_catlass.ascend950_batched_matmul(
        a, b, "float32", False, False, False, False
    )
    expected = torch.bmm(a, b)

    assert result.shape == (B, m, n)
    assert result.dtype == torch.float32
    assert result.device.type == "npu"
    assert torch.allclose(result, expected, rtol=1e-3, atol=1e-3)


@only_on_3510
def test_ascend950_batched_matmul_fp16():
    """Test Ascend950 batched matmul with fp16 dtype."""
    B, m, n, k = 4, 128, 64, 256
    a = torch.randn(B, m, k, dtype=torch.float16, device="npu")
    b = torch.randn(B, k, n, dtype=torch.float16, device="npu")

    result = torch_catlass.ascend950_batched_matmul(
        a, b, "float16", False, False, False, False
    )
    expected = torch.bmm(a.float(), b.float())

    assert result.shape == (B, m, n)
    assert result.dtype == torch.float16
    assert result.device.type == "npu"
    assert torch.allclose(result.float(), expected, rtol=1e-2, atol=1e-2)


@only_on_3510
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("batched", [False, True])
def test_single_matrix_preserves_input_rank(dtype, batched):
    prefix = (1,) if batched else ()
    a = torch.ones((*prefix, 32, 64), device="npu", dtype=dtype)
    b = torch.full((*prefix, 64, 96), 2.0, device="npu", dtype=dtype)
    result = torch_catlass.ascend950_batched_matmul(a, b, dtype)
    assert result.shape == (*prefix, 32, 96)
    assert result.device == a.device
    assert result.dtype == dtype
    expected = torch.full_like(result, 128.0)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    if batched:
        # A singleton batch is still a valid input to another batched operation.
        rhs = torch.ones((1, 96, 16), device="npu", dtype=dtype)
        torch.testing.assert_close(torch.bmm(result, rhs), torch.bmm(expected, rhs), rtol=0, atol=0)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
