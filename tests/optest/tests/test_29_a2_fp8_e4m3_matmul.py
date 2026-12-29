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


from common import only_on_2201


@only_on_2201
def test_a2_fp8_e4m3_matmul():
    """Compare the CATLASS FP8 E4M3 matmul wrapper against a reference computation.

    Golden logic (from examples/29_a2_fp8_e4m3_matmul/gen_data.py):
    A and B are FP8 E4M3 values (stored as int8), dequantized to fp16 via
    prologue, then matmul with fp32 accumulator. Reference:
      C = fp16(fp8_A) @ fp16(fp8_B)  in fp32 precision.
    """
    m, n, k = 256, 256, 256

    a_f32 = torch.randn(m, k, dtype=torch.float32)
    b_f32 = torch.randn(k, n, dtype=torch.float32)

    a_fp8 = a_f32.to(torch.float8_e4m3fn)
    b_fp8 = b_f32.to(torch.float8_e4m3fn)

    a_int8 = a_fp8.view(torch.int8).npu()
    b_int8 = b_fp8.view(torch.int8).npu()

    result = torch_catlass.a2_fp8_e4m3_matmul(
        a_int8, b_int8, "float16", transA=False, transB=False
    )

    a_fp16 = a_fp8.to(torch.float16)
    b_fp16 = b_fp8.to(torch.float16)
    expected = torch.matmul(a_fp16.float(), b_fp16.float()).to(torch.float16).npu()

    assert result.shape == (m, n)
    assert result.dtype == torch.float16
    assert result.device.type == "npu"

    rtol = 1e-1
    atol = 1e-1
    assert torch.allclose(result.float(), expected.float(), rtol=rtol, atol=atol), (
        f"Results not close: max diff = {(result.float() - expected.float()).abs().max().item()}"
    )


@only_on_2201
def test_a2_fp8_e4m3_matmul_nan_decode():
    """Verify FP8 E4M3FN NaN encodings (0x7F/0xFF) decode to NaN rather than +/-480."""
    # 1. Exhaustive 256-code decode table with 16-aligned Cube fractal shape (256x16x16):
    #    column 0 of A holds bytes 0x00..0xFF, B[0, 0] = 0x38 (1.0), rest 0x00 (+0.0).
    a_table = torch.zeros((256, 16), dtype=torch.uint8)
    a_table[:, 0] = torch.arange(256, dtype=torch.uint8)
    b_table = torch.zeros((16, 16), dtype=torch.uint8)
    b_table[0, 0] = 0x38

    out_table = (
        torch_catlass.a2_fp8_e4m3_matmul(
            a_table.view(torch.int8).npu(),
            b_table.view(torch.int8).npu(),
            "float16",
            transA=False,
            transB=False,
        )
        .cpu()[:, 0]
    )
    expected_table = a_table[:, 0].view(torch.float8_e4m3fn).to(torch.float16)

    assert torch.isnan(out_table[0x7F]), f"0x7F must decode to NaN, got {out_table[0x7F].item()}"
    assert torch.isnan(out_table[0xFF]), f"0xFF must decode to NaN, got {out_table[0xFF].item()}"
    finite_mask = torch.ones(256, dtype=torch.bool)
    finite_mask[0x7F] = False
    finite_mask[0xFF] = False
    assert torch.equal(out_table[finite_mask], expected_table[finite_mask]), (
        "Finite FP8 E4M3FN encodings must decode identically to torch.float8_e4m3fn"
    )

    # 2. Single +NaN (0x7F) in A (16x16x16): row 0 must be NaN, remaining rows must be 16.0
    a_16 = torch.full((16, 16), 0x38, dtype=torch.uint8)
    a_16[0, 0] = 0x7F
    b_16 = torch.full((16, 16), 0x38, dtype=torch.uint8)
    c_a = torch_catlass.a2_fp8_e4m3_matmul(
        a_16.view(torch.int8).npu(),
        b_16.view(torch.int8).npu(),
        "float16",
        transA=False,
        transB=False,
    ).cpu()
    assert torch.isnan(c_a[0]).all(), f"Expected NaN in row 0, got {c_a[0]}"
    assert torch.equal(c_a[1:], torch.full((15, 16), 16.0, dtype=torch.float16))

    # 3. Single -NaN (0xFF) in B (16x16x16): col 0 must be NaN, remaining cols must be 16.0
    a_16_b = torch.full((16, 16), 0x38, dtype=torch.uint8)
    b_16_b = torch.full((16, 16), 0x38, dtype=torch.uint8)
    b_16_b[0, 0] = 0xFF
    c_b = torch_catlass.a2_fp8_e4m3_matmul(
        a_16_b.view(torch.int8).npu(),
        b_16_b.view(torch.int8).npu(),
        "float16",
        transA=False,
        transB=False,
    ).cpu()
    assert torch.isnan(c_b[:, 0]).all(), f"Expected NaN in col 0, got {c_b[:, 0]}"
    assert torch.equal(c_b[:, 1:], torch.full((16, 15), 16.0, dtype=torch.float16))


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
