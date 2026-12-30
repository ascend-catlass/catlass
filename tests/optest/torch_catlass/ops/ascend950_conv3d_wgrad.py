# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
# BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
# the software repository for the full text of the License.

import torch

_DTYPE_ALIASES = {
    "fp16": torch.float16,
    "float16": torch.float16,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp32": torch.float32,
    "float32": torch.float32,
}


def _resolve_dtype(value):
    """Map a dtype spelling such as ``"fp32"`` onto a torch dtype."""
    if not isinstance(value, str):
        return value
    lowered = value.lower()
    resolved = _DTYPE_ALIASES.get(lowered, getattr(torch, lowered, None))
    if resolved is None:
        raise ValueError(f"{value} is not a data type of torch")
    return resolved


def ascend950_conv3d_wgrad(grad_output, input, kernel_size, stride=(1, 1, 1),
                              padding=(0, 0, 0), dilation=(1, 1, 1), splitk=1, identity=False,
                              enable_high_prec=False, outDType=None):
    """Native contiguous Conv3D gradWeight, groups=1, FP16/BF16/FP32 output.

    Uses a fixed compiled tile. splitk is explicit; identity selects the 2D
    1x1 specialization and is rejected for incompatible geometry or for 3D.

    Args:
        grad_output: dY with shape ``(N, Cout, Do, Ho, Wo)`` on NPU.
        input: X with shape ``(N, Cin, Di, Hi, Wi)`` on NPU, same dtype as
            ``grad_output``.
        kernel_size: Filter extent ``(Kd, Kh, Kw)``.
        stride: Convolution strides ``(strideD, strideH, strideW)``.
        padding: Symmetric padding ``(padD, padH, padW)``.
        dilation: Dilations ``(dilationD, dilationH, dilationW)``.
        splitk: Requested reduction partitions.
        identity: Select the 2D 1x1 specialization; rejected for 3D.
        enable_high_prec: Sum the FP32 partial planes with Kahan compensation.
        outDType: Output dtype. Defaults to ``grad_output.dtype``. Accepted
            strings include ``float16`` / ``fp16``, ``bfloat16`` / ``bf16``
            and ``float32`` / ``fp32``; ``float32`` publishes the FP32
            accumulator without narrowing it to the operand dtype.

    Returns:
        gradWeight with shape ``(Cout, Cin, Kd, Kh, Kw)`` on the active NPU device.
    """
    if outDType is None:
        outDType = grad_output.dtype
    outDType = _resolve_dtype(outDType)
    return torch.ops.catlass.ascend950_conv3d_wgrad(
        grad_output, input, list(kernel_size), list(stride), list(padding),
        list(dilation), splitk, identity, enable_high_prec, outDType)
