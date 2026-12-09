# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU data generation shared by the 2D and 3D dgrad examples."""

from pathlib import Path
import sys
import torch


def main(dimensions):
    dtype_index = 18 if dimensions == 3 else 13
    arguments = sys.argv[1:]
    if len(arguments) not in (dtype_index + 1, dtype_index + 2):
        message = "Expected convolution dimensions, dtype and optional groups;"
        raise SystemExit(message + " see README.md")
    values = [int(value) for value in arguments[:dtype_index]]
    dtype_name = arguments[dtype_index]
    if dtype_name not in ("float16", "bfloat16"):
        raise ValueError("dtype must be float16 or bfloat16")
    groups = int(arguments[-1]) if len(arguments) == dtype_index + 2 else 1
    n, cin = values[:2]
    spatial = tuple(values[2 : 2 + dimensions])
    cout = values[2 + dimensions]
    index = 3 + dimensions
    parameters = []
    for i in range(4):
        start = index + i * dimensions
        parameters.append(tuple(values[start : start + dimensions]))
    kernel, stride, dilation, padding = parameters
    positive_dimensions = (n, cin, cout, groups) + spatial + kernel
    positive_dimensions += stride + dilation
    if min(positive_dimensions) <= 0 or min(padding) < 0:
        raise ValueError("Invalid convolution parameters")
    if cin % groups or cout % groups:
        raise ValueError("Channels must be divisible by groups")
    axes = zip(spatial, padding, dilation, kernel, stride)
    output = []
    for size, pad, dil, tap, step in axes:
        extent = size + 2 * pad - dil * (tap - 1) - 1
        output.append(extent // step + 1)
    output = tuple(output)
    if min(output) <= 0:
        raise ValueError("Invalid convolution output")
    torch.set_num_threads(8)
    torch.manual_seed(950)
    dtype = torch.float16 if dtype_name == "float16" else torch.bfloat16
    dy = torch.empty((n, cout, *output), device="cpu")
    dy.uniform_(-0.1, 0.1)
    dy = dy.to(dtype)
    weight_shape = (cout, cin // groups, *kernel)
    weight = torch.empty(weight_shape, device="cpu")
    weight.uniform_(-0.1, 0.1)
    weight = weight.to(dtype)
    operation = torch.nn.grad.conv3d_input
    if dimensions != 3:
        operation = torch.nn.grad.conv2d_input
    golden = operation(
        (n, cin, *spatial),
        weight.float(),
        dy.float(),
        stride,
        padding,
        dilation,
        groups,
    )
    data = Path("data")
    data.mkdir(exist_ok=True)
    dy.contiguous().view(torch.int16).numpy().tofile(data / "dy.bin")
    weight.contiguous().view(torch.int16).numpy().tofile(data / "weight.bin")
    golden.contiguous().numpy().tofile(data / "golden.bin")
    message = "Generated data/dy.bin, data/weight.bin and CPU FP32"
    print(message + " data/golden.bin")
