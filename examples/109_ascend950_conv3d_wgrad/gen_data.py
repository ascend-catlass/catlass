# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Generate contiguous inputs and a CPU FP32 weight-gradient reference."""

import argparse
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    names = "batch cin di hi wi cout dout ho wo kd kh kw strideD strideH strideW dilationD dilationH dilationW padFront padTop padLeft".split()
    for name in names:
        parser.add_argument(name, type=int)
    parser.add_argument("dtype", choices=["float16", "half", "bfloat16"])
    args = parser.parse_args()
    if any(getattr(args, name) <= 0 for name in names[:-3]):
        parser.error("Dimensions, kernel, stride and dilation must be positive")
    if any(getattr(args, name) < 0 for name in names[-3:]):
        parser.error("Padding must be nonnegative")
    for length, output, kernel, stride, dilation, pad in zip(
        (args.di, args.hi, args.wi),
        (args.dout, args.ho, args.wo),
        (args.kd, args.kh, args.kw),
        (args.strideD, args.strideH, args.strideW),
        (args.dilationD, args.dilationH, args.dilationW),
        (args.padFront, args.padTop, args.padLeft),
    ):
        numerator = length + 2 * pad - dilation * (kernel - 1) - 1
        if numerator < 0 or numerator // stride + 1 != output:
            parser.error("Output dimensions must match convolution geometry")
    torch.manual_seed(0)
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    x = torch.empty((args.batch, args.cin, args.di, args.hi, args.wi), device="cpu").uniform_(-1, 1).to(dtype)
    dy = torch.empty((args.batch, args.cout, args.dout, args.ho, args.wo), device="cpu").uniform_(-1, 1).to(dtype)
    golden = torch.nn.grad.conv3d_weight(
        x.float(),
        (args.cout, args.cin, args.kd, args.kh, args.kw),
        dy.float(),
        stride=(args.strideD, args.strideH, args.strideW),
        padding=(args.padFront, args.padTop, args.padLeft),
        dilation=(args.dilationD, args.dilationH, args.dilationW),
    )
    directory = Path("data")
    directory.mkdir(exist_ok=True)
    for name, tensor in (("x", x), ("dy", dy), ("golden", golden)):
        # Preserve FP16/BF16 bytes; golden remains FP32.
        tensor.contiguous().view(torch.uint8).numpy().tofile(directory / f"{name}.bin")
    print("Generated data/: quantized inputs and CPU FP32 golden.")


if __name__ == "__main__":
    main()
