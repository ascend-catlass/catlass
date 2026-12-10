# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""生成连续 NCDHW 输入和 CPU FP32 卷积参考结果。"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    names = "n cin di hi wi cout kd kh kw sd sh sw dd dh dw pd ph pw".split()
    for name in names:
        parser.add_argument(name, type=int)
    parser.add_argument("dtype", choices=["float16", "bfloat16"])
    args = parser.parse_args()
    if any(getattr(args, name) <= 0 for name in names[:15]):
        parser.error("输入尺寸、卷积核、stride 和 dilation 必须为正数")
    if any(getattr(args, name) < 0 for name in names[15:]):
        parser.error("padding 必须为非负数")
    for length, kernel, dilation, pad in zip(
        (args.di, args.hi, args.wi),
        (args.kd, args.kh, args.kw),
        (args.dd, args.dh, args.dw),
        (args.pd, args.ph, args.pw),
    ):
        if length + 2 * pad < dilation * (kernel - 1) + 1:
            parser.error("有效卷积窗口超过填充后的输入尺寸")

    torch.manual_seed(0)
    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    fmap = torch.empty((args.n, args.cin, args.di, args.hi, args.wi), device="cpu").uniform_(-1, 1).to(dtype)
    weight = torch.empty((args.cout, args.cin, args.kd, args.kh, args.kw), device="cpu").uniform_(-1, 1).to(dtype)
    bias_dtype = torch.float16 if dtype == torch.float16 else torch.float32
    bias = torch.empty(args.cout, device="cpu").uniform_(-1, 1).to(bias_dtype)
    golden = F.conv3d(
        fmap.float(),
        weight.float(),
        bias.float(),
        stride=(args.sd, args.sh, args.sw),
        padding=(args.pd, args.ph, args.pw),
        dilation=(args.dd, args.dh, args.dw),
    )
    directory = Path("data")
    directory.mkdir(exist_ok=True)
    for name, tensor in (("fmap", fmap), ("weight", weight), ("bias", bias), ("golden", golden)):
        # 按原始字节保存，保留 BF16 位表示，不经过数值类型转换。
        tensor.contiguous().view(torch.uint8).numpy().tofile(directory / f"{name}.bin")
    print("数据已生成到 data/，golden 使用 CPU FP32 计算。")


if __name__ == "__main__":
    main()
