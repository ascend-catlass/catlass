# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
# BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
# the software repository for the full text of the License.

from collections.abc import Iterable

import torch
from torch import Tensor


def ascend950_conv3d(
    fmap: Tensor, weight: Tensor, bias: Tensor,
    stride: Iterable[int] = (1, 1, 1),
    padding: Iterable[int] = (0, 0, 0),
    dilation: Iterable[int] = (1, 1, 1),
) -> Tensor:
    """Example 106: contiguous NCDHW Conv3D with bias, groups=1.

    weight is (Cout, Cin, Kd, Kh, Kw). Input/output are fp16 or bf16.
    Bias is fp16 for fp16 input, fp32 for bf16 input. Spatial attributes
    are D/H/W triples; padding is symmetric. Uses the existing general-purpose fixed
    FlatM tile (AL1=128/1/1, BL1=1/1/32, L0=128/16/32, CORE_N=32).
    Shapes that cannot fit this tile are rejected before kernel launch.
    """
    return torch.ops.catlass.ascend950_conv3d(
        fmap, weight, bias, list(stride), list(padding), list(dilation)
    )
