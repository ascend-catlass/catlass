# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
# BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
# the software repository for the full text of the License.

import torch


def ascend950_conv3d_wgrad(grad_output, input, kernel_size, stride=(1, 1, 1),
                              padding=(0, 0, 0), dilation=(1, 1, 1), splitk=1, identity=False,
                              enable_high_prec=False):
    """Native contiguous Conv3D gradWeight, groups=1, FP16/BF16 output.

    Uses a fixed compiled tile. splitk is explicit; identity selects the 2D
    1x1 specialization and is rejected for incompatible geometry or for 3D.
    """
    return torch.ops.catlass.ascend950_conv3d_wgrad(
        grad_output, input, list(kernel_size), list(stride), list(padding),
        list(dilation), splitk, identity, enable_high_prec)
