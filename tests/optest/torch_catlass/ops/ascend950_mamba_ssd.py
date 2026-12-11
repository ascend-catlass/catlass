# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
# BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See the License
# root for the full text of the License.

import torch


def ascend950_mamba_ssd(
    x, b, c, delta, prefix, d=None, z=None, initial=None, store_intermediate=False
):
    """Run example 108_ascend950_mamba_ssd with L128/D64/N128.

    Inputs must be contiguous NPU tensors on the same device.
    x/z: [B, EH, D, NC, L]; b/c: [B, G, N, NC, L].
    delta/prefix: [B, EH, NC, L]; prefix is FP32, other inputs are FP16/BF16.
    d: [EH, 1] or [EH, D]; initial: [B, EH, D, N]; EH must be divisible by G.
    Returns Y, final state and, when enabled, states after each chunk.
    """
    for name, tensor in (("d", d), ("z", z), ("initial", initial)):
        if tensor is not None and tensor.numel() == 0:
            raise ValueError(f"{name} must be nonempty when provided")
    empty = x.new_empty(0)
    return tuple(
        torch.ops.catlass.ascend950_mamba_ssd(
            x,
            b,
            c,
            delta,
            prefix,
            d if d is not None else empty,
            z if z is not None else empty,
            initial if initial is not None else empty,
            store_intermediate,
        )
    )
