# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from __future__ import annotations
from typing import Literal

from dataclasses import dataclass
import catlass.tla as tla
from catlass.types import dtype_size_bits


@dataclass(frozen=True)
class TilingParams:
    l1_tm: tla.Constexpr[int] = 256
    l1_tn: tla.Constexpr[int] = 256
    l1_tk: tla.Constexpr[int] = 128
    l0_tm: tla.Constexpr[int] = 256
    l0_tn: tla.Constexpr[int] = 256
    l0_tk: tla.Constexpr[int] = 32
    dtype: Literal["f16", "bf16", "f32", "i8", "hif8", "f8e4m3fn", "f8e5m2", "f4e2m1", "f4e1m2"] = "f16"

    def __post_init__(self):
        _ALIGN_BITS = 32 * 8  # Aligned to 32B
        _dtype_bits = dtype_size_bits(self.dtype)
        if _dtype_bits == 0:
            raise TypeError("Invalid data type provided.")

        if not all(
            (
                self.l1_tk * _dtype_bits % _ALIGN_BITS == 0,
                self.l0_tk * _dtype_bits % _ALIGN_BITS == 0,
            )
        ):
            raise ValueError("The L1/L0 TileShape is not aligned.")


@dataclass(frozen=True)
class SwizzleParams:
    SWIZZLE_DIRECTION: tla.Constexpr[int] = 0
    SWIZZLE_OFFSET: tla.Constexpr[int] = 3
