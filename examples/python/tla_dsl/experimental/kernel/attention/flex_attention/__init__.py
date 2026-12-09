# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Standalone attention with explicit modifiers and block sparsity."""

from .block_sparsity import BlockSparseTensorsTorch
from .compute_block_sparsity import compute_block_sparsity
from .interface import flash_attn_func
from .modifiers import simd

__all__ = [
    "BlockSparseTensorsTorch",
    "compute_block_sparsity",
    "flash_attn_func",
    "simd",
]
