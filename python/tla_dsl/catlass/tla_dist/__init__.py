# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Optional SHMEM communication operations for CATLASS Python kernels."""

from importlib.util import find_spec as _find_spec

if _find_spec(f"{__name__}._pipeline") is None:
    raise ImportError(
        "Distributed support is disabled in this CATLASS build. Run 'bash build.sh --enable-dist' in python/tla_dsl."
    )

from . import direct, params, rma
from ._bc_compile import autobuild_on_import as _autobuild_on_import
from .direct import (
    CMP_EQ,
    CMP_GE,
    CMP_GT,
    CMP_LE,
    CMP_LT,
    CMP_NE,
    ComparisonType,
    my_pe,
    n_pes,
    quiet,
    quiet_block,
    quiet_warp,
    signal_wait,
    team_my_pe,
    team_n_pes,
    wait,
    wait_op,
)
from .rma import (
    g,
    get_block,
    get_nbi,
    get_nbi_block,
    get_nbi_warp,
    get_warp,
    p,
    put_block,
    put_nbi,
    put_nbi_block,
    put_nbi_warp,
    put_warp,
)

__all__ = [
    "CMP_EQ",
    "CMP_GE",
    "CMP_GT",
    "CMP_LE",
    "CMP_LT",
    "CMP_NE",
    "ComparisonType",
    "direct",
    "g",
    "get_block",
    "get_nbi",
    "get_nbi_block",
    "get_nbi_warp",
    "get_warp",
    "my_pe",
    "n_pes",
    "p",
    "params",
    "put_block",
    "put_nbi",
    "put_nbi_block",
    "put_nbi_warp",
    "put_warp",
    "quiet",
    "quiet_block",
    "quiet_warp",
    "rma",
    "signal_wait",
    "team_my_pe",
    "team_n_pes",
    "wait",
    "wait_op",
]

_autobuild_on_import()
del _autobuild_on_import
