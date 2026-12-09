# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Runtime type helpers and Ascend launch loader."""

from __future__ import annotations

from typing import Any

from .dlpack_types import (
    ASCEND_DEVICE_TYPES,
    DLDataType,
    DLDataTypeCode,
    DLDevice,
    DLDeviceType,
    DLManagedTensor,
    DLTensor,
)

__all__ = [
    "ASCEND_DEVICE_TYPES",
    "DLDataType",
    "DLDataTypeCode",
    "DLDevice",
    "DLDeviceType",
    "DLManagedTensor",
    "DLTensor",
    "launch_kernel",
    "load_binary",
]


def __getattr__(name: str) -> Any:
    if name in {"launch_kernel", "load_binary"}:
        from . import ascend as ascend_mod

        return getattr(ascend_mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
