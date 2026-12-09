# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Tla-specific public-op semantics used by the top-level API facade."""

from __future__ import annotations

from typing import Any, Callable


def lower_copy(
    *,
    dst: Any,
    src: Any,
    loc: Any,
    copy_fn: Callable[..., Any],
) -> None:
    """Lower the public ``tla.copy`` facade to the Tla copy op."""

    copy_fn(dst, src, loc=loc)


__all__ = ["lower_copy"]
