# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Resolve Ascend device id and stream handle for host launch.

Ascend launch takes an integer stream handle from PyACL. Resolution order:

1. ``torch.npu`` current device / ``npu_stream`` (when torch_npu is available)
2. ``CATLASS_DSL_NPU_DEVICE`` env (device only); stream must come from torch or
   an explicit ``stream=`` launch kwarg

Preferring the torch stream matters: example harnesses fill I/O tensors with
``torch.*`` on the torch stream. Launching on a separate ACL stream races with
async torch init/copy and can leave outputs at their sentinel values.

Fast path: when ``torch_npu`` is imported, the current stream/device are read
through ``torch_npu._C``'s raw bindings (``_npu_getCurrentRawStream`` /
``_npu_getDevice``) instead of ``torch.npu.current_stream(device).npu_stream``,
which constructs a Python ``Stream`` object (~7us per call vs ~0.25us).  The
raw binding answers for the *current* stream on every call, so a stream switch
(e.g. the engine's ``so_copy_stream``) is honored without any cached handle to
invalidate.  When the raw binding is unavailable, raises, or returns a zero
stream handle, resolution falls back to the ``torch.npu`` wrapper.
"""

from __future__ import annotations

import os
import sys
from typing import Any

from ...execution import TlaRuntimeUnavailableError

# Resolved lazily from torch_npu._C; cached per binding name once torch_npu is
# imported.  The cache stays empty until then so a later import still takes
# effect.  A binding that is absent or fails to import caches None and falls
# back to the torch.npu wrappers.
_RAW_GETTERS: dict[str, Any] = {}


def _raw_getter(name: str) -> Any:
    """Resolve one ``torch_npu._C`` binding once, only if torch_npu is loaded."""
    if name in _RAW_GETTERS:
        return _RAW_GETTERS[name]
    if "torch_npu" not in sys.modules:
        return None
    try:
        from torch_npu import _C

        getter = getattr(_C, name, None)
    except Exception:
        getter = None
    _RAW_GETTERS[name] = getter
    return getter


def current_device() -> int:
    """Return the device id for kernel load/launch."""
    getter = _raw_getter("_npu_getDevice")
    if getter is not None:
        try:
            return int(getter())
        except Exception:
            pass
    try:
        import torch

        return int(torch.npu.current_device())
    except Exception:
        pass
    return int(os.getenv("CATLASS_DSL_NPU_DEVICE", "0"))


def current_stream(device: int) -> int:
    """Return the RT stream handle for Ascend kernel launch."""
    getter = _raw_getter("_npu_getCurrentRawStream")
    if getter is not None:
        try:
            handle = int(getter(int(device)))
            if handle != 0:
                return handle
        except Exception:
            pass
    try:
        import torch

        return int(torch.npu.current_stream(device).npu_stream)
    except Exception:
        pass
    raise TlaRuntimeUnavailableError(
        "Failed to infer current NPU stream. Install torch_npu or pass `stream=<aclrtStream integer>`."
    )


def as_stream(stream: Any, *, device: int) -> int:
    """Normalize a user-supplied stream to an RT integer handle."""
    if stream is None:
        return current_stream(device)
    stream_device = getattr(stream, "device", None)
    if stream_device is not None:
        stream_device = getattr(stream_device, "index", stream_device)
        if stream_device is not None and int(stream_device) != int(device):
            raise TlaRuntimeUnavailableError(
                f"stream belongs to device {int(stream_device)}, but the loaded kernel belongs to device {int(device)}"
            )
    npu_stream = getattr(stream, "npu_stream", None)
    if npu_stream is not None:
        return int(npu_stream)
    return int(stream)


__all__ = ["as_stream", "current_device", "current_stream"]
