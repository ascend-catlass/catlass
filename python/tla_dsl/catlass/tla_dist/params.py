# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Parameters for asynchronous remote copies."""

from dataclasses import dataclass

from catlass.params import AtomicMode
from catlass.tla.typing import Tensor


@dataclass
class MTERemoteCopyParams:
    """MTE tile options.

    GM-to-GM copies need a same-dtype UB workspace (each row padded to 32
    bytes) and an MTE2-to-MTE3 event ID in [0, 7]. Omit both for direct UB
    transfers. Align UB rows to 32 bytes unless using compact UB-to-GM writes.
    Atomic ADD requires FP32 and a GM destination and cannot be combined with compact.
    """

    atomic_mode: AtomicMode = AtomicMode.NONE
    compact: bool = False
    ub_workspace: Tensor | None = None
    event_id: int | None = None
