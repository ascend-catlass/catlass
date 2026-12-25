# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Transport-specific parameters for remote copies."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from catlass import runtime as _runtime
from catlass import tla
from catlass._mlir import ir
from catlass.base_dsl.op import dsl_user_op
from catlass.core_api import IndexLike
from catlass.execution_lowering import TlaLoweringError
from catlass.tla.typing import Tensor


class RemoteCopyParams:
    """Base type for the transport-specific get_nbi and put_nbi parameters."""


@dataclass
class MTERemoteCopyParams(RemoteCopyParams):
    """MTE tile options.

    GM-to-GM copies need a same-dtype UB workspace (each row padded to 32
    bytes) and an MTE2-to-MTE3 event ID in [0, 7]. Omit both for direct UB
    transfers. Align UB rows to 32 bytes unless using compact UB-to-GM writes.
    Atomic ADD requires FP32 and a GM destination and cannot be combined with compact.
    """

    atomic_mode: tla.params.AtomicMode = tla.params.AtomicMode.NONE
    compact: bool = False
    ub_workspace: Tensor | None = None
    event_id: int | None = None


class Action(Enum):
    """Compile-time submission policy for scalar UDMA GET and PUT."""

    IMMEDIATE = 0
    DEFER = 1
    SUBMIT = 2


# Device control flow accepts dataclass constructors. Keep the handle opaque
# so tracing does not treat its owner or SSA value as loop-carried fields.
@dataclass(init=False, eq=False, repr=False)
class SubmitState:
    """Create a kernel-local UDMA batch state in the scalar body of tla.vector()."""

    __slots__ = ("_owner", "_value")

    @dsl_user_op
    def __init__(self, *, loc: ir.Location | None = None):
        from ._comm import _create_dist_op, _require_scalar_region

        name = "tla_dist.submit_state"
        _require_scalar_region(name)
        self._owner = _runtime._current_frontend_state()
        self._value = _create_dist_op(name, results=[ir.IntegerType.get_signless(64)], loc=loc).results[0]

    def _operand(self) -> ir.Value:
        if self._owner is not _runtime._current_frontend_state():
            raise TlaLoweringError("submit_state must be created in this kernel")
        return self._value


@dataclass
class UDMARemoteCopyParams(RemoteCopyParams):
    """Scalar copies use a UB workspace and MTE3 event. SIMT groups use only qp_idx.

    Action.IMMEDIATE submits each request separately. To batch requests, create
    separate parameters for Action.DEFER and Action.SUBMIT with the same
    SubmitState(), direction, PE, qp_idx, workspace and event_id. Use SUBMIT on
    the last nonempty tile to include it and reset the state. Empty tiles have
    no effect. Call quiet after submission to wait for completion.

    Use a 32-byte aligned, contiguous UB workspace. The caller must reserve
    64 bytes per request for the entire batch, including the final submit.
    Count 256 MiB chunks per contiguous tile or per row for strided tiles.
    Keep the batch below the SQ depth.
    Concurrent batches need separate queues, states, events and UB regions.
    """

    atomic_mode: tla.params.AtomicMode = tla.params.AtomicMode.NONE
    qp_idx: IndexLike = 0
    ub_workspace: Tensor | None = None
    event_id: int | None = None
    action: Action = field(default=Action.IMMEDIATE, kw_only=True)
    submit_state: SubmitState | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if type(self.action) is not Action:
            raise TypeError("action must be a params.Action member")
        if self.action is Action.IMMEDIATE:
            if self.submit_state is not None:
                raise ValueError("IMMEDIATE requires submit_state=None")
        elif type(self.submit_state) is not SubmitState:
            raise TypeError("DEFER and SUBMIT require a SubmitState")

    def __setattr__(self, name, value):
        # Assigning in a device branch would change the parameters for both traced paths.
        if name in ("action", "submit_state") and name in self.__dict__:
            raise AttributeError(f"{name} is fixed at construction; use separate UDMA parameters")
        super().__setattr__(name, value)


@dataclass
class RDMARemoteCopyParams(RemoteCopyParams):
    """Use the same queue, UB workspace and event for submission and quiet."""

    atomic_mode: tla.params.AtomicMode = tla.params.AtomicMode.NONE
    qp_idx: IndexLike = 0
    ub_workspace: Tensor | None = None
    event_id: int | None = None


__all__ = [
    "Action",
    "MTERemoteCopyParams",
    "RDMARemoteCopyParams",
    "RemoteCopyParams",
    "SubmitState",
    "UDMARemoteCopyParams",
]
