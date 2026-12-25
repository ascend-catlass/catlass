# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared operand and attribute builders for device communication."""

from __future__ import annotations

from typing import Any

from catlass import core_api as _core
from catlass import runtime as _runtime
from catlass._mlir import ir as ir
from catlass.base_dsl.typing import Int32, Numeric
from catlass.execution_lowering import TlaLoweringError
from catlass.params import AtomicMode
from catlass.tla.typing import Tensor

from .params import Action, UDMARemoteCopyParams

# ACLSHMEM_MAX_QP_NUM in SHMEM's include/host/shmem_host_def.h.
_ACLSHMEM_MAX_QP_NUM = 56


def _create_dist_op(name: str, *, loc: ir.Location | None = None, **kwargs: Any) -> ir.Operation:
    context = loc.context if loc is not None else ir.Context.current
    if not context.is_registered_operation(name):
        from . import _pipeline

        _pipeline.load_dist_dialect(context)
    return ir.Operation.create(name, loc=loc, **kwargs)


def _as_integer_value(name: str, value: Any, dtype: type[Numeric] = Int32, *, loc: ir.Location | None) -> ir.Value:
    """Use the logical dtype for literal bounds and its signless carrier for the communication ABI."""
    resolved = _core._resolve_bound_value(value)
    source_unsigned = None
    if isinstance(resolved, Numeric):
        if not type(resolved).is_integer or type(resolved).width == 1:
            raise TlaLoweringError(f"{name} expects an integer operand, got {type(resolved).__name__}")
        # SIMT represents both signed and unsigned scalars with signless SSA values.
        source_unsigned = not type(resolved).signed
        resolved = resolved.value

    if isinstance(resolved, int) and not isinstance(resolved, bool):
        return _core._scalar_constant_for_element_type(
            name, resolved, dtype.mlir_type(), normalize_unsigned=True, loc=loc
        )
    if isinstance(resolved, ir.Value) and (
        isinstance(resolved.type, ir.IndexType)
        or (ir.IntegerType.isinstance(resolved.type) and resolved.type.width > 1)
    ):
        return _core._runtime_scalar_as_signless_integer(
            name, resolved, dtype.mlir_type(), source_unsigned=source_unsigned, loc=loc
        )
    raise TlaLoweringError(f"{name} expects an integer operand, got {type(value).__name__}")


def _require_scalar_region(name: str) -> None:
    _core._require_frontend_state(name)
    _runtime._require_enclosing_region(name, "vector")
    if _runtime._has_enclosing_region("vec.func"):
        raise TlaLoweringError(f"{name} requires the scalar body of tla.vector()")


def _require_scalar_or_simt_region(name: str, *, simt_only: bool = False) -> bool:
    """Require a scalar body of tla.vector() or a SIMT function within it. Return True for SIMT."""
    _core._require_frontend_state(name)
    _runtime._require_enclosing_region(name, "vector")
    simt = _runtime._in_simt_vec_func()
    if not simt and (_runtime._has_enclosing_region("vec.func") or simt_only):
        raise TlaLoweringError(f"{name} requires a SIMT vector function")
    return simt


def _pe_operand(name, pe, loc):
    value = _core._resolve_bound_value(pe)
    if isinstance(value, Numeric):
        if not type(value).is_integer or type(value).width == 1:
            raise TlaLoweringError("pe must be an integer rank")
        if isinstance(value.value, int):
            value = value.value
    if isinstance(value, bool):
        raise TlaLoweringError("pe must be an integer rank")
    if isinstance(value, int) and not 0 <= value < 1 << 31:
        raise TlaLoweringError("pe must be a non-negative int32")
    return _as_integer_value(name, value, loc=loc)


def _qp_operand(name, qp_idx, loc):
    qp = _core._resolve_bound_value(qp_idx)
    literal = qp.value if isinstance(qp, Numeric) else qp
    if isinstance(literal, int) and (isinstance(literal, bool) or not 0 <= literal < _ACLSHMEM_MAX_QP_NUM):
        raise TlaLoweringError(f"{name}: invalid QP index {literal}, expected 0 <= qp_idx < {_ACLSHMEM_MAX_QP_NUM}")
    return _as_integer_value(name, qp, loc=loc)


def _simt_qp_operand(name: str, params: UDMARemoteCopyParams, loc: ir.Location | None) -> ir.Value:
    if not isinstance(params, UDMARemoteCopyParams):
        raise TlaLoweringError(f"{name} requires UDMARemoteCopyParams")
    if (
        params.atomic_mode != AtomicMode.NONE
        or params.ub_workspace is not None
        or params.event_id is not None
        or params.action is not Action.IMMEDIATE
    ):
        raise TlaLoweringError(f"{name}: only qp_idx may be set for SIMT UDMA")
    return _qp_operand(name, params.qp_idx, loc)


def _workspace_and_event(name: str, workspace: Tensor | None, event_id: int | None, *, dtype: str | None = None):
    if workspace is None or event_id is None:
        raise TlaLoweringError(f"{name} requires both ub_workspace and event_id")
    _core._require_category(name, "ub_workspace", workspace, "tensor", 3)
    operand = _core._as_value(workspace)
    desc = _core._tla_tensor_type_for_mlir_value(operand)
    if desc.addrspace.lower() != "ub":
        raise TlaLoweringError(f"{name} requires a UB workspace")
    if dtype is not None and str(desc.element_type) != dtype:
        raise TlaLoweringError(f"{name} requires a UB workspace with the same dtype as src")
    event = _core._resolve_bound_value(event_id)
    if isinstance(event, Numeric) and type(event).is_integer:
        event = event.value
    if not isinstance(event, int) or isinstance(event, bool):
        raise TlaLoweringError(f"{name}: event_id must be a compile-time integer")
    if not 0 <= event < 8:
        raise TlaLoweringError(f"{name}: event_id must be in range 0..7")
    return operand, ir.IntegerAttr.get(ir.IntegerType.get_signless(32), event)
