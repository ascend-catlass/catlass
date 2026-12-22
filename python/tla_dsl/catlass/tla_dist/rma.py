# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Asynchronous tile transfers between processing elements."""

from __future__ import annotations

from catlass import core_api as _core
from catlass import runtime as _runtime
from catlass._mlir import ir
from catlass.base_dsl.op import dsl_user_op
from catlass.base_dsl.typing import Int32, Numeric
from catlass.core_api import IndexLike
from catlass.execution_lowering import TlaLoweringError
from catlass.params import AtomicMode
from catlass.tla.typing import Tensor
from catlass.types import dtype_size_bytes

from ._rma_types import REMOTE_COPY_TYPES
from .params import MTERemoteCopyParams


def _pe_operand(pe: IndexLike, loc: ir.Location | None) -> ir.Value:
    pe = _core._resolve_bound_value(pe)
    if isinstance(pe, Numeric) and type(pe).is_integer and type(pe).width > 1:
        if not isinstance(pe.value, int):
            return pe.to(Int32).ir_value(loc=loc)
        pe = pe.value
    if isinstance(pe, int) and not isinstance(pe, bool):
        if not 0 <= pe < 1 << 31:
            raise TlaLoweringError("pe must be a non-negative int32")
        return _core._const_i32(pe, loc=loc)
    if isinstance(pe, ir.Value) and isinstance(pe.type, ir.IndexType):
        return ir.Operation.create(
            "arith.index_cast", operands=[pe], results=[ir.IntegerType.get_signless(32)], loc=loc
        ).results[0]
    raise TlaLoweringError("pe must be an integer rank")


def _mte_copy(name, dst, src, pe, params, loc):
    _core._require_frontend_state(name)
    if not _runtime._has_enclosing_region("vector") or _runtime._has_enclosing_region("vec.func"):
        raise TlaLoweringError(f"{name} requires the scalar body of tla.vector()")
    if not isinstance(params, MTERemoteCopyParams):
        raise TlaLoweringError(f"{name} requires MTERemoteCopyParams")
    _core._require_category(name, "dst", dst, "tensor", 0)
    _core._require_category(name, "src", src, "tensor", 1)
    dst_value, src_value = map(_core._as_value, (dst, src))
    target, source = map(_core._tla_tensor_type_for_mlir_value, (dst_value, src_value))
    route = source.addrspace.lower(), target.addrspace.lower()
    if name == "tla_dist.get_nbi":
        if route not in (("gm", "gm"), ("gm", "ub")):
            raise TlaLoweringError(f"{name} requires a remote GM source and a local GM or UB destination")
    elif route not in (("gm", "gm"), ("ub", "gm")):
        raise TlaLoweringError(f"{name} requires a local GM or UB source and a remote GM destination")

    dtype = str(source.element_type)
    if dtype != str(target.element_type):
        raise TlaLoweringError(f"{name} requires identical src/dst dtypes")
    # Unsigned descriptors use u32, while the shared MLIR type table uses ui32.
    mlir_dtype = "ui" + dtype[1:] if dtype.startswith("u") and dtype[1:].isdigit() else dtype
    if mlir_dtype not in REMOTE_COPY_TYPES:
        raise TlaLoweringError(f"{name} does not support element type {dtype}")
    for arg, desc in (("src", source), ("dst", target)):
        if desc.layout_tag.replace("_", "").lower() != "rowmajor":
            raise TlaLoweringError(f"{name} requires row-major tensors")
        # Lowering verifies dynamic strides against the materialized descriptor.
        strides = _core._flatten_tla_tuple(desc.stride)
        if strides[-1] not in (None, 1):
            raise TlaLoweringError(f"{name} requires {arg} column stride of 1")

    # The shared remote-copy operation has a queue index even for MTE.
    operands = [dst_value, src_value, _pe_operand(pe, loc), _core._const_i32(0, loc=loc)]
    attrs = {"transport": ir.StringAttr.get("mte")}
    workspace, event = params.ub_workspace, params.event_id
    if route == ("gm", "gm"):
        if workspace is None or event is None:
            raise TlaLoweringError(f"{name} requires both ub_workspace and event_id for GM-to-GM copies")
        _core._require_category(name, "ub_workspace", workspace, "tensor", 3)
        scratch = _core._as_value(workspace)
        desc = _core._tla_tensor_type_for_mlir_value(scratch)
        if desc.addrspace.lower() != "ub" or str(desc.element_type) != dtype:
            raise TlaLoweringError(f"{name} requires a UB workspace with the same dtype as src")
        if isinstance(event, Numeric) and type(event).is_integer:
            event = event.value
        if not isinstance(event, int) or isinstance(event, bool) or not 0 <= event < 8:
            raise TlaLoweringError(f"{name} requires a compile-time integer event_id in [0, 7]")
        operands.append(scratch)
        attrs["event_id"] = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), event)
    elif workspace is not None or event is not None:
        raise TlaLoweringError(f"{name} does not accept ub_workspace or event_id for direct UB transfers")

    if not isinstance(params.compact, bool):
        raise TlaLoweringError(f"{name} requires a bool compact option")
    if params.compact:
        if route != ("ub", "gm"):
            raise TlaLoweringError(f"{name} compact requires UB to GM")
        attrs["compact"] = ir.UnitAttr.get()
    elif route != ("gm", "gm"):
        # DataCopyPad expresses the UB gap in 32-byte blocks. A partial
        # block would silently move the next row to a different address.
        ub = source if route[0] == "ub" else target
        stride = _core._flatten_tla_tuple(ub.stride)[0]
        rows = [_core._flatten_tla_tuple(desc.origin_shape)[0] for desc in (source, target)]
        if (
            all(isinstance(n, int) and n > 1 for n in rows)
            and isinstance(stride, int)
            and stride * dtype_size_bytes(dtype) % 32
        ):
            raise TlaLoweringError(f"{name} requires a 32-byte aligned UB row stride")
    if params.atomic_mode == AtomicMode.ADD:
        if dtype != "f32" or route[1] != "gm" or params.compact:
            raise TlaLoweringError(f"{name} atomic ADD requires non-compact FP32 data and a GM destination")
        attrs["atomic_add"] = ir.UnitAttr.get()
    elif params.atomic_mode != AtomicMode.NONE:
        raise TlaLoweringError(f"{name} supports only AtomicMode.NONE and AtomicMode.ADD")

    from . import _pipeline

    context = ir.Context.current
    if not context.is_registered_operation(name):
        _pipeline.load_dist_dialect(context)
    ir.Operation.create(name, operands=operands, attributes=attrs, loc=loc)


@dsl_user_op
def get_nbi(
    dst: Tensor, src: Tensor, pe: IndexLike, params: MTERemoteCopyParams, *, loc: ir.Location | None = None
) -> None:
    """Read a row-major tile from symmetric GM on pe into local GM or UB.

    Synchronize MTE2 before consuming a UB result, or MTE3 before reusing
    the workspace of a GM-to-GM transfer.
    """
    _mte_copy("tla_dist.get_nbi", dst, src, pe, params, loc)


@dsl_user_op
def put_nbi(
    dst: Tensor, src: Tensor, pe: IndexLike, params: MTERemoteCopyParams, *, loc: ir.Location | None = None
) -> None:
    """Write a local GM or UB tile into symmetric GM on pe.

    Synchronize MTE3 before reusing the UB source or workspace. Coordinate
    with the remote PE separately before it reads the result.
    """
    _mte_copy("tla_dist.put_nbi", dst, src, pe, params, loc)
