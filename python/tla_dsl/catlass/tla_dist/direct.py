# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Device PE queries and communication completion operations."""

from __future__ import annotations

from enum import IntEnum

from catlass import core_api as _core
from catlass._mlir import ir as ir
from catlass.base_dsl.op import dsl_user_op
from catlass.base_dsl.typing import Float32, Int32, as_numeric
from catlass.core_api import IndexLike
from catlass.execution_lowering import TlaLoweringError
from catlass.tla.typing import Tensor

from ._comm import (
    _as_integer_value,
    _create_dist_op,
    _pe_operand,
    _qp_operand,
    _require_scalar_or_simt_region,
    _require_scalar_region,
    _simt_qp_operand,
    _workspace_and_event,
)
from .params import RDMARemoteCopyParams, UDMARemoteCopyParams


class ComparisonType(IntEnum):
    """Comparison codes from ACLSHMEM's aclshmem_cmp_op_type_t."""

    CMP_EQ = 0
    CMP_NE = 1
    CMP_GT = 2
    CMP_GE = 3
    CMP_LT = 4
    CMP_LE = 5


CMP_EQ = ComparisonType.CMP_EQ
CMP_NE = ComparisonType.CMP_NE
CMP_GT = ComparisonType.CMP_GT
CMP_GE = ComparisonType.CMP_GE
CMP_LT = ComparisonType.CMP_LT
CMP_LE = ComparisonType.CMP_LE

__all__ = [  # noqa: PLE0604 - enum member names are strings.
    "ComparisonType",
    *ComparisonType.__members__,
    "my_pe",
    "n_pes",
    "team_my_pe",
    "team_n_pes",
    "quiet",
    "quiet_block",
    "quiet_warp",
    "signal_wait",
    "wait",
    "wait_op",
]


def _pe_query(mnemonic, *teams, loc):
    name = f"tla_dist.{mnemonic}"
    if _require_scalar_or_simt_region(name):
        name = f"tla_dist.simt_{mnemonic}"
    operands = [_as_integer_value(name, team, loc=loc) for team in teams]
    op = _create_dist_op(name, operands=operands, results=[ir.IntegerType.get_signless(32)], loc=loc)
    return Int32(op.results[0])


@dsl_user_op
def my_pe(*, loc=None) -> Int32:
    """Return the calling PE's WORLD rank."""
    return _pe_query("my_pe", loc=loc)


@dsl_user_op
def n_pes(*, loc=None) -> Int32:
    """Return the number of PEs in WORLD."""
    return _pe_query("n_pes", loc=loc)


@dsl_user_op
def team_my_pe(team: IndexLike, *, loc=None) -> Int32:
    """Return the calling PE's rank in team, or -1 for ACLSHMEM_TEAM_INVALID."""
    return _pe_query("team_my_pe", team, loc=loc)


@dsl_user_op
def team_n_pes(team: IndexLike, *, loc=None) -> Int32:
    """Return the number of PEs in team, or -1 for ACLSHMEM_TEAM_INVALID."""
    return _pe_query("team_n_pes", team, loc=loc)


@dsl_user_op
def quiet(
    pe: IndexLike,
    params: UDMARemoteCopyParams | RDMARemoteCopyParams,
    *,
    loc: ir.Location | None = None,
) -> None:
    """Wait for outstanding requests to pe on params.qp_idx.

    RDMA uses params.ub_workspace and params.event_id. UDMA quiet only needs
    the queue index, so the same parameters can be reused after submission.
    quiet does not submit deferred requests. Use Action.SUBMIT on the last nonempty tile first.
    """
    name = "tla_dist.quiet"
    _require_scalar_region(name)
    if not isinstance(params, (UDMARemoteCopyParams, RDMARemoteCopyParams)):
        raise TlaLoweringError(f"{name} requires UDMARemoteCopyParams or RDMARemoteCopyParams")
    operands = [_pe_operand(name, pe, loc), _qp_operand(name, params.qp_idx, loc)]
    rdma = isinstance(params, RDMARemoteCopyParams)
    attributes = {"transport": ir.StringAttr.get("rdma" if rdma else "udma")}
    if rdma:
        workspace, attributes["event_id"] = _workspace_and_event(name, params.ub_workspace, params.event_id)
        operands.append(workspace)
    _create_dist_op(name, operands=operands, attributes=attributes, loc=loc)


def _build_simt_quiet(scope, pe, params, loc):
    name = f"tla_dist.quiet_{scope}"
    _require_scalar_or_simt_region(name, simt_only=True)
    _create_dist_op(
        "tla_dist.simt_quiet",
        operands=[_pe_operand(name, pe, loc), _simt_qp_operand(name, params, loc)],
        attributes={"scope": ir.StringAttr.get(scope)},
        loc=loc,
    )


@dsl_user_op
def quiet_warp(pe: IndexLike, params: UDMARemoteCopyParams, *, loc: ir.Location | None = None) -> None:
    """Wait for all outstanding UDMA requests on each warp's (pe, params.qp_idx) queue.

    All threads in the SIMT vector function must participate. Within each warp,
    use the same PE and queue as the matching warp submissions. Lane 0 polls
    for completion and the warp proceeds in lockstep without a block barrier.
    """
    _build_simt_quiet("warp", pe, params, loc)


@dsl_user_op
def quiet_block(pe: IndexLike, params: UDMARemoteCopyParams, *, loc: ir.Location | None = None) -> None:
    """Wait for all outstanding UDMA requests on the block's (pe, params.qp_idx) queue.

    All threads in the SIMT vector function must participate using the same PE
    and queue as the matching block submissions. Thread 0 polls for completion,
    then all threads synchronize at a block barrier before returning.
    """
    _build_simt_quiet("block", pe, params, loc)


def _comparison_code(signal_op, loc):
    signal_op = _core._resolve_bound_value(signal_op)
    if not isinstance(signal_op, ComparisonType):
        raise TlaLoweringError(f"signal_op must be a ComparisonType member such as tla_dist.CMP_EQ, got {signal_op!r}")
    return _core._const_i32(signal_op.value, loc=loc)


def _build_signal_wait_operands(name, signal_var, signal_val, loc):
    """Return the GM view's first-element address and the comparison value as MLIR operands."""
    _require_scalar_region(name)
    _core._require_category(name, "signal_var", signal_var, "tensor", 0)
    ptr = _core._emit_tensor_ptr_with_coord(_core._as_value(signal_var), loc=loc)
    if ptr.memspace != _core.AddressSpace.gm:
        raise TlaLoweringError(f"{name} requires a GM tensor")
    dtype = ptr.dtype
    if name == "tla_dist.signal_wait" and dtype is not Int32:
        raise TlaLoweringError(f"{name} requires an Int32 signal word")
    if dtype is Float32:
        scalar = as_numeric(_core._resolve_bound_value(signal_val)).to(Float32, loc=loc).ir_value(loc=loc)
    elif ir.IntegerType.isinstance(ptr.pointee) and dtype.width in (8, 16, 32, 64):
        scalar = _as_integer_value(name, signal_val, dtype, loc=loc)
    else:
        raise TlaLoweringError(f"{name} requires an integer or Float32 word")
    return ptr.value, scalar


@dsl_user_op
def signal_wait(signal_var: Tensor, signal_op: ComparisonType, signal_val: IndexLike, *, loc=None) -> Int32:
    """Compare the first local Int32 element of signal_var with signal_val using signal_op and return the observed value."""
    name = "tla_dist.signal_wait"
    ptr, scalar = _build_signal_wait_operands(name, signal_var, signal_val, loc)
    op = _create_dist_op(name, operands=[ptr, _comparison_code(signal_op, loc), scalar], results=[scalar.type], loc=loc)
    return Int32(op.results[0])


@dsl_user_op
def wait_op(signal_var: Tensor, signal_op: ComparisonType, signal_val, *, loc=None) -> None:
    """Wait until the first element of signal_var satisfies the comparison with signal_val."""
    name = "tla_dist.wait_op"
    ptr, scalar = _build_signal_wait_operands(name, signal_var, signal_val, loc)
    _create_dist_op(name, operands=[ptr, _comparison_code(signal_op, loc), scalar], loc=loc)


@dsl_user_op
def wait(signal_var: Tensor, signal_val, *, loc=None) -> None:
    """Wait until the first local integer or Float32 element differs from signal_val."""
    name = "tla_dist.wait"
    ptr, scalar = _build_signal_wait_operands(name, signal_var, signal_val, loc)
    _create_dist_op(name, operands=[ptr, scalar], loc=loc)
