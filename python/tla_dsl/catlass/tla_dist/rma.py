# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""One-sided remote memory access operations."""

from __future__ import annotations

from catlass import core_api as _core
from catlass import runtime as _runtime
from catlass._mlir import ir as ir
from catlass.base_dsl.op import dsl_user_op
from catlass.base_dsl.typing import Numeric, as_numeric
from catlass.core_api import IndexLike
from catlass.execution_lowering import TlaLoweringError
from catlass.params import AtomicMode
from catlass.tla.typing import Tensor
from catlass.types import dtype_size_bytes

from ._comm import (
    _as_integer_value,
    _create_dist_op,
    _pe_operand,
    _qp_operand,
    _require_scalar_or_simt_region,
    _simt_qp_operand,
    _workspace_and_event,
)
from ._rma_types import REMOTE_COPY_TYPES
from .params import (
    Action,
    MTERemoteCopyParams,
    RDMARemoteCopyParams,
    RemoteCopyParams,
    UDMARemoteCopyParams,
)

__all__ = [
    "g",
    "get_block",
    "get_nbi",
    "get_nbi_block",
    "get_nbi_warp",
    "get_warp",
    "p",
    "put_block",
    "put_nbi",
    "put_nbi_block",
    "put_nbi_warp",
    "put_warp",
]


def _validate_contiguous_tensor(name, arg):
    _core._require_category(name, "view", arg, "tensor", 0)
    value = _core._as_value(arg)
    desc = _core._tla_tensor_type_for_mlir_value(value)
    shape = tuple(_core._flatten_tla_tuple(desc.origin_shape))
    stride = tuple(_core._flatten_tla_tuple(desc.stride))
    if len(shape) != len(stride) or not 1 <= len(shape) <= 2:
        raise TlaLoweringError(f"{name} requires a contiguous rank-1 or rank-2 view")
    if any(not isinstance(e, int) or e < 0 for e in shape):
        raise TlaLoweringError(f"{name} requires known logical extents")
    # A compact column-major view is also one contiguous range in memory.
    layout = desc.layout_tag.replace("_", "").lower()
    if layout not in ("rowmajor", "columnmajor", "vectorlayout"):
        raise TlaLoweringError(f"{name} requires a linear tensor layout")
    axes = tuple(zip(shape, stride, strict=True))
    count = 1
    for extent, step in axes if layout == "columnmajor" else reversed(axes):
        if extent > 1 and step != count:
            raise TlaLoweringError(f"{name} requires a provably contiguous view with known logical extents")
        count *= extent
    dtype = Numeric.from_dtype_token(desc.element_type)
    if dtype.dtype not in ("f16", "bf16", "f32") and not (dtype.is_integer and dtype.width in (8, 16, 32, 64)):
        raise TlaLoweringError(f"{name} does not support dtype {desc.element_type}")
    return value, dtype, desc.addrspace.lower(), count


def _validate_scalar_gm_tensor(name, tensor):
    value, dtype, space, count = _validate_contiguous_tensor(name, tensor)
    if count != 1 or space != "gm":
        raise TlaLoweringError(f"{name} requires a single-element symmetric GM view")
    return value, dtype


@dsl_user_op
def p(
    dst: Tensor,
    src: Numeric | float,
    pe: IndexLike,
    *,
    loc: ir.Location | None = None,
) -> None:
    """Write one scalar to dst on the target PE."""
    simt = _require_scalar_or_simt_region("tla_dist.p")
    name = "tla_dist.simt_p" if simt else "tla_dist.p"
    target, dtype = _validate_scalar_gm_tensor(name, dst)
    scalar = as_numeric(_core._resolve_bound_value(src))
    if dtype.is_integer:
        if type(scalar).is_float:
            scalar = scalar.to(dtype, loc=loc)
        value = _as_integer_value(name, scalar, dtype, loc=loc)
    else:
        value = scalar.to(dtype, loc=loc).ir_value(loc=loc)
    _create_dist_op(name, operands=[target, value, _pe_operand(name, pe, loc)], loc=loc)


@dsl_user_op
def g(src: Tensor, pe: IndexLike, *, loc: ir.Location | None = None) -> Numeric:
    """Read one scalar from src on the target PE."""
    simt = _require_scalar_or_simt_region("tla_dist.g")
    name = "tla_dist.simt_g" if simt else "tla_dist.g"
    source, dtype = _validate_scalar_gm_tensor(name, src)
    ty = ir.IntegerType.get_signless(dtype.width) if dtype.is_integer else dtype.mlir_type(source.type.context)
    op = _create_dist_op(name, operands=[source, _pe_operand(name, pe, loc)], results=[ty], loc=loc)
    result = op.results[0]
    # Scalar UInt expects an unsigned MLIR value, while SIMT keeps signless integers.
    if not simt and dtype.is_integer and not dtype.signed:
        result = _core._as_unsigned_view(result, dtype.width, loc=loc)
    return dtype(result)


def _build_simt_copy(direction, scope, nbi, dst, src, pe, params, loc):
    name = "tla_dist." + direction + ("_nbi" if nbi else "") + ("_" + scope if scope != "thread" else "")
    _require_scalar_or_simt_region(name, simt_only=True)
    target, dst_dtype, dst_space, dst_count = _validate_contiguous_tensor(name, dst)
    source, src_dtype, src_space, src_count = _validate_contiguous_tensor(name, src)
    remote, local = (dst_space, src_space) if direction == "put" else (src_space, dst_space)
    if remote != "gm" or local not in ("gm", "ub"):
        raise TlaLoweringError(f"{name} requires a remote GM view and supported local memory")
    if src_dtype != dst_dtype:
        raise TlaLoweringError(f"{name} requires identical src/dst dtypes")
    count = min(dst_count, src_count)
    if count > 0xFFFFFFFF:
        raise TlaLoweringError(f"{name}: element count exceeds uint32")
    operands = [
        target,
        source,
        _core._const_i32(count, loc=loc),
        _pe_operand(name, pe, loc),
    ]
    if nbi and scope != "thread":
        if not isinstance(params, (MTERemoteCopyParams, UDMARemoteCopyParams)):
            raise TlaLoweringError(f"{name} requires MTERemoteCopyParams or UDMARemoteCopyParams")
        if isinstance(params, MTERemoteCopyParams) and (
            params.atomic_mode != AtomicMode.NONE
            or params.compact
            or params.ub_workspace is not None
            or params.event_id is not None
        ):
            raise TlaLoweringError(f"{name}: SIMT MTE supports only default MTERemoteCopyParams fields")
    if isinstance(params, UDMARemoteCopyParams):
        if local != "gm":
            raise TlaLoweringError(f"{name}: UDMA requires grouped GM-to-GM NBI")
        # The IR carries elements. UDMA limits and its runtime ABI use bytes.
        byte_count = count * src_dtype.width // 8
        if not 2 <= byte_count <= 256 * 1024 * 1024:
            raise TlaLoweringError(f"{name}: UDMA requests must transfer 2 bytes to 256 MiB")
        operands.append(_simt_qp_operand(name, params, loc))
    mnemonic = "simt_" + direction + ("_nbi" if nbi else "")
    attrs = {"scope": ir.StringAttr.get(scope)}
    _create_dist_op(f"tla_dist.{mnemonic}", operands=operands, attributes=attrs, loc=loc)


@dsl_user_op
def put_warp(dst: Tensor, src: Tensor, pe: IndexLike, *, loc: ir.Location | None = None) -> None:
    """Put a contiguous view in warp scope."""
    _build_simt_copy("put", "warp", False, dst, src, pe, None, loc)


@dsl_user_op
def put_nbi_warp(
    dst: Tensor,
    src: Tensor,
    pe: IndexLike,
    params: MTERemoteCopyParams | UDMARemoteCopyParams,
    *,
    loc: ir.Location | None = None,
) -> None:
    """Submit a warp put. Complete UDMA requests with quiet_warp on the same queue."""
    _build_simt_copy("put", "warp", True, dst, src, pe, params, loc)


@dsl_user_op
def put_block(dst: Tensor, src: Tensor, pe: IndexLike, *, loc: ir.Location | None = None) -> None:
    """Put a contiguous view in block scope."""
    _build_simt_copy("put", "block", False, dst, src, pe, None, loc)


@dsl_user_op
def put_nbi_block(
    dst: Tensor,
    src: Tensor,
    pe: IndexLike,
    params: MTERemoteCopyParams | UDMARemoteCopyParams,
    *,
    loc: ir.Location | None = None,
) -> None:
    """Submit a block put. Complete UDMA requests with quiet_block on the same queue."""
    _build_simt_copy("put", "block", True, dst, src, pe, params, loc)


@dsl_user_op
def get_warp(dst: Tensor, src: Tensor, pe: IndexLike, *, loc: ir.Location | None = None) -> None:
    """Get a contiguous view in warp scope."""
    _build_simt_copy("get", "warp", False, dst, src, pe, None, loc)


@dsl_user_op
def get_nbi_warp(
    dst: Tensor,
    src: Tensor,
    pe: IndexLike,
    params: MTERemoteCopyParams | UDMARemoteCopyParams,
    *,
    loc: ir.Location | None = None,
) -> None:
    """Submit a warp get. Complete UDMA requests with quiet_warp on the same queue."""
    _build_simt_copy("get", "warp", True, dst, src, pe, params, loc)


@dsl_user_op
def get_block(dst: Tensor, src: Tensor, pe: IndexLike, *, loc: ir.Location | None = None) -> None:
    """Get a contiguous view in block scope."""
    _build_simt_copy("get", "block", False, dst, src, pe, None, loc)


@dsl_user_op
def get_nbi_block(
    dst: Tensor,
    src: Tensor,
    pe: IndexLike,
    params: MTERemoteCopyParams | UDMARemoteCopyParams,
    *,
    loc: ir.Location | None = None,
) -> None:
    """Submit a block get. Complete UDMA requests with quiet_block on the same queue."""
    _build_simt_copy("get", "block", True, dst, src, pe, params, loc)


def _build_nbi(direction, dst, src, pe, params, loc):
    name = f"tla_dist.{direction}_nbi"
    _core._require_frontend_state(name)
    if _runtime._in_simt_vec_func():
        if params is not None:
            raise TlaLoweringError(f"SIMT {direction}_nbi requires params to be omitted or None")
        return _build_simt_copy(direction, "thread", True, dst, src, pe, None, loc)
    if not _runtime._has_enclosing_region("vector") or _runtime._has_enclosing_region("vec.func"):
        raise TlaLoweringError(f"{name} requires the scalar body of tla.vector()")
    if isinstance(params, MTERemoteCopyParams):
        transport = "mte"
        qp = _core._const_i32(0, loc=loc)
        compact = params.compact
        if not isinstance(compact, bool):
            raise TlaLoweringError(f"{name} requires a bool compact option")
        if compact and params.atomic_mode != AtomicMode.NONE:
            raise TlaLoweringError(f"{name}: compact copy does not support atomic ADD")
    elif isinstance(params, (UDMARemoteCopyParams, RDMARemoteCopyParams)):
        transport = "udma" if isinstance(params, UDMARemoteCopyParams) else "rdma"
        qp = _qp_operand(name, params.qp_idx, loc)
        compact = False
        if params.atomic_mode != AtomicMode.NONE:
            raise TlaLoweringError(f"{name}: atomic ADD is only supported for MTE")
    else:
        raise TlaLoweringError(f"{name} requires MTERemoteCopyParams, UDMARemoteCopyParams or RDMARemoteCopyParams")
    _core._require_category(name, "dst", dst, "tensor", 0)
    _core._require_category(name, "src", src, "tensor", 1)
    dst_value, src_value = map(_core._as_value, (dst, src))
    target, source = map(_core._tla_tensor_type_for_mlir_value, (dst_value, src_value))
    route = source.addrspace.lower(), target.addrspace.lower()
    if transport != "mte" and route != ("gm", "gm"):
        raise TlaLoweringError(f"{name} requires GM to GM copies for {transport}")
    if direction == "get":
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

    operands = [dst_value, src_value, _pe_operand(name, pe, loc), qp]
    attrs = {"transport": ir.StringAttr.get(transport)}
    if route == ("gm", "gm"):
        workspace, attrs["event_id"] = _workspace_and_event(
            name,
            params.ub_workspace,
            params.event_id,
            dtype=dtype if transport == "mte" else None,
        )
        operands.append(workspace)
    elif params.ub_workspace is not None or params.event_id is not None:
        raise TlaLoweringError(f"{name} does not accept ub_workspace or event_id for direct UB transfers")

    if isinstance(params, UDMARemoteCopyParams) and params.action is not Action.IMMEDIATE:
        attrs["action"] = ir.StringAttr.get(params.action.name.lower())
        operands.append(params.submit_state._operand())

    if compact:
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
        if dtype != "f32" or route[1] != "gm" or compact:
            raise TlaLoweringError(f"{name} atomic ADD requires non-compact FP32 data and a GM destination")
        attrs["atomic_add"] = ir.UnitAttr.get()
    elif params.atomic_mode != AtomicMode.NONE:
        raise TlaLoweringError(f"{name} supports only AtomicMode.NONE and AtomicMode.ADD")

    _create_dist_op(name, operands=operands, attributes=attrs, loc=loc)


@dsl_user_op
def get_nbi(
    dst: Tensor, src: Tensor, pe: IndexLike, params: RemoteCopyParams | None = None, *, loc: ir.Location | None = None
) -> None:
    """Read a row-major tile from symmetric GM on pe into local GM or UB.

    Omit params in SIMT thread scope. For UDMA and RDMA, call quiet on the same queue.
    For MTE, synchronize MTE2 before consuming a UB result, or MTE3 before reusing
    the workspace of a GM-to-GM transfer.
    """
    _build_nbi("get", dst, src, pe, params, loc)


@dsl_user_op
def put_nbi(
    dst: Tensor, src: Tensor, pe: IndexLike, params: RemoteCopyParams | None = None, *, loc: ir.Location | None = None
) -> None:
    """Write a local GM or UB tile into symmetric GM on pe.

    Omit params in SIMT thread scope. For UDMA and RDMA, call quiet on the same queue.
    For MTE, synchronize MTE3 before reusing the UB source or workspace. Coordinate
    with the remote PE separately before it reads the result.
    """
    _build_nbi("put", dst, src, pe, params, loc)
