# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Typing protocols, ``Numeric`` value model, and ``Pointer`` ABC."""

from __future__ import annotations

import ctypes
import math
import operator
import struct
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import partial
from typing import (
    Any,
    Callable,
    ClassVar,
    Generic,
    Protocol,
    TypeVar,
    cast as typing_cast,
    get_origin,
    runtime_checkable,
)

import numpy as np
from catlass._mlir import ir as mlir_ir  # type: ignore[assignment]

from ..address_space import AddressSpace
from .op import (
    dsl_user_op,
    _bind_frontend_category,
    _bind_frontend_value,
    _current_frontend_state,
)

_T = TypeVar("_T")

_TOKEN_TO_NUMERIC: dict[str, type["Numeric"]] = {}


def _scalar_mlir_type(dtype: type["Numeric"]) -> mlir_ir.Type:
    """SIMT computes on signless integers; Numeric retains their signedness.

    Keep ``dtype.mlir_type()`` unchanged for tensor storage and SIMD typing.
    """
    from ..runtime import _in_simt_vec_func

    if dtype.is_integer and _in_simt_vec_func():
        return mlir_ir.IntegerType.get_signless(dtype.width)
    return dtype.mlir_type()


def _binary_op(
    op: Callable[..., Any],
    *,
    flip: bool = False,
) -> Callable[..., Any]:
    """Binary op wrapper on Numeric (emits ``arith.*``)."""

    _COMPARE_OPS = (
        operator.eq,
        operator.ne,
        operator.lt,
        operator.le,
        operator.gt,
        operator.ge,
    )

    def wrapper(
        lhs: "Numeric",
        rhs: Any,
        *,
        loc: mlir_ir.Location | None = None,
    ) -> Any:
        from catlass._mlir.dialects import arith

        if not isinstance(rhs, Numeric):
            if not isinstance(rhs, (int, float, bool, mlir_ir.Value)):
                return NotImplemented
            rhs = as_numeric(rhs)

        in_frontend = _current_frontend_state() is not None
        host_fold = (
            not in_frontend and isinstance(lhs.value, (int, float, bool)) and isinstance(rhs.value, (int, float, bool))
        )

        # No silent promotion: both operands must already share a concrete type.
        if type(lhs) is not type(rhs):
            raise TypeError(
                f"Numeric operands must have the same type, got "
                f"{type(lhs).__name__} and {type(rhs).__name__}; "
                f"cast explicitly with .to(...) before the operation"
            )

        # ``/`` is float-only; integers must use ``//`` (no truncate / promote).
        if op is operator.truediv and type(lhs).is_integer:
            raise TypeError(
                "Numeric '/' is only supported for float types; use '//' for integer division, or cast to Float32 first"
            )

        # ``**`` is float-only; Ascend/TLA backend does not lower ``math.ipowi``.
        if op is operator.pow and type(lhs).is_integer:
            raise TypeError(
                "Numeric '**' is only supported for float types; "
                "cast to Float32 first (integer pow is not supported by the backend)"
            )

        res_type: type[Numeric] = Bool if op in _COMPARE_OPS else type(lhs)

        if host_fold:
            a, b = lhs.value, rhs.value
            if flip:
                a, b = b, a
            return res_type(op(a, b))

        if not in_frontend:
            raise RuntimeError("Numeric arithmetic on SSA values requires TLA frontend lowering context")

        lhs_ir = lhs.ir_value(loc=loc)
        rhs_ir = rhs.ir_value(loc=loc)
        if flip:
            lhs_ir, rhs_ir = rhs_ir, lhs_ir

        # arith uses signless integers. Keep the original bit width for UInt values.
        has_unsigned_operands = (
            mlir_ir.IntegerType.isinstance(lhs_ir.type) and mlir_ir.IntegerType(lhs_ir.type).is_unsigned
        )
        if has_unsigned_operands:
            from ..core_api import _as_signless_int_ssa

            width = type(lhs).width
            lhs_ir = _as_signless_int_ssa(lhs_ir, width, what="left operand", loc=loc)
            rhs_ir = _as_signless_int_ssa(rhs_ir, width, what="right operand", loc=loc)

        if op in _COMPARE_OPS:
            # Inside a SIMT region a comparison is a TLA op like the arithmetic
            # ones; tla-vector-region-simt lowers it back to the arith op below.
            _SIMT_CMP_MODES = {
                operator.eq: "eq",
                operator.ne: "ne",
                operator.lt: "lt",
                operator.le: "le",
                operator.gt: "gt",
                operator.ge: "ge",
            }
            from ..runtime import _in_simt_vec_func

            if _in_simt_vec_func():
                attributes = {
                    "mode": mlir_ir.StringAttr.get(_SIMT_CMP_MODES[op]),
                }
                if not type(lhs).is_float and not type(lhs).signed:
                    attributes["isUnsigned"] = mlir_ir.UnitAttr.get()
                result = mlir_ir.Operation.create(
                    "tla.simt_cmp",
                    operands=[lhs_ir, rhs_ir],
                    results=[mlir_ir.IntegerType.get_signless(1)],
                    attributes=attributes,
                    loc=loc,
                ).results[0]
                return Bool(result)

            fpred, ipred = {
                operator.eq: ("OEQ", "eq"),
                operator.ne: ("ONE", "ne"),
                operator.lt: ("OLT", "slt"),
                operator.le: ("OLE", "sle"),
                operator.gt: ("OGT", "sgt"),
                operator.ge: ("OGE", "sge"),
            }[op]
            if type(lhs).is_float:
                result = arith.CmpFOp(getattr(arith.CmpFPredicate, fpred), lhs_ir, rhs_ir, loc=loc).result
            else:
                if op in (operator.lt, operator.le, operator.gt, operator.ge) and not type(lhs).signed:
                    ipred = {"slt": "ult", "sle": "ule", "sgt": "ugt", "sge": "uge"}[ipred]
                result = arith.CmpIOp(getattr(arith.CmpIPredicate, ipred), lhs_ir, rhs_ir, loc=loc).result
            return Bool(result)

        unsigned = not res_type.signed
        # Inside a SIMT region the scalar arithmetic operators are TLA ops in
        # their own right, so the per-thread body stays recognisable as TLA IR;
        # tla-vector-region-simt lowers them back to the arith ops below. This
        # generalises the base's add-only routing to the whole set.
        _SIMT_OPS = {
            operator.add: "tla.simt_add",
            operator.sub: "tla.simt_sub",
            operator.mul: "tla.simt_mul",
            operator.truediv: "tla.simt_div",
            operator.floordiv: "tla.simt_div",
            operator.pow: "tla.simt_pow",
        }
        if op in _SIMT_OPS:
            from ..runtime import _in_simt_vec_func

            # tla.simt_div lowers integers to arith.divsi, so an unsigned '//'
            # keeps the general path and its arith.divui.
            simt_eligible = not (op is operator.floordiv and not res_type.is_float and unsigned)
            if _in_simt_vec_func() and simt_eligible:
                if op is operator.truediv and not res_type.is_float:
                    raise TypeError("Numeric '/' is only supported for float types; use '//' for integers")
                if op is operator.floordiv and res_type.is_float:
                    raise TypeError("Numeric '//' is only supported for integer types; use '/' for floats")
                result = mlir_ir.Operation.create(
                    _SIMT_OPS[op],
                    operands=[lhs_ir, rhs_ir],
                    results=[_scalar_mlir_type(res_type)],
                    loc=loc,
                ).results[0]
                return res_type(result)
        if op is operator.add:
            name = "arith.addf" if res_type.is_float else "arith.addi"
        elif op is operator.sub:
            name = "arith.subf" if res_type.is_float else "arith.subi"
        elif op is operator.mul:
            name = "arith.mulf" if res_type.is_float else "arith.muli"
        elif op is operator.truediv:
            # Integer ``/`` already rejected above; only float ``divf`` remains.
            name = "arith.divf"
        elif op is operator.floordiv:
            if res_type.is_float:
                raise TypeError("Numeric '//' is only supported for integer types; use '/' for floats")
            name = "arith.divui" if unsigned else "arith.divsi"
        elif op is operator.mod:
            if res_type.is_float:
                raise TypeError("Numeric '%' is only supported for integer types")
            name = "arith.remui" if unsigned else "arith.remsi"
        elif op is operator.pow:
            # Integer ``**`` already rejected above; only float ``powf`` remains.
            name = "math.powf"
        elif op is operator.and_:
            if res_type.is_float:
                raise TypeError("Numeric '&' is only supported for integer types")
            name = "arith.andi"
        elif op is operator.or_:
            if res_type.is_float:
                raise TypeError("Numeric '|' is only supported for integer types")
            name = "arith.ori"
        elif op is operator.xor:
            if res_type.is_float:
                raise TypeError("Numeric '^' is only supported for integer types")
            name = "arith.xori"
        elif op is operator.lshift:
            if res_type.is_float:
                raise TypeError("Numeric '<<' is only supported for integer types")
            name = "arith.shli"
        elif op is operator.rshift:
            if res_type.is_float:
                raise TypeError("Numeric '>>' is only supported for integer types")
            name = "arith.shrui" if unsigned else "arith.shrsi"
        else:
            raise TypeError(f"unsupported Numeric operator: {op!r}")

        result = mlir_ir.Operation.create(
            name,
            operands=[lhs_ir, rhs_ir],
            results=[lhs_ir.type if has_unsigned_operands else _scalar_mlir_type(res_type)],
            loc=loc,
        ).results[0]
        if has_unsigned_operands:
            from ..core_api import _as_unsigned_view

            result = _as_unsigned_view(result, res_type.width, loc=loc)
        return res_type(result)

    return wrapper


# ScalarRoundMode -> tla.scalar_round_cast mode attribute. TRUNC is absent
# because there is nothing to map it to: probing ccec for dav-c310 shows the
# scalar unit has conv_f322s32{r,a,f,c} and no toward-zero form, so TRUNC stays
# on arith.fptosi.
_SCALAR_ROUND_CAST_MODE = {}


def _scalar_round_cast_mode_table() -> dict:
    """Built lazily: params imports typing, so the enum cannot be imported here."""
    global _SCALAR_ROUND_CAST_MODE
    if not _SCALAR_ROUND_CAST_MODE:
        from ..params import ScalarRoundMode

        _SCALAR_ROUND_CAST_MODE = {
            ScalarRoundMode.NEAREST_EVEN: "rn",
            ScalarRoundMode.NEAREST_AWAY: "ra",
            ScalarRoundMode.FLOOR: "rd",
            ScalarRoundMode.CEIL: "ru",
            ScalarRoundMode.ODD: "o",
        }
    return _SCALAR_ROUND_CAST_MODE


def _round_f32_to_f16_odd(value: float) -> float:
    """Constant-fold f32 -> f16 round-to-odd, matching ``conv_f322f16o``.

    Round to odd keeps an exactly representable value unchanged; otherwise it
    picks whichever of the two neighbouring f16 values has an odd mantissa,
    which is always the one nearer zero unless that one is even. Implemented on
    the bit pattern rather than with a rounding mode, since Python has none.
    """
    v32 = np.float32(value)
    if not np.isfinite(v32):
        # inf and NaN pass through any rounding unchanged.
        return float(np.float16(v32))
    nearest = np.float16(v32)
    if np.float32(nearest) == v32:
        return float(nearest)  # exactly representable: no rounding to do
    # Step to the neighbour nearer zero, if round-to-nearest went outward.
    toward_zero = nearest
    if abs(np.float32(nearest)) > abs(v32):
        toward_zero = np.nextafter(nearest, np.float16(0.0))
    if int(toward_zero.view(np.uint16)) & 1:
        return float(toward_zero)
    away = np.float16(np.inf) if v32 > 0 else np.float16(-np.inf)
    return float(np.nextafter(toward_zero, away))


def _round_host_float(value: float, round_mode: Any) -> int:
    """Constant-fold a float -> int conversion under an explicit rounding mode."""
    from ..params import ScalarRoundMode

    if round_mode is ScalarRoundMode.TRUNC:
        return int(value)
    if round_mode is ScalarRoundMode.FLOOR:
        return math.floor(value)
    if round_mode is ScalarRoundMode.CEIL:
        return math.ceil(value)
    if round_mode is ScalarRoundMode.NEAREST_EVEN:
        # Python's round() is round-half-to-even, matching conv_f322s32r.
        return round(value)
    if round_mode is ScalarRoundMode.NEAREST_AWAY:
        # Ties away from zero, matching conv_f322s32a; round() would go to even.
        return math.floor(value + 0.5) if value >= 0 else math.ceil(value - 0.5)
    raise TypeError(f"unsupported round_mode {round_mode}")


def _validate_scalar_round_mode(value: "Numeric", dtype: Any, round_mode: Any) -> None:
    """Reject round_mode anywhere it would be silently ignored."""
    from ..params import RoundMode, ScalarRoundMode

    if isinstance(round_mode, RoundMode):
        raise TypeError(
            f"round_mode {round_mode} is a RoundMode, which configures the AVE "
            "vector cast (tla.cast). A scalar conversion takes a "
            "tla.params.ScalarRoundMode"
        )
    if not isinstance(round_mode, ScalarRoundMode):
        raise TypeError(f"round_mode must be a tla.params.ScalarRoundMode, got {type(round_mode).__name__}")
    src_ty = type(value)
    if not (isinstance(dtype, NumericMeta) and not dtype.is_abstract):
        raise TypeError(
            "round_mode applies only to a conversion between concrete Numeric "
            f"types, not to {getattr(dtype, '__name__', dtype)}"
        )
    # ODD is the one f32 -> f16 instruction; every other mode targets i32.
    if round_mode is ScalarRoundMode.ODD:
        if src_ty.width != 32 or not src_ty.is_float or dtype is not Float16:
            raise TypeError(
                "round_mode ODD is the f32 -> f16 round-to-odd conversion and "
                "applies only to Float32 -> Float16. Got "
                f"{src_ty.__name__} -> {dtype.__name__}"
            )
        return
    if not (src_ty.is_float and dtype.is_integer):
        raise TypeError(
            "round_mode applies only to a float -> integer conversion, "
            f"not {src_ty.__name__} -> {dtype.__name__} (ODD is the one "
            "float -> float mode)"
        )
    if round_mode is ScalarRoundMode.TRUNC:
        return
    if src_ty.width != 32 or dtype.width != 32 or not dtype.signed:
        raise TypeError(
            "round_mode is supported only for Float32 -> Int32; the scalar unit "
            "has no rounding conversion for other widths. Got "
            f"{src_ty.__name__} -> {dtype.__name__}"
        )
    if round_mode not in _scalar_round_cast_mode_table():
        raise TypeError(f"unsupported round_mode {round_mode}")


def _decorate_generated_method(
    owner: str,
    name: str,
    method: Callable[..., Any],
    *,
    comparison: bool = False,
) -> Callable[..., Any]:
    """Preserve public metadata and decorate a generated numeric method."""
    method.__name__ = name
    method.__qualname__ = f"{owner}.{name}"
    method.__annotations__["return"] = "Any" if comparison else "Numeric"
    return dsl_user_op(method)


def _binary_method(
    owner: str,
    name: str,
    op: Callable[..., Any],
    *,
    flip: bool = False,
    comparison: bool = False,
) -> Callable[..., Any]:
    """Create a user-facing special method backed by ``_binary_op``."""

    def method(
        self,
        other: Any,
        *,
        loc: mlir_ir.Location | None = None,
    ) -> Any:
        return _binary_op(op, flip=flip)(self, other, loc=loc)

    return _decorate_generated_method(owner, name, method, comparison=comparison)


def _reflected_method(
    owner: str,
    name: str,
    forward_name: str,
) -> Callable[..., Any]:
    """Create a reflected method that preserves forward-method overrides."""

    def method(
        self,
        other: Any,
        *,
        loc: mlir_ir.Location | None = None,
    ) -> Any:
        return getattr(self, forward_name)(other, loc=loc)

    return _decorate_generated_method(owner, name, method)


def _reflected_shift_method(
    name: str,
    forward_name: str,
    direction: str,
) -> Callable[..., Any]:
    """Create a reflected integer shift with the public operand diagnostic."""

    def method(
        self,
        other: Any,
        *,
        loc: mlir_ir.Location | None = None,
    ) -> Any:
        other_ = as_numeric(other)
        if not isinstance(other_, Integer):
            raise ValueError(f"Cannot {direction} shift {other_} with {self}")
        return getattr(other_, forward_name)(self, loc=loc)

    return _decorate_generated_method("Integer", name, method)


class DslType(type):
    """Metaclass for DSL types: ``is_abstract`` + type identity."""

    _is_abstract: bool

    def __new__(
        cls,
        name: str,
        bases: tuple,
        attrs: dict,
        is_abstract: bool = False,
        **kwargs: Any,
    ) -> Any:
        new_cls = super().__new__(cls, name, bases, attrs)
        new_cls._is_abstract = is_abstract
        return new_cls

    @property
    def is_abstract(cls) -> bool:
        return cls._is_abstract


def _emit_arith_cast(cast_name, src, dst_ty, loc):
    """Use signless integers for arith and restore the requested unsigned view."""
    from ..core_api import _as_signless_int_ssa, _as_unsigned_view

    src_int = mlir_ir.IntegerType(src.type) if mlir_ir.IntegerType.isinstance(src.type) else None
    if src_int is not None and src_int.is_unsigned:
        src = _as_signless_int_ssa(src, src_int.width, what=cast_name, loc=loc)

    dst_int = mlir_ir.IntegerType(dst_ty) if mlir_ir.IntegerType.isinstance(dst_ty) else None
    unsigned = dst_int is not None and dst_int.is_unsigned
    result_ty = mlir_ir.IntegerType.get_signless(dst_int.width) if unsigned else dst_ty
    # Changing only signedness needs no bitcast once both types are signless.
    result = src
    if src.type != result_ty:
        result = mlir_ir.Operation.create(cast_name, operands=[src], results=[result_ty], loc=loc).results[0]
    return _as_unsigned_view(result, dst_int.width, loc=loc) if unsigned else result


def _emit_scalar_cast(cast_name, src, dst_ty, loc):
    """Emit a scalar conversion, as tla.simt_cast inside a SIMT region."""
    from ..runtime import _in_simt_vec_func

    if _in_simt_vec_func():
        return mlir_ir.Operation.create(
            "tla.simt_cast",
            operands=[src],
            results=[dst_ty],
            attributes={"kind": mlir_ir.StringAttr.get(cast_name.split(".")[1])},
            loc=loc,
        ).results[0]
    return _emit_arith_cast(cast_name, src, dst_ty, loc)


def _round_f32_encoding_to_bf16(bits: int) -> int:
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF


def _is_bf16_f32_cast(src_ty: type[Numeric], dst_ty: type[Numeric]) -> bool:
    return (src_ty is Float32 and dst_ty is BFloat16) or (src_ty is BFloat16 and dst_ty is Float32)


def _fold_bf16_cast(source: Float, dtype: type[Float]) -> float:
    source_bits = type(source)._host_bits(float(source.value))
    if dtype is BFloat16:
        bits = 0x7FFF if (source_bits & 0x7FFFFFFF) > 0x7F800000 else _round_f32_encoding_to_bf16(source_bits)
        return struct.unpack("f", struct.pack("I", bits << 16))[0]
    if source_bits == 0x7FA0:
        return dtype.signaling_nan
    return struct.unpack("f", struct.pack("I", source_bits << 16))[0]


def _round_host_float_to_dtype(value: float, dtype: type[Numeric]) -> float:
    """Materialize an ordinary scalar float at its declared precision."""
    if not math.isfinite(value):
        return value
    if dtype is Float16:
        with np.errstate(over="ignore"):
            return float(np.float16(value))
    if dtype is BFloat16:
        bits = BFloat16._host_bits(value)
        return struct.unpack("f", struct.pack("I", bits << 16))[0]
    if dtype is Float32:
        return struct.unpack("f", struct.pack("f", value))[0]
    return value


def _round_f32_to_bf16_bits(source, loc):
    from catlass._mlir.dialects import arith

    i32 = mlir_ir.IntegerType.get_signless(32)
    constant = partial(arith.constant, i32, loc=loc)
    bits = arith.bitcast(i32, source, loc=loc)
    shift = constant(16)
    upper = arith.shrui(bits, shift, loc=loc)
    # A midpoint increments only when the last retained bit is odd.
    odd = arith.andi(upper, constant(1), loc=loc)
    bias = arith.addi(constant(0x7FFF), odd, loc=loc)
    rounded = arith.addi(bits, bias, loc=loc)
    rounded_upper = arith.shrui(rounded, shift, loc=loc)

    # Encode all FP32 NaNs as BF16 0x7fff.
    magnitude = arith.andi(bits, constant(0x7FFFFFFF), loc=loc)
    is_nan = arith.cmpi(arith.CmpIPredicate.ugt, magnitude, constant(0x7F800000), loc=loc)
    result = arith.select(is_nan, constant(0x7FFF), rounded_upper, loc=loc)
    return arith.trunci(mlir_ir.IntegerType.get_signless(16), result, loc=loc)


def _decode_hif8_bits(bits, loc):
    from catlass._mlir.dialects import arith

    constant = partial(arith.constant, bits.type, loc=loc)
    zero, one = constant(0), constant(1)
    magnitude = arith.andi(bits, constant(0x7F), loc=loc)
    # Select the sign mask explicitly. BiSheng can drop a shifted sign bit
    # when it hoists the decode of a captured scalar out of a SIMD function.
    is_negative = arith.cmpi(arith.CmpIPredicate.uge, bits, constant(0x80), loc=loc)
    fp32_sign = arith.select(is_negative, constant(0x80000000), zero, loc=loc)

    def below(limit):
        return arith.cmpi(arith.CmpIPredicate.ult, magnitude, constant(limit), loc=loc)

    # The leading bits of the magnitude specify the exponent layout.
    below16, below32, below64, below96 = below(16), below(32), below(64), below(96)
    mantissa_width = arith.select(below96, constant(2), one, loc=loc)
    mantissa_width = arith.select(below64, constant(3), mantissa_width, loc=loc)
    exponent_sign_bit = arith.select(below96, constant(4), constant(8), loc=loc)
    exponent_sign_bit = arith.select(below64, constant(2), exponent_sign_bit, loc=loc)
    exponent_sign_bit = arith.select(below32, one, exponent_sign_bit, loc=loc)

    exponent_field = arith.shrui(magnitude, mantissa_width, loc=loc)
    exponent_sign = arith.andi(exponent_field, exponent_sign_bit, loc=loc)
    exponent_is_negative = arith.cmpi(arith.CmpIPredicate.ne, exponent_sign, zero, loc=loc)
    exponent_mask = arith.subi(exponent_sign_bit, one, loc=loc)
    exponent_low = arith.andi(exponent_field, exponent_mask, loc=loc)
    # The sign bit occupies the position of the implicit 1 in the exponent's magnitude.
    exponent_abs = arith.ori(exponent_low, exponent_sign_bit, loc=loc)
    exponent_bias = constant(127)
    negative_exponent = arith.subi(exponent_bias, exponent_abs, loc=loc)
    positive_exponent = arith.addi(exponent_bias, exponent_abs, loc=loc)
    biased_exponent = arith.select(exponent_is_negative, negative_exponent, positive_exponent, loc=loc)
    biased_exponent = arith.select(below16, exponent_bias, biased_exponent, loc=loc)

    mantissa_mask = arith.shli(one, mantissa_width, loc=loc)
    mantissa_mask = arith.subi(mantissa_mask, one, loc=loc)
    mantissa = arith.andi(magnitude, mantissa_mask, loc=loc)
    exponent_shift = constant(23)
    mantissa_shift = arith.subi(exponent_shift, mantissa_width, loc=loc)
    fp32_mantissa = arith.shli(mantissa, mantissa_shift, loc=loc)
    fp32_exponent = arith.shli(biased_exponent, exponent_shift, loc=loc)
    normal = arith.ori(fp32_exponent, fp32_mantissa, loc=loc)

    # Nonzero subnormals encode the exponent as magnitude - 23.
    subnormal_exponent = arith.addi(magnitude, constant(127 - 23), loc=loc)
    subnormal = arith.shli(subnormal_exponent, exponent_shift, loc=loc)
    fp32_magnitude = arith.select(below(8), subnormal, normal, loc=loc)
    is_inf = arith.cmpi(arith.CmpIPredicate.eq, magnitude, constant(0x6F), loc=loc)
    fp32_magnitude = arith.select(is_inf, constant(0x7F800000), fp32_magnitude, loc=loc)
    signed = arith.ori(fp32_sign, fp32_magnitude, loc=loc)

    # Zero magnitude is either +0 (0x00) or NaN (0x80).
    is_zero = arith.cmpi(arith.CmpIPredicate.eq, bits, zero, loc=loc)
    magnitude_is_zero = arith.cmpi(arith.CmpIPredicate.eq, magnitude, zero, loc=loc)
    zero_or_nan = arith.select(is_zero, zero, constant(0x7FFFFFFF), loc=loc)
    return arith.select(magnitude_is_zero, zero_or_nan, signed, loc=loc)


def _decode_packed_fp4_bits(bits, is_e2m1, loc):
    from catlass._mlir.dialects import arith

    constant = partial(arith.constant, bits.type, loc=loc)
    magnitude = arith.andi(bits, constant(7), loc=loc)
    sign = arith.andi(bits, constant(8), loc=loc)
    fp32_sign = arith.shli(sign, constant(28), loc=loc)
    half = constant(0x3F000000)
    shifted = arith.shli(magnitude, constant(22), loc=loc)
    if is_e2m1:
        # Normal magnitudes add the two exponent bits and one mantissa bit to the FP32 encoding of 0.5.
        minimum = half
        decoded = arith.addi(half, shifted, loc=loc)
    else:
        # Codes 2 and 3 encode 0.5 and 0.75. Codes 4–7 encode 1.0 to 1.75.
        # Build each range with integer ops and its own FP32 mantissa shift.
        minimum = constant(0x3E800000)
        subnormal = arith.addi(minimum, shifted, loc=loc)
        normal_shifted = arith.shli(magnitude, constant(21), loc=loc)
        normal = arith.addi(half, normal_shifted, loc=loc)
        is_normal = arith.cmpi(arith.CmpIPredicate.uge, magnitude, constant(4), loc=loc)
        decoded = arith.select(is_normal, normal, subnormal, loc=loc)
    is_minimum = arith.cmpi(arith.CmpIPredicate.eq, magnitude, constant(1), loc=loc)
    decoded = arith.select(is_minimum, minimum, decoded, loc=loc)
    zero = constant(0)
    is_zero = arith.cmpi(arith.CmpIPredicate.eq, magnitude, zero, loc=loc)
    fp32_magnitude = arith.select(is_zero, zero, decoded, loc=loc)
    return arith.ori(fp32_sign, fp32_magnitude, loc=loc)


def _emit_low_precision_scalar_cast(source, source_dtype, result_type, loc):
    from catlass._mlir.dialects import arith

    i32 = mlir_ir.IntegerType.get_signless(32)
    if source_dtype is Float32:
        result_bits = _round_f32_to_bf16_bits(source, loc)
    elif source_dtype is BFloat16:
        bits = arith.bitcast(mlir_ir.IntegerType.get_signless(16), source, loc=loc)
        extended = arith.extui(i32, bits, loc=loc)
        result_bits = arith.shli(extended, arith.constant(i32, 16, loc=loc), loc=loc)
    else:
        bits = arith.extui(i32, source, loc=loc)
        if source_dtype is HiFloat8:
            result_bits = _decode_hif8_bits(bits, loc)
        else:
            result_bits = _decode_packed_fp4_bits(bits, source_dtype is Float4E2M1x2, loc)

    return arith.bitcast(result_type, result_bits, loc=loc)


class NumericMeta(DslType):
    """Metaclass for numeric types.

    Class-creation kwargs: ``width``, ``dtype`` (TLA token), ``mlir_type`` factory,
    ``is_abstract``.
    """

    width: int
    dtype: str
    signed: bool
    _mlir_type_factory: Callable[[], mlir_ir.Type] | None

    def __new__(
        cls,
        name: str,
        bases: tuple,
        attrs: dict,
        width: int = 0,
        dtype: str = "",
        mlir_type: Callable[[], mlir_ir.Type] | None = None,
        is_abstract: bool = False,
        signed: bool = True,
        **kwargs: Any,
    ) -> Any:
        del kwargs
        new_cls = super().__new__(cls, name, bases, attrs, is_abstract=is_abstract)
        new_cls.width = width
        new_cls.dtype = dtype
        new_cls.signed = signed
        new_cls._mlir_type_factory = staticmethod(mlir_type) if mlir_type else None
        if dtype and not is_abstract:
            token = dtype.strip().lower()
            if token not in _TOKEN_TO_NUMERIC:
                _TOKEN_TO_NUMERIC[token] = typing_cast(type[Numeric], new_cls)
        return new_cls

    def mlir_type(cls, ctx: mlir_ir.Context | None = None) -> mlir_ir.Type:
        """Return MLIR type for this Numeric class (optional ``ctx``)."""
        factory = cls._mlir_type_factory
        if factory is None:
            raise TypeError(f"{cls.__name__} has no mlir_type factory")
        if ctx is None:
            return factory()
        with ctx:
            return factory()

    def is_same_kind(cls, other: type) -> bool:
        return (cls.is_integer and getattr(other, "is_integer", False)) or (
            cls.is_float and getattr(other, "is_float", False)
        )

    @property
    def is_integer(cls) -> bool:
        return False

    @property
    def is_float(cls) -> bool:
        return False


class IntegerMeta(NumericMeta):
    """Metaclass for integer numeric types."""

    def __new__(
        cls,
        name: str,
        bases: tuple,
        attrs: dict,
        width: int = 32,
        signed: bool = True,
        dtype: str = "",
        mlir_type: Callable[[], mlir_ir.Type] | None = None,
        is_abstract: bool = False,
        **kwargs: Any,
    ) -> Any:
        # Inject ``__c_pointers__`` on Integer family (host bits as ``list[int]``).
        def _c_pointers(self: "Integer") -> list[int]:
            if isinstance(self.value, mlir_ir.Value):
                raise TypeError(f"{type(self).__name__} SSA value cannot provide host __c_pointers__")
            if width == 1:
                return [1 if bool(self.value) else 0]
            if width % 8:
                return [int(self.value) & ((1 << width) - 1)]
            if signed:
                c_value = getattr(ctypes, f"c_int{width}")(int(self.value))
                return [c_value.value & ((1 << width) - 1)]
            return [int(self.value) & ((1 << width) - 1)]

        # Class body wins if it defines ``__c_pointers__``; else metaclass injects.
        injected = {"__c_pointers__": _c_pointers}
        merged = {**injected, **attrs}
        return super().__new__(
            cls,
            name,
            bases,
            merged,
            width=width,
            dtype=dtype,
            mlir_type=mlir_type,
            is_abstract=is_abstract,
            signed=signed,
            **kwargs,
        )

    @property
    def is_integer(cls) -> bool:
        return True

    @property
    def is_float(cls) -> bool:
        return False

    @property
    def min(cls) -> int:
        """Smallest representable integer."""
        if cls.is_abstract:
            raise AttributeError(f"{cls.__name__} has no numeric limits")
        return -(1 << (cls.width - 1)) if cls.signed else 0

    lowest = min

    @property
    def max(cls) -> int:
        """Largest representable integer."""
        if cls.is_abstract:
            raise AttributeError(f"{cls.__name__} has no numeric limits")
        return (1 << (cls.width - int(cls.signed))) - 1


# IEEE formats with scalar literal support. Entries contain minimum and maximum
# normal exponents, fraction width, and the canonical signaling NaN bits.
_FLOAT_LIMITS = {
    "f16": (-14, 15, 10, 0x7D00),
    "bf16": (-126, 127, 7, 0x7FA0),
    "f32": (-126, 127, 23, 0x7FA00000),
    "f64": (-1022, 1023, 52, 0x7FF4000000000000),
}
_SIGNALING_NAN_BYTES = bytes.fromhex("7ff4000000000000")
_SIGNALING_NAN = struct.unpack(">d", _SIGNALING_NAN_BYTES)[0]


def _signaling_nan_bits(dtype: str, value: float) -> int | None:
    # Narrowing a Python float through FloatAttr.get or native casts quiets
    # this NaN. Preserve its representation when encoding a TLA literal.
    if math.isnan(value) and struct.pack(">d", value) == _SIGNALING_NAN_BYTES:
        limits = _FLOAT_LIMITS.get(dtype)
        if limits is not None:
            return limits[3]
    return None


def _float_literal_attr(element_type: mlir_ir.Type, value: float) -> mlir_ir.Attribute:
    bits = _signaling_nan_bits(str(element_type), value) if math.isnan(value) else None
    if bits is not None:
        return mlir_ir.Attribute.parse(f"0x{bits:X} : {element_type}", context=element_type.context)
    return mlir_ir.FloatAttr.get(element_type, value)


def _emit_integer_literal(
    element_type: mlir_ir.Type,
    value: int,
    *,
    normalize_unsigned: bool = False,
    loc: mlir_ir.Location | None = None,
) -> mlir_ir.Value:
    constant_type = element_type
    if mlir_ir.IntegerType.isinstance(element_type):
        integer_type = mlir_ir.IntegerType(element_type)
        if integer_type.is_unsigned:
            width = integer_type.width
            constant_type = mlir_ir.IntegerType.get_signless(width)
            if (1 << (width - 1)) <= value < (1 << width):
                value -= 1 << width
    literal = mlir_ir.Operation.create(
        "arith.constant",
        results=[constant_type],
        attributes={"value": mlir_ir.IntegerAttr.get(constant_type, value)},
        loc=loc,
    ).results[0]
    if constant_type == element_type or normalize_unsigned:
        return literal
    return mlir_ir.Operation.create(
        "builtin.unrealized_conversion_cast",
        operands=[literal],
        results=[element_type],
        loc=loc,
    ).results[0]


class FloatMeta(NumericMeta):
    """Metaclass for floating-point numeric types.

    Numeric limits are available as Python floats for Float16, BFloat16,
    Float32, and Float64.
    """

    def __new__(
        cls,
        name: str,
        bases: tuple,
        attrs: dict,
        width: int = 32,
        dtype: str = "",
        mlir_type: Callable[[], mlir_ir.Type] | None = None,
        is_abstract: bool = False,
        **kwargs: Any,
    ) -> Any:
        return super().__new__(
            cls,
            name,
            bases,
            attrs,
            width=width,
            dtype=dtype,
            mlir_type=mlir_type,
            is_abstract=is_abstract,
            signed=True,
            **kwargs,
        )

    @property
    def is_integer(cls) -> bool:
        return False

    @property
    def is_float(cls) -> bool:
        return True

    @property
    def _limits(cls) -> tuple[int, int, int, int]:
        limits = _FLOAT_LIMITS.get(cls.dtype)
        if limits is None or cls.is_abstract:
            raise AttributeError(f"{cls.__name__} has no numeric limits")
        return limits

    @property
    def min(cls) -> float:
        """Smallest positive normal value."""
        return math.ldexp(1.0, cls._limits[0])

    @property
    def max(cls) -> float:
        """Largest finite value."""
        _, max_exponent, fraction_width, _ = cls._limits
        return math.ldexp(2.0 - math.ldexp(1.0, -fraction_width), max_exponent)

    @property
    def lowest(cls) -> float:
        """Smallest finite value."""
        return -cls.max

    @property
    def denorm_min(cls) -> float:
        """Smallest positive subnormal value."""
        min_exponent, _, fraction_width, _ = cls._limits
        return math.ldexp(1.0, min_exponent - fraction_width)

    @property
    def inf(cls) -> float:
        """Positive infinity."""
        _ = cls._limits
        return math.inf

    infinity = inf

    @property
    def neg_inf(cls) -> float:
        """Negative infinity."""
        return -cls.inf

    negative_infinity = neg_inf

    @property
    def nan(cls) -> float:
        """Quiet NaN."""
        _ = cls._limits
        return math.nan

    quiet_nan = nan

    @property
    def signaling_nan(cls) -> float:
        """Signaling NaN, with its bits preserved when encoded as a TLA literal."""
        _ = cls._limits
        return _SIGNALING_NAN


@dsl_user_op
def cast(
    obj: Any,
    type_: type["Numeric"],
    *,
    loc: mlir_ir.Location | None = None,
) -> "Numeric":
    """Directory: Scalar Compute

    Description:
        Construct a concrete `Numeric` of type `type_` from `obj`.

    Parameters:
    - `obj` (`Any`): Source value (Python scalar or `Numeric`). Required.
    - `type_` (`type[Numeric]`): Concrete target `Numeric` subclass. Required.

    Constraints:
    - Prefer calling inside a `@tla.kernel` body.
    - `type_` must be a concrete `Numeric` subclass (not the abstract
      `Numeric` / `Integer` / `Float` bases), unless `obj` is already that
      abstract family.
    - Unsupported source/target pairs raise `TypeError`.

    Example:
    ```python
    @tla.kernel
    def kernel() -> None:
        x = tla.cast(0, tla.Int32)
        y = tla.cast(1.5, tla.Float32)
        tla.make_coord(x, y.to(tla.Int32))
    ```
    """
    if not isinstance(type_, NumericMeta):
        raise TypeError(f"cast target must be a Numeric type, got {type_!r}")
    if type_.is_abstract:
        if not isinstance(obj, type_):
            raise TypeError(
                f"can't cast {obj!r} to abstract {type_.__name__}. Pass a concrete type instead, e.g. Int32, Float32."
            )
        return obj
    ctor = typing_cast(Callable[..., Numeric], type_)
    return ctor(obj, loc=loc)


def _mlir_i(width: int, *, unsigned: bool = False) -> Callable[[], mlir_ir.Type]:
    def factory() -> mlir_ir.Type:
        if unsigned:
            return mlir_ir.IntegerType.get_unsigned(width)
        return mlir_ir.IntegerType.get_signless(width)

    return factory


def _mlir_i4x2() -> mlir_ir.Type:
    from .._tla_type_bridge import int4x2_type_get

    return int4x2_type_get(mlir_ir.Context.current)


def _mlir_f16() -> mlir_ir.Type:
    return mlir_ir.F16Type.get()


def _mlir_bf16() -> mlir_ir.Type:
    return mlir_ir.BF16Type.get()


def _mlir_f32() -> mlir_ir.Type:
    return mlir_ir.F32Type.get()


def _mlir_f64() -> mlir_ir.Type:
    return mlir_ir.F64Type.get()


def _mlir_f8e4m3fn() -> mlir_ir.Type:
    # OCP E4M3 with finite-only encoding -- the format CANN calls fp8_e4m3fn_t.
    # Deliberately Float8E4M3FNType, not Float8E4M3Type: MLIR carries both, and
    # they are different formats. The FN ("finite only") variant has no
    # infinities and a single NaN encoding; the plain E4M3 has infinities and
    # several NaN encodings, and is not what the cube implements.
    return mlir_ir.Float8E4M3FNType.get()


def _mlir_f8e5m2() -> mlir_ir.Type:
    return mlir_ir.Float8E5M2Type.get()


# The cube element formats MLIR 19 has no builtin for -- Float4E2M1FN and
# Float8E8M0FNU both land in LLVM 20. Until then the Tla dialect spells them
# itself, so these go through the type bridge rather than mlir_ir.
def _mlir_f4e2m1() -> mlir_ir.Type:
    from .._tla_type_bridge import float4_e2m1_type_get

    return float4_e2m1_type_get(mlir_ir.Context.current)


def _mlir_f4e1m2() -> mlir_ir.Type:
    from .._tla_type_bridge import float4_e1m2_type_get

    return float4_e1m2_type_get(mlir_ir.Context.current)


def _mlir_f8e8m0() -> mlir_ir.Type:
    from .._tla_type_bridge import float8_e8m0_type_get

    return float8_e8m0_type_get(mlir_ir.Context.current)


def _mlir_hif8() -> mlir_ir.Type:
    from .._tla_type_bridge import hifloat8_type_get

    return hifloat8_type_get(mlir_ir.Context.current)


def _mlir_f4e2m1x2() -> mlir_ir.Type:
    from .._tla_type_bridge import float4_e2m1x2_type_get

    return float4_e2m1x2_type_get(mlir_ir.Context.current)


def _mlir_f4e1m2x2() -> mlir_ir.Type:
    from .._tla_type_bridge import float4_e1m2x2_type_get

    return float4_e1m2x2_type_get(mlir_ir.Context.current)


class Numeric(metaclass=NumericMeta, is_abstract=True):
    """Numeric type and value (``DslType`` / ``NumericMeta`` first-class).

    Kernel API overview for external developers lives in the values and types
    page ``docs/*/api/language/values_types.md`` (generated from
    ``DIRECTORY_SECTIONS``), not as a standalone ``### Numeric`` entry.

    - Type tag: ``dtype=tla.Float16``; class attr ``dtype`` is the TLA token string.
    - Value: ``tla.Int32(5)`` / ``tensor[i]`` → concrete Numeric; arithmetic via operators.
    """

    dtype: ClassVar[str] = ""
    width: ClassVar[int] = 0
    signed: ClassVar[bool] = True
    _scf_value_count: ClassVar[int] = 1

    def __new__(cls, value: Any = None, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        if cls.is_abstract:
            raise TypeError(f"{cls.__name__} is abstract; use a concrete type (e.g. Int32, Float32)")
        if value is None:
            raise TypeError(f"{cls.__name__}() missing required argument: 'value'")
        return object.__new__(cls)

    def __extract_mlir_values__(self) -> tuple[mlir_ir.Value, ...]:
        return (self.ir_value(),)

    def __new_from_mlir_values__(self, values: list[mlir_ir.Value] | tuple[mlir_ir.Value, ...]) -> Numeric:
        if len(values) != 1:
            raise TypeError(f"Numeric expects 1 MLIR value after dynamic if, got {len(values)}")
        return type(self)(values[0])

    def __init__(
        self,
        value: Any,
        *,
        loc: mlir_ir.Location | None = None,
    ) -> None:
        # Cross-type conversion: host via Python; SSA via ``.to`` (emits arith ops).
        # Entry is construction / ``cast``, not a bare SSA unwrap.
        cls = type(self)
        if isinstance(value, Numeric):
            if type(value) is cls:
                value = value.value
            elif isinstance(value.value, (bool, int, float)):
                if isinstance(value, Float):
                    source_type = type(value)
                    if _is_bf16_f32_cast(source_type, cls):
                        value = _fold_bf16_cast(value, cls)
                    else:
                        source_value = _round_host_float_to_dtype(float(value.value), source_type)
                        value = _round_host_float_to_dtype(source_value, cls) if cls.is_float else int(source_value)
                else:
                    value = float(value.value) if cls.is_float else int(value.value)
            else:
                converted = value.to(cls, loc=loc)
                self.value = converted.value
                self.__tla_category__ = "numeric"
                if isinstance(self.value, mlir_ir.Value):
                    _bind_frontend_value(self, self.value)
                    _bind_frontend_category(self, "numeric")
                    _bind_frontend_category(self.value, "numeric")
                return
        if isinstance(value, mlir_ir.Value):
            expected = _scalar_mlir_type(cls)
            # Keep existing storage-typed values intact; SIMT-produced values
            # additionally use the signless computation representation.
            if str(value.type) not in (str(expected), str(cls.mlir_type())):
                # MLIR ``index`` is not a user Numeric; cast at construction
                # into the requested signed integer type.
                if isinstance(value.type, mlir_ir.IndexType):
                    if not (cls.is_integer and cls.signed):
                        raise TypeError(f"unsupported cast from MLIR index to {cls.__name__}")
                    value = mlir_ir.Operation.create(
                        "arith.index_cast",
                        operands=[value],
                        results=[expected],
                        loc=loc,
                    ).results[0]
                else:
                    src_cls = Numeric.from_mlir_type(value.type)
                    value = src_cls(value).to(cls, loc=loc).value
            self.value: Any = value
            self.__tla_category__ = "numeric"
            _bind_frontend_value(self, value)
            _bind_frontend_category(self, "numeric")
            _bind_frontend_category(value, "numeric")
        elif isinstance(value, (bool, int, float)):
            self.value = value
            self.__tla_category__ = "numeric"
        else:
            raise TypeError(
                f"{type(self).__name__} expects bool|int|float|mlir.ir.Value|Numeric, got {type(value).__name__}"
            )

    @classmethod
    def from_dtype_token(cls, token: str) -> type[Numeric]:
        """Resolve a TLA element token (e.g. ``\"i32\"``) to a concrete Numeric class."""
        key = token.strip().lower()
        try:
            return _TOKEN_TO_NUMERIC[key]
        except KeyError as exc:
            raise TypeError(f"unsupported Tla element type token: {token!r}") from exc

    @classmethod
    def from_mlir_type(cls, ty: mlir_ir.Type) -> type[Numeric]:
        # User-facing Numerics do not include MLIR ``index``; map to Int32.
        if isinstance(ty, mlir_ir.IndexType):
            token = "i32"
        elif isinstance(ty, mlir_ir.IntegerType):
            int_type = mlir_ir.IntegerType(ty)
            prefix = "u" if int_type.is_unsigned else "i"
            token = f"{prefix}{int_type.width}"
        elif isinstance(ty, mlir_ir.F16Type):
            token = "f16"
        elif isinstance(ty, mlir_ir.BF16Type):
            token = "bf16"
        elif isinstance(ty, mlir_ir.F32Type):
            token = "f32"
        elif isinstance(ty, mlir_ir.F64Type):
            # Storage / flat GM->L1 VectorLayout staging only. Cast and AVE paths
            # still refuse f64; do not treat this as a compute type.
            token = "f64"
        elif isinstance(ty, mlir_ir.ComplexType):
            token = str(ty)
        elif isinstance(ty, mlir_ir.Float8E4M3FNType):
            token = "f8e4m3fn"
        elif isinstance(ty, mlir_ir.Float8E5M2Type):
            token = "f8e5m2"
        else:
            # Dialect element types have no mlir_ir class for isinstance dispatch.
            printed = str(ty)
            if printed not in (
                "!tla.i4x2",
                "!tla.f4e2m1",
                "!tla.f4e1m2",
                "!tla.f8e8m0",
                "!tla.hif8",
                "!tla.f4e2m1x2",
                "!tla.f4e1m2x2",
            ):
                raise TypeError(f"unsupported element type for Numeric: {ty!r}")
            token = printed.removeprefix("!tla.")
        try:
            return _TOKEN_TO_NUMERIC[token]
        except KeyError as exc:
            raise TypeError(f"unsupported element type for Numeric: {ty!r}") from exc

    def ir_value(self, *, loc: mlir_ir.Location | None = None) -> mlir_ir.Value:
        if isinstance(self.value, mlir_ir.Value):
            expected = _scalar_mlir_type(type(self))
            if type(self).is_integer and not type(self).signed and expected.is_signless and self.value.type != expected:
                # Convert at this use; caching would cross region/branch boundaries.
                return mlir_ir.Operation.create(
                    "builtin.unrealized_conversion_cast",
                    operands=[self.value],
                    results=[expected],
                    loc=loc,
                ).results[0]
            return self.value
        return self._literal_ir_value(loc=loc)

    def _literal_ir_value(
        self,
        *,
        normalize_unsigned: bool = False,
        loc: mlir_ir.Location | None = None,
    ) -> mlir_ir.Value:
        """Materialize a host literal, optionally using a signless carrier."""
        cls = type(self)
        if cls.dtype in ("f4e2m1x2", "f4e1m2x2", "i4x2"):
            raise TypeError(
                f"{cls.__name__} is a packed encoding, not a scalar literal; "
                "use a Tensor load, register conversion, or bitcast"
            )
        element_type = _scalar_mlir_type(cls)
        if cls.is_float:
            return mlir_ir.Operation.create(
                "arith.constant",
                results=[element_type],
                attributes={"value": _float_literal_attr(element_type, float(self.value))},
                loc=loc,
            ).results[0]
        if isinstance(self.value, float) and not float(self.value).is_integer():
            raise TypeError(f"expected integer literal for {cls.__name__}, got {self.value!r}")
        int_value = int(self.value)
        if not cls.signed and element_type.is_signless and (1 << (cls.width - 1)) <= int_value < (1 << cls.width):
            # The IntegerAttr binding accepts int64_t when given signless i64.
            # Pass the signed spelling of the same unsigned bit pattern.
            int_value -= 1 << cls.width
        return _emit_integer_literal(element_type, int_value, normalize_unsigned=normalize_unsigned, loc=loc)

    @dsl_user_op
    def to(
        self,
        dtype: Any,
        *,
        round_mode: Any = None,
        loc: mlir_ir.Location | None = None,
    ) -> Any:
        """Directory: Scalar Compute

        Description:
            Convert a CATLASS Python `Numeric` to the type specified by `dtype`.

            Parameters:
            - `dtype` (`type[Numeric] | type[int] | type[float] | type[bool]`):
              Target type. Passing a concrete `Numeric` subclass returns a
              value of that type. Passing Python `int` / `float` / `bool` extracts a
              host-side Python scalar when the value is still a host constant.
              Required.
            - `round_mode` (`ScalarRoundMode | None`): Float rounding mode
              (`NEAREST_EVEN` / `NEAREST_AWAY` / `FLOOR` / `CEIL` / `ODD`).
              Omitted / `TRUNC` truncates toward zero for float-to-int.
              Optional, default `None`.

            Constraints:
            - Prefer calling inside a `@tla.kernel` body.
            - To convert to a CATLASS Python scalar, pass a concrete subclass
              of the `Numeric` class as `dtype`.
            - Use `tla.params.ScalarRoundMode` here; do not pass
              `tla.params.RoundMode`.
            - For device scalars outside SIMT regions, `Float32` to `BFloat16`
              always rounds to nearest, ties to even. Every NaN maps to
              `0x7FFF`, discarding its sign and payload. `BFloat16` to `Float32`
              preserves the sign, exponent, and fraction bits. Compile-time
              casts between these types use the same bit rules.
            - Outside SIMT regions, device casts from `HiFloat8`,
              `Float4E1M2x2`, or `Float4E2M1x2` to `Float32` accept scalars
              selected by a runtime branch or carried through a loop.
              A packed FP4 cast decodes the low 4 bits of the byte. The high
              4 bits hold the second FP4 value and are skipped.
            - These five conversions require `round_mode=None`.
            - Unsupported source/target pairs raise `TypeError`.

            Example:
            ```python
            @tla.kernel
            def kernel(n: int) -> None:
                x = tla.as_numeric(n).to(tla.Int32)
                y = tla.Float32(1.5).to(
                    tla.Int32, round_mode=tla.params.ScalarRoundMode.FLOOR
                )
                tla.make_coord(x, y)
            ```
        """
        if round_mode is not None:
            _validate_scalar_round_mode(self, dtype, round_mode)
        if dtype is int:
            if isinstance(self.value, (int, float, bool)):
                return int(self.value)
            raise TypeError(f"{type(self).__name__} SSA cannot convert to Python int")
        if dtype is float:
            if isinstance(self.value, (int, float, bool)):
                return float(self.value)
            raise TypeError(f"{type(self).__name__} SSA cannot convert to Python float")
        if dtype is bool:
            if isinstance(self.value, (int, float, bool)):
                return bool(self.value)
            raise TypeError(f"{type(self).__name__} SSA cannot convert to Python bool")
        if dtype is mlir_ir.Value:
            return self.ir_value(loc=loc)
        if not isinstance(dtype, NumericMeta):
            raise TypeError(f"unsupported to() target: {dtype!r}")
        if dtype.is_abstract:
            raise TypeError(f"can't convert to abstract {dtype.__name__}; use a concrete type (e.g. Int32, Float32)")
        if dtype is type(self):
            return self
        # f64 is storage-only (flat GM→L1 VectorLayout staging). Refuse every
        # Numeric.to convert path; AVE has no f64 ops and tla.cast already omits
        # f64 from its dst whitelist. Same-type identity above still works.
        src_ty = type(self)
        if src_ty.dtype == "f64" or getattr(dtype, "dtype", None) == "f64":
            raise TypeError(
                f"Numeric.to does not support f64 (storage-only Float64); got {src_ty.__name__} -> {dtype.__name__}"
            )
        bf16_cast = _is_bf16_f32_cast(src_ty, dtype)
        if isinstance(self.value, (bool, int, float)):
            if round_mode is not None and type(self).is_float:
                # Fold with the SAME rounding the instruction would apply, so a
                # literal and a runtime value do not disagree.
                from ..params import ScalarRoundMode

                if round_mode is ScalarRoundMode.ODD:
                    return dtype(_round_f32_to_f16_odd(float(self.value)))
                if dtype.is_integer:
                    source_value = _round_host_float_to_dtype(float(self.value), src_ty)
                    return dtype(_round_host_float(source_value, round_mode))
            return dtype(self, loc=loc)
        src = self.ir_value(loc=loc)
        dst_ty = _scalar_mlir_type(dtype)
        if str(src.type) == str(dst_ty):
            return dtype(src)
        if bf16_cast or (dtype is Float32 and src_ty in _BYTE_ENCODED_SCALAR_DTYPES):
            from ..runtime import _in_simt_vec_func

            if not _in_simt_vec_func():
                if src_ty in _BYTE_ENCODED_SCALAR_DTYPES:
                    src = mlir_ir.Operation.create(
                        "tla.scalar_storage_byte",
                        operands=[src],
                        results=[mlir_ir.IntegerType.get_signless(8)],
                        loc=loc,
                    ).results[0]
                return dtype(_emit_low_precision_scalar_cast(src, src_ty, dst_ty, loc))
        if src_ty.is_integer and dtype.is_integer:
            if dtype.width == src_ty.width:
                return self.bitcast(dtype, loc=loc)
            cast_name = (
                ("arith.extui" if not src_ty.signed else "arith.extsi")
                if dtype.width > src_ty.width
                else "arith.trunci"
            )
            result = _emit_scalar_cast(cast_name, src, dst_ty, loc)
            return dtype(result)
        if src_ty.is_float and dtype.is_float:
            mode = _scalar_round_cast_mode_table().get(round_mode)
            if mode is not None:
                result = mlir_ir.Operation.create(
                    "tla.scalar_round_cast",
                    operands=[src],
                    results=[dst_ty],
                    attributes={"mode": mlir_ir.StringAttr.get(mode)},
                    loc=loc,
                ).results[0]
                return dtype(result)
            cast_name = "arith.extf" if dtype.width > src_ty.width else "arith.truncf"
            result = _emit_scalar_cast(cast_name, src, dst_ty, loc)
            return dtype(result)
        if src_ty.is_integer and dtype.is_float:
            cast_name = "arith.uitofp" if not src_ty.signed else "arith.sitofp"
            result = _emit_scalar_cast(cast_name, src, dst_ty, loc)
            return dtype(result)
        if src_ty.is_float and dtype.is_integer:
            mode = _scalar_round_cast_mode_table().get(round_mode)
            if mode is not None:
                result = mlir_ir.Operation.create(
                    "tla.scalar_round_cast",
                    operands=[src],
                    results=[dst_ty],
                    attributes={"mode": mlir_ir.StringAttr.get(mode)},
                    loc=loc,
                ).results[0]
                return dtype(result)
            cast_name = "arith.fptoui" if not dtype.signed else "arith.fptosi"
            result = _emit_scalar_cast(cast_name, src, dst_ty, loc)
            return dtype(result)
        raise TypeError(f"unsupported Numeric.to({dtype.__name__}) from {type(self).__name__}")

    @dsl_user_op
    def bitcast(
        self,
        dtype: type["Numeric"],
        *,
        loc: mlir_ir.Location | None = None,
    ) -> "Numeric":
        """Directory: Scalar Compute

        Description:
            Reinterpret the bit pattern of a scalar `Numeric` as another
            concrete type of the **same bit width** (no numeric conversion).

            Parameters:
            - `dtype` (`type[Numeric]`): Concrete same-width target type.
              Required.

            Constraints:
            - Prefer calling inside a `@tla.kernel` body.
            - `dtype` must be a concrete `Numeric` with the same bit width as
              the source; otherwise raises `TypeError` / `ValueError`.
            - Same-type bitcast is a no-op and returns `self`.

            Example:
            ```python
            bits = tla.Float32(1.0).bitcast(tla.Int32)
            ```
        """
        if not isinstance(dtype, NumericMeta) or dtype.is_abstract:
            raise TypeError(f"bitcast dtype must be a concrete Numeric type, got {dtype!r}")
        if dtype is type(self):
            return self
        if dtype.width != type(self).width:
            raise ValueError(
                f"bitcast requires same bit width: {type(self).__name__}({type(self).width}) "
                f"vs {dtype.__name__}({dtype.width})"
            )
        src = self.ir_value(loc=loc)
        return dtype(_emit_arith_cast("arith.bitcast", src, _scalar_mlir_type(dtype), loc))

    def __repr__(self) -> str:
        if isinstance(self.value, mlir_ir.Value):
            return f"{type(self).__name__}(<{self.value.type}>)"
        return f"{type(self).__name__}({self.value!r})"

    def __int__(self) -> int:
        if isinstance(self.value, (int, float, bool)):
            return int(self.value)
        raise TypeError(f"{type(self).__name__} SSA cannot be converted to Python int")

    def __index__(self) -> int:
        if isinstance(self.value, int) and not isinstance(self.value, bool):
            return int(self.value)
        raise TypeError(f"{type(self).__name__} SSA cannot be used as a Python index")

    def __bool__(self) -> bool:
        # ``__bool__``: static host values only.
        if isinstance(self.value, (int, float, bool)):
            return bool(self.value)
        raise TypeError(
            f"{type(self).__name__} SSA cannot be converted to Python bool; use explicit comparison in the DSL"
        )

    def __get_mlir_types__(self, context: mlir_ir.Context | None = None) -> list[mlir_ir.Type]:
        ctx = context
        if ctx is None:
            ctx = mlir_ir.Context.current
        with ctx:
            return [type(self).mlir_type()]

    def __c_pointers__(self) -> list[int]:
        # Base stub; concrete packing lives on IntegerMeta / Float* subclasses.
        raise ValueError(
            "only support built-in types: bool, (u)int{8, 16, 32, 64}, "
            f"float{{16, 32, 64}}, bf16, index; got {type(self).__name__}"
        )

    __add__ = _binary_method("Numeric", "__add__", operator.add)
    __radd__ = _binary_method("Numeric", "__radd__", operator.add)
    __sub__ = _binary_method("Numeric", "__sub__", operator.sub)
    __rsub__ = _binary_method("Numeric", "__rsub__", operator.sub, flip=True)
    __mul__ = _binary_method("Numeric", "__mul__", operator.mul)
    __rmul__ = _binary_method("Numeric", "__rmul__", operator.mul)
    __truediv__ = _binary_method("Numeric", "__truediv__", operator.truediv)
    __rtruediv__ = _binary_method("Numeric", "__rtruediv__", operator.truediv, flip=True)
    __floordiv__ = _binary_method("Numeric", "__floordiv__", operator.floordiv)
    __rfloordiv__ = _binary_method("Numeric", "__rfloordiv__", operator.floordiv, flip=True)
    __mod__ = _binary_method("Numeric", "__mod__", operator.mod)
    __rmod__ = _binary_method("Numeric", "__rmod__", operator.mod, flip=True)

    @dsl_user_op
    def __neg__(self, *, loc: mlir_ir.Location | None = None) -> "Numeric":
        if isinstance(self.value, (int, float, bool)):
            return type(self)(-self.value)
        if _current_frontend_state() is None:
            raise RuntimeError("Numeric.__neg__ on SSA requires frontend context")
        v = self.ir_value(loc=loc)
        if type(self).is_float:
            result = mlir_ir.Operation.create("arith.negf", operands=[v], results=[v.type], loc=loc).results[0]
        else:
            zero = type(self)(0).ir_value(loc=loc)
            result = mlir_ir.Operation.create("arith.subi", operands=[zero, v], results=[v.type], loc=loc).results[0]
        return type(self)(result)

    @dsl_user_op
    def __abs__(self, *, loc: mlir_ir.Location | None = None) -> "Numeric":
        if type(self).is_integer and not type(self).signed:
            return self
        if isinstance(self.value, (int, float, bool)):
            return type(self)(abs(self.value))
        if _current_frontend_state() is None:
            raise RuntimeError("Numeric.__abs__ on SSA requires frontend context")
        v = self.ir_value(loc=loc)
        if type(self).is_float:
            from ..runtime import _in_simt_vec_func

            name = "tla.simt_abs" if _in_simt_vec_func() else "math.absf"
            result = mlir_ir.Operation.create(name, operands=[v], results=[v.type], loc=loc).results[0]
        else:
            result = mlir_ir.Operation.create("math.absi", operands=[v], results=[v.type], loc=loc).results[0]
        return type(self)(result)

    # Type mismatches must raise here; returning NotImplemented would let Python
    # silently fall back to identity comparison for ``==`` and ``!=``.
    __eq__ = _binary_method("Numeric", "__eq__", operator.eq, comparison=True)
    __ne__ = _binary_method("Numeric", "__ne__", operator.ne, comparison=True)
    __lt__ = _binary_method("Numeric", "__lt__", operator.lt, comparison=True)
    __le__ = _binary_method("Numeric", "__le__", operator.le, comparison=True)
    __gt__ = _binary_method("Numeric", "__gt__", operator.gt, comparison=True)
    __ge__ = _binary_method("Numeric", "__ge__", operator.ge, comparison=True)
    __pow__ = _binary_method("Numeric", "__pow__", operator.pow)
    __rpow__ = _binary_method("Numeric", "__rpow__", operator.pow, flip=True)

    @staticmethod
    def _from_python_value(value: Any) -> "Numeric":
        """Map Python / MLIR scalar to a concrete Numeric."""
        if isinstance(value, Numeric):
            return value
        if isinstance(value, bool):
            return Bool(value)
        if isinstance(value, int):
            if (value <= 2147483647) and (value >= -2147483648):
                return Int32(value)
            return Int64(value)
        if isinstance(value, float):
            return Float32(value)
        if isinstance(value, mlir_ir.Value):
            # Ascend IR may still emit MLIR ``index`` (layout leaves).
            # ``from_mlir_type`` maps index → Int32 and ``Numeric.__init__``
            # emits ``arith.index_cast``.
            return Numeric.from_mlir_type(value.type)(value)
        raise ValueError(f"unable to convert {value} in type {type(value)} to Numeric")


def as_numeric(obj: Any) -> Numeric:
    """Directory: Scalar Compute

    Description:
        Convert a Python scalar to a CATLASS Python `Numeric`.

        Parameters:
        - `obj` (`bool | int | float | Numeric`): Python scalar or an existing
          `Numeric`. Required.

        Constraints:
        - Prefer calling inside a `@tla.kernel` body when the result is used
          as runtime state (rebound under control flow, loop bounds, etc.).
        - An existing `Numeric` is returned unchanged. Python `bool` maps
          to `Bool` and `float` maps to `Float32`. Python `int` maps to `Int32`
          within the signed 32-bit range and to `Int64` otherwise.
        - User-defined objects and non-scalar containers are not accepted;
          conversion failure raises `ValueError`.

        Example:
        ```python
        @tla.kernel
        def kernel(limit: int) -> None:
            index = tla.as_numeric(0)
            if limit > 0:
                index = index + 1
            tla.make_coord(index, 0)
        ```
    """
    return Numeric._from_python_value(obj)


class Integer(Numeric, metaclass=IntegerMeta, width=32, mlir_type=_mlir_i(32), is_abstract=True):
    """Abstract integer numeric family."""

    @dsl_user_op
    def __invert__(self, *, loc: mlir_ir.Location | None = None) -> "Integer":
        """Directory: Scalar Compute

        Description:
            Bitwise NOT of an integer `Numeric`: write `~Integer`.

        Parameters:
        - None. Use the unary `~` operator on a concrete integer `Numeric`.

        Constraints:
        - Prefer calling inside a `@tla.kernel` body.
        - Receiver must be a concrete integer `Numeric`.

        Example:
        ```python
        @tla.kernel
        def kernel() -> None:
            flags = ~tla.Int32(0)
            tla.make_coord(flags, 0)
        ```
        """
        cls = typing_cast(type[Integer], type(self))
        if isinstance(self.value, (int, bool)):
            return cls(~int(self.value))
        if _current_frontend_state() is None:
            raise RuntimeError("Integer.__invert__ on SSA requires frontend context")
        v = self.ir_value(loc=loc)
        ones = cls(-1).ir_value(loc=loc)
        result = mlir_ir.Operation.create("arith.xori", operands=[v, ones], results=[v.type], loc=loc).results[0]
        return cls(result)

    __lshift__ = _binary_method("Integer", "__lshift__", operator.lshift)
    __rlshift__ = _reflected_shift_method("__rlshift__", "__lshift__", "left")
    __rshift__ = _binary_method("Integer", "__rshift__", operator.rshift)
    __rrshift__ = _reflected_shift_method("__rrshift__", "__rshift__", "right")
    __and__ = _binary_method("Integer", "__and__", operator.and_)
    __rand__ = _reflected_method("Integer", "__rand__", "__and__")
    __or__ = _binary_method("Integer", "__or__", operator.or_)
    __ror__ = _reflected_method("Integer", "__ror__", "__or__")
    __xor__ = _binary_method("Integer", "__xor__", operator.xor)
    __rxor__ = _reflected_method("Integer", "__rxor__", "__xor__")


class Float(Numeric, metaclass=FloatMeta, width=32, mlir_type=_mlir_f32, is_abstract=True):
    """Abstract floating-point numeric family."""

    _encode_host_bits: ClassVar[Callable[[float], int]]

    @classmethod
    def _host_bits(cls, value: float) -> int:
        bits = _signaling_nan_bits(cls.dtype, value)
        return cls._encode_host_bits(value) if bits is None else bits

    @dsl_user_op
    def sqrt(self, *, loc: mlir_ir.Location | None = None) -> "Float":
        """Directory: Scalar Compute

        Description:
            Square root of a scalar float.

            Parameters:
            - (none besides `self`)

            Constraints:
            - Must be called inside a `@tla.kernel` body for device values.
            - Outside `mode="simt"`, only `Float32` is supported (`Float16` /
              `BFloat16` raise `TypeError`); convert with `.to(tla.Float32)`
              first, or call from `tla.vec.func(mode="simt")`.

            Example:
            ```python
            @tla.kernel
            def kernel() -> None:
                r = tla.Float32(4.0).sqrt()
                tla.make_coord(r.to(tla.Int32), 0)
            ```
        """
        if isinstance(self.value, (int, float, bool)):
            return type(self)(math.sqrt(float(self.value)))
        if _current_frontend_state() is None:
            raise RuntimeError("Float.sqrt on SSA requires frontend context")
        from ..runtime import _in_simt_vec_func

        in_simt = _in_simt_vec_func()
        # Outside a SIMT region this is math.sqrt, which the backend selects
        # only for f32 -- f16 and bf16 come back as "Cannot select: fsqrt" from
        # inside the compiler. Reject them here so the message names the kernel.
        if not in_simt and type(self).width != 32:
            raise TypeError(
                f"sqrt on a scalar outside a SIMT region requires Float32; got "
                f"{type(self).__name__}. Convert first with .to(tla.Float32), "
                "or use a tla.vec.func(mode='simt') region"
            )
        v = self.ir_value(loc=loc)
        name = "tla.simt_sqrt" if in_simt else "math.sqrt"
        result = mlir_ir.Operation.create(name, operands=[v], results=[v.type], loc=loc).results[0]
        return type(self)(result)

    @dsl_user_op
    def floor(self, *, loc: mlir_ir.Location | None = None) -> "Float":
        """Directory: Scalar Compute

        Description:
            Round a scalar float toward negative infinity.

            Parameters:
            - (none besides `self`)

            Constraints:
            - Must be called inside a `@tla.kernel` body.
            - For a runtime scalar, only supported inside
              `tla.vec.func(mode="simt")` (f16/f32/bf16); calling it outside
              this region raises `TypeError`.
            - Float constants of f16/f32/bf16 are converted to the declared
              element type first, then rounded with Python `math.floor()`;
              NaN and +/-Inf are returned unchanged, and `-0.0` returns `+0.0`.
            - Other float types (e.g. `Float64`) raise `TypeError` for both
              runtime scalars and constants.

            Example:
            ```python
            with tla.vec.func(mode="simt", thread_block_dim=64):
                tid, _, _ = tla.arch.thread_idx()
                out[tid] = tla.Float32(-1.5).floor()
            ```
        """
        if type(self).dtype not in ("f16", "f32", "bf16"):
            raise TypeError(f"floor requires f16, f32, or bf16 element type, got {type(self).dtype}")
        if isinstance(self.value, (int, float, bool)):
            # Fold at the declared precision so a literal and the materialized
            # device constant agree (e.g. BFloat16(9.99) is already 10.0).
            value = _round_host_float_to_dtype(float(self.value), type(self))
            if not math.isfinite(value):
                return type(self)(value)
            return type(self)(math.floor(value))
        if _current_frontend_state() is None:
            raise RuntimeError("Float.floor on SSA requires frontend context")
        from ..runtime import _in_simt_vec_func

        if not _in_simt_vec_func():
            raise TypeError(
                "floor on a scalar is only available inside a "
                "tla.vec.func(mode='simt'); got "
                f"{type(self).__name__}. Use a SIMT region, or pass a "
                "VectorSSA for the whole-vector form"
            )
        v = self.ir_value(loc=loc)
        result = mlir_ir.Operation.create("tla.simt_floor", operands=[v], results=[v.type], loc=loc).results[0]
        return type(self)(result)

    @dsl_user_op
    def trunc(self, *, loc: mlir_ir.Location | None = None) -> "Float":
        """Directory: Scalar Compute

        Description:
            Round a scalar float toward zero.

            Same operation as `tla.math.trunc` (also callable as
            `tla.trunc`; both are the same function object), applied to a
            scalar value.

            Parameters:
            - (none besides `self`)

            Constraints:
            - Must be called inside a `@tla.kernel` body for runtime values.
            - Only `Float16`, `Float32` and `BFloat16` are supported; other
              float types raise `TypeError`.
            - The runtime form is supported only inside
              `tla.vec.func(mode="simt")`. Calling it outside a SIMT region
              is rejected: a direct call raises `TypeError`, while compiling
              a kernel reports the failure as `UnsupportedExecutionLowering`.
            - A float constant folds at compile time: the value is first
              materialized at the declared type's precision (`BFloat16(1.999)`
              becomes `2.0`), then rounded toward zero. `1.7` folds to `1.0`,
              `-1.3` to `-1.0`, `0.25` and `-0.25` to `0.0`. A zero result is
              `+0.0`, so `-0.0` and `-0.5` fold to `+0.0`. NaN returns NaN,
              `+Inf` returns `+Inf`, and `-Inf` returns `-Inf`. Constant folding
              uses the default non-saturating special-value behavior; the
              global float saturation setting applies to runtime values only.
            - For runtime values, a result that rounds to zero is `+0.0`. f32
              keeps NaN, `+Inf` and `-Inf` unchanged. f16/bf16 follow the
              global float saturation setting: with saturation enabled, NaN
              returns `0`, `+Inf` returns the largest finite value, and `-Inf`
              returns the most negative finite value; with saturation disabled
              (the default), NaN returns NaN, `+Inf` returns `+Inf`, and `-Inf`
              returns `-Inf`.

            Example:
            ```python
            with tla.vec.func(mode="simt", thread_block_dim=64):
                tid, _, _ = tla.arch.thread_idx()
                out[tid] = tla.Float32(1.7).trunc()
            ```
        """
        if type(self).dtype not in ("f16", "f32", "bf16"):
            raise TypeError(f"trunc requires f16, f32, or bf16 element type, got {type(self).dtype}")
        if isinstance(self.value, (int, float, bool)):
            # Materialize at the declared precision first: the device rounds
            # the literal as encoded in its own type (Float16(0.99995) is 1.0),
            # so folding the raw Python value would disagree with the device.
            value = _round_host_float_to_dtype(float(self.value), type(self))
            if not math.isfinite(value):
                return type(self)(value)
            from ..params import ScalarRoundMode

            return type(self)(_round_host_float(value, ScalarRoundMode.TRUNC))
        if _current_frontend_state() is None:
            raise RuntimeError("Float.trunc on SSA requires frontend context")
        from ..runtime import _in_simt_vec_func

        if not _in_simt_vec_func():
            raise TypeError(
                "trunc on a scalar is only available inside a "
                "tla.vec.func(mode='simt'); got "
                f"{type(self).__name__}. Use a SIMT region, or pass a "
                "VectorSSA for the whole-vector form"
            )
        v = self.ir_value(loc=loc)
        result = mlir_ir.Operation.create("tla.simt_trunc", operands=[v], results=[v.type], loc=loc).results[0]
        return type(self)(result)

    @dsl_user_op
    def roundeven(self, *, loc: mlir_ir.Location | None = None) -> "Float":
        """Directory: Scalar Compute

        Description:
            Round a scalar float to the nearest integer, ties to even.

            Same operation as `tla.math.roundeven` (also callable as
            `tla.roundeven`; both are the same function object), applied to a
            scalar value.

            Parameters:
            - (none besides `self`)

            Constraints:
            - Must be called inside a `@tla.kernel` body for runtime values.
            - Only `Float16`, `Float32` and `BFloat16` are supported; other
              float types raise `TypeError`.
            - The runtime form is supported only inside
              `tla.vec.func(mode="simt")`. Calling it outside a SIMT region
              is rejected: a direct call raises `TypeError`, while compiling
              a kernel reports the failure as `UnsupportedExecutionLowering`.
            - A float constant folds at compile time: the value is first
              materialized at the declared type's precision (`Float16(1.4999)`
              becomes `1.5`), then rounded to nearest with ties to even. A zero
              result is `+0.0`, so `-0.0` and `-0.5` fold to `+0.0`. NaN
              returns NaN, `+Inf` returns `+Inf`, and `-Inf` returns `-Inf`.
              Constant folding uses the default non-saturating special-value
              behavior; the global float saturation setting applies to runtime
              values only.
            - For runtime values, a result that rounds to zero is `+0.0`. f32
              keeps NaN, `+Inf` and `-Inf` unchanged. f16/bf16 follow the
              global float saturation setting: with saturation enabled, NaN
              returns `0`, `+Inf` returns the largest finite value, and `-Inf`
              returns the most negative finite value; with saturation disabled
              (the default), NaN returns NaN, `+Inf` returns `+Inf`, and `-Inf`
              returns `-Inf`.

            Example:
            ```python
            with tla.vec.func(mode="simt", thread_block_dim=64):
                tid, _, _ = tla.arch.thread_idx()
                out[tid] = tla.Float32(1.5).roundeven()
            ```
        """
        if type(self).dtype not in ("f16", "f32", "bf16"):
            raise TypeError(f"roundeven requires f16, f32, or bf16 element type, got {type(self).dtype}")
        if isinstance(self.value, (int, float, bool)):
            # Materialize at the declared precision first: the device rounds the
            # literal as encoded in its own type (Float16(1.4999) is 1.5), so
            # folding the raw Python value would disagree with the instruction.
            value = _round_host_float_to_dtype(float(self.value), type(self))
            return type(self)(value if not math.isfinite(value) else round(value))
        if _current_frontend_state() is None:
            raise RuntimeError("Float.roundeven on SSA requires frontend context")
        from ..runtime import _in_simt_vec_func

        if not _in_simt_vec_func():
            raise TypeError(
                "roundeven on a scalar is only available inside a "
                "tla.vec.func(mode='simt'); got "
                f"{type(self).__name__}. Use a SIMT region, or pass a "
                "VectorSSA for the whole-vector form"
            )
        v = self.ir_value(loc=loc)
        result = mlir_ir.Operation.create("tla.simt_roundeven", operands=[v], results=[v.type], loc=loc).results[0]
        return type(self)(result)

    @dsl_user_op
    def round(self, *, loc: mlir_ir.Location | None = None) -> "Float":
        """Directory: Scalar Compute

        Description:
            Round a scalar float to the nearest integer, with midpoints rounded
            away from zero.

            Same operation as `tla.math.round` (also callable as `tla.round`;
            both are the same function object), applied to a scalar value.

            Parameters:
            - (none besides `self`)

            Constraints:
            - Must be called inside a `@tla.kernel` body for runtime values.
            - Only `Float16`, `Float32` and `BFloat16` are supported; other
              float types raise `TypeError`.
            - The runtime form is supported only inside
              `tla.vec.func(mode="simt")`. Calling it outside a SIMT region
              is rejected: a direct call raises `TypeError`, while compiling
              a kernel reports the failure as `UnsupportedExecutionLowering`.
            - A float constant folds at compile time: the value is first
              materialized at the declared type's precision (`Float16(0.4999)`
              becomes `0.5`), then rounded to the nearest integer with
              midpoints away from zero (`0.5` becomes `1`, `-0.5` becomes `-1`,
              `2.5` becomes `3`, `-2.5` becomes `-3`). A zero result is `+0.0`,
              so `-0.0` and `-0.4` fold to `+0.0`. NaN returns NaN, `+Inf`
              returns `+Inf`, and `-Inf` returns `-Inf`. Constant folding
              uses the default non-saturating special-value behavior; the
              global float saturation setting applies to runtime values only.
            - For runtime values, a result that rounds to zero is `+0.0`. f32
              keeps NaN, `+Inf` and `-Inf` unchanged. f16/bf16 follow the
              global float saturation setting: with saturation enabled, NaN
              returns `0`, `+Inf` returns the largest finite value, and `-Inf`
              returns the most negative finite value; with saturation disabled
              (the default), NaN returns NaN, `+Inf` returns `+Inf`, and `-Inf`
              returns `-Inf`.

            Example:
            ```python
            with tla.vec.func(mode="simt", thread_block_dim=64):
                tid, _, _ = tla.arch.thread_idx()
                out[tid] = tla.Float32(0.5).round()
            ```
        """
        if type(self).dtype not in ("f16", "f32", "bf16"):
            raise TypeError(f"round requires f16, f32, or bf16 element type, got {type(self).dtype}")
        if isinstance(self.value, (int, float, bool)):
            # Materialize at the declared precision first: the device rounds the
            # literal as encoded in its own type (Float16(0.4999) is 0.5), so
            # folding the raw Python value would disagree with the instruction.
            value = _round_host_float_to_dtype(float(self.value), type(self))
            if not math.isfinite(value):
                return type(self)(value)
            from ..params import ScalarRoundMode

            # Midpoints go away from zero; Python round() goes to even.
            return type(self)(_round_host_float(value, ScalarRoundMode.NEAREST_AWAY))
        if _current_frontend_state() is None:
            raise RuntimeError("Float.round on SSA requires frontend context")
        from ..runtime import _in_simt_vec_func

        if not _in_simt_vec_func():
            raise TypeError(
                "round on a scalar is only available inside a "
                "tla.vec.func(mode='simt'); got "
                f"{type(self).__name__}. Use a SIMT region, or pass a "
                "VectorSSA for the whole-vector form"
            )
        v = self.ir_value(loc=loc)
        result = mlir_ir.Operation.create("tla.simt_round", operands=[v], results=[v.type], loc=loc).results[0]
        return type(self)(result)

    def __c_pointers__(self) -> list[int]:
        cls = type(self)
        if isinstance(self.value, mlir_ir.Value):
            raise TypeError(f"{cls.__name__} SSA value cannot provide host __c_pointers__")
        return [cls._host_bits(float(self.value))]


class Bool(
    Integer,
    metaclass=IntegerMeta,
    width=1,
    dtype="i1",
    signed=False,
    mlir_type=_mlir_i(1),
):
    # ``signed=False``: a Bool is a 0/1 truth value. Widening must zero-extend so
    # ``Bool(True).to(Int8)`` == 1 (``arith.extui``), not -1 (``arith.extsi``);
    # unsigned targets like UInt8/UInt16 are also reachable this way.
    pass


class Int8(
    Integer,
    metaclass=IntegerMeta,
    width=8,
    dtype="i8",
    signed=True,
    mlir_type=_mlir_i(8),
):
    pass


class Int16(
    Integer,
    metaclass=IntegerMeta,
    width=16,
    dtype="i16",
    signed=True,
    mlir_type=_mlir_i(16),
):
    pass


class Int32(
    Integer,
    metaclass=IntegerMeta,
    width=32,
    dtype="i32",
    signed=True,
    mlir_type=_mlir_i(32),
):
    pass


class Int64(
    Integer,
    metaclass=IntegerMeta,
    width=64,
    dtype="i64",
    signed=True,
    mlir_type=_mlir_i(64),
):
    pass


class UInt8(
    Integer,
    metaclass=IntegerMeta,
    width=8,
    dtype="u8",
    signed=False,
    mlir_type=_mlir_i(8, unsigned=True),
):
    pass


class UInt16(
    Integer,
    metaclass=IntegerMeta,
    width=16,
    dtype="u16",
    signed=False,
    mlir_type=_mlir_i(16, unsigned=True),
):
    pass


class UInt32(
    Integer,
    metaclass=IntegerMeta,
    width=32,
    dtype="u32",
    signed=False,
    mlir_type=_mlir_i(32, unsigned=True),
):
    pass


class UInt64(
    Integer,
    metaclass=IntegerMeta,
    width=64,
    dtype="u64",
    signed=False,
    mlir_type=_mlir_i(64, unsigned=True),
):
    pass


class Int4x2(
    Integer,
    metaclass=IntegerMeta,
    width=8,
    dtype="i4x2",
    signed=True,
    mlir_type=_mlir_i4x2,
):
    """One byte holding two signed int4 values, low nibble first.

    Vector lane counts and memory offsets count packed pairs. This is a
    register/storage encoding, not a scalar numeric value.
    """

    pass


class Float16(Float, metaclass=FloatMeta, width=16, dtype="f16", mlir_type=_mlir_f16):
    @staticmethod
    def _encode_host_bits(value: float) -> int:
        f16_val = np.float16(value)
        return int(f16_val.view(np.uint16))


class BFloat16(Float, metaclass=FloatMeta, width=16, dtype="bf16", mlir_type=_mlir_bf16):
    @staticmethod
    def _encode_host_bits(value: float) -> int:
        bits = Float32._encode_host_bits(value)
        if (bits & 0x7F800000) == 0x7F800000:
            return bits >> 16
        if (bits & 0xFFFF) == 0x8000:
            # A rounded f32 midpoint can hide which side the Python float came from.
            midpoint = struct.unpack("f", struct.pack("I", bits))[0]
            if value != midpoint:
                return (bits >> 16) + int(abs(value) > abs(midpoint))
        return _round_f32_encoding_to_bf16(bits)


class Float32(Float, metaclass=FloatMeta, width=32, dtype="f32", mlir_type=_mlir_f32):
    @staticmethod
    def _encode_host_bits(value: float) -> int:
        return struct.unpack("I", struct.pack("f", float(value)))[0]


class Float64(Float, metaclass=FloatMeta, width=64, dtype="f64", mlir_type=_mlir_f64):
    """IEEE-754 binary64 storage type for flat VectorLayout GM→L1 staging.

    Not a compute element: ``Numeric.to`` / AVE / ``tla.cast`` all refuse ``f64``.
    """

    @staticmethod
    def _encode_host_bits(value: float) -> int:
        # Host pointer / IntegerAttr slots are signed int64. Fold the unsigned
        # IEEE bit pattern into that range (same spelling as unsigned i64 above).
        bits = struct.unpack("Q", struct.pack("d", float(value)))[0]
        if bits >= 1 << 63:
            bits -= 1 << 64
        return bits


class _ComplexScalar(Numeric, is_abstract=True):
    _component_type: ClassVar[type[Float]]
    _scf_value_count: ClassVar[int] = 2

    def __new__(cls, real: Float | int | float, imag: Float | int | float) -> Any:
        return super().__new__(cls, real)

    def __init__(self, real: Float | int | float, imag: Float | int | float) -> None:
        component_type = self._component_type
        for component in (real, imag):
            if not isinstance(component, component_type) and type(component) not in (int, float):
                raise TypeError(f"{type(self).__name__} components require {component_type.__name__} or a real literal")
        self.value = (component_type(real), component_type(imag))

    def __extract_mlir_values__(self) -> tuple[mlir_ir.Value, ...]:
        real, imag = self.value
        return real.ir_value(), imag.ir_value()

    def __new_from_mlir_values__(self, values: list[mlir_ir.Value] | tuple[mlir_ir.Value, ...]) -> Numeric:
        if len(values) != 2:
            raise TypeError(f"Complex scalar expects 2 MLIR values after dynamic if, got {len(values)}")
        real, imag = values
        component_type = self._component_type
        return type(self)(component_type(real), component_type(imag))

    def ir_value(self, *, loc: mlir_ir.Location | None = None) -> mlir_ir.Value:
        raise TypeError("complex scalars are supported as operands of SIMD vector addition")


class ComplexFloat16(
    _ComplexScalar, width=32, dtype="complex<f16>", mlir_type=lambda: mlir_ir.ComplexType.get(_mlir_f16())
):
    """Interleaved real and imaginary Float16 components."""

    _component_type = Float16


class ComplexFloat32(
    _ComplexScalar, width=64, dtype="complex<f32>", mlir_type=lambda: mlir_ir.ComplexType.get(_mlir_f32())
):
    """Interleaved real and imaginary Float32 components."""

    _component_type = Float32


class Float8E4M3FN(Float, metaclass=FloatMeta, width=8, dtype="f8e4m3fn", mlir_type=_mlir_f8e4m3fn):
    """OCP E4M3 with finite-only encoding, the cube's 8-bit float operand format.

    Named for MLIR's ``Float8E4M3FN``, which is the type this maps to. MLIR also
    has a plain ``Float8E4M3`` -- a *different* format, with infinities and
    several NaN encodings -- that the cube does not implement, so the ``FN``
    suffix is load-bearing rather than decoration.
    """


class Float8E5M2(Float, metaclass=FloatMeta, width=8, dtype="f8e5m2", mlir_type=_mlir_f8e5m2):
    """OCP E5M2, the wider-exponent 8-bit float operand format."""


class HiFloat8(Float, metaclass=FloatMeta, width=8, dtype="hif8", mlir_type=_mlir_hif8):
    """HiF8 encoding; use SIMD conversion to Float32 for arithmetic."""


class Float4E2M1x2(Numeric, metaclass=NumericMeta, width=8, dtype="f4e2m1x2", mlir_type=_mlir_f4e2m1x2):
    """A byte containing two E2M1 values, low nibble first.

    Vector lane counts and memory offsets count packed pairs. This is a
    register/storage encoding, not a scalar numeric value or the logical
    4-bit ``Float4E2M1`` Tensor/Cube element type.
    """


class Float4E1M2x2(Numeric, metaclass=NumericMeta, width=8, dtype="f4e1m2x2", mlir_type=_mlir_f4e1m2x2):
    """A byte containing two E1M2 values, low nibble first.

    Like Float4E2M1x2, shapes and offsets count pairs, not 4-bit elements.
    """


_BYTE_ENCODED_SCALAR_DTYPES = (HiFloat8, Float4E1M2x2, Float4E2M1x2)


class Float4E2M1(Float, metaclass=FloatMeta, width=4, dtype="f4e2m1", mlir_type=_mlir_f4e2m1):
    """OCP MXFP4: packed 4-bit float, 2-bit exponent / 1-bit mantissa.

    Storage stays byte-addressable -- a tile of these is buffered as i8 with
    half as many elements -- but that is a lowering detail, not something a
    kernel says. What the kernel writes is the format, and the format is what
    selects the cube's mad_mx variant.

    Microscaling-only: the cube has no plain fp4 route, so a tile of these must
    be loaded by ``tla.copy(..., scale=...)`` and matmul'd with ``tla.mmad_mx``.
    """


class Float4E1M2(Float, metaclass=FloatMeta, width=4, dtype="f4e1m2", mlir_type=_mlir_f4e1m2):
    """Packed 4-bit float, 1-bit exponent / 2-bit mantissa.

    The same width as [`Float4E2M1`] and a different format; the two are told
    apart by type, and may be mixed across the two matmul operands.
    """


class Float8E8M0(Float, metaclass=FloatMeta, width=8, dtype="f8e8m0", mlir_type=_mlir_f8e8m0):
    """OCP E8M0 shared exponent -- the element of a microscaling scale block.

    One per 32 elements along K. No arithmetic is ever performed on it here: it
    is handed to the cube, which applies it.
    """


class Constexpr(Generic[_T]):
    """Annotation marker for compile-time-only kernel / dataclass fields.

    Written as ``tla.Constexpr[T]``. Semantics live in the Python syntax guide
    and the ``kernel`` / ``dataclass`` Host API type tables — not a callable
    Host entry.
    """

    @classmethod
    def is_constexpr_annotation(cls, annotation: Any) -> bool:
        if annotation is cls:
            return True
        origin = get_origin(annotation)
        return origin is cls


def is_constexpr_annotation(annotation: Any) -> bool:
    """True for ``Constexpr`` / ``tla.Constexpr`` markers, including string forms.

    String annotations (``from __future__ import annotations``) like
    ``"tla.Constexpr[int]"`` are matched textually since they cannot be resolved
    without module globals here. Any qualifier is accepted — ``Constexpr``,
    ``tla.Constexpr``, ``catlass.tla.Constexpr``, or whatever alias the module
    imported it under — because an unrecognized qualifier would silently demote
    the parameter to a runtime argument.
    """
    if Constexpr.is_constexpr_annotation(annotation):
        return True
    if isinstance(annotation, str):
        compact = annotation.replace(" ", "")
        head = compact.split("[", 1)[0]
        return head == "Constexpr" or head.endswith(".Constexpr")
    return False


@runtime_checkable
class JitArgument(Protocol):
    """Protocol for objects that can be passed to JIT-compiled Tla functions."""

    def __c_pointers__(self) -> list[int]:
        raise NotImplementedError

    def __get_mlir_types__(self, context: Any | None = None) -> list[Any]:
        raise NotImplementedError

    def __extract_mlir_values__(self) -> list[Any]:
        raise NotImplementedError

    def __new_from_mlir_values__(self, values: list[Any]) -> Any:
        raise NotImplementedError


@dataclass(frozen=True)
class TypedPointer:
    """Type descriptor for a pointer element type and memory space.

    ``Pointer[dtype, space]`` returns a ``TypedPointer`` for APIs that need a
    compile-time pointer type, such as an external function ABI. It is not a
    runtime or SSA pointer value.

    Args:
        dtype: Concrete :class:`Numeric` element type.
        space: Target memory space as a
            :class:`~catlass.address_space.AddressSpace` member.
    """

    dtype: type[Numeric]
    space: AddressSpace

    def __post_init__(self) -> None:
        # Validate `dtype` and `space`
        if not isinstance(self.dtype, type) or not issubclass(self.dtype, Numeric) or not self.dtype.dtype:
            raise TypeError(f"TypedPointer dtype must be a concrete Numeric type, got {self.dtype!r}")
        if not isinstance(self.space, AddressSpace):
            raise TypeError(f"TypedPointer memory space must be AddressSpace, got {self.space!r}")

    def __repr__(self) -> str:
        return f"TypedPointer[{self.dtype}, {self.space}]"


class Pointer(ABC):
    """Abstract JIT pointer (typed ``Pointer`` protocol)."""

    def __class_getitem__(cls, args: Any) -> TypedPointer:
        if not isinstance(args, tuple) or len(args) != 2:
            raise TypeError("Pointer[...] expects (dtype, memory_space)")
        return TypedPointer(*args)

    @property
    @abstractmethod
    def dtype(self) -> Any: ...

    @property
    def value_type(self) -> Any:
        return self.dtype

    @abstractmethod
    def __get_mlir_types__(self, context: Any | None = None) -> list[Any]: ...

    @abstractmethod
    def __extract_mlir_values__(self) -> list[Any]: ...

    @abstractmethod
    def __new_from_mlir_values__(self, values: list[Any]) -> Pointer: ...


__all__ = [
    "DslType",
    "NumericMeta",
    "IntegerMeta",
    "FloatMeta",
    "Numeric",
    "Integer",
    "Float",
    "cast",
    "as_numeric",
    "Bool",
    "Int8",
    "Int16",
    "Int32",
    "Int64",
    "UInt8",
    "UInt16",
    "UInt32",
    "UInt64",
    "Float16",
    "BFloat16",
    "Float32",
    "ComplexFloat16",
    "ComplexFloat32",
    "Pointer",
    "TypedPointer",
    "Constexpr",
    "JitArgument",
]
