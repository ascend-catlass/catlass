/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

//===----------------------------------------------------------------------===//
// Per-thread (SIMT) ops: the simt_* family run inside a ``tla.vec.func``
// with ``mode = "simt"``. The arch.* queries they use live in TlaArchOps.td.
//
// Included by Dialect/Tla/IR/Tla.td, the file mlir-tblgen is run on.
//===----------------------------------------------------------------------===//

// Per-thread scalar arithmetic inside a ``tla.vec.func`` with ``mode = "simt"``.
// These are NOT the tla.add / tla.sub / ... family: those are whole-vector AVE
// operations over ``!tla.vector`` SSA carrying lane masks. Each of these is one
// thread combining one element with another, and lowers to the matching arith op
// for the element type.
class Tla_SimtBinaryOp<string mnemonic, string opSummary, string lowering>
    : Tla_Op<mnemonic, [Pure, AllTypesMatch<["lhs", "rhs", "result"]>]> {
  let summary = opSummary;
  let description = [{
    Per-thread scalar operation inside a ``tla.vec.func`` with
    ``mode = "simt"``. Lowers to }] # lowering # [{ on the element type.
  }];
  let arguments = (ins Tla_ScalarValueType:$lhs, Tla_ScalarValueType:$rhs);
  let results = (outs Tla_ScalarValueType:$result);
  let assemblyFormat = [{
    $lhs `,` $rhs attr-dict `:` type($result)
  }];
}

def Tla_SimtAddOp : Tla_SimtBinaryOp<"simt_add", "Per-thread scalar add",
    "``arith.addf`` / ``arith.addi``">;
def Tla_SimtSubOp : Tla_SimtBinaryOp<"simt_sub", "Per-thread scalar subtract",
    "``arith.subf`` / ``arith.subi``">;
def Tla_SimtMulOp : Tla_SimtBinaryOp<"simt_mul", "Per-thread scalar multiply",
    "``arith.mulf`` / ``arith.muli``">;
def Tla_SimtDivOp : Tla_SimtBinaryOp<"simt_div", "Per-thread scalar divide",
    "``arith.divf`` / ``arith.divsi``">;
def Tla_SimtPowOp : Tla_SimtBinaryOp<"simt_pow", "Per-thread scalar power",
    "``math.powf``">;

def Tla_SimtFmaType : AnyTypeOf<[F16, BF16, F32]>;

def Tla_SimtFmaOp : Tla_Op<"simt_fma", [Pure, AllTypesMatch<["x", "y", "z", "result"]>]> {
  let summary = "Per-thread fused multiply-add with one rounding";
  let arguments = (ins Tla_SimtFmaType:$x, Tla_SimtFmaType:$y, Tla_SimtFmaType:$z);
  let results = (outs Tla_SimtFmaType:$result);
  let hasVerifier = 1;
  let assemblyFormat = "$x `,` $y `,` $z attr-dict `:` type($result)";
}

def Tla_SimtRemOp : Tla_Op<"simt_rem", [Pure, AllTypesMatch<["x", "y", "result"]>]> {
  let summary = "Per-thread floating remainder with quotient truncated toward zero";
  let arguments = (ins F32:$x, F32:$y);
  let results = (outs F32:$result);
  let hasVerifier = 1;
  let assemblyFormat = "$x `,` $y attr-dict `:` type($result)";
}

def Tla_SimtMulHiOp : Tla_Op<"simt_mul_hi", [Pure, AllTypesMatch<["lhs", "rhs", "result"]>]> {
  let summary = "High half of a per-thread integer product";
  let arguments = (ins AnyTypeOf<[I32, I64]>:$lhs, AnyTypeOf<[I32, I64]>:$rhs, UnitAttr:$isUnsigned);
  let results = (outs AnyTypeOf<[I32, I64]>:$result);
  let hasVerifier = 1;
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($result)";
}

// Per-thread minimum/maximum. These are the NaN-ignoring fmin/fmax forms: given
// one NaN operand they return the other, and only both-NaN yields NaN. The
// NaN-propagating IEEE-754-2019 minimum/maximum are not available -- the
// backend cannot select `fmaximum`/`fminimum` for f32, f16 or bf16 -- so the
// result differs from torch.maximum only when an input is NaN.
def Tla_SimtMaxOp : Tla_SimtBinaryOp<"simt_max", "Per-thread scalar maximum",
    "``llvm.intr.maxnum`` for floats and ``llvm.intr.smax`` for integers">;
def Tla_SimtMinOp : Tla_SimtBinaryOp<"simt_min", "Per-thread scalar minimum",
    "``llvm.intr.minnum`` for floats and ``llvm.intr.smin`` for integers">;

def Tla_SimtCastOp : Tla_Op<"simt_cast", [Pure]> {
  let summary = "Per-thread scalar element-type conversion";
  let description = [{
    Convert a per-thread scalar to another element type inside a
    ``tla.vec.func`` with ``mode = "simt"``.

    Unlike ``tla.cast``, which converts a whole VectorSSA and carries the AVE
    cast knobs (register slot, saturation, rounding), this is a single scalar
    conversion with the target's fixed behaviour: ``truncf`` rounds to nearest
    even and ``fptosi`` truncates toward zero.

    ``kind`` names the conversion -- ``extsi``, ``extui``, ``trunci``,
    ``extf``, ``truncf``, ``sitofp``, ``uitofp``, ``fptosi``, ``fptoui`` --
    because MLIR integers are signless and the source type's signedness would
    otherwise be lost. It lowers to the ``arith`` op of the same name.
  }];
  let arguments = (ins Tla_ScalarValueType:$source, StrAttr:$kind);
  let results = (outs Tla_ScalarValueType:$result);
  let hasVerifier = 1;
  let assemblyFormat = [{
    $kind $source attr-dict `:` type($source) `to` type($result)
  }];
}

class Tla_SimtFloatPredicateOp<string mnemonic, string opSummary, Type inputType>
    : Tla_Op<mnemonic, [Pure]> {
  let summary = opSummary;
  let description = [{
    Test a scalar inside a ``tla.vec.func`` with ``mode = "simt"``. The SIMT
    bitcode helper takes the original floating-point type and returns an
    ``i1`` predicate for the current thread.
  }];
  let arguments = (ins inputType:$operand);
  let results = (outs I1:$result);
  let hasVerifier = 1;
  let assemblyFormat = "$operand attr-dict `:` type($operand)";
}

def Tla_SimtIsNanOp : Tla_SimtFloatPredicateOp<
    "simt_isnan", "Test for quiet or signaling NaN", AnyTypeOf<[F16, BF16, F32]>>;
def Tla_SimtIsInfOp : Tla_SimtFloatPredicateOp<
    "simt_isinf", "Test for positive or negative infinity", AnyTypeOf<[F16, BF16, F32]>>;
def Tla_SimtIsFiniteOp : Tla_SimtFloatPredicateOp<
    "simt_isfinite", "Test for a finite value, including signed zeros and subnormals", F32>;

def Tla_SimtWhereOp : Tla_Op<"simt_where",
    [Pure, AllTypesMatch<["x", "y", "result"]>]> {
  let summary = "Per-thread scalar select";
  let description = [{
    Per-thread select inside a ``tla.vec.func`` with ``mode = "simt"``: the
    result is ``x`` when the condition holds and ``y`` otherwise.

    Unlike ``tla.where``, which selects per lane under a ``!tla.mask_ssa``, the
    condition here is an ``i1`` produced by a comparison or a floating-point
    predicate. This is the per-thread form of ``x if cond else y``.

    Lowers to ``arith.select``.
  }];
  let arguments = (ins I1:$condition, Tla_ScalarValueType:$x,
                       Tla_ScalarValueType:$y);
  let results = (outs Tla_ScalarValueType:$result);
  let assemblyFormat = [{
    $condition `,` $x `,` $y attr-dict `:` type($result)
  }];
}

def Tla_SimtCmpOp : Tla_Op<"simt_cmp", [Pure, AllTypesMatch<["lhs", "rhs"]>]> {
  let summary = "Per-thread scalar comparison";
  let description = [{
    Compare two per-thread scalars inside a ``tla.vec.func`` with
    ``mode = "simt"``. ``mode`` is one of ``lt``, ``le``, ``gt``, ``ge``,
    ``eq``, ``ne``.

    Unlike ``tla.cmp``, which produces a per-lane ``!tla.mask_ssa`` for
    predicating whole-vector ops, this yields a plain ``i1`` for one thread, so
    it feeds ordinary control flow and selects.

    Lowers to ``arith.cmpf`` (ordered) for floats and ``arith.cmpi`` for
    integers. MLIR integers are signless, so ``isUnsigned`` records which
    comparison the source type asked for; it is ignored for floats and for
    ``eq``/``ne``.
  }];
  let arguments = (ins Tla_ScalarValueType:$lhs, Tla_ScalarValueType:$rhs,
                       StrAttr:$mode, UnitAttr:$isUnsigned);
  let results = (outs I1:$result);
  let hasVerifier = 1;
  let assemblyFormat = [{
    $mode $lhs `,` $rhs attr-dict `:` type($lhs)
  }];
}

// Most per-thread scalar math ops lower through --convert-math-to-llvm.
// Scalar math ops backed by AIV bitcode use Tla_SimtHelperUnaryOp.
// round, log2/exp2 and tanh/erf/atan also need bitcode helpers.
// floor, ceil and roundeven use regbase intrinsics. ceilh (f16), ceily (bf16)
// and ceilf (f32) map to native F2F instructions. For the floor, roundeven and
// LLVM log lowering paths, see Tla_SimtFloorOp, Tla_SimtRoundevenOp and
// Tla_SimtLogOp below.
//
// bf16 has no transcendental unit -- exp, log, sqrt and pow all fail to
// select -- so for a bf16 operand tla-vector-region-simt evaluates these in f32 and
// rounds the result back. The f32 intermediate makes them slightly more
// accurate than a native bf16 evaluation would be. simt_abs and simt_floor
// need no such promotion; they have bf16 instructions.
class Tla_SimtUnaryOp<string mnemonic, string opSummary, string lowering>
    : Tla_Op<mnemonic, [Pure, AllTypesMatch<["operand", "result"]>]> {
  let summary = opSummary;
  let description = [{
    Per-thread scalar operation inside a ``tla.vec.func`` with
    ``mode = "simt"``. Lowers to }] # lowering # [{.
  }];
  let arguments = (ins Tla_ScalarValueType:$operand);
  let results = (outs Tla_ScalarValueType:$result);
  let assemblyFormat = [{
    $operand attr-dict `:` type($result)
  }];
}

def Tla_SimtSqrtOp  : Tla_SimtUnaryOp<"simt_sqrt",  "Per-thread scalar square root",
    "``math.sqrt``">;

// floor cannot go through `math`: math.floor lowers to a libm `floorf` call that
// leaves an undefined symbol at device link. The regbase intrinsic is the
// instruction route: floorf/floorh/floory select the scalar F2F rounding form
// for f32/f16/bf16.
def Tla_SimtFloorOp : Tla_SimtUnaryOp<"simt_floor", "Per-thread scalar floor",
    "``hivm_regbaseintrins.floorf`` for f32, ``floorh`` for f16, and ``floory`` for bf16">;

def Tla_SimtCeilOp : Tla_Op<"simt_ceil", [Pure, AllTypesMatch<["operand", "result"]>]> {
  let summary = "Per-thread floating-point rounding toward positive infinity";
  let arguments = (ins AnyTypeOf<[F16, BF16, F32]>:$operand);
  let results = (outs AnyTypeOf<[F16, BF16, F32]>:$result);
  let assemblyFormat = "$operand attr-dict `:` type($result)";
  let hasVerifier = 1;
}

// trunc has no dedicated rounding intrinsic. For an operand greater than zero
// use floor, otherwise use ceil; both intrinsics select for f16, f32 and bf16.
// The comparison is false for NaN, so NaN takes ceil: f32 and non-saturating
// f16/bf16 return NaN, while saturating f16/bf16 return 0. A result that rounds
// to zero is +0.0 on this path, including -0.0 and negative fractions (the
// zero sign is not preserved).
def Tla_SimtTruncOp : Tla_SimtUnaryOp<"simt_trunc", "Per-thread scalar truncate toward zero",
    "``hivm_regbaseintrins.floorf``/``floorh``/``floory`` for positive operands and "
    "``ceilf``/``ceilh``/``ceily`` otherwise">;

// round cannot go through `math`: `math.round` leaves an undefined `roundf`
// symbol at device link. The LLVM intrinsic selects the scalar F2F rounding
// form for f32/f16/bf16 and rounds midpoints away from zero.
def Tla_SimtRoundOp : Tla_SimtUnaryOp<"simt_round", "Per-thread scalar round to nearest, ties away from zero",
    "``llvm.hivm.round.f`` for f32, ``llvm.hivm.round.h`` for f16, and ``llvm.hivm.round.y`` for bf16">;

def Tla_SimtExpOp   : Tla_SimtUnaryOp<"simt_exp",   "Per-thread scalar exponential",
    "``math.exp``">;
def Tla_SimtAbsOp   : Tla_SimtUnaryOp<"simt_abs",   "Per-thread scalar absolute value",
    "``math.absf``">;
// log is the one that cannot go through `math`: convert-hivm-to-std rewrites
// math.log into a call to the vln_1d_float vector template, which exists in
// meta_op.aiv.c220.bc but not in the c310 bitcode we link against, so the
// kernel fails at link with "undefined symbol: _mlir_ciface_vln_1d_float".
// Emitting the LLVM intrinsic directly skips that expansion and is selected
// inline, leaving no undefined symbol behind.
def Tla_SimtLogOp   : Tla_SimtUnaryOp<"simt_log",   "Per-thread scalar natural logarithm",
    "``llvm.intr.log``">;

class Tla_SimtBasedLogOp<string mnemonic, string summary>
    : Tla_SimtUnaryOp<mnemonic, summary, "a linked SIMT bitcode helper"> {
  let hasVerifier = 1;
}

def Tla_SimtLog2Op : Tla_SimtBasedLogOp<"simt_log2", "Per-thread scalar base-2 logarithm">;
def Tla_SimtLog10Op : Tla_SimtBasedLogOp<"simt_log10", "Per-thread scalar base-10 logarithm">;

// Keep the scalar unary assembly format, but restrict types to the helper ABI.
class Tla_SimtHelperUnaryOp<string mnemonic, string opSummary, Type valueType>
    : Tla_SimtUnaryOp<mnemonic, opSummary, "an AIV bitcode helper"> {
  let arguments = (ins valueType:$operand);
  let results = (outs valueType:$result);
  let hasVerifier = 1;
}

def Tla_SimtLog1pOp : Tla_SimtHelperUnaryOp<"simt_log1p", "Per-thread log(1 + x)", F32>;
def Tla_SimtRsqrtOp : Tla_SimtHelperUnaryOp<"simt_rsqrt", "Per-thread reciprocal square root",
    AnyTypeOf<[F16, BF16, F32]>>;

// Trig lowering promotes bf16 to f32 and uses native half helpers for f16 sin/cos.
def Tla_SimtSinOp : Tla_SimtHelperUnaryOp<"simt_sin", "Per-thread scalar sine",
    AnyTypeOf<[F16, BF16, F32]>>;
def Tla_SimtCosOp : Tla_SimtHelperUnaryOp<"simt_cos", "Per-thread scalar cosine",
    AnyTypeOf<[F16, BF16, F32]>>;
def Tla_SimtTanOp : Tla_SimtHelperUnaryOp<"simt_tan", "Per-thread scalar tangent", F32>;
def Tla_SimtAsinOp : Tla_SimtHelperUnaryOp<"simt_asin", "Per-thread scalar arcsine", F32>;
def Tla_SimtAcosOp : Tla_SimtHelperUnaryOp<"simt_acos", "Per-thread scalar arccosine", F32>;
def Tla_SimtAtanOp : Tla_SimtHelperUnaryOp<"simt_atan", "Per-thread scalar arctangent", F32>;
def Tla_SimtSinhOp : Tla_SimtHelperUnaryOp<"simt_sinh", "Per-thread scalar hyperbolic sine", F32>;
def Tla_SimtCoshOp : Tla_SimtHelperUnaryOp<"simt_cosh", "Per-thread scalar hyperbolic cosine", F32>;
def Tla_SimtTanhOp : Tla_SimtHelperUnaryOp<"simt_tanh", "Per-thread scalar hyperbolic tangent", F32>;
def Tla_SimtErfcOp : Tla_SimtHelperUnaryOp<"simt_erfc", "Per-thread complementary error function", F32>;
def Tla_SimtErfinvOp : Tla_SimtHelperUnaryOp<"simt_erfinv", "Per-thread inverse error function", F32>;
def Tla_SimtExpm1Op : Tla_SimtHelperUnaryOp<"simt_expm1", "Per-thread exponential minus one", F32>;

// The sign-bit test changes type: it consumes f32 and returns the sign as i32
// (0 or 1). Its helper is the Ascend C SIMT signbit(float).
def Tla_SimtSignbitOp : Tla_Op<"simt_signbit", [Pure]> {
  let summary = "Per-thread f32 sign-bit test";
  let description = [{
    Return the sign bit of a per-thread ``f32`` scalar as an ``i32``: ``1``
    when the sign bit is set, ``0`` otherwise. This is true for ``-0.0``,
    ``-inf`` and negative NaNs, and false for ``+0.0``, ``+inf`` and positive
    NaNs. Only available inside a ``tla.vec.func`` with ``mode = "simt"``.

    Lowers to the ``_mlir_ciface_tla_simt_signbit_f32`` bitcode helper, which
    calls the Ascend C SIMT ``signbit(float)`` function.
  }];
  let arguments = (ins F32:$operand);
  let results = (outs I32:$result);
  let hasVerifier = 1;
  let assemblyFormat = "$operand attr-dict `:` type($operand) `->` type($result)";
}

// Per-thread fast unsigned division / remainder. These are consumed by the
// reflected FastDivDivisor operators when they are used inside a
// ``tla.vec.func`` with ``mode = "simt"``: the (magic, shift) pair was
// precomputed outside the region on the scalar unit and is captured here, and
// the per-thread multiply-high is the SIMT ``__umulhi`` / ``__umul64hi``.
def Tla_SimtFastDivOp : Tla_Op<"simt_fast_div",
    [Pure, AllTypesMatch<["dividend", "magic", "shift", "result"]>]> {
  let summary = "Per-thread fast unsigned division";
  let description = [{
    Divide a per-thread unsigned ``dividend`` by a fixed divisor using a
    ``(magic, shift)`` pair taken from ``tla.scalar_fast_div_divisor``:

    ``quotient = (dividend + umulhi(dividend, magic)) >> shift``

    The multiplier is the SIMT ``__umulhi`` / ``__umul64hi``. ``dividend``,
    ``magic``, ``shift`` and the result share one width (``i32`` or ``i64``).
    ``tla-vector-region-simt`` lowers this to the ``_mlir_ciface_tla_simt_fast_div_*``
    bitcode helper.
  }];
  let arguments = (ins AnyTypeOf<[I32, I64]>:$dividend,
                       AnyTypeOf<[I32, I64]>:$magic,
                       AnyTypeOf<[I32, I64]>:$shift);
  let results = (outs AnyTypeOf<[I32, I64]>:$result);
  let hasVerifier = 1;
  let assemblyFormat = [{
    $dividend `,` $magic `,` $shift attr-dict `:` type($result)
  }];
}

def Tla_SimtFastModOp : Tla_Op<"simt_fast_mod",
    [Pure, AllTypesMatch<["dividend", "divisor", "magic", "shift", "result"]>]> {
  let summary = "Per-thread fast unsigned remainder";
  let description = [{
    Remainder of a per-thread unsigned ``dividend`` by a fixed ``divisor``. The
    quotient is ``(dividend + umulhi(dividend, magic)) >> shift`` and the
    remainder is ``dividend - quotient * divisor``.

    The multiplier is the SIMT ``__umulhi`` / ``__umul64hi``. All operands and
    the result share one width (``i32`` or ``i64``). ``tla-vector-region-simt``
    lowers this to the ``_mlir_ciface_tla_simt_fast_mod_*`` bitcode helper.
  }];
  let arguments = (ins AnyTypeOf<[I32, I64]>:$dividend,
                       AnyTypeOf<[I32, I64]>:$divisor,
                       AnyTypeOf<[I32, I64]>:$magic,
                       AnyTypeOf<[I32, I64]>:$shift);
  let results = (outs AnyTypeOf<[I32, I64]>:$result);
  let hasVerifier = 1;
  let assemblyFormat = [{
    $dividend `,` $divisor `,` $magic `,` $shift attr-dict `:` type($result)
  }];
}
// roundeven cannot go through `math`: hivmc has no `math.rint`, and
// `math.roundeven` is lowered by LLVM to a libm `roundevenf` call, which leaves
// an undefined symbol at device link. The regbase intrinsic is the instruction
// route: rintf/rinth/rinty select the scalar F2F rounding form for f32/f16/bf16.
def Tla_SimtRoundevenOp : Tla_SimtUnaryOp<"simt_roundeven", "Per-thread scalar round to nearest even",
    "``hivm_regbaseintrins.rintf`` for f32, ``rinth`` for f16, and ``rinty`` for bf16">;

def Tla_SimtLoadOp : Tla_Op<"simt_load", [MemoryEffects<[MemRead]>]> {
  let summary = "Per-thread tensor element read";
  let description = [{
    Read one element of a ``!tla.tensor`` from inside a ``tla.vec.func`` with
    ``mode = "simt"``: one thread, one element. The SIMT counterpart of
    ``tla.scalar_load``, which stays the general descriptor-based access.
    ``tla-vector-region-simt`` lowers this to ``memref.load`` on the outlined vector
    function's parameter, so no descriptor view is materialized.
  }];
  let arguments = (ins Tla_TensorType:$source, Variadic<Index>:$indices);
  let results = (outs Tla_ScalarValueType:$result);
  let assemblyFormat = [{
    $source `[` $indices `]` attr-dict `:` type($source) `->` type($result)
  }];
}

def Tla_SimtStoreOp : Tla_Op<"simt_store", [MemoryEffects<[MemWrite]>]> {
  let summary = "Per-thread tensor element write";
  let description = [{
    Write one element of a ``!tla.tensor`` from inside a ``tla.vec.func`` with
    ``mode = "simt"``. The SIMT counterpart of ``tla.scalar_store``; lowered by
    ``tla-vector-region-simt`` to ``memref.store`` on the outlined vector function's
    parameter.
  }];
  let arguments = (ins Tla_TensorType:$dest, Variadic<Index>:$indices,
                       Tla_ScalarValueType:$value);
  let assemblyFormat = [{
    $dest `[` $indices `]` `,` $value attr-dict `:` type($dest) `,` type($value)
  }];
}

def Tla_SimtAtomicAddOp : Tla_Op<"simt_atomic_add", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Per-thread atomic pointer add";
  let description = [{
    Atomically add one per-thread scalar to the element a ``!tla.ptr`` points
    at, from inside a ``tla.vec.func`` with ``mode = "simt"``. Any number of
    threads may target the same address; the read-modify-write is atomic, so no
    update is lost. Typical uses are counters, histogram bins and reduction
    accumulators.

    The pointer carries the element type and address space, so this operation
    has no coordinate: the caller computes the element address. The pointee
    may be ``i32``/``ui32``/
    ``f32``/``f16``/``bf16`` in GM or UB; ``i64``/``ui64`` only in GM, which is
    what the hardware provides. The element is updated in place and the
    operation returns the value it replaced: the fetching form of the atom
    instruction. For ``f16``/``bf16`` the hardware return value is not the
    original element, so the frontend API returns nothing for those types.

    The pointer chain must be built inside the region -- from ``tla.tensor_ptr``
    (with ``tla.ptr_add`` for the element offset) or ``tla.inttoptr``. A
    ``!tla.ptr`` value cannot cross the region boundary, so ``tla-lower-ptr``
    folds the chain to its i64 address and ``tla-vector-region-simt`` rebuilds
    the pointer inside before lowering it to the
    ``llvm.hivm.atom.ADD.{G,S}.<type>`` intrinsic.
  }];
  let arguments = (ins Tla_PtrType:$ptr, Tla_ScalarValueType:$value);
  let results = (outs Tla_ScalarValueType:$result);
  let hasVerifier = 1;
  let assemblyFormat = [{
    $ptr `,` $value attr-dict `:` qualified(type($ptr)) `,` type($value) `->` type($result)
  }];
}

def Tla_SimtAtomicCasOp : Tla_Op<"simt_atomic_cas", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Per-thread atomic pointer compare-and-swap";
  let description = [{
    Atomically compare the element a ``!tla.ptr`` points at with ``compare`` and,
    when equal, replace it with ``value``, from inside a ``tla.vec.func`` with
    ``mode = "simt"``. Returns the element's value before the operation so the
    caller can tell whether the swap happened.

    The pointer carries the element type and address space, so this operation
    has no coordinate: the caller computes the element address. The pointee may
    be ``i32``/``ui32``/``f32`` in GM or UB; ``i64``/``ui64`` only in GM, which
    is what the hardware provides. Scalar ``f16``/``bf16`` and packed x2 types
    are not supported.

    The pointer chain must be built inside the region -- from ``tla.tensor_ptr``
    (with ``tla.ptr_add`` for the element offset) or ``tla.inttoptr``. A
    ``!tla.ptr`` value cannot cross the region boundary, so ``tla-lower-ptr``
    folds the chain to its i64 address and ``tla-vector-region-simt`` rebuilds
    the pointer inside before lowering it to the
    ``llvm.hivm.atom.CAS.{G,S}.<type>`` intrinsic.
  }];
  let arguments = (ins Tla_PtrType:$ptr, Tla_ScalarValueType:$compare, Tla_ScalarValueType:$value);
  let results = (outs Tla_ScalarValueType:$result);
  let hasVerifier = 1;
  let assemblyFormat = [{
    $ptr `,` $compare `,` $value attr-dict `:` qualified(type($ptr)) `,` type($compare) `,` type($value) `->` type($result)
  }];
}

def Tla_SimtAtomicSubOp : Tla_Op<"simt_atomic_sub", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Per-thread atomic pointer subtract";
  let description = [{
    Atomically subtract one per-thread scalar from the element a ``!tla.ptr``
    points at, from inside a ``tla.vec.func`` with ``mode = "simt"``: the
    element becomes ``old - value`` and the operation returns ``old``. Any
    number of threads may target the same address; the read-modify-write is
    atomic, so no update is lost.

    The pointee may be ``i32``/``ui32``/``f32``/``f16``/``bf16`` in GM or UB;
    ``i64``/``ui64`` are only available in GM. Unsigned subtractions use the
    signed intrinsic form because subtraction is bit-identical. For
    ``f16``/``bf16`` the hardware return value is not the original element, so
    the frontend API returns nothing for those types.
  }];
  let arguments = (ins Tla_PtrType:$ptr, Tla_ScalarValueType:$value);
  let results = (outs Tla_ScalarValueType:$result);
  let hasVerifier = 1;
  let assemblyFormat = [{
    $ptr `,` $value attr-dict `:` qualified(type($ptr)) `,` type($value) `->` type($result)
  }];
}

def Tla_SimtAtomicMaxOp : Tla_Op<"simt_atomic_max", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Per-thread atomic pointer maximum";
  let description = [{
    Atomically replace the element a ``!tla.ptr`` points at with
    ``max(old, value)``, from inside a ``tla.vec.func`` with ``mode = "simt"``,
    returning ``old``. Any number of threads may target the same address; the
    read-modify-write is atomic, so no update is lost.

    The pointee may be ``i32``/``ui32``/``f32``/``f16``/``bf16`` in GM or UB;
    ``i64``/``ui64`` are only available in GM. Signed and unsigned integers use
    distinct intrinsic tokens (``s32``/``s64`` vs ``u32``/``u64``) because the
    comparison differs. For ``f32`` the result follows maxNum semantics (NaN
    loses to any non-NaN operand). For ``f16``/``bf16`` the hardware return
    value is not the original element, so the frontend API returns nothing for
    those types.
  }];
  let arguments = (ins Tla_PtrType:$ptr, Tla_ScalarValueType:$value);
  let results = (outs Tla_ScalarValueType:$result);
  let hasVerifier = 1;
  let assemblyFormat = [{
    $ptr `,` $value attr-dict `:` qualified(type($ptr)) `,` type($value) `->` type($result)
  }];
}

def Tla_SimtAtomicOrOp : Tla_Op<"simt_atomic_or", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Per-thread atomic pointer bitwise OR";
  let description = [{
    Atomically compute ``old | value`` on the element a ``!tla.ptr`` points at,
    store the result back and return the old element, from inside a
    ``tla.vec.func`` with ``mode = "simt"``. Any number of threads may target
    the same address; the read-modify-write is atomic, so no update is lost.

    The pointer carries the element type and address space, so this operation
    has no coordinate: the caller computes the element address. The pointee may
    be ``i32``/``ui32`` in GM or UB; ``i64``/``ui64`` only in GM, which is what
    the hardware provides. Bitwise OR is identical for signed and unsigned
    operands; the result keeps the pointee type. Floating-point and packed x2
    types are not supported and are rejected.

    The pointer chain must be built inside the region -- from ``tla.tensor_ptr``
    (with ``tla.ptr_add`` for the element offset) or ``tla.inttoptr``. A
    ``!tla.ptr`` value cannot cross the region boundary, so ``tla-lower-ptr``
    folds the chain to its i64 address and ``tla-vector-region-simt`` rebuilds
    the pointer inside before lowering it to the
    ``llvm.hivm.atom.OR.{G,S}.<type>`` intrinsic.
  }];
  let arguments = (ins Tla_PtrType:$ptr, Tla_ScalarValueType:$value);
  let results = (outs Tla_ScalarValueType:$result);
  let hasVerifier = 1;
  let assemblyFormat = [{
    $ptr `,` $value attr-dict `:` qualified(type($ptr)) `,` type($value) `->` type($result)
  }];
}

def Tla_SimtAtomicExchOp : Tla_Op<"simt_atomic_exch", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Per-thread atomic pointer exchange";
  let description = [{
    Atomically replace the element a ``!tla.ptr`` points at with ``value``, from
    inside a ``tla.vec.func`` with ``mode = "simt"``, and return the element's
    value before the operation. Any number of threads may target the same
    address; the swap is atomic and no value is lost.

    The pointer carries the element type and address space, so this operation
    has no coordinate: the caller computes the element address. The pointee may
    be ``i32``/``ui32``/``f32`` in GM or UB; ``i64``/``ui64`` only in GM, which
    is what the hardware provides. Scalar ``f16``/``bf16`` and packed x2 types
    are not supported.

    The pointer chain must be built inside the region -- from ``tla.tensor_ptr``
    (with ``tla.ptr_add`` for the element offset) or ``tla.inttoptr``. A
    ``!tla.ptr`` value cannot cross the region boundary, so ``tla-lower-ptr``
    folds the chain to its i64 address and ``tla-vector-region-simt`` rebuilds
    the pointer inside before lowering it to the
    ``llvm.hivm.atom.EXCH.{G,S}.<type>`` intrinsic.
  }];
  let arguments = (ins Tla_PtrType:$ptr, Tla_ScalarValueType:$value);
  let results = (outs Tla_ScalarValueType:$result);
  let hasVerifier = 1;
  let assemblyFormat = [{
    $ptr `,` $value attr-dict `:` qualified(type($ptr)) `,` type($value) `->` type($result)
  }];
}
