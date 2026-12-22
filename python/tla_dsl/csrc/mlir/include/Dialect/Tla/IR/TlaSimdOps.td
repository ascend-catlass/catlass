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
// SIMD-mode vector-unit (AVE) ops: masks, register init, arithmetic, casts and
// UB <-> register movement. The per-thread counterparts live in TlaSimtOps.td.
//
// The regions these run in -- tla.vector and tla.vec.func -- are in
// TlaRegionOps.td.
//
// Included by Dialect/Tla/IR/Tla.td, the file mlir-tblgen is run on.
//===----------------------------------------------------------------------===//

def Tla_CreateMaskOp : Tla_Op<"create_mask", [Pure]> {
  let summary = "Create a vector mask from a fixed pattern";
  let description = [{
    Create an element-wise mask from a fixed AVE ``pge`` pattern, e.g.
    ``ALL``, ``ALLF``, ``VL8`` (lowest 8 lanes), ``H`` (lowest half), ``Q``
    (lowest quarter), ``M3``/``M4`` (multiples of 3/4).

    ``dtype`` fixes the RegTraitNumOne mask lane count (256 bytes / dtype size).
    RegTraitNumTwo (b64 only) uses ``2 * (256 / sizeof(dtype))`` lanes; the
    result ``!tla.mask<N>`` encodes the chosen trait. ``dtype`` must still match
    the accompanying vector element's width.
  }];
  let arguments = (ins StrAttr:$pattern, TypeAttr:$dtype);
  let results = (outs Tla_MaskSSAType:$result);
  let assemblyFormat = [{
    attr-dict `:` qualified(type($result))
  }];
  let hasVerifier = 1;
}

def Tla_UpdateMaskOp : Tla_Op<"update_mask", [Pure]> {
  let summary = "Tail mask plus the remaining element count";
  let description = [{
    Tail-loop helper mapping to AVE ``plt``. Given the number of elements still
    to process (``true_shape``), produce a mask (lane ``i`` is active
    iff ``i < true_shape``, saturating to all-true once ``true_shape`` reaches
    the lane count) together with the remaining count after this iteration,
    ``new_true_shape = true_shape - lanes`` where ``lanes`` comes from the
    result mask width (RegTraitNumOne: ``256 / sizeof(dtype)``; RegTraitNumTwo
    b64: ``512 / sizeof(dtype)``). Thread ``new_true_shape`` back through the
    loop's carried values to mask successive chunks, including the partial tail.

    ``dtype`` plus the result ``!tla.mask<N>`` fix the lane count / decrement;
    they must match the accompanying vector element's width and RegTrait.
  }];
  let arguments = (ins Index:$true_shape, TypeAttr:$dtype);
  let results = (outs Tla_MaskSSAType:$mask, Index:$new_true_shape);
  let assemblyFormat = [{
    $true_shape `,` $dtype attr-dict `:` qualified(type($mask)) `,` type($new_true_shape)
  }];
  let hasVerifier = 1;
}

def Tla_GenerateMaskOp : Tla_Op<"generate_mask", [Pure]> {
  let summary = "Predicate from a data block of a register";
  let description = [{
    Take one data block of ``src`` and expand it into a predicate register.
    ``src`` is viewed as a bit array ordered by element then by in-element bit;
    ``offset`` selects one block of ``256 / sizeof(T)`` consecutive bits and each
    selected bit becomes the predicate lane at the same position.

    Concretely, for 32-bit elements the result has ``64`` lanes and semantic
    lane ``L`` is register bit ``64 * offset + L``; for 16-bit elements the
    result has ``128`` lanes and lane ``L`` is register bit
    ``128 * offset + L``. Physically each selected bit is broadcast to ``4``
    (32-bit) or ``2`` (16-bit) adjacent predicate bits of the 256-bit container,
    matching the mask width.

    The source element width fixes the block width (``8Byte`` for 32-bit
    elements, ``16Byte`` for 16-bit), the block count, the lane count and the
    ``offset`` range (``0..31`` and ``0..15`` respectively); all blocks together
    cover one 2048-bit register. Elements of other widths are unsupported.
  }];
  let arguments = (ins Tla_VectorSSAType:$src, I32Attr:$offset);
  let results = (outs Tla_MaskSSAType:$result);
  let assemblyFormat = [{
    $src `offset` $offset attr-dict `:`
    qualified(type($src)) `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

// Register initializers: neither takes a tensor -- they fill the vector
// helper register that every op below operates on.

def Tla_FullOp : Tla_Op<"full", [Pure]> {
  let summary = "Fill vector lanes with a scalar or one-lane fragment";
  let description = [{
    Broadcast a value into the vector helper register type selected by the
    enclosing vector lowering context. ``value`` is either a plain scalar
    (lowered via AVE ``broadcast``, a mask-capable scalar splat) or a one-lane
    vector fragment (a ``tla.reduce`` result, lowered via AVE
    ``vector_broadcast``, which broadcasts lane 0 across the register). The
    latter avoids materializing a scalar register, which the SIMD backend cannot
    read from a vector lane.

    Element types follow AscendC ``Duplicate``: Bool, the 8/16/32/64-bit
    integers, f16/bf16/f32, fp8 e4m3fn/e5m2, and the TLA byte-carried formats
    hif8/e8m0/fp4x2. Bool, hif8, e8m0 and the packed fp4 pairs ride an ``i8``
    carrier scalar; an unsigned element rides the same-width signless integer
    (``arith.constant`` and the AVE scalar ABI reject ``ui*``). The scalar
    source must be that carrier type. The packed fp4 formats take one
    pre-encoded pair byte, not two independent 4-bit values.

    An optional ``mask`` predicates the broadcast: masked-out lanes are not
    written. It is passed through to the AVE broadcast op's lane mask; when
    absent an all-true mask is used.
  }];
  let arguments = (ins AnyTypeOf<[I1, AnyInteger, BF16, F16, F32,
                                  F8E4M3FN, F8E5M2,
                                  Tla_HiFloat8Type, Tla_Float8E8M0Type,
                                  Tla_Float4E2M1x2Type, Tla_Float4E1M2x2Type,
                                  Tla_VectorSSAType, Tla_VectorSSAx2Type]>:$value,
                       Optional<Tla_MaskSSAType>:$mask);
  let results = (outs AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type]>:$result);
  let assemblyFormat = [{
    $value (`mask` $mask^)? attr-dict `:` type($value)
    (`mask` qualified(type($mask))^)? `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

def Tla_ArangeOp : Tla_Op<"arange", [Pure]> {
  let summary = "Create monotonic lane indices in one or two vector registers";
  let description = [{
    Fill the result with a monotonic sequence. Let ``N`` be the number of
    lanes in the result. With ``order = increase`` (default), lane ``i``
    holds ``start + i``. With ``order = decrease``, lane ``i`` holds
    ``start + N - 1 - i``.

    8-, 16-, and 32-bit integer results lower to AVE ``vci`` with
    ``INCREASE`` / ``DECREASE`` mode. Both i64 result forms use AIV bitcode.
    A single-VL i64 result occupies one register with 32 lanes and descends
    from ``start + 31`` to ``start``. A double-VL i64 result occupies two
    registers with 64 lanes in total and descends from ``start + 63`` to
    ``start``.

    ``start`` is the integral lane base. For a floating-point result it keeps the
    matching integer width (``f16`` -> ``i16``, ``f32`` -> ``i32``) and must be a
    constant: the integral sequence is generated from zero and the constant base is
    added in the float domain, so the sequence does not wrap. Integer results accept
    a runtime start.
  }];
  let arguments = (ins AnyTypeOf<[I8, I16, I32, I64, F16, F32]>:$start,
                       StrAttr:$order);
  let results = (outs AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type]>:$result);
  let assemblyFormat = [{
    $start attr-dict `:` type($start) `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

class Tla_BitwiseUnaryOp<string mnemonic, string opSummary, string opDescription>
    : Tla_Op<mnemonic, [Pure]> {
  let summary = opSummary;
  let description = opDescription # [{

    The ``mask`` operand predicates which lanes are computed; masked-out lanes
    are undefined/zeroed. When omitted, all lanes are active.
  }];
  let arguments = (ins AnyTypeOf<[Tla_VectorSSAType, Tla_MaskSSAType]>:$operand,
                       Optional<Tla_MaskSSAType>:$mask);
  let results = (outs AnyTypeOf<[Tla_VectorSSAType, Tla_MaskSSAType]>:$result);
  let assemblyFormat = [{
    $operand (`mask` $mask^)? attr-dict `:`
    qualified(type($operand)) (`mask` qualified(type($mask))^)?
    `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

class Tla_BitwiseBinaryOp<string mnemonic, string opSummary, string opDescription>
    : Tla_Op<mnemonic, [Pure]> {
  let summary = opSummary;
  let description = opDescription # [{

    The ``mask`` operand predicates which lanes are computed; masked-out lanes
    are undefined/zeroed. When omitted, all lanes are active.
  }];
  let arguments = (ins AnyTypeOf<[Tla_VectorSSAType, Tla_MaskSSAType]>:$lhs,
                       AnyTypeOf<[Tla_VectorSSAType, Tla_MaskSSAType]>:$rhs,
                       Optional<Tla_MaskSSAType>:$mask);
  let results = (outs AnyTypeOf<[Tla_VectorSSAType, Tla_MaskSSAType]>:$result);
  let assemblyFormat = [{
    $lhs `,` $rhs (`mask` $mask^)? attr-dict `:`
    qualified(type($lhs)) `,` qualified(type($rhs))
    (`mask` qualified(type($mask))^)?
    `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

def Tla_BitwiseNotOp : Tla_BitwiseUnaryOp<"bitwise_not",
    "Element-wise bitwise NOT",
    "Element-wise bitwise NOT on MaskSSA or VectorSSA values.">;

def Tla_BitwiseAndOp : Tla_BitwiseBinaryOp<"bitwise_and",
    "Element-wise bitwise AND",
    "Element-wise bitwise AND on MaskSSA or VectorSSA values.">;

def Tla_BitwiseOrOp : Tla_BitwiseBinaryOp<"bitwise_or",
    "Element-wise bitwise OR",
    "Element-wise bitwise OR on MaskSSA or VectorSSA values.">;

def Tla_BitwiseXorOp : Tla_BitwiseBinaryOp<"bitwise_xor",
    "Element-wise bitwise XOR",
    "Element-wise bitwise XOR on MaskSSA or VectorSSA values.">;

def Tla_CmpOp : Tla_Op<"cmp", [Pure]> {
  let summary = "Create a mask by comparing a vector with a vector or scalar";
  let description = [{
    Data-dependent mask: lane ``i`` is true when ``lhs[i] <mode> rhs[i]``.
    ``rhs`` may be a VectorSSA value or scalar SSA value. ``mode`` is one of
    ``lt``, ``le``, ``gt``, ``ge``, ``eq``, ``ne``. An optional mask controls
    which lanes participate in the compare.
  }];
  let arguments = (ins AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type]>:$lhs,
                       AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type, Tla_ScalarValueType]>:$rhs,
                       StrAttr:$mode,
                       Optional<Tla_MaskSSAType>:$mask);
  let results = (outs Tla_MaskSSAType:$result);
  let hasVerifier = 1;
  let assemblyFormat = [{
    $mode $lhs `,` $rhs (`mask` $mask^)? attr-dict `:`
    qualified(type($lhs)) `,` qualified(type($rhs)) (`mask` qualified(type($mask))^)? `->` qualified(type($result))
  }];
}

class Tla_VectorBinaryOp<string mnemonic, string opSummary, string opDescription,
    Type vectorType = Tla_VectorSSAType>
    : Tla_Op<mnemonic, [Pure]> {
  let summary = opSummary;
  let description = opDescription # [{

    An optional mask controls which lanes are computed; masked-out lanes are
    undefined/zeroed.
  }];
  let arguments = (ins vectorType:$lhs, vectorType:$rhs,
                       Optional<Tla_MaskSSAType>:$mask);
  let results = (outs vectorType:$result);
  let assemblyFormat = [{
    $lhs `,` $rhs (`mask` $mask^)? attr-dict `:`
    qualified(type($lhs)) `,` qualified(type($rhs)) (`mask` qualified(type($mask))^)? `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

class Tla_VectorShiftOp<string mnemonic, string opSummary, string opDescription>
    : Tla_Op<mnemonic, [Pure]> {
  let summary = opSummary;
  let description = opDescription # [{

    The signed rhs supplies a non-negative shift amount for each lane. The
    required mask controls which lanes are computed; masked-out lanes are
    zeroed.
  }];
  let arguments = (ins Tla_VectorSSAType:$lhs, Tla_VectorSSAType:$rhs,
                       Tla_MaskSSAType:$mask);
  let results = (outs Tla_VectorSSAType:$result);
  let assemblyFormat = [{
    $lhs `,` $rhs `mask` $mask attr-dict `:`
    qualified(type($lhs)) `,` qualified(type($rhs)) `mask`
    qualified(type($mask)) `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

def Tla_AddOp : Tla_VectorBinaryOp<"add",
    "Vector add on VectorSSA values",
    "Element-wise add on VectorSSA values.">;

def Tla_SubOp : Tla_VectorBinaryOp<"sub",
    "Vector subtract on VectorSSA values",
    "Element-wise subtract on VectorSSA values.",
    AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type]>>;

def Tla_InplaceMulAddOp : Tla_Op<"inplace_mul_add",
    [Pure, AllTypesMatch<["dst", "multiplier", "addend", "result"]>]> {
  let summary = "Fused dst * multiplier + addend on SIMD registers";
  let arguments = (ins Tla_VectorSSAType:$dst, Tla_VectorSSAType:$multiplier,
                       Tla_VectorSSAType:$addend, Optional<Tla_MaskSSAType>:$mask);
  let results = (outs Tla_VectorSSAType:$result);
  let assemblyFormat = [{
    $dst `,` $multiplier `,` $addend (`mask` $mask^)? attr-dict `:`
    qualified(type($dst)) (`mask` qualified(type($mask))^)?
  }];
  let hasVerifier = 1;
}

def Tla_ExpSubOp : Tla_Op<"exp_sub", [Pure]> {
  let summary = "Exp of the difference of f16 or f32 vectors, returning f32";
  let description = [{
    Compute exp(float(lhs) - float(rhs)) with native ExpSub and ZEROING:
    inactive result lanes are positive zero. Both inputs must have the same
    element type. f16 inputs have 128 physical lanes, with part 0/1 selecting even/odd
    lanes; f32 inputs have 64 physical lanes and either part computes all
    64 lanes. The required mask belongs to the input lane domain. Results
    always have 64 f32 lanes. A known valid-lane count bounds the active input
    prefix; if both counts are known, use the shorter prefix. Unknown counts
    add no bound. Lanes outside the bounded prefix are inactive.
  }];
  let arguments = (ins Tla_VectorSSAType:$lhs, Tla_VectorSSAType:$rhs,
                       Tla_MaskSSAType:$mask, I32Attr:$part);
  let results = (outs Tla_VectorSSAType:$result);
  let assemblyFormat = [{
    $lhs `,` $rhs `mask` $mask `part` $part attr-dict `:`
    qualified(type($lhs)) `,` qualified(type($rhs)) `mask`
    qualified(type($mask)) `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

def Tla_MulOp : Tla_VectorBinaryOp<"mul",
    "Vector multiply on VectorSSA values",
    "Element-wise multiply on VectorSSA values.",
    AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type]>>;

def Tla_AxpyOp : Tla_Op<"axpy", [Pure]> {
  let summary = "Compute alpha * x + y in SIMD registers";
  let arguments = (ins Tla_VectorSSAType:$x, Tla_VectorSSAType:$y,
                       AnyTypeOf<[F16, F32, I64]>:$alpha, Tla_MaskSSAType:$mask);
  let results = (outs Tla_VectorSSAType:$result);
  let assemblyFormat = [{
    $x `,` $y `,` $alpha `mask` $mask attr-dict `:`
    qualified(type($x)) `,` qualified(type($y)) `,` type($alpha)
    `mask` qualified(type($mask)) `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

def Tla_SubAbsOp : Tla_Op<"sub_abs", [Pure]> {
  let summary = "Compute the absolute difference of two SIMD registers";
  let arguments = (ins Tla_VectorSSAType:$lhs, Tla_VectorSSAType:$rhs, Tla_MaskSSAType:$mask);
  let results = (outs Tla_VectorSSAType:$result);
  let assemblyFormat = [{
    $lhs `,` $rhs `mask` $mask attr-dict `:`
    qualified(type($lhs)) `,` qualified(type($rhs))
    `mask` qualified(type($mask)) `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

def Tla_MulsCastOp : Tla_Op<"muls_cast", [Pure]> {
  let summary = "Multiply by an f32 scalar and narrow to one f16 register slot";
  let arguments = (ins Tla_VectorSSAType:$src, F32:$scalar, Tla_MaskSSAType:$mask, I32Attr:$part);
  let results = (outs Tla_VectorSSAType:$result);
  let assemblyFormat = [{
    $src `,` $scalar `mask` $mask `part` $part attr-dict `:`
    qualified(type($src)) `mask` qualified(type($mask)) `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

def Tla_MulInplaceAddOp : Tla_Op<"mul_inplace_add", [Pure]> {
  let summary = "Vector multiply-add with an accumulator addend";
  let description = [{
    Computes accumulator + lhs * rhs. Floating-point results are rounded once.
    Integer results wrap to the input element width.
    Inputs and result have the same type and valid lane count. Masked-out
    result lanes are zero. The accumulator is an SSA input, not mutated storage.
  }];
  let arguments = (ins AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type]>:$accumulator,
                       AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type]>:$lhs,
                       AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type]>:$rhs,
                       Optional<Tla_MaskSSAType>:$mask);
  let results = (outs AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type]>:$result);
  let hasVerifier = 1;
  let assemblyFormat = [{
    $accumulator `,` $lhs `,` $rhs (`mask` $mask^)? attr-dict `:`
    qualified(type($accumulator)) `,` qualified(type($lhs)) `,`
    qualified(type($rhs)) (`mask` qualified(type($mask))^)? `->` qualified(type($result))
  }];
}

def Tla_DivOp : Tla_VectorBinaryOp<"div",
    "Vector divide on VectorSSA values",
    "Element-wise divide on VectorSSA values.",
    AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type]>>;

def Tla_MaxOp : Tla_VectorBinaryOp<"max",
    "Vector maximum on VectorSSA values",
    "Element-wise maximum on VectorSSA values.">;

def Tla_MinOp : Tla_VectorBinaryOp<"min",
    "Vector minimum on VectorSSA values",
    "Element-wise minimum on VectorSSA values.">;

def Tla_PreluOp : Tla_VectorBinaryOp<"prelu",
    "PReLU on f16 or f32 VectorSSA values",
    "Apply PReLU with a per-lane slope and zero inactive lanes.">;

def Tla_ShiftLeftOp : Tla_VectorShiftOp<"shift_left",
    "Vector-vector left shift on VectorSSA values",
    "Element-wise left shift by the signed amounts in the rhs VectorSSA value.">;

def Tla_ShiftRightOp : Tla_VectorShiftOp<"shift_right",
    "Vector-vector right shift on VectorSSA values",
    "Element-wise right shift by the signed amounts in the rhs VectorSSA value.">;

def Tla_GatherOp : Tla_Op<"gather", [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
    DeclareOpInterfaceMethods<ConditionallySpeculatable>]> {
  let summary = "Vector gather from UB tile or register";
  let description = [{
    Gathers elements from ``x`` into ``result`` according to the indices in ``y``.

    Two source forms are supported:

    * **UB→Reg** (``x`` is a UB ``!tla.tensor``): per-lane indexed load.
      ``y`` contains i32 or u16 element indices. With ``block``, the first
      eight u32 byte offsets each select 32 bytes. The first eight b32
      predicates enable the corresponding blocks. Disabled blocks are zero.
    * **Reg→Reg** (``x`` is ``!tla.vector``): register permute
      ``result[i] = x[y[i] % VL]``. ``y`` must be an integer with the same
      element bit-width as ``x`` (``i8``/``u8``, ``i16``/``u16``, or
      ``i32``/``u32``). ``y`` may have more valid lanes than ``x``; extra
      index lanes are ignored and ``result`` keeps ``x``'s valid lane count.
      No ``mask`` in this form.
  }];
  let arguments = (ins
    AnyTypeOf<[Tla_TensorType, Tla_VectorSSAType]>:$x,
    AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type]>:$y,
    Optional<Tla_MaskSSAType>:$mask,
    OptionalAttr<UnitAttr>:$block
  );
  let results = (outs AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type]>:$result);
  let assemblyFormat = [{
    $x `,` $y (`mask` $mask^)? attr-dict `:`
    type($x) `,` qualified(type($y)) (`mask` qualified(type($mask))^)? `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

def Tla_ScatterOp : Tla_Op<"scatter", []> {
  let summary = "Scatter source registers into UB by element indices";
  let description = [{
    The UB destination and source element types must match.

    For a single-VL source (one 256-byte register), use single-VL unsigned
    indices: u16 for b8/b16 data, u32 for b32, and u32 or u64 for b64.
    Single-VL b64 data also accepts a double-VL u64 index register pair.
    For b8 only src[2*i] participates, using index[i] and a b16 predicate.
    Single-VL b64 data uses at most the first 32 indices.
    The optional mask has 128/128/64/32 lanes for b8/b16/b32/b64 respectively.

    For a double-VL b64 source (64 lanes), use a full 64-lane u32 register
    or a double-VL u64 index. The destination is a rank-1 UB tensor with
    unit stride, and an explicit mask has 64 lanes.

    Only the low 32 bits of each u64 index are used. Omitting the mask
    enables all lanes. Each enabled source lane uses its corresponding
    index, subject to the lane rules above.
    Disabled lanes leave UB untouched. Indices are element offsets relative
    to the 32-byte-aligned destination base. Enabled indices must be unique
    and in bounds.
    Lowering uses AIV bitcode because HIVMAVE scatter lowering is unavailable.
  }];
  let arguments = (ins Tla_TensorType:$dst,
                       AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type]>:$src,
                       AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type]>:$indices,
                       Optional<Tla_MaskSSAType>:$mask);
  let assemblyFormat = [{
    $dst `,` $src `,` $indices (`mask` $mask^)? attr-dict `:`
    type($dst) `,` qualified(type($src)) `,` qualified(type($indices))
    (`mask` qualified(type($mask))^)?
  }];
  let hasVerifier = 1;
}

def Tla_HistogramsOp : Tla_Op<"histograms", [Pure]> {
  let summary = "Reg FREQUENCY/ACCUMULATE histogram via AIV bc";
  let description = [{
  Compute a register-resident histogram half (128 u16 lanes):

  * ``type = frequency`` → CCE ``dhistv2`` (per-value counts in a half-range):
    ``mode = bin0`` → ``dst[v] += #{src == v}`` for ``v ∈ [0, 127]``;
    ``mode = bin1`` → ``dst[v - 128] += #{src == v}`` for ``v ∈ [128, 255]``.
  * ``type = accumulate`` → CCE ``chistv2`` (CDF over full u8, then split):
    ``mode = bin0`` → ``dst[n] += #{src <= n}`` for ``n ∈ [0, 127]``;
    ``mode = bin1`` → ``dst[n] += #{src <= 128 + n}`` for ``n ∈ [0, 127]``
    (low-half inputs contribute; not a ``[128, 255]``-only bucket).

  ``src`` must be an 8-bit integer VectorSSA (256 lanes / VL). ``dst`` is the
  **required** u16 accumulator (128 lanes / VL); the op accumulates onto the
  prior ``dst`` value. Callers zero explicitly (e.g. ``tla.full(0, ...)``)
  for a fresh histogram. Optional ``mask`` predicates which ``src`` lanes
  participate. ``result`` has the same type as ``dst``.

  Lowering is **AIV bc only** (``func.call @histograms_*``), not HIVMAVE.
  }];
  let arguments = (ins
    Tla_VectorSSAType:$src,
    Tla_VectorSSAType:$dst,
    Optional<Tla_MaskSSAType>:$mask,
    // histType avoids clashing with Operation::getType.
    Tla_HistogramsBinAttr:$mode,
    Tla_HistogramsTypeAttr:$histType
  );
  let results = (outs Tla_VectorSSAType:$result);
  let assemblyFormat = [{
    $src `,` $dst (`mask` $mask^)?
    `mode` $mode
    `type` $histType
    attr-dict `:`
    qualified(type($src)) `,` qualified(type($dst))
    (`mask` qualified(type($mask))^)?
    `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

def Tla_SqueezeOp : Tla_Op<"squeeze", [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
    DeclareOpInterfaceMethods<ConditionallySpeculatable>]> {
  let summary = "Mask-compress vector lanes into low indices";
  let description = [{
  Copy lanes of ``src`` selected by ``mask`` into ``result`` starting at lane 0.
  Remaining lanes in ``result`` are zeroed. This matches AscendC ``Squeeze``
  semantics (valid elements packed from low to high, not value-sorted).
  ``store_reg`` additionally records the hardware compressed-store length.
  This mode has a hardware-state side effect; the default remains pure.
  }];
  let arguments = (ins Tla_VectorSSAType:$src, Tla_MaskSSAType:$mask,
                       DefaultValuedAttr<BoolAttr, "false">:$store_reg);
  let results = (outs Tla_VectorSSAType:$result);
  let assemblyFormat = [{
    $src `,` $mask attr-dict `:`
    qualified(type($src)) `,` qualified(type($mask)) `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

def Tla_UnsqueezeOp : Tla_Op<"unsqueeze", [Pure]> {
  let summary = "Mask-expand lane prefix indices";
  let description = [{
  Write the exclusive prefix sum of ``mask`` into ``result``: lane ``i`` holds
  the number of active mask bits in lanes ``< i``. This is the inverse mapping
  of ``tla.squeeze``; feeding the indices to ``tla.gather`` reads a compacted
  register back into the lanes selected by ``mask``.

  ``result`` must be an 8/16/32-bit integer VectorSSA (``i8``/``u8``,
  ``i16``/``u16``, ``i32``/``u32``); its element width fixes the required mask
  lane count (256/128/64). The count is written in that element width: with a
  signed 8-bit result, counts above 127 wrap. This matches AscendC ``Unsqueeze``
  semantics (``vusqz``).
  }];
  let arguments = (ins Tla_MaskSSAType:$mask);
  let results = (outs Tla_VectorSSAType:$result);
  let assemblyFormat = [{
    $mask attr-dict `:` qualified(type($mask)) `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

def Tla_CastOp : Tla_Op<"cast", [Pure]> {
  let summary = "Vector element-type conversion on VectorSSA values";
  let description = [{
    Convert a register-resident VectorSSA value from one element type to another
    (e.g. ``f32`` -> ``f16``, ``f32`` -> ``i32``). The ``trait`` attribute carries
    the cast knobs (rounding, saturation, register slot). An optional mask
    predicates which source lanes are converted. Unselected destination lanes
    are zeroed.
  }];
  let arguments = (ins AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type]>:$source,
                       DenseI32ArrayAttr:$trait, Optional<Tla_MaskSSAType>:$mask);
  let results = (outs AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type]>:$result);
  let assemblyFormat = [{
    $source `,` $trait (`mask` $mask^)? attr-dict `:`
    qualified(type($source)) (`mask` qualified(type($mask))^)? `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

def Tla_BitCastOp : Tla_Op<"bitcast", [Pure]> {
  let summary = "Bit-preserving register view on VectorSSA values";
  let description = [{
    Reinterpret the bits of a register-resident VectorSSA value as another
    element type (e.g. ``64xf32`` -> ``128xbf16`` or ``64xi32``).
    No numeric conversion takes place. The op lowers to ``vector.bitcast``
    without arithmetic or memory operations.

    The physical register size is preserved. Static ``valid_lanes`` must
    describe the same number of valid bits on both sides; dynamic lane counts
    stay dynamic. A partial source must contain whole destination elements.
    Because nothing is computed, there is no
    mask and no cast trait.
  }];
  let arguments = (ins Tla_VectorSSAType:$source);
  let results = (outs Tla_VectorSSAType:$result);
  let assemblyFormat = [{
    $source attr-dict `:` qualified(type($source)) `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

def Tla_WhereOp : Tla_Op<"where", [Pure]> {
  let summary = "Select on VectorSSA or MaskSSA values";
  let description = [{
    Select between ``x`` and ``y`` under ``mask``. For each logical lane,
    an active bit in ``mask`` selects ``x`` and an inactive bit selects ``y``.
    ``x``, ``y``, and ``result`` must all be VectorSSA values or all be
    MaskSSA values. The MaskSSA form additionally requires all four values to
    have the same ``!tla.mask<N>`` type.
  }];
  let arguments = (ins
      Tla_MaskSSAType:$mask,
      AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type, Tla_MaskSSAType]>:$x,
      AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type, Tla_MaskSSAType]>:$y);
  let results = (outs
      AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type, Tla_MaskSSAType]>:$result);
  let assemblyFormat = [{
    $mask `,` $x `,` $y attr-dict `:`
    qualified(type($mask)) `,` qualified(type($x)) `,` qualified(type($y)) `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

class Tla_VectorScalarBinaryOp<string mnemonic, string opSummary, string opDescription,
    Type vectorType = Tla_VectorSSAType>
    : Tla_Op<mnemonic, [Pure]> {
  let summary = opSummary;
  let description = opDescription # [{

    The right-hand side is a scalar SSA value. An optional mask controls which
    lanes are computed; masked-out lanes are undefined/zeroed.
  }];
  let arguments = (ins vectorType:$lhs, Tla_ScalarValueType:$rhs,
                       Optional<Tla_MaskSSAType>:$mask);
  let results = (outs vectorType:$result);
  let assemblyFormat = [{
    $lhs `,` $rhs (`mask` $mask^)? attr-dict `:`
    qualified(type($lhs)) `,` type($rhs) (`mask` qualified(type($mask))^)? `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

class Tla_VectorScalarShiftOp<string mnemonic, string opSummary, string opDescription>
    : Tla_Op<mnemonic, [Pure]> {
  let summary = opSummary;
  let description = opDescription # [{

    The rhs is a signed i16 scalar shift amount. The required mask controls
    which lanes are computed; masked-out lanes are zeroed.
  }];
  let arguments = (ins Tla_VectorSSAType:$lhs, I16:$rhs,
                       Tla_MaskSSAType:$mask);
  let results = (outs Tla_VectorSSAType:$result);
  let assemblyFormat = [{
    $lhs `,` $rhs `mask` $mask attr-dict `:`
    qualified(type($lhs)) `,` type($rhs) `mask`
    qualified(type($mask)) `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

def Tla_AddsOp : Tla_VectorScalarBinaryOp<"adds",
    "Vector-scalar add on VectorSSA values",
    "Element-wise add of a scalar to VectorSSA values.",
    AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type]>>;

def Tla_SubsOp : Tla_VectorScalarBinaryOp<"subs",
    "Vector-scalar subtract on VectorSSA values",
    "Element-wise subtract of a scalar from VectorSSA values.">;

def Tla_MulsOp : Tla_VectorScalarBinaryOp<"muls",
    "Vector-scalar multiply on VectorSSA values",
    "Element-wise multiply of VectorSSA values by a scalar.",
    AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type]>>;

def Tla_MaxsOp : Tla_VectorScalarBinaryOp<"maxs",
    "Vector-scalar maximum on VectorSSA values",
    "Element-wise maximum of VectorSSA values and a scalar.">;

def Tla_MinsOp : Tla_VectorScalarBinaryOp<"mins",
    "Vector-scalar minimum on VectorSSA values",
    "Element-wise minimum of VectorSSA values and a scalar.">;

def Tla_DivsOp : Tla_VectorScalarBinaryOp<"divs",
    "Vector-scalar divide on VectorSSA values",
    "Element-wise divide of VectorSSA values by a scalar.">;

def Tla_LeakyReluOp : Tla_VectorScalarBinaryOp<"leaky_relu",
    "Leaky ReLU on f16 or f32 VectorSSA values",
    "Apply Leaky ReLU with one scalar slope and zero inactive lanes.">;

def Tla_ShiftLeftsOp : Tla_VectorScalarShiftOp<"shift_lefts",
    "Vector-scalar left shift on VectorSSA values",
    "Element-wise left shift by a signed i16 scalar amount.">;

def Tla_ShiftRightsOp : Tla_VectorScalarShiftOp<"shift_rights",
    "Vector-scalar right shift on VectorSSA values",
    "Element-wise right shift by a signed i16 scalar amount.">;

def Tla_ReduceOp : Tla_Op<"reduce", [Pure]> {
  let summary = "Vector reduction on VectorSSA values";
  let description = [{
    Reduce a register-resident VectorSSA value across all lanes. A single-VL
    operand produces a one-lane VectorSSA value. A double-VL operand supports
    add and max and produces a double-VL VectorSSA value of the same type,
    with the reduction result in lane 0.
  }];
  let arguments = (ins AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type]>:$operand, Optional<Tla_MaskSSAType>:$mask,
                       StrAttr:$kind);
  let results = (outs AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type]>:$result);
  let assemblyFormat = [{
    $operand (`mask` $mask^)? attr-dict `:`
    qualified(type($operand)) (`mask` qualified(type($mask))^)? `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

def Tla_ReduceIntraBlockOp : Tla_Op<"reduce_intra_block", [Pure]> {
  let summary = "Per-32B-block reduction on VectorSSA values (packed result)";
  let description = [{
    Reduce each 32-byte data block of a register-resident VectorSSA value under
    a mask. Each block's result
    is written contiguously to the least significant lanes of the result vector;
    the remaining lanes of each block are 0. The result mirrors the operand
    type, except that `add` on i16/ui16 returns the widened 32-bit instruction
    destination (i32/ui32, half the lanes), with no cast back to 16 bits.
  }];
  let arguments = (ins Tla_VectorSSAType:$operand, Tla_MaskSSAType:$mask,
                       StrAttr:$kind);
  let results = (outs Tla_VectorSSAType:$result);
  let assemblyFormat = [{
    $operand `mask` $mask attr-dict `:`
    qualified(type($operand)) `mask` qualified(type($mask)) `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

def Tla_PairWiseOp : Tla_Op<"pair_wise", [Pure]> {
  let summary = "Pair-wise sum reduction on VectorSSA values";
  let description = [{
    Add every two adjacent lanes and keep the pairwise sums in the low half.
    The results are written contiguously to the least significant lanes of the
    destination register; the upper half of the destination is filled with 0.
    Masked-out lanes are treated as 0. ``kind`` currently only accepts ``add``.
  }];
  let arguments = (ins Tla_VectorSSAType:$operand, Optional<Tla_MaskSSAType>:$mask,
                       StrAttr:$kind);
  let results = (outs Tla_VectorSSAType:$result);
  let assemblyFormat = [{
    $operand (`mask` $mask^)? attr-dict `:`
    qualified(type($operand)) (`mask` qualified(type($mask))^)? `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

class Tla_B32CarryOp<string mnemonic> : Tla_Op<mnemonic, [Pure]> {
  let arguments = (ins Tla_VectorSSAType:$lhs, Tla_VectorSSAType:$rhs,
                       Tla_MaskSSAType:$carry_in, Tla_MaskSSAType:$mask);
  let hasVerifier = 1;
}

def Tla_AddCOp : Tla_B32CarryOp<"addc"> {
  let summary = "B32 register addition with incoming and outgoing carry";
  let results = (outs Tla_VectorSSAType:$sum, Tla_MaskSSAType:$carry_out);
}

def Tla_SubCOp : Tla_B32CarryOp<"subc"> {
  let summary = "B32 register subtraction with incoming and outgoing no-borrow predicates";
  let results = (outs Tla_VectorSSAType:$diff, Tla_MaskSSAType:$carry_out);
}

def Tla_MullOp : Tla_Op<"mull", [Pure]> {
  let summary = "B32 register multiplication with low and high results";
  let arguments = (ins Tla_VectorSSAType:$lhs, Tla_VectorSSAType:$rhs, Tla_MaskSSAType:$mask);
  let results = (outs Tla_VectorSSAType:$low, Tla_VectorSSAType:$high);
  let hasVerifier = 1;
}

def Tla_InterleaveOp : Tla_Op<"interleave", [Pure]> {
  let summary = "Interleave on VectorSSA or MaskSSA values";
  let arguments = (ins AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type, Tla_MaskSSAType]>:$src0,
                       AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type, Tla_MaskSSAType]>:$src1);
  let results = (outs AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type, Tla_MaskSSAType]>:$dst0,
                      AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type, Tla_MaskSSAType]>:$dst1);
  let assemblyFormat = [{
    $src0 `,` $src1 attr-dict `:`
    qualified(type($src0)) `,` qualified(type($src1)) `->` qualified(type($dst0)) `,` qualified(type($dst1))
  }];
  let hasVerifier = 1;
}

def Tla_DeInterleaveOp : Tla_Op<"deinterleave", [Pure]> {
  let summary = "Deinterleave on VectorSSA or MaskSSA values";
  let arguments = (ins AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type, Tla_MaskSSAType]>:$src0,
                       AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type, Tla_MaskSSAType]>:$src1);
  let results = (outs AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type, Tla_MaskSSAType]>:$dst0,
                      AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type, Tla_MaskSSAType]>:$dst1);
  let assemblyFormat = [{
    $src0 `,` $src1 attr-dict `:`
    qualified(type($src0)) `,` qualified(type($src1)) `->` qualified(type($dst0)) `,` qualified(type($dst1))
  }];
  let hasVerifier = 1;
}

class Tla_VectorUnaryOp<string mnemonic, string opSummary, string opDescription>
    : Tla_Op<mnemonic, [Pure]> {
  let summary = opSummary;
  let description = opDescription # [{

    An optional mask controls which lanes are computed; masked-out lanes are
    undefined/zeroed.
  }];
  let arguments = (ins Tla_VectorSSAType:$operand,
                       Optional<Tla_MaskSSAType>:$mask);
  let results = (outs Tla_VectorSSAType:$result);
  let assemblyFormat = [{
    $operand (`mask` $mask^)? attr-dict `:`
    qualified(type($operand)) (`mask` qualified(type($mask))^)?
    `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

def Tla_ExpOp : Tla_VectorUnaryOp<"exp",
    "Vector exponential on VectorSSA values",
    "Element-wise exponential on VectorSSA values.">;

def Tla_LogOp : Tla_VectorUnaryOp<"log",
    "Vector natural logarithm on VectorSSA values",
    "Element-wise natural logarithm on VectorSSA values."> {
  // Optional; absent means LogAlgo::flush_to_zero, which keeps the existing
  // ave.hir.vln lowering. subnormal selects the software implementation
  // through a linked AIV bitcode helper (f16/f32 only).
  let arguments = (ins Tla_VectorSSAType:$operand,
                       Optional<Tla_MaskSSAType>:$mask,
                       OptionalAttr<Tla_LogAlgoAttr>:$log_algo);
  let description = [{
    Element-wise natural logarithm on VectorSSA values.

    Optional ``log_algo`` selects subnormal handling. Absent or
    ``flush_to_zero`` (the default) keeps the ``ave.hir.vln`` lowering: on
    Ascend 950 it flushes positive f32 subnormal inputs (``0 < x < 2^-126``) to
    zero, while the f16 ``vln`` path already computes positive subnormal
    inputs. ``subnormal`` calls the linked AIV bitcode helper that runs the
    software log with FTZ disabled (f16/f32 only), so positive subnormal
    inputs are computed for both dtypes. The Python frontend spells this as
    ``tla.log(..., mode=...)``.

    An optional mask controls which lanes are computed; masked-out lanes are
    undefined/zeroed.
  }];
}

class Tla_BasedLogOp<string mnemonic, string summary>
    : Tla_VectorUnaryOp<mnemonic, summary,
                       "Computes the logarithm with an optional execution mask."> {
  let arguments = (ins Tla_VectorSSAType:$operand,
                       Optional<Tla_MaskSSAType>:$mask,
                       OptionalAttr<Tla_LogAlgoAttr>:$log_algo);
}

def Tla_Log2Op : Tla_BasedLogOp<"log2", "Vector base-2 logarithm">;
def Tla_Log10Op : Tla_BasedLogOp<"log10", "Vector base-10 logarithm">;

def Tla_SqrtOp : Tla_VectorUnaryOp<"sqrt",
    "Vector square root on VectorSSA values",
    "Element-wise square root on VectorSSA values.">;

def Tla_FloorOp : Tla_VectorUnaryOp<"floor",
    "Vector floor on VectorSSA values",
    "Element-wise round toward negative infinity on f16, f32, or bf16 "
    "VectorSSA values. Lowers to the AVE vtrc rounding instruction in FLOOR "
    "mode.">;

def Tla_AbsOp : Tla_VectorUnaryOp<"abs",
    "Vector absolute value on VectorSSA values",
    "Element-wise absolute value on VectorSSA values.">;

def Tla_ReluOp : Tla_VectorUnaryOp<"relu",
    "ReLU on VectorSSA values",
    "Apply ReLU to f16, f32, i32, or i64 elements and zero inactive lanes.">;

def Tla_NegOp : Tla_VectorUnaryOp<"neg",
    "Vector negate on VectorSSA values",
    "Element-wise negate on VectorSSA values.">;

// UB <-> vector/mask register. Both require a ``tla.vec.func`` region,
// which is why they live here and not in TlaMemoryOps.td.

def Tla_LoadX2Op : Tla_Op<"load_x2", []> {
  let summary = "Load a full b64 register pair from a contiguous UB tile.";
  let arguments = (ins Tla_TensorType:$source);
  let results = (outs Tla_VectorSSAx2Type:$result);
  let assemblyFormat = "$source attr-dict `:` type($source) `->` qualified(type($result))";
  let hasVerifier = 1;
}

def Tla_AddX2Op : Tla_Op<"add_x2", [Pure]> {
  let summary = "Add two b64 register pairs.";
  let arguments = (ins Tla_VectorSSAx2Type:$lhs, Tla_VectorSSAx2Type:$rhs,
                       Optional<Tla_MaskSSAType>:$mask);
  let results = (outs Tla_VectorSSAx2Type:$result);
  let assemblyFormat = [{
    $lhs `,` $rhs (`mask` $mask^)? attr-dict `:`
    qualified(type($lhs)) `,` qualified(type($rhs)) (`mask` qualified(type($mask))^)?
    `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

def Tla_StoreX2Op : Tla_Op<"store_x2", []> {
  let summary = "Store an explicitly masked b64 register pair to a contiguous UB tile.";
  let arguments = (ins Tla_TensorType:$dest, Tla_VectorSSAx2Type:$source, Tla_MaskSSAType:$mask,
                       UnitAttr:$packed);
  let assemblyFormat = [{
    $dest `,` $source `mask` $mask attr-dict `:`
    type($dest) `,` qualified(type($source)) `mask` qualified(type($mask))
  }];
  let hasVerifier = 1;
}

def Tla_LoadOp : Tla_Op<"load", []> {
  let summary = "Load";
  let description = [{
    Load a UB tensor tile into vector or mask SSA. Dispatch is by result type:

    * ``!tla.vector`` — data load. Optional ``load_dist`` / ``unaligned_ub_access``.
      Dual-destination ``dintlv_b32`` produces a second result (even/odd b32
      elements), requiring aligned access. The b16 variant, ``dintlv_b16``,
      reads 512 bytes into two 128-lane b16 registers through native ``vldsx2``
      intrinsics and also requires aligned access. ``dintlv_b8`` reads
      512 bytes and requires aligned access. Byte types produce two 256-lane
      registers. For ui16, it packs the low and high input bytes into two
      128-lane ui16 registers. i8/u8/ui16 use native ``vldsx2`` intrinsics.
      f8E4M3FN/f8E5M2/HiFloat8/E8M0
      and packed Float4E2M1x2/Float4E1M2x2 retain typed Ascend C
      ``LoadAlign`` helpers. HiFloat8, E8M0 and FP4x2 have i8 IR carriers,
      distinct from the native f8 vectors used by standard FP8. FP4x2
      deinterleaves byte-sized pairs without changing either nibble;
      each result contains 256 packed elements (512 FP4 values).
      E8M0 preserves raw bytes, including 0xFF; only normal aligned stores
      can consume its results. Arithmetic and register casts are unsupported.
      Logical FP4 and Bool are not supported.
      ``brc_b8`` / ``ds_b8`` / ``ds_b16`` / ``unpack_b8`` /
      ``unpack_b32`` produce one full register and lower through the
      matching ``ave.hir.vload`` pattern.
      Unaligned path
      lowers to ``ave.hir.vload`` with ``vldas``/``vldus`` via HIVMAVE.
      Optional compile-time ``block_stride`` (i32 attribute) enables strided
      block load (AscendC ``vsldb``): one instruction gathers 8 DataBlocks
      whose heads are ``block_stride`` DataBlocks (32B units) apart;
      ``block_stride == 0`` repeats the first DataBlock. ``repeat_stride``
      (POST_MODE_NORMAL) is a compile-time address pre-offset in 32B
      DataBlocks. Strided load is mutually exclusive with ``load_dist`` and
      the dual result. PostMode UPDATE is ``tla.load_update``, not this op.

    * ``!tla.mask`` — MaskReg load (AscendC ``LoadAlign(MaskReg&)`` /
      ``MaskDist`` / ``plds``). Source UB element type must be a 1/2/4-byte
      scalar (int or float). ``N`` on ``!tla.mask<N>`` is
      ``256 / sizeof(elem)`` from the UB element type; the tile supplies the
      address. Optional ``load_dist`` ``norm``/``us``/``ds`` maps to
      ``hivm.plds.b8`` dist 0/1/2 (``DIST_NORM``/``US``/``DS``). ``DIST_NORM``
      lowers via ``ave.hir.vload <NORM>`` on an ``i1`` memref view;
      ``us``/``ds`` lower via AIV bc (NPU-IR i1→``plds`` hardcodes NORM).

    Must be nested inside a ``tla.vec.func`` region.
  }];
  // Unaligned b64 transfers also accept a !tla.vector_x2 register pair.
  let arguments = (ins Tla_TensorType:$source,
                       Optional<Tla_MaskSSAType>:$mask,
                       OptionalAttr<I32Attr>:$block_stride,
                       OptionalAttr<I32Attr>:$repeat_stride,
                       OptionalAttr<Tla_LoadDistAttr>:$load_dist,
                       OptionalAttr<UnitAttr>:$unaligned_ub_access);
  // Second result: dintlv even/odd vector only.
  let results = (outs AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type, Tla_MaskSSAType]>:$result,
                      Optional<Tla_VectorSSAType>:$result2);
  let assemblyFormat = [{
    $source (`mask` $mask^)? attr-dict `:`
    type($source) (`mask` qualified(type($mask))^)? `->` qualified(type($result)) (`,` qualified(type($result2))^)?
  }];
  let hasVerifier = 1;
}

def Tla_StoreOp : Tla_Op<"store", [AttrSizedOperandSegments]> {
  let summary = "Store";
  let description = [{
    Store vector or mask SSA into a UB tensor tile. Dispatch is by source type:

    * ``!tla.vector`` — data store. Optional predicate ``mask`` controls which
      lanes are written for supported aligned stores. ``unaligned_ub_access``
      uses the destination's valid length and lowers to ``vstus``/``vstas``.
      The caller must ensure that the valid length fits in the destination
      and is in ``[0, VL]`` elements.
      ``block_stride`` selects
      DATA_BLOCK_COPY BlockStore. PostMode UPDATE is ``tla.store_update``.
      Dual-source ``intlv_b8`` / ``intlv_b16`` / ``intlv_b32`` take a second
      ``!tla.vector`` (``source2``) and interleave even/odd lanes into the
      destination (AscendC ``StoreAlign`` / ``DIST_INTLV_*``).
    * ``!tla.mask`` — continuous-aligned MaskReg store (AscendC
      ``StoreAlign(..., MaskReg&)`` / ``DIST_NORM`` / ``psts``). Destination
      UB element type must be a b8/b16/b32/b64 scalar (int or float). Stores
      the full 32-byte mask register to the UB tile's 32-byte-aligned
      address. Predicate ``mask`` and ``unaligned_ub_access`` are not
      allowed. Lowers via ``ave.hir.masked_store <NORM_B8>`` on an ``i1``
      memref view to ``hivm.psts.b8``.

    Destination must be UB. Must be nested inside a ``tla.vec.func`` region.
  }];
  // Unaligned b64 transfers also accept a !tla.vector_x2 register pair.
  let arguments = (ins Tla_TensorType:$dest,
                       AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type, Tla_MaskSSAType]>:$source,
                       Optional<Tla_VectorSSAType>:$source2,
                       Optional<Tla_MaskSSAType>:$mask,
                       Optional<Tla_IntegerOrIndexType>:$block_stride,
                       OptionalAttr<Tla_StoreDistAttr>:$store_dist,
                       OptionalAttr<UnitAttr>:$unaligned_ub_access);
  let results = (outs);
  let assemblyFormat = [{
    $dest `,` $source (`,` $source2^)? (`mask` $mask^)? (`stride` $block_stride^)?
    attr-dict `:`
    type($dest) `,` qualified(type($source)) (`,` qualified(type($source2))^)?
    (`mask` qualified(type($mask))^)?
    (`block_stride` qualified(type($block_stride))^)?
  }];
  let hasVerifier = 1;
}

def Tla_PackOp : Tla_Op<"pack", [Pure]> {
  let summary = "Pack vector elements or predicates into a destination half";
  let description = [{
    For vectors, truncates integer elements to their low half of bits and
    places them in the selected destination half. For masks, compacts the
    source into the selected half of a predicate with twice as many lanes.
    A mask<256> source keeps 256 lanes instead: lane i of the selected half
    takes source lane 2 * i, and the other half is zero.
    The destination element type is determined by the result type.
  }];
  let arguments = (ins
      AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type, Tla_MaskSSAType]>:$src,
      Tla_RegPartAttr:$part);
  let results = (outs
      AnyTypeOf<[Tla_VectorSSAType, Tla_MaskSSAType]>:$result);
  let assemblyFormat = [{
    $src `,` $part attr-dict `:`
    qualified(type($src)) `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

def Tla_UnpackOp : Tla_Op<"unpack", [Pure]> {
  let summary = "Extend integer elements or predicates from the selected source half";
  let description = [{
    Reads the selected source half and widens integer elements. Signed
    integers sign-extend; unsigned integers zero-extend. Source and result
    must have matching signedness and the result element width is doubled.
    For masks, expands the selected source half into a predicate with half
    as many logical lanes.
  }];
  let arguments = (ins
      AnyTypeOf<[Tla_VectorSSAType, Tla_MaskSSAType]>:$src,
      Tla_RegPartAttr:$part);
  let results = (outs
      AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type, Tla_MaskSSAType]>:$result);
  let assemblyFormat = [{
    $src `,` $part attr-dict `:`
    qualified(type($src)) `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

def Tla_LoadUpdateOp : Tla_Op<"load_update", [AttrSizedOperandSegments]> {
  let summary = "PostMode UPDATE load (aligned or DATA_BLOCK_COPY)";
  let description = [{
    UB load with AscendC ``POST_MODE_UPDATE``. Results are the loaded
    vector or vector pair and the next-window ``!tla.ptr``.

    * Without ``block_stride``: continuous aligned load. ``post_update_stride``
      is an **element** count. DINTLV distributions return even and odd
      vectors through HIVM ``vldsx2.post``. NORM uses ``vldsx1.post`` for
      single-VL loads. A double-VL NORM load returns one ``!tla.vector_x2``
      and advances the pointer by the element stride.
    * With ``block_stride``: AscendC ``LoadAlign<T, DATA_BLOCK_COPY,
      POST_MODE_UPDATE>`` (``vsldb`` POST). Both ``block_stride`` and
      ``post_update_stride`` are 32B DataBlock counts. There is no HIVMC
      ``vsldb.post``, so VectorRegion lowers through an AIV bc that returns
      the hardware pointer.

    The frontend builds a coord-0 tile from the pointer and yields the tile.
    UnAlign UPDATE is not this op.
  }];
  let arguments = (ins Tla_TensorType:$source,
                       Tla_IntegerOrIndexType:$post_update_stride,
                       Optional<Tla_IntegerOrIndexType>:$block_stride,
                       Optional<Tla_MaskSSAType>:$mask,
                       OptionalAttr<Tla_LoadDistAttr>:$load_dist);
  let results = (outs AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type, Tla_MaskSSAType]>:$result,
                      Optional<Tla_VectorSSAType>:$result2,
                      Tla_PtrType:$next_ptr);
  let assemblyFormat = [{
    $source `post_update_stride` $post_update_stride
    (`block_stride` $block_stride^)? (`mask` $mask^)? attr-dict `:`
    type($source) `post_update_stride` qualified(type($post_update_stride))
    (`block_stride` qualified(type($block_stride))^)?
    (`mask` qualified(type($mask))^)?
    `->` qualified(type($result)) (`second` qualified(type($result2))^)?
    `,` qualified(type($next_ptr))
  }];
  let hasVerifier = 1;
}

def Tla_StoreUpdateOp : Tla_Op<"store_update", [AttrSizedOperandSegments]> {
  let summary = "PostMode UPDATE store (aligned or DATA_BLOCK_COPY)";
  let description = [{
    UB store with AscendC ``POST_MODE_UPDATE``. Result is the next-window
    ``!tla.ptr``. Optional predicate ``mask``.

    * Without ``block_stride``: continuous aligned store. ``post_update_stride``
      is an **element** count. NORM uses HIVM ``vstsx1.post`` for single-VL
      stores. A double-VL NORM store takes a register pair and a 64-lane mask
      and advances the pointer by the element stride. INTLV stores two
      vectors through ``vstsx2`` and advances the pointer after
      the write. INTLV writes two full vectors and requires no predicate.
    * With ``block_stride``: AscendC ``StoreAlign<T, DATA_BLOCK_COPY,
      POST_MODE_UPDATE>`` (``vsstb`` POST). Both strides are 32B DataBlock
      counts. There is no HIVMC ``vsstb.post``, so VectorRegion lowers through
      an AIV bc that returns the hardware pointer.

    The frontend builds a coord-0 tile from the pointer and yields the tile.
    UnAlign UPDATE is not this op.
  }];
  let arguments = (ins Tla_TensorType:$dest,
                       AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type, Tla_MaskSSAType]>:$source,
                       Tla_IntegerOrIndexType:$post_update_stride,
                       Optional<Tla_MaskSSAType>:$mask,
                       Optional<Tla_IntegerOrIndexType>:$block_stride,
                       Optional<Tla_VectorSSAType>:$source2,
                       OptionalAttr<Tla_StoreDistAttr>:$store_dist);
  let results = (outs Tla_PtrType:$next_ptr);
  let assemblyFormat = [{
    $dest `,` $source (`,` $source2^)? `post_update_stride` $post_update_stride
    (`mask` $mask^)? (`block_stride` $block_stride^)?
    attr-dict `:`
    type($dest) `,` qualified(type($source)) (`,` qualified(type($source2))^)?
    `post_update_stride` qualified(type($post_update_stride))
    (`mask` qualified(type($mask))^)?
    (`block_stride` qualified(type($block_stride))^)?
    `->` qualified(type($next_ptr))
  }];
  let hasVerifier = 1;
}

// UnAlign UPDATE: ``!tla.ureg`` is a separate SSA value (operand ureg_in /
// result ureg_out). Python omits ureg_in; ``tla-unalign-ureg`` fills it and
// inserts ``load_unalign_pre`` / ``create_ureg`` / ``store_unalign_post``.
// HIVM ``$cceVL``/``$eleSize`` = ``post_update_stride×sizeof(T)``;
// TLA ``next_ptr`` is the HW ``newPtr``.
def Tla_LoadUnalignPreOp : Tla_Op<"load_unalign_pre", []> {
  let summary = "LoadUnAlignPre (vldas); UnAlign load-side ureg head";
  let arguments = (ins Tla_TensorType:$source);
  let results = (outs Tla_UregType:$ureg);
  let assemblyFormat = [{
    $source attr-dict `:` type($source) `->` qualified(type($ureg))
  }];
}

def Tla_CreateUregOp : Tla_Op<"create_ureg", []> {
  let summary = "Create an empty !tla.ureg (HIVM init.vector.align.data)";
  let results = (outs Tla_UregType:$ureg);
  let assemblyFormat = [{
    attr-dict `:` qualified(type($ureg))
  }];
}

// Reset the accumulated byte offset in AR at the start of a compression stream.
def Tla_ClearSqueezeStateOp : Tla_Op<"clear_squeeze_state",
    [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Initialize the hardware address state of a compression stream";
  let assemblyFormat = "attr-dict";
}

def Tla_StoreUnalignPostOp : Tla_Op<"store_unalign_post",
    [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "StoreUnAlignPost (vstas); UnAlign store-side ureg flush";
  let description = [{
    Flushes the store-side ureg after the ``store_unalign_update`` whose ureg
    result is not taken as input by a later store UPDATE. ``dest`` is the next
    window Tensor (``make_tensor`` / ``make_tensor_like`` of ``next_ptr``, or the ``scf.for`` result
    that carries that Tensor). For compressed stores, ``dest`` is the
    most recent store's base window or its byte address. Inserted by ``tla-unalign-ureg``.
  }];
  let arguments = (ins Tla_UregType:$ureg, AnyTypeOf<[Tla_TensorType, I64]>:$dest,
                       DefaultValuedAttr<BoolAttr, "false">:$compressed);
  let assemblyFormat = [{
    $ureg `,` $dest attr-dict `:` qualified(type($ureg)) `,` type($dest)
  }];
}

def Tla_LoadUnalignUpdateOp : Tla_Op<"load_unalign_update", []> {
  let summary = "LoadUnAlign POST_MODE_UPDATE (vldus.post + ureg SSA; HW next_ptr)";
  let description = [{
    Loads one unaligned window. ``post_update_stride`` is an element count
    (AscendC ``postUpdateStride``). Python default ``None`` uses window
    ``origin_shape``. A single-register load accepts an effective stride in
    ``[0, VL]``. Lowering passes ``stride×sizeof(T)`` as HIVM ``$cceVL`` and
    returns the HW ``newPtr``. Python omits ``ureg_in``; ``tla-unalign-ureg``
    inserts ``load_unalign_pre`` and fills ``ureg_in`` from the prior UPDATE's
    ``ureg_out`` when the next window Tensor is that prior ``next_ptr``.
    With a second result, two transfers share one ureg and accept a stride in
    ``[0, 2 * VL]``.
    The results are deinterleaved at the storage width, or at b32 for b64.
  }];
  // !tla.vector_x2 uses the same UPDATE state with one register-pair value.
  let arguments = (ins Tla_TensorType:$source,
                       Tla_IntegerOrIndexType:$post_update_stride,
                       Optional<Tla_UregType>:$ureg_in);
  let results = (outs AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type]>:$result,
                      Optional<Tla_VectorSSAType>:$result2,
                      Tla_PtrType:$next_ptr,
                      Tla_UregType:$ureg_out);
  let assemblyFormat = [{
    $source `post_update_stride` $post_update_stride
    (`ureg_in` $ureg_in^)?
    attr-dict `:`
    type($source)
    `post_update_stride` qualified(type($post_update_stride))
    (`ureg_in` qualified(type($ureg_in))^)?
    `->` qualified(type($result)) (`second` qualified(type($result2))^)?
    `,` qualified(type($next_ptr)) `,` qualified(type($ureg_out))
  }];
  let hasVerifier = 1;
}

def Tla_StoreUnalignUpdateOp : Tla_Op<"store_unalign_update",
    [AttrSizedOperandSegments, DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Store a vector or mask to an unaligned UB address with ureg state";
  let description = [{
    For a vector source, ``post_update_stride`` is an element count
    (AscendC ``postUpdateStride``) in ``[0, VL]``. Lowers to ``vstus.post``.
    A zero stride writes zero elements and leaves the pointer at its current address.
    For a mask source, ``pstu`` packs one bit per lane and advances the UB
    pointer by a fixed amount. A b16 destination (16-byte aligned) takes
    ``!tla.mask<128>`` and advances 8 elements. A b32 destination (8-byte aligned)
    takes ``!tla.mask<64>`` and advances 2 elements.
    Python omits ``ureg_in``; ``tla-unalign-ureg`` inserts ``create_ureg``,
    fills ``ureg_in``, and places ``store_unalign_post`` after the ureg that
    is not taken by a later store UPDATE. With ``compressed`` set, a vector store
    uses the byte count that hardware recorded during ``squeeze`` and requires a
    zero explicit stride.
    Compressed stores use the supplied ``dest`` and share the hardware write
    offset. In this mode ``next_ptr`` represents the base address used by the
    store so the compiler can use it for the final tail writeback.
    With a second source, the two vectors are interleaved at the storage
    width (b32 for b64) and stored in two transfers that share one ureg.
    Dual UPDATE accepts a stride in ``[0, 2 * VL]``.
  }];
  // !tla.vector_x2 uses the same UPDATE state with one register-pair value.
  let arguments = (ins Tla_TensorType:$dest,
                       AnyTypeOf<[Tla_VectorSSAType, Tla_VectorSSAx2Type, Tla_MaskSSAType]>:$source,
                       Tla_IntegerOrIndexType:$post_update_stride,
                       Optional<Tla_UregType>:$ureg_in,
                       Optional<Tla_VectorSSAType>:$source2,
                       DefaultValuedAttr<BoolAttr, "false">:$compressed);
  let results = (outs Tla_PtrType:$next_ptr,
                      Tla_UregType:$ureg_out);
  let assemblyFormat = [{
    $dest `,` $source (`,` $source2^)? `post_update_stride` $post_update_stride
    (`ureg_in` $ureg_in^)?
    attr-dict `:`
    type($dest) `,` qualified(type($source)) (`,` qualified(type($source2))^)?
    `post_update_stride` qualified(type($post_update_stride))
    (`ureg_in` qualified(type($ureg_in))^)?
    `->` qualified(type($next_ptr)) `,` qualified(type($ureg_out))
  }];
  let hasVerifier = 1;
}

// Global-memory scalar atomics on an element address.
//
// SIMD regions have no per-lane address state: one dynamic execution updates
// one address. The pointer carries the element type and address space, exactly
// as the SIMT counterpart does, so the caller computes the element address and
// the operation performs no coordinate folding. Both ops return the value the
// instruction replaced (the fetching form).

def Tla_SimdAtomicAddOp : Tla_Op<"simd_atomic_add", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "SIMD scalar atomic add on a global-memory element address";
  let description = [{
    Atomically add one scalar to the global-memory element ``ptr`` addresses,
    from the scalar part of a ``tla.vector`` or ``tla.cube`` region: called
    directly in either region, never inside a ``tla.vec.func``. No coordinate
    is folded: the pointer is the element address, usually
    ``t.ptr_with_coord`` for the first element of a view, or another pointer
    built inside the region.

    The pointee fixes the element type: ``i32``, ``ui32``, ``i64``, ``ui64``
    or ``f32``, and the address space must be ``gm``. The operation returns the
    value it replaced; a returned ``ui32``/``ui64`` value can be written
    straight back to a tensor of the same type.

    The arch-op lowering pass (``tla-lower-block-idx``) rewrites the operation
    into ``llvm.inttoptr`` + ``llvm.call_intrinsic
    "llvm.hivm.atom.ADD.G.<type>"``; ``tla-lower-ptr`` only turns its
    ``!tla.ptr`` operand into an i64 byte address.
  }];
  let arguments = (ins Tla_PtrType:$ptr, Tla_ScalarValueType:$value);
  let results = (outs Tla_ScalarValueType:$result);
  let hasVerifier = 1;
  let assemblyFormat = [{
    $ptr `,` $value attr-dict `:` qualified(type($ptr)) `,` type($value) `->` type($result)
  }];
}

def Tla_SimdAtomicExchOp : Tla_Op<"simd_atomic_exch", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "SIMD scalar atomic exchange on a global-memory element address";
  let description = [{
    Atomically replace the global-memory element ``ptr`` addresses with
    ``value`` and return the replaced value, from a ``tla.vector`` or
    ``tla.cube`` region. Address semantics match ``tla.simd_atomic_add``: the
    pointer is the element address and no coordinate is folded.

    The pointee must be ``ui32`` or ``ui64`` and in ``gm``; these are the forms
    the hardware exchange instruction provides. The arch-op lowering pass
    (``tla-lower-block-idx``) rewrites the operation into
    ``llvm.hivm.atom.EXCH.G.<u32|u64>``.
  }];
  let arguments = (ins Tla_PtrType:$ptr, Tla_ScalarValueType:$value);
  let results = (outs Tla_ScalarValueType:$result);
  let hasVerifier = 1;
  let assemblyFormat = [{
    $ptr `,` $value attr-dict `:` qualified(type($ptr)) `,` type($value) `->` type($result)
  }];
}
