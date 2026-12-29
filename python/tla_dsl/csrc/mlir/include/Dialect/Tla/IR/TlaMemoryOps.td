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
// Memory-to-memory data movement: copy, copy_mx, img2col and fill, plus the parameter
// bundle tla.copy takes on the L0C->dst path.
//
// tla.load / tla.store are not here: they move UB <-> vector register and are
// only valid inside a tla.vec.func, so they live in TlaSimdOps.td.
//
// Included by Dialect/Tla/IR/Tla.td, the file mlir-tblgen is run on.
//===----------------------------------------------------------------------===//

def Tla_CopyL0C2DstParamsOp : Tla_Op<"CopyL0C2DstParams", [Pure, AttrSizedOperandSegments]> {
  let summary = "CopyL0C2DstParams op";
  let arguments = (ins
  // attributes
    I64Attr:$unit_flag,
    BoolAttr:$relu_enable,
    Tla_QuantModeAttr:$quant_mode,
    Tla_L0C2UBModeAttr:$l0c2ub_mode,
  // operands
    Optional<F32>:$quant_scale,
    Optional<I32>:$quant_offset,
    Optional<Tla_TensorType>:$quant_tensor
  );
  let results = (outs Tla_CopyL0C2DstParamsType:$params);
  let hasVerifier = 1;
}

def Tla_CopyL12UBParamsOp : Tla_Op<"CopyL12UBParams", [Pure]> {
  let summary = "Select the destination vector core for an L1-to-UB copy.";
  let arguments = (ins Tla_L12UBModeAttr:$l12ub_mode);
  let results = (outs Tla_CopyL12UBParamsType:$params);
}

// Same pattern as CopyL0C2DstParams: a typed params SSA produced by a dedicated
// op, then attached as tla.copy's single optional $params. left/right/value_bits
// are required i64 so residual pad can be runtime SSA without putting Optional
// operands on tla.copy itself (avoids AttrSizedOperandSegments on copy).
def Tla_CopyPadParamsOp : Tla_Op<"CopyPadParams", [Pure]> {
  let summary = "GM→UB DataCopyPad params op";
  let description = [{
    Bundles AscendC ``DataCopyPadExtParams`` fields for a GM→UB ``tla.copy``.
    Presence of this value as ``tla.copy``'s ``params`` means pad is enabled;
    ``params`` absent keeps the exact-byte two-arg path. ``left`` / ``right`` /
    ``value_bits`` are always supplied (constants or SSA).
  }];
  let arguments = (ins I64:$left, I64:$right, I64:$value_bits);
  let results = (outs Tla_CopyPadParamsType:$params);
  let assemblyFormat = [{
    $left `,` $right `,` $value_bits attr-dict `:`
    type($left) `,` type($right) `,` type($value_bits)
  }];
}

def Tla_CopyOp : Tla_Op<"copy", []> {
  let summary = "Copy";
  let description = [{
    Copy between tensors/views in different address spaces. Cube data-path
    copies (GM->L1, L1->L0A, L1->L0B, L0C->GM, L0C->UB, L0C->L1, L1->UB, L1->BiasTable) must be nested
    inside a ``tla.cube`` region; vector staging copies (GM->UB, UB->GM, UB->L1)
    must be nested inside a ``tla.vector`` region.

    UB-to-GM and L0C-to-GM copies support atomic add, max, and min in the
    GM element type. An absent or none atomic_mode performs an ordinary copy.

    ``src_cache_policy`` / ``dst_cache_policy`` carry a ``SetL2CacheHint`` for the
    GM endpoint of the copy (default NORMAL). Frontend entry is
    ``tla.copy(..., cache_policy=)``; both attrs lower to a trailing ``i64``
    on the GM-side BC stub.

    Optional ``params`` is either ``!tla.copy_l0c2dst_params`` (L0C→dst fixpipe
    knobs), ``!tla.copy_l12ub_params`` (L1→UB core selection), or
    ``!tla.copy_pad_params`` (DataCopyPad). Pad lowering appends
    ``pad_enable,left,right,value_bits`` after ``gmCachePolicy`` on normal GM→UB stubs.

    ``compact`` selects packed UB rows on the Ascend 950 RowMajor GM↔UB routes.
    L1-to-UB block geometry comes from the tensor layouts. Paired VectorLayout
    views copy a contiguous run, and paired RowMajor views copy one block per
    row. L1-to-BiasTable also supports both of these layout pairs.

    A microscaling (MX) L1->L0A/L0B load is ``tla.copy_mx``, which carries the
    operand's e8m0 scale block. The frontend spells that as ``tla.copy`` with a
    ``scale=`` argument, mirroring AscendC's five-argument ``LoadData``, but it
    lowers to the separate op.
  }];
  let arguments = (ins
    Tla_TensorType:$dst, Tla_TensorType:$src,
    Optional<AnyTypeOf<[Tla_CopyL0C2DstParamsType, Tla_CopyL12UBParamsType, Tla_CopyPadParamsType]>>:$params,
    OptionalAttr<Tla_AtomicModeAttr>:$atomic_mode,
    OptionalAttr<Tla_CachePolicyAttr>:$src_cache_policy,
    OptionalAttr<Tla_CachePolicyAttr>:$dst_cache_policy,
    UnitAttr:$compact);
  let assemblyFormat = [{
    $dst `,` $src (`,` $params^)? attr-dict `:`
    qualified(type($dst)) `,` qualified(type($src)) (`,` qualified(type($params))^)?
  }];
  let hasVerifier = 1;
}

def Tla_CopyMxOp : Tla_Op<"copy_mx", []> {
  let summary = "Microscaling (MX) L1->L0 copy";
  let description = [{
    Copy an MX operand tile from L1 to L0A/L0B, attaching its shared-exponent
    scale block. Must be nested inside a ``tla.cube`` region.

    A separate op from ``tla.copy`` so that the plain copy keeps a fixed operand
    shape. The frontend still spells this as ``tla.copy(dst, src, scale=...)``,
    mirroring AscendC, where the MX load is the five-argument overload of
    ``LoadData`` rather than a distinct entry point.

    On this hardware the scale is consumed by the *load*, not by the matmul:
    ``tla.mmad_mx`` takes no scale operand, and the MX association is
    established when the operand lands in L0.

    ``scale`` is an L1 tile of OCP ``e8m0`` shared exponents, one per
    ``MX_SCALE_GROUP_NUM`` (32) elements along K. Its element type is the
    dialect's own ``!tla.f8e8m0`` (``tla.Float8E8M0`` on the Python side); like
    the other cube element formats it carries no LLVM lowering, so at the
    memref boundary it is buffered as i8, one byte per exponent. It must be
    tagged ``zZMxScale`` for an L1A and ``nNMxScale`` for an L1B.

    The destination L0 tile is what makes the matmul an MX matmul, so it must be
    consumed by ``tla.mmad_mx`` rather than ``tla.mmad``.
  }];
  let arguments = (ins Tla_TensorType:$dst, Tla_TensorType:$src, Tla_TensorType:$scale);
  let assemblyFormat = [{
    $dst `,` $src `,` $scale attr-dict `:`
    qualified(type($dst)) `,` qualified(type($src)) `,` qualified(type($scale))
  }];
  let hasVerifier = 1;
}

def Tla_Img2colOp : Tla_Op<"img2col", []> {
  let summary = "img2col L1->L0 load";
  let description = [{
    Load a tile from an L1 feature map into L0A or L0B, expanding it on the way
    with the hardware img2col unit. Must be nested inside a ``tla.cube`` region.

    This is the only conv-specific instruction in the dialect. It turns an
    ``(hi, wi)`` feature-map window into the implicit-GEMM matrix
    ``(M, K) = (ho * wo, cin1 * kh * kw * C0)``, applying padding, stride and
    dilation as it goes; what comes out of it is an ordinary L0 operand that
    ``tla.mmad`` consumes with no knowledge that a convolution is happening.
    Convolution is therefore a property of the *load*, not of the matmul.

    ``dst`` is an L0A ``zN`` or L0B ``nZ`` tile in ``(M, K)`` order.
    Hardware automatically arranges the L0B result in ``nZ``. Its shape and
    coordinate give the extents and start points of the expanded matrix window.

    ``src`` is the L1 feature-map tile. The feature-map extent
    (``fmap_h``/``fmap_w``) is passed explicitly rather than read off the tile,
    because the L1 tile is a flat NC1HWC0 run of bytes whose logical rows are
    ``hi * wi``, not a 4-D spatial view.

    ``pad_*`` is the padding of *this* block, not of the whole problem: a tiled
    convolution pads only the blocks that touch the feature-map border, so these
    are runtime values. Padding is filled with ``pad_value``.

    ``repeat_stride`` / ``repeat_time`` / ``repeat_mode`` describe a multi-iteration
    load along the expanded matrix's M axis (mode 0) or K axis (mode 1).
    The runtime derives the outer fractal stride from the destination layout.
    It must be a positive multiple of 512 bytes and fit in an unsigned 16-bit
    field in fractal units.

    Geometry operands are ``index``. Filter extents must be constants in
    1..511; source channels and destination K extent/coordinate must be static.
    The source descriptor supplies channelSize independently of the K window.
    K extents and coordinates are C0-aligned: a window may start and end inside
    one C1 slice (filter_h * filter_w * C0 elements) and may straddle a slice
    boundary. It must stay within the source channel/filter extent. Channel count and
    K extent fit in 1..65535, and the K coordinate in 0..65535. Feature-map
    extent, padding, stride and dilation may be runtime values.
  }];
  let arguments = (ins Tla_TensorType:$dst, Tla_TensorType:$src,
                       Index:$fmap_h, Index:$fmap_w,
                       Index:$filter_h, Index:$filter_w,
                       Index:$stride_h, Index:$stride_w,
                       Index:$dilation_h, Index:$dilation_w,
                       Index:$pad_left, Index:$pad_right,
                       Index:$pad_top, Index:$pad_bottom,
                       I32Attr:$pad_value,
                       DefaultValuedAttr<I32Attr, "0">:$repeat_stride,
                       DefaultValuedAttr<I32Attr, "1">:$repeat_time,
                       DefaultValuedAttr<I32Attr, "0">:$repeat_mode);
  let assemblyFormat = [{
    $dst `,` $src `,` `fmap` `(` $fmap_h `,` $fmap_w `)`
    `filter` `(` $filter_h `,` $filter_w `)`
    `stride` `(` $stride_h `,` $stride_w `)`
    `dilation` `(` $dilation_h `,` $dilation_w `)`
    `pad` `(` $pad_left `,` $pad_right `,` $pad_top `,` $pad_bottom `)`
    attr-dict `:` qualified(type($dst)) `,` qualified(type($src))
  }];
  let hasVerifier = 1;
}

def Tla_LoadImg2LocalOp : Tla_Op<"loadimg2local", []> {
  let summary = "AIPP image load GM->L1";
  let description = [{
    Load a crop of a GM image into a contiguous L1 tensor, applying the
    AIPP configuration. Must be nested inside a ``tla.cube`` region.

    ``src`` is a GM ``u8`` image: the Y plane for ``YUV420SP_U8``, the packed
    pixels for every other format. ``src_uv`` is the interleaved UV plane. It is
    present exactly for ``YUV420SP_U8`` when the format is a constant, and
    always with a runtime format, since the callee cannot tell whether it reads
    the plane. Both are flat ``RowMajor`` or ``VectorLayout`` runs; the image
    geometry comes from ``window``, not from the tensor shapes, which only
    bound the storage.

    ``window`` holds the fields of Ascend C's ``LoadImageToLocalParams`` in
    pixels: source width, crop start x, crop start y, crop width, crop height,
    then the top, bottom, left and right padding.

    ``format`` and the configuration hold the arguments of Ascend C's
    ``SetAippFunctions``. ``format`` is an ``AippInputFormat`` enumerator.
    ``padding`` is the spatial padding mode followed by the constant fill value
    of channels 0..3, as bit patterns of the destination type. ``swap`` is
    ``[rb, uv, ax]`` as 0/1. ``channel_padding`` is the channel padding mode
    followed by the fill value as a bit pattern of the destination type.
    ``dtc`` is the type conversion: the ``u8`` mean of channels 0..2, then the
    ``f16`` minimum and the ``f16`` scale of channels 0..2, the latter two as
    ``f16`` bit patterns. ``csc`` is the color space conversion: 1 when enabled,
    the nine ``int16`` matrix entries in row-major order, the three input biases
    and the three output biases. ``single_line`` reads one source row for every
    output row.

    Every operand after the planes is a constant or a runtime value. A constant
    out of range, or constants that break a rule, is rejected; a runtime value
    must satisfy the same rules, and the crop must lie inside the source image.

    The output is ``(rows, columns, channels)`` with ``rows = crop height + top
    + bottom padding`` (1 in single-line mode, or without top/bottom padding in
    constant padding mode) and ``columns = crop width + left + right padding``;
    ``channels`` is 32 bytes per destination element, or 4, by the channel
    padding mode. The scratch and the destination are checked against it where
    the values it follows from are static. On 3510 the preprocessing runs as
    scalar loops through a 256 KiB per-block GM scratch, so the output must fit
    in that scratch.
  }];
  let arguments = (ins Tla_TensorType:$dst, Tla_TensorType:$src,
                       Optional<Tla_TensorType>:$src_uv,
                       Index:$src_w,
                       Index:$crop_x, Index:$crop_y, Index:$crop_w, Index:$crop_h,
                       Index:$pad_top, Index:$pad_bottom, Index:$pad_left, Index:$pad_right,
                       Index:$format,
                       Index:$padding_mode,
                       Index:$padding_value_0, Index:$padding_value_1,
                       Index:$padding_value_2, Index:$padding_value_3,
                       Index:$swap_rb, Index:$swap_uv, Index:$swap_ax,
                       Index:$channel_padding_mode, Index:$channel_padding_value,
                       Index:$mean_0, Index:$mean_1, Index:$mean_2,
                       Index:$min_0, Index:$min_1, Index:$min_2,
                       Index:$var_0, Index:$var_1, Index:$var_2,
                       Index:$csc_enable,
                       Index:$csc_r0c0, Index:$csc_r0c1, Index:$csc_r0c2,
                       Index:$csc_r1c0, Index:$csc_r1c1, Index:$csc_r1c2,
                       Index:$csc_r2c0, Index:$csc_r2c1, Index:$csc_r2c2,
                       Index:$csc_bias_in_0, Index:$csc_bias_in_1, Index:$csc_bias_in_2,
                       Index:$csc_bias_out_0, Index:$csc_bias_out_1, Index:$csc_bias_out_2,
                       Index:$single_line);
  let assemblyFormat = [{
    $dst `,` $src (`,` $src_uv^)?
    `window` `(` $src_w `,` $crop_x `,` $crop_y `,` $crop_w `,` $crop_h `,`
                  $pad_top `,` $pad_bottom `,` $pad_left `,` $pad_right `)`
    `format` `(` $format `)`
    `padding` `(` $padding_mode `,` $padding_value_0 `,` $padding_value_1 `,`
                  $padding_value_2 `,` $padding_value_3 `)`
    `swap` `(` $swap_rb `,` $swap_uv `,` $swap_ax `)`
    `channel_padding` `(` $channel_padding_mode `,` $channel_padding_value `)`
    `dtc` `(` $mean_0 `,` $mean_1 `,` $mean_2 `,` $min_0 `,` $min_1 `,` $min_2 `,`
             $var_0 `,` $var_1 `,` $var_2 `)`
    `csc` `(` $csc_enable `,` $csc_r0c0 `,` $csc_r0c1 `,` $csc_r0c2 `,`
             $csc_r1c0 `,` $csc_r1c1 `,` $csc_r1c2 `,` $csc_r2c0 `,` $csc_r2c1 `,`
             $csc_r2c2 `,` $csc_bias_in_0 `,` $csc_bias_in_1 `,` $csc_bias_in_2 `,`
             $csc_bias_out_0 `,` $csc_bias_out_1 `,` $csc_bias_out_2 `)`
    `single_line` `(` $single_line `)`
    attr-dict `:`
    qualified(type($dst)) `,` qualified(type($src)) (`,` qualified(type($src_uv))^)?
  }];
  let hasVerifier = 1;
}

def Tla_FillOp : Tla_Op<"fill", []> {
  let summary = "Fill a region of an L1 tile with a bit pattern";
  let description = [{
    Fill ``dst`` with ``value`` over the region ``[coord, coord + shape)``.
    Cube only: i16/ui16/f16/bf16/i32/ui32/f32 and packed fp4/fp8 operands
    use ``zN`` or ``nZ``; E8M0 scale tiles use ``zZMxScale`` or ``nNMxScale``.

    ``value`` carries an encoded storage pattern in i32. Wider destinations
    use their low 16 or full 32 bits; packed fp4/fp8 and E8M0 use a repeated
    uint16 pattern. Numeric conversion belongs to the frontend.
    The device helper rounds the start and end up to complete physical fill
    units. Operands use 32-byte C0 columns; scales use 16-by-2 (32-byte)
    fractals. A partial leading unit is untouched. The final unit may include
    physical Padding beyond the logical extent, which must fit the allocation.
    Empty regions are no-ops.
  }];
  let arguments = (ins Tla_TensorType:$dst, I32:$value,
                         Tla_CoordType:$coord, Tla_ShapeType:$shape);
  let assemblyFormat = [{
    $dst `,` $value `,` $coord `,` $shape attr-dict `:`
    qualified(type($dst)) `,` type($value) `,` type($coord) `,` type($shape)
  }];
  let hasVerifier = 1;
}
