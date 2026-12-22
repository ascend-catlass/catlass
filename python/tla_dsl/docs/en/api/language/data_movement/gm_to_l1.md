---
nav_order: 31
---

# GM to L1 data movement (tla.copy)

[Language Reference](../index.md) | [API Quick Reference](../../quick_reference.md)

[Data Movement](index.md)

API: `tla.copy`

## Prototype

```python
tla.copy(dst: Tensor, src: Tensor, params: CopyParams | None = None, *, scale: Tensor | None = None, cache_policy: CachePolicy | None = None) -> None
```

Shared description and constraints are in [tla.copy](index.md#tla-copy). This page covers only **GM to L1**.

## Description

Copy a matrix block or a one-dimensional vector from GM into L1, for a later L1 to L0 or L1 to biasbuf copy. A one-dimensional `VectorLayout` can pad the left and right of the innermost axis. A row-major destination uses `zN`, and a column-major destination uses `nZ`. The copy rearranges the data into fractals. A GM buffer that is already stored as `zN` or `nZ` is moved as a whole block and is not rearranged again. The `f8e8m0` shared exponent does not use this route. See [GM to L1 (MX scale)](gm_to_l1_mx.md).

## Parameters

- `dst` (`Tensor`, required): L1 tile.
- `src` (`Tensor`, required): GM tile.
- `params` (positional, omitted by default): Omit it for a matrix copy. For left and right padding of a one-dimensional `VectorLayout`, use `tla.params.CopyPadParams`. When omitted, each field takes the default in the table below. Fields are in the table "tla.params.CopyPadParams".
- `scale` (keyword only): Omit it.
- `cache_policy` (keyword only, omitted by default): Optional. It applies to the GM source. The value is `tla.params.CachePolicy.NORMAL` or `tla.params.CachePolicy.DISABLE`.

### Fields

Table: `tla.params.CopyPadParams`

| Field | Type | Default | Description |
|---|---|---|---|
| `left_padding` | compile-time `int`, or a runtime integer or index SSA | `0` | Number of elements padded on the left of the innermost axis. It must not be `bool`, `tla.Bool`, or `i1`. Used only for "one-dimensional vector, left and right padding" in the support table on this page. |
| `right_padding` | Same as `left_padding` | `0` | Number of elements padded on the right of the innermost axis. |
| `padding_value` | Depends on the source element dtype. See Constraints. | `0` | Value written into the padding region. `0` is zero fill. |

## Constraints

- On Ascend 950, two views of logical rank 3, `(B, M, N)`, enable batched GM to L1 layout conversion. `f8e4m3fn` and `f8e5m2` support RowMajor to zN and ColumnMajor to nZ. The four GM MX scale routes for `f8e8m0` are in [the MX scale section](gm_to_l1_mx.md). The batch count comes from `origin_shape[0]`. The source and destination matrix pitches each come from the leading-dimension stride of that layout, in elements. Inner matrix strides keep their two-dimensional meaning. The logical extents on both ends must match, including runtime values. When the batch count or a matrix extent is zero, no DMA is issued. Other three-dimensional layout and dtype combinations fail at compile time and do not fall back to a two-dimensional copy.
- A batched copy requires `params=None` and `scale=None`. The batch count is 0 to 65535. The destination batch stride is positive, 32-byte aligned, and no more than 65535 blocks of 32 bytes. Runtime geometry must meet the same constraints. The caller provides enough underlying storage and keeps the destination matrices from overlapping. An interleaved NZ layout is allowed.
- A contiguous flat `GM` to `L1` copy uses rank-1 `VectorLayout` (see the support table on this page). Left and right padding is applied only on that axis. Dtypes are in "one-dimensional vector, left and right padding" in the support table on this page. A matrix copy omits `params`.
- A padding side count must not be bool, `tla.Bool`, or i1. A static side must satisfy padding bytes ≤ 32. When both extents are static, the destination innermost axis is at least the source innermost axis plus `left_padding` plus `right_padding`.
- Pass a static `padding_value` according to the source element dtype. `i1` uses `bool` or `tla.Bool`. Integer types use a bare `int` or a Numeric of the same type. `f16`, `bf16`, `f32`, and `f64` use a bare `float` or a Numeric of the same type. For `hif8`, pass an integer and use its low 8 bits as the padding byte.
- A runtime `padding_value` accepts an integer or `index` value, and its bits are interpreted as the source element dtype. The padding value for `i1` must be static.
- `i64`, `u64`, and `f64` support only zero fill. A static padding value must be `0`. When a runtime value is passed, the backend always fills `0`.
- **Prepacked `GM` tile:** A buffer already stored in fractal order can be described with a `zN` tag or a transposed `nZ` tag and copied to an L1 tile of the same layout, without rearranging the data. A GM source tag uses only aligned `zN` / `nZ`. `zNUnAlign`, which stores the M axis compactly, is for UB to L1. `zNUnAlign` on the GM side means an NC1HWC0 feature map for `tla.experimental.img2col`. Capacity on both ends must cover the padding: `zN` has `ceil(M/16) * 16` rows, and `nZ` has `ceil(M/C0) * C0` rows and `ceil(N/16) * 16` columns. The copy moves whole fractals, and the last row group is moved in full as well.

## Support table

Table: matrix and vector copy

| `src_addr` | `src_layout` | `dst_addr` | `dst_layout` | `dtypes` |
|----------|------------|----------|------------|--------|
|`gm`|`RowMajor`|`l1`|`zN`|`f32`,`f16`,`bf16`,`i8`,`i1`,`hif8`,`i16`,`i32`,`u8`,`u16`,`u32`,`f8e4m3fn`,`f8e5m2`,`f4e2m1`,`f4e1m2`|
|`gm`|`ColumnMajor`|`l1`|`nZ`|`f32`,`f16`,`bf16`,`i8`,`i1`,`hif8`,`i16`,`i32`,`u8`,`u16`,`u32`,`f8e4m3fn`,`f8e5m2`,`f4e2m1`,`f4e1m2`|
|`gm`|`zN`|`l1`|`zN`|`f32`,`f16`,`bf16`,`i8`,`i16`,`i32`,`u8`,`u16`,`u32`,`i1`,`hif8`,`f8e4m3fn`,`f8e5m2`,`f4e2m1`,`f4e1m2`|
|`gm`|`nZ`|`l1`|`nZ`|`f32`,`f16`,`bf16`,`i8`,`i16`,`i32`,`u8`,`u16`,`u32`,`i1`,`hif8`,`f8e4m3fn`,`f8e5m2`,`f4e2m1`,`f4e1m2`|
|`gm`|`zNUnAlign`|`l1`|`zNUnAlign`|`f16`,`bf16`,`f32`,`i32`,`u32`,`i8`,`u8`,`hif8`,`f8e4m3fn`,`f8e5m2`|
|`gm`|`VectorLayout`|`l1`|`VectorLayout`|`f32`,`f16`,`bf16`,`i8`,`i1`,`i16`,`i32`,`i64`,`u8`,`u16`,`u32`,`u64`,`f64`,`f8e4m3fn`,`f8e5m2`,`hif8`|

Table: one-dimensional vector, left and right padding

| `src_addr` | `src_layout` | `dst_addr` | `dst_layout` | `dtypes` |
|----------|------------|----------|------------|--------|
|`gm`|`VectorLayout`|`l1`|`VectorLayout`|`f32`,`f16`,`bf16`,`i32`,`u32`,`i16`,`u16`,`i8`,`u8`,`i1`,`i64`,`u64`,`f64`,`hif8`|

## Example

A 16 by 32 Float16 matrix. The row-major GM tile has row stride 32 and the L1 destination is `zN`. The column-major GM tile has column stride 1 and row stride 16, and the L1 destination is `nZ`. A matrix copy omits `params`. A name ending in `_addr` is an address received by the kernel.

```python
with tla.cube():
    # Float16, row-major to zN
    gm_row = tla.make_tensor(
        tla.make_ptr(tla.Float16, gm_row_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(16, 32),
            tla.make_stride(32, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    l1_zn = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    tla.copy(l1_zn, gm_row)
    # Bypass L2
    tla.copy(l1_zn, gm_row, cache_policy=tla.params.CachePolicy.DISABLE)
    # Use L2
    tla.copy(l1_zn, gm_row, cache_policy=tla.params.CachePolicy.NORMAL)

    # Float16, column-major to nZ
    gm_col = tla.make_tensor(
        tla.make_ptr(tla.Float16, gm_col_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(16, 32),
            tla.make_stride(1, 16),
            layoutTag=tla.arch.ColumnMajor,
        ),
    )
    l1_nz = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.nZ),
    )
    tla.copy(l1_nz, gm_col)
```

Both ends of a batch have logical shape `(2, 16, 16)`. The C0 of an 8-bit element is 32, so each L1 batch is allocated as 16 by 32. `f8e4m3fn` takes RowMajor to `zN`, and `f8e5m2` takes ColumnMajor to `nZ`. Omit `params` and `scale`.

```python
with tla.cube():
    # Batch: Float8E4M3FN, row-major to zN
    gm_batch_row = tla.make_tensor(
        tla.make_ptr(tla.Float8E4M3FN, gm_batch_row_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(2, 16, 16),
            tla.make_stride(256, 16, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    l1_batch_zn = tla.make_tensor(
        tla.allocate(2 * 16 * 32, tla.Float8E4M3FN, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((2, 16, 16), tla.Float8E4M3FN, tla.arch.zN),
    )
    tla.copy(l1_batch_zn, gm_batch_row)

    # Batch: Float8E5M2, column-major to nZ
    gm_batch_col = tla.make_tensor(
        tla.make_ptr(tla.Float8E5M2, gm_batch_col_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(2, 16, 16),
            tla.make_stride(256, 1, 16),
            layoutTag=tla.arch.ColumnMajor,
        ),
    )
    l1_batch_nz = tla.make_tensor(
        tla.allocate(2 * 16 * 32, tla.Float8E5M2, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((2, 16, 16), tla.Float8E5M2, tla.arch.nZ),
    )
    tla.copy(l1_batch_nz, gm_batch_col)
```

A GM buffer that is already fractal-packed uses the same `zN` or `nZ` tag on both ends. `zNUnAlign` on GM is the NC1HWC0 feature map for `img2col`, and both ends use that tag. This tile is 12 by 16 Float16.

```python
with tla.cube():
    # Float16, both ends are zN
    gm_zn = tla.make_tensor(
        tla.make_ptr(tla.Float16, gm_zn_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    l1_zn = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    tla.copy(l1_zn, gm_zn)

    # Float16, both ends are nZ
    gm_nz = tla.make_tensor(
        tla.make_ptr(tla.Float16, gm_nz_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.nZ),
    )
    l1_nz = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.nZ),
    )
    tla.copy(l1_nz, gm_nz)

    # Float16, both ends are zNUnAlign
    gm_unalign = tla.make_tensor(
        tla.make_ptr(tla.Float16, gm_unalign_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout_with_tag((12, 16), tla.Float16, tla.arch.zNUnAlign),
    )
    l1_unalign = tla.make_tensor(
        tla.allocate(12 * 16, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((12, 16), tla.Float16, tla.arch.zNUnAlign),
    )
    tla.copy(l1_unalign, gm_unalign)
```

A vector uses `VectorLayout` on both ends, with the same length when there is no padding. Padding is added on that one axis. A source of 16 elements with one element on each side needs a destination of length 18. The Float32 padding value is a `float`, and the two sides are 8 bytes together. The Int8 padding value is an `int`. Only the left side is filled, one byte, and the destination length is 17.

```python
with tla.cube():
    # Float32, both ends are 1D vectors
    gm_f32 = tla.make_tensor(
        tla.make_ptr(tla.Float32, gm_f32_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(16),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    l1_f32 = tla.make_tensor(
        tla.allocate(16, tla.Float32, tla.AddressSpace.l1, 32),
        tla.make_layout(
            tla.make_shape(16),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    tla.copy(l1_f32, gm_f32)

    # Float32 vector: one element on each side
    l1_f32_pad = tla.make_tensor(
        tla.allocate(18, tla.Float32, tla.AddressSpace.l1, 32),
        tla.make_layout(
            tla.make_shape(18),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    tla.copy(l1_f32_pad, gm_f32, tla.params.CopyPadParams(left_padding=1, right_padding=1, padding_value=0.0))

    # Int8: integer pad on the left only
    gm_i8 = tla.make_tensor(
        tla.make_ptr(tla.Int8, gm_i8_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(16),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    l1_i8_pad = tla.make_tensor(
        tla.allocate(17, tla.Int8, tla.AddressSpace.l1, 32),
        tla.make_layout(
            tla.make_shape(17),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    tla.copy(l1_i8_pad, gm_i8, tla.params.CopyPadParams(left_padding=1, right_padding=0, padding_value=0))
```

The padding value of `i1` must be a static `bool`. `hif8` takes an integer and uses its low 8 bits. `f64` can only be filled with `0.0`. One Float64 is 8 bytes, so one element on each side is 16 bytes. The source has 4 elements and the destination has 6.

```python
with tla.cube():
    # i1: static bool, left side only
    gm_i1 = tla.make_tensor(
        tla.make_ptr(tla.Bool, gm_i1_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(16),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    l1_i1 = tla.make_tensor(
        tla.allocate(17, tla.Bool, tla.AddressSpace.l1, 32),
        tla.make_layout(
            tla.make_shape(17),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    tla.copy(l1_i1, gm_i1, tla.params.CopyPadParams(left_padding=1, right_padding=0, padding_value=False))

    # hif8: integer low 8 bits, right side only
    gm_hif8 = tla.make_tensor(
        tla.make_ptr(tla.HiFloat8, gm_hif8_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(16),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    l1_hif8 = tla.make_tensor(
        tla.allocate(17, tla.HiFloat8, tla.AddressSpace.l1, 32),
        tla.make_layout(
            tla.make_shape(17),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    tla.copy(l1_hif8, gm_hif8, tla.params.CopyPadParams(left_padding=0, right_padding=1, padding_value=0))

    # f64: only 0.0, one element each side
    gm_f64 = tla.make_tensor(
        tla.make_ptr(tla.Float64, gm_f64_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(4),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    l1_f64 = tla.make_tensor(
        tla.allocate(6, tla.Float64, tla.AddressSpace.l1, 32),
        tla.make_layout(
            tla.make_shape(6),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    tla.copy(l1_f64, gm_f64, tla.params.CopyPadParams(left_padding=1, right_padding=1, padding_value=0.0))
```

---

[Data Movement](index.md)
