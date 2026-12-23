---
nav_order: 39
---

# GM to UB data movement (tla.copy)

[Language Reference](../index.md) | [API Quick Reference](../../quick_reference.md)

[Data Movement](index.md)

API: `tla.copy`

## Prototype

```python
tla.copy(dst: Tensor, src: Tensor, params: CopyParams | None = None, *, scale: Tensor | None = None, cache_policy: CachePolicy | None = None) -> None
```

Shared description and constraints are in [tla.copy](index.md#tla-copy). This page covers only **GM to UB**. Left and right padding on the innermost axis is also on this page; it is not a separate route.

## Description

Copy a row-major matrix, or one-dimensional `VectorLayout` data, from GM into UB, element by element. After the copy, use `load` to move the data into vector registers. Packed rows use `tla.params.CopyGmToUbParams`. Left and right padding uses `tla.params.CopyPadParams`. The two are mutually exclusive.

## Parameters

- `dst` (`Tensor`, required): UB tile.
- `src` (`Tensor`, required): GM tile.
- `params` (positional, omitted by default): Omitting it copies with the original stride. Packed rows use `tla.params.CopyGmToUbParams`. Left and right padding uses `tla.params.CopyPadParams`. The two are mutually exclusive. When omitted, each field takes the default in the tables below. Fields are in the tables "tla.params.CopyGmToUbParams" and "tla.params.CopyPadParams".
- `scale` (keyword only): Omit it.
- `cache_policy` (keyword only, omitted by default): Optional. It applies to the GM source. The value is `tla.params.CachePolicy.NORMAL` or `tla.params.CachePolicy.DISABLE`.

### Fields

Table: `tla.params.CopyGmToUbParams`

| Field | Type | Default | Description |
|---|---|---|---|
| `compact` | `bool` | `False` | Ascend 950 only. When `True`, pack destination UB rows to the valid row width. Source and destination are both RowMajor, with the valid size and the same element type. |

Table: `tla.params.CopyPadParams`

| Field | Type | Default | Description |
|---|---|---|---|
| `left_padding` | compile-time `int`, or a runtime integer or index SSA | `0` | Number of elements padded on the left of the innermost axis. It must not be `bool`, `tla.Bool`, or `i1`. Used only for "left and right padding on the innermost axis" in the support table on this page. |
| `right_padding` | Same as `left_padding` | `0` | Number of elements padded on the right of the innermost axis. |
| `padding_value` | Depends on the source element dtype. See Constraints. | `0` | Value written into the padding region. `0` is zero fill. |

## Constraints

- When `compact=True`, the column stride on both ends is 1, the UB row stride equals the valid row width, and the GM row stride may be larger. At runtime the caller must ensure that the GM row stride covers the valid row width and that the valid size fits in one DMA. The UB destination address of a compact load is 32-byte aligned. Supported element types are in "Copy as-is or as packed rows" in the support table on this page.
- For a row-major copy, prefer a leading dimension (row width) whose length in bytes is a multiple of 32 (C0 is 32 bytes). If the row-width length in bytes is not a multiple of 32: keep `origin_shape` as the true valid size, and size the allocation and strides so the rounded-up physical range covers each full row. Do not rewrite the valid size as an aligned fake size.
- Packed fp4 moves by bytes. Two fp4 elements share one byte, so each of the following must be even: the innermost `origin_shape` of each tile, the start coordinate on the innermost axis, and the stride that is halved. Any odd value shifts the copy by half a byte. The halved stride is the `RowMajor` row stride. A value known only at runtime cannot be proved even, so it is rejected as well.
- Left and right padding: a side count must not be bool, `tla.Bool`, or i1. A static side must satisfy pad bytes ≤ 32B. When both extents are also static, the destination innermost axis is at least src plus left plus right.
- Pass a static `padding_value` according to the source element dtype. `i1` uses `bool` or `tla.Bool`. Integer types use a bare `int` or a Numeric of the same type. `f16`, `bf16`, `f32`, and `f64` use a bare `float` or a Numeric of the same type. For `hif8`, `f8e4m3fn`, `f8e5m2`, `f4e2m1x2`, `f4e1m2x2`, and `i4x2`, pass an integer to `padding_value` and use the low 8 bits of `padding_value` as the padding byte.
- A runtime `padding_value` accepts an integer or `index` value, and its bits are interpreted as the source element dtype. The padding value for `i1` must be static.
- `i64`, `u64`, and `f64` support only zero fill. A static padding value must be `0`. When a runtime value is passed, the backend always fills `0`.
- Complex copies use contiguous rank-1 `RowMajor` tiles of the same dtype, with static tile shapes and matching static `origin_shape`. Use `params=None` and `scale=None`.

## Support table

Table: copy as-is or as packed rows

| `src_addr` | `src_layout` | `dst_addr` | `dst_layout` | `dtypes` |
|----------|------------|----------|------------|--------|
|`gm`|`RowMajor`|`ub`|`RowMajor`|`ComplexFloat16`,`ComplexFloat32`,`i64`,`u64`,`f64`,`f32`,`f16`,`bf16`,`i32`,`i16`,`i8`,`i1`,`u32`,`u16`,`u8`,`f8e4m3fn`,`f8e5m2`,`f8e8m0`,`f4e2m1`,`f4e1m2`,`i4x2`,`hif8`,`f4e2m1x2`,`f4e1m2x2`|
|`gm`|`VectorLayout`|`ub`|`VectorLayout`|`i64`,`u64`,`f64`,`i1`,`f32`,`f16`,`bf16`,`i32`,`i16`,`i8`,`u32`,`u16`,`u8`,`f8e4m3fn`,`f8e5m2`,`f4e2m1`,`f4e1m2`,`hif8`,`f4e2m1x2`,`f4e1m2x2`,`i4x2`|

Table: left and right padding on the innermost axis

| `src_addr` | `src_layout` | `dst_addr` | `dst_layout` | `dtypes` |
|----------|------------|----------|------------|--------|
|`gm`|`RowMajor`|`ub`|`RowMajor`|`f32`,`f16`,`bf16`,`i32`,`u32`,`i16`,`u16`,`i8`,`u8`,`i1`,`i64`,`u64`,`f64`,`hif8`,`f8e4m3fn`,`f8e5m2`,`f4e2m1x2`,`f4e1m2x2`,`i4x2`|
|`gm`|`VectorLayout`|`ub`|`VectorLayout`|`f32`,`f16`,`bf16`,`i32`,`u32`,`i16`,`u16`,`i8`,`u8`,`i1`,`i64`,`u64`,`f64`,`hif8`,`f8e4m3fn`,`f8e5m2`,`f4e2m1x2`,`f4e1m2x2`,`i4x2`|

## Example

A row-major copy keeps the source stride. Here the GM tile and the UB tile are both 4 by 16 Float32, with row stride 16 and column stride 1. A vector uses `VectorLayout` of length 64 on both ends. A name ending in `_addr` is the GM address received by the kernel.

```python
with tla.vector():
    # Float32, both ends are row-major
    gm_row = tla.make_tensor(
        tla.make_ptr(tla.Float32, gm_row_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(4, 16),
            tla.make_stride(16, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    ub_row = tla.make_tensor(
        tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(4, 16),
            tla.make_stride(16, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.copy(ub_row, gm_row)
    # Bypass L2
    tla.copy(ub_row, gm_row, cache_policy=tla.params.CachePolicy.DISABLE)
    # Use L2
    tla.copy(ub_row, gm_row, cache_policy=tla.params.CachePolicy.NORMAL)

    # Float32, both ends are 1D vectors
    gm_vec = tla.make_tensor(
        tla.make_ptr(tla.Float32, gm_vec_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(64),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    ub_vec = tla.make_tensor(
        tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(64),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    tla.copy(ub_vec, gm_vec)
```

A compact row keeps column stride 1 on both ends. The GM tile has a valid width of 8 and a row stride of 16. The UB row stride equals that valid width, 8. The element types match.

```python
with tla.vector():
    # Compact row: the GM stride is wider than UB
    gm_gap = tla.make_tensor(
        tla.make_ptr(tla.Float32, gm_gap_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(4, 8),
            tla.make_stride(16, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    ub_pack = tla.make_tensor(
        tla.allocate(32, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(4, 8),
            tla.make_stride(8, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.copy(ub_pack, gm_gap, tla.params.CopyGmToUbParams(compact=True))
```

Left and right padding is not combined with a compact row. The row-major source is 2 by 7, one column is added on the right, and the destination inner size is 8. The Float32 padding value is a `float`, so that column is 4 bytes. The Int8 padding value is an `int`, so that column is 1 byte. The vector source has length 16, one element is added on each side, and the destination length is 18.

```python
with tla.vector():
    # Float32: one column on the right
    gm_f32 = tla.make_tensor(
        tla.make_ptr(tla.Float32, gm_f32_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(2, 7),
            tla.make_stride(7, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    ub_f32 = tla.make_tensor(
        tla.allocate(16, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(2, 8),
            tla.make_stride(8, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.copy(ub_f32, gm_f32, tla.params.CopyPadParams(left_padding=0, right_padding=1, padding_value=0.1))

    # Int8: integer pad, one column on the right
    gm_i8 = tla.make_tensor(
        tla.make_ptr(tla.Int8, gm_i8_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(2, 7),
            tla.make_stride(7, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    ub_i8 = tla.make_tensor(
        tla.allocate(64, tla.Int8, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(2, 8),
            tla.make_stride(32, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.copy(ub_i8, gm_i8, tla.params.CopyPadParams(left_padding=0, right_padding=1, padding_value=1))

    # Float32 vector: one element on each side
    gm_vec = tla.make_tensor(
        tla.make_ptr(tla.Float32, gm_vec_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(16),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    ub_vec = tla.make_tensor(
        tla.allocate(18, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(18),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    tla.copy(ub_vec, gm_vec, tla.params.CopyPadParams(left_padding=1, right_padding=1, padding_value=0.0))
```

Packed fp4 moves by bytes, so the inner size and the row stride are both even. This tile is 4 by 16 `Float4E2M1x2` with row stride 16.

```python
with tla.vector():
    # Float4E2M1x2, both ends are row-major
    gm_fp4 = tla.make_tensor(
        tla.make_ptr(tla.Float4E2M1x2, gm_fp4_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(4, 16),
            tla.make_stride(16, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    ub_fp4 = tla.make_tensor(
        tla.allocate(64, tla.Float4E2M1x2, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(4, 16),
            tla.make_stride(16, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.copy(ub_fp4, gm_fp4)
```

---

[Data Movement](index.md)
