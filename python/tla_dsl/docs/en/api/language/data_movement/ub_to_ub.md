---
nav_order: 41
---

# UB to UB data movement (tla.copy)

[Language Reference](../index.md) | [API Quick Reference](../../quick_reference.md)

[Data Movement](index.md)

API: `tla.copy`

## Prototype

```python
tla.copy(dst: Tensor, src: Tensor, params: CopyParams | None = None, *, scale: Tensor | None = None, cache_policy: CachePolicy | None = None) -> None
```

Shared description and constraints are in [tla.copy](index.md#tla-copy). This page covers only **UB to UB**.

## Description

Copy a tile again inside UB. When the source and the destination are both `RowMajor`, this only moves data. When the destination is changed to `ColumnMajor`, the copy also transposes.

## Parameters

- `dst` (`Tensor`, required): UB tile.
- `src` (`Tensor`, required): UB tile.
- `params` (omitted): This route has no extra options.
- `scale` (keyword only): Omit it.
- `cache_policy` (keyword only): Omit it. Neither end is GM.

## Constraints

- Count whole 32-byte blocks, and round the row up. The copy is rejected when the start is not 32-byte aligned, or when a multi-row pitch cannot hold the length after the row is rounded up.
- When the destination tag is `ColumnMajor`, the copy is a transpose. The tile must be a whole `16×C0` block. A 1-byte type is `32×32`.

## Support table

| `src_addr` | `src_layout` | `dst_addr` | `dst_layout` | `dtypes` |
|----------|------------|----------|------------|--------|
|`ub`|`RowMajor`|`ub`|`RowMajor`|`f32`,`f16`,`bf16`,`i32`,`i16`,`i8`,`i1`,`u32`,`u16`,`u8`,`i64`,`u64`,`f64`,`f8e4m3fn`,`f8e5m2`,`f8e8m0`,`f4e2m1`,`f4e1m2`,`hif8`,`i4x2`|
|`ub`|`RowMajor`|`ub`|`ColumnMajor`|`f32`,`f16`,`bf16`,`i32`,`i16`,`i8`,`i1`,`u32`,`u16`,`u8`,`f8e4m3fn`,`f8e5m2`,`f8e8m0`,`hif8`,`i4x2`|

## Example

Copying the tile again uses 4 by 16 Float32 on both ends, with row stride 16. A transpose destination is `ColumnMajor`. One Float16 block is 16 by 16. One 1-byte block is 32 by 32.

```python
with tla.vector():
    # Float32, both ends are row-major
    src_f32 = tla.make_tensor(
        tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(4, 16),
            tla.make_stride(16, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    dst_f32 = tla.make_tensor(
        tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(4, 16),
            tla.make_stride(16, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.copy(dst_f32, src_f32)

    # Float16, row-major to column-major
    src_f16 = tla.make_tensor(
        tla.allocate(256, tla.Float16, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(16, 16),
            tla.make_stride(16, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    dst_f16 = tla.make_tensor(
        tla.allocate(256, tla.Float16, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(16, 16),
            tla.make_stride(1, 16),
            layoutTag=tla.arch.ColumnMajor,
        ),
    )
    tla.copy(dst_f16, src_f16)

    # Int8, row-major to column-major
    src_i8 = tla.make_tensor(
        tla.allocate(1024, tla.Int8, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(32, 32),
            tla.make_stride(32, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    dst_i8 = tla.make_tensor(
        tla.allocate(1024, tla.Int8, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(32, 32),
            tla.make_stride(1, 32),
            layoutTag=tla.arch.ColumnMajor,
        ),
    )
    tla.copy(dst_i8, src_i8)
```

---

[Data Movement](index.md)
