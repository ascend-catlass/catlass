---
nav_order: 43
---

# L1 to UB data movement (tla.copy)

[Language Reference](../index.md) | [API Quick Reference](../../quick_reference.md)

[Data Movement](index.md)

API: `tla.copy`

## Prototype

```python
tla.copy(dst: Tensor, src: Tensor, params: CopyParams | None = None, *, scale: Tensor | None = None, cache_policy: CachePolicy | None = None) -> None
```

Shared description and constraints are in [tla.copy](index.md#tla-copy). This page covers only **L1 to UB**.

## Description

Move an L1 tile into the UB of a selected vector core. `CopyL12UBParams.l12ub_mode` selects vector core 0 or 1.

## Parameters

- `dst` (`Tensor`, required): Tile on the destination vector core's UB.
- `src` (`Tensor`, required): Tile on L1.
- `params` (positional, may be omitted): `tla.params.CopyL12UBParams`. When omitted, `l12ub_mode` is `NO_SPLIT_VEC_0`.
- `scale` (keyword only): Omit it.
- `cache_policy` (keyword only): Omit it. Neither end is GM.

### Fields

Table: `tla.params.CopyL12UBParams`

| Field | Type | Default | Description |
|---|---|---|---|
| `l12ub_mode` | compile-time `L12UBMode` | `NO_SPLIT_VEC_0` | Only `NO_SPLIT_VEC_0` and `NO_SPLIT_VEC_1` are supported. `NO_SPLIT_VEC_0` moves into vector core 0's UB. `NO_SPLIT_VEC_1` moves into vector core 1's UB. |

## Constraints

- Call it inside `tla.cube()`.
- Under `@tla.kernel(core_ratio=tla.arch.C1V1)` (Ascend 950 CV 1:1), this route is rejected. On a mixed kernel, use `core_ratio=tla.arch.C1V2` (CV 1:2) so the destination UB can be selected by vector core.
- The shape, strides, and coordinates may be determined at runtime. The effective address must be 32-byte aligned. The caller must keep the accessed range valid and keep the copy parameters inside the MTE1 value range. An empty source view skips the copy.
- When both ends are `VectorLayout`, the copy length is the length of the source view. The source's total byte count must be a multiple of 32, and the destination view must hold every source element.
- When both ends are `RowMajor`, the effective shape `origin_shape` must be the same, and the column stride is 1. One DMA instruction moves every row. If either end has a row gap, each row corresponds to one block. The source row width and both row strides, counted in bytes, must each be a multiple of 32, and both row strides must cover the row width.
- Both ends of a fractal route and of an MX scale route must have the same two-dimensional effective shape, and the block stride is 32-byte aligned. A fractal view's column coordinate is aligned to C0. An MX scale coordinate is aligned to 16×2 (`zZMxScale`) or 2×16 (`nNMxScale`). The allocated space and the stride must cover a complete C0 or scale group, including tail padding.

## Support table

| `src_addr` | `src_layout` | `dst_addr` | `dst_layout` | `dtypes` |
|----------|------------|----------|------------|--------|
|`l1`|`zN`|`ub`|`RowMajor`|`f32`,`f16`,`bf16`,`i8`,`i1`,`i16`,`i32`,`u8`,`u16`,`u32`,`f8e4m3fn`,`f8e5m2`,`hif8`,`f4e2m1`,`f4e1m2`|
|`l1`|`zN`|`ub`|`zN`|`f32`,`f16`,`bf16`,`i8`,`i1`,`i16`,`i32`,`u8`,`u16`,`u32`,`f8e4m3fn`,`f8e5m2`,`hif8`,`f4e2m1`,`f4e1m2`|
|`l1`|`zN`|`ub`|`zNUnAlign`|`f32`,`f16`,`bf16`,`i8`,`f8e4m3fn`,`f8e5m2`,`hif8`|
|`l1`|`RowMajor`|`ub`|`RowMajor`|`f32`,`f16`,`bf16`,`i8`,`i1`,`i16`,`i32`,`u8`,`u16`,`u32`,`f8e4m3fn`,`f8e5m2`,`hif8`,`f4e2m1`,`f4e1m2`,`f8e8m0`|
|`l1`|`VectorLayout`|`ub`|`VectorLayout`|`f32`,`f16`,`bf16`,`i8`,`i1`,`i16`,`i32`,`u8`,`u16`,`u32`,`f8e4m3fn`,`f8e5m2`,`hif8`,`f4e2m1`,`f4e1m2`,`f8e8m0`|
|`l1`|`zZMxScale`|`ub`|`zZMxScale`|`f8e8m0`|
|`l1`|`nNMxScale`|`ub`|`nNMxScale`|`f8e8m0`|

## Example

Both ends of the vector copy are Float32 of length 8, which is 32 bytes. Both ends of the row-major copy are 2 by 8, with column stride 1 and row stride 8, so the row is 32 bytes. Omitting `params` selects vector core 0. `NO_SPLIT_VEC_1` selects vector core 1.

```python
with tla.cube():
    l1_vec = tla.make_tensor(
        tla.allocate(8, tla.Float32, tla.AddressSpace.l1, 32),
        tla.make_layout(
            tla.make_shape(8),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    ub_vec = tla.make_tensor(
        tla.allocate(8, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(8),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )

    # Float32, both ends are 1D vectors
    tla.copy(ub_vec, l1_vec)
    # Vector core 1
    tla.copy(ub_vec, l1_vec, tla.params.CopyL12UBParams(l12ub_mode=tla.params.L12UBMode.NO_SPLIT_VEC_1))

    # Row-major, vector core 0
    l1_row = tla.make_tensor(
        tla.allocate(16, tla.Float32, tla.AddressSpace.l1, 32),
        tla.make_layout(
            tla.make_shape(2, 8),
            tla.make_stride(8, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    ub_row = tla.make_tensor(
        tla.allocate(16, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(2, 8),
            tla.make_stride(8, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.copy(ub_row, l1_row, tla.params.CopyL12UBParams(l12ub_mode=tla.params.L12UBMode.NO_SPLIT_VEC_0))

with tla.vector():
    ub_vec = tla.make_tensor(
        tla.allocate(8, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(8),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    ub_row = tla.make_tensor(
        tla.allocate(16, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(2, 8),
            tla.make_stride(8, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
```

Both ends of a fractal or MX scale copy have the same shape. 16 by 32 Float16 uses `zN`. The A-side MX scale is `(128, 4)` `zZMxScale`. The B-side scale is `(4, 128)` `nNMxScale`.

```python
with tla.cube():
    # Float16, both ends are zN
    l1_zn = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    ub_zn = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.ub, 32),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    tla.copy(ub_zn, l1_zn)

    # Float8E8M0, both ends are zZMxScale
    l1_sa = tla.make_tensor(
        tla.allocate(128 * 4, tla.Float8E8M0, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((128, 4), tla.Float8E8M0, tla.arch.zZMxScale),
    )
    ub_sa = tla.make_tensor(
        tla.allocate(128 * 4, tla.Float8E8M0, tla.AddressSpace.ub, 32),
        tla.make_layout_with_tag((128, 4), tla.Float8E8M0, tla.arch.zZMxScale),
    )
    tla.copy(ub_sa, l1_sa)

    # Float8E8M0, both ends are nNMxScale
    l1_sb = tla.make_tensor(
        tla.allocate(4 * 128, tla.Float8E8M0, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((4, 128), tla.Float8E8M0, tla.arch.nNMxScale),
    )
    ub_sb = tla.make_tensor(
        tla.allocate(4 * 128, tla.Float8E8M0, tla.AddressSpace.ub, 32),
        tla.make_layout_with_tag((4, 128), tla.Float8E8M0, tla.arch.nNMxScale),
    )
    tla.copy(ub_sb, l1_sb)

with tla.vector():
    ub_zn = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.ub, 32),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    ub_sa = tla.make_tensor(
        tla.allocate(128 * 4, tla.Float8E8M0, tla.AddressSpace.ub, 32),
        tla.make_layout_with_tag((128, 4), tla.Float8E8M0, tla.arch.zZMxScale),
    )
    ub_sb = tla.make_tensor(
        tla.allocate(4 * 128, tla.Float8E8M0, tla.AddressSpace.ub, 32),
        tla.make_layout_with_tag((4, 128), tla.Float8E8M0, tla.arch.nNMxScale),
    )
```

---

[Data Movement](index.md)
