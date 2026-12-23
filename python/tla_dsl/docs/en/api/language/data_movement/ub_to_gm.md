---
nav_order: 40
---

# UB to GM data movement (tla.copy)

[Language Reference](../index.md) | [API Quick Reference](../../quick_reference.md)

[Data Movement](index.md)

API: `tla.copy`

## Prototype

```python
tla.copy(dst: Tensor, src: Tensor, params: CopyParams | None = None, *, scale: Tensor | None = None, cache_policy: CachePolicy | None = None) -> None
```

Shared description and constraints are in [tla.copy](index.md#tla-copy). This page covers only **UB to GM**.

## Description

Write a row-major matrix or a one-dimensional vector from UB back to GM. The default is an overwrite, provided nobody has turned atomics on. To combine with the old GM value atomically, or to write packed UB rows back, use `tla.params.CopyUbToGmParams`.

## Parameters

- `dst` (`Tensor`, required): GM tile.
- `src` (`Tensor`, required): UB tile.
- `params` (positional, omitted by default): Omit it, or pass `tla.params.CopyUbToGmParams`. When omitted, each field takes the default in the table below. Fields are in the table "tla.params.CopyUbToGmParams".
- `scale` (keyword only): Omit it.
- `cache_policy` (keyword only, omitted by default): Optional. It applies to the GM destination. The value is `tla.params.CachePolicy.NORMAL` or `tla.params.CachePolicy.DISABLE`.

### Fields

Table: `tla.params.CopyUbToGmParams`

| Field | Type | Default | Description |
|---|---|---|---|
| `atomic_mode` | `tla.params.AtomicMode` | `NONE` | Combine atomically with the old GM value. Values are in the table "atomic_mode" below. |
| `compact` | `bool` | `False` | Ascend 950 only. When `True`, write UB rows that are already packed back to GM. Mutually exclusive with `atomic_mode` other than `NONE`. |

Table: atomic_mode

| Value | Meaning |
|---|---|
| `NONE` | This copy does not change CTRL and follows the current atomic state. Atomics are off at kernel entry, so the copy overwrites when nobody has turned atomics on. It does not force atomics off. If atomics were turned on earlier with `tla.arch.set_ctrl`, a copy with `NONE` or with `params` omitted still follows that state. To restore an overwrite, set `atomic_format` to `AtomicFormat.DISABLED`. |
| `ADD` | Atomic add with the old GM value. The compiler turns atomics on and off automatically around this copy. |
| `MAX` | Atomic maximum with the old GM value. The on and off behavior matches `ADD`. |
| `MIN` | Atomic minimum with the old GM value. The on and off behavior matches `ADD`. |

GM element types supported for atomic writeback: i8, i16, i32, f16, bf16, and f32.

## Constraints

- When `compact=True`, the source and the destination are both RowMajor, with the valid size and the same element type. The column stride on both ends is 1, the UB row stride equals the valid row width, and the GM row stride may be larger. At runtime the caller ensures that the GM row stride covers the valid row width and that the valid size fits in one DMA.
- For a row-major copy, prefer a leading dimension (row width) whose length in bytes is a multiple of 32 (C0 is 32 bytes). If the row-width length in bytes is not a multiple of 32: keep `origin_shape` as the true valid size, and size the allocation and strides so the rounded-up physical range covers each full row. Do not rewrite the valid size as an aligned fake size.
- Packed fp4 is moved by bytes: two fp4 elements share one byte. Each of the following must be even: the innermost `origin_shape` of each tile, the start coordinate on the innermost axis, and the row stride of `RowMajor`. Any odd value shifts the copy by half a byte. A value known only at runtime, which cannot be proved even, is rejected as well.
- Complex copies use contiguous rank-1 `RowMajor` tiles of the same dtype, with static tile shapes and matching static `origin_shape`. Use `params=None` and `scale=None`.

## Support table

| `src_addr` | `src_layout` | `dst_addr` | `dst_layout` | `dtypes` |
|----------|------------|----------|------------|--------|
|`ub`|`RowMajor`|`gm`|`RowMajor`|`ComplexFloat16`,`ComplexFloat32`,`i64`,`u64`,`f64`,`f32`,`f16`,`bf16`,`i32`,`i16`,`i8`,`i1`,`u32`,`u16`,`u8`,`f8e4m3fn`,`f8e5m2`,`f8e8m0`,`f4e2m1`,`f4e1m2`,`i4x2`,`hif8`,`f4e2m1x2`,`f4e1m2x2`|
|`ub`|`VectorLayout`|`gm`|`VectorLayout`|`i64`,`u64`,`f64`,`i1`,`f32`,`f16`,`bf16`,`i32`,`i16`,`i8`,`u32`,`u16`,`u8`,`f8e4m3fn`,`f8e5m2`,`f4e2m1`,`f4e1m2`,`hif8`,`f4e2m1x2`,`f4e1m2x2`,`i4x2`|

## Example

A row-major copy and a vector copy use the same layout and the same element type on both ends. The 4 by 16 Float32 tile has row stride 16. The vector length is 64. A name ending in `_addr` is the GM address received by the kernel. `ADD`, `MAX`, and `MIN` use this Float32 GM tile, whose element type is one of the atomic-store types.

```python
with tla.vector():
    # Float32, both ends are row-major
    ub_row = tla.make_tensor(
        tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(4, 16),
            tla.make_stride(16, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    gm_row = tla.make_tensor(
        tla.make_ptr(tla.Float32, gm_row_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(4, 16),
            tla.make_stride(16, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.copy(gm_row, ub_row)
    # Atomic add
    tla.copy(gm_row, ub_row, tla.params.CopyUbToGmParams(atomic_mode=tla.params.AtomicMode.ADD))
    # Atomic max
    tla.copy(gm_row, ub_row, tla.params.CopyUbToGmParams(atomic_mode=tla.params.AtomicMode.MAX))
    # Atomic min
    tla.copy(gm_row, ub_row, tla.params.CopyUbToGmParams(atomic_mode=tla.params.AtomicMode.MIN))
    # Bypass L2
    tla.copy(gm_row, ub_row, cache_policy=tla.params.CachePolicy.DISABLE)
    # Use L2
    tla.copy(gm_row, ub_row, cache_policy=tla.params.CachePolicy.NORMAL)

    # Float32, both ends are 1D vectors
    ub_vec = tla.make_tensor(
        tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(64),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    gm_vec = tla.make_tensor(
        tla.make_ptr(tla.Float32, gm_vec_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(64),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    tla.copy(gm_vec, ub_vec)
```

A compact store is not combined with an `atomic_mode` other than `NONE`. The UB tile has valid width 8 and row stride 8. The GM tile has valid width 8 and row stride 16. Both column strides are 1.

```python
with tla.vector():
    # Compact store: UB stride equals the valid width
    ub_pack = tla.make_tensor(
        tla.allocate(32, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(4, 8),
            tla.make_stride(8, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    gm_gap = tla.make_tensor(
        tla.make_ptr(tla.Float32, gm_gap_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(4, 8),
            tla.make_stride(16, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.copy(gm_gap, ub_pack, tla.params.CopyUbToGmParams(compact=True))
```

When an atomic was enabled earlier, restore an overwrite by setting `atomic_format` to `DISABLED`. Packed fp4 uses an even inner size and an even row stride.

```python
with tla.vector():
    # Turn atomic off and overwrite again
    tla.arch.set_ctrl(tla.params.CTRLValue(atomic_format=tla.params.AtomicFormat.DISABLED))

    # Float4E2M1x2, both ends are row-major
    ub_fp4 = tla.make_tensor(
        tla.allocate(64, tla.Float4E2M1x2, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(4, 16),
            tla.make_stride(16, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    gm_fp4 = tla.make_tensor(
        tla.make_ptr(tla.Float4E2M1x2, gm_fp4_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(4, 16),
            tla.make_stride(16, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.copy(gm_fp4, ub_fp4)
```

---

[Data Movement](index.md)
