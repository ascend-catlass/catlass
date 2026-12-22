---
nav_order: 35
---

# L1 to biasbuf data movement (tla.copy)

[Language Reference](../index.md) | [API Quick Reference](../../quick_reference.md)

[Data Movement](index.md)

API: `tla.copy`

## Prototype

```python
tla.copy(dst: Tensor, src: Tensor, params: CopyParams | None = None, *, scale: Tensor | None = None, cache_policy: CachePolicy | None = None) -> None
```

Shared description and constraints are in [tla.copy](index.md#tla-copy). This page covers only **L1 to biasbuf**.

## Description

Copy bias from L1 into the Cube bias table, for `tla.mmad(..., bias=...)`. Contiguous data uses one-dimensional `VectorLayout`. A row-by-row copy uses `RowMajor`. Do not write one row of bias as a matrix of shape `(1, N)`.

## Parameters

- `dst` (`Tensor`, required): Tile on `biasbuf`. A contiguous copy uses `VectorLayout`. A row-by-row copy uses `RowMajor`.
- `src` (`Tensor`, required): Tile on L1 with the same layout tag. The GM to L1 hop is in [GM to L1](gm_to_l1.md).
- `params` (omitted): This route has no extra options.
- `scale` (keyword only): Omit it.
- `cache_policy` (keyword only): Omit it. Neither end is GM.

## Constraints

- For a contiguous copy, both ends are rank-1 `VectorLayout`. Multiple bias rows cannot be one `VectorLayout`. Cut out a single row first.
- The `RowMajor` source and destination must have the same `origin_shape`, a column stride of 1, and a row stride at least equal to the column count. The shape, row stride, and coordinates may be determined at runtime.
- The L1 effective address is 32-byte aligned, and the BiasTable effective address is 64-byte aligned. The destination must hold every source element.
- Supported conversions are `f32` to `f32`, `i32` to `i32`, `f16` to `f32`, and `bf16` to `f32`.
- A contiguous `RowMajor` copy, and a type conversion on `VectorLayout`, require the source's total byte count to be a multiple of 64.
- When copying multiple `RowMajor` rows and any row stride is greater than the column count, each source row's byte count must be a multiple of 64. After `stride[0] - origin_shape[1]` is converted to bytes for each dtype, the L1 block gap must be a multiple of 32 bytes, and the BiasTable block gap must be a multiple of 64 bytes, so that each destination row starts on a 64-byte boundary.

## Support table

| `src_addr` | `src_layout` | `dst_addr` | `dst_layout` | `dtypes` |
|----------|------------|----------|------------|--------|
| `l1` | `VectorLayout` | `biasbuf` | `VectorLayout` | `f32`->`f32`, `i32`->`i32`, `f16`->`f32`, `bf16`->`f32` |
| `l1` | `RowMajor` | `biasbuf` | `RowMajor` | Same as the row above |

## Example

A contiguous copy uses `VectorLayout` of length 128 on both ends. 128 Float32 values are 512 bytes, and 128 Float16 values are 256 bytes. Both are multiples of 64. The Float16 source is copied to a Float32 bias table. Int32 keeps the same type on both ends.

```python
with tla.cube():
    # Float32, both ends are 1D vectors
    l1_f32 = tla.make_tensor(
        tla.allocate(128, tla.Float32, tla.AddressSpace.l1, 32),
        tla.make_layout(
            tla.make_shape(128),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    bias_f32 = tla.make_tensor(
        tla.allocate(128, tla.Float32, tla.AddressSpace.biasbuf, 64),
        tla.make_layout(
            tla.make_shape(128),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    tla.copy(bias_f32, l1_f32)

    # Float16 stored as Float32
    l1_f16 = tla.make_tensor(
        tla.allocate(128, tla.Float16, tla.AddressSpace.l1, 32),
        tla.make_layout(
            tla.make_shape(128),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    bias_from_f16 = tla.make_tensor(
        tla.allocate(128, tla.Float32, tla.AddressSpace.biasbuf, 64),
        tla.make_layout(
            tla.make_shape(128),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    tla.copy(bias_from_f16, l1_f16)

    # Int32, both ends are 1D vectors
    l1_i32 = tla.make_tensor(
        tla.allocate(128, tla.Int32, tla.AddressSpace.l1, 32),
        tla.make_layout(
            tla.make_shape(128),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    bias_i32 = tla.make_tensor(
        tla.allocate(128, tla.Int32, tla.AddressSpace.biasbuf, 64),
        tla.make_layout(
            tla.make_shape(128),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    tla.copy(bias_i32, l1_i32)
```

A per-row copy is 2 by 64 Float32 with column stride 1. A contiguous row uses row stride 64. A gapped row uses row stride 80. The extra 16 Float32 values are 64 bytes: two 32-byte blocks on L1, and one 64-byte block on the bias table.

```python
with tla.cube():
    # Float32, both ends are row-major
    l1_rows = tla.make_tensor(
        tla.allocate(128, tla.Float32, tla.AddressSpace.l1, 32),
        tla.make_layout(
            tla.make_shape(2, 64),
            tla.make_stride(64, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    bias_rows = tla.make_tensor(
        tla.allocate(128, tla.Float32, tla.AddressSpace.biasbuf, 64),
        tla.make_layout(
            tla.make_shape(2, 64),
            tla.make_stride(64, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.copy(bias_rows, l1_rows)

    # Row stride is larger than the column count
    l1_gap = tla.make_tensor(
        tla.allocate(160, tla.Float32, tla.AddressSpace.l1, 32),
        tla.make_layout(
            tla.make_shape(2, 64),
            tla.make_stride(80, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    bias_gap = tla.make_tensor(
        tla.allocate(160, tla.Float32, tla.AddressSpace.biasbuf, 64),
        tla.make_layout(
            tla.make_shape(2, 64),
            tla.make_stride(80, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.copy(bias_gap, l1_gap)
```

---

[Data Movement](index.md)
