---
nav_order: 51
---

# Aligned-address UB data load (tla.Tensor.load)

[Language Reference](../index.md) | [API Quick Reference](../../quick_reference.md)

[Data Movement](index.md)

API: `tla.Tensor.load`

## Prototype

```python
tla.Tensor.load(params: LoadParams | None = None, *, mask: MaskSSA | None = None) -> MaskSSA | VectorSSA | tuple[VectorSSA, VectorSSA] | tuple[MaskSSA | VectorSSA | tuple[VectorSSA, VectorSSA], _Tensor]
```

Shared description and constraints are in [tla.Tensor.load](index.md#tla-tensor-load). This page covers only **aligned-address load**.

## Description

Read data into one or two vector registers from a UB address that is already aligned as this `load_dist` requires. Omitting `params` is `DIST_NORM`: read contiguous elements, and the result length follows the tile's `origin_shape`. A `DIST_NORM` load of `Int64` / `UInt64` in `POST_MODE_NORMAL` requires a 32-element tile without `length`, and a 64-element tile with `length=tla.arch.VLx2`.

Aligned complex loads use a contiguous rank-1 `RowMajor` tile with `DIST_NORM` and `POST_MODE_NORMAL`. For 2 VL, use `NormalLoadParams(length=tla.arch.VLx2)` and a 512-byte tile of 128 `ComplexFloat16` or 64 `ComplexFloat32` elements. [Complex register layout](../../../kernel_development/core_concepts/reg_tensor.md#complex-register-layout) · [Complex stores](store_aligned.md)

## Parameters

- `params` (positional, omitted by default): Omit it for a contiguous load, or pass `tla.params.NormalLoadParams`. When omitted, each field takes the default in the table below. Fields are in the table "tla.params.NormalLoadParams".
- `mask` (keyword only): This distribution does not use it. Per-block masking is written in [DataBlock load](load_block.md).

### Fields

Table: `tla.params.NormalLoadParams`

| Field | Type | Default | Description |
|---|---|---|---|
| `load_dist` | `tla.params.LoadDist` | `DIST_NORM` | Values are in the table "load_dist" below. |
| `post_mode` | `tla.params.PostMode` | `POST_MODE_NORMAL` | `POST_MODE_NORMAL` or `POST_MODE_UPDATE`. |
| `length` | `_Sentinel \| None` | `None` | `None` selects one VL. `tla.arch.VLx2` is only used with `DIST_NORM`. |
| `post_update_stride` | `Any` | `None` | Meaningful only when `post_mode` is `POST_MODE_UPDATE`. Element stride. Omitting it, or passing `None`, advances by `tile_extent` (`origin_shape`). An explicit `0` still performs this load, and the returned next window stays at the current address. An explicit value is independent of padding. |

Table: load_dist

| Value | Meaning |
| --- | --- |
| `DIST_NORM` | Default contiguous load |
| `DIST_BRC_B8` | Broadcast one b8 element to all 256 lanes |
| `DIST_BRC_B32` | Broadcast one b32 element to every lane |
| `DIST_DINTLV_B8` | Deinterleave 512 bytes and return two vectors that keep the source element type (256 lanes for a b8 type, 128 lanes for `u16`) |
| `DIST_DINTLV_B16` | Deinterleave 512 bytes. `i16`, `u16`, `f16`, or `bf16` returns two 128-lane vectors. `u32` returns two 64-lane vectors. |
| `DIST_DINTLV_B32` | Deinterleave by 32-bit words and return two vectors. Supports `f32`, `i32`, `u32`, `i64`, `u64`, and `f64`. |
| `DIST_US_B8` / `DIST_US_B16` | 2× upsample |
| `DIST_DS_B8` / `DIST_DS_B16` | Read 512 bytes, keep every other b8 or b16 element, and fill one full vector |
| `DIST_BRC_B16` | Broadcast one b16 element |
| `DIST_UNPACK_B8` | Read 128 b8 elements, insert one zero byte after each element, and fill one 256-lane vector |
| `DIST_UNPACK_B16` | Zero-extend b16 to double width |
| `DIST_UNPACK_B32` | Read 32 b32 elements, insert one all-zero b32 element after each element, and fill one 64-lane vector |
| `DIST_UNPACK4_B8` | Always read 64 bytes into register byte positions 0, 4, …, 252, and set the remaining register bytes to zero |
| `DIST_E2B_B16` / `DIST_E2B_B32` | Broadcast an element to a DataBlock |
| `DIST_BLK` | Broadcast one 32-byte DataBlock to all 8 |

## Constraints

- A distribution with a bit-width suffix usually moves at that suffix's storage width. An aligned load also allows: `u32` with `DIST_BRC_B8` / `DIST_BRC_B16` or `DIST_DINTLV_B16`; `u8` with `DIST_UNPACK_B16`; `u16` with `DIST_DINTLV_B8`; and b64 with `DIST_DINTLV_B32`. Coordinates and result vectors still use the source element type. `DIST_BLK` supports b8, b16, and b32. A single-vector b64 uses `DIST_NORM` on a 32-element tile, or a full 32-lane [unaligned load](load_unaligned.md).
- `DIST_BLK`, `DIST_BRC_*`, `DIST_US_B*` / `DIST_DS_B*`, `DIST_UNPACK_*`, `DIST_E2B_*`, and `DIST_DINTLV_*` still return a full VL when the tile's `origin_shape` is smaller. A two-vector `DIST_DINTLV_*` returns two full-width vectors.
- On a single-byte source, `DIST_DINTLV_B8` supports `i1` (Bool, stored as one byte), `i8`, `u8`, `f8E4M3FN`, `f8E5M2`, `hif8`, `f8e8m0`, `f4e2m1x2`, `f4e1m2x2`, and `i4x2`. Each register holds 256 single-byte elements. One read takes `512` bytes and returns two vectors that keep the source type, even positions first and odd positions second: input `[a0, a1, a2, a3, ...]` yields `[a0, a2, ...]` and `[a1, a3, ...]`. The address is 32-byte aligned, and all 512 bytes must be valid, independent of the tile shape. Each packed FP4 element is one byte and holds two values. Deinterleave keeps the order inside the byte. Each result has 256 packed elements, which is 512 FP4 values. Every raw byte of `f8e8m0` is kept, including the `0xFF` NaN.
- `u16` with `DIST_DINTLV_B8`: read 256 `u16` values (512 bytes) from a 32-byte-aligned address. The low byte goes into the first 128-lane vector, and the high byte goes into the second. Coordinates are counted in `u16` elements.
- The address of `DIST_DINTLV_B16` is 32-byte aligned. `DIST_UNPACK4_B8` requires 1-byte elements, and its address is also 32-byte aligned.
- On a single-byte source, `DIST_BRC_B8`, `DIST_DS_B8`, and `DIST_UNPACK_B8` support the same types as the single-byte `DIST_DINTLV_B8` list above. `DIST_DS_B16` supports `f16`, `bf16`, `i16`, and `u16`. `DIST_UNPACK_B32` supports `f32`, `i32`, and `u32`. These modes keep the source type and return a full 256-byte register. The source address of `DIST_BRC_B8` is 1-byte aligned. The others are 32-byte aligned. `DIST_UNPACK_B8` / `DIST_UNPACK_B32` read 128 bytes. Downsample reads 512 bytes. The caller ensures that this source range is valid. The range is not decided by the tile shape.
- `post_mode=POST_MODE_UPDATE` can be used together with `DIST_NORM`, `DIST_BRC_B8` / `B16` / `B32`, `DIST_US_B8` / `B16`, `DIST_DS_B8` / `B16`, `DIST_UNPACK_B8` / `B16` / `B32`, `DIST_UNPACK4_B8`, `DIST_E2B_B16` / `B32`, `DIST_BLK`, and `DIST_DINTLV_B8` / `B16` / `B32`. Other `load_dist` values with UPDATE are not supported yet. UPDATE of `DIST_NORM` also supports packed `Int4x2` and b64.
- A single-vector UPDATE returns `(vector, next_tile)`. `DIST_DINTLV_*` returns `((even, odd), next_tile)` and reads 512 bytes from a one-dimensional contiguous window with `coord=0`. The start address, and the byte count converted from the stride, must both be 32-byte aligned. The compiler diagnoses misalignment that can be decided statically. The caller ensures the runtime address and stride. Under UPDATE, `DIST_DINTLV_B32` also accepts single-register `i64`, `u64`, and `f64`, deinterleaved by 32-bit words.
- The window must already be an origin window (`coord=0`). Inside `tla.vec.func`, use `tla.range` to assign `next_tile` back. A negative `post_update_stride` is rejected. A nonzero stride can be passed only under `POST_MODE_UPDATE`. Omitting the stride, or passing `None`, advances by the window. An explicit `0` still performs this load, and the next window stays at the current address.
- For integer register pairs, `length=tla.arch.VLx2` is used with `DIST_NORM`. The source is a contiguous, unit-stride, static 64-element `Int64` or `UInt64` UB window, and the result is `VectorSSA[dtype, 2]`. `POST_MODE_UPDATE` also returns the next window. The stride in bytes must be a multiple of 32.

## Example

The Float32 allocation has length 128, which is 512 bytes, and its start is 256-byte aligned. Single-register distributions read a window of length 64. `DIST_DINTLV_B32` reads a window of length 128. Both coordinates are 0. The `POST_MODE_UPDATE` stride is 64 or 128 elements, and the byte count of either stride is a multiple of 32. Store the load result back to the same window.

```python
with tla.vector():
    ub_f32 = tla.make_tensor(
        tla.allocate(128, tla.Float32, tla.AddressSpace.ub, 256),
        tla.make_layout(
            tla.make_shape(128),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    with tla.vec.func(mode="simd"):
        ub_f32_one = tla.tile_view(ub_f32, tla.make_shape(64), tla.make_coord(0))
        ub_f32_w = tla.tile_view(ub_f32, tla.make_shape(128), tla.make_coord(0))

        # Omit params: contiguous load
        value = ub_f32_one.load()
        ub_f32_one.store(value)
        # Explicit contiguous load
        value = ub_f32_one.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_NORM))
        ub_f32_one.store(value)
        # b32 broadcast
        value = ub_f32_one.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32))
        ub_f32_one.store(value)
        # b32 unpack
        value = ub_f32_one.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B32))
        ub_f32_one.store(value)
        # b32 expand-to-byte
        value = ub_f32_one.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_E2B_B32))
        ub_f32_one.store(value)
        # Replicate by block
        value = ub_f32_one.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BLK))
        ub_f32_one.store(value)
        # b32 deinterleave into two vectors
        even, odd = ub_f32_w.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B32))
        ub_f32_w.store((even, odd), tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_INTLV_B32))

        # Contiguous load, then advance the window
        value, nxt = ub_f32_one.load(
            tla.params.NormalLoadParams(
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
                post_update_stride=64,
            )
        )
        ub_f32_one.store(value)

        # b32 deinterleave into two vectors, then advance the window
        pair, nxt = ub_f32_w.load(
            tla.params.NormalLoadParams(
                load_dist=tla.params.LoadDist.DIST_DINTLV_B32,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
                post_update_stride=128,
            )
        )
        even, odd = pair
        ub_f32_w.store((even, odd), tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_INTLV_B32))
```

The Float16 allocation has length 256, which is 512 bytes. Single-register distributions read a window of length 128. Downsample and deinterleave read a window of length 256. Store the load result back to the matching window.

```python
with tla.vector():
    ub_f16 = tla.make_tensor(
        tla.allocate(256, tla.Float16, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(256),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    with tla.vec.func(mode="simd"):
        ub_f16_one = tla.tile_view(ub_f16, tla.make_shape(128), tla.make_coord(0))
        ub_f16_w = tla.tile_view(ub_f16, tla.make_shape(256), tla.make_coord(0))

        # b16 broadcast
        value = ub_f16_one.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B16))
        ub_f16_one.store(value, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_NORM_B16))
        # b16 upsample
        value = ub_f16_one.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_US_B16))
        ub_f16_one.store(value, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_NORM_B16))
        # b16 downsample
        value = ub_f16_w.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DS_B16))
        ub_f16_one.store(value, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_NORM_B16))
        # b16 unpack
        value = ub_f16_one.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16))
        ub_f16_one.store(value, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_NORM_B16))
        # b16 expand-to-byte
        value = ub_f16_one.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_E2B_B16))
        ub_f16_one.store(value, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_NORM_B16))
        # b16 deinterleave into two vectors
        even, odd = ub_f16_w.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B16))
        ub_f16_w.store((even, odd), tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_INTLV_B16))
```

The Int64 window has length 64, unit stride, and coordinate 0. `length=tla.arch.VLx2` reads two VLs. Omitting the stride advances by these 64 elements. Store the load result back to the same window with a 64-lane mask.

```python
with tla.vector():
    ub_i64 = tla.make_tensor(
        tla.allocate(64, tla.Int64, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(64),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    with tla.vec.func(mode="simd"):
        ub_i64_w = tla.tile_view(ub_i64, tla.make_shape(64), tla.make_coord(0))
        keep = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int64, length=tla.arch.VLx2)

        # Int64 double-VL contiguous load
        pair = ub_i64_w.load(tla.params.NormalLoadParams(length=tla.arch.VLx2))
        ub_i64_w.store(pair, tla.params.NormalStoreParams(), mask=keep)

        # Int64 double-VL contiguous load, then advance by the window
        pair, nxt = ub_i64_w.load(
            tla.params.NormalLoadParams(
                length=tla.arch.VLx2,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
            )
        )
        ub_i64_w.store(pair, tla.params.NormalStoreParams(), mask=keep)
```

The UInt8 allocation has length 512, which is 512 bytes, and its start is 32-byte aligned. Single-register distributions read a window of length 256. Downsample and deinterleave read a window of length 512. Store the load result back to the matching window.

```python
with tla.vector():
    ub_u8 = tla.make_tensor(
        tla.allocate(512, tla.UInt8, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(512),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    with tla.vec.func(mode="simd"):
        ub_u8_one = tla.tile_view(ub_u8, tla.make_shape(256), tla.make_coord(0))
        ub_u8_w = tla.tile_view(ub_u8, tla.make_shape(512), tla.make_coord(0))

        # b8 broadcast
        value = ub_u8_one.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B8))
        ub_u8_one.store(value, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_NORM_B8))
        # b8 upsample
        value = ub_u8_one.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_US_B8))
        ub_u8_one.store(value, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_NORM_B8))
        # b8 downsample
        value = ub_u8_w.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DS_B8))
        ub_u8_one.store(value, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_NORM_B8))
        # b8 unpack
        value = ub_u8_one.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B8))
        ub_u8_one.store(value, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_NORM_B8))
        # b8 unpack-by-4
        value = ub_u8_one.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK4_B8))
        ub_u8_one.store(value, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_NORM_B8))
        # b8 deinterleave into two vectors
        even, odd = ub_u8_w.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B8))
        ub_u8_w.store((even, odd), tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_INTLV_B8))
```

---

[Data Movement](index.md)
