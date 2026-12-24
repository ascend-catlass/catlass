---
nav_order: 61
---

# Aligned-address data store to UB (tla.Tensor.store)

[Language Reference](../index.md) | [API Quick Reference](../../quick_reference.md)

[Data Movement](index.md)

API: `tla.Tensor.store`

## Prototype

```python
tla.Tensor.store(value: VectorSSA | MaskSSA | tuple[VectorSSA, VectorSSA], params: StoreParams | None = None, *, mask: MaskSSA | None = None) -> _Tensor | None
```

Shared description and constraints are in [tla.Tensor.store](index.md#tla-tensor-store). This page covers only **aligned-address store**.

## Description

Write a vector to UB that is aligned as this `store_dist` requires. Omitting `params` is `DIST_NORM`.

Aligned complex stores use a contiguous rank-1 `RowMajor` UB tile of the source dtype with `DIST_NORM` and `POST_MODE_NORMAL`. A 1 VL store uses the static valid length. A 2 VL store interleaves the real and imaginary registers before writing back to UB. It uses a tile of 128 `ComplexFloat16` or 64 `ComplexFloat32` elements. An explicit `mask` has one lane per complex element, with 128 or 64 lanes respectively. Omitting it enables all lanes. [Complex register layout](../../../kernel_development/core_concepts/reg_tensor.md#complex-register-layout)

## Parameters

- `value` (`VectorSSA` or a pair, required): One vector. For `DIST_INTLV_*`, use `(even, odd)` instead.
- `params` (positional, omitted by default): Omit it for a contiguous store, or pass `tla.params.NormalStoreParams`. When omitted, each field takes the default in the table below. Fields are in the table "tla.params.NormalStoreParams".
- `mask` (keyword only, default `None`): See the constraints below. Do not pass it on a store whose distribution cannot use `mask` in this section.

### Fields

Table: `tla.params.NormalStoreParams`

| Field | Type | Default | Description |
|---|---|---|---|
| `store_dist` | `tla.params.StoreDist` | `DIST_NORM` | Values are in the table "store_dist" below. |
| `post_mode` | `tla.params.PostMode` | `POST_MODE_NORMAL` | `POST_MODE_NORMAL` or `POST_MODE_UPDATE`. |
| `post_update_stride` | `Any` | `None` | Meaningful only when `post_mode` is `POST_MODE_UPDATE`. Element stride. Omitting it, or passing `None`, advances by `tile_extent` (`origin_shape`). An explicit `0` still performs this store, and the returned next window stays at the current address. An explicit value is independent of padding. |

Table: store_dist

| Value | Meaning |
| --- | --- |
| `DIST_NORM` | Select the bit width from the element type and store contiguously |
| `DIST_NORM_B8` | Explicit 8-bit hardware store width |
| `DIST_NORM_B16` | Explicit 16-bit hardware store width |
| `DIST_NORM_B32` | Explicit 32-bit hardware store width |
| `DIST_PACK_B16` | Same-type AscendC PK_B16 (b16 to b16, or b8 to b8 after a prior cast) |
| `DIST_PACK_B32` | Same-type AscendC PK_B32 (b32 to b32, or b16 to b16 after a prior cast) |
| `DIST_PACK_B64` | Write the low 32 bits of an i64, u64, or f64 lane |
| `DIST_PACK4_B32` | By mask, write register byte positions 0, 4, …, 252 to UB byte positions 0, 1, …, 63 |
| `DIST_INTLV_B8` | Interleave two vectors by byte |
| `DIST_INTLV_B16` | Interleave two vectors by 16-bit word |
| `DIST_INTLV_B32` | Interleave two vectors by 32-bit word, including i64, u64, and f64 vectors |
| `DIST_FIRST_ELEMENT_B8` | Write only lane 0 (1 byte) |
| `DIST_FIRST_ELEMENT_B16` | Write only lane 0 (2 bytes) |
| `DIST_FIRST_ELEMENT_B32` | Write only lane 0 (4 bytes) |

## Constraints

- Explicit `DIST_NORM_B8` / `DIST_NORM_B16` / `DIST_NORM_B32` requires the source vector and the UB tile to have the same element type. For 8-bit, 16-bit, and 32-bit elements, the store width may equal or be less than the element width. The instruction reads raw mask bits at the selected store width, and this also applies to an explicitly passed `mask=`. For example, B16 reads bits 0, 2, 4, and so on. When a narrower distribution is used, a default mask generated from the element width writes back only the low bits of each valid element in place. For `UInt32`, the default mask uses bits 0, 4, 8, and so on, so a B16 store writes the low 16 bits of each valid `UInt32` element. An explicit mask that sets only the valid bits of the element width has the same effect. A mask read from UB that sets other bits may also enable other store positions inside the element. For 64-bit elements, `DIST_NORM_B32` writes both 32-bit words of each valid element.
- `DIST_PACK4_B32` requires the source and the destination to have the same element type under both post modes, and it supports 1-byte, 2-byte, or 4-byte elements. When writing raw bytes of a wider register back to UB, first `bitcast` the register to the same byte type as the destination, for example `UInt8`. This mode writes at most 64 bytes to a 32-byte-aligned address. When converting from `f32` to `f8E4M3FN`, `f8E5M2`, or `hif8`, use `RegSlot.ZERO` to place the result in register byte positions 0, 4, …, 252, then write it back.
- `DIST_PACK_B16`, `DIST_PACK_B32`, and `DIST_PACK_B64` require the source and destination element types to match. B16 supports 1-byte or 2-byte elements, B32 supports 2-byte or 4-byte elements, and B64 supports 8-byte elements. Each destination element can hold two valid source lanes.
- `DIST_INTLV_B8` / `DIST_INTLV_B16` / `DIST_INTLV_B32` requires `value` to be a same-type, full-VL pair of vectors, matching the destination element type. Under NORMAL mode, `DIST_INTLV_B8` also accepts `u16`, and `DIST_INTLV_B16` also accepts `u32`. These modes reject `mask`.
- `DIST_FIRST_ELEMENT_B8` / `DIST_FIRST_ELEMENT_B16` / `DIST_FIRST_ELEMENT_B32` requires the written value and the destination tile to have an element width that matches the suffix (b8 is 1 byte, b16 is 2 bytes, and b32 is 4 bytes). Passing `mask` is an error.
- Keyword `mask` count: count **source** vector lanes, measured in destination **elements**. For `DIST_PACK4_B32`, each destination element corresponds to **4** source lanes (1-byte, 2-byte, or 4-byte types). For same-type `DIST_PACK_B16` / `DIST_PACK_B32` / `DIST_PACK_B64`, each destination element corresponds to **2** source lanes, so an explicit VL32 mask writes 16 packed elements, not 32. When `mask` is omitted, the count is derived as "destination valid lanes × that factor", then truncated to the register capacity. An explicit mask is not further clipped to the destination length. Destination elements that the mask drops keep their previous values. `tla.params.UnalignStoreParams`, `tla.params.MaskStoreParams`, `tla.params.UnalignMaskStoreParams`, `DIST_FIRST_ELEMENT_B8/B16/B32`, and `DIST_INTLV_B8/B16/B32` do not accept `mask`.
- `POST_MODE_UPDATE` can be used together with `DIST_NORM`, `DIST_NORM_B8` / `B16` / `B32`, `DIST_PACK_B16` / `B32` / `B64`, `DIST_PACK4_B32`, `DIST_FIRST_ELEMENT_B8` / `B16` / `B32`, and `DIST_INTLV_B8` / `B16` / `B32`. Other `store_dist` values with UPDATE are not supported yet. A single vector returns the next-window tile. `DIST_INTLV_*` writes 512 bytes and returns the next window. Under UPDATE, `DIST_INTLV_B32` also accepts single-register `i64`, `u64`, and `f64`, interleaved by 32-bit words.
- The window must already be an origin window (`coord=0`). Inside `tla.vec.func`, use `tla.range` to assign the returned tile back. A negative `post_update_stride` is rejected. A nonzero stride can be passed only under `POST_MODE_UPDATE`. Omitting the stride, or passing `None`, advances by the window. An explicit `0` still performs this store, and the next window stays at the current address.
- Integer `VectorSSA[dtype, 2]` stores into a contiguous, unit-stride, static 64-element `Int64` or `UInt64` UB tile. The source and destination element types match, and the call must pass a 64-lane `mask`. `DIST_NORM` can use `POST_MODE_UPDATE`: the first 32 lanes write from the destination address, and the next 32 lanes write from `min(effective stride, 32)` elements. When the two groups write the same elements, the second group overwrites the first. The returned window advances by the full effective stride. Double-VL `DIST_PACK_B64` accepts only `POST_MODE_NORMAL`: the low 32 bits of lanes 0–31 and lanes 32–63 are written as two groups, starting at byte offsets 0 and 256.

## Example

The Float32 window has length 64 and coordinate 0. `load` produces the vector to store. `mask` is created with [`tla.create_mask`](../simd/mask.md#tlacreate_mask) using the same element type and `tla.mask.ALL`, so all elements are valid, and is used with `DIST_NORM` and `DIST_PACK_B32`. `DIST_PACK_B64` uses a separate Float64 window of length 32.

```python
with tla.vector():
    ub_f32 = tla.make_tensor(
        tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256),
        tla.make_layout(
            tla.make_shape(64),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    ub_f64 = tla.make_tensor(
        tla.allocate(32, tla.Float64, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(32),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    with tla.vec.func(mode="simd"):
        # Omit params: contiguous load
        ub_f32_w = tla.tile_view(ub_f32, tla.make_shape(64), tla.make_coord(0))
        value = ub_f32_w.load()

        keep = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)

        # Omit params: contiguous store
        ub_f32_w.store(value)
        # Explicit contiguous store
        ub_f32_w.store(value, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_NORM))
        # Store as b32
        ub_f32_w.store(value, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_NORM_B32))
        # Packed b32 store
        ub_f32_w.store(value, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32))
        # Packed b32 store with a mask
        ub_f32_w.store(value, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32), mask=keep)
        # Store lane 0, 4 bytes
        ub_f32_w.store(value, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32))
        # Contiguous store with a mask
        ub_f32_w.store(value, tla.params.NormalStoreParams(), mask=keep)

        # Store, then advance the window
        nxt = ub_f32_w.store(
            value,
            tla.params.NormalStoreParams(
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
                post_update_stride=64,
            ),
        )

        ub_f64_w = tla.tile_view(ub_f64, tla.make_shape(32), tla.make_coord(0))

        # Omit params: contiguous load
        wide = ub_f64_w.load()
        # Packed b64 store
        ub_f64_w.store(wide, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B64))
```

The Int64 window has length 64, unit stride, and coordinate 0. Load a `VectorSSA[dtype, 2]` first, then store it with a 64-lane mask. Omitting the stride advances by these 64 elements. `DIST_PACK_B64` stays in normal mode.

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
        # Int64 double-VL contiguous store with a 64-lane mask
        ub_i64_w.store(pair, tla.params.NormalStoreParams(), mask=keep)

        # Int64 double-VL contiguous store, then advance by the window
        nxt = ub_i64_w.store(
            pair,
            tla.params.NormalStoreParams(post_mode=tla.params.PostMode.POST_MODE_UPDATE),
            mask=keep,
        )

        # Int64 double-VL packed store of the low 32 bits
        ub_i64_w.store(
            pair,
            tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B64),
            mask=keep,
        )
```

The Float16 allocation has length 256, which is 512 bytes. A one-vector store uses a window of length 128. `DIST_DINTLV_B16` reads a pair of vectors from the length-256 window, and `DIST_INTLV_B16` stores that pair. `DIST_NORM_B16`, `DIST_PACK_B16`, and `DIST_FIRST_ELEMENT_B16` store one vector.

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

        # Omit params: contiguous load
        one = ub_f16_one.load()
        # Store as b16
        ub_f16_one.store(one, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_NORM_B16))
        # Packed b16 store
        ub_f16_one.store(one, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B16))
        # Store lane 0, 2 bytes
        ub_f16_one.store(one, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B16))
        # b16 deinterleave into two vectors
        even, odd = ub_f16_w.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B16))
        # b16 interleave store
        ub_f16_w.store((even, odd), tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_INTLV_B16))

        # Interleave store, then advance the window
        nxt = ub_f16_w.store(
            (even, odd),
            tla.params.NormalStoreParams(
                store_dist=tla.params.StoreDist.DIST_INTLV_B16,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
            ),
        )
```

The UInt8 allocation has length 512. A one-vector store uses a window of length 256. `DIST_NORM_B8`, `DIST_PACK4_B32`, and `DIST_FIRST_ELEMENT_B8` store the vector from `load`. `DIST_INTLV_B8` stores the pair that `DIST_DINTLV_B8` reads from the length-512 window. `DIST_INTLV_B32` uses a Float32 window of length 128.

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
    ub_f32 = tla.make_tensor(
        tla.allocate(128, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(128),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    with tla.vec.func(mode="simd"):
        # Omit params: contiguous load
        ub_u8_one = tla.tile_view(ub_u8, tla.make_shape(256), tla.make_coord(0))
        ub_u8_w = tla.tile_view(ub_u8, tla.make_shape(512), tla.make_coord(0))
        byte = ub_u8_one.load()

        keep = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.UInt8)

        # Store as b8
        ub_u8_one.store(byte, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_NORM_B8))
        # Pack to bytes under the mask
        ub_u8_one.store(byte, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK4_B32), mask=keep)
        # Store lane 0, 1 byte
        ub_u8_one.store(byte, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B8))
        # b8 deinterleave into two vectors
        even, odd = ub_u8_w.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B8))
        # b8 interleave store
        ub_u8_w.store((even, odd), tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_INTLV_B8))

        ub_f32_w = tla.tile_view(ub_f32, tla.make_shape(128), tla.make_coord(0))

        # b32 deinterleave into two vectors
        even, odd = ub_f32_w.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B32))
        # b32 interleave store
        ub_f32_w.store((even, odd), tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_INTLV_B32))
```

---

[Data Movement](index.md)
