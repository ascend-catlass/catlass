---
nav_order: 62
---

# Unaligned-address data store to UB (tla.Tensor.store)

[Language Reference](../index.md) | [API Quick Reference](../../quick_reference.md)

[Data Movement](index.md)

API: `tla.Tensor.store`

## Prototype

```python
tla.Tensor.store(value: VectorSSA | MaskSSA | tuple[VectorSSA, VectorSSA], params: StoreParams | None = None, *, mask: MaskSSA | None = None) -> _Tensor | None
```

Shared description and constraints are in [tla.Tensor.store](index.md#tla-tensor-store). This page covers only **unaligned-address store**.

## Description

Use this section when the destination UB address does not meet the alignment required by an aligned store. The default is a single-register `DIST_NORM`. `DIST_INTLV_B8` / `B16` / `B32` is a two-path write-out, and it requires `post_mode=POST_MODE_UPDATE`.

## Parameters

- `value` (`VectorSSA` or a pair, required): One vector for a single register. `(even, odd)` for two paths.
- `params` (positional, required): `tla.params.UnalignStoreParams`. Fields are in the table "tla.params.UnalignStoreParams".
- `mask` (keyword only): This store does not use it.

### Fields

Table: `tla.params.UnalignStoreParams`

| Field | Type | Default | Description |
|---|---|---|---|
| `store_dist` | `tla.params.StoreDist` | `DIST_NORM` | Only `DIST_NORM`, `DIST_INTLV_B8`, `DIST_INTLV_B16`, and `DIST_INTLV_B32` are supported. `DIST_NORM` is a single register. `DIST_INTLV_B8` / `B16` / `B32` is a two-path interleave; see Description. It requires `POST_MODE_UPDATE`. |
| `post_mode` | `tla.params.PostMode` | `POST_MODE_NORMAL` | `POST_MODE_NORMAL`, `POST_MODE_UPDATE`, or `POST_MODE_UPDATE_NBYTES`. Only this class's `post_mode` accepts `POST_MODE_UPDATE_NBYTES`. It appends by the byte count recorded by `squeeze`. |
| `post_update_stride` | `Any` | `None` | Meaningful only when `post_mode` is `POST_MODE_UPDATE`. Omitting it, or passing `None`, advances by `origin_shape`. An explicit `0` writes zero elements and stays at the current address. A valid stride is `[0, VL]` for one path and `[0, 2 * VL]` for two paths. Under `POST_MODE_UPDATE_NBYTES`, omit the field or pass the compile-time constant `0`. |

## Constraints

- When `store_dist` is not `DIST_NORM`, `POST_MODE_UPDATE` is required. The non-default distributions today are `DIST_INTLV_B8` / `B16` / `B32`. They accept two vectors, and the stride range extends to `[0, 2 * VL]` elements. The stride decides both the written length and the address advance. The prefix of the interleaved result is written out. A short stride guarantees only the corresponding prefix. The compiler generates two unaligned move-outs that share one `ureg`.
- `POST_MODE_NORMAL`: write by the destination's valid length, at most one vector of elements. This store does not accept the keyword `mask`.
- `POST_MODE_UPDATE`: the valid stride decides both how many elements are written and how far the address advances. The window must already be an origin window (`coord=0`), and the layout must be contiguous. Inside `tla.vec.func`, use `tla.range` to assign the returned next window back. A loop that meets the optimization conditions hoists Pre and Post out of the loop.
- `POST_MODE_UPDATE_NBYTES` accepts only `tla.params.UnalignStoreParams`. Other params classes that pass this value are rejected. Omit `post_update_stride`, or pass the compile-time `0`, and omit `mask`. The target is a one-dimensional contiguous UB with `coord=0`, and its element type matches the source vector. Supported types are `Float16`, `Float32`, `Int8`, `UInt8`, `Int16`, `UInt16`, `Int32`, and `UInt32`.
- An unaligned store of `VectorSSA[dtype, 2]` accepts only `DIST_NORM`. The destination is `Int64` or `UInt64`, and the source and destination element types match. `POST_MODE_NORMAL` writes a prefix of the destination's valid length, in `[1, 64]` elements. `POST_MODE_UPDATE` uses a stride in `[0, 64]` elements and returns the next window. An explicit `0` writes zero elements and leaves the address unchanged. This store does not accept `mask`.
- Before each append, call `squeeze(..., record_nbytes=True)` in the same SIMD region. Call `store` again before the count is overwritten. `store` takes the recorded byte count from the start of the source vector, writes it at the base of the passed window plus the current offset, then advances the offset and returns the passed window. Appends in the same region share the write offset and the pending tail. The tail writeback uses the destination base of the last such `store`. From the first append until SIMD is exited and synchronization completes, other reads and writes must stay out of the compressed output range. The byte count recorded by `squeeze` must be kept until the corresponding `store`.

### Append by the recorded byte count

Each Int16 element is 2 bytes. The first round's 3 elements are 6 bytes, and the second round's 2 elements are 4 bytes. Ten bytes do not fill 32 bytes, so they stay in hardware first and are written to the start of `dst` only after leaving SIMD.

```text
hardware staging (32 bytes; a partial block is not written to UB yet)
round 1    [7][9][12]..............
round 2    [7][9][12][20][24]......
after exit   these 10 bytes are written from dst byte 0, that is dst[0:5]
```

Parameters of `squeeze` are in [`tla.squeeze` description](../simd/compress.md#tlasqueeze).

1. On entry to the SIMD region, the compiler sets the write offset to 0 and clears the staged tail.
2. The first round's `squeeze(..., record_nbytes=True)` packs 3 Int16 values, and the hardware records 6 bytes. `store` leaves these 6 bytes in hardware, and the offset advances to 6. The second round records another 4 bytes and appends them. The total is 10 bytes, which does not fill a 32-byte block, so it becomes the pending tail.
3. After the loop ends, the compiler writes the staged 10 bytes to `dst_ub[0:5]`. After SIMD is exited and synchronization completes, the first 5 elements are `[7, 9, 12, 20, 24]`.

## Example

The single-register destination is Float32 of length 64 with coordinate 0. The vector comes from an unaligned load of that window. `post_update_stride` is 32.

```python
with tla.vector():
    ub_f32 = tla.make_tensor(
        tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(64),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    with tla.vec.func(mode="simd"):
        ub_f32_w = tla.tile_view(ub_f32, tla.make_shape(64), tla.make_coord(0))

        # Unaligned load
        value = ub_f32_w.load(tla.params.UnalignLoadParams())
        # Unaligned store
        ub_f32_w.store(value, tla.params.UnalignStoreParams())

        # Unaligned store, then advance the window
        nxt = ub_f32_w.store(
            value,
            tla.params.UnalignStoreParams(
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
                post_update_stride=32,
            ),
        )
```

A two-path store uses a 512-byte source. UInt8 has length 512, Float16 has length 256, and Float32 has length 128. Read a pair with the matching `DIST_DINTLV_*`, then store it with `DIST_INTLV_*` and `post_mode=POST_MODE_UPDATE`.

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
    ub_f16 = tla.make_tensor(
        tla.allocate(256, tla.Float16, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(256),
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
        ub_u8_w = tla.tile_view(ub_u8, tla.make_shape(512), tla.make_coord(0))
        ub_f16_w = tla.tile_view(ub_f16, tla.make_shape(256), tla.make_coord(0))
        ub_f32_w = tla.tile_view(ub_f32, tla.make_shape(128), tla.make_coord(0))

        # b8 deinterleave into two vectors, then advance the window
        pair, _ = ub_u8_w.load(
            tla.params.UnalignLoadParams(
                load_dist=tla.params.LoadDist.DIST_DINTLV_B8,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
            )
        )
        even, odd = pair

        # Interleave store, then advance the window
        ub_u8_w.store(
            (even, odd),
            tla.params.UnalignStoreParams(
                store_dist=tla.params.StoreDist.DIST_INTLV_B8,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
            ),
        )

        # b16 deinterleave into two vectors, then advance the window
        pair, _ = ub_f16_w.load(
            tla.params.UnalignLoadParams(
                load_dist=tla.params.LoadDist.DIST_DINTLV_B16,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
            )
        )
        even, odd = pair

        # Interleave store, then advance the window
        ub_f16_w.store(
            (even, odd),
            tla.params.UnalignStoreParams(
                store_dist=tla.params.StoreDist.DIST_INTLV_B16,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
            ),
        )

        # b32 deinterleave into two vectors, then advance the window
        pair, _ = ub_f32_w.load(
            tla.params.UnalignLoadParams(
                load_dist=tla.params.LoadDist.DIST_DINTLV_B32,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
            )
        )
        even, odd = pair

        # Interleave store, then advance the window
        ub_f32_w.store(
            (even, odd),
            tla.params.UnalignStoreParams(
                store_dist=tla.params.StoreDist.DIST_INTLV_B32,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
            ),
        )
```

Appending by byte count uses an Int16 source of length 256 and an Int16 destination of length 128. A `tile_view` coordinate counts tiles: tile 0 and tile 1 each hold 128 elements. The first tile keeps 3 elements and the second keeps 2. `squeeze(..., record_nbytes=True)` records the byte count, and `POST_MODE_UPDATE_NBYTES` writes onto the destination at coordinate 0. `post_update_stride` is omitted.

```python
with tla.vector():
    src_i16 = tla.make_tensor(
        tla.allocate(256, tla.Int16, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(256),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    dst_i16 = tla.make_tensor(
        tla.allocate(128, tla.Int16, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(128),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    with tla.vec.func(mode="simd"):
        # Append the recorded byte count, keeping 3
        head = tla.tile_view(src_i16, tla.make_shape(128), tla.make_coord(0))
        keep, _ = tla.update_mask(3, dtype=tla.Int16)
        packed = tla.squeeze(head.load(), keep, record_nbytes=True)
        dst_i16.store(
            packed,
            tla.params.UnalignStoreParams(post_mode=tla.params.PostMode.POST_MODE_UPDATE_NBYTES),
        )

        # Append the recorded byte count, keeping 2
        tail = tla.tile_view(src_i16, tla.make_shape(128), tla.make_coord(1))
        keep, _ = tla.update_mask(2, dtype=tla.Int16)
        packed = tla.squeeze(tail.load(), keep, record_nbytes=True)
        dst_i16.store(
            packed,
            tla.params.UnalignStoreParams(post_mode=tla.params.PostMode.POST_MODE_UPDATE_NBYTES),
        )
```

The Int64 window has length 64, unit stride, and coordinate 0. Load a register pair through the unaligned entry, then store it by the destination's valid length. Omitting the stride advances by these 64 elements.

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

        # Int64 double-VL unaligned load
        pair = ub_i64_w.load(tla.params.UnalignLoadParams(length=tla.arch.VLx2))
        # Int64 double-VL unaligned store
        ub_i64_w.store(pair, tla.params.UnalignStoreParams())

        # Int64 double-VL unaligned store, then advance by the window
        nxt = ub_i64_w.store(
            pair,
            tla.params.UnalignStoreParams(post_mode=tla.params.PostMode.POST_MODE_UPDATE),
        )
```

---

[Data Movement](index.md)
