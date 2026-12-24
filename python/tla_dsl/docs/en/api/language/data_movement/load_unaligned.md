---
nav_order: 52
---

# Unaligned-address UB data load (tla.Tensor.load)

[Language Reference](../index.md) | [API Quick Reference](../../quick_reference.md)

[Data Movement](index.md)

API: `tla.Tensor.load`

## Prototype

```python
tla.Tensor.load(params: LoadParams | None = None, *, mask: MaskSSA | None = None) -> MaskSSA | VectorSSA | tuple[VectorSSA, VectorSSA] | tuple[MaskSSA | VectorSSA | tuple[VectorSSA, VectorSSA], _Tensor]
```

Shared description and constraints are in [tla.Tensor.load](index.md#tla-tensor-load). This page covers only **unaligned-address load**.

## Description

Use this section when the source UB address does not meet the alignment required by an aligned load. A single register defaults to `DIST_NORM`. `DIST_DINTLV_B8` / `B16` / `B32` is a two-path move-in, and `post_mode` must be set to `POST_MODE_UPDATE` at the same time. A `DIST_NORM` load of `Int64` / `UInt64` in `POST_MODE_NORMAL` requires a 32-element tile without `length`, and a 64-element tile with `length=tla.arch.VLx2`.

## Parameters

- `params` (positional, required): `tla.params.UnalignLoadParams`. Fields are in the table "tla.params.UnalignLoadParams".
- `mask` (keyword only): This load does not use it.

### Fields

Table: `tla.params.UnalignLoadParams`

| Field | Type | Default | Description |
|---|---|---|---|
| `load_dist` | `tla.params.LoadDist` | `DIST_NORM` | Only `DIST_NORM`, `DIST_DINTLV_B8`, `DIST_DINTLV_B16`, and `DIST_DINTLV_B32` are supported. `DIST_NORM` is a single register. `DIST_DINTLV_B8` / `B16` / `B32` is a two-path deinterleave; see Description. It requires `POST_MODE_UPDATE`. |
| `post_mode` | `tla.params.PostMode` | `POST_MODE_NORMAL` | `POST_MODE_NORMAL` or `POST_MODE_UPDATE`. |
| `post_update_stride` | `Any` | `None` | Meaningful only when `post_mode` is `POST_MODE_UPDATE`. Omitting it, or passing `None`, advances by `origin_shape`. An explicit `0` stays at the current address and has zero valid lanes. A valid stride is counted in elements: `[0, VL]` for one path, and `[0, 2 * VL]` for two paths. `VL` is the number of elements one 256-byte register can hold. |
| `length` | `_Sentinel \| None` | `None` | `None` selects one VL. `tla.arch.VLx2` is only used with `DIST_NORM` and loads a register pair from a contiguous 64-element `Int64` or `UInt64` window. |

## Constraints

- This load does not use the keyword `mask`.
- When `load_dist` is not `DIST_NORM`, `post_mode` must be `POST_MODE_UPDATE`. The non-default distributions today are `DIST_DINTLV_B8` / `B16` / `B32`. One path returns `(vector, next_tile)`. Two paths return `((even, odd), next_tile)`. A valid stride is `[0, VL]` for one path and `[0, 2 * VL]` for two paths. `VL` is the number of elements one 256-byte register can hold. A one-path stride outside that range is rejected, for example stride 65 on `f32`. An explicit `0` stays at the current address and has zero valid lanes.
- The window must already be an origin window (`coord=0`), and the layout must be contiguous (each dimension's stride is 1). Inside `tla.vec.func`, use `tla.range` to assign `next_tile` back. A loop that meets the optimization conditions hoists Pre and Post out of the loop. When the loop contains a dynamic `if`, each iteration still executes two instructions. A short two-path stride guarantees only the even and odd lanes that correspond to the valid source prefix. The source UB must leave room for two full-width registers.
- Two paths split adjacent elements: one path takes even indices, and the other takes odd indices. A single-byte source of `DIST_DINTLV_B8` may be `i1`, `i8`, `u8`, `f8E4M3FN`, `f8E5M2`, `hif8`, `f8e8m0`, `f4e2m1x2`, `f4e1m2x2`, or `i4x2`. One read takes 512 bytes, and each of the two results has 256 single-byte elements. For `u16` with `DIST_DINTLV_B8`, the low byte goes to the first path and the high byte goes to the second. `i16` / `u16` / `f16` / `bf16` of `DIST_DINTLV_B16` yield two 128-lane vectors, and `u32` yields two 64-lane vectors. `DIST_DINTLV_B32` supports `f32`, `i32`, `u32`, `i64`, `u64`, and `f64`. A short stride guarantees only the even and odd lanes that correspond to the valid source prefix. The source UB must leave room for two full-width registers.

## Example

The single-register window is Float32 of length 64, with coordinate 0 and a contiguous layout. `post_update_stride=32` is inside `[0, VL]`, and VL is 64. Store the load result back to the same window.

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
        ub_f32_w.store(value, tla.params.UnalignStoreParams())

        # Unaligned load, then advance the window
        value, nxt = ub_f32_w.load(
            tla.params.UnalignLoadParams(
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
                post_update_stride=32,
            )
        )
        ub_f32_w.store(value, tla.params.UnalignStoreParams())
```

A two-path load keeps room for two full registers. The UInt8 window has length 512, the Float16 window has length 256, and the Float32 window has length 128. Each is 512 bytes, and the coordinate is 0. Each `DIST_DINTLV_*` also sets `POST_MODE_UPDATE`. Store the load result with the matching `DIST_INTLV_*`.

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
        pair, nxt = ub_u8_w.load(
            tla.params.UnalignLoadParams(
                load_dist=tla.params.LoadDist.DIST_DINTLV_B8,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
            )
        )
        even, odd = pair
        ub_u8_w.store(
            (even, odd),
            tla.params.UnalignStoreParams(
                store_dist=tla.params.StoreDist.DIST_INTLV_B8,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
            ),
        )

        # b16 deinterleave into two vectors, then advance the window
        pair, nxt = ub_f16_w.load(
            tla.params.UnalignLoadParams(
                load_dist=tla.params.LoadDist.DIST_DINTLV_B16,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
            )
        )
        even, odd = pair
        ub_f16_w.store(
            (even, odd),
            tla.params.UnalignStoreParams(
                store_dist=tla.params.StoreDist.DIST_INTLV_B16,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
            ),
        )

        # b32 deinterleave into two vectors, then advance the window
        pair, nxt = ub_f32_w.load(
            tla.params.UnalignLoadParams(
                load_dist=tla.params.LoadDist.DIST_DINTLV_B32,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
            )
        )
        even, odd = pair
        ub_f32_w.store(
            (even, odd),
            tla.params.UnalignStoreParams(
                store_dist=tla.params.StoreDist.DIST_INTLV_B32,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
            ),
        )
```

The Int64 window has length 64, unit stride, and coordinate 0. `length=tla.arch.VLx2` uses the unaligned entry and reads two VLs. Omitting the stride advances by these 64 elements. Store the load result back to the same window.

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
        ub_i64_w.store(pair, tla.params.UnalignStoreParams())

        # Int64 double-VL unaligned load, then advance by the window
        pair, nxt = ub_i64_w.load(
            tla.params.UnalignLoadParams(
                length=tla.arch.VLx2,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
            )
        )
        ub_i64_w.store(pair, tla.params.UnalignStoreParams())
```

---

[Data Movement](index.md)
