---
nav_order: 64
---

# Mask-register data store to UB (tla.Tensor.store)

[Language Reference](../index.md) | [API Quick Reference](../../quick_reference.md)

[Data Movement](index.md)

API: `tla.Tensor.store`

## Prototype

```python
tla.Tensor.store(value: VectorSSA | MaskSSA | tuple[VectorSSA, VectorSSA], params: StoreParams | None = None, *, mask: MaskSSA | None = None) -> _Tensor | None
```

Shared description and constraints are in [tla.Tensor.store](index.md#tla-tensor-store). This page covers only **mask-register store**.

## Description

Write a mask register back to an aligned bitmap on UB. `value` is a `MaskSSA`, not a vector.

## Parameters

- `value` (`MaskSSA`, required): Mask to write back.
- `params` (positional, required): `tla.params.MaskStoreParams`. Fields are in the table "tla.params.MaskStoreParams".
- `mask` (keyword only): Do not fill it in. The value to write back is this `MaskSSA` in `value`.

### Fields

Table: `tla.params.MaskStoreParams`

| Field | Type | Default | Description |
|---|---|---|---|
| `store_dist` | `tla.params.MaskStoreDist` | `DIST_NORM` | Only `DIST_NORM` and `DIST_PACK` are supported. `DIST_NORM` writes 32 contiguous bytes. `DIST_PACK` keeps only the bits at even positions and writes 16 bytes. |
| `post_mode` | `tla.params.PostMode` | `POST_MODE_NORMAL` | `POST_MODE_NORMAL` or `POST_MODE_UPDATE`. |
| `post_update_stride` | `Any` | `0` | Meaningful only when `post_mode` is `POST_MODE_UPDATE`. The unit is bytes, and the value must be nonnegative. `0` still returns a tile at the same address after the write. A nonzero stride can be passed only under `POST_MODE_UPDATE`. |

## Constraints

- Do not also pass the keyword `mask=`. The value to write back is this `MaskSSA` in `value`.
- `tla.params.MaskStoreDist.DIST_PACK` keeps only the bits at even positions and writes 16 bytes.
- `POST_MODE_UPDATE` returns the next-window tile. The stride unit is bytes. The default `0` does not advance the address. The window must already be an origin window (`coord=0`). Inside `tla.vec.func`, use `tla.range` to assign the returned tile back. A negative stride is rejected.

## Example

The bitmap window is UInt8 of length 32 with coordinate 0. `MaskLoadParams` reads a `MaskSSA`. `DIST_NORM` then writes 32 bytes, and `DIST_PACK` writes 16 bytes. The UPDATE stride 32 is in bytes.

```python
with tla.vector():
    ub_u8 = tla.make_tensor(
        tla.allocate(32, tla.UInt8, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(32),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    with tla.vec.func(mode="simd"):
        ub_u8_w = tla.tile_view(ub_u8, tla.make_shape(32), tla.make_coord(0))

        # Load the bitmap with DIST_NORM
        preg = ub_u8_w.load(tla.params.MaskLoadParams())
        # Store the bitmap with DIST_NORM, 32 bytes
        ub_u8_w.store(preg, tla.params.MaskStoreParams())
        # Pack the bitmap into 16 bytes
        ub_u8_w.store(preg, tla.params.MaskStoreParams(store_dist=tla.params.MaskStoreDist.DIST_PACK))

        # Store the bitmap, then advance the window
        nxt = ub_u8_w.store(
            preg,
            tla.params.MaskStoreParams(
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
                post_update_stride=32,
            ),
        )
```

---

[Data Movement](index.md)
