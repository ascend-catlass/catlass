---
nav_order: 54
---

# Mask-bit UB data load (tla.Tensor.load)

[Language Reference](../index.md) | [API Quick Reference](../../quick_reference.md)

[Data Movement](index.md)

API: `tla.Tensor.load`

## Prototype

```python
tla.Tensor.load(params: LoadParams | None = None, *, mask: MaskSSA | None = None) -> MaskSSA | VectorSSA | tuple[VectorSSA, VectorSSA] | tuple[MaskSSA | VectorSSA | tuple[VectorSSA, VectorSSA], _Tensor]
```

Shared description and constraints are in [tla.Tensor.load](index.md#tla-tensor-load). This page covers only **mask-bit load**.

## Description

Read a bitmap in UB into a mask register. It is not read into a vector register.

## Parameters

- `params` (positional, required): `tla.params.MaskLoadParams`. Fields are in the table "tla.params.MaskLoadParams".
- `mask` (keyword only): Do not fill it in. The mask to load is specified by `params`.

### Fields

Table: `tla.params.MaskLoadParams`

| Field | Type | Default | Description |
|---|---|---|---|
| `load_dist` | `tla.params.MaskLoadDist` | `DIST_NORM` | Values are in the table "MaskLoadDist" below. |
| `post_mode` | `tla.params.PostMode` | `POST_MODE_NORMAL` | `POST_MODE_NORMAL` or `POST_MODE_UPDATE`. |
| `post_update_stride` | `Any` | `0` | Meaningful only when `post_mode` is `POST_MODE_UPDATE`. The unit is bytes, and the value must be nonnegative. `0` returns a tile at the same address after the load. A nonzero stride can be passed only under `POST_MODE_UPDATE`. |

Table: MaskLoadDist

| Value | Meaning |
| --- | --- |
| `DIST_NORM` | Bit-packed mask load |
| `DIST_US` | Bit upsample |
| `DIST_DS` | Bit downsample |

## Constraints

- `DIST_NORM` requires the UB element type to be a b8, b16, b32, or b64 scalar. The mask width of the default `tla.params.MaskLoadParams()` follows the physical VL: `256 / sizeof(T)`. For example, `UInt8` gives `mask<256>` and `UInt16` gives `mask<128>`, independent of a smaller `origin_shape`.
- `DIST_US` / `DIST_DS`: the element type may be any b8, b16, b32, or b64 scalar, and it is used only to compute the UB address. The arrangement of mask bits does not depend on the element width. When the product of the static tile shape is in `{32,64,128,256}`, `N` of `!tla.mask<N>` takes that product. Otherwise `N=256`.
- Byte-offset alignment (address `base + offset×sizeof(T)`): `DIST_NORM` -> `VL/8`; `DIST_US` -> `VL/16`; `DIST_DS` -> `min(32, VL/4)`. When VL=256, that is 32B / 16B / 32B.
- `POST_MODE_UPDATE` returns `(mask, next_tile)`. The window must already be an origin window (`coord=0`), and the layout must be contiguous. A negative stride is rejected. Inside `tla.vec.func`, use `tla.range` to assign `next_tile` back. The default stride `0` does not advance the address.

## Example

The bitmap lives in a UInt8 window of length 256, with coordinate 0 and a 32-byte aligned start. `DIST_NORM`, `DIST_US`, and `DIST_DS` all read this UB tile. Store each loaded mask back to the same window with `DIST_NORM`. The UPDATE stride 32 is in bytes.

```python
with tla.vector():
    ub_u8 = tla.make_tensor(
        tla.allocate(256, tla.UInt8, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(256),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    with tla.vec.func(mode="simd"):
        ub_u8_w = tla.tile_view(ub_u8, tla.make_shape(256), tla.make_coord(0))

        # Load the bitmap with DIST_NORM
        preg = ub_u8_w.load(tla.params.MaskLoadParams())
        ub_u8_w.store(preg, tla.params.MaskStoreParams())
        # Bitmap upsample
        preg = ub_u8_w.load(tla.params.MaskLoadParams(load_dist=tla.params.MaskLoadDist.DIST_US))
        ub_u8_w.store(preg, tla.params.MaskStoreParams())
        # Bitmap downsample
        preg = ub_u8_w.load(tla.params.MaskLoadParams(load_dist=tla.params.MaskLoadDist.DIST_DS))
        ub_u8_w.store(preg, tla.params.MaskStoreParams())

        # Load the bitmap with DIST_NORM, then advance the window
        preg, nxt = ub_u8_w.load(
            tla.params.MaskLoadParams(
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
                post_update_stride=32,
            )
        )
        ub_u8_w.store(preg, tla.params.MaskStoreParams())
```

---

[Data Movement](index.md)
