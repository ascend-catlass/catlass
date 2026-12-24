---
nav_order: 63
---

# DataBlock data store to UB (tla.Tensor.store)

[Language Reference](../index.md) | [API Quick Reference](../../quick_reference.md)

[Data Movement](index.md)

API: `tla.Tensor.store`

## Prototype

```python
tla.Tensor.store(value: VectorSSA | MaskSSA | tuple[VectorSSA, VectorSSA], params: StoreParams | None = None, *, mask: MaskSSA | None = None) -> _Tensor | None
```

Shared description and constraints are in [tla.Tensor.store](index.md#tla-tensor-store). This page covers only **store by DataBlock**.

## Description

Write a vector back to UB at intervals of 32-byte DataBlocks, rather than as a contiguous write.

## Parameters

- `value` (`VectorSSA`, required): Vector to write back by block.
- `params` (positional, required): `tla.params.BlockStoreParams`. Fields are in the table "tla.params.BlockStoreParams".
- `mask` (keyword only, omitted by default): Optional. The meaning is in Constraints.

### Fields

Table: `tla.params.BlockStoreParams`

| Field | Type | Default | Description |
|---|---|---|---|
| `block_stride` | `int` | `0` | Gap between block starts, in units of 32-byte DataBlocks. |
| `post_mode` | `tla.params.PostMode` | `POST_MODE_NORMAL` | `POST_MODE_NORMAL` or `POST_MODE_UPDATE`. |
| `repeat_stride` | `Any` | `0` | Used as the advance stride only when `post_mode` is `POST_MODE_UPDATE`, in units of 32-byte blocks. A static value must be in `[1, 65535]`. A nonzero value under `POST_MODE_NORMAL` is rejected: this store has no pre-offset. |

## Constraints

- Both `post_mode` values can carry `mask`. Selected elements are written back, and unselected destination elements keep their previous values. When `mask` is omitted, the store writes the destination tile's valid elements.
- A nonzero `repeat_stride` under `POST_MODE_NORMAL` is rejected. `POST_MODE_UPDATE` returns the next-window tile. A static `repeat_stride` must be in `[1, 65535]`. Under `POST_MODE_UPDATE`, a static `block_stride` must be in `[0, 65535]`. The window must already be an origin window (`coord=0`). Inside `tla.vec.func`, use `tla.range` to assign the returned tile back.

## Example

The UInt8 window has length 256 and coordinate 0. The vector comes from a load of that window with `block_stride=1`. `mask` is created with [`tla.create_mask`](../simd/mask.md#tlacreate_mask) using the same element type and `tla.mask.ALL`, so all elements are valid. Under `POST_MODE_NORMAL`, `block_stride` may be 0 or 1, and a nonzero `repeat_stride` is not passed. UPDATE uses `repeat_stride=8`.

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
        keep = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.UInt8)

        # Gather contiguous blocks
        value = ub_u8_w.load(tla.params.BlockLoadParams(block_stride=1))
        # Store with block_stride=0
        ub_u8_w.store(value, tla.params.BlockStoreParams(block_stride=0))
        # Store contiguous blocks with the mask
        ub_u8_w.store(value, tla.params.BlockStoreParams(block_stride=1), mask=keep)

        # Store, then advance by repeat_stride
        nxt = ub_u8_w.store(
            value,
            tla.params.BlockStoreParams(
                block_stride=1,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
                repeat_stride=8,
            ),
        )
```

---

[Data Movement](index.md)
