---
nav_order: 53
---

# DataBlock UB data load (tla.Tensor.load)

[Language Reference](../index.md) | [API Quick Reference](../../quick_reference.md)

[Data Movement](index.md)

API: `tla.Tensor.load`

## Prototype

```python
tla.Tensor.load(params: LoadParams | None = None, *, mask: MaskSSA | None = None) -> MaskSSA | VectorSSA | tuple[VectorSSA, VectorSSA] | tuple[MaskSSA | VectorSSA | tuple[VectorSSA, VectorSSA], _Tensor]
```

Shared description and constraints are in [tla.Tensor.load](index.md#tla-tensor-load). This page covers only **gather by DataBlock**.

## Description

Do not read contiguous elements. Take blocks at intervals of 32-byte DataBlocks, corresponding to AscendC `DATA_BLOCK_COPY`. b8, b16, and b32 are supported (b8 includes i8 and u8, and Bool is treated as b8). When the tile is smaller, the result is still a full VL.

## Parameters

- `params` (positional, required): `tla.params.BlockLoadParams`. Fields are in the table "tla.params.BlockLoadParams".
- `mask` (keyword only, omitted by default): Optional. The meaning is in Constraints.

### Fields

Table: `tla.params.BlockLoadParams`

| Field | Type | Default | Description |
|---|---|---|---|
| `block_stride` | `int` | `0` | Gap between block starts, in units of 32-byte DataBlocks. `0` replicates the first block into all 8 slots. Range `[0, 65535]`. |
| `post_mode` | `tla.params.PostMode` | `POST_MODE_NORMAL` | `POST_MODE_NORMAL` or `POST_MODE_UPDATE`. |
| `repeat_stride` | `Any` | `0` | Under `POST_MODE_NORMAL`, this is a compile-time address pre-offset, in units of 32-byte blocks, range `[0, 65535]`. Only when `post_mode` is `POST_MODE_UPDATE` does it become the advance stride, and a static value must be in `[1, 65535]`. |

## Constraints

- Both `post_mode` values can carry `mask`. If any element in a 32-byte block is selected, the whole block is loaded. When the whole block is masked off, the corresponding result block is set to zero. For each selected block, all 32 bytes must be readable in UB. Omitting `mask` selects everything.
- `block_stride` must be in `[0, 65535]` under both `post_mode` values. `0` replicates the first block into all 8 slots. `repeat_stride` of `POST_MODE_NORMAL` is also in `[0, 65535]`. `POST_MODE_UPDATE` returns `(vector, next_tile)`. A static `repeat_stride` must be in `[1, 65535]`, and the unit is still a 32-byte block. The window must already be an origin window (`coord=0`). Inside `tla.vec.func`, use `tla.range` to assign `next_tile` back.

## Example

The UInt8 window has length 256, one vector, and coordinate 0. `block_stride=0` replicates the first block. `block_stride=1` gathers contiguous blocks. `mask` is created with [`tla.create_mask`](../simd/mask.md#tlacreate_mask) using the same element type and `tla.mask.ALL`, so all elements are valid. `repeat_stride=8` is the UPDATE advance, in 32-byte blocks. Store the load result back to the same window with the same `block_stride`.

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

        # Replicate the first block into 8 slots
        value = ub_u8_w.load(tla.params.BlockLoadParams(block_stride=0))
        ub_u8_w.store(value, tla.params.BlockStoreParams(block_stride=0))
        # Gather contiguous blocks under the mask
        value = ub_u8_w.load(tla.params.BlockLoadParams(block_stride=1), mask=keep)
        ub_u8_w.store(value, tla.params.BlockStoreParams(block_stride=1))

        # Gather contiguous blocks, then advance the window
        value, nxt = ub_u8_w.load(
            tla.params.BlockLoadParams(
                block_stride=1,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
                repeat_stride=8,
            )
        )
        ub_u8_w.store(value, tla.params.BlockStoreParams(block_stride=1))
```

---

[Data Movement](index.md)
