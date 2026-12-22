---
nav_order: 65
---

# Packed-bitmap mask data store (tla.Tensor.store)

[Language Reference](../index.md) | [API Quick Reference](../../quick_reference.md)

[Data Movement](index.md)

API: `tla.Tensor.store`

## Prototype

```python
tla.Tensor.store(value: VectorSSA | MaskSSA | tuple[VectorSSA, VectorSSA], params: StoreParams | None = None, *, mask: MaskSSA | None = None) -> _Tensor | None
```

Shared description and constraints are in [tla.Tensor.store](index.md#tla-tensor-store). This page covers only **mask bitmap store**.

## Description

Collect each lane of the mask into 1 bit and pack those bits into the one-dimensional contiguous UB that `dst` points to (`coord=0`).

## Parameters

- `value` (`MaskSSA`, required): Mask to pack into a bitmap.
- `params` (positional, required): `tla.params.UnalignMaskStoreParams`. It has no fields.
- `mask` (keyword only): Do not fill it in. The content to write is already in `value`.

## Constraints

- A b16 mask has 128 lanes, writes 16 bytes, and the start address of `dst` is 16-byte aligned. The next write continues from byte 16.
- A b32 mask has 64 lanes, writes 8 bytes, and the start address of `dst` is 8-byte aligned. The next write continues from byte 8.
- The returned tile skips, from the original `dst` start, the number of bytes just written, and it can be written again directly. The pointer type follows `dst`, including its alignment declaration. When this tile is used again later, the caller ensures that the address still meets the alignment of that operation.

## Example

Eight lanes pack into one byte. The figure counts lanes. It does not assign a bit position inside the byte.

```text
8 lanes      0  1  1  0  1  0  0  1
             └──────── 1 byte ────────┘
```

```text
byte   0 ................ 15 | 16 ...............
b16    [ 16 bytes written this time ]   next_dst
```

```text
byte   0 ....... 7 | 8 ...............
b32    [ 8 bytes ]   next_dst
```

A b16 mask has 128 lanes and writes 16 bytes. The destination is 8 Float16 values, and its start is 16-byte aligned. A b32 mask has 64 lanes and writes 8 bytes. The destination is 8 Float32 values, and its start is 8-byte aligned. The mask is `tla.mask.ALL`, built for that element width.

```python
with tla.vector():
    ub_f16 = tla.make_tensor(
        tla.allocate(8, tla.Float16, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(8),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    ub_f32 = tla.make_tensor(
        tla.allocate(8, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(8),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    with tla.vec.func(mode="simd"):
        # Pack a b16 mask into 16 bytes
        ub_f16_w = tla.tile_view(ub_f16, tla.make_shape(8), tla.make_coord(0))
        preg = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float16)
        ub_f16_w.store(preg, tla.params.UnalignMaskStoreParams())

        # Pack a b32 mask into 8 bytes
        ub_f32_w = tla.tile_view(ub_f32, tla.make_shape(8), tla.make_coord(0))
        preg = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        ub_f32_w.store(preg, tla.params.UnalignMaskStoreParams())
```

---

[Data Movement](index.md)
