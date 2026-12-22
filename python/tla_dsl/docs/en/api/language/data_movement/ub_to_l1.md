---
nav_order: 42
---

# UB to L1 data movement (tla.copy)

[Language Reference](../index.md) | [API Quick Reference](../../quick_reference.md)

[Data Movement](index.md)

API: `tla.copy`

## Prototype

```python
tla.copy(dst: Tensor, src: Tensor, params: CopyParams | None = None, *, scale: Tensor | None = None, cache_policy: CachePolicy | None = None) -> None
```

Shared description and constraints are in [tla.copy](index.md#tla-copy). This page covers only **UB to L1**.

## Description

After the Vector side finishes, move the UB tile into L1 for the Cube. The common case is row-major UB to L1 `zN`. Also supported: a UB buffer that is already `zN` copied as-is, the MX scale layout of `f8e8m0`, and `zNUnAlign` whose M axis is not aligned to 16 received as L1 `zN`. `zNUnAlign` means something else on the GM side (NC1HWC0 for `img2col`). Do not mix that meaning with this route.

## Parameters

- `dst` (`Tensor`, required): L1 tile.
- `src` (`Tensor`, required): UB tile.
- `params` (omitted): This route has no extra options.
- `scale` (keyword only): Omit it. On this route, MX scale is the tensor being copied. It is not the keyword `scale=`.
- `cache_policy` (keyword only): Omit it. Neither end is GM.

## Constraints

- Packed fp4 is moved by bytes: two fp4 elements share one byte. Each of the following must be even: the innermost `origin_shape` of each tile, the start coordinate on the innermost axis, and the stride that is halved. Any odd value shifts the copy by half a byte. The halved strides include the row stride of a `RowMajor` source and the C0 column pitch of the destination `zN` tile. A value known only at runtime, which cannot be proved even, is rejected as well.

## Support table

| `src_addr` | `src_layout` | `dst_addr` | `dst_layout` | `dtypes` |
|----------|------------|----------|------------|--------|
|`ub`|`RowMajor`|`l1`|`zN`|`f32`,`f16`,`bf16`,`i8`,`i1`,`i16`,`i32`,`u8`,`u16`,`u32`,`f8e4m3fn`,`f8e5m2`,`hif8`,`f4e2m1`,`f4e1m2`|
|`ub`|`zN`|`l1`|`zN`|`f32`,`f16`,`bf16`,`i8`,`i1`,`i16`,`i32`,`u8`,`u16`,`u32`,`f8e4m3fn`,`f8e5m2`,`hif8`,`f4e2m1`,`f4e1m2`|
|`ub`|`zZMxScale`|`l1`|`zZMxScale`|`f8e8m0`|
|`ub`|`nNMxScale`|`l1`|`nNMxScale`|`f8e8m0`|
|`ub`|`zNUnAlign`|`l1`|`zN`|`f32`,`f16`,`bf16`,`i8`,`f8e4m3fn`,`f8e5m2`,`hif8`|

## Example

The row-major UB tile is 16 by 32 Float16 with row stride 32. The L1 destination is a `zN` tile of that shape. A UB tile that is already `zN` uses `zN` on both ends. The `Float4E2M1` tile is logically 4 by 16 with row stride 16, so the inner size and the row stride are both even. The destination `zN` C0 is 64, and the allocation is 16 by 64 so it covers the fractal padding.

```python
with tla.vector():
    # Float16, row-major to zN
    ub_row = tla.make_tensor(
        tla.allocate(512, tla.Float16, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(16, 32),
            tla.make_stride(32, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    l1_zn = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    tla.copy(l1_zn, ub_row)

    # Float16, both ends are zN
    ub_zn = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.ub, 32),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    l1_zn_src = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    tla.copy(l1_zn_src, ub_zn)

    # Float4E2M1, row-major to zN
    ub_fp4 = tla.make_tensor(
        tla.allocate(64, tla.Float4E2M1, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(4, 16),
            tla.make_stride(16, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    l1_fp4 = tla.make_tensor(
        tla.allocate(16 * 64, tla.Float4E2M1, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((4, 16), tla.Float4E2M1, tla.arch.zN),
    )
    tla.copy(l1_fp4, ub_fp4)
```

An MX scale uses the same tag on both ends. The A side is `(128, 4)` with `zZMxScale`. The B side is `(4, 128)` with `nNMxScale`. `zNUnAlign` uses M of 12, and the L1 destination is `zN`.

```python
with tla.vector():
    # Float8E8M0, both ends are zZMxScale
    ub_sa = tla.make_tensor(
        tla.allocate(128 * 4, tla.Float8E8M0, tla.AddressSpace.ub, 32),
        tla.make_layout_with_tag((128, 4), tla.Float8E8M0, tla.arch.zZMxScale),
    )
    l1_sa = tla.make_tensor(
        tla.allocate(128 * 4, tla.Float8E8M0, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((128, 4), tla.Float8E8M0, tla.arch.zZMxScale),
    )
    tla.copy(l1_sa, ub_sa)

    # Float8E8M0, both ends are nNMxScale
    ub_sb = tla.make_tensor(
        tla.allocate(4 * 128, tla.Float8E8M0, tla.AddressSpace.ub, 32),
        tla.make_layout_with_tag((4, 128), tla.Float8E8M0, tla.arch.nNMxScale),
    )
    l1_sb = tla.make_tensor(
        tla.allocate(4 * 128, tla.Float8E8M0, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((4, 128), tla.Float8E8M0, tla.arch.nNMxScale),
    )
    tla.copy(l1_sb, ub_sb)

    # Float16, zNUnAlign to zN
    ub_unalign = tla.make_tensor(
        tla.allocate(12 * 16, tla.Float16, tla.AddressSpace.ub, 32),
        tla.make_layout_with_tag((12, 16), tla.Float16, tla.arch.zNUnAlign),
    )
    l1_from_unalign = tla.make_tensor(
        tla.allocate(16 * 16, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((12, 16), tla.Float16, tla.arch.zN),
    )
    tla.copy(l1_from_unalign, ub_unalign)
```

---

[Data Movement](index.md)
