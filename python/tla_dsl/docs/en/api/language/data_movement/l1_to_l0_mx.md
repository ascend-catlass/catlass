---
nav_order: 34
---

# L1 to L0A and L1 to L0B MX scale data movement (tla.copy)

[Language Reference](../index.md) | [API Quick Reference](../../quick_reference.md)

[Data Movement](index.md)

API: `tla.copy`

## Prototype

```python
tla.copy(dst: Tensor, src: Tensor, params: CopyParams | None = None, *, scale: Tensor | None = None, cache_policy: CachePolicy | None = None) -> None
```

Shared description and constraints are in [tla.copy](index.md#tla-copy). This page covers only **L1 to L0 (MX scale)**.

## Description

On the same copy that moves an L1 matrix block into L0, attach the `f8e8m0` shared exponent that is already on L1. The hardware therefore takes the MX load path. The L0 pair that carries the scale must then be consumed by `tla.mmad_mx`. Handing that pair to `tla.mmad` is incorrect. The reverse is also incorrect: an L0 pair without a scale cannot be handed to `tla.mmad_mx`.

## Parameters

- `dst` (`Tensor`, required): L0A uses `zN`, and L0B uses `nZ`.
- `src` (`Tensor`, required): Matrix block on L1. Dtypes are in the support table on this page (fp8 or fp4), and the dtype is not `f8e8m0`.
- `params` (omitted): This route has no extra options.
- `scale` (`Tensor`, keyword only, required): Located on L1. L0A pairs with `tla.arch.zZMxScale`, and L0B pairs with `tla.arch.nNMxScale`. The storage width follows `i8` / `u8`, and the element type is `f8e8m0`. Write it on the keyword `scale=`.
- `cache_policy` (keyword only): Omit it. Neither end is GM.

## Constraints

- This route passes `scale`. A tile loaded into L0 this way is handed to `tla.mmad_mx`.
- L1 to L0 for the scale does not support transpose.
- When the destination is `zZMxScale` or `nNMxScale`, the source tile must cover a whole L1 row and stack scale blocks by row. The row pitch is checked only when it is a compile-time constant.

## Support table

| `src_addr` | `src_layout` | `dst_addr` | `dst_layout` | `scale_addr` | `scale_layout` | `dtypes` |
|----------|------------|----------|------------|------------|--------------|--------|
|`l1`|`zN`|`l0a`|`zN`|`l1`|`zZMxScale`|`f8e4m3fn`,`f8e5m2`,`f4e2m1`,`f4e1m2`|
|`l1`|`nZ`|`l0a`|`zN`|`l1`|`zZMxScale`|`f8e4m3fn`,`f8e5m2`,`f4e2m1`,`f4e1m2`|
|`l1`|`zN`|`l0b`|`nZ`|`l1`|`nNMxScale`|`f8e4m3fn`,`f8e5m2`,`f4e2m1`,`f4e1m2`|
|`l1`|`nZ`|`l0b`|`nZ`|`l1`|`nNMxScale`|`f8e4m3fn`,`f8e5m2`,`f4e2m1`,`f4e1m2`|

## Example

The matrix block is 128 by 128 `Float8E4M3FN` and covers a whole L1 row. L0A takes the `zN` source with a `(128, 4)` `zZMxScale` tile. L0B takes the `nZ` source with a `(4, 128)` `nNMxScale` tile. After both loads, pass the pair to `tla.mmad_mx`.

```python
with tla.cube():
    # zN into L0A zN, with scale
    l1_a = tla.make_tensor(
        tla.allocate(128 * 128, tla.Float8E4M3FN, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((128, 128), tla.Float8E4M3FN, tla.arch.zN),
    )
    l0_a = tla.make_tensor(
        tla.allocate(128 * 128, tla.Float8E4M3FN, tla.AddressSpace.l0a, 1024),
        tla.make_layout_with_tag((128, 128), tla.Float8E4M3FN, tla.arch.zN),
    )
    l1_sa = tla.make_tensor(
        tla.allocate(128 * 4, tla.Float8E8M0, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((128, 4), tla.Float8E8M0, tla.arch.zZMxScale),
    )
    tla.copy(l0_a, l1_a, scale=l1_sa)

    # nZ into L0B nZ, with scale
    l1_b = tla.make_tensor(
        tla.allocate(128 * 128, tla.Float8E4M3FN, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((128, 128), tla.Float8E4M3FN, tla.arch.nZ),
    )
    l0_b = tla.make_tensor(
        tla.allocate(128 * 128, tla.Float8E4M3FN, tla.AddressSpace.l0b, 1024),
        tla.make_layout_with_tag((128, 128), tla.Float8E4M3FN, tla.arch.nZ),
    )
    l1_sb = tla.make_tensor(
        tla.allocate(4 * 128, tla.Float8E8M0, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((4, 128), tla.Float8E8M0, tla.arch.nNMxScale),
    )
    tla.copy(l0_b, l1_b, scale=l1_sb)

    l0_c = tla.make_tensor(
        tla.allocate(128 * 128, tla.Float32, tla.AddressSpace.l0c, 1024),
        tla.make_layout_with_tag((128, 128), tla.Float32, tla.arch.L0Clayout),
    )

    # Pass the pair to mmad_mx
    tla.mmad_mx(l0_c, l0_a, l0_b, init_c=True, unit_flag=0)
```

The other two rows swap the source layout: `nZ` loads into L0A `zN`, and `zN` loads into L0B `nZ`. The scale layouts stay the same.

```python
with tla.cube():
    # nZ into L0A zN, with scale
    l1_a = tla.make_tensor(
        tla.allocate(128 * 128, tla.Float8E4M3FN, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((128, 128), tla.Float8E4M3FN, tla.arch.nZ),
    )
    l0_a = tla.make_tensor(
        tla.allocate(128 * 128, tla.Float8E4M3FN, tla.AddressSpace.l0a, 1024),
        tla.make_layout_with_tag((128, 128), tla.Float8E4M3FN, tla.arch.zN),
    )
    l1_sa = tla.make_tensor(
        tla.allocate(128 * 4, tla.Float8E8M0, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((128, 4), tla.Float8E8M0, tla.arch.zZMxScale),
    )
    tla.copy(l0_a, l1_a, scale=l1_sa)

    # zN into L0B nZ, with scale
    l1_b = tla.make_tensor(
        tla.allocate(128 * 128, tla.Float8E4M3FN, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((128, 128), tla.Float8E4M3FN, tla.arch.zN),
    )
    l0_b = tla.make_tensor(
        tla.allocate(128 * 128, tla.Float8E4M3FN, tla.AddressSpace.l0b, 1024),
        tla.make_layout_with_tag((128, 128), tla.Float8E4M3FN, tla.arch.nZ),
    )
    l1_sb = tla.make_tensor(
        tla.allocate(4 * 128, tla.Float8E8M0, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((4, 128), tla.Float8E8M0, tla.arch.nNMxScale),
    )
    tla.copy(l0_b, l1_b, scale=l1_sb)
```

---

[Data Movement](index.md)
