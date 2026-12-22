---
nav_order: 33
---

# L1 to L0A and L1 to L0B data movement (tla.copy)

[Language Reference](../index.md) | [API Quick Reference](../../quick_reference.md)

[Data Movement](index.md)

API: `tla.copy`

## Prototype

```python
tla.copy(dst: Tensor, src: Tensor, params: CopyParams | None = None, *, scale: Tensor | None = None, cache_policy: CachePolicy | None = None) -> None
```

Shared description and constraints are in [tla.copy](index.md#tla-copy). This page covers only **L1 to L0**.

## Description

Move a matrix block that is already on L1 into the Cube L0A or L0B, without a shared exponent. Then consume the L0 pair with `tla.mmad`. If this matmul is MX (`mmad_mx`), do not use this route. Use [with scale](l1_to_l0_mx.md).

## Parameters

- `dst` (`Tensor`, required): `l0a` or `l0b`.
- `src` (`Tensor`, required): L1 tile. Layouts are in the support table on this page.
- `params` (omitted): This route has no extra options.
- `scale` (keyword only): Omit it. A load that carries a shared exponent is written in [L1 to L0 (MX scale)](l1_to_l0_mx.md).
- `cache_policy` (keyword only): Omit it. Neither end is GM.

## Constraints

- The call form is `tla.copy(dst, src)`. Omit `params`, `scale`, and `cache_policy`.

## Support table

| `src_addr` | `src_layout` | `dst_addr` | `dst_layout` | `dtypes` |
|----------|------------|----------|------------|--------|
|`l1`|`zN`|`l0a`|`zN`|`f32`,`f16`,`bf16`,`i8`,`u32`,`f8e4m3fn`,`f8e5m2`,`hif8`|
|`l1`|`nZ`|`l0a`|`zN`|`f32`,`f16`,`bf16`,`i8`,`u32`,`f8e4m3fn`,`f8e5m2`,`hif8`|
|`l1`|`VectorLayout`|`l0a`|`VectorLayout`|`f32`,`f16`,`bf16`,`i8`,`f8e4m3fn`,`f8e5m2`,`hif8`|
|`l1`|`zN`|`l0b`|`nZ`|`f32`,`f16`,`bf16`,`i8`,`u32`,`f8e4m3fn`,`f8e5m2`,`hif8`|
|`l1`|`nZ`|`l0b`|`nZ`|`f32`,`f16`,`bf16`,`i8`,`u32`,`f8e4m3fn`,`f8e5m2`,`hif8`|

## Example

The L0A destination is `zN`. The source may be a `zN` or `nZ` tile of the same shape, or a `VectorLayout` of length 32. All three optional arguments are omitted.

```python
with tla.cube():
    # Float16, both ends are zN
    l1_zn = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    l0_a = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l0a, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    tla.copy(l0_a, l1_zn)

    # Float16, nZ to zN
    l1_nz = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.nZ),
    )
    l0_a_from_nz = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l0a, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    tla.copy(l0_a_from_nz, l1_nz)

    # Float16, both ends are 1D vectors
    l1_vec = tla.make_tensor(
        tla.allocate(32, tla.Float16, tla.AddressSpace.l1, 32),
        tla.make_layout(
            tla.make_shape(32),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    l0_a_vec = tla.make_tensor(
        tla.allocate(32, tla.Float16, tla.AddressSpace.l0a, 512),
        tla.make_layout(
            tla.make_shape(32),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    tla.copy(l0_a_vec, l1_vec)
```

The L0B destination is `nZ`. The source is a `zN` or `nZ` tile of the same shape.

```python
with tla.cube():
    # Float16, zN to nZ
    l1_zn = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    l0_b = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l0b, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.nZ),
    )
    tla.copy(l0_b, l1_zn)

    # Float16, both ends are nZ
    l1_nz = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.nZ),
    )
    l0_b_from_nz = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l0b, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.nZ),
    )
    tla.copy(l0_b_from_nz, l1_nz)
```

---

[Data Movement](index.md)
