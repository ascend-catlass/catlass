---
nav_order: 32
---

# GM to L1 MX scale data movement (tla.copy)

[Language Reference](../index.md) | [API Quick Reference](../../quick_reference.md)

[Data Movement](index.md)

API: `tla.copy`

## Prototype

```python
tla.copy(dst: Tensor, src: Tensor, params: CopyParams | None = None, *, scale: Tensor | None = None, cache_policy: CachePolicy | None = None) -> None
```

Shared description and constraints are in [tla.copy](index.md#tla-copy). This page covers only **GM to L1 (MX scale)**.

## Description

Copy an MX shared-exponent block from GM into L1. The only element type is `f8e8m0`: every 32 K elements share one exponent. The A-side destination layout is `zZMxScale`, and the B-side layout is `nNMxScale`. The matrix body still uses [GM to L1](gm_to_l1.md). Write the two `tla.copy` calls separately. Then use [L1 to L0 (with scale)](l1_to_l0_mx.md) to move the exponent and the matrix block into L0 together.

## Parameters

- `dst` (`Tensor`, required): Scale tile on L1 (`zZMxScale` or `nNMxScale`).
- `src` (`Tensor`, required): The same scale block on GM. Pair `RowMajorMxScaleA` or `ColMajorMxScaleA` with `zZMxScale`. Pair `RowMajorMxScaleB` or `ColMajorMxScaleB` with `nNMxScale`.
- `params` (omitted): This route has no extra options.
- `scale` (keyword only): Omit it. The exponent is the tensor being copied. Do not also pass it as the keyword `scale=`.
- `cache_policy` (keyword only, omitted by default): Optional. It applies to the GM source. The value is `tla.params.CachePolicy.NORMAL` or `tla.params.CachePolicy.DISABLE`.

## Constraints

- A view of logical rank 3, `(B, M, N)`, takes the batched copy. The batch count comes from `origin_shape[0]`. The source and destination matrix pitches each come from the leading-dimension stride of that layout, in elements. The logical extents on both ends must match, including runtime values. When the batch count or a matrix extent is zero, no DMA is issued.
- A batched copy omits `params` and does not pass the keyword `scale`. The batch count is 0 to 65535. The destination batch stride is positive, 32-byte aligned, and no more than 65535 blocks of 32 bytes. The source matrix pitch of `f8e8m0` must keep exponent pairs. Runtime geometry must meet the same constraints. The caller provides enough underlying storage and keeps the destination matrices from overlapping.

## Support table

| `src_addr` | `src_layout` | `dst_addr` | `dst_layout` | `dtypes` |
|----------|------------|----------|------------|--------|
|`gm`|`RowMajorMxScaleA`|`l1`|`zZMxScale`|`f8e8m0`|
|`gm`|`ColMajorMxScaleA`|`l1`|`zZMxScale`|`f8e8m0`|
|`gm`|`RowMajorMxScaleB`|`l1`|`nNMxScale`|`f8e8m0`|
|`gm`|`ColMajorMxScaleB`|`l1`|`nNMxScale`|`f8e8m0`|

## Example

A's logical shape is `(128, 4)`: one exponent per 32 K elements, and the group count 4 is even. Row-major GM uses `RowMajorMxScaleA`, column-major GM uses `ColMajorMxScaleA`, and both destinations are `zZMxScale`. Do not pass `scale=`. A name ending in `_addr` is the GM address received by the kernel.

```python
with tla.cube():
    # Float8E8M0, row-major scale A to zZMxScale
    gm_sa = tla.make_tensor(
        tla.make_ptr(tla.Float8E8M0, gm_sa_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape((1, 128), (2, 2)),
            tla.make_stride((1, 4), (1, 2)),
            origin_shape=tla.make_shape(128, 4),
            layoutTag=tla.arch.RowMajorMxScaleA,
        ),
    )
    l1_sa = tla.make_tensor(
        tla.allocate(128 * 4, tla.Float8E8M0, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((128, 4), tla.Float8E8M0, tla.arch.zZMxScale),
    )
    tla.copy(l1_sa, gm_sa)
    # Bypass L2
    tla.copy(l1_sa, gm_sa, cache_policy=tla.params.CachePolicy.DISABLE)
    # Use L2
    tla.copy(l1_sa, gm_sa, cache_policy=tla.params.CachePolicy.NORMAL)

    # Float8E8M0, column-major scale A to zZMxScale
    gm_sa_col = tla.make_tensor(
        tla.make_ptr(tla.Float8E8M0, gm_sa_col_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape((1, 128), (2, 2)),
            tla.make_stride((1, 2), (1, 256)),
            origin_shape=tla.make_shape(128, 4),
            layoutTag=tla.arch.ColMajorMxScaleA,
        ),
    )
    tla.copy(l1_sa, gm_sa_col)
```

B's logical shape is `(4, 128)`. Row-major GM uses `RowMajorMxScaleB`, column-major GM uses `ColMajorMxScaleB`, and both destinations are `nNMxScale`.

```python
with tla.cube():
    # Float8E8M0, row-major scale B to nNMxScale
    gm_sb = tla.make_tensor(
        tla.make_ptr(tla.Float8E8M0, gm_sb_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape((2, 2), (1, 128)),
            tla.make_stride((1, 256), (1, 2)),
            origin_shape=tla.make_shape(4, 128),
            layoutTag=tla.arch.RowMajorMxScaleB,
        ),
    )
    l1_sb = tla.make_tensor(
        tla.allocate(4 * 128, tla.Float8E8M0, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((4, 128), tla.Float8E8M0, tla.arch.nNMxScale),
    )
    tla.copy(l1_sb, gm_sb)

    # Float8E8M0, column-major scale B to nNMxScale
    gm_sb_col = tla.make_tensor(
        tla.make_ptr(tla.Float8E8M0, gm_sb_col_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape((2, 2), (1, 128)),
            tla.make_stride((1, 2), (1, 4)),
            origin_shape=tla.make_shape(4, 128),
            layoutTag=tla.arch.ColMajorMxScaleB,
        ),
    )
    tla.copy(l1_sb, gm_sb_col)
```

Both ends of a batch have a three-dimensional logical shape. The A side is `(2, 128, 4)`, and the B side is `(2, 4, 128)`. The source uses the matching `RowMajorMxScale*` or `ColMajorMxScale*` tag, and the destination remains `zZMxScale` or `nNMxScale`. Omit `params` and `scale`.

```python
with tla.cube():
    # Batched: Float8E8M0, row-major scale A to zZMxScale
    gm_batch_sa = tla.make_tensor(
        tla.make_ptr(tla.Float8E8M0, gm_batch_sa_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(2, (1, 128), (2, 2)),
            tla.make_stride(512, (1, 4), (1, 2)),
            origin_shape=tla.make_shape(2, 128, 4),
            layoutTag=tla.arch.RowMajorMxScaleA,
        ),
    )
    l1_batch_sa = tla.make_tensor(
        tla.allocate(2 * 128 * 4, tla.Float8E8M0, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((2, 128, 4), tla.Float8E8M0, tla.arch.zZMxScale),
    )
    tla.copy(l1_batch_sa, gm_batch_sa)

    # Batched: Float8E8M0, column-major scale B to nNMxScale
    gm_batch_sb = tla.make_tensor(
        tla.make_ptr(tla.Float8E8M0, gm_batch_sb_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(2, (2, 2), (1, 128)),
            tla.make_stride(512, (1, 2), (1, 4)),
            origin_shape=tla.make_shape(2, 4, 128),
            layoutTag=tla.arch.ColMajorMxScaleB,
        ),
    )
    l1_batch_sb = tla.make_tensor(
        tla.allocate(2 * 4 * 128, tla.Float8E8M0, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((2, 4, 128), tla.Float8E8M0, tla.arch.nNMxScale),
    )
    tla.copy(l1_batch_sb, gm_batch_sb)
```

---

[Data Movement](index.md)
