---
nav_order: 3
---

# Data Movement

[Language Reference](../index.md) | [API Quick Reference](../../quick_reference.md)

Open an API from the contents below, then open its page from the route overview. Prototypes, shared description, and constraints for `tla.copy`, `tla.Tensor.load`, and `tla.Tensor.store` are on this page. A sliding window is not a memory route, and its constraints are on this page as well.

## Contents

- [Route overview](#s1)
  - [`tla.copy`](#s1-1)
  - [`tla.Tensor.load`](#s1-2)
  - [`tla.Tensor.store`](#s1-3)
  - [Other APIs](#s1-4)
- [`tla.copy`](#tla-copy)
  - [Prototype](#s2-1)
  - [Description](#s2-2)
  - [Parameters](#s2-3)
  - [Constraints](#s2-4)
- [`tla.Tensor.load`](#tla-tensor-load)
  - [Prototype](#s3-1)
  - [Description](#s3-2)
  - [Parameters](#s3-3)
  - [Constraints](#s3-4)
  - [Sliding window on load](#load-post-mode)
- [`tla.Tensor.store`](#tla-tensor-store)
  - [Prototype](#s4-1)
  - [Description](#s4-2)
  - [Parameters](#s4-3)
  - [Constraints](#s4-4)
  - [Advancing the window on store](#store-post-mode)

<a id="s1"></a>

## Route overview

<a id="s1-1"></a>

### `tla.copy`

| Route | What it does | Page |
|---|---|---|
| GM to L1 | Copy a matrix block or a one-dimensional vector from GM into L1. Row-major data is arranged as `zN`, and column-major data is arranged as `nZ`. A GM buffer that is already fractal is copied as blocks, without rearrangement. This route does not include MX scale. A one-dimensional `VectorLayout` can pad the left and right of the innermost axis. | [GM to L1](gm_to_l1.md) |
| GM to L1 (MX scale) | Copy only the `f8e8m0` shared exponent into L1 `zZMxScale` or `nNMxScale`. | [GM to L1 (MX scale)](gm_to_l1_mx.md) |
| L1 to L0A / L1 to L0B | Move an L1 matrix block into L0 without a scale, for `tla.mmad`. | [L1 to L0](l1_to_l0.md) |
| L1 to L0A / L1 to L0B (with MX scale) | In the same copy, pass `scale=` to move the matrix block and the `f8e8m0` exponent into L0 together, for `tla.mmad_mx`. | [L1 to L0 (MX scale)](l1_to_l0_mx.md) |
| L1 to biasbuf | Move bias from L1 into the bias table, either as a contiguous one-dimensional copy or row by row. | [L1 to biasbuf](l1_to_biasbuf.md) |
| L0C to GM | Write to GM through Fixpipe, with optional quantization, ReLU, and atomic writeback. | [L0C to GM](l0c_to_gm.md) |
| L0C to L1 | Write to L1 `zN` through Fixpipe, with optional quantization and ReLU. | [L0C to L1](l0c_to_l1.md) |
| L0C to UB | Write to UB through Fixpipe, with optional quantization, ReLU, and a split along M or N. | [L0C to UB](l0c_to_ub.md) |
| GM to UB | Copy a row-major matrix or one-dimensional data from GM into UB. Optionally pack the rows, or pad the left and right of the innermost axis. | [GM to UB](gm_to_ub.md) |
| UB to GM | Write UB back to GM, with optional packed rows and atomic writeback. | [UB to GM](ub_to_gm.md) |
| UB to UB | Copy a tile again inside UB. Transpose when the destination is `ColumnMajor`. | [UB to UB](ub_to_ub.md) |
| UB to L1 | Move a UB tile into L1. | [UB to L1](ub_to_l1.md) |
| L1 to UB | Move an L1 tile into the UB of a selected vector core. | [L1 to UB](l1_to_ub.md) |

<a id="s1-2"></a>

### `tla.Tensor.load` (UB to registers)

| Load | What it does | `params` | Page |
|---|---|---|---|
| Aligned-address load | Read from a UB address that meets the alignment required by the distribution into a vector register. | Omit it, or pass `tla.params.NormalLoadParams` | [Aligned load](load_aligned.md) |
| Unaligned-address load | The source address does not have to meet the alignment required by an aligned load. | `tla.params.UnalignLoadParams` | [Unaligned load](load_unaligned.md) |
| Gather by DataBlock | Take values at intervals of 32-byte blocks. | `tla.params.BlockLoadParams` | [DataBlock load](load_block.md) |
| Load mask bits | Read a bitmap in UB into a mask register. | `tla.params.MaskLoadParams` | [Mask load](load_mask.md) |

`post_mode` is a field of each of the four params classes in the table above, and it defaults to `POST_MODE_NORMAL`. When it is set to `POST_MODE_UPDATE`, it is written in the same call as that load, and the return value gains one `next_tile`. Stride and rejection rules are on the corresponding page. The origin window and how to assign the result back are in [Sliding window on load](#load-post-mode).

<a id="s1-3"></a>

### `tla.Tensor.store` (registers to UB)

| Store | What it does | `params` | Page |
|---|---|---|---|
| Aligned-address store | Write the vector back to aligned UB according to `store_dist`. | Omit it, or pass `tla.params.NormalStoreParams` | [Aligned store](store_aligned.md) |
| Unaligned-address store | The destination address does not have to meet the alignment required by an aligned store. | `tla.params.UnalignStoreParams` | [Unaligned store](store_unaligned.md) |
| Store by DataBlock | Write at intervals of 32-byte blocks. | `tla.params.BlockStoreParams` | [DataBlock store](store_block.md) |
| Store a mask register | Write a mask register back to an aligned bitmap. | `tla.params.MaskStoreParams` | [Mask store](store_mask.md) |
| Pack a mask into a bitmap | One bit per lane, packed into one-dimensional contiguous UB. | `tla.params.UnalignMaskStoreParams` | [Mask bitmap](store_mask_bitmap.md) |

`post_mode` is a field of the first four store params classes in the table above. It is not another row. Packing a mask into a bitmap has no such field. `POST_MODE_UPDATE_NBYTES` belongs only to the unaligned store. The origin window and how to assign the result back are in [Advancing the window on store](#store-post-mode).

<a id="s1-4"></a>

### Other APIs

| Operation | What it does | Page |
|---|---|---|
| L1 constant fill | Fill the current L1 tile with a compile-time constant. | [L1 constant fill](l1_fill.md) |
| Scalar read | Read one element of `gm`, `ub`, or `rmem` by coordinate. | [Scalar read](scalar_get.md) |
| Scalar write | Write one element of `gm`, `ub`, or `rmem` by coordinate. | [Scalar write](scalar_set.md) |

<a id="tlacopy"></a>

## `tla.copy`

<a id="tla-copy"></a>

**Source:** [`catlass.core_api.copy`](../../../../../catlass/core_api.py)

<a id="s2-1"></a>

### Prototype

```python
tla.copy(dst: Tensor, src: Tensor, params: CopyParams | None = None, *, scale: Tensor | None = None, cache_policy: CachePolicy | None = None) -> None
```

<a id="s2-2"></a>

### Description

Copy the `src` tile to `dst`. How much is copied is determined by `origin_shape` on both sides. Which addresses, layouts, and dtypes are supported, and whether to pass `params` or `scale`, is defined by the specific route.

<a id="s2-3"></a>

### Parameters

- `dst` (`Tensor`, required): Destination tile.
- `src` (`Tensor`, required): Source tile.
- `params` (positional, default `None`): Extra options for this route. Omitting it means copy in the default way for that route. It does not mean that every route may omit `params`. Which class each route uses is in the table "params class for each route" below. Do not pass one route's params class to another route.
- `scale` (keyword only): Pass it only for [L1 to L0 with MX scale](l1_to_l0_mx.md). Omit `scale` on every other route.
- `cache_policy` (keyword only, omitted by default): Pass it only when one end is GM. It gives the GM end of this copy an L2 hint. `CachePolicy.NORMAL` means through L2; `CachePolicy.DISABLE` means bypass L2. The hint does not change whether the copy result is correct. On `GM->*` it applies to the source. On `*->GM` it applies to the destination. There is no GM to GM route. When omitted, the copy uses `NORMAL`. On routes with no GM endpoint, such as L1↔L0, UB to UB, and UB to L1, passing any explicit value, including `NORMAL`, is an error.

Table: params class for each route

| Route | `params` to pass |
|---|---|
| GM to L1 (MX scale), L1 to L0 (both), L1 to biasbuf, UB to UB, and UB to L1 | `None` (omit) |
| GM to L1 | `None`. Only a one-dimensional `VectorLayout` may pass `tla.params.CopyPadParams` |
| L0C to GM / L1 / UB | `tla.params.CopyL0C2DstParams`. Omitting it means no quantization, no ReLU, and no split |
| GM to UB | `None`, or `tla.params.CopyGmToUbParams` (packed rows), or `tla.params.CopyPadParams` (left and right padding on the innermost axis). The last two classes are mutually exclusive |
| UB to GM | `None`, or `tla.params.CopyUbToGmParams` (packed rows or atomic writeback) |
| L1 to UB | `None`, or `tla.params.CopyL12UBParams` (select vector core 0 or 1) |

<a id="s2-4"></a>

### Constraints

- Call it inside a `@tla.kernel` function body.
- Wrap it in `tla.cube()` or `tla.vector()`. Which one to use is shown in each route's example.
- Register-level UB access whose address need not be aligned does not use `tla.copy`. Use `tensor.load` or `tensor.store`.

Quantization enums, atomic-writeback enums, and 32-byte alignment are written on the routes that use them.

<a id="tlatensorload"></a>

## `tla.Tensor.load`

<a id="tla-tensor-load"></a>

**Source:** [`catlass.tla.tensor._Tensor.load`](../../../../../catlass/tla/tensor.py)

<a id="s3-1"></a>

### Prototype

```python
tla.Tensor.load(params: LoadParams | None = None, *, mask: MaskSSA | None = None) -> MaskSSA | VectorSSA | tuple[VectorSSA, VectorSSA] | tuple[MaskSSA | VectorSSA | tuple[VectorSSA, VectorSSA], _Tensor]
```

<a id="s3-2"></a>

### Description

Read the current UB tile into a vector register or a mask register (`tile.load()`). A whole-tile DMA uses `tla.copy`. Do not use `load` for that.

<a id="s3-3"></a>

### Parameters

- `params` (default `None`): Selects the load. It corresponds to the four entries in the list. Omitting it is an aligned contiguous load (`DIST_NORM`). Return value: a vector load returns `VectorSSA`; `DIST_DINTLV_*` returns two vectors; `tla.params.MaskLoadParams` returns `MaskSSA`. When `post_mode=POST_MODE_UPDATE`, the result above is wrapped once more as `(result, next_tile)`. Fields are on the corresponding load page.
- `mask` (keyword only): Use it only for [gather by DataBlock](load_block.md). Do not pass it on other loads. The meaning is in that section.

<a id="s3-4"></a>

### Constraints

- Call it inside `@tla.kernel` and inside `tla.vec.func(mode="simd")`. The source tile is in UB.
- The address actually read must fall inside usable UB.
- A `DIST_NORM` load of `Int64` / `UInt64` in `POST_MODE_NORMAL`, aligned or not, requires a full result. Without `length` the tile has 32 elements for one register; with `length=tla.arch.VLx2` it has 64 elements for two. UPDATE loads without `length` follow the tile's `origin_shape`.

The result width of the default aligned `DIST_NORM`, and of the corresponding unaligned single-register load, follows the tile's `origin_shape`. Other vector distributions still return a full VL when the tile is smaller. This does not apply to `tla.params.MaskLoadParams`. Alignment and dtypes for each distribution are in [Aligned-address load](load_aligned.md).

<a id="load-post-mode"></a>

### Sliding window on load

`POST_MODE_UPDATE` is not a fifth load. It is written in `post_mode` of the four params classes in the load table above, and it is used in the same call as that load's `load_dist` or `block_stride`. The return value adds `next_tile` outside the original result.

The window must already be an origin window (`coord=0`). Use `tile_view` to cut out the required tile. UPDATE does not fold a nonzero coordinate back to the origin. Inside `tla.vec.func`, use `tla.range` to assign `next_tile` back. A `while` loop cannot yet be nested inside `vec.func`. Which distributions can turn UPDATE on, and how the stride is computed, are written on the corresponding load page.

This call reads the origin window. When the stride is taken from `origin_shape`, the next call moves the whole span forward. One cell is one element.

```text
element index   0 .......... W-1 | W .......... 2W-1
this call       [ read into the register ]
next call                        [ next_tile reads this span ]
```

#### Used together with a load

The unaligned load and the unaligned store write `POST_MODE_UPDATE` on that same params object. Assign the returned next window back to the cursor.

```python
with tla.vector():
    ub_src = tla.make_tensor(
        tla.allocate(128, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(128),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    ub_dst = tla.make_tensor(
        tla.allocate(128, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(128),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    with tla.vec.func(mode="simd"):
        src_cursor = tla.tile_view(ub_src, tla.make_shape(64), tla.make_coord(0))
        dst_cursor = tla.tile_view(ub_dst, tla.make_shape(64), tla.make_coord(0))

        for _ in tla.range(2):
            # Unaligned load, then advance the window
            value, src_cursor = src_cursor.load(
                tla.params.UnalignLoadParams(post_mode=tla.params.PostMode.POST_MODE_UPDATE)
            )

            # Unaligned store, then advance the window
            dst_cursor = dst_cursor.store(
                value,
                tla.params.UnalignStoreParams(post_mode=tla.params.PostMode.POST_MODE_UPDATE),
            )
```

<a id="tlatensorstore"></a>

## `tla.Tensor.store`

<a id="tla-tensor-store"></a>

**Source:** [`catlass.tla.tensor._Tensor.store`](../../../../../catlass/tla/tensor.py)

<a id="s4-1"></a>

### Prototype

```python
tla.Tensor.store(value: VectorSSA | MaskSSA | tuple[VectorSSA, VectorSSA], params: StoreParams | None = None, *, mask: MaskSSA | None = None) -> _Tensor | None
```

<a id="s4-2"></a>

### Description

Write a vector register or a mask register back to the current UB tile (`tile.store(...)`). To write a whole tile back to GM, use the UB to GM route of `tla.copy`. Do not use `store` for that.

<a id="s4-3"></a>

### Parameters

- `value` (required): The `VectorSSA` or `MaskSSA` to write back. Only `DIST_INTLV_B8` / `B16` / `B32` takes the pair `(even, odd)`. The two vectors have the same type, and each is a full VL.
- `params` (default `None`): Selects the store. It corresponds one to one with the five rows in the list. Omitting it is an aligned contiguous store.
- `mask` (keyword only, default `None`): It applies only to some `store_dist` values of the aligned store. Which distributions reject it, and how lanes are counted, are in [Aligned-address store](store_aligned.md).

<a id="s4-4"></a>

### Constraints

- Call it inside `@tla.kernel` and inside `tla.vec.func(mode="simd")`. The destination tile is in UB.

<a id="store-post-mode"></a>

### Advancing the window on store

`POST_MODE_UPDATE` is not another kind of store. It is written in `post_mode` of the four params classes for aligned store, unaligned store, DataBlock store, and mask store, and it is used in the same call as that store's `store_dist` or `block_stride`. `store` returns the next-window tile. Packing a mask into a bitmap has no `post_mode`.

Before the call, the window must be an origin window (`coord=0`). Inside `tla.vec.func`, use `tla.range` to assign the returned tile back. The stride and rejection rules for each distribution are on the corresponding store page. Appending by the byte count recorded by `squeeze` belongs only to `POST_MODE_UPDATE_NBYTES` on [Unaligned store](store_unaligned.md).

`DIST_DINTLV_B16` returns two vectors, and `DIST_INTLV_B16` stores that pair. The sliding window is the `post_mode` field on these params. The unaligned load above uses that field to advance the window.

```python
with tla.vector():
    src = tla.make_tensor(
        tla.allocate(256, tla.Float16, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(256),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    dst = tla.make_tensor(
        tla.allocate(256, tla.Float16, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(256),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    with tla.vec.func(mode="simd"):
        window = tla.tile_view(src, tla.make_shape(256), tla.make_coord(0))
        out = tla.tile_view(dst, tla.make_shape(256), tla.make_coord(0))

        # b16 deinterleave into two vectors
        even, odd = window.load(
            tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B16)
        )

        # b16 interleave store
        out.store(
            (even, odd),
            tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_INTLV_B16),
        )
```

---
