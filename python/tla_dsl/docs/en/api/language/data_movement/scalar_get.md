---
nav_order: 72
---

# Scalar read (tla.Tensor.__getitem__)

[Language Reference](../index.md) | [API Quick Reference](../../quick_reference.md)

[Data Movement](index.md)

API: `tla.Tensor.__getitem__`

**Source:** [`catlass.tla.tensor._Tensor.__getitem__`](../../../../../catlass/tla/tensor.py)

## Prototype

```python
tla.Tensor.__getitem__(crd: Any) -> Any
```

The index is in [Data Movement](index.md). This page covers only **scalar read**.

## Description

Read one element on `gm`, `ub`, `rmem`, or `ssbuf` into a scalar by coordinate (`tensor[i]` / `tensor[i, j]`).

## Parameters

- `crd` (`int | Int32 | Int64 | tuple`): Element coordinate, one index per logical dimension. Required.

## Constraints

- Call it inside a kernel function body decorated with `@tla.kernel`.
- The tensor must be in `gm`, `ub`, `rmem`, or `ssbuf`. A `ub` tensor must be accessed inside `tla.vector()`.
- The layout must be `RowMajor`, `ColumnMajor`, or `VectorLayout`.
- The logical rank of `gm` and `ub` must be 1 or 2, and the number of indices must match the rank. The number of `rmem` indices must match the logical dimensions.
- Access SSBuf through a rank-1 `VectorLayout` in Scalar code inside `tla.cube()` or `tla.vector()`. Keep runtime indices within the view's bounds.
- Sub-byte element types are not supported, except `Bool`.
- `None` and `_` coordinates are rejected. Take a sub-tensor of `gm` or `ub` with `tile_view`. The current `rmem` tensor does not support `tile_view`.

## Example

The GM vector has length 32. The 4 by 8 matrix is row-major with row stride 8, and column-major with row stride 1 and column stride 4. `rmem` is built with `make_rmem_tensor` and does not support `tile_view`. Read the UB vector inside `tla.vector()`. A name ending in `_addr` is an address received by the kernel.

```python
gm_vec = tla.make_tensor(
    tla.make_ptr(tla.Int32, gm_vec_addr, mem_space=tla.AddressSpace.gm),
    tla.make_layout(
        tla.make_shape(32),
        tla.make_stride(1),
        layoutTag=tla.arch.VectorLayout,
    ),
)
gm_mat = tla.make_tensor(
    tla.make_ptr(tla.Int32, gm_mat_addr, mem_space=tla.AddressSpace.gm),
    tla.make_layout(
        tla.make_shape(4, 8),
        tla.make_stride(8, 1),
        layoutTag=tla.arch.RowMajor,
    ),
)
gm_col = tla.make_tensor(
    tla.make_ptr(tla.Int32, gm_col_addr, mem_space=tla.AddressSpace.gm),
    tla.make_layout(
        tla.make_shape(4, 8),
        tla.make_stride(1, 4),
        layoutTag=tla.arch.ColumnMajor,
    ),
)

# Read GM 1D vector at 0
a = gm_vec[0]
# Read GM row-major at 1, 2
b = gm_mat[1, 2]
# Read GM column-major at 1, 2
c = gm_col[1, 2]

# Read rmem at 1, 2
rmem_mat = tla.make_rmem_tensor((4, 8), tla.Int32)
d = rmem_mat[1, 2]

with tla.vector():
    # Read UB 1D vector at 0
    ub_vec = tla.make_tensor(
        tla.allocate(32, tla.Int32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(32),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    e = ub_vec[0]
```

---

[Data Movement](index.md)
