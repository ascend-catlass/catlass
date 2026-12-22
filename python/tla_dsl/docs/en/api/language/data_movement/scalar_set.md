---
nav_order: 73
---

# Scalar write (tla.Tensor.__setitem__)

[Language Reference](../index.md) | [API Quick Reference](../../quick_reference.md)

[Data Movement](index.md)

API: `tla.Tensor.__setitem__`

**Source:** [`catlass.tla.tensor._Tensor.__setitem__`](../../../../../catlass/tla/tensor.py)

## Prototype

```python
tla.Tensor.__setitem__(crd: Any, data: Any) -> None
```

The index is in [Data Movement](index.md). This page covers only **scalar write**.

## Description

Write one scalar into one element on `gm`, `ub`, `rmem`, or `ssbuf` (`tensor[i] = value`).

## Parameters

- `crd` (`int | Int32 | Int64 | tuple`): Element coordinate, one index per logical dimension. Required.
- `data` (`Numeric | int | float | mlir.ir.Value`): Value to write. A Python literal is converted to the tensor element type. Required.

## Constraints

- Call it inside a kernel function body decorated with `@tla.kernel`.
- The tensor must be in `gm`, `ub`, `rmem`, or `ssbuf`. A `ub` tensor must be accessed inside `tla.vector()`.
- The layout must be `RowMajor`, `ColumnMajor`, or `VectorLayout`.
- The logical rank of `gm` and `ub` must be 1 or 2, and the number of indices must match the rank. The number of `rmem` indices must match the logical dimensions.
- Access SSBuf through a rank-1 `VectorLayout` in Scalar code inside `tla.cube()` or `tla.vector()`. Keep runtime indices within the view's bounds.
- For GM scalar stores, callers must keep signed index arithmetic within the range of its integer type. Behavior on overflow is unspecified. For a wider range, convert the operands to `tla.Int64` before the arithmetic.
- Sub-byte element types are not supported, except `Bool`.
- A `Numeric` type must match the tensor element type exactly, with no implicit promotion. Convert with `.to(...)` first.

## Example

A Python literal is written into Int32. A value that is already a `Numeric` is converted with `.to(...)` to the destination element type. The column-major matrix is 4 by 8, with row stride 1 and column stride 4. Write the UB tensor inside `tla.vector()`. A name ending in `_addr` is an address received by the kernel.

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

# Write GM 1D vector at 0
gm_vec[0] = 1
# Convert to the destination type and write GM row-major at (1, 2)
gm_mat[1, 2] = gm_vec[0].to(gm_mat.ptr.dtype)

# Convert to the destination type and write GM column-major at (1, 2)
gm_col = tla.make_tensor(
    tla.make_ptr(tla.Int32, gm_col_addr, mem_space=tla.AddressSpace.gm),
    tla.make_layout(
        tla.make_shape(4, 8),
        tla.make_stride(1, 4),
        layoutTag=tla.arch.ColumnMajor,
    ),
)
gm_col[1, 2] = gm_vec[0].to(gm_col.ptr.dtype)

# Convert to the destination type and write rmem at (1, 2)
rmem_mat = tla.make_rmem_tensor((4, 8), tla.Int32)
rmem_mat[1, 2] = gm_mat[1, 2].to(tla.Int32)

with tla.vector():
    # Convert to the destination type and write UB 1D vector at (0)
    ub_vec = tla.make_tensor(
        tla.allocate(32, tla.Int32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(32),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    ub_vec[0] = gm_vec[0].to(ub_vec.ptr.dtype)
```

---

[Data Movement](index.md)
