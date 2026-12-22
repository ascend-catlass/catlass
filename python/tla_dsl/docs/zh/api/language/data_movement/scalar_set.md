---
nav_order: 73
---

# 标量写入（tla.Tensor.__setitem__）

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

[数据搬运](index.md)

API：`tla.Tensor.__setitem__`

**源码：** [`catlass.tla.tensor._Tensor.__setitem__`](../../../../../catlass/tla/tensor.py)

## 函数原型

```python
tla.Tensor.__setitem__(crd: Any, data: Any) -> None
```

公共索引见 [数据搬运](index.md)。本页只写 **标量写** 相关说明。

## 功能说明

把一个标量写入 `gm`、`ub`、`rmem` 或 `ssbuf` 上的一个元素（`tensor[i] = value`）。

## 参数

- `crd`（`int | Int32 | Int64 | tuple`）：元素坐标；每个逻辑维一个下标。必填。
- `data`（`Numeric | int | float | mlir.ir.Value`）：写入值；Python 字面量会转到 tensor 元素类型。必填。

## 约束

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- tensor 须位于 `gm`、`ub`、`rmem` 或 `ssbuf`。`ub` tensor 须在 `tla.vector()` 内访问。
- 布局须为 `RowMajor`、`ColumnMajor` 或 `VectorLayout`。
- `gm` 与 `ub` 的逻辑秩须为 1 或 2，且下标个数与秩一致。`rmem` 的下标个数与逻辑维一致。
- 在 `tla.cube()` 或 `tla.vector()` 的 Scalar 代码中通过一维 `VectorLayout` 访问 SSBuf。调用方须保证运行时下标处于视图范围内。
- 对于 GM 标量写回，调用方须保证有符号下标运算的结果在其整数类型的可表示范围内。溢出时的行为未规定。需要更大范围时，在运算前将操作数转换为 `tla.Int64`。
- 除 `Bool` 外不支持亚字节元素类型。
- `Numeric` 类型须与 tensor 元素类型完全一致，无隐式提升；先用 `.to(...)` 转换。

## 调用示例

Python 字面量写入 Int32。已经是 `Numeric` 的值先 `.to(...)` 成目的元素类型。列主序是 4×8，行步长 1、列步长 4。UB 写入放在 `tla.vector()` 里。带 `_addr` 的名字是 kernel 收到的地址。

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

# 写入 GM 一维向量的下标 0
gm_vec[0] = 1
# 转成目的类型，写入 GM 行主序的 (1, 2)
gm_mat[1, 2] = gm_vec[0].to(gm_mat.ptr.dtype)

# 转成目的类型，写入 GM 列主序的 (1, 2)
gm_col = tla.make_tensor(
    tla.make_ptr(tla.Int32, gm_col_addr, mem_space=tla.AddressSpace.gm),
    tla.make_layout(
        tla.make_shape(4, 8),
        tla.make_stride(1, 4),
        layoutTag=tla.arch.ColumnMajor,
    ),
)
gm_col[1, 2] = gm_vec[0].to(gm_col.ptr.dtype)

# 转成目的类型，写入 rmem 的 (1, 2)
rmem_mat = tla.make_rmem_tensor((4, 8), tla.Int32)
rmem_mat[1, 2] = gm_mat[1, 2].to(tla.Int32)

with tla.vector():
    # 转成目的类型，写入 UB 一维向量的 (0)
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

[数据搬运](index.md)
