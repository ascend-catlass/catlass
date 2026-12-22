---
nav_order: 72
---

# 标量读取（tla.Tensor.__getitem__）

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

[数据搬运](index.md)

API：`tla.Tensor.__getitem__`

**源码：** [`catlass.tla.tensor._Tensor.__getitem__`](../../../../../catlass/tla/tensor.py)

## 函数原型

```python
tla.Tensor.__getitem__(crd: Any) -> Any
```

公共索引见 [数据搬运](index.md)。本页只写 **标量读** 相关说明。

## 功能说明

按坐标把 `gm`、`ub`、`rmem` 或 `ssbuf` 上的一个元素读成标量（`tensor[i]` / `tensor[i, j]`）。

## 参数

- `crd`（`int | Int32 | Int64 | tuple`）：元素坐标；每个逻辑维一个下标。必填。

## 约束

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- tensor 须位于 `gm`、`ub`、`rmem` 或 `ssbuf`。`ub` tensor 须在 `tla.vector()` 内访问。
- 布局须为 `RowMajor`、`ColumnMajor` 或 `VectorLayout`。
- `gm` 与 `ub` 的逻辑秩须为 1 或 2，且下标个数与秩一致。`rmem` 的下标个数与逻辑维一致。
- 在 `tla.cube()` 或 `tla.vector()` 的 Scalar 代码中通过一维 `VectorLayout` 访问 SSBuf。调用方须保证运行时下标处于视图范围内。
- 除 `Bool` 外不支持亚字节元素类型。
- 拒绝 `None` / `_` 坐标。取 `gm` 或 `ub` 的子 tensor 用 `tile_view`。当前 `rmem` tensor 不支持 `tile_view`。

## 调用示例

GM 上一维向量长度 32。二维矩阵是 4×8：行主序行距 8，列主序行步长 1、列步长 4。`rmem` 用 `make_rmem_tensor`，不支持 `tile_view`。UB 向量放在 `tla.vector()` 里读。带 `_addr` 的名字是 kernel 收到的地址。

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

# 读 GM 一维向量的下标 0
a = gm_vec[0]
# 读 GM 行主序的下标 1, 2
b = gm_mat[1, 2]
# 读 GM 列主序的下标 1, 2
c = gm_col[1, 2]

# 读 rmem 的下标 1, 2
rmem_mat = tla.make_rmem_tensor((4, 8), tla.Int32)
d = rmem_mat[1, 2]

with tla.vector():
    # 读 UB 一维向量的下标 0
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

[数据搬运](index.md)
