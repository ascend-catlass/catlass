---
nav_order: 41
---

# UB到UB数据搬运（tla.copy）

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

[数据搬运](index.md)

API：`tla.copy`

## 函数原型

```python
tla.copy(dst: Tensor, src: Tensor, params: CopyParams | None = None, *, scale: Tensor | None = None, cache_policy: CachePolicy | None = None) -> None
```

公共说明和约束见 [tla.copy](index.md#tla-copy)。本页只写 **UB->UB** 相关说明。

## 功能说明

在 UB 内部再拷一份 tile。源和目的都是 `RowMajor` 时只是搬数据；目的改成 `ColumnMajor` 时同时转置。

## 参数

- `dst`（`Tensor`，必填）：UB tile。
- `src`（`Tensor`，必填）：UB tile。
- `params`（省略）：这条通路不带附加选项。
- `scale`（仅关键字）：省略。
- `cache_policy`（仅关键字）：省略。两端都不是 GM。

## 约束

- 按整 32 字节块计数，行向上取整。起点不是 32 字节对齐，或多行 pitch 放不下行取整后的长度时，拒绝。
- 目的 tag 为 `ColumnMajor` 时是转置：tile 必须是整块 `16×C0`；1 字节类型是 `32×32`。

## 支持表

| `src_addr` | `src_layout` | `dst_addr` | `dst_layout` | `dtypes` |
|----------|------------|----------|------------|--------|
|`ub`|`RowMajor`|`ub`|`RowMajor`|`f32`,`f16`,`bf16`,`i32`,`i16`,`i8`,`i1`,`u32`,`u16`,`u8`,`i64`,`u64`,`f64`,`f8e4m3fn`,`f8e5m2`,`f8e8m0`,`f4e2m1`,`f4e1m2`,`hif8`,`i4x2`|
|`ub`|`RowMajor`|`ub`|`ColumnMajor`|`f32`,`f16`,`bf16`,`i32`,`i16`,`i8`,`i1`,`u32`,`u16`,`u8`,`f8e4m3fn`,`f8e5m2`,`f8e8m0`,`hif8`,`i4x2`|

## 调用示例

原样再拷一份时两端都是 4×16 的 Float32，行距 16。转置目的是 `ColumnMajor`。Float16 的一整块是 16×16，1 字节类型的一整块是 32×32。

```python
with tla.vector():
    # Float32，两端都是行主序
    src_f32 = tla.make_tensor(
        tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(4, 16),
            tla.make_stride(16, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    dst_f32 = tla.make_tensor(
        tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(4, 16),
            tla.make_stride(16, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.copy(dst_f32, src_f32)

    # Float16，行主序 -> 列主序
    src_f16 = tla.make_tensor(
        tla.allocate(256, tla.Float16, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(16, 16),
            tla.make_stride(16, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    dst_f16 = tla.make_tensor(
        tla.allocate(256, tla.Float16, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(16, 16),
            tla.make_stride(1, 16),
            layoutTag=tla.arch.ColumnMajor,
        ),
    )
    tla.copy(dst_f16, src_f16)

    # Int8，行主序 -> 列主序
    src_i8 = tla.make_tensor(
        tla.allocate(1024, tla.Int8, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(32, 32),
            tla.make_stride(32, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    dst_i8 = tla.make_tensor(
        tla.allocate(1024, tla.Int8, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(32, 32),
            tla.make_stride(1, 32),
            layoutTag=tla.arch.ColumnMajor,
        ),
    )
    tla.copy(dst_i8, src_i8)
```

---

[数据搬运](index.md)
