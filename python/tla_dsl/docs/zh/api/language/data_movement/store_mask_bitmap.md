---
nav_order: 65
---

# 掩码压成位图数据写回（tla.Tensor.store）

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

[数据搬运](index.md)

API：`tla.Tensor.store`

## 函数原型

```python
tla.Tensor.store(value: VectorSSA | MaskSSA | tuple[VectorSSA, VectorSSA], params: StoreParams | None = None, *, mask: MaskSSA | None = None) -> _Tensor | None
```

公共说明和约束见 [tla.Tensor.store](index.md#tla-tensor-store)。本页只写 **掩码压成位图** 相关说明。

## 功能说明

把 mask 里每个 lane 收成 1 位，打包进 `dst` 指向的一维连续 UB（`coord=0`）。

## 参数

- `value`（`MaskSSA`，必填）：要压成位图的 mask。
- `params`（位置参数，必填）：`tla.params.UnalignMaskStoreParams`。无字段。
- `mask`（仅关键字）：不填写。要写的内容已经在 `value` 里。

## 约束

- b16 mask 有 128 个 lane，写出 16 字节，`dst` 起始地址按 16 字节对齐。下一次从字节 16 接着写。
- b32 mask 有 64 个 lane，写出 8 字节，`dst` 起始地址按 8 字节对齐。下一次从字节 8 接着写。
- 返回的 tile 从原 `dst` 起点向后跳过刚写的字节数，可直接再写一次。指针类型沿用 `dst`（含对齐声明）。后面再用这个 tile 时，调用方保证地址仍满足那次操作的对齐。

## 调用示例

8 个 lane 收成 1 个字节。这张图只说明个数，不表示字节里哪一位对应哪个 lane。

```text
8 个 lane    0  1  1  0  1  0  0  1
             └──────── 1 个字节 ────────┘
```

```text
字节   0 ................ 15 | 16 ...............
b16    [ 这次写出的 16 字节 ]   next_dst
```

```text
字节   0 ....... 7 | 8 ...............
b32    [ 8 字节 ]   next_dst
```

b16 mask 有 128 个 lane，写出 16 字节，目的用 8 个 Float16 接住，起点按 16 字节对齐。b32 mask 有 64 个 lane，写出 8 字节，目的用 8 个 Float32 接住，起点按 8 字节对齐。掩码用 `tla.mask.ALL` 按元素宽度构造。

```python
with tla.vector():
    ub_f16 = tla.make_tensor(
        tla.allocate(8, tla.Float16, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(8),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    ub_f32 = tla.make_tensor(
        tla.allocate(8, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(8),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    with tla.vec.func(mode="simd"):
        # b16 掩码压成 16 字节
        ub_f16_w = tla.tile_view(ub_f16, tla.make_shape(8), tla.make_coord(0))
        preg = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float16)
        ub_f16_w.store(preg, tla.params.UnalignMaskStoreParams())

        # b32 掩码压成 8 字节
        ub_f32_w = tla.tile_view(ub_f32, tla.make_shape(8), tla.make_coord(0))
        preg = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        ub_f32_w.store(preg, tla.params.UnalignMaskStoreParams())
```

---

[数据搬运](index.md)
