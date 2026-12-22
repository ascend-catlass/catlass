---
nav_order: 64
---

# 掩码寄存器数据写回UB（tla.Tensor.store）

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

[数据搬运](index.md)

API：`tla.Tensor.store`

## 函数原型

```python
tla.Tensor.store(value: VectorSSA | MaskSSA | tuple[VectorSSA, VectorSSA], params: StoreParams | None = None, *, mask: MaskSSA | None = None) -> _Tensor | None
```

公共说明和约束见 [tla.Tensor.store](index.md#tla-tensor-store)。本页只写 **写回掩码寄存器** 相关说明。

## 功能说明

把 mask 寄存器写回 UB 上对齐的位图。`value` 是 `MaskSSA`，不是向量。

## 参数

- `value`（`MaskSSA`，必填）：要写回的 mask。
- `params`（位置参数，必填）：`tla.params.MaskStoreParams`。字段见下表「tla.params.MaskStoreParams」。
- `mask`（仅关键字）：不填写。要写回的是 `value` 这个 `MaskSSA`。

### 字段

表：`tla.params.MaskStoreParams`

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `store_dist` | `tla.params.MaskStoreDist` | `DIST_NORM` | 仅支持 `DIST_NORM`、`DIST_PACK`。`DIST_NORM` 连续写出 32 字节。`DIST_PACK` 只保留偶数位置的位，写出 16 字节。 |
| `post_mode` | `tla.params.PostMode` | `POST_MODE_NORMAL` | `POST_MODE_NORMAL` 或 `POST_MODE_UPDATE`。 |
| `post_update_stride` | `Any` | `0` | 仅当 `post_mode` 为 `POST_MODE_UPDATE` 时有效。单位字节，须非负。`0` 写完仍返回同一地址的 tile。非零步长只有在 `POST_MODE_UPDATE` 下才能传。 |

## 约束

- 不要再传关键字 `mask=`。要写回的就是 `value` 这个 `MaskSSA`。
- `tla.params.MaskStoreDist.DIST_PACK` 只保留偶数位置的位，写出 16 字节。
- `POST_MODE_UPDATE` 返回下一窗口 tile。步长单位是字节。默认 `0` 不推进地址。窗口须已是原点窗（`coord=0`）。在 `tla.vec.func` 内用 `tla.range` 把返回的 tile 赋回去。步长为负会被拒绝。

## 调用示例

位图窗口是长度 32 的 UInt8，坐标 0。`MaskLoadParams` 读出 `MaskSSA`，再按 `DIST_NORM` 写出 32 字节，或按 `DIST_PACK` 写出 16 字节。UPDATE 的步长 32 是字节。

```python
with tla.vector():
    ub_u8 = tla.make_tensor(
        tla.allocate(32, tla.UInt8, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(32),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    with tla.vec.func(mode="simd"):
        ub_u8_w = tla.tile_view(ub_u8, tla.make_shape(32), tla.make_coord(0))

        # 按 DIST_NORM 载入位图
        preg = ub_u8_w.load(tla.params.MaskLoadParams())
        # 位图按 DIST_NORM 写出 32 字节
        ub_u8_w.store(preg, tla.params.MaskStoreParams())
        # 位图打包成 16 字节
        ub_u8_w.store(preg, tla.params.MaskStoreParams(store_dist=tla.params.MaskStoreDist.DIST_PACK))

        # 写出位图后推进窗口
        nxt = ub_u8_w.store(
            preg,
            tla.params.MaskStoreParams(
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
                post_update_stride=32,
            ),
        )
```

---

[数据搬运](index.md)
