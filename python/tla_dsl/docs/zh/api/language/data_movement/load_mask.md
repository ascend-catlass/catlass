---
nav_order: 54
---

# UB掩码位数据载入（tla.Tensor.load）

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

[数据搬运](index.md)

API：`tla.Tensor.load`

## 函数原型

```python
tla.Tensor.load(params: LoadParams | None = None, *, mask: MaskSSA | None = None) -> MaskSSA | VectorSSA | tuple[VectorSSA, VectorSSA] | tuple[MaskSSA | VectorSSA | tuple[VectorSSA, VectorSSA], _Tensor]
```

公共说明和约束见 [tla.Tensor.load](index.md#tla-tensor-load)。本页只写 **载入掩码位** 相关说明。

## 功能说明

把 UB 里的位图读进 mask 寄存器，不是读进向量寄存器。

## 参数

- `params`（位置参数，必填）：`tla.params.MaskLoadParams`。字段见下表「tla.params.MaskLoadParams」。
- `mask`（仅关键字）：不填写。要载入的掩码由 `params` 指定。

### 字段

表：`tla.params.MaskLoadParams`

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `load_dist` | `tla.params.MaskLoadDist` | `DIST_NORM` | 取值见下表「MaskLoadDist」。 |
| `post_mode` | `tla.params.PostMode` | `POST_MODE_NORMAL` | `POST_MODE_NORMAL` 或 `POST_MODE_UPDATE`。 |
| `post_update_stride` | `Any` | `0` | 仅当 `post_mode` 为 `POST_MODE_UPDATE` 时有效。单位为字节，须非负。`0` 载入后返回同一地址的 tile。非零步长只有在 `POST_MODE_UPDATE` 下才能传。 |

表：MaskLoadDist

| 取值 | 含义 |
| --- | --- |
| `DIST_NORM` | bit-packed 掩码载入 |
| `DIST_US` | bit 上采样 |
| `DIST_DS` | bit 下采样 |

## 约束

- `DIST_NORM` 要求 UB 元素类型是 b8/b16/b32/b64 标量。默认 `tla.params.MaskLoadParams()` 的 mask 宽度按物理 VL：`256 / sizeof(T)`，例如 `UInt8` -> `mask<256>`、`UInt16` -> `mask<128>`，与更小的 `origin_shape` 无关。
- `DIST_US` / `DIST_DS`：元素类型可以是任意 b8/b16/b32/b64 标量，只用于算 UB 地址；掩码位的排布与元素宽度无关。静态 tile 形状乘积属于 `{32,64,128,256}` 时，`!tla.mask<N>` 的 `N` 取该乘积，否则 `N=256`。
- 字节偏移对齐（地址 `base + offset×sizeof(T)`）：`DIST_NORM` -> `VL/8`；`DIST_US` -> `VL/16`；`DIST_DS` -> `min(32, VL/4)`。VL=256 时是 32B / 16B / 32B。
- `POST_MODE_UPDATE` 返回 `(mask, next_tile)`。窗口须已是原点窗（`coord=0`），布局连续。步长为负会被拒绝。在 `tla.vec.func` 内用 `tla.range` 把 `next_tile` 赋回去。默认步长 `0` 不推进地址。

## 调用示例

位图放在长度 256 的 UInt8 窗口里，坐标 0，起点按 32 字节对齐。`DIST_NORM`、`DIST_US` 与 `DIST_DS` 都从这块 UB 读，载入结果按 `DIST_NORM` 写回同一窗口。UPDATE 的步长 32 是字节。

```python
with tla.vector():
    ub_u8 = tla.make_tensor(
        tla.allocate(256, tla.UInt8, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(256),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    with tla.vec.func(mode="simd"):
        ub_u8_w = tla.tile_view(ub_u8, tla.make_shape(256), tla.make_coord(0))

        # 按 DIST_NORM 载入位图
        preg = ub_u8_w.load(tla.params.MaskLoadParams())
        ub_u8_w.store(preg, tla.params.MaskStoreParams())
        # 位图上采样
        preg = ub_u8_w.load(tla.params.MaskLoadParams(load_dist=tla.params.MaskLoadDist.DIST_US))
        ub_u8_w.store(preg, tla.params.MaskStoreParams())
        # 位图下采样
        preg = ub_u8_w.load(tla.params.MaskLoadParams(load_dist=tla.params.MaskLoadDist.DIST_DS))
        ub_u8_w.store(preg, tla.params.MaskStoreParams())

        # 按 DIST_NORM 载入位图，然后推进窗口
        preg, nxt = ub_u8_w.load(
            tla.params.MaskLoadParams(
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
                post_update_stride=32,
            )
        )
        ub_u8_w.store(preg, tla.params.MaskStoreParams())
```

---

[数据搬运](index.md)
