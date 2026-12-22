---
nav_order: 63
---

# 按DataBlock数据写回UB（tla.Tensor.store）

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

[数据搬运](index.md)

API：`tla.Tensor.store`

## 函数原型

```python
tla.Tensor.store(value: VectorSSA | MaskSSA | tuple[VectorSSA, VectorSSA], params: StoreParams | None = None, *, mask: MaskSSA | None = None) -> _Tensor | None
```

公共说明和约束见 [tla.Tensor.store](index.md#tla-tensor-store)。本页只写 **按 DataBlock 写回** 相关说明。

## 功能说明

按 32 字节 DataBlock 的间隔把向量写回 UB，而不是连续写。

## 参数

- `value`（`VectorSSA`，必填）：要按块写回的向量。
- `params`（位置参数，必填）：`tla.params.BlockStoreParams`。字段见下表「tla.params.BlockStoreParams」。
- `mask`（仅关键字）：见「约束」。本页示例不传。

### 字段

表：`tla.params.BlockStoreParams`

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `block_stride` | `int` | `0` | 块头间隔，单位 32 字节 DataBlock。 |
| `post_mode` | `tla.params.PostMode` | `POST_MODE_NORMAL` | `POST_MODE_NORMAL` 或 `POST_MODE_UPDATE`。 |
| `repeat_stride` | `Any` | `0` | 仅当 `post_mode` 为 `POST_MODE_UPDATE` 时作为推进步长，单位 32 字节块。静态值须在 `[1, 65535]`。`POST_MODE_NORMAL` 下非零会被拒绝：这种写回没有预偏移。 |

## 约束

- 对齐写回列出的、拒绝 `mask=` 的 params 类里没有 `tla.params.BlockStoreParams`。本页示例不传 `mask`，也不要靠它做按元素屏蔽。
- `POST_MODE_NORMAL` 忽略不了非零 `repeat_stride`，会报错。`POST_MODE_UPDATE` 返回下一窗口 tile，静态 `repeat_stride` 须在 `[1, 65535]`。`block_stride` 仍是 `[0, 65535]`。窗口须已是原点窗（`coord=0`）。在 `tla.vec.func` 内用 `tla.range` 把返回的 tile 赋回去。

## 调用示例

UInt8 窗口长度 256，坐标 0。向量来自同窗口、`block_stride=1` 的载入。`POST_MODE_NORMAL` 的 `block_stride` 可以是 0 或 1，不传非零 `repeat_stride`。UPDATE 的 `repeat_stride=8`。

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

        # 连续取块
        value = ub_u8_w.load(tla.params.BlockLoadParams(block_stride=1))
        # 把首块复制写出
        ub_u8_w.store(value, tla.params.BlockStoreParams(block_stride=0))
        # 按连续块写出
        ub_u8_w.store(value, tla.params.BlockStoreParams(block_stride=1))

        # 写出后按 repeat_stride 推进
        nxt = ub_u8_w.store(
            value,
            tla.params.BlockStoreParams(
                block_stride=1,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
                repeat_stride=8,
            ),
        )
```

---

[数据搬运](index.md)
