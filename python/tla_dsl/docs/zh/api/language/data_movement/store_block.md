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
- `mask`（仅关键字，默认省略）：可选。语义见「约束」。

### 字段

表：`tla.params.BlockStoreParams`

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `block_stride` | `int` | `0` | 块头间隔，单位 32 字节 DataBlock。 |
| `post_mode` | `tla.params.PostMode` | `POST_MODE_NORMAL` | `POST_MODE_NORMAL` 或 `POST_MODE_UPDATE`。 |
| `repeat_stride` | `Any` | `0` | 仅当 `post_mode` 为 `POST_MODE_UPDATE` 时作为推进步长，单位 32 字节块。静态值须在 `[1, 65535]`。`POST_MODE_NORMAL` 下非零会被拒绝：这种写回没有预偏移。 |

## 约束

- 两种 `post_mode` 都能带 `mask`。选中的元素写回，未选中的目的元素保持原值。省略 `mask` 时，按目标 tile 的有效元素写回。
- `POST_MODE_NORMAL` 下非零 `repeat_stride` 会被拒绝。`POST_MODE_UPDATE` 返回下一窗口 tile，静态 `repeat_stride` 须在 `[1, 65535]`，静态 `block_stride` 须在 `[0, 65535]`。窗口须已是原点窗（`coord=0`）。在 `tla.vec.func` 内用 `tla.range` 把返回的 tile 赋回去。

## 调用示例

UInt8窗口长度256，坐标0。向量来自同窗口、`block_stride=1`的载入。`mask`由[`tla.create_mask`](../simd/mask.md#tlacreate_mask)按同元素类型与`tla.mask.ALL`创建，全部元素有效。`POST_MODE_NORMAL`的`block_stride`可以是0或1，不传非零`repeat_stride`。UPDATE的`repeat_stride=8`。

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
        keep = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.UInt8)

        # 连续取块
        value = ub_u8_w.load(tla.params.BlockLoadParams(block_stride=1))
        # 按 block_stride=0 写出
        ub_u8_w.store(value, tla.params.BlockStoreParams(block_stride=0))
        # 按掩码连续块写出
        ub_u8_w.store(value, tla.params.BlockStoreParams(block_stride=1), mask=keep)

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
