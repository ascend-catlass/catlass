---
nav_order: 53
---

# UB按DataBlock数据载入（tla.Tensor.load）

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

[数据搬运](index.md)

API：`tla.Tensor.load`

## 函数原型

```python
tla.Tensor.load(params: LoadParams | None = None, *, mask: MaskSSA | None = None) -> MaskSSA | VectorSSA | tuple[VectorSSA, VectorSSA] | tuple[MaskSSA | VectorSSA | tuple[VectorSSA, VectorSSA], _Tensor]
```

公共说明和约束见 [tla.Tensor.load](index.md#tla-tensor-load)。本页只写 **按 DataBlock 聚集** 相关说明。

## 功能说明

不按连续元素读，而按 32 字节 DataBlock 的间隔取块，对应 AscendC `DATA_BLOCK_COPY`。支持 b8/b16/b32（b8 含 i8/u8，Bool 按 b8）。tile 更小时结果仍是满 VL。

## 参数

- `params`（位置参数，必填）：`tla.params.BlockLoadParams`。字段见下表「tla.params.BlockLoadParams」。
- `mask`（仅关键字，默认省略）：可选。语义见「约束」。

### 字段

表：`tla.params.BlockLoadParams`

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `block_stride` | `int` | `0` | 块头间隔，单位是 32 字节 DataBlock。`0` 时把首块复制到全部 8 个槽。范围 `[0, 65535]`。 |
| `post_mode` | `tla.params.PostMode` | `POST_MODE_NORMAL` | `POST_MODE_NORMAL` 或 `POST_MODE_UPDATE`。 |
| `repeat_stride` | `Any` | `0` | `POST_MODE_NORMAL` 时是编译期的地址预偏移，单位 32 字节块，范围 `[0, 65535]`。仅当 `post_mode` 为 `POST_MODE_UPDATE` 时改作推进步长，静态值须在 `[1, 65535]`。 |

## 约束

- 两种 `post_mode` 都能带 `mask`。一个 32 字节块里只要有一个元素被选中，就载入整块；整块都被屏蔽时，对应结果块置零。每个被选中的块，32 字节都要在 UB 里可读。省略 `mask` 等于全选。
- `block_stride` 在两种 `post_mode` 下都要在 `[0, 65535]`。`0` 时把首块复制到全部 8 个槽。`POST_MODE_NORMAL` 的 `repeat_stride` 也在 `[0, 65535]`。`POST_MODE_UPDATE` 返回 `(vector, next_tile)`，静态 `repeat_stride` 须在 `[1, 65535]`，单位仍是 32 字节块。窗口须已是原点窗（`coord=0`）。在 `tla.vec.func` 内用 `tla.range` 把 `next_tile` 赋回去。

## 调用示例

UInt8窗口长度256，一个向量，坐标0。`block_stride=0`复制首块。`block_stride=1`按连续块取数。`mask`由[`tla.create_mask`](../simd/mask.md#tlacreate_mask)按同元素类型与`tla.mask.ALL`创建，全部元素有效。`repeat_stride=8`是UPDATE的推进步长，单位是32字节块。载入结果按同样的`block_stride`写回同一窗口。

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

        # 复制首块到 8 个槽
        value = ub_u8_w.load(tla.params.BlockLoadParams(block_stride=0))
        ub_u8_w.store(value, tla.params.BlockStoreParams(block_stride=0))
        # 按掩码连续取块
        value = ub_u8_w.load(tla.params.BlockLoadParams(block_stride=1), mask=keep)
        ub_u8_w.store(value, tla.params.BlockStoreParams(block_stride=1))

        # 连续取块，然后推进窗口
        value, nxt = ub_u8_w.load(
            tla.params.BlockLoadParams(
                block_stride=1,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
                repeat_stride=8,
            )
        )
        ub_u8_w.store(value, tla.params.BlockStoreParams(block_stride=1))
```

---

[数据搬运](index.md)
