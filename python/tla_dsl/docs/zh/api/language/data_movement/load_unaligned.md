---
nav_order: 52
---

# UB非对齐地址数据载入（tla.Tensor.load）

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

[数据搬运](index.md)

API：`tla.Tensor.load`

## 函数原型

```python
tla.Tensor.load(params: LoadParams | None = None, *, mask: MaskSSA | None = None) -> MaskSSA | VectorSSA | tuple[VectorSSA, VectorSSA] | tuple[MaskSSA | VectorSSA | tuple[VectorSSA, VectorSSA], _Tensor]
```

公共说明和约束见 [tla.Tensor.load](index.md#tla-tensor-load)。本页只写 **非对齐地址载入** 相关说明。

## 功能说明

源 UB 地址达不到对齐载入的对齐要求时用这一节。单寄存器默认 `DIST_NORM`。`DIST_DINTLV_B8` / `B16` / `B32` 是双路搬入，必须同时把 `post_mode` 设为 `POST_MODE_UPDATE`。`Int64` / `UInt64` 在 `POST_MODE_NORMAL` 下的 `DIST_NORM` 载入，未指定 `length` 时要求 tile 为 32 个元素，指定 `length=tla.arch.VLx2` 时要求 64 个元素。

## 参数

- `params`（位置参数，必填）：`tla.params.UnalignLoadParams`。字段见下表「tla.params.UnalignLoadParams」。
- `mask`（仅关键字）：本载入不使用。

### 字段

表：`tla.params.UnalignLoadParams`

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `load_dist` | `tla.params.LoadDist` | `DIST_NORM` | 仅支持 `DIST_NORM`、`DIST_DINTLV_B8`、`DIST_DINTLV_B16`、`DIST_DINTLV_B32`。`DIST_NORM` 为单寄存器。`DIST_DINTLV_B8` / `B16` / `B32` 为双路解交织，见「功能说明」，且要求 `POST_MODE_UPDATE`。 |
| `post_mode` | `tla.params.PostMode` | `POST_MODE_NORMAL` | `POST_MODE_NORMAL` 或 `POST_MODE_UPDATE`。 |
| `post_update_stride` | `Any` | `None` | 仅当 `post_mode` 为 `POST_MODE_UPDATE` 时有效。省略或 `None` 按 `origin_shape` 推进。显式 `0` 停在当前地址，有效 lane 为 0。有效步长按元素计：单路 `[0, VL]`，双路 `[0, 2 * VL]`。`VL` 是一个 256 字节寄存器能放下的元素个数。 |
| `length` | `_Sentinel \| None` | `None` | `None` 为单 VL。`tla.arch.VLx2` 只配合 `DIST_NORM`，从连续 64 元素的 `Int64` 或 `UInt64` 窗口载入一对寄存器。 |

## 约束

- 本载入不使用关键字 `mask`。
- `load_dist` 不是 `DIST_NORM` 时必须 `post_mode=POST_MODE_UPDATE`。目前非默认分布就是 `DIST_DINTLV_B8` / `B16` / `B32`。单路返回 `(vector, next_tile)`，双路返回 `((even, odd), next_tile)`。单路有效步长 `[0, VL]`，双路 `[0, 2 * VL]`。`VL` 是一个 256 字节寄存器能放下的元素个数。单路超出这个范围会被拒绝，例如 `f32` 的步长 65。显式 `0` 停在当前地址，有效 lane 为 0。
- 窗口须已是原点窗（`coord=0`），且布局连续（各维 stride 为 1）。在 `tla.vec.func` 内用 `tla.range` 把 `next_tile` 赋回去。满足优化条件的循环会把 Pre/Post 提到循环外；循环内有动态 `if` 时，每轮仍执行两条指令。双路短步长只保证源有效前缀对应的奇偶 lane，源 UB 要留出两个满宽寄存器的空间。
- 双路把相邻元素拆开：偶数下标一路、奇数下标一路。`DIST_DINTLV_B8` 的单字节源可以是 `i1`、`i8`、`u8`、`f8E4M3FN`、`f8E5M2`、`hif8`、`f8e8m0`、`f4e2m1x2`、`f4e1m2x2`、`i4x2`，一次读 512 字节，两个结果各 256 个单字节元素。`u16` 配 `DIST_DINTLV_B8` 时，低字节进第一路、高字节进第二路。`DIST_DINTLV_B16` 的 `i16` / `u16` / `f16` / `bf16` 得到两个 128-lane 向量，`u32` 得到两个 64-lane 向量。`DIST_DINTLV_B32` 支持 `f32`、`i32`、`u32`、`i64`、`u64`、`f64`。短步长只保证源有效前缀对应的奇偶 lane，源 UB 要留出两个满宽寄存器的空间。

## 调用示例

单寄存器窗口是长度 64 的 Float32，坐标 0、连续布局。`post_update_stride=32` 落在 `[0, VL]` 里，VL 是 64。载入结果写回同一窗口。

```python
with tla.vector():
    ub_f32 = tla.make_tensor(
        tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(64),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    with tla.vec.func(mode="simd"):
        ub_f32_w = tla.tile_view(ub_f32, tla.make_shape(64), tla.make_coord(0))

        # 非对齐载入
        value = ub_f32_w.load(tla.params.UnalignLoadParams())
        ub_f32_w.store(value, tla.params.UnalignStoreParams())

        # 非对齐载入，然后推进窗口
        value, nxt = ub_f32_w.load(
            tla.params.UnalignLoadParams(
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
                post_update_stride=32,
            )
        )
        ub_f32_w.store(value, tla.params.UnalignStoreParams())
```

双路各留两个满宽寄存器。UInt8 长度 512，Float16 长度 256，Float32 长度 128，都是 512 字节，坐标 0。三种 `DIST_DINTLV_*` 都同时设 `POST_MODE_UPDATE`。载入结果按对应的 `DIST_INTLV_*` 写回。

```python
with tla.vector():
    ub_u8 = tla.make_tensor(
        tla.allocate(512, tla.UInt8, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(512),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    ub_f16 = tla.make_tensor(
        tla.allocate(256, tla.Float16, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(256),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    ub_f32 = tla.make_tensor(
        tla.allocate(128, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(128),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    with tla.vec.func(mode="simd"):
        ub_u8_w = tla.tile_view(ub_u8, tla.make_shape(512), tla.make_coord(0))
        ub_f16_w = tla.tile_view(ub_f16, tla.make_shape(256), tla.make_coord(0))
        ub_f32_w = tla.tile_view(ub_f32, tla.make_shape(128), tla.make_coord(0))

        # b8 解交织，得到两个向量，并推进窗口
        pair, nxt = ub_u8_w.load(
            tla.params.UnalignLoadParams(
                load_dist=tla.params.LoadDist.DIST_DINTLV_B8,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
            )
        )
        even, odd = pair
        ub_u8_w.store(
            (even, odd),
            tla.params.UnalignStoreParams(
                store_dist=tla.params.StoreDist.DIST_INTLV_B8,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
            ),
        )

        # b16 解交织，得到两个向量，并推进窗口
        pair, nxt = ub_f16_w.load(
            tla.params.UnalignLoadParams(
                load_dist=tla.params.LoadDist.DIST_DINTLV_B16,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
            )
        )
        even, odd = pair
        ub_f16_w.store(
            (even, odd),
            tla.params.UnalignStoreParams(
                store_dist=tla.params.StoreDist.DIST_INTLV_B16,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
            ),
        )

        # b32 解交织，得到两个向量，并推进窗口
        pair, nxt = ub_f32_w.load(
            tla.params.UnalignLoadParams(
                load_dist=tla.params.LoadDist.DIST_DINTLV_B32,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
            )
        )
        even, odd = pair
        ub_f32_w.store(
            (even, odd),
            tla.params.UnalignStoreParams(
                store_dist=tla.params.StoreDist.DIST_INTLV_B32,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
            ),
        )
```

Int64 窗口长度 64，单位步长，坐标 0。`length=tla.arch.VLx2` 走非对齐入口，一次读满两个 VL。省略步长时按这 64 个元素推进。载入结果写回同一窗口。

```python
with tla.vector():
    ub_i64 = tla.make_tensor(
        tla.allocate(64, tla.Int64, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(64),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    with tla.vec.func(mode="simd"):
        ub_i64_w = tla.tile_view(ub_i64, tla.make_shape(64), tla.make_coord(0))

        # Int64 双 VL 非对齐载入
        pair = ub_i64_w.load(tla.params.UnalignLoadParams(length=tla.arch.VLx2))
        ub_i64_w.store(pair, tla.params.UnalignStoreParams())

        # Int64 双 VL 非对齐载入，然后按窗口推进
        pair, nxt = ub_i64_w.load(
            tla.params.UnalignLoadParams(
                length=tla.arch.VLx2,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
            )
        )
        ub_i64_w.store(pair, tla.params.UnalignStoreParams())
```

---

[数据搬运](index.md)
