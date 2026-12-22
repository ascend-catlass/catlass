---
nav_order: 62
---

# 非对齐地址数据写回UB（tla.Tensor.store）

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

[数据搬运](index.md)

API：`tla.Tensor.store`

## 函数原型

```python
tla.Tensor.store(value: VectorSSA | MaskSSA | tuple[VectorSSA, VectorSSA], params: StoreParams | None = None, *, mask: MaskSSA | None = None) -> _Tensor | None
```

公共说明和约束见 [tla.Tensor.store](index.md#tla-tensor-store)。本页只写 **非对齐地址写回** 相关说明。

## 功能说明

目的 UB 地址达不到对齐写回的对齐要求时用这一节。默认单寄存器 `DIST_NORM`。`DIST_INTLV_B8` / `B16` / `B32` 是双路写出，必须 `post_mode=POST_MODE_UPDATE`。

## 参数

- `value`（`VectorSSA` 或二元组，必填）：单寄存器时一个向量；双路时 `(even, odd)`。
- `params`（位置参数，必填）：`tla.params.UnalignStoreParams`。字段见下表「tla.params.UnalignStoreParams」。
- `mask`（仅关键字）：本写回不使用。

### 字段

表：`tla.params.UnalignStoreParams`

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `store_dist` | `tla.params.StoreDist` | `DIST_NORM` | 仅支持 `DIST_NORM`、`DIST_INTLV_B8`、`DIST_INTLV_B16`、`DIST_INTLV_B32`。`DIST_NORM` 为单寄存器。`DIST_INTLV_B8` / `B16` / `B32` 为双路交织，见「功能说明」，且要求 `POST_MODE_UPDATE`。 |
| `post_mode` | `tla.params.PostMode` | `POST_MODE_NORMAL` | `POST_MODE_NORMAL`、`POST_MODE_UPDATE`，或 `POST_MODE_UPDATE_NBYTES`。`POST_MODE_UPDATE_NBYTES` 仅本类的 `post_mode` 接受该取值，按 `squeeze` 记下的字节数追加。 |
| `post_update_stride` | `Any` | `None` | 仅当 `post_mode` 为 `POST_MODE_UPDATE` 时有效。省略或 `None` 按 `origin_shape` 推进。显式 `0` 写出 0 个元素，并停在当前地址。有效步长：单路 `[0, VL]`，双路 `[0, 2 * VL]`。`POST_MODE_UPDATE_NBYTES` 时省略该字段，或传入编译期常量 `0`。 |

## 约束

- `store_dist` 不是 `DIST_NORM` 时必须 `POST_MODE_UPDATE`。目前非默认分布是 `DIST_INTLV_B8` / `B16` / `B32`，接受两个向量，步长范围扩到 `[0, 2 * VL]` 个元素。步长同时决定写入长度和地址推进量。写出交织结果的前缀。短步长只保证对应的前缀。编译器生成两条共用一个 `ureg` 的非对齐搬出。
- `POST_MODE_NORMAL`：按目的有效长度写，最多一个向量的元素。本写回不接受关键字 `mask`。
- `POST_MODE_UPDATE`：有效步长同时决定写多少元素、地址推进多少。窗口须已是原点窗（`coord=0`），布局连续。在 `tla.vec.func` 内用 `tla.range` 把返回的下一窗口赋回去。满足优化条件的循环会把 Pre/Post 提到循环外。
- `POST_MODE_UPDATE_NBYTES` 只接受 `tla.params.UnalignStoreParams`。其它 params 类传入这个值会被拒绝。省略 `post_update_stride`，或传入编译期 `0`，并省略 `mask`。目标是 `coord=0` 的一维连续 UB，元素类型与源向量一致。支持 `Float16`、`Float32`、`Int8`、`UInt8`、`Int16`、`UInt16`、`Int32`、`UInt32`。
- `VectorSSA[dtype, 2]` 的非对齐写回只接受 `DIST_NORM`，目的是 `Int64` 或 `UInt64`，源和目标元素类型一致。`POST_MODE_NORMAL` 按目的有效长度写前缀，长度为 `[1, 64]` 个元素。`POST_MODE_UPDATE` 的步长为 `[0, 64]` 个元素，并返回下一窗口。显式 `0` 写出 0 个元素，地址保持不变。本写回不接受 `mask`。
- 每次追加前，在同一 SIMD 区域调用 `squeeze(..., record_nbytes=True)`。计数被覆盖前再 `store`。`store` 从源向量开头取记录的字节数，写到传入窗口的基址加当前偏移，然后推进偏移，并返回传入的窗口。同一区域内的追加共享写入偏移和待写尾部。尾部写回使用最后一次这种 `store` 的目标基址。从首次追加到退出 SIMD 并完成同步，其他读写须避开压缩输出范围。`squeeze` 记下的字节数须保留到对应的 `store`。

### 按记录字节数追加

Int16 每个元素 2 字节。第一轮 3 个元素是 6 字节，第二轮 2 个元素是 4 字节。10 字节凑不满 32 字节，先留在硬件里，退出 SIMD 后才写到 `dst` 开头。

```text
硬件暂存（32 字节，未满就先不写 UB）
第一轮   [7][9][12]..............
第二轮   [7][9][12][20][24]......
退出后   这 10 字节写入 dst 字节 0 起，即 dst[0:5]
```

`squeeze` 的参数见 [`tla.squeeze` 说明](../simd/compress.md#tlasqueeze)。

1. 进入 SIMD 区域时，编译器把写入偏移置为 0，并清空暂存尾部。
2. 第一轮 `squeeze(..., record_nbytes=True)` 压紧 3 个 Int16，硬件记录 6 字节。`store` 把这 6 字节留在硬件里，偏移进到 6。第二轮再记录 4 字节，接在后面。合计 10 字节，不满 32 字节块，成为待写尾部。
3. 循环结束后，编译器把暂存的 10 字节写入 `dst_ub[0:5]`。退出 SIMD 并完成同步后，前 5 个元素为 `[7, 9, 12, 20, 24]`。

## 调用示例

单寄存器目的是长度 64 的 Float32，坐标 0。向量来自同窗口的非对齐载入。`post_update_stride=32`。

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
        # 非对齐写回
        ub_f32_w.store(value, tla.params.UnalignStoreParams())

        # 非对齐写回，然后推进窗口
        nxt = ub_f32_w.store(
            value,
            tla.params.UnalignStoreParams(
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
                post_update_stride=32,
            ),
        )
```

双路写回使用 512 字节的源。UInt8 长度 512，Float16 长度 256，Float32 长度 128。先按对应的 `DIST_DINTLV_*` 读出一对向量，再按 `DIST_INTLV_*` 写回，并且 `post_mode` 是 `POST_MODE_UPDATE`。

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
        pair, _ = ub_u8_w.load(
            tla.params.UnalignLoadParams(
                load_dist=tla.params.LoadDist.DIST_DINTLV_B8,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
            )
        )
        even, odd = pair

        # 交织写回，并推进窗口
        ub_u8_w.store(
            (even, odd),
            tla.params.UnalignStoreParams(
                store_dist=tla.params.StoreDist.DIST_INTLV_B8,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
            ),
        )

        # b16 解交织，得到两个向量，并推进窗口
        pair, _ = ub_f16_w.load(
            tla.params.UnalignLoadParams(
                load_dist=tla.params.LoadDist.DIST_DINTLV_B16,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
            )
        )
        even, odd = pair

        # 交织写回，并推进窗口
        ub_f16_w.store(
            (even, odd),
            tla.params.UnalignStoreParams(
                store_dist=tla.params.StoreDist.DIST_INTLV_B16,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
            ),
        )

        # b32 解交织，得到两个向量，并推进窗口
        pair, _ = ub_f32_w.load(
            tla.params.UnalignLoadParams(
                load_dist=tla.params.LoadDist.DIST_DINTLV_B32,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
            )
        )
        even, odd = pair

        # 交织写回，并推进窗口
        ub_f32_w.store(
            (even, odd),
            tla.params.UnalignStoreParams(
                store_dist=tla.params.StoreDist.DIST_INTLV_B32,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
            ),
        )
```

按字节追加时，源是长度 256 的 Int16，目的是长度 128 的 Int16。`tile_view` 的坐标按块计：第 0 块和第 1 块各 128 个元素。第一块保留 3 个，第二块保留 2 个。`squeeze(..., record_nbytes=True)` 记下字节数，`POST_MODE_UPDATE_NBYTES` 写到坐标为 0 的目的上。省略 `post_update_stride`。

```python
with tla.vector():
    src_i16 = tla.make_tensor(
        tla.allocate(256, tla.Int16, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(256),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    dst_i16 = tla.make_tensor(
        tla.allocate(128, tla.Int16, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(128),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    with tla.vec.func(mode="simd"):
        # 按记下的字节数追加，这轮保留 3 个
        head = tla.tile_view(src_i16, tla.make_shape(128), tla.make_coord(0))
        keep, _ = tla.update_mask(3, dtype=tla.Int16)
        packed = tla.squeeze(head.load(), keep, record_nbytes=True)
        dst_i16.store(
            packed,
            tla.params.UnalignStoreParams(post_mode=tla.params.PostMode.POST_MODE_UPDATE_NBYTES),
        )

        # 按记下的字节数追加，这轮保留 2 个
        tail = tla.tile_view(src_i16, tla.make_shape(128), tla.make_coord(1))
        keep, _ = tla.update_mask(2, dtype=tla.Int16)
        packed = tla.squeeze(tail.load(), keep, record_nbytes=True)
        dst_i16.store(
            packed,
            tla.params.UnalignStoreParams(post_mode=tla.params.PostMode.POST_MODE_UPDATE_NBYTES),
        )
```

Int64 窗口长度 64，单位步长，坐标 0。先用非对齐入口载入一对寄存器，再按目的有效长度写回。省略步长时按这 64 个元素推进。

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
        # Int64 双 VL 非对齐写回
        ub_i64_w.store(pair, tla.params.UnalignStoreParams())

        # Int64 双 VL 非对齐写回，然后按窗口推进
        nxt = ub_i64_w.store(
            pair,
            tla.params.UnalignStoreParams(post_mode=tla.params.PostMode.POST_MODE_UPDATE),
        )
```

---

[数据搬运](index.md)
