---
nav_order: 61
---

# 对齐地址数据写回UB（tla.Tensor.store）

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

[数据搬运](index.md)

API：`tla.Tensor.store`

## 函数原型

```python
tla.Tensor.store(value: VectorSSA | MaskSSA | tuple[VectorSSA, VectorSSA], params: StoreParams | None = None, *, mask: MaskSSA | None = None) -> _Tensor | None
```

公共说明和约束见 [tla.Tensor.store](index.md#tla-tensor-store)。本页只写 **对齐地址写回** 相关说明。

## 功能说明

把向量写到按该 `store_dist` 要求对齐的 UB。省略 `params` 就是 `DIST_NORM`。

复数对齐写回使用与源同类型的一维连续 `RowMajor` UB tile，配置 `DIST_NORM` 和 `POST_MODE_NORMAL`。1 VL 按静态有效长度写回。2 VL 将实部和虚部重新交错后写回 UB，tile 包含 128 个 `ComplexFloat16` 或 64 个 `ComplexFloat32` 元素。显式 `mask` 按复数元素计数，分别需要 128 或 64 个 lane。省略时所有 lane 均有效。[复数寄存器布局](../../../kernel_development/core_concepts/reg_tensor.md#复数寄存器布局)

## 参数

- `value`（`VectorSSA` 或二元组，必填）：一个向量；`DIST_INTLV_*` 时改为 `(even, odd)`。
- `params`（位置参数，默认省略）：省略为连续写回，或 `tla.params.NormalStoreParams`。省略时各字段取下表默认值。字段见下表「tla.params.NormalStoreParams」。
- `mask`（仅关键字，默认 `None`）：见下方约束。不要在本节能用 mask 的分布之外的写回上传。

### 字段

表：`tla.params.NormalStoreParams`

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `store_dist` | `tla.params.StoreDist` | `DIST_NORM` | 取值见下表「store_dist」。 |
| `post_mode` | `tla.params.PostMode` | `POST_MODE_NORMAL` | `POST_MODE_NORMAL` 或 `POST_MODE_UPDATE`。 |
| `post_update_stride` | `Any` | `None` | 仅当 `post_mode` 为 `POST_MODE_UPDATE` 时有效。元素步长。省略或 `None` 按 `tile_extent`（`origin_shape`）推进。显式 `0` 仍完成本次写回，返回的下一窗口停在当前地址。显式值与填充解耦。 |

表：store_dist

| 取值 | 含义 |
| --- | --- |
| `DIST_NORM` | 按元素类型选择位宽并连续写回 |
| `DIST_NORM_B8` | 显式 8bit 硬件写回位宽 |
| `DIST_NORM_B16` | 显式 16bit 硬件写回位宽 |
| `DIST_NORM_B32` | 显式 32bit 硬件写回位宽 |
| `DIST_PACK_B16` | AscendC 同类型 PK_B16（b16->b16，或先验 cast 后的 b8->b8） |
| `DIST_PACK_B32` | AscendC 同类型 PK_B32（b32->b32，或先验 cast 后的 b16->b16） |
| `DIST_PACK_B64` | 写入 i64、u64 或 f64 lane 的低 32 位 |
| `DIST_PACK4_B32` | 按 mask，将寄存器字节位置 0、4、…、252 写到 UB 字节位置 0、1、…、63 |
| `DIST_INTLV_B8` | 按字节交织两个向量 |
| `DIST_INTLV_B16` | 按 16 位字交织两个向量 |
| `DIST_INTLV_B32` | 按 32 位字交织两个向量，包括 i64/u64/f64 向量 |
| `DIST_FIRST_ELEMENT_B8` | 仅写 lane 0（1 字节） |
| `DIST_FIRST_ELEMENT_B16` | 仅写 lane 0（2 字节） |
| `DIST_FIRST_ELEMENT_B32` | 仅写 lane 0（4 字节） |

## 约束

- 显式 `DIST_NORM_B8` / `DIST_NORM_B16` / `DIST_NORM_B32` 要求源向量与 UB tile 的元素类型一致。对于 8、16、32 位元素，写回位宽可等于或小于元素位宽。指令按所选写回位宽读取原始 mask 位，也适用于显式传入的 `mask=`。例如 B16 读取第 0、2、4 等位。使用较窄分布时，按元素位宽生成的默认 mask 只原位写回各有效元素的低位。对 `UInt32`，默认 mask 使用第 0、4、8 等位，因此 B16 写回每个有效 `UInt32` 元素的低 16 位。仅置位元素位宽有效位的显式 mask 效果相同。从 UB 读出的 mask 若设置了其他位，也可能启用元素内的其他写回位置。对于 64 位元素，`DIST_NORM_B32` 写回每个有效元素的两个 32 位字。
- `DIST_PACK4_B32` 在两种 post 模式下均要求源和目标的元素类型相同，支持 1、2 或 4 字节元素。将较宽寄存器的原始字节写回 UB 时，可先用 `bitcast` 将寄存器重解释为与目标相同的字节类型，例如 `UInt8`。该模式向按 32 字节对齐的地址最多写入 64 字节。从 `f32` 转换为 `f8E4M3FN`、`f8E5M2` 或 `hif8` 时，使用 `RegSlot.ZERO` 将结果放入寄存器字节位置 0、4、…、252，再写回。
- `DIST_PACK_B16`、`DIST_PACK_B32` 和 `DIST_PACK_B64` 要求源和目标元素类型匹配。B16 支持 1 字节或 2 字节元素，B32 支持 2 字节或 4 字节元素，B64 支持 8 字节元素。每个目标元素可容纳两个有效源 lane。
- `DIST_INTLV_B8` / `DIST_INTLV_B16` / `DIST_INTLV_B32` 要求 `value` 为同类型满 VL 双向量二元组，且与目标元素类型匹配。在 NORMAL 模式下，`DIST_INTLV_B8` 也接受 `u16`，`DIST_INTLV_B16` 也接受 `u32`。这些模式拒绝 `mask`。
- `DIST_FIRST_ELEMENT_B8` / `DIST_FIRST_ELEMENT_B16` / `DIST_FIRST_ELEMENT_B32` 要求被写值与目标 tile 的元素宽度匹配后缀（b8 -> 1 字节，b16 -> 2 字节，b32 -> 4 字节）；传入 `mask` 会报错。
- 关键字 `mask` 的计数：按**源**向量 lane 数，按目标**元素**计量。`DIST_PACK4_B32` 每个目标元素对应 **4** 个源 lane（1/2/4 字节类型）。同类型 `DIST_PACK_B16` / `DIST_PACK_B32` / `DIST_PACK_B64` 每个目标元素对应 **2** 个源 lane，所以显式 VL32 mask 写出 16 个打包元素，不是 32 个。省略 mask 时按「目标有效 lane × 该因子」推导，再按寄存器容量截断；显式 mask 不再裁到目标长度。被 mask 掉的目标元素保持原值。`tla.params.UnalignStoreParams`、`tla.params.MaskStoreParams`、`tla.params.UnalignMaskStoreParams`，以及 `DIST_FIRST_ELEMENT_B8/B16/B32`、`DIST_INTLV_B8/B16/B32` 都不接受 `mask`。
- `POST_MODE_UPDATE` 可与 `DIST_NORM`、`DIST_NORM_B8` / `B16` / `B32`、`DIST_PACK_B16` / `B32` / `B64`、`DIST_PACK4_B32`、`DIST_FIRST_ELEMENT_B8` / `B16` / `B32`、`DIST_INTLV_B8` / `B16` / `B32` 同时使用。其它 `store_dist` 配 UPDATE 目前不支持。单向量返回下一窗口 tile。`DIST_INTLV_*` 写回 512 字节并返回下一窗口；`DIST_INTLV_B32` 在 UPDATE 下也接受单寄存器 `i64`、`u64`、`f64`，按 32 位字交织。
- 窗口须已是原点窗（`coord=0`）。在 `tla.vec.func` 内用 `tla.range` 把返回的 tile 赋回去。`post_update_stride` 为负会被拒绝。非零步长只有在 `POST_MODE_UPDATE` 下才能传。省略或 `None` 按窗口推进，显式 `0` 仍完成本次写回，下一窗口停在当前地址。
- 整数 `VectorSSA[dtype, 2]` 写到连续、单位步长、静态 64 元素的 `Int64` 或 `UInt64` UB。源和目标元素类型一致，并且必须传入 64 lane 的 `mask`。`DIST_NORM` 可配 `POST_MODE_UPDATE`：前 32 个 lane 从目标地址写，后 32 个 lane 从 `min(有效步长, 32)` 个元素处写。两组写到同一位置时，后一组覆盖前一组。返回的窗口按完整有效步长推进。`DIST_PACK_B64` 的双 VL 只接受 `POST_MODE_NORMAL`：lane 0–31 与 32–63 的低 32 位分两组写入，起始字节偏移为 0 和 256。

## 调用示例

Float32窗口长度64，坐标0。先`load`得到要写回的向量。`mask`由[`tla.create_mask`](../simd/mask.md#tlacreate_mask)按同元素类型与`tla.mask.ALL`创建，全部元素有效，并用于`DIST_NORM`与`DIST_PACK_B32`。`DIST_PACK_B64`另用长度32的Float64窗口。

```python
with tla.vector():
    ub_f32 = tla.make_tensor(
        tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256),
        tla.make_layout(
            tla.make_shape(64),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    ub_f64 = tla.make_tensor(
        tla.allocate(32, tla.Float64, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(32),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    with tla.vec.func(mode="simd"):
        # 省略 params，连续载入
        ub_f32_w = tla.tile_view(ub_f32, tla.make_shape(64), tla.make_coord(0))
        value = ub_f32_w.load()

        keep = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)

        # 省略 params，连续写回
        ub_f32_w.store(value)
        # 写明连续写回
        ub_f32_w.store(value, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_NORM))
        # 按 b32 写回
        ub_f32_w.store(value, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_NORM_B32))
        # b32 打包写回
        ub_f32_w.store(value, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32))
        # b32 打包写回，并带掩码
        ub_f32_w.store(value, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32), mask=keep)
        # 只写 lane 0，4 字节
        ub_f32_w.store(value, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32))
        # 连续写回，并带掩码
        ub_f32_w.store(value, tla.params.NormalStoreParams(), mask=keep)

        # 写回后推进窗口
        nxt = ub_f32_w.store(
            value,
            tla.params.NormalStoreParams(
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
                post_update_stride=64,
            ),
        )

        ub_f64_w = tla.tile_view(ub_f64, tla.make_shape(32), tla.make_coord(0))

        # 省略 params，连续载入
        wide = ub_f64_w.load()
        # b64 打包写回
        ub_f64_w.store(wide, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B64))
```

Int64 窗口长度 64，单位步长，坐标 0。先载入 `VectorSSA[dtype, 2]`，再带 64 lane 掩码写回。省略步长时按这 64 个元素推进。`DIST_PACK_B64` 保持普通模式。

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
        keep = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int64, length=tla.arch.VLx2)

        # Int64 双 VL 连续载入
        pair = ub_i64_w.load(tla.params.NormalLoadParams(length=tla.arch.VLx2))
        # Int64 双 VL 连续写回，并带 64 lane 掩码
        ub_i64_w.store(pair, tla.params.NormalStoreParams(), mask=keep)

        # Int64 双 VL 连续写回，然后按窗口推进
        nxt = ub_i64_w.store(
            pair,
            tla.params.NormalStoreParams(post_mode=tla.params.PostMode.POST_MODE_UPDATE),
            mask=keep,
        )

        # Int64 双 VL 打包写回低 32 位
        ub_i64_w.store(
            pair,
            tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B64),
            mask=keep,
        )
```

Float16 分配长度 256，共 512 字节。单向量写回用长度 128 的窗口。`DIST_DINTLV_B16` 从长度 256 的窗口读出一对向量，再按 `DIST_INTLV_B16` 写回。`DIST_NORM_B16`、`DIST_PACK_B16` 与 `DIST_FIRST_ELEMENT_B16` 写单个向量。

```python
with tla.vector():
    ub_f16 = tla.make_tensor(
        tla.allocate(256, tla.Float16, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(256),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    with tla.vec.func(mode="simd"):
        ub_f16_one = tla.tile_view(ub_f16, tla.make_shape(128), tla.make_coord(0))
        ub_f16_w = tla.tile_view(ub_f16, tla.make_shape(256), tla.make_coord(0))

        # 省略 params，连续载入
        one = ub_f16_one.load()
        # 按 b16 写回
        ub_f16_one.store(one, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_NORM_B16))
        # b16 打包写回
        ub_f16_one.store(one, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B16))
        # 只写 lane 0，2 字节
        ub_f16_one.store(one, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B16))
        # b16 解交织，得到两个向量
        even, odd = ub_f16_w.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B16))
        # b16 交织写回
        ub_f16_w.store((even, odd), tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_INTLV_B16))

        # 交织写回，并推进窗口
        nxt = ub_f16_w.store(
            (even, odd),
            tla.params.NormalStoreParams(
                store_dist=tla.params.StoreDist.DIST_INTLV_B16,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
            ),
        )
```

UInt8 分配长度 512。单向量写回用长度 256 的窗口。`DIST_NORM_B8`、`DIST_PACK4_B32` 与 `DIST_FIRST_ELEMENT_B8` 写 `load` 得到的向量。`DIST_INTLV_B8` 写 `DIST_DINTLV_B8` 从长度 512 的窗口读出的一对向量。`DIST_INTLV_B32` 用长度 128 的 Float32 窗口。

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
    ub_f32 = tla.make_tensor(
        tla.allocate(128, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(128),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    with tla.vec.func(mode="simd"):
        # 省略 params，连续载入
        ub_u8_one = tla.tile_view(ub_u8, tla.make_shape(256), tla.make_coord(0))
        ub_u8_w = tla.tile_view(ub_u8, tla.make_shape(512), tla.make_coord(0))
        byte = ub_u8_one.load()

        keep = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.UInt8)

        # 按 b8 写回
        ub_u8_one.store(byte, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_NORM_B8))
        # 按掩码收成字节
        ub_u8_one.store(byte, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK4_B32), mask=keep)
        # 只写 lane 0，1 字节
        ub_u8_one.store(byte, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B8))
        # b8 解交织，得到两个向量
        even, odd = ub_u8_w.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B8))
        # b8 交织写回
        ub_u8_w.store((even, odd), tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_INTLV_B8))

        ub_f32_w = tla.tile_view(ub_f32, tla.make_shape(128), tla.make_coord(0))

        # b32 解交织，得到两个向量
        even, odd = ub_f32_w.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B32))
        # b32 交织写回
        ub_f32_w.store((even, odd), tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_INTLV_B32))
```

---

[数据搬运](index.md)
