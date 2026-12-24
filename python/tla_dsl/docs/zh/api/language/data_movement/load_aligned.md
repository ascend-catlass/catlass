---
nav_order: 51
---

# UB对齐地址数据载入（tla.Tensor.load）

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

[数据搬运](index.md)

API：`tla.Tensor.load`

## 函数原型

```python
tla.Tensor.load(params: LoadParams | None = None, *, mask: MaskSSA | None = None) -> MaskSSA | VectorSSA | tuple[VectorSSA, VectorSSA] | tuple[MaskSSA | VectorSSA | tuple[VectorSSA, VectorSSA], _Tensor]
```

公共说明和约束见 [tla.Tensor.load](index.md#tla-tensor-load)。本页只写 **对齐地址载入** 相关说明。

## 功能说明

从已经按该 `load_dist` 要求对齐的 UB 地址，把数据读进一个或两个向量寄存器。省略 `params` 就是 `DIST_NORM`：按元素连续读，结果长度跟着 tile 的 `origin_shape`。`Int64` / `UInt64` 在 `POST_MODE_NORMAL` 下的 `DIST_NORM` 载入，未指定 `length` 时要求 tile 为 32 个元素，指定 `length=tla.arch.VLx2` 时要求 64 个元素。

复数对齐载入使用一维连续 `RowMajor` tile，配置 `DIST_NORM` 和 `POST_MODE_NORMAL`。2 VL 使用 `NormalLoadParams(length=tla.arch.VLx2)`，512 字节的 tile 包含 128 个 `ComplexFloat16` 或 64 个 `ComplexFloat32` 元素。[复数寄存器布局](../../../kernel_development/core_concepts/reg_tensor.md#复数寄存器布局) · [复数写回](store_aligned.md)

## 参数

- `params`（位置参数，默认省略）：省略为连续载入，或 `tla.params.NormalLoadParams`。省略时各字段取下表默认值。字段见下表「tla.params.NormalLoadParams」。
- `mask`（仅关键字）：本分布不使用。按块屏蔽写在 [DataBlock 载入](load_block.md)。

### 字段

表：`tla.params.NormalLoadParams`

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `load_dist` | `tla.params.LoadDist` | `DIST_NORM` | 取值见下表「load_dist」。 |
| `post_mode` | `tla.params.PostMode` | `POST_MODE_NORMAL` | `POST_MODE_NORMAL` 或 `POST_MODE_UPDATE`。 |
| `length` | `_Sentinel \| None` | `None` | `None` 为单 VL。`tla.arch.VLx2` 只配合 `DIST_NORM`。 |
| `post_update_stride` | `Any` | `None` | 仅当 `post_mode` 为 `POST_MODE_UPDATE` 时有效。元素步长。省略或 `None` 按 `tile_extent`（`origin_shape`）推进。显式 `0` 仍完成本次载入，返回的下一窗口停在当前地址。显式值与填充解耦。 |

表：load_dist

| 取值 | 含义 |
| --- | --- |
| `DIST_NORM` | 默认连续载入 |
| `DIST_BRC_B8` | 单个 b8 元素广播到全部 256 个 lane |
| `DIST_BRC_B32` | 单个 b32 元素广播到全部 lane |
| `DIST_DINTLV_B8` | 对 512 字节解交织，返回两个保持源元素类型的向量（b8 类型为 256 lane，`u16` 为 128 lane） |
| `DIST_DINTLV_B16` | 对 512 字节解交织。`i16`、`u16`、`f16` 或 `bf16` 返回两个 128-lane 向量。`u32` 返回两个 64-lane 向量。 |
| `DIST_DINTLV_B32` | 按 32 位字解交织，返回两个向量。支持 `f32`、`i32`、`u32`、`i64`、`u64` 和 `f64`。 |
| `DIST_US_B8` / `DIST_US_B16` | 2 倍上采样 |
| `DIST_DS_B8` / `DIST_DS_B16` | 读取 512 字节，每隔一个 b8/b16 元素保留一个，填充一个完整向量 |
| `DIST_BRC_B16` | 单个 b16 元素广播 |
| `DIST_UNPACK_B8` | 读取 128 个 b8 元素，每个元素后插入一个零字节，填充一个 256-lane 向量 |
| `DIST_UNPACK_B16` | b16 零扩展到双倍宽度 |
| `DIST_UNPACK_B32` | 读取 32 个 b32 元素，每个元素后插入一个全零 b32 元素，填充一个 64-lane 向量 |
| `DIST_UNPACK4_B8` | 固定读取 64 字节到寄存器字节位置 0、4、…、252，其余寄存器字节置零 |
| `DIST_E2B_B16` / `DIST_E2B_B32` | 元素到 DataBlock 广播 |
| `DIST_BLK` | 一个 32 字节 DataBlock 广播到全部 8 个 |

## 约束

- 带位宽后缀的分布通常按该后缀的存储位宽搬。对齐载入还允许：`u32` 配 `DIST_BRC_B8` / `DIST_BRC_B16` 或 `DIST_DINTLV_B16`；`u8` 配 `DIST_UNPACK_B16`；`u16` 配 `DIST_DINTLV_B8`；b64 配 `DIST_DINTLV_B32`。坐标和结果向量仍用源元素类型。`DIST_BLK` 支持 b8/b16/b32。单向量 b64 用 `DIST_NORM` 读 32 元素的 tile，或用完整 32 lane 的 [非对齐载入](load_unaligned.md)。
- `DIST_BLK`、`DIST_BRC_*`、`DIST_US_B*` / `DIST_DS_B*`、`DIST_UNPACK_*`、`DIST_E2B_*`、`DIST_DINTLV_*` 在 tile 的 `origin_shape` 更小时仍返回满 VL；双向量 `DIST_DINTLV_*` 返回两个满宽向量。
- 单字节源上，`DIST_DINTLV_B8` 支持 `i1`（Bool，按一字节存）、`i8`、`u8`、`f8E4M3FN`、`f8E5M2`、`hif8`、`f8e8m0`、`f4e2m1x2`、`f4e1m2x2`、`i4x2`。每个寄存器 256 个单字节元素。一次读 `512` 字节，返回两个保持源类型的向量，依次是偶数位、奇数位：输入 `[a0, a1, a2, a3, ...]` 得到 `[a0, a2, ...]` 和 `[a1, a3, ...]`。地址按 32 字节对齐，512 字节都要有效，与 tile shape 无关。FP4 每个打包元素一字节、内含两个值；解交织保持字节内顺序。每个结果 256 个打包元素，即 512 个 FP4 值。`f8e8m0` 的每个原始字节都保留，包括 `0xFF` NaN。
- `u16` 配 `DIST_DINTLV_B8`：从 32 字节对齐地址读 256 个 `u16`（512 字节），低字节进第一个 128-lane 向量，高字节进第二个。坐标以 `u16` 元素计。
- `DIST_DINTLV_B16` 的地址按 32 字节对齐。`DIST_UNPACK4_B8` 要求 1 字节元素，地址同样 32 字节对齐。
- 单字节源上，`DIST_BRC_B8`、`DIST_DS_B8`、`DIST_UNPACK_B8` 支持的类型与上面的 `DIST_DINTLV_B8` 单字节列表相同。`DIST_DS_B16` 支持 `f16`、`bf16`、`i16`、`u16`。`DIST_UNPACK_B32` 支持 `f32`、`i32`、`u32`。这些模式保持源类型，返回满的 256 字节寄存器。`DIST_BRC_B8` 源地址按 1 字节对齐，其余按 32 字节对齐。`DIST_UNPACK_B8` / `DIST_UNPACK_B32` 读 128 字节，下采样读 512 字节。调用方保证这块源范围有效，范围不由 tile shape 决定。
- `post_mode=POST_MODE_UPDATE` 可与 `DIST_NORM`、`DIST_BRC_B8` / `B16` / `B32`、`DIST_US_B8` / `B16`、`DIST_DS_B8` / `B16`、`DIST_UNPACK_B8` / `B16` / `B32`、`DIST_UNPACK4_B8`、`DIST_E2B_B16` / `B32`、`DIST_BLK`、`DIST_DINTLV_B8` / `B16` / `B32` 同时使用。其它 `load_dist` 配 UPDATE 目前不支持。`DIST_NORM` 的 UPDATE 也支持打包的 `Int4x2` 和 b64。
- 单向量 UPDATE 返回 `(vector, next_tile)`。`DIST_DINTLV_*` 返回 `((even, odd), next_tile)`，从 `coord=0` 的一维连续窗口读 512 字节。起始地址和步长折算成的字节数均须按 32 字节对齐。编译器诊断静态可判定的不对齐，运行时地址和步长由调用方保证。UPDATE 下 `DIST_DINTLV_B32` 也接受单寄存器 `i64`、`u64`、`f64`，按 32 位字解交织。
- 窗口须已是原点窗（`coord=0`）。在 `tla.vec.func` 内用 `tla.range` 把 `next_tile` 赋回去。`post_update_stride` 为负会被拒绝。非零步长只有在 `POST_MODE_UPDATE` 下才能传。省略或 `None` 按窗口推进，显式 `0` 仍完成本次载入，下一窗口停在当前地址。
- 整数寄存器对的 `length=tla.arch.VLx2` 配合 `DIST_NORM` 使用。源是连续、单位步长、静态 64 元素的 `Int64` 或 `UInt64` UB 窗口，返回 `VectorSSA[dtype, 2]`。`POST_MODE_UPDATE` 再返回下一窗口。步长折成字节后须是 32 的倍数。

## 调用示例

Float32 分配长度 128，共 512 字节，起点按 256 字节对齐。单寄存器分布读长度 64 的窗口，`DIST_DINTLV_B32` 读长度 128 的窗口，坐标都是 0。`POST_MODE_UPDATE` 的步长 64 或 128 个元素，折成字节后仍是 32 的倍数。载入结果写回同一窗口。

```python
with tla.vector():
    ub_f32 = tla.make_tensor(
        tla.allocate(128, tla.Float32, tla.AddressSpace.ub, 256),
        tla.make_layout(
            tla.make_shape(128),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    with tla.vec.func(mode="simd"):
        ub_f32_one = tla.tile_view(ub_f32, tla.make_shape(64), tla.make_coord(0))
        ub_f32_w = tla.tile_view(ub_f32, tla.make_shape(128), tla.make_coord(0))

        # 省略 params，连续载入
        value = ub_f32_one.load()
        ub_f32_one.store(value)
        # 写明连续载入
        value = ub_f32_one.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_NORM))
        ub_f32_one.store(value)
        # b32 广播
        value = ub_f32_one.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32))
        ub_f32_one.store(value)
        # b32 解包
        value = ub_f32_one.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B32))
        ub_f32_one.store(value)
        # b32 扩成字节
        value = ub_f32_one.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_E2B_B32))
        ub_f32_one.store(value)
        # 按块复制
        value = ub_f32_one.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BLK))
        ub_f32_one.store(value)
        # b32 解交织，得到两个向量
        even, odd = ub_f32_w.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B32))
        ub_f32_w.store((even, odd), tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_INTLV_B32))

        # 连续载入，然后推进窗口
        value, nxt = ub_f32_one.load(
            tla.params.NormalLoadParams(
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
                post_update_stride=64,
            )
        )
        ub_f32_one.store(value)

        # b32 解交织，得到两个向量，并推进窗口
        pair, nxt = ub_f32_w.load(
            tla.params.NormalLoadParams(
                load_dist=tla.params.LoadDist.DIST_DINTLV_B32,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
                post_update_stride=128,
            )
        )
        even, odd = pair
        ub_f32_w.store((even, odd), tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_INTLV_B32))
```

Float16 分配长度 256，共 512 字节。单寄存器分布读长度 128 的窗口。下采样和解交织读长度 256 的窗口。载入结果写回对应窗口。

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

        # b16 广播
        value = ub_f16_one.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B16))
        ub_f16_one.store(value, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_NORM_B16))
        # b16 上采样
        value = ub_f16_one.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_US_B16))
        ub_f16_one.store(value, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_NORM_B16))
        # b16 下采样
        value = ub_f16_w.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DS_B16))
        ub_f16_one.store(value, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_NORM_B16))
        # b16 解包
        value = ub_f16_one.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16))
        ub_f16_one.store(value, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_NORM_B16))
        # b16 扩成字节
        value = ub_f16_one.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_E2B_B16))
        ub_f16_one.store(value, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_NORM_B16))
        # b16 解交织，得到两个向量
        even, odd = ub_f16_w.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B16))
        ub_f16_w.store((even, odd), tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_INTLV_B16))
```

Int64 窗口长度 64，单位步长，坐标 0。`length=tla.arch.VLx2` 一次读满两个 VL。省略步长时按这 64 个元素推进。载入结果带 64 lane 掩码写回同一窗口。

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
        ub_i64_w.store(pair, tla.params.NormalStoreParams(), mask=keep)

        # Int64 双 VL 连续载入，然后按窗口推进
        pair, nxt = ub_i64_w.load(
            tla.params.NormalLoadParams(
                length=tla.arch.VLx2,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
            )
        )
        ub_i64_w.store(pair, tla.params.NormalStoreParams(), mask=keep)
```

UInt8 分配长度 512，共 512 字节，起点按 32 字节对齐。单寄存器分布读长度 256 的窗口。下采样和解交织读长度 512 的窗口。载入结果写回对应窗口。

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
    with tla.vec.func(mode="simd"):
        ub_u8_one = tla.tile_view(ub_u8, tla.make_shape(256), tla.make_coord(0))
        ub_u8_w = tla.tile_view(ub_u8, tla.make_shape(512), tla.make_coord(0))

        # b8 广播
        value = ub_u8_one.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B8))
        ub_u8_one.store(value, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_NORM_B8))
        # b8 上采样
        value = ub_u8_one.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_US_B8))
        ub_u8_one.store(value, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_NORM_B8))
        # b8 下采样
        value = ub_u8_w.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DS_B8))
        ub_u8_one.store(value, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_NORM_B8))
        # b8 解包
        value = ub_u8_one.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B8))
        ub_u8_one.store(value, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_NORM_B8))
        # b8 四倍解包
        value = ub_u8_one.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK4_B8))
        ub_u8_one.store(value, tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_NORM_B8))
        # b8 解交织，得到两个向量
        even, odd = ub_u8_w.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B8))
        ub_u8_w.store((even, odd), tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_INTLV_B8))
```

---

[数据搬运](index.md)
