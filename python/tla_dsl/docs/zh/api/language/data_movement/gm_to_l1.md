---
nav_order: 31
---

# GM到L1数据搬运（tla.copy）

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

[数据搬运](index.md)

API：`tla.copy`

## 函数原型

```python
tla.copy(dst: Tensor, src: Tensor, params: CopyParams | None = None, *, scale: Tensor | None = None, cache_policy: CachePolicy | None = None) -> None
```

公共说明和约束见 [tla.copy](index.md#tla-copy)。本页只写 **GM->L1** 相关说明。

## 功能说明

把 GM 上的一块矩阵或一条一维向量拷进 L1，供后续 L1->L0 或 L1->biasbuf 使用。一维 `VectorLayout` 可以在最内维左右填充。行主序目的用 `zN`，列主序目的用 `nZ`，搬运时会按分形重排；GM 上已经按 `zN` / `nZ` 排好的缓冲区则整块搬走、不再重排。`f8e8m0` 共享指数不走这里，见 [GM->L1（MX scale）](gm_to_l1_mx.md)。

## 参数

- `dst`（`Tensor`，必填）：L1 tile。
- `src`（`Tensor`，必填）：GM tile。
- `params`（位置参数，默认省略）：矩阵拷贝省略。一维 `VectorLayout` 左右填充时取 `tla.params.CopyPadParams`。省略时各字段取下表默认值。字段见下表「tla.params.CopyPadParams」。
- `scale`（仅关键字）：省略。
- `cache_policy`（仅关键字，默认省略）：可选，打在 GM 源上。取值为 `tla.params.CachePolicy.NORMAL` 或 `tla.params.CachePolicy.DISABLE`。

### 字段

表：`tla.params.CopyPadParams`

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `left_padding` | 编译期 `int`，或运行期整型 / index SSA | `0` | 最内维左侧填充的元素个数。不得为 `bool` / `tla.Bool` / `i1`。仅用于本页「支持表」的「一维向量左右填充」。 |
| `right_padding` | 同 `left_padding` | `0` | 最内维右侧填充的元素个数。 |
| `padding_value` | 按源元素 dtype，见「约束」 | `0` | 填充区写入值。`0` 为零填充。 |

## 约束

- Ascend 950 上，两个逻辑秩为 3 的视图 `(B, M, N)` 启用批量 GM->L1 布局转换。`f8e4m3fn` 和 `f8e5m2` 支持 RowMajor->zN 和 ColumnMajor->nZ。`f8e8m0` 的四条 GM MX scale 通路见 [MX scale 小节](gm_to_l1_mx.md)。批次数取自 `origin_shape[0]`，源、目的矩阵间距分别取各自 layout 的首维 stride，以元素为单位；内部矩阵 stride 保持二维语义。两端逻辑 extent 必须一致，包括运行时值。批次数或矩阵 extent 为零时不发起 DMA。其他三维 layout/dtype 组合在编译期报错，不回退到二维拷贝。
- 批量拷贝要求 `params=None`、`scale=None`，批次数为 0～65535，目的批次 stride 为正、按 32 字节对齐且不超过 65535 个 32 字节块。运行时几何参数须满足相同约束。调用方提供足够底层存储，并保证目的矩阵互不重叠；允许交错 NZ 布局。
- `GM`->`L1` 连续平铺用 rank-1 `VectorLayout`（见本页「支持表」）。左右填充只加在这一维上，dtype 见本页「支持表」的「一维向量左右填充」。矩阵拷贝省略 `params`。
- 填充的侧边计数不得为 bool / `tla.Bool` / i1。静态侧边须满足填充字节 ≤ 32。两端 extent 都是静态时，目的最内维 ≥ 源最内维 + `left_padding` + `right_padding`。
- 静态 `padding_value` 按源元素 dtype 传入。`i1` 使用 `bool` 或 `tla.Bool`，整数类型使用裸 `int` 或同类型 Numeric，`f16`、`bf16`、`f32` 和 `f64` 使用裸 `float` 或同类型 Numeric。`hif8` 传入整数，取低 8 位作为填充字节。
- 运行期 `padding_value` 接受整型或 `index` 值，其二进制位按源元素 dtype 解释。`i1` 的填充值必须是静态值。
- `i64`、`u64` 和 `f64` 只支持零填充。静态填充值须为 `0`，传入运行期值时后端始终填 `0`。
- **预打包 `GM` tile：** 已按分形顺序存放的缓冲区可用 `zN` 或转置排布的 `nZ` tag 描述，并拷贝到相同布局的 L1 tile，不再重排数据。GM 源 tag 仅使用对齐的 `zN` / `nZ`；M 轴紧凑存储的 `zNUnAlign` 用于 UB->L1，GM 端的 `zNUnAlign` 则表示供 `tla.experimental.img2col` 使用的 NC1HWC0 特征图。两端容量均须覆盖 Padding：`zN` 为 `ceil(M/16) * 16` 行，`nZ` 为 `ceil(M/C0) * C0` 行、`ceil(N/16) * 16` 列；搬运以完整分形为单位，最后一个行组也会完整搬运。

## 支持表

表：矩阵与向量拷贝

| `src_addr` | `src_layout` | `dst_addr` | `dst_layout` | `dtypes` |
|----------|------------|----------|------------|--------|
|`gm`|`RowMajor`|`l1`|`zN`|`f32`,`f16`,`bf16`,`i8`,`i1`,`hif8`,`i16`,`i32`,`u8`,`u16`,`u32`,`f8e4m3fn`,`f8e5m2`,`f4e2m1`,`f4e1m2`|
|`gm`|`ColumnMajor`|`l1`|`nZ`|`f32`,`f16`,`bf16`,`i8`,`i1`,`hif8`,`i16`,`i32`,`u8`,`u16`,`u32`,`f8e4m3fn`,`f8e5m2`,`f4e2m1`,`f4e1m2`|
|`gm`|`zN`|`l1`|`zN`|`f32`,`f16`,`bf16`,`i8`,`i16`,`i32`,`u8`,`u16`,`u32`,`i1`,`hif8`,`f8e4m3fn`,`f8e5m2`,`f4e2m1`,`f4e1m2`|
|`gm`|`nZ`|`l1`|`nZ`|`f32`,`f16`,`bf16`,`i8`,`i16`,`i32`,`u8`,`u16`,`u32`,`i1`,`hif8`,`f8e4m3fn`,`f8e5m2`,`f4e2m1`,`f4e1m2`|
|`gm`|`zNUnAlign`|`l1`|`zNUnAlign`|`f16`,`bf16`,`f32`,`i32`,`u32`,`i8`,`u8`,`hif8`,`f8e4m3fn`,`f8e5m2`|
|`gm`|`VectorLayout`|`l1`|`VectorLayout`|`f32`,`f16`,`bf16`,`i8`,`i1`,`i16`,`i32`,`i64`,`u8`,`u16`,`u32`,`u64`,`f64`,`f8e4m3fn`,`f8e5m2`,`hif8`|

表：一维向量左右填充

| `src_addr` | `src_layout` | `dst_addr` | `dst_layout` | `dtypes` |
|----------|------------|----------|------------|--------|
|`gm`|`VectorLayout`|`l1`|`VectorLayout`|`f32`,`f16`,`bf16`,`i32`,`u32`,`i16`,`u16`,`i8`,`u8`,`i1`,`i64`,`u64`,`f64`,`hif8`|

## 调用示例

16×32 的 Float16。行主序 GM 用行距 32，目的 L1 用 `zN`。列主序 GM 的列步长是 1、行步长是 16，目的 L1 用 `nZ`。矩阵拷贝省略 `params`。示例里带 `_addr` 的名字是 kernel 收到的地址。

```python
with tla.cube():
    # Float16，行主序 -> zN
    gm_row = tla.make_tensor(
        tla.make_ptr(tla.Float16, gm_row_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(16, 32),
            tla.make_stride(32, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    l1_zn = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    tla.copy(l1_zn, gm_row)
    # 不经 L2
    tla.copy(l1_zn, gm_row, cache_policy=tla.params.CachePolicy.DISABLE)
    # 经 L2
    tla.copy(l1_zn, gm_row, cache_policy=tla.params.CachePolicy.NORMAL)

    # Float16，列主序 -> nZ
    gm_col = tla.make_tensor(
        tla.make_ptr(tla.Float16, gm_col_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(16, 32),
            tla.make_stride(1, 16),
            layoutTag=tla.arch.ColumnMajor,
        ),
    )
    l1_nz = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.nZ),
    )
    tla.copy(l1_nz, gm_col)
```

批量两端逻辑形状都是 `(2, 16, 16)`。8 位元素的 C0 是 32，所以每批 L1 按 16×32 分配。`f8e4m3fn` 走 RowMajor->`zN`，`f8e5m2` 走 ColumnMajor->`nZ`。省略 `params` 与 `scale`。

```python
with tla.cube():
    # 批量：Float8E4M3FN，行主序 -> zN
    gm_batch_row = tla.make_tensor(
        tla.make_ptr(tla.Float8E4M3FN, gm_batch_row_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(2, 16, 16),
            tla.make_stride(256, 16, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    l1_batch_zn = tla.make_tensor(
        tla.allocate(2 * 16 * 32, tla.Float8E4M3FN, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((2, 16, 16), tla.Float8E4M3FN, tla.arch.zN),
    )
    tla.copy(l1_batch_zn, gm_batch_row)

    # 批量：Float8E5M2，列主序 -> nZ
    gm_batch_col = tla.make_tensor(
        tla.make_ptr(tla.Float8E5M2, gm_batch_col_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(2, 16, 16),
            tla.make_stride(256, 1, 16),
            layoutTag=tla.arch.ColumnMajor,
        ),
    )
    l1_batch_nz = tla.make_tensor(
        tla.allocate(2 * 16 * 32, tla.Float8E5M2, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((2, 16, 16), tla.Float8E5M2, tla.arch.nZ),
    )
    tla.copy(l1_batch_nz, gm_batch_col)
```

GM 上已经按分形排好时，两端用同一个 `zN` 或 `nZ`。GM 上的 `zNUnAlign` 是给 `img2col` 的 NC1HWC0，两端用同一个 tag。这里是 12×16 的 Float16。

```python
with tla.cube():
    # Float16，两端都是zN
    gm_zn = tla.make_tensor(
        tla.make_ptr(tla.Float16, gm_zn_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    l1_zn = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    tla.copy(l1_zn, gm_zn)

    # Float16，两端都是nZ
    gm_nz = tla.make_tensor(
        tla.make_ptr(tla.Float16, gm_nz_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.nZ),
    )
    l1_nz = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.nZ),
    )
    tla.copy(l1_nz, gm_nz)

    # Float16，两端都是zNUnAlign
    gm_unalign = tla.make_tensor(
        tla.make_ptr(tla.Float16, gm_unalign_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout_with_tag((12, 16), tla.Float16, tla.arch.zNUnAlign),
    )
    l1_unalign = tla.make_tensor(
        tla.allocate(12 * 16, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((12, 16), tla.Float16, tla.arch.zNUnAlign),
    )
    tla.copy(l1_unalign, gm_unalign)
```

一维向量两端都是 `VectorLayout`，长度相同。左右填充只加在这一维上：源 16 个元素，左右各 1 个，目的长度是 18。Float32 的填充值是 `float`，两侧填充共 8 字节。Int8 的填充值是 `int`，只填左侧 1 字节，目的长度是 17。

```python
with tla.cube():
    # Float32，两端都是一维向量
    gm_f32 = tla.make_tensor(
        tla.make_ptr(tla.Float32, gm_f32_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(16),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    l1_f32 = tla.make_tensor(
        tla.allocate(16, tla.Float32, tla.AddressSpace.l1, 32),
        tla.make_layout(
            tla.make_shape(16),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    tla.copy(l1_f32, gm_f32)

    # Float32 向量：左右各填 1 个
    l1_f32_pad = tla.make_tensor(
        tla.allocate(18, tla.Float32, tla.AddressSpace.l1, 32),
        tla.make_layout(
            tla.make_shape(18),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    tla.copy(l1_f32_pad, gm_f32, tla.params.CopyPadParams(left_padding=1, right_padding=1, padding_value=0.0))

    # Int8：整数只填左侧
    gm_i8 = tla.make_tensor(
        tla.make_ptr(tla.Int8, gm_i8_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(16),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    l1_i8_pad = tla.make_tensor(
        tla.allocate(17, tla.Int8, tla.AddressSpace.l1, 32),
        tla.make_layout(
            tla.make_shape(17),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    tla.copy(l1_i8_pad, gm_i8, tla.params.CopyPadParams(left_padding=1, right_padding=0, padding_value=0))
```

`i1` 的填充值必须是静态 `bool`。`hif8` 传入整数，取低 8 位。`f64` 只允许填 `0.0`；一个 Float64 是 8 字节，左右各填 1 个是 16 字节，源 4 个元素，目的 6 个。

```python
with tla.cube():
    # i1：静态 bool，只填左侧
    gm_i1 = tla.make_tensor(
        tla.make_ptr(tla.Bool, gm_i1_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(16),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    l1_i1 = tla.make_tensor(
        tla.allocate(17, tla.Bool, tla.AddressSpace.l1, 32),
        tla.make_layout(
            tla.make_shape(17),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    tla.copy(l1_i1, gm_i1, tla.params.CopyPadParams(left_padding=1, right_padding=0, padding_value=False))

    # hif8：整数取低 8 位，只填右侧
    gm_hif8 = tla.make_tensor(
        tla.make_ptr(tla.HiFloat8, gm_hif8_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(16),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    l1_hif8 = tla.make_tensor(
        tla.allocate(17, tla.HiFloat8, tla.AddressSpace.l1, 32),
        tla.make_layout(
            tla.make_shape(17),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    tla.copy(l1_hif8, gm_hif8, tla.params.CopyPadParams(left_padding=0, right_padding=1, padding_value=0))

    # f64：只填 0.0，左右各 1 个
    gm_f64 = tla.make_tensor(
        tla.make_ptr(tla.Float64, gm_f64_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(4),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    l1_f64 = tla.make_tensor(
        tla.allocate(6, tla.Float64, tla.AddressSpace.l1, 32),
        tla.make_layout(
            tla.make_shape(6),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    tla.copy(l1_f64, gm_f64, tla.params.CopyPadParams(left_padding=1, right_padding=1, padding_value=0.0))
```

---

[数据搬运](index.md)
