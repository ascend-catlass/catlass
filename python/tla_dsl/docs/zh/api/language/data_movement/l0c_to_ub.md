---
nav_order: 38
---

# L0C到UB数据搬运（tla.copy）

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

[数据搬运](index.md)

API：`tla.copy`

## 函数原型

```python
tla.copy(dst: Tensor, src: Tensor, params: CopyParams | None = None, *, scale: Tensor | None = None, cache_policy: CachePolicy | None = None) -> None
```

公共说明和约束见 [tla.copy](index.md#tla-copy)。本页只写 **L0C->UB** 相关说明。

## 功能说明

把 L0C 里的累加结果经 Fixpipe 写到 UB。

```text
累加值 -> 可选量化 -> 可选 ReLU -> 写出
```

1 字节目的会把写出维向上取整到 32 个元素。行距必须盖住这段尾巴，否则多写的元素会踩到下一行。

```text
写出维下标   0 .......... 31 | 32 ...
1 字节目的   [ 不足 32 也写出到这里 ]
```

`NO_QUANT` 也包含纯类型转换，例如 `f32`->`f16`。是否沿 M/N 拆分由 `l0c2ub_mode` 决定，对应本页「支持表」的 `split_mode` 列。

## 参数

- `dst`（`Tensor`，必填）：UB tile。
- `src`（`Tensor`，必填）：L0C tile。
- `params`（位置参数，默认省略）：省略，或 `tla.params.CopyL0C2DstParams`。省略时各字段取下表默认值。字段见下表「tla.params.CopyL0C2DstParams」。
- `scale`（仅关键字）：省略。
- `cache_policy`（仅关键字）：省略。目的不是 GM。

### 字段

表：`tla.params.CopyL0C2DstParams`

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `unit_flag` | `int` | `0` | 编译期标志，只允许 `{0, 0b11}`。取值见下表「unit_flag」。`tla.mmad` / `tla.mmad_mx` 的 `unit_flag` 还允许 `0b10`。 |
| `relu_enable` | `bool` | `False` | 量化之后做 ReLU。仅当本页「支持表」该行 `relu=True`。`split` 行不能开启。 |
| `quant_mode` | `tla.params.QuantMode` | `NO_QUANT` | 取值见下表「quant_mode」。`split` 时仅接受 `NO_QUANT`，且不能做纯类型转换。 |
| `quant_scale` | `float \| tla.Float32 \| None` | `None` | 仅当 `quant_mode` 为 `PER_TENSOR` 时必填。Python `float` 或运行期 `tla.Float32`。 |
| `quant_offset` | `int \| tla.Int32 \| None` | `None` | 仅当 `quant_mode` 为 `PER_TENSOR` 时有效。有符号 9bit，范围 `[-256, 255]`。静态 `int` 由前端检查；运行期越界在 Fixpipe 编码中按 9bit 截断。设置后目的元素类型须为 `i8` 或 `u8`。 |
| `quant_tensor` | `Tensor \| None` | `None` | 仅当 `quant_mode` 为 `PER_CHANNEL` 时必填。反量化参数 tile。 |
| `l0c2ub_mode` | `tla.params.L0C2UBMode` | `NO_SPLIT_VEC_0` | 取值见下表「l0c2ub_mode」。 |
| `atomic_mode` | `tla.params.AtomicMode` | `NONE` | 本通路仅接受默认值 `NONE`：不做原子运算。 |

表：unit_flag

| 取值 | 含义 |
|---|---|
| `0` | 不开启 unit flag。这次搬出不参与 Fixpipe 与 `tla.mmad` 或 `tla.mmad_mx` 的单元标志握手。L0C 的读写顺序由调用方通过流水同步保证。 |
| `0b11` | 开启 unit flag。Fixpipe 读完 L0C 后关闭单元标志，后续的 `tla.mmad` 或 `tla.mmad_mx` 可以再写入这块 L0C。这次搬出须与写出这块 L0C 的 `tla.mmad` 或 `tla.mmad_mx` 同时开启：沿 K 累加时，前几次调用用 `0b10`，最后一次调用和这次搬出用 `0b11`。 |

表：quant_mode

| 取值 | 含义 |
|---|---|
| `NO_QUANT` | 不做随路量化。仍可做本页「支持表」允许的纯类型转换。`split` 行没有这些转换。 |
| `PER_TENSOR` | 整个 tile 共用一个 `quant_scale`，可选 `quant_offset`。 |
| `PER_CHANNEL` | 每个输出通道一个参数，放在 `quant_tensor`。 |

表：l0c2ub_mode

| 取值 | 支持表里的 `split_mode` | 含义 |
|---|---|---|
| `NO_SPLIT_VEC_0` | `nosplit` | 不拆，vector slot 0 |
| `NO_SPLIT_VEC_1` | `nosplit` | 不拆，vector slot 1 |
| `SPLIT_M` | `split` | 沿 M 拆 |
| `SPLIT_N` | `split` | 沿 N 拆 |

`L0Clayout`（NZ）目的的 `SPLIT_M` 与 `SPLIT_N` 在支持表中各占一行，以模式名直接列出。

## 约束

- 目的为 `(ub, ColumnMajor)` 时仅支持 `nosplit`。
- `split` 模式下禁用任何 quant_mode/relu，也不做纯 cast，仅允许 `f32`->`f32` 与 `i32`->`i32`。
- 原生 NZ 写出的 L0C 源和 UB 目的均采用 `L0Clayout`，支持 `nosplit`、`SPLIT_M` 或 `SPLIT_N`。两个拷贝操作数均描述紧凑的静态 `(M, N)` tile，坐标均为零，元素类型同为 `f32` 或同为 `i32`，不做量化也不开 ReLU。两个维度均为正数，且满足 `M <= 65535` 和 `N <= 4095`。`SPLIT_M` 要求 `M % 32 == 0`：每个 AIV 为 `(M/2, N)` 预留空间，并以 16×16 分形块接收对应的一半行。块内每行连续存放 16 列，列块步长为 `(M/2) * 16` 个元素。FIX 完成后，在本地 UB tile 上构造紧凑的 `(M/2, N)` `L0Clayout` 视图。`SPLIT_N` 要求 `N % 32 == 0`：每个 AIV 为 `(M, N/2)` 预留空间，并接收连续的一半分形列，列块步长为 `M * 16` 个元素。FIX 完成后，在本地 UB tile 上构造紧凑的 `(M, N/2)` `L0Clayout` 视图。`nosplit` 要求 `M % 16 == 0` 和 `N % 16 == 0`：由 `NO_SPLIT_VEC_0` 或 `NO_SPLIT_VEC_1` 选中的 AIV 为整个 `(M, N)` 预留空间。使用跨核标志保证 AIV 在 FIX 完成后读取。
- `relu_enable=True` 仅当本页「支持表」该行 `relu=True`。`NO_QUANT` 含纯数据类型转换，如 `f32`->`f16`、`f32`->`bf16`；`split` 行没有这些转换。
- 1-byte 目的（`i8`/`u8`/`f8e4m3fn`/`hif8`）：Fixpipe 不论 `unit_flag` 都会把写出维（RowMajor 的 `N` / ColumnMajor 的 `M`）按块长上取整到 32 元素。静态 UB 行距须 `>= RoundUp(写出维, 32)`（RowMajor 的 `stride0`，ColumnMajor 的 `stride1`），否则多写部分会踩到下一行或越界。首选把写出维本身对齐到 32。若 `unit_flag != 0`，mmad 仍按 16 计分形，静态写出维未对齐还会挂死，前端因此要求 `N % 32 == 0`（RowMajor）或 `M % 32 == 0`（ColumnMajor）。`unit_flag=0` 只消除挂死，行距仍须覆盖 RoundUp 写出（且 mmad 须改走 flag 同步）。动态 shape/stride 不做该静态校验（调用方约定）。
- PER_CHANNEL 反量化参数（`tla.params.CopyL0C2DstParams.quant_tensor`）为位于 `L1` 地址空间的 rank-1 `VectorLayout` tile，元素类型 `u64`、单位 stride。每个元素携带一个输出通道内全部元素共享的反量化参数，因此长度须与目的 tile 通道数精确一致（`tile_view` 裁剪后的 `originShape[1]`）。两侧长度均为静态时不相等即编译报错。
- `atomic_mode` 仅接受默认值 `NONE`。
- `@tla.kernel(core_ratio=tla.arch.C1V1)`（Ascend 950 CV 1:1）下拒绝 `L0C`->`UB` 与 `L1`->`UB`。`L0C`->`UB` 改为经 `GM` 搬运，先 [L0C->GM](l0c_to_gm.md)，再 [GM->UB](gm_to_ub.md)。

## 支持表

| `dst` | `dst_layout` | `split_mode` | `quant_mode` | `relu` | `src_dtype`:`dst_dtype` |
|-----|------------|------------|------------|------|-----------------------|
|`ub`|`RowMajor`|`nosplit`|`NO_QUANT`|`False`|`f32`: `f32`,`f16`,`bf16`<br>`i32`: `i32`|
|`ub`|`RowMajor`|`split`|`NO_QUANT`|`False`|`f32`: `f32`<br>`i32`: `i32`|
|`ub`|`L0Clayout`|`nosplit`|`NO_QUANT`|`False`|`f32`: `f32`<br>`i32`: `i32`|
|`ub`|`L0Clayout`|`SPLIT_M`|`NO_QUANT`|`False`|`f32`: `f32`<br>`i32`: `i32`|
|`ub`|`L0Clayout`|`SPLIT_N`|`NO_QUANT`|`False`|`f32`: `f32`<br>`i32`: `i32`|
|`ub`|`ColumnMajor`|`nosplit`|`NO_QUANT`|`False`|`f32`: `f32`,`f16`,`bf16`<br>`i32`: `i32`|
|`ub`|`RowMajor`|`nosplit`|`NO_QUANT`|`True`|`f32`: `f32`,`f16`,`bf16`<br>`i32`: `i32`|
|`ub`|`ColumnMajor`|`nosplit`|`NO_QUANT`|`True`|`f32`: `f32`,`f16`,`bf16`<br>`i32`: `i32`|
|`ub`|`RowMajor`|`nosplit`|`PER_TENSOR`|`False`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`ub`|`RowMajor`|`nosplit`|`PER_TENSOR`|`True`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`ub`|`ColumnMajor`|`nosplit`|`PER_TENSOR`|`False`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`ub`|`ColumnMajor`|`nosplit`|`PER_TENSOR`|`True`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`ub`|`RowMajor`|`nosplit`|`PER_CHANNEL`|`False`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`ub`|`RowMajor`|`nosplit`|`PER_CHANNEL`|`True`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`ub`|`ColumnMajor`|`nosplit`|`PER_CHANNEL`|`False`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`ub`|`ColumnMajor`|`nosplit`|`PER_CHANNEL`|`True`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|

## 调用示例

行主序 UB 是 16×32 的 Float32，行距 32。四种 `l0c2ub_mode` 用同一块 UB。列主序 UB 的列步长是 1、行步长是 16，只走不拆分。

```python
with tla.cube():
    l0_c = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float32, tla.AddressSpace.l0c, 1024),
        tla.make_layout_with_tag((16, 32), tla.Float32, tla.arch.L0Clayout),
    )
    ub_f32 = tla.make_tensor(
        tla.allocate(512, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(16, 32),
            tla.make_stride(32, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    ub_col = tla.make_tensor(
        tla.allocate(512, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(16, 32),
            tla.make_stride(1, 16),
            layoutTag=tla.arch.ColumnMajor,
        ),
    )

    # 不拆分，进向量核 0
    tla.copy(ub_f32, l0_c, tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0))
    # 不拆分，进向量核 1
    tla.copy(ub_f32, l0_c, tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1))
    # 按 M 拆分
    tla.copy(ub_f32, l0_c, tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M))
    # 按 N 拆分
    tla.copy(ub_f32, l0_c, tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_N))
    # 列主序，不拆分，进向量核 0
    tla.copy(ub_col, l0_c, tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0))
```

不拆分时，同一块 Float32 累加器可以写到 16×32 的 Float16 或 BFloat16 行主序 UB。`unit_flag=0b11` 与 `relu_enable=True` 打在 Float32 UB 上。

```python
with tla.cube():
    l0_c = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float32, tla.AddressSpace.l0c, 1024),
        tla.make_layout_with_tag((16, 32), tla.Float32, tla.arch.L0Clayout),
    )
    ub_f32 = tla.make_tensor(
        tla.allocate(512, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(16, 32),
            tla.make_stride(32, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    ub_f16 = tla.make_tensor(
        tla.allocate(512, tla.Float16, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(16, 32),
            tla.make_stride(32, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    ub_bf16 = tla.make_tensor(
        tla.allocate(512, tla.BFloat16, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(16, 32),
            tla.make_stride(32, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )

    # Float32 写成 Float16
    tla.copy(ub_f16, l0_c)
    # Float32 写成 BFloat16
    tla.copy(ub_bf16, l0_c)
    # unit_flag = 0b11
    tla.copy(ub_f32, l0_c, tla.params.CopyL0C2DstParams(unit_flag=0b11))
    # 做 ReLU
    tla.copy(ub_f32, l0_c, tla.params.CopyL0C2DstParams(relu_enable=True))
```

`PER_TENSOR` 的 Float32 目的只传 `quant_scale`。`quant_offset` 配 16×32 的 Int8 UB。`PER_CHANNEL` 的 `quant_tensor` 是 L1 上 32 个 `UInt64`。

```python
with tla.cube():
    l0_c = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float32, tla.AddressSpace.l0c, 1024),
        tla.make_layout_with_tag((16, 32), tla.Float32, tla.arch.L0Clayout),
    )
    ub_f32 = tla.make_tensor(
        tla.allocate(512, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(16, 32),
            tla.make_stride(32, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    ub_i8 = tla.make_tensor(
        tla.allocate(512, tla.Int8, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(16, 32),
            tla.make_stride(32, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    quant = tla.make_tensor(
        tla.allocate(32, tla.UInt64, tla.AddressSpace.l1, 32),
        tla.make_layout(
            tla.make_shape(32),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )

    # PER_TENSOR，量化之后做 ReLU
    tla.copy(
        ub_f32,
        l0_c,
        tla.params.CopyL0C2DstParams(
            quant_mode=tla.params.QuantMode.PER_TENSOR,
            quant_scale=0.5,
            relu_enable=True,
        ),
    )

    # PER_TENSOR，目的是 Int8，带 quant_offset
    tla.copy(
        ub_i8,
        l0_c,
        tla.params.CopyL0C2DstParams(
            quant_mode=tla.params.QuantMode.PER_TENSOR,
            quant_scale=0.5,
            quant_offset=0,
        ),
    )

    # PER_CHANNEL，scale 向量长度等于 N
    tla.copy(
        ub_f32,
        l0_c,
        tla.params.CopyL0C2DstParams(
            quant_mode=tla.params.QuantMode.PER_CHANNEL,
            quant_tensor=quant,
        ),
    )
```

---

[数据搬运](index.md)
