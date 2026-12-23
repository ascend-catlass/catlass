---
nav_order: 36
---

# L0C到GM数据搬运（tla.copy）

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

[数据搬运](index.md)

API：`tla.copy`

## 函数原型

```python
tla.copy(dst: Tensor, src: Tensor, params: CopyParams | None = None, *, scale: Tensor | None = None, cache_policy: CachePolicy | None = None) -> None
```

公共说明和约束见 [tla.copy](index.md#tla-copy)。本页只写 **L0C->GM** 相关说明。

## 功能说明

把 L0C 里的累加结果经 Fixpipe 写到 GM。`NO_QUANT` 也包含纯类型转换，例如 `f32`->`f16`。本页可以设 `atomic_mode`。

```text
累加值 -> 可选乘 scale -> 可选 ReLU -> 可选加 offset -> 与 GM 旧值做原子运算 -> 写出
```

`l0c2ub_mode` 保持默认。沿 M/N 拆分在 [L0C->UB](l0c_to_ub.md)。

## 参数

- `dst`（`Tensor`，必填）：GM tile。
- `src`（`Tensor`，必填）：L0C tile。
- `params`（位置参数，默认省略）：省略，或 `tla.params.CopyL0C2DstParams`。省略时各字段取下表默认值。字段见下表「tla.params.CopyL0C2DstParams」。
- `scale`（仅关键字）：省略。
- `cache_policy`（仅关键字，默认省略）：可选，打在 GM 目的上。取值为 `tla.params.CachePolicy.NORMAL` 或 `tla.params.CachePolicy.DISABLE`。

### 字段

表：`tla.params.CopyL0C2DstParams`

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `unit_flag` | `int` | `0` | 编译期标志，只允许 `{0, 0b11}`。取值见下表「unit_flag」。`tla.mmad` / `tla.mmad_mx` 的 `unit_flag` 还允许 `0b10`。 |
| `relu_enable` | `bool` | `False` | 对乘完 scale 的值做 ReLU，在加 offset 之前。仅当本页「支持表」该行 `relu=True`。 |
| `quant_mode` | `tla.params.QuantMode` | `NO_QUANT` | 取值见下表「quant_mode」。 |
| `quant_scale` | `float \| tla.Float32 \| None` | `None` | 仅当 `quant_mode` 为 `PER_TENSOR` 时必填。Python `float` 或运行期 `tla.Float32`。 |
| `quant_offset` | `int \| tla.Int32 \| None` | `None` | 仅当 `quant_mode` 为 `PER_TENSOR` 时有效。有符号 9bit，范围 `[-256, 255]`。静态 `int` 由前端检查；运行期越界在 Fixpipe 编码中按 9bit 截断。设置后目的元素类型须为 `i8` 或 `u8`。 |
| `quant_tensor` | `Tensor \| None` | `None` | 仅当 `quant_mode` 为 `PER_CHANNEL` 时必填。反量化参数 tile。 |
| `l0c2ub_mode` | `tla.params.L0C2UBMode` | `NO_SPLIT_VEC_0` | 本通路仅接受该默认值：不拆分，vector slot 0。 |
| `atomic_mode` | `tla.params.AtomicMode` | `NONE` | 在转换和量化（scale、ReLU、offset）之后与 GM 旧值做原子运算。编译器开关原子，不需要 `tla.arch.set_ctrl`。取值见下表「atomic_mode」。 |

表：unit_flag

| 取值 | 含义 |
|---|---|
| `0` | 不开启 unit flag。这次搬出不参与 Fixpipe 与 `tla.mmad` 或 `tla.mmad_mx` 的单元标志握手。L0C 的读写顺序由调用方通过流水同步保证。 |
| `0b11` | 开启 unit flag。Fixpipe 读完 L0C 后关闭单元标志，后续的 `tla.mmad` 或 `tla.mmad_mx` 可以再写入这块 L0C。这次搬出须与写出这块 L0C 的 `tla.mmad` 或 `tla.mmad_mx` 同时开启：沿 K 累加时，前几次调用用 `0b10`，最后一次调用和这次搬出用 `0b11`。 |

表：quant_mode

| 取值 | 含义 |
|---|---|
| `NO_QUANT` | 不做随路量化。仍可做本页「支持表」允许的纯类型转换。 |
| `PER_TENSOR` | 整个 tile 共用一个 `quant_scale`，可选 `quant_offset`。 |
| `PER_CHANNEL` | 每个输出通道一个参数，放在 `quant_tensor`。 |

表：atomic_mode

| 取值 | 含义 |
|---|---|
| `NONE` | 不修改 CTRL，沿用当前原子状态。Kernel 入口原子关闭，此前未开启原子时即为覆盖写。若此前经 `tla.arch.set_ctrl` 开启原子，`NONE` 或省略 `params` 仍沿用该状态。恢复覆盖写须将 `atomic_format` 设为 `AtomicFormat.DISABLED`。 |
| `ADD` | 与 GM 旧值原子加。编译器在这次搬运前后开关原子。 |
| `MAX` | 与 GM 旧值原子取最大。开关方式同 `ADD`。 |
| `MIN` | 与 GM 旧值原子取最小。开关方式同 `ADD`。 |

原子写回支持的 GM 元素类型：`i8`、`i16`、`i32`、`f16`、`bf16`、`f32`。L0C 搬出的值先做所选的类型转换、量化或 ReLU，再参与原子运算。

## 约束

- 链路为 (l0c acc) -> 乘 scale（可选）-> relu（可选）-> 加 offset（可选）-> 写出到 GM。ReLU 作用在乘完 scale 的值上、在加 offset 之前，所以 `relu_enable=True` 时若 `quant_offset` 为负，仍会写出负数。`relu_enable=True` 仅当本页「支持表」该行 `relu=True`。
- `NO_QUANT` 含纯数据类型转换，如 `f32`->`f16`、`f32`->`bf16`。
- 1 字节目的（`i8`/`u8`/`f8e4m3fn`/`hif8`）写到 GM 时，写出维不按 32 个元素向上取整。
- PER_CHANNEL 反量化参数（`tla.params.CopyL0C2DstParams.quant_tensor`）为位于 `L1` 地址空间的 rank-1 `VectorLayout` tile，元素类型 `u64`、单位 stride。每个元素携带一个输出通道内全部元素共享的反量化参数，因此长度须与目的 tile 通道数精确一致（`tile_view` 裁剪后的 `originShape[1]`）。两侧长度均为静态时不相等即编译报错。
- GM `zN` 目的按整列分形块写出：`f32` 输出走 channel split，需 `unit_flag = 0`；两种量化模式的目的类型仅到 `i8` / `u8`。两个拷贝操作数均描述紧凑的静态 `(M, N)` tile，坐标为零且形状一致，因此目的 tile 需在 kernel 内基于 GM 指针、以 `layoutTag=tla.arch.zN` 构造；`zN` 的 GM kernel 参数是动态的，会被拒绝。`N` 需为 8（`f32`）、16（`f16` / `bf16`）或 32（`i8` / `u8`）的倍数，且 `M <= 65535`、`N <= 4095`。per-channel 量化要求 `N <= 512`。
- `@tla.kernel(core_ratio=tla.arch.C1V1)` 下可以走本页。

## 支持表

| `dst` | `dst_layout` | `split_mode` | `quant_mode` | `relu` | `src_dtype`:`dst_dtype` |
|-----|------------|------------|------------|------|-----------------------|
|`gm`|`RowMajor`|`-`|`NO_QUANT`|`False`|`f32`: `f32`,`f16`,`bf16`<br>`i32`: `i32`|
|`gm`|`ColumnMajor`|`-`|`NO_QUANT`|`False`|`f32`: `f32`,`f16`,`bf16`<br>`i32`: `i32`|
|`gm`|`RowMajor`|`-`|`NO_QUANT`|`True`|`f32`: `f32`,`f16`,`bf16`<br>`i32`: `i32`|
|`gm`|`ColumnMajor`|`-`|`NO_QUANT`|`True`|`f32`: `f32`,`f16`,`bf16`<br>`i32`: `i32`|
|`gm`|`RowMajor`|`-`|`PER_TENSOR`|`False`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`gm`|`RowMajor`|`-`|`PER_TENSOR`|`True`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`gm`|`ColumnMajor`|`-`|`PER_TENSOR`|`False`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`gm`|`ColumnMajor`|`-`|`PER_TENSOR`|`True`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`gm`|`RowMajor`|`-`|`PER_CHANNEL`|`False`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`gm`|`RowMajor`|`-`|`PER_CHANNEL`|`True`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`gm`|`ColumnMajor`|`-`|`PER_CHANNEL`|`False`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`gm`|`ColumnMajor`|`-`|`PER_CHANNEL`|`True`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`gm`|`zN`|`-`|`NO_QUANT`|`False`|`f32`: `f32`,`f16`,`bf16`|
|`gm`|`zN`|`-`|`NO_QUANT`|`True`|`f32`: `f32`,`f16`,`bf16`|
|`gm`|`zN`|`-`|`PER_TENSOR`|`False`|`f32`: `i8`,`u8`<br>`i32`: `i8`,`u8`|
|`gm`|`zN`|`-`|`PER_TENSOR`|`True`|`f32`: `i8`,`u8`<br>`i32`: `i8`,`u8`|
|`gm`|`zN`|`-`|`PER_CHANNEL`|`False`|`f32`: `i8`,`u8`<br>`i32`: `i8`,`u8`|
|`gm`|`zN`|`-`|`PER_CHANNEL`|`True`|`f32`: `i8`,`u8`<br>`i32`: `i8`,`u8`|

## 调用示例

累加器是 16×32 的 Float32，`L0Clayout`。同行主序 GM 做覆盖写。目的换成 Float16 或 BFloat16 就是纯类型转换。列主序 GM 的列步长是 1、行步长是 16。`unit_flag` 取 `0` 或 `0b11`。L2 提示打在这块 GM 上。带 `_addr` 的名字是 kernel 收到的 GM 地址。

```python
with tla.cube():
    l0_c = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float32, tla.AddressSpace.l0c, 1024),
        tla.make_layout_with_tag((16, 32), tla.Float32, tla.arch.L0Clayout),
    )
    gm_f32 = tla.make_tensor(
        tla.make_ptr(tla.Float32, gm_f32_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(16, 32),
            tla.make_stride(32, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    gm_f16 = tla.make_tensor(
        tla.make_ptr(tla.Float16, gm_f16_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(16, 32),
            tla.make_stride(32, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    gm_bf16 = tla.make_tensor(
        tla.make_ptr(tla.BFloat16, gm_bf16_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(16, 32),
            tla.make_stride(32, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    gm_col = tla.make_tensor(
        tla.make_ptr(tla.Float32, gm_col_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(16, 32),
            tla.make_stride(1, 16),
            layoutTag=tla.arch.ColumnMajor,
        ),
    )

    # Float32，L0C -> 行主序
    tla.copy(gm_f32, l0_c)
    # Float32 写成 Float16
    tla.copy(gm_f16, l0_c)
    # Float32 写成 BFloat16
    tla.copy(gm_bf16, l0_c)
    # Float32，L0C -> 列主序
    tla.copy(gm_col, l0_c)
    # unit_flag = 0
    tla.copy(gm_f32, l0_c, tla.params.CopyL0C2DstParams(unit_flag=0))
    # unit_flag = 0b11
    tla.copy(gm_f32, l0_c, tla.params.CopyL0C2DstParams(unit_flag=0b11))
    # 做 ReLU
    tla.copy(gm_f32, l0_c, tla.params.CopyL0C2DstParams(relu_enable=True))
    # 不经 L2
    tla.copy(gm_f32, l0_c, cache_policy=tla.params.CachePolicy.DISABLE)
    # 经 L2
    tla.copy(gm_f32, l0_c, cache_policy=tla.params.CachePolicy.NORMAL)
```

`PER_TENSOR` 的 `quant_scale` 是 `float`。带 `quant_offset` 时目的是 16×32 的 Int8，行距 32。

```python
with tla.cube():
    l0_c = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float32, tla.AddressSpace.l0c, 1024),
        tla.make_layout_with_tag((16, 32), tla.Float32, tla.arch.L0Clayout),
    )
    gm_f32 = tla.make_tensor(
        tla.make_ptr(tla.Float32, gm_f32_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(16, 32),
            tla.make_stride(32, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    gm_i8 = tla.make_tensor(
        tla.make_ptr(tla.Int8, gm_i8_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(16, 32),
            tla.make_stride(32, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )

    # PER_TENSOR + ReLU
    tla.copy(
        gm_f32,
        l0_c,
        tla.params.CopyL0C2DstParams(
            quant_mode=tla.params.QuantMode.PER_TENSOR,
            quant_scale=0.5,
            relu_enable=True,
        ),
    )

    # PER_TENSOR，目的是 Int8，带 quant_offset
    tla.copy(
        gm_i8,
        l0_c,
        tla.params.CopyL0C2DstParams(
            quant_mode=tla.params.QuantMode.PER_TENSOR,
            quant_scale=0.5,
            quant_offset=0,
        ),
    )
```

`quant_tensor` 是 L1 上 32 个 `UInt64` 的 `VectorLayout`，长度等于目的的 N。

```python
with tla.cube():
    # PER_CHANNEL，scale 向量长度等于 N
    l0_c = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float32, tla.AddressSpace.l0c, 1024),
        tla.make_layout_with_tag((16, 32), tla.Float32, tla.arch.L0Clayout),
    )
    gm_f32 = tla.make_tensor(
        tla.make_ptr(tla.Float32, gm_f32_addr, mem_space=tla.AddressSpace.gm),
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
    tla.copy(
        gm_f32,
        l0_c,
        tla.params.CopyL0C2DstParams(
            quant_mode=tla.params.QuantMode.PER_CHANNEL,
            quant_tensor=quant,
        ),
    )
```

原子写回用同一块 Float32 GM。`ADD`、`MAX` 与 `MIN` 各调用一次。恢复覆盖写把 `atomic_format` 设为 `DISABLED`。

```python
with tla.cube():
    l0_c = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float32, tla.AddressSpace.l0c, 1024),
        tla.make_layout_with_tag((16, 32), tla.Float32, tla.arch.L0Clayout),
    )
    gm_f32 = tla.make_tensor(
        tla.make_ptr(tla.Float32, gm_f32_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(16, 32),
            tla.make_stride(32, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )

    # 原子加
    tla.copy(gm_f32, l0_c, tla.params.CopyL0C2DstParams(atomic_mode=tla.params.AtomicMode.ADD))
    # 原子取最大
    tla.copy(gm_f32, l0_c, tla.params.CopyL0C2DstParams(atomic_mode=tla.params.AtomicMode.MAX))
    # 原子取最小
    tla.copy(gm_f32, l0_c, tla.params.CopyL0C2DstParams(atomic_mode=tla.params.AtomicMode.MIN))
    # 关掉原子，恢复覆盖写
    tla.arch.set_ctrl(tla.params.CTRLValue(atomic_format=tla.params.AtomicFormat.DISABLED))
```

---

[数据搬运](index.md)
