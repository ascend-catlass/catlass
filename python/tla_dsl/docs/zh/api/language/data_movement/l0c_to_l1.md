---
nav_order: 37
---

# L0C到L1数据搬运（tla.copy）

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

[数据搬运](index.md)

API：`tla.copy`

## 函数原型

```python
tla.copy(dst: Tensor, src: Tensor, params: CopyParams | None = None, *, scale: Tensor | None = None, cache_policy: CachePolicy | None = None) -> None
```

公共说明和约束见 [tla.copy](index.md#tla-copy)。本页只写 **L0C->L1** 相关说明。

## 功能说明

把 L0C 里的累加结果经 Fixpipe 写到 L1。目的布局只有 `zN`。`NO_QUANT` 也包含纯类型转换，例如 `f32`->`f16`。量化拷贝同样只有 `zN`。

```text
累加值 -> 可选量化 -> 可选 ReLU -> 写出
```

## 参数

- `dst`（`Tensor`，必填）：L1 tile，布局 `zN`。
- `src`（`Tensor`，必填）：L0C tile。
- `params`（位置参数，默认省略）：省略，或 `tla.params.CopyL0C2DstParams`。省略时各字段取下表默认值。字段见下表「tla.params.CopyL0C2DstParams」。
- `scale`（仅关键字）：省略。
- `cache_policy`（仅关键字）：省略。目的不是 GM。

### 字段

表：`tla.params.CopyL0C2DstParams`

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `unit_flag` | `int` | `0` | 编译期标志，只允许 `{0, 0b11}`。取值见下表「unit_flag」。`tla.mmad` / `tla.mmad_mx` 的 `unit_flag` 还允许 `0b10`。 |
| `relu_enable` | `bool` | `False` | 量化之后做 ReLU。仅当本页「支持表」该行 `relu=True`。 |
| `quant_mode` | `tla.params.QuantMode` | `NO_QUANT` | 取值见下表「quant_mode」。 |
| `quant_scale` | `float \| tla.Float32 \| None` | `None` | 仅当 `quant_mode` 为 `PER_TENSOR` 时必填。Python `float` 或运行期 `tla.Float32`。 |
| `quant_offset` | `int \| tla.Int32 \| None` | `None` | 仅当 `quant_mode` 为 `PER_TENSOR` 时有效。有符号 9bit，范围 `[-256, 255]`。静态 `int` 由前端检查；运行期越界在 Fixpipe 编码中按 9bit 截断。设置后目的元素类型须为 `i8`。 |
| `quant_tensor` | `Tensor \| None` | `None` | 仅当 `quant_mode` 为 `PER_CHANNEL` 时必填。反量化参数 tile。 |
| `l0c2ub_mode` | `tla.params.L0C2UBMode` | `NO_SPLIT_VEC_0` | 本通路仅接受默认值 `NO_SPLIT_VEC_0`：不拆分，vector slot 0。 |
| `atomic_mode` | `tla.params.AtomicMode` | `NONE` | 本通路仅接受默认值 `NONE`：不做原子运算。 |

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

## 约束

- 目的只有 `zN`。量化拷贝也只有 `zN`。
- 链路为 (l0c acc) -> quant（可选）-> relu（可选）-> 写出到 L1。`relu_enable=True` 仅当本页「支持表」该行 `relu=True`。
- `NO_QUANT` 含纯数据类型转换，如 `f32`->`f16`、`f32`->`bf16`。
- `l0c2ub_mode` 仅接受默认值 `NO_SPLIT_VEC_0`。本页「支持表」的 `split_mode` 列是 `-`。
- `atomic_mode` 仅接受默认值 `NONE`。
- PER_CHANNEL 反量化参数（`tla.params.CopyL0C2DstParams.quant_tensor`）为位于 `L1` 地址空间的 rank-1 `VectorLayout` tile，元素类型 `u64`、单位 stride。每个元素携带一个输出通道内全部元素共享的反量化参数，因此长度须与目的 tile 通道数精确一致（`tile_view` 裁剪后的 `originShape[1]`）。两侧长度均为静态时不相等即编译报错。
- `@tla.kernel(core_ratio=tla.arch.C1V1)` 下可以走本页。

## 支持表

| `dst` | `dst_layout` | `split_mode` | `quant_mode` | `relu` | `src_dtype`:`dst_dtype` |
|-----|------------|------------|------------|------|-----------------------|
|`l1`|`zN`|`-`|`NO_QUANT`|`False`|`f32`: `f32`,`f16`,`bf16`<br>`i32`: `i32`|
|`l1`|`zN`|`-`|`NO_QUANT`|`True`|`f32`: `f32`,`f16`,`bf16`<br>`i32`: `i32`|
|`l1`|`zN`|`-`|`PER_TENSOR`|`False`|`f32`: `f16`,`bf16`,`i8`<br>`i32`: `f16`,`bf16`,`i8`|
|`l1`|`zN`|`-`|`PER_TENSOR`|`True`|`f32`: `f16`,`bf16`,`i8`<br>`i32`: `f16`,`bf16`,`i8`|
|`l1`|`zN`|`-`|`PER_CHANNEL`|`False`|`f32`: `f16`,`bf16`,`i8`<br>`i32`: `f16`,`bf16`,`i8`|
|`l1`|`zN`|`-`|`PER_CHANNEL`|`True`|`f32`: `f16`,`bf16`,`i8`<br>`i32`: `f16`,`bf16`,`i8`|

## 调用示例

目的只有 `zN`。16×32 的 Float32 累加器可以写成同形状的 Float32、Float16 或 BFloat16。`unit_flag` 取 `0b11`，`relu_enable=True` 在量化之后做 ReLU。

```python
with tla.cube():
    l0_c = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float32, tla.AddressSpace.l0c, 1024),
        tla.make_layout_with_tag((16, 32), tla.Float32, tla.arch.L0Clayout),
    )
    l1_f32 = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float32, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Float32, tla.arch.zN),
    )
    l1_f16 = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    l1_bf16 = tla.make_tensor(
        tla.allocate(16 * 32, tla.BFloat16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.BFloat16, tla.arch.zN),
    )

    # Float32，L0C -> zN
    tla.copy(l1_f32, l0_c)
    # Float32 写成 Float16
    tla.copy(l1_f16, l0_c)
    # Float32 写成 BFloat16
    tla.copy(l1_bf16, l0_c)
    # unit_flag = 0
    tla.copy(l1_f32, l0_c, tla.params.CopyL0C2DstParams(unit_flag=0))
    # unit_flag = 0b11
    tla.copy(l1_f32, l0_c, tla.params.CopyL0C2DstParams(unit_flag=0b11))
    # 做 ReLU
    tla.copy(l1_f32, l0_c, tla.params.CopyL0C2DstParams(relu_enable=True))
```

`PER_TENSOR` 写到 Float16 的 `zN` 时只传 `quant_scale`。`quant_offset` 只配 Int8 目的，形状仍是 16×32，盖住 i8 的 C0。

```python
with tla.cube():
    l0_c = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float32, tla.AddressSpace.l0c, 1024),
        tla.make_layout_with_tag((16, 32), tla.Float32, tla.arch.L0Clayout),
    )
    l1_f16 = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    l1_i8 = tla.make_tensor(
        tla.allocate(16 * 32, tla.Int8, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Int8, tla.arch.zN),
    )

    # PER_TENSOR，量化之后做 ReLU
    tla.copy(
        l1_f16,
        l0_c,
        tla.params.CopyL0C2DstParams(
            quant_mode=tla.params.QuantMode.PER_TENSOR,
            quant_scale=0.5,
            relu_enable=True,
        ),
    )

    # PER_TENSOR，目的是 Int8，带 quant_offset
    tla.copy(
        l1_i8,
        l0_c,
        tla.params.CopyL0C2DstParams(
            quant_mode=tla.params.QuantMode.PER_TENSOR,
            quant_scale=0.5,
            quant_offset=0,
        ),
    )
```

`quant_tensor` 是 L1 上 32 个 `UInt64`，长度等于目的 N。目的 tile 仍是 16×32 的 `zN`。

```python
with tla.cube():
    # PER_CHANNEL，scale 向量长度等于 N
    l0_c = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float32, tla.AddressSpace.l0c, 1024),
        tla.make_layout_with_tag((16, 32), tla.Float32, tla.arch.L0Clayout),
    )
    l1_f16 = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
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
        l1_f16,
        l0_c,
        tla.params.CopyL0C2DstParams(
            quant_mode=tla.params.QuantMode.PER_CHANNEL,
            quant_tensor=quant,
            relu_enable=True,
        ),
    )
```

---

[数据搬运](index.md)
