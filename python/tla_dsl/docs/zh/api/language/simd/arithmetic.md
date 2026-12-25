---
nav_order: 52
---

<!--
Manually maintained Chinese Language reference.
Generated English source of truth: docs/en/api/language/simd/arithmetic.md
(from python/tla_dsl/tools/generate_kernel_api_reference.py + English docstrings).
Translate/update this file by hand when the English reference changes.
Do not regenerate this file from a glossary.
-->

# 基础算术

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

## 本页符号

| 符号 | 说明 |
|------|------|
| [`tla.exp`](#tlaexp) | vector 逐元素指数（需 f16/f32），或逐线程标量指数。 |
| [`tla.arch.sub_exp`](#tlaarchsub_exp) | 使用原生 ExpSub 指令逐元素计算差值的自然指数。 |
| [`tla.math.log2`](#tlamathlog2) | 计算向量或逐线程标量以 2 为底的对数。 |
| [`tla.math.log10`](#tlamathlog10) | 计算向量或逐线程标量以 10 为底的对数。 |
| [`tla.log`](#tlalog) | vector 逐元素对数（需 f16/f32），或逐线程标量对数。 |
| [`tla.math.ceil`](#tlamathceil) | 将输入的每个元素向正无穷取整，并保留其数据类型。 |
| [`tla.sqrt`](#tlasqrt) | vector 或标量的平方根。 |
| [`tla.math.floor`](#tlamathfloor) | vector 或标量的向负无穷取整，即小于或等于输入数据的最大整数。 |
| [`tla.math.trunc`](#tlamathtrunc) | vector 或标量的向零取整，返回同类型的浮点值。 |
| [`tla.math.roundeven`](#tlamathroundeven) | vector 或标量的就近取整，中点取偶。 |
| [`tla.math.round`](#tlamathround) | vector 或标量的就近取整到最近整数，中点远离零。 |
| [`tla.abs`](#tlaabs) | vector 逐元素绝对值。 |
| [`tla.math.fma`](#tlamathfma) | 每个线程计算 `x * y + z`，仅在最后将结果舍入到操作数的类型。 |
| [`tla.math.rem`](#tlamathrem) | 使用 `fmodf` 计算 `x` 除以 `y` 的 `tla.Float32` 余数。 |
| [`tla.math.sin`](#tlamathsin) | 逐线程标量的正弦值，角度单位为弧度。 |
| [`tla.math.cos`](#tlamathcos) | 逐线程标量的余弦值，角度单位为弧度。 |
| [`tla.math.tan`](#tlamathtan) | 逐线程 f32 标量的正切值，角度单位为弧度。 |
| [`tla.math.asin`](#tlamathasin) | 逐线程 f32 标量的反正弦值，角度单位为弧度。 |
| [`tla.math.acos`](#tlamathacos) | 逐线程 f32 标量的反余弦值，角度单位为弧度。 |
| [`tla.math.atan`](#tlamathatan) | 逐线程 f32 标量的反正切值，角度单位为弧度。 |
| [`tla.math.sinh`](#tlamathsinh) | 逐线程 f32 标量的双曲正弦值。 |
| [`tla.math.cosh`](#tlamathcosh) | 逐线程 f32 标量的双曲余弦值。 |
| [`tla.math.tanh`](#tlamathtanh) | 逐线程 f32 标量的双曲正切值。 |
| [`tla.neg`](#tlaneg) | vector 逐元素取负。 |
| [`tla.addc`](#tlaaddc) | 在每个有效 lane 上将操作数的位模式与输入进位相加，返回 `(sum, carry_out)`，即和的低 32 位与进位。 |
| [`tla.subc`](#tlasubc) | 在每个有效 lane 上计算 `lhs - rhs - (1 - carry_in)`，返回 `(diff, carry_out)`，即差的低 32 位与进位。 |
| [`tla.mull`](#tlamull) | 返回每个有效 lane 的 64 位乘积的低、高 32 位 `(low, high)`。 |
| [`tla.add`](#tlaadd) | vector 逐元素加法（支持 vector–vector 与 vector–scalar）。 |
| [`tla.sub`](#tlasub) | vector 逐元素减法。 |
| [`tla.arch.inplace_mul_add`](#tlaarchinplace_mul_add) | 返回新的寄存器，每个有效 lane 计算 `dst * multiplier + addend`，在最后舍入一次到输入元素类型。 |
| [`tla.mul`](#tlamul) | vector 逐元素乘法。 |
| [`tla.arch.axpy`](#tlaarchaxpy) | 使用 Ascend C Reg Axpy 逐元素计算 `alpha * x + y`，返回与输入元素类型相同的完整寄存器。 |
| [`tla.arch.sub_abs`](#tlaarchsub_abs) | 逐元素计算 `abs(lhs - rhs)`，返回与输入元素类型相同的完整寄存器。 |
| [`tla.arch.muls_cast`](#tlaarchmuls_cast) | 使用 Ascend C Reg MulsCast 将 FP32 向量与 FP32 标量相乘，按 `CAST_ROUND` 转为 FP16，返回包含 128 个 lane 的 FP16 寄存器。 |
| [`tla.arch.mul_inplace_add`](#tlaarchmul_inplace_add) | 返回新的寄存器，每个有效 lane 计算 `accumulator + lhs * rhs`。 |
| [`tla.relu`](#tlarelu) | 逐元素计算 ReLU，返回与 `src` 相同类型的向量。 |
| [`tla.prelu`](#tlaprelu) | 使用原生 `VPRELU` 指令逐元素计算 PReLU。 |
| [`tla.leaky_relu`](#tlaleaky_relu) | 使用原生 `VLRELU` 指令逐元素计算 Leaky ReLU。 |
| [`tla.max`](#tlamax) | SIMD 向量最大值，或 SIMT 标量最大值。 |
| [`tla.min`](#tlamin) | SIMD 向量最小值，或 SIMT 标量最小值。 |
| [`tla.div`](#tladiv) | vector 逐元素除法。 |

## `tla.exp`

**源码：** [`catlass.core_api.exp`](../../../../../catlass/core_api.py)

功能说明：

vector 逐元素指数（需 f16/f32），或逐线程标量指数。

函数原型：

```python
tla.exp(operand: VectorSSA | Numeric, *, mask: MaskSSA | None = None) -> VectorSSA | Numeric
```

参数说明：

- `operand`（`VectorSSA | Numeric`）：源 vector 寄存器，或浮点标量。必填。
- `mask`（`MaskSSA | None`）：可选执行掩码；`None` 表示全有效。仅 vector 形态。可选，默认 `None`。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- vector 形态须在 `tla.vec.func()` 内调用；元素类型须为 f16/f32。
- 在 `tla.vec.func(mode="simt")` 区域内，标量操作数生成逐线程
  `tla.simt_exp`；区域外标量形态会被拒绝，因为核内标量单元没有指数运算。
- 标量形态仅支持浮点，且不接受 `mask`。

调用示例：

```python
with tla.vec.func(mode="simd"):
    y = tla.exp(x_reg)
```

---

## `tla.arch.sub_exp`

**源码：** [`catlass.core_api.arch_sub_exp`](../../../../../catlass/core_api.py)

功能说明：

使用原生 ExpSub 指令逐元素计算差值的自然指数。对每个输出下标 `i`，`reg_slot`
选定输入下标 `j`。当 `j` 位于两个输入的有效范围内且掩码启用该位置时，结果按下式计算。

```text
out[i] = exp(fp32(lhs[j]) - fp32(rhs[j]))
```

`fp32(x)` 表示在相减前将 `x` 转为 FP32。其余输出元素填入 FP32 正零（`+0.0`，ZEROING）。

函数原型：

```python
tla.arch.sub_exp(lhs: VectorSSA, rhs: VectorSSA, *, reg_slot: RegSlot = RegSlot.ZERO, mask: MaskSSA | None = None) -> VectorSSA
```

参数说明：

- `lhs`（`VectorSSA`）：FP16 或 FP32 输入。必填。
- `rhs`（`VectorSSA`）：元素类型和物理宽度均与 `lhs` 相同的输入寄存器。必填。
- `reg_slot`（`RegSlot`）：决定每个输出位置 `i` 对应的输入位置 `j`，下标从 0 开始。
  对于 FP16 输入，`ZERO` 取偶数下标 `j = 2*i`，`ONE` 取奇数下标 `j = 2*i + 1`。
  例如，`ONE` 将输入位置 1、3、5 的计算结果依次放在输出位置 0、1、2。
  对于 FP32 输入，两种取值都用 `j = i`。默认值为 `RegSlot.ZERO`，仅接受关键字传参。
- `mask`（`MaskSSA | None`）：按输入元素位置指定的可选掩码。
  默认值为 `None`，启用有效输入范围内的所有位置。仅接受关键字传参。

约束说明：

- 须在 `@tla.kernel` 和 `tla.vec.func(mode="simd")` 内调用。
- 两个输入的元素类型须同为 FP16 或同为 FP32。某个输入的有效元素数已知时，
  其有效范围从首个元素开始，长度为该数量。两个输入的有效元素数均已知时，取较小值。
- 输出包含 64 个 FP32 元素。
- ZEROING 也适用于输入为非有限值的情况。FP16 输入仅首个元素有效时，
  `RegSlot.ONE` 输出全零。
- 不支持标量和 SIMT 形态、其他输入类型、其他寄存器 slot，以及掩码合并结果。

调用示例：

```python
with tla.vec.func(mode="simd"):
    even = tla.arch.sub_exp(lhs_half, rhs_half)
    odd = tla.arch.sub_exp(
        lhs_half, rhs_half, reg_slot=tla.params.RegSlot.ONE
    )
    result = tla.arch.sub_exp(lhs_float, rhs_float, mask=None)
```

---

## `tla.math.log2`

**源码：** [`catlass.core_api.log2`](../../../../../catlass/core_api.py)

功能说明：

计算向量或逐线程标量以 2 为底的对数。

`tla.math.log2` 为正式名，`tla.log2` 为兼容别名。两者指向同一个函数。

函数原型：

```python
tla.math.log2(operand: VectorSSA | Numeric, *, mask: MaskSSA | None = None, mode: LogAlgo = LogAlgo.FLUSH_TO_ZERO) -> VectorSSA | Numeric
```

参数说明：

- `operand`（`VectorSSA | Numeric`）：必填。SIMD 向量支持 f16、f32，SIMT 标量支持 f16、bf16、f32。
- `mask`（`MaskSSA | None`）：可选的向量执行掩码。被屏蔽的 lane 置零。
- `mode`（`tla.params.LogAlgo`）：SIMD 次正规数处理模式，可选 `FLUSH_TO_ZERO`（默认）或 `SUBNORMAL`。

约束说明：

- 在 SIMD 区域内传入向量，在 SIMT 区域内传入标量。
- 标量调用不接受执行掩码和 `SUBNORMAL` 模式。
- 结果保持输入类型。向量结果还保持有效 lane 数。
- 在 Ascend 950 上使用 CANN 9.3.0 weekly（20261014）时，SIMD 的 `SUBNORMAL` 模式对最大的 f32 正次正规数（位模式 `0x007fffff`）仍返回 `-inf`。
- SIMD f16 的 `FLUSH_TO_ZERO` 采用默认重载和 `--cce-ftz=true`。在 CANN 9.2.1 和 9.3.0 weekly（20261014、20261104）中，底层显式指定 `PRECISION_1ULP_FTZ_TRUE` 会编译失败。包含[修复提交 ff208ccd](https://gitcode.com/cann/asc-devkit/commit/ff208ccd0168087c54bb88740b0e01f6d9b8f040) 的 SDK 已修正此问题。

调用示例：

```python
with tla.vec.func(mode="simd"):
    y = tla.math.log2(x_reg, mask=mask)

with tla.vec.func(mode="simt", thread_block_dim=256):
    tid, _, _ = tla.arch.thread_idx()
    gm_out[tid] = tla.math.log2(gm_in[tid])
```

---

## `tla.math.log10`

**源码：** [`catlass.core_api.log10`](../../../../../catlass/core_api.py)

功能说明：

计算向量或逐线程标量以 10 为底的对数。

`tla.math.log10` 为正式名，`tla.log10` 为兼容别名。两者指向同一个函数。

函数原型：

```python
tla.math.log10(operand: VectorSSA | Numeric, *, mask: MaskSSA | None = None, mode: LogAlgo = LogAlgo.FLUSH_TO_ZERO) -> VectorSSA | Numeric
```

参数说明：

- `operand`（`VectorSSA | Numeric`）：必填。SIMD 向量支持 f16、f32，SIMT 标量支持 f16、bf16、f32。
- `mask`（`MaskSSA | None`）：可选的向量执行掩码。被屏蔽的 lane 置零。
- `mode`（`tla.params.LogAlgo`）：SIMD 次正规数处理模式，可选 `FLUSH_TO_ZERO`（默认）或 `SUBNORMAL`。

约束说明：

- 在 SIMD 区域内传入向量，在 SIMT 区域内传入标量。
- 标量调用不接受执行掩码和 `SUBNORMAL` 模式。
- 结果保持输入类型。向量结果还保持有效 lane 数。
- 在 Ascend 950 上使用 CANN 9.3.0 weekly（20261014）时，SIMD 的 `SUBNORMAL` 模式对最大的 f32 正次正规数（位模式 `0x007fffff`）仍返回 `-inf`。
- SIMD f16 的 `FLUSH_TO_ZERO` 采用默认重载和 `--cce-ftz=true`。在 CANN 9.2.1 和 9.3.0 weekly（20261014、20261104）中，底层显式指定 `PRECISION_1ULP_FTZ_TRUE` 会编译失败。包含[修复提交 ff208ccd](https://gitcode.com/cann/asc-devkit/commit/ff208ccd0168087c54bb88740b0e01f6d9b8f040) 的 SDK 已修正此问题。

调用示例：

```python
with tla.vec.func(mode="simd"):
    y = tla.math.log10(x_reg, mask=mask)

with tla.vec.func(mode="simt", thread_block_dim=256):
    tid, _, _ = tla.arch.thread_idx()
    gm_out[tid] = tla.math.log10(gm_in[tid])
```

---

## `tla.log`

**源码：** [`catlass.core_api.log`](../../../../../catlass/core_api.py)

功能说明：

vector 逐元素对数（需 f16/f32），或逐线程标量对数。

函数原型：

```python
tla.log(operand: VectorSSA | Numeric, *, mask: MaskSSA | None = None, mode: LogAlgo = LogAlgo.FLUSH_TO_ZERO) -> VectorSSA | Numeric
```

参数说明：

- `operand`（`VectorSSA | Numeric`）：源 vector 寄存器，或浮点标量。必填。
- `mask`（`MaskSSA | None`）：可选执行掩码；`None` 表示全有效。仅 vector 形态。可选，默认 `None`。
- `mode`（`tla.params.LogAlgo`）：vector 形态的次正规数处理方式。
  `tla.params.LogAlgo.FLUSH_TO_ZERO`（默认）沿用 AVE `vln` 路径：在
  Ascend 950 上，f32 的 `vln` 会把正次正规输入（`0 < x < 2^-126`）按 0
  处理并返回 `-inf`，而 f16 的 `vln` 路径本身就能正确计算正次正规输入；
  两种模式下负输入均返回 NaN，`+/-0.0` 均返回 `-inf`。
  `tla.params.LogAlgo.SUBNORMAL` 始终执行软件实现，两种 dtype 都能计算
  正次正规输入。可选，默认 `tla.params.LogAlgo.FLUSH_TO_ZERO`。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- vector 形态须在 `tla.vec.func()` 内调用；元素类型须为 f16/f32。
- 在 `tla.vec.func(mode="simt")` 区域内，标量操作数生成逐线程
  `tla.simt_log`；区域外标量形态会被拒绝，因为核内标量单元没有对数运算。
- 标量形态仅支持浮点，且不接受 `mask`。
- `mode=SUBNORMAL` 仅适用于 SIMD vector 形态：逐线程标量形态与
  `tla.vec.func(mode="simt")` 都会拒绝。

调用示例：

```python
with tla.vec.func(mode="simd"):
    y = tla.log(x_reg)
    z = tla.log(x_reg, mode=tla.params.LogAlgo.SUBNORMAL)
```

---

## `tla.math.ceil`

**源码：** [`catlass.core_api.ceil`](../../../../../catlass/core_api.py)

功能说明：

将输入的每个元素向正无穷取整，并保留其数据类型。

`tla.math.ceil` 为正式名称，兼容别名 `tla.ceil` 指向同一个函数。

原型：

```python
tla.math.ceil(x: VectorSSA | Float16 | BFloat16 | Float32 | float, *, mask: MaskSSA | None = None) -> VectorSSA | Float16 | BFloat16 | Float32
```

参数：

- `x`（`VectorSSA | Float16 | BFloat16 | Float32 | float`）：输入向量或逐线程标量。必填。
- `mask`（`MaskSSA | None`）：可选的 SIMD 执行掩码。默认值 `None` 选中所有 lane。未选中的 lane 的结果为零。

约束说明：

- 在 SIMD 向量函数中传入元素类型为 f16、bf16 或 f32 的 `VectorSSA`。
  f16 和 bf16 使用 128 个 lane 的掩码，f32 使用 64 个 lane 的掩码。
- 在 SIMT 向量函数中传入 `Float16`、`BFloat16` 或 `Float32` 标量。Python `float` 会转换为 `Float32`。请省略 `mask` 或传入 `None`。

调用示例：

```python
with tla.vec.func(mode="simd"):
    y = tla.math.ceil(x_f32)
    m = tla.create_mask(pattern=tla.mask.VL8, dtype=tla.Float32)
    z = tla.math.ceil(x_f32, mask=m)
```

---

## `tla.sqrt`

**源码：** [`catlass.core_api.sqrt`](../../../../../catlass/core_api.py)

功能说明：

vector 或标量的平方根。

对 `VectorSSA`：逐元素 AVE 运算（需 f16/f32）。
对浮点 `Numeric`：走核内标量单元，可在 `tla.cube`、SIMD/SIMT 的
`tla.vec.func` 或 kernel 函数体中使用。SIMT 区域内为逐线程
`tla.simt_sqrt`；其余路径为 `math.sqrt`。浮点 `Numeric` 上的 `x.sqrt()`
是同一操作。

函数原型：

```python
tla.sqrt(operand: VectorSSA | Numeric, *, mask: MaskSSA | None = None) -> VectorSSA | Numeric
```

参数说明：

- `operand`（`VectorSSA | Numeric`）：源 vector 寄存器，或浮点标量。必填。
- `mask`（`MaskSSA | None`）：可选执行掩码；`None` 表示全有效。仅 vector 形态。可选，默认 `None`。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- vector 形态须在 `tla.vec.func()` 内调用；元素类型须为 f16/f32。
- 标量形态仅支持浮点，且不接受 `mask`。

调用示例：

```python
with tla.vec.func(mode="simd"):
    y = tla.sqrt(x_reg)

with tla.cube():
    s = tla.sqrt(scale)
```

---

## `tla.math.floor`

**源码：** [`catlass.core_api.floor`](../../../../../catlass/core_api.py)

功能说明：

vector 或标量的向负无穷取整，即小于或等于输入数据的最大整数。

可通过 `tla.math.floor` 或 `tla.floor` 调用；两者是同一个函数对象。

对 `VectorSSA`：逐元素 AVE 运算（需 f16/f32/bf16）。
对浮点 `Numeric`：仅可在 `tla.vec.func(mode="simt")` 内使用（f16/f32/bf16），
生成逐线程 `tla.simt_floor`。浮点 `Numeric` 上的 `x.floor()` 是同一操作。

函数原型：

```python
tla.math.floor(operand: VectorSSA | Numeric, *, mask: MaskSSA | None = None) -> VectorSSA | Numeric
```

参数说明：

- `operand`（`VectorSSA | Numeric`）：源 vector 寄存器，或浮点标量。必填。
- `mask`（`MaskSSA | None`）：可选执行掩码；`None` 表示全有效。仅 vector 形态。可选，默认 `None`。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- vector 形态须在 `tla.vec.func()` 内调用；元素类型须为 f16/f32/bf16。
- 标量形态仅支持在 `tla.vec.func(mode="simt")` 内调用。
- 标量形态仅支持浮点，且不接受 `mask`。
- 有限输入的取值遵循 `floorf` 约定：`1.7` 取 `1`，`-1.3` 取 `-2`；
  `-0.0` 返回 `+0.0`，因为指令不保留零的符号。
- f32 的 NaN、`+Inf`、`-Inf` 原样返回。f16/bf16 的 NaN 与 ±Inf 跟随全局浮点饱和设置：
  默认的非饱和模式下原样返回；饱和模式下 NaN 返回 `0`，`+Inf` 返回最大正有限值，
  `-Inf` 返回最小负有限值。

调用示例：

```python
with tla.vec.func(mode="simd"):
    y = tla.math.floor(x_reg)

with tla.vec.func(mode="simt", thread_block_dim=256):
    tid, _, _ = tla.arch.thread_idx()
    gm_out[tid] = tla.math.floor(gm_in[tid])
```

---

## `tla.math.trunc`

**源码：** [`catlass.core_api.trunc`](../../../../../catlass/core_api.py)

功能说明：

vector 或标量的向零取整，返回同类型的浮点值。

可通过 `tla.math.trunc` 或 `tla.trunc` 调用；两者是同一个函数对象。

对 `VectorSSA`：逐元素 AVE 运算（需 f16/f32/bf16）。
对浮点 `Numeric`：运行时标量形态，仅可在 `tla.vec.func(mode="simt")` 内调用（f16/f32/bf16）。
浮点 `Numeric` 上的 `x.trunc()` 是同一操作。

函数原型：

```python
tla.math.trunc(operand: VectorSSA | Numeric, *, mask: MaskSSA | None = None) -> VectorSSA | Numeric
```

参数说明：

- `operand`（`VectorSSA | Numeric`）：源 vector 寄存器，或浮点标量。必填。
- `mask`（`MaskSSA | None`）：可选执行掩码；`None` 表示全有效。仅 vector 形态。可选，默认 `None`。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- vector 形态须在 `tla.vec.func()` 内调用；元素类型须为 f16/f32/bf16。
- 标量形态仅支持在 `tla.vec.func(mode="simt")` 内调用。
- 标量形态仅支持浮点（f16/f32/bf16），且不接受 `mask`。
- 有限输入中，`1.7` 取 `1`，`-1.3` 取 `-1`，`0.25` 取 `0`，`-0.25` 取 `0`。
- 取整结果为零时为 `+0.0`，因此 `-0.0` 与 `-0.5` 返回 `+0.0`。
- f32 的 NaN、`+Inf`、`-Inf` 保持不变：NaN 返回 NaN，`+Inf` 返回 `+Inf`，`-Inf` 返回 `-Inf`。
  f16/bf16 跟随全局浮点饱和设置
  （`tla.arch.set_ctrl`，`CTRLValue(float_saturation=True,
  saturation_strategy=OverrideStrategy.USE_GLOBAL)`）：启用饱和时，
  NaN 返回 `0`，`+Inf` 返回最大有限值，`-Inf` 返回绝对值最大的负有限值；
  未启用饱和（默认）时，NaN 返回 NaN，`+Inf` 返回 `+Inf`，`-Inf` 返回 `-Inf`。

调用示例：

```python
with tla.vec.func(mode="simd"):
    y = tla.math.trunc(x_reg)

with tla.vec.func(mode="simt", thread_block_dim=256):
    tid, _, _ = tla.arch.thread_idx()
    gm_out[tid] = tla.math.trunc(gm_in[tid])
```

---

## `tla.math.roundeven`

**源码：** [`catlass.core_api.roundeven`](../../../../../catlass/core_api.py)

功能说明：

vector 或标量的"就近取整到最近整数，中点取偶"。

可通过 `tla.math.roundeven` 或 `tla.roundeven` 调用；两者是同一个函数对象。

对 `VectorSSA`：逐元素 AVE 运算（f16/f32/bf16）。
对浮点 `Numeric`：运行时标量形态，仅可在 `tla.vec.func(mode="simt")` 内调用（f16/f32/bf16）。
浮点 `Numeric` 上的 `x.roundeven()` 是同一操作。

函数原型：

```python
tla.math.roundeven(operand: VectorSSA | Numeric, *, mask: MaskSSA | None = None) -> VectorSSA | Numeric
```

参数说明：

- `operand`（`VectorSSA | Numeric`）：源 vector 寄存器，或浮点标量。必填。
- `mask`（`MaskSSA | None`）：可选执行掩码；`None` 表示全有效。仅 vector 形态。可选，默认 `None`。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- vector 形态须在 `tla.vec.func()` 内调用；元素类型须为 f16/f32/bf16。
- 标量形态仅支持在 `tla.vec.func(mode="simt")` 内调用。
- 标量形态仅支持浮点（f16/f32/bf16），且不接受 `mask`。
- 取整结果为零时为 `+0.0`，因此 `-0.0` 与 `-0.5` 返回 `+0.0`。
- f32 的 NaN、`+Inf`、`-Inf` 保持不变：NaN 返回 NaN，`+Inf` 返回 `+Inf`，`-Inf` 返回 `-Inf`。
  f16/bf16 跟随全局浮点饱和设置
  （`tla.arch.set_ctrl`，`CTRLValue(float_saturation=True,
  saturation_strategy=OverrideStrategy.USE_GLOBAL)`）：启用饱和时，
  NaN 返回 `0`，`+Inf` 返回最大有限值，`-Inf` 返回绝对值最大的负有限值；
  未启用饱和（默认）时，NaN 返回 NaN，`+Inf` 返回 `+Inf`，`-Inf` 返回 `-Inf`。

调用示例：

```python
with tla.vec.func(mode="simd"):
    y = tla.math.roundeven(x_reg)

with tla.vec.func(mode="simt", thread_block_dim=256):
    tid, _, _ = tla.arch.thread_idx()
    gm_out[tid] = tla.math.roundeven(gm_in[tid])
```

---

## `tla.math.round`

**源码：** [`catlass.core_api.round`](../../../../../catlass/core_api.py)

功能说明：

vector 或标量的就近取整到最近整数，中点远离零。

可通过 `tla.math.round` 或 `tla.round` 调用；两者是同一个函数对象。

对 `VectorSSA`：逐元素 AVE 运算（f16/f32/bf16）。
对浮点 `Numeric`：运行时标量形态，仅可在 `tla.vec.func(mode="simt")` 内调用（f16/f32/bf16）。
浮点 `Numeric` 上的 `x.round()` 是同一操作。

函数原型：

```python
tla.math.round(operand: VectorSSA | Numeric, *, mask: MaskSSA | None = None) -> VectorSSA | Numeric
```

参数说明：

- `operand`（`VectorSSA | Numeric`）：源 vector 寄存器，或浮点标量。必填。
- `mask`（`MaskSSA | None`）：可选执行掩码；`None` 表示全有效。仅 vector 形态。可选，默认 `None`。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- vector 形态须在 `tla.vec.func()` 内调用；元素类型须为 f16/f32/bf16。
- 标量形态仅支持在 `tla.vec.func(mode="simt")` 内调用。
- 标量形态仅支持浮点（f16/f32/bf16），且不接受 `mask`。
- 就近取整到最近整数，中点远离零：`0.5` 取 `1`，`-0.5` 取 `-1`，
  `2.5` 取 `3`，`-2.5` 取 `-3`。
- 取整结果为零时为 `+0.0`，因此 `-0.0` 与 `-0.4` 返回 `+0.0`。
- f32 的 NaN 返回 NaN，`+Inf` 返回 `+Inf`，`-Inf` 返回 `-Inf`。
  f16/bf16 的 NaN 与 ±Inf 跟随全局浮点饱和设置：默认非饱和模式下 NaN 返回 NaN，
  `+Inf` 返回 `+Inf`，`-Inf` 返回 `-Inf`；饱和模式下
  （`tla.arch.set_ctrl`，`CTRLValue(float_saturation=True,
  saturation_strategy=OverrideStrategy.USE_GLOBAL)`），NaN 返回 `0`，
  `+Inf` 返回最大正有限值，`-Inf` 返回最小负有限值。

调用示例：

```python
with tla.vec.func(mode="simd"):
    y = tla.math.round(x_reg)

with tla.vec.func(mode="simt", thread_block_dim=256):
    tid, _, _ = tla.arch.thread_idx()
    gm_out[tid] = tla.math.round(gm_in[tid])
```

---

## `tla.abs`

**源码：** [`catlass.core_api.abs`](../../../../../catlass/core_api.py)

功能说明：

vector 逐元素绝对值。

函数原型：

```python
tla.abs(operand: VectorSSA | Numeric, *, mask: MaskSSA | None = None) -> VectorSSA | Numeric
```

参数说明：

- `operand`（`VectorSSA | Numeric`）：源 vector 寄存器，或浮点标量。必填。
- `mask`（`MaskSSA | None`）：可选执行掩码；`None` 表示全有效。仅 vector 形态。可选，默认 `None`。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- vector 形态须在 `tla.vec.func()` 内调用。
- vector 形态支持 `f16/f32` 和 8、16、32、64 位有符号整数。
- 64 位向量占用一个 256 字节寄存器，最多有 32 个有效通道。
- vector 形态将掩码未启用的通道置零。
- 在 `tla.vec.func(mode="simt")` 区域内，标量操作数生成逐线程
  `tla.simt_abs`；区域外对标量调用 `tla.abs` 会被拒绝。Python 内建 `abs(x)`
  在两种位置均可用：SIMT 区域内为 `tla.simt_abs`，其余位置为 `math.absf`。
- 标量形态仅支持浮点，且不接受 `mask`。

调用示例：

```python
with tla.vec.func(mode="simd"):
    y = tla.abs(x_reg)
```

---

## `tla.math.fma`

**源码：** [`catlass.core_api.fma`](../../../../../catlass/core_api.py)

功能说明：

每个线程计算 `x * y + z`，只在最后将结果舍入到操作数的类型。
f16 和 bf16 调用 `__hfma`，f32 调用 `fmaf`。
若先对乘积舍入再加上 `z`，结果可能不同。

`tla.math.fma`（推荐名称）和 `tla.fma`（别名）指向同一个函数。

函数原型：

```python
tla.math.fma(x: Float16 | BFloat16 | Float32 | float, y: Float16 | BFloat16 | Float32 | float, z: Float16 | BFloat16 | Float32 | float) -> Float16 | BFloat16 | Float32
```

参数说明：

- `x`：第一个乘数。必填。
- `y`：第二个乘数。必填。
- `z`：加数。必填。

约束说明：

- 须在 `@tla.kernel` 装饰的函数体内的 `tla.vec.func(mode="simt")` 区域中调用。
- 三个操作数须同为 `tla.Float16`、`tla.BFloat16` 或 `tla.Float32`，结果与操作数同类型。不支持混合类型或整数。
- Python `float` 会转换为 `tla.Float32`。使用 f16 或 bf16 时，常量也须显式指定为对应类型。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=256):
    tid, _, _ = tla.arch.thread_idx()
    gm_out[tid] = tla.math.fma(gm_x[tid], gm_y[tid], gm_z[tid])
```

---

## `tla.math.rem`

**源码：** [`catlass.core_api.rem`](../../../../../catlass/core_api.py)

功能说明：

调用 `fmodf` 计算 `x` 除以 `y` 的余数，返回 `tla.Float32` 标量。
商向零截断。余数与被除数 `x` 同号，余数为零时也保留该符号。
例如，`tla.math.rem(-5.5, 2.0)` 返回 `-1.5`，Python 表达式 `-5.5 % 2.0` 返回 `0.5`。
除数为零或被除数为无穷大时，结果为 NaN。

`tla.math.rem`（推荐名称）和 `tla.rem`（别名）指向同一个函数。

函数原型：

```python
tla.math.rem(x: Float32 | float, y: Float32 | float) -> Float32
```

参数说明：

- `x`（`Float32 | float`）：被除数。必填。
- `y`（`Float32 | float`）：除数。必填。

约束说明：

- 须在 `@tla.kernel` 装饰的函数体内的 `tla.vec.func(mode="simt")` 区域中调用。
- 操作数须为 `tla.Float32` 标量或 Python `float`，后者会自动转换为 `tla.Float32`。
  不支持整数、`tla.Float16` 和 `tla.BFloat16` 操作数。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=256):
    tid, _, _ = tla.arch.thread_idx()
    gm_out[tid] = tla.math.rem(gm_in[tid], 2.0)
```

---

## `tla.math.sin`

**源码：** [`catlass.core_api.sin`](../../../../../catlass/core_api.py)

功能说明：

逐线程标量的正弦值，角度单位为弧度。

有两个调用方式：`tla.math.sin`（正式名）和 `tla.sin`（兼容别名）；两者是同一个函数对象。

函数原型：

```python
tla.math.sin(operand: Numeric) -> Numeric
```

参数说明：

- `operand`（`Numeric`）：源浮点标量。必填。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.vec.func(mode="simt")` 内调用。
- 操作数须为 `tla.Float16`、`tla.BFloat16` 或 `tla.Float32`；结果类型与操作数相同。
- 调用底层 SIMT 数学函数：`tla.Float16` 调用 `hsin`，`tla.Float32` 调用 `sinf`，`tla.BFloat16` 提升到 `tla.Float32` 调用 `sinf` 后再舍入回原类型。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=256):
    y = tla.math.sin(x)
```

---

## `tla.math.cos`

**源码：** [`catlass.core_api.cos`](../../../../../catlass/core_api.py)

功能说明：

逐线程标量的余弦值，角度单位为弧度。

有两个调用方式：`tla.math.cos`（正式名）和 `tla.cos`（兼容别名）；两者是同一个函数对象。

函数原型：

```python
tla.math.cos(operand: Numeric) -> Numeric
```

参数说明：

- `operand`（`Numeric`）：源浮点标量。必填。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.vec.func(mode="simt")` 内调用。
- 操作数须为 `tla.Float16`、`tla.BFloat16` 或 `tla.Float32`；结果类型与操作数相同。
- 调用底层 SIMT 数学函数：`tla.Float16` 调用 `hcos`，`tla.Float32` 调用 `cosf`，`tla.BFloat16` 提升到 `tla.Float32` 调用 `cosf` 后再舍入回原类型。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=256):
    y = tla.math.cos(x)
```

---

## `tla.math.tan`

**源码：** [`catlass.core_api.tan`](../../../../../catlass/core_api.py)

功能说明：

逐线程 f32 标量的正切值，角度单位为弧度。

有两个调用方式：`tla.math.tan`（正式名）和 `tla.tan`（兼容别名）；两者是同一个函数对象。

函数原型：

```python
tla.math.tan(operand: Numeric) -> Numeric
```

参数说明：

- `operand`（`Numeric`）：源 f32 标量。必填。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.vec.func(mode="simt")` 内调用。
- 操作数须为 `tla.Float32`。
- 调用底层 SIMT `tanf` 数学函数。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=256):
    y = tla.math.tan(x)
```

---

## `tla.math.asin`

**源码：** [`catlass.core_api.asin`](../../../../../catlass/core_api.py)

功能说明：

逐线程 f32 标量的反正弦值，角度单位为弧度。结果为 [-π/2, π/2] 内的主值；[-1, 1] 之外的输入返回 NaN。

有两个调用方式：`tla.math.asin`（正式名）和 `tla.asin`（兼容别名）；两者是同一个函数对象。

函数原型：

```python
tla.math.asin(operand: Numeric) -> Numeric
```

参数说明：

- `operand`（`Numeric`）：源 f32 标量。必填。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.vec.func(mode="simt")` 内调用。
- 操作数须为 `tla.Float32`。
- 调用底层 SIMT `asinf` 数学函数。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=256):
    y = tla.math.asin(x)
```

---

## `tla.math.acos`

**源码：** [`catlass.core_api.acos`](../../../../../catlass/core_api.py)

功能说明：

逐线程 f32 标量的反余弦值，角度单位为弧度。结果为 [0, π] 内的主值；[-1, 1] 之外的输入返回 NaN。

有两个调用方式：`tla.math.acos`（正式名）和 `tla.acos`（兼容别名）；两者是同一个函数对象。

函数原型：

```python
tla.math.acos(operand: Numeric) -> Numeric
```

参数说明：

- `operand`（`Numeric`）：源 f32 标量。必填。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.vec.func(mode="simt")` 内调用。
- 操作数须为 `tla.Float32`。
- 调用底层 SIMT `acosf` 数学函数。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=256):
    y = tla.math.acos(x)
```

---

## `tla.math.atan`

**源码：** [`catlass.core_api.atan`](../../../../../catlass/core_api.py)

功能说明：

逐线程 f32 标量的反正切值，角度单位为弧度。结果为 [-π/2, π/2] 内的主值；无穷输入返回 ±π/2。

有两个调用方式：`tla.math.atan`（正式名）和 `tla.atan`（兼容别名）；两者是同一个函数对象。

函数原型：

```python
tla.math.atan(operand: Numeric) -> Numeric
```

参数说明：

- `operand`（`Numeric`）：源 f32 标量。必填。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.vec.func(mode="simt")` 内调用。
- 操作数须为 `tla.Float32`。
- 调用底层 SIMT `atanf` 数学函数。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=256):
    y = tla.math.atan(x)
```

---

## `tla.math.sinh`

**源码：** [`catlass.core_api.sinh`](../../../../../catlass/core_api.py)

功能说明：

逐线程 f32 标量的双曲正弦值。

有两个调用方式：`tla.math.sinh`（正式名）和 `tla.sinh`（兼容别名）；两者是同一个函数对象。

函数原型：

```python
tla.math.sinh(operand: Numeric) -> Numeric
```

参数说明：

- `operand`（`Numeric`）：源 f32 标量。必填。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.vec.func(mode="simt")` 内调用。
- 操作数须为 `tla.Float32`。
- 调用底层 SIMT `sinhf` 数学函数。
- 支持的有限输入范围：`[-89.4, 89.4]`。
- 特殊值：`sinh(+0.0)` 返回 `+0.0`，`sinh(-0.0)` 返回 `-0.0`；`sinh(+Inf)` 返回 `+Inf`，`sinh(-Inf)` 返回 `-Inf`；NaN 返回 NaN。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=256):
    y = tla.math.sinh(x)
```

---

## `tla.math.cosh`

**源码：** [`catlass.core_api.cosh`](../../../../../catlass/core_api.py)

功能说明：

逐线程 f32 标量的双曲余弦值。

有两个调用方式：`tla.math.cosh`（正式名）和 `tla.cosh`（兼容别名）；两者是同一个函数对象。

函数原型：

```python
tla.math.cosh(operand: Numeric) -> Numeric
```

参数说明：

- `operand`（`Numeric`）：源 f32 标量。必填。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.vec.func(mode="simt")` 内调用。
- 操作数须为 `tla.Float32`。
- 调用底层 SIMT `coshf` 数学函数。
- 支持的有限输入范围：`[-89.4, 89.4]`。
- 特殊值：`cosh(+0.0)` 和 `cosh(-0.0)` 均返回 `1.0`；`cosh(+Inf)` 和 `cosh(-Inf)` 均返回 `+Inf`；NaN 返回 NaN。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=256):
    y = tla.math.cosh(x)
```

---

## `tla.math.tanh`

**源码：** [`catlass.core_api.tanh`](../../../../../catlass/core_api.py)

功能说明：

逐线程 f32 标量的双曲正切值。

有两个调用方式：`tla.math.tanh`（正式名）和 `tla.tanh`（兼容别名）；两者是同一个函数对象。

函数原型：

```python
tla.math.tanh(operand: Numeric) -> Numeric
```

参数说明：

- `operand`（`Numeric`）：源 f32 标量。必填。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.vec.func(mode="simt")` 内调用。
- 操作数须为 `tla.Float32`。
- 调用底层 SIMT `tanhf` 数学函数。
- 特殊值：`tanh(+0.0)` 返回 `+0.0`，`tanh(-0.0)` 返回 `-0.0`；`tanh(+Inf)` 返回 `+1.0`，`tanh(-Inf)` 返回 `-1.0`；NaN 返回 NaN。有限输入的结果保持在 `[-1, 1]` 内。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=256):
    y = tla.math.tanh(x)
```

---

## `tla.neg`

**源码：** [`catlass.core_api.neg`](../../../../../catlass/core_api.py)

功能说明：

vector 逐元素取负。

函数原型：

```python
tla.neg(operand: VectorSSA, *, mask: MaskSSA | None = None) -> VectorSSA
```

参数说明：

- `operand`（`VectorSSA`）：源 vector 寄存器。必填。
- `mask`（`MaskSSA | None`）：可选执行掩码；`None` 表示全有效。可选，默认 `None`。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.vec.func()` 内调用。
- 支持 `f16/f32` 和 8、16、32、64 位有符号整数。
- 64 位向量占用一个 256 字节寄存器，最多有 32 个有效通道。

调用示例：

```python
with tla.vec.func(mode="simd"):
    y = tla.neg(x_reg)
```

---

## `tla.addc`

**源码：** [`catlass.core_api.addc`](../../../../../catlass/core_api.py)

功能说明：

在每个有效 lane 上将操作数的位模式与输入进位相加，返回 `(sum, carry_out)`，即和的低 32 位与进位。

函数原型：

```python
tla.addc(lhs: VectorSSA, rhs: VectorSSA, carry_in: MaskSSA, *, mask: MaskSSA | None = None) -> tuple[VectorSSA, MaskSSA]
```

参数说明：

- `lhs`（`VectorSSA`）：左操作数。必填。
- `rhs`（`VectorSSA`）：右操作数。必填。
- `carry_in`（`MaskSSA`）：逐 lane 的输入进位谓词。必填。
- `mask`（`MaskSSA | None`）：执行掩码。默认 `None`，表示所有 lane 有效。

约束说明：

- 在 Ascend 950 上的 `tla.vec.func(mode="simd")` 内调用。
- 两个操作数须为同类型的 64-lane `i32` 或 `u32` 向量。显式传入的 `mask` 须有 64 个 lane。
- `carry_in` 和 `carry_out` 均为 64-lane `MaskSSA` 谓词（`!tla.mask<64>`），每个 lane 占 1 bit。
- `carry_in` 为 `1` 表示有输入进位，该 lane 的和加一。为 `0` 表示无输入进位。
- `carry_out` 为 `1` 表示该 lane 的和向第 33 位进位。为 `0` 表示无输出进位。
- 对 `mask` 未启用的 lane，`carry_out` 未定义。

调用示例：

```python
with tla.vec.func(mode="simd"):
    # ALLF 将所有输入位设为 0，表示无输入进位。
    carry_in = tla.create_mask(pattern=tla.mask.ALLF, dtype=tla.UInt32)
    total, carry_out = tla.addc(lhs, rhs, carry_in)
```

---

## `tla.subc`

**源码：** [`catlass.core_api.subc`](../../../../../catlass/core_api.py)

功能说明：

在每个有效 lane 上计算 `lhs - rhs - (1 - carry_in)`，返回 `(diff, carry_out)`，即差的低 32 位与进位。

函数原型：

```python
tla.subc(lhs: VectorSSA, rhs: VectorSSA, carry_in: MaskSSA, *, mask: MaskSSA | None = None) -> tuple[VectorSSA, MaskSSA]
```

参数说明：

- `lhs`（`VectorSSA`）：左操作数，被减数。必填。
- `rhs`（`VectorSSA`）：右操作数，减数。必填。
- `carry_in`（`MaskSSA`）：逐 lane 的输入进位谓词。必填。
- `mask`（`MaskSSA | None`）：执行掩码。默认 `None`，表示所有 lane 有效。

约束说明：

- 在 Ascend 950 上的 `tla.vec.func(mode="simd")` 内调用。
- 两个操作数须为同类型的 64-lane `i32` 或 `u32` 向量。显式传入的 `mask` 须有 64 个 lane。
- `carry_in` 和 `carry_out` 均为 64-lane `MaskSSA` 谓词（`!tla.mask<64>`），每个 lane 占 1 bit。
- `carry_in` 为 `1` 表示无输入借位。为 `0` 表示有输入借位，该 lane 多减一。
- `carry_out` 为 `1` 表示无输出借位。为 `0` 表示有输出借位。
- 对 `mask` 未启用的 lane，`carry_out` 未定义。

调用示例：

```python
with tla.vec.func(mode="simd"):
    # ALL 将所有输入位设为 1，表示无输入借位。
    carry_in = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.UInt32)
    diff, carry_out = tla.subc(lhs, rhs, carry_in)
```

---

## `tla.mull`

**源码：** [`catlass.core_api.mull`](../../../../../catlass/core_api.py)

功能说明：

返回每个有效 lane 的 64 位乘积的低、高 32 位 `(low, high)`。`i32` 按有符号整数相乘，`u32` 按无符号整数相乘。

函数原型：

```python
tla.mull(lhs: VectorSSA, rhs: VectorSSA, *, mask: MaskSSA | None = None) -> tuple[VectorSSA, VectorSSA]
```

参数说明：

- `lhs`（`VectorSSA`）：左操作数。必填。
- `rhs`（`VectorSSA`）：右操作数。必填。
- `mask`（`MaskSSA | None`）：执行掩码。默认 `None`，表示所有 lane 有效。

约束说明：

- 在 Ascend 950 上的 `tla.vec.func(mode="simd")` 内调用。
- 两个操作数须为同类型的 64-lane `i32` 或 `u32` 向量。显式传入的 `mask` 须有 64 个 lane。

调用示例：

```python
with tla.vec.func(mode="simd"):
    low, high = tla.mull(lhs, rhs)
```

---

## `tla.add`

**源码：** [`catlass.core_api.add`](../../../../../catlass/core_api.py)

功能说明：

vector 逐元素加法（支持 vector–vector 与 vector–scalar）。
`VectorSSA` 在不需要 `mask` 时也可通过 `+` / `__radd__` 调用本接口。

函数原型：

```python
tla.add(lhs: VectorSSA | Numeric | bool | int | float, rhs: VectorSSA | Numeric | bool | int | float, *, mask: MaskSSA | None = None) -> VectorSSA
```

参数说明：

- `lhs`（`VectorSSA | Numeric | bool | int | float`）：左操作数。必填。
- `rhs`（`VectorSSA | Numeric | bool | int | float`）：右操作数。必填。
- `mask`（`MaskSSA | None`）：可选执行掩码；`None` 表示全有效。可选，默认 `None`。

两个相同类型的 `VectorSSA[dtype, 2]` 相加后得到同类型的结果。指定掩码时，`ComplexFloat16` 须使用 128-lane 掩码，`ComplexFloat32`、`Int64` 和 `UInt64` 须使用 64-lane 掩码。

在 CANN toolkit 9.2.0 环境中不建议使用整数双 VL SIMD。受影响的控制流见[向量长度](../system.md#向量长度)。

约束说明：

- 在 SIMD 模式下，双 VL `Int64` 或 `UInt64` 向量与同类型标量或取值范围内的整数字面量运算，返回同类型、包含 64 个元素的双 VL 向量。显式执行掩码须包含 64 个 lane。
- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.vec.func()` 内调用；支持 vector–vector 与 vector–scalar。
- vector–vector 和 vector–scalar 形态均支持 `f16/bf16/f32` 和 8、16、32、64 位有符号或无符号整数。
- SIMD 模式下，两个同为 `ComplexFloat16` 或同为 `ComplexFloat32` 的向量须有相同的静态有效 lane 数，实部和虚部分别相加。单 VL 复数加法隐式使用有效 lane。[复数寄存器布局](../../../kernel_development/core_concepts/reg_tensor.md#复数寄存器布局)
- 单 VL 和双 VL 复数向量也可以与同类型的标量相加。用 `tla.ComplexFloat16(real, imag)` 或 `tla.ComplexFloat32(real, imag)` 构造标量。每个分量可以是实数字面量或对应分量精度的带类型标量。向量的每个有效复数元素都加上该标量。
- 单 VL 的 64 位向量最多包含 32 个有效 lane。
- 向量–标量形式要求带类型的标量与向量元素类型一致。Python 字面量按向量元素类型生成。

调用示例：

```python
with tla.vec.func(mode="simd"):
    # 计算前：x_reg、y_reg 已从 UB load 到寄存器。
    z = x_reg + y_reg            # 等价于 tla.add(x_reg, y_reg)
    z = x_reg + 1.0              # vector–scalar，走 __add__/__radd__
    # 带 mask：先 create_mask 得到 MaskSSA，再传 mask=（不能用运算符重载）。
    m = tla.create_mask(pattern=tla.mask.VL16, dtype=tla.Float16)
    z = tla.add(x_reg, y_reg, mask=m)
    # 计算后：有效元素为和；其余元素不参与。
```

---

## `tla.sub`

**源码：** [`catlass.core_api.sub`](../../../../../catlass/core_api.py)

功能说明：

vector 逐元素减法。
`VectorSSA` 在不需要 `mask` 时也可通过 `-`（`__sub__`）调用本接口。

函数原型：

```python
tla.sub(lhs: VectorSSA | Numeric | bool | int | float, rhs: VectorSSA | Numeric | bool | int | float, *, mask: MaskSSA | None = None) -> VectorSSA
```

参数说明：

- `lhs`（`VectorSSA | Numeric | bool | int | float`）：左操作数（被减数）。必填。
- `rhs`（`VectorSSA | Numeric | bool | int | float`）：右操作数（减数）。必填。
- `mask`（`MaskSSA | None`）：可选执行掩码；`None` 表示全有效。可选，默认 `None`。

约束说明：

- 在 SIMD 模式下，两个同类型的双 VL `Int64` 或 `UInt64` 向量生成同类型、包含 64 个元素的双 VL 结果。显式执行掩码须包含 64 个 lane。计算结果按 64 位回绕。
- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.vec.func()` 内调用。
- vector–vector 和 vector–scalar 形态均支持 `f16/bf16/f32` 和 8、16、32、64 位有符号或无符号整数。
- 单 VL 的 64 位向量最多包含 32 个有效 lane。
- 向量–标量形式要求带类型的标量与向量元素类型一致。Python 字面量按向量元素类型生成。

调用示例：

```python
with tla.vec.func(mode="simd"):
    # 计算前：x_reg / y_reg 为源 vector。
    z = x_reg - y_reg                 # 等价于 tla.sub(x_reg, y_reg)
    z = tla.sub(x_reg, y_reg, mask=m) # 需要 mask 时用函数形式
    # 计算后：z 为逐元素差。
```

---

## `tla.arch.inplace_mul_add`

**源码：** [`catlass.core_api.arch_inplace_mul_add`](../../../../../catlass/core_api.py)

功能说明：

返回新的寄存器，每个有效 lane 计算 `dst * multiplier + addend`，在最后舍入一次到输入元素类型。
第一个输入提供旧的目的寄存器值，调用后仍可使用。

函数原型：

```python
tla.arch.inplace_mul_add(dst: VectorSSA, multiplier: VectorSSA, addend: VectorSSA, *, mask: MaskSSA | None = None) -> VectorSSA
```

参数说明：

- `dst`（`VectorSSA`）：第一个乘数。必填。
- `multiplier`（`VectorSSA`）：第二个乘数。必填。
- `addend`（`VectorSSA`）：加到乘积上的值。必填。
- `mask`（`MaskSSA | None`）：可选，仅接受关键字传参。默认启用全部 lane，未选中的结果位置置零（ZEROING）。

约束说明：

- 须在 `@tla.kernel` 和 `tla.vec.func(mode="simd")` 内调用。
- 三个输入须具有相同的元素类型和有效 lane 数，支持 `Float16`、`BFloat16` 和 `Float32`。
- 把返回值用作下一次调用的 `dst` 时，上次未选中的位置会以零作为第一个乘数。要保留这些位置原来的值，可将 `tla.where(mask, result, dst)` 用作下一次调用的 `dst`。

调用示例：

```python
with tla.vec.func(mode="simd"):
    updated = tla.arch.inplace_mul_add(previous, scale, current, mask=active)
    previous = tla.where(active, updated, previous)
    out_tile.store(previous)
```

---

## `tla.mul`

**源码：** [`catlass.core_api.mul`](../../../../../catlass/core_api.py)

功能说明：

vector 逐元素乘法。
`VectorSSA` 在不需要 `mask` 时也可通过 `*` / `__rmul__` 调用本接口。

函数原型：

```python
tla.mul(lhs: VectorSSA | Numeric | bool | int | float, rhs: VectorSSA | Numeric | bool | int | float, *, mask: MaskSSA | None = None) -> VectorSSA
```

参数说明：

- `lhs`（`VectorSSA | Numeric | bool | int | float`）：左操作数。必填。
- `rhs`（`VectorSSA | Numeric | bool | int | float`）：右操作数。必填。
- `mask`（`MaskSSA | None`）：可选执行掩码；`None` 表示全有效。可选，默认 `None`。

约束说明：

- 在 SIMD 模式下，两个同类型的双 VL `Int64` 或 `UInt64` 向量生成同类型、包含 64 个元素的双 VL 结果。显式执行掩码须包含 64 个 lane。计算结果按 64 位回绕。
- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.vec.func()` 内调用。
- vector–vector 和 vector–scalar 形态均支持 `f16/bf16/f32` 和 16、32、64 位有符号或无符号整数。
- 单 VL 的 64 位向量最多包含 32 个有效 lane。
- 向量–标量形式要求带类型的标量与向量元素类型一致。Python 字面量按向量元素类型生成。
- 在 SIMD 模式下，双 VL `Int64` 或 `UInt64` 向量与同类型标量或取值范围内的整数字面量运算，返回同类型、包含 64 个元素的双 VL 向量。显式执行掩码须包含 64 个 lane。

调用示例：

```python
with tla.vec.func(mode="simd"):
    # 计算前：x_reg 为激活；scale 可为 vector 或标量。
    z = x_reg * y_reg      # 等价于 tla.mul(x_reg, y_reg)
    z = x_reg * 2.0        # vector–scalar
    z = tla.mul(x_reg, y_reg, mask=m)
    # 计算后：z 为逐元素积。
```

---

## `tla.arch.axpy`

**源码：** [`catlass.core_api.arch_axpy`](../../../../../catlass/core_api.py)

功能说明：

使用 Ascend C Reg Axpy 逐元素计算 `alpha * x + y`，返回与输入元素类型相同的完整寄存器。

函数原型：

```python
tla.arch.axpy(x: VectorSSA, y: VectorSSA, alpha: Numeric | float | int, *, mask: MaskSSA | None = None) -> VectorSSA
```

参数说明：

- `alpha` 为共享标量。带类型的标量须与输入元素类型一致。浮点寄存器接受 Python `float` 字面量，整数寄存器接受 Python `int` 字面量。
- `mask` 按输入位置生效。FP16、FP32 和 64 位整数分别使用 128、64 和 32 个 lane 的掩码。默认值 `None` 启用已知有效输入范围内的所有位置。被掩码屏蔽或超出已知有效前缀的位置输出零。

约束说明：

- `x` 和 `y` 的元素类型须相同，支持 FP16、FP32、Int64 和 UInt64。
- 须在 `@tla.kernel` 内的 `tla.vec.func(mode="simd")` 中调用。

调用示例：

```python
with tla.vec.func(mode="simd"):
    result = tla.arch.axpy(x, y, 0.5, mask=mask)
```

---

## `tla.arch.sub_abs`

**源码：** [`catlass.core_api.arch_sub_abs`](../../../../../catlass/core_api.py)

功能说明：

逐元素计算 `abs(lhs - rhs)`，返回与输入元素类型相同的完整寄存器。

函数原型：

```python
tla.arch.sub_abs(lhs: VectorSSA, rhs: VectorSSA, *, mask: MaskSSA | None = None) -> VectorSSA
```

参数说明：

- `mask` 按输入位置生效，分别使用 128、64 和 32 个 lane 的掩码。默认值 `None` 启用已知有效输入范围内的所有位置。被掩码屏蔽或超出已知有效前缀的位置输出零。

约束说明：

- `lhs` 和 `rhs` 的元素类型须相同，支持 FP16、FP32 和 Int64。
- 须在 `@tla.kernel` 内的 `tla.vec.func(mode="simd")` 中调用。

调用示例：

```python
with tla.vec.func(mode="simd"):
    result = tla.arch.sub_abs(lhs, rhs, mask=mask)
```

---

## `tla.arch.muls_cast`

**源码：** [`catlass.core_api.arch_muls_cast`](../../../../../catlass/core_api.py)

功能说明：

使用 Ascend C Reg MulsCast 将 FP32 向量与 FP32 标量相乘，按 `CAST_ROUND` 转为 FP16，返回包含 128 个 lane 的 FP16 寄存器。

函数原型：

```python
tla.arch.muls_cast(src: VectorSSA, scalar: Float32 | float, *, reg_slot: RegSlot = RegSlot.ZERO, mask: MaskSSA | None = None) -> VectorSSA
```

参数说明：

- `src` 须为 FP32 寄存器。
- `scalar` 接受 FP32 标量或 Python `float` 字面量。
- `reg_slot` 默认为 `ZERO`，将选中的输入位置 `i` 写入输出位置 `2*i`。`ONE` 写入 `2*i + 1`。
- `mask` 使用 64 个输入 lane。默认值 `None` 启用已知有效输入范围内的所有位置。

约束说明：

- 使用结果时，读取有效输入对应的目标位置。
- 须在 `@tla.kernel` 内的 `tla.vec.func(mode="simd")` 中调用。

调用示例：

```python
with tla.vec.func(mode="simd"):
    result = tla.arch.muls_cast(src, 0.5, reg_slot=tla.params.RegSlot.ONE)
```

---

## `tla.arch.mul_inplace_add`

**源码：** [`catlass.core_api.arch_mul_inplace_add`](../../../../../catlass/core_api.py)

功能说明：

返回新的寄存器，每个有效 lane 计算 `accumulator + lhs * rhs`。
浮点结果在融合乘加结束时舍入一次。整数结果按输入元素位宽回绕。调用后仍可使用原来的 `accumulator`。

函数原型：

```python
tla.arch.mul_inplace_add(accumulator: VectorSSA, lhs: VectorSSA, rhs: VectorSSA, *, mask: MaskSSA | None = None) -> VectorSSA
```

参数说明：

- `accumulator`（`VectorSSA`）：保存加数的寄存器。必填。
- `lhs`（`VectorSSA`）：第一个乘数。必填。
- `rhs`（`VectorSSA`）：第二个乘数。必填。
- `mask`（`MaskSSA | None`）：执行掩码，未选中的结果 lane 为零（ZEROING）。
  `None` 表示所有 lane 有效。可选，默认 `None`。

约束说明：

- 三个输入可为同类型的双 VL `Int64` 或 `UInt64` 向量。返回同类型的双 VL 向量。显式掩码包含 64 个 lane。
- 须在 `@tla.kernel` 和 `tla.vec.func(mode="simd")` 内调用。
- 三个输入的元素类型和有效 lane 数须相同。
- 支持 `Float16`、`BFloat16`、`Float32`、`Int16`、`UInt16`、`Int32`、`UInt32`、`Int64` 和 `UInt64`。在 Ascend 950 上，64 位类型使用软件仿真。
- 连续累加时，如果某个位置本次未被掩码选中，下次再选中时会从零开始累加。要保留该位置原来的累加值，可在下一次调用前使用 `tla.where(mask, result, accumulator)`。

调用示例：

```python
with tla.vec.func(mode="simd"):
    accumulator = accumulator_tile.load()
    left = left_tile.load()
    right = right_tile.load()
    accumulator = tla.arch.mul_inplace_add(accumulator, left, right, mask=active)
    output_tile.store(accumulator, mask=active)
```

---

## `tla.relu`

**源码：** [`catlass.core_api.relu`](../../../../../catlass/core_api.py)

功能说明：

逐元素计算 ReLU，返回与 `src` 相同类型的向量。FP16、FP32 和 Int32 使用原生 `VRELU` 指令。Int64 使用有符号 64 位最大值计算，与零取最大值。

函数原型：

```python
tla.relu(src: VectorSSA, *, mask: MaskSSA | None = None) -> VectorSSA
```

参数说明：

- `src`（`VectorSSA`）为 FP16、FP32、Int32 或 Int64 输入寄存器，必需。
- `mask`（`MaskSSA | None`）为对应输入寄存器的执行掩码。默认值 `None` 启用寄存器中的所有元素位置。掩码未启用的位置输出零。

约束：

- 在 `@tla.kernel` 的 `tla.vec.func(mode="simd")` 作用域中调用。
- FP16 对应 128 个掩码位置，FP32 和 Int32 对应 64 个，Int64 对应 32 个。Int64 的输入向量需占满一个 32 元素寄存器。输入只含部分有效元素时，通过掩码限制参与计算的位置。

示例：

```python
with tla.vec.func(mode="simd"):
    y = tla.relu(x, mask=mask)
```

---

## `tla.prelu`

**源码：** [`catlass.core_api.prelu`](../../../../../catlass/core_api.py)

功能说明：

使用原生 `VPRELU` 指令逐元素计算 PReLU。正值和 `+0.0` 原样返回。负值和 `-0.0` 与对应元素的斜率相乘。斜率为 `+inf` 时，`-0.0` 的结果为 `NaN`。

函数原型：

```python
tla.prelu(src: VectorSSA, slope: VectorSSA, *, mask: MaskSSA | None = None) -> VectorSSA
```

参数说明：

- `src`（`VectorSSA`）为 FP16 或 FP32 输入寄存器，必需。
- `slope`（`VectorSSA`）为逐元素斜率寄存器，元素类型须与 `src` 一致，必需。
- `mask`（`MaskSSA | None`）为对应输入寄存器的执行掩码。默认值 `None` 启用寄存器中的所有元素位置。掩码未启用的位置输出零。

约束：

- 在 `@tla.kernel` 的 `tla.vec.func(mode="simd")` 作用域中调用。
- 返回值与 `src` 类型相同。FP16 对应 128 个掩码位置，FP32 对应 64 个掩码位置。输入寄存器只含部分有效元素时，传入掩码，仅启用两个输入都有效的位置。

示例：

```python
with tla.vec.func(mode="simd"):
    y = tla.prelu(x, slopes, mask=mask)
```

---

## `tla.leaky_relu`

**源码：** [`catlass.core_api.leaky_relu`](../../../../../catlass/core_api.py)

功能说明：

使用原生 `VLRELU` 指令逐元素计算 Leaky ReLU。正值和 `+0.0` 原样返回。负值和 `-0.0` 与共享标量斜率相乘。斜率为 `+inf` 时，`-0.0` 的结果为 `NaN`。

函数原型：

```python
tla.leaky_relu(src: VectorSSA, slope: Float16 | Float32 | float, *, mask: MaskSSA | None = None) -> VectorSSA
```

参数说明：

- `src`（`VectorSSA`）为 FP16 或 FP32 输入寄存器，必需。
- `slope`（`Float16 | Float32 | float`）为标量斜率，必需。带类型的斜率须与 `src` 的元素类型一致。Python `float` 字面量按 `src` 的元素类型生成。
- `mask`（`MaskSSA | None`）为对应输入寄存器的执行掩码。默认值 `None` 启用寄存器中的所有元素位置。掩码未启用的位置输出零。

约束：

- 在 `@tla.kernel` 的 `tla.vec.func(mode="simd")` 作用域中调用。
- 返回值与 `src` 类型相同。FP16 对应 128 个掩码位置，FP32 对应 64 个掩码位置。输入寄存器只含部分有效元素时，传入掩码，仅启用有效位置。

示例：

```python
with tla.vec.func(mode="simd"):
    y = tla.leaky_relu(x, 0.25, mask=mask)
```

---

## `tla.max`

**源码：** [`catlass.core_api.max`](../../../../../catlass/core_api.py)

功能说明：

SIMD 向量最大值，或 SIMT 标量最大值。

函数原型：

```python
tla.max(lhs: VectorSSA | Numeric | bool | int | float, rhs: VectorSSA | Numeric | bool | int | float, *, mask: MaskSSA | None = None) -> VectorSSA | Numeric
```

参数说明：

- `lhs`（`VectorSSA | Numeric | bool | int | float`）：左操作数。必填。
- `rhs`（`VectorSSA | Numeric | bool | int | float`）：右操作数。必填。
- `mask`（`MaskSSA | None`）：可选执行掩码；`None` 表示全有效。仅 SIMD。可选，默认 `None`。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.vec.func()` 内调用。
- SIMD（`mode="simd"`）：至少一侧须为 `VectorSSA`（vector–vector 或 vector–scalar）；两个裸标量会被拒绝。支持 `f16/bf16/f32` 和 8、16、32、64 位有符号或无符号整数。vector–scalar 要求带类型的标量与向量元素类型一致；Python 字面量按向量元素类型生成。64 位向量占用一个 256 字节寄存器，最多有 32 个有效通道。
- SIMT（`mode="simt"`）：两个标量操作数生成 `tla.simt_max`（同类型有符号整数或浮点；拒绝无符号 / `Bool`）。
- 内核里做运行期标量上下界时请用 Python `max` / `min`（转换为 `Numeric` 后须同类型），不要用 `tla.max`。

调用示例：

```python
with tla.vec.func(mode="simd"):
    z = tla.max(x_reg, y_reg)
```

---

## `tla.min`

**源码：** [`catlass.core_api.min`](../../../../../catlass/core_api.py)

功能说明：

SIMD 向量最小值，或 SIMT 标量最小值。

函数原型：

```python
tla.min(lhs: VectorSSA | Numeric | bool | int | float, rhs: VectorSSA | Numeric | bool | int | float, *, mask: MaskSSA | None = None) -> VectorSSA | Numeric
```

参数说明：

- `lhs`（`VectorSSA | Numeric | bool | int | float`）：左操作数。必填。
- `rhs`（`VectorSSA | Numeric | bool | int | float`）：右操作数。必填。
- `mask`（`MaskSSA | None`）：可选执行掩码；`None` 表示全有效。仅 SIMD。可选，默认 `None`。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.vec.func()` 内调用。
- SIMD（`mode="simd"`）：至少一侧须为 `VectorSSA`（vector–vector 或 vector–scalar）；两个裸标量会被拒绝。支持 `f16/bf16/f32` 和 8、16、32、64 位有符号或无符号整数。vector–scalar 要求带类型的标量与向量元素类型一致；Python 字面量按向量元素类型生成。64 位向量占用一个 256 字节寄存器，最多有 32 个有效通道。
- SIMT（`mode="simt"`）：两个标量操作数生成 `tla.simt_min`（同类型有符号整数或浮点；拒绝无符号 / `Bool`）。
- 内核里做运行期标量上下界时请用 Python `min` / `max`（转换为 `Numeric` 后须同类型），不要用 `tla.min`。

调用示例：

```python
with tla.vec.func(mode="simd"):
    z = tla.min(x_reg, y_reg)
```

---

## `tla.div`

**源码：** [`catlass.core_api.div`](../../../../../catlass/core_api.py)

功能说明：

vector 逐元素除法。
`VectorSSA` 在不需要 `mask` 时也可通过 `/`（`__truediv__`）调用本接口。

函数原型：

```python
tla.div(lhs: VectorSSA | Numeric | bool | int | float, rhs: VectorSSA | Numeric | bool | int | float, *, mask: MaskSSA | None = None) -> VectorSSA
```

参数说明：

- `lhs`（`VectorSSA | Numeric | bool | int | float`）：左操作数（被除数）。必填。
- `rhs`（`VectorSSA | Numeric | bool | int | float`）：右操作数（除数）。必填。
- `mask`（`MaskSSA | None`）：可选执行掩码；`None` 表示全有效。可选，默认 `None`。

约束说明：

- 在 SIMD 模式下，两个同类型的双 VL `Int64` 或 `UInt64` 向量生成同类型、包含 64 个元素的双 VL 结果。显式执行掩码须包含 64 个 lane。有符号整数商向零截断，无符号整数商向下取整。
- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.vec.func()` 内调用。
- vector–vector 和 vector–scalar 形态均支持 `f16/f32` 和 16、32、64 位有符号或无符号整数。
- 单 VL 的 64 位向量最多包含 32 个有效 lane。
- 向量–标量形式要求带类型的标量与向量元素类型一致。Python 字面量按向量元素类型生成。

调用示例：

```python
with tla.vec.func(mode="simd"):
    # 计算前：x_reg 为被除数；y_reg / 标量为除数。
    z = x_reg / y_reg                 # 等价于 tla.div(x_reg, y_reg)
    z = tla.div(x_reg, y_reg, mask=m)
    # 计算后：z 为逐元素商。
```
