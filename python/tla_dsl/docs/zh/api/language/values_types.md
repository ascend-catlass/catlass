---
nav_order: 2
---

<!--
Manually maintained Chinese Language reference.
Generated English source of truth: docs/en/api/language/values_types.md
(from python/tla_dsl/tools/generate_kernel_api_reference.py + English docstrings).
Translate/update this file by hand when the English reference changes.
Do not regenerate this file from a glossary.
-->

# 值与数据类型

[语言参考](index.md) | [API 速查](../quick_reference.md)

`Numeric` 是 CATLASS Python 在 `@tla.kernel` 内使用的**标量**类型与值的基类。
具体类型包括整数（`tla.Int8` / `Int16` / `Int32` / `Int64` 及无符号变体）、
浮点（`tla.Float16` / `BFloat16` / `Float32`，以及更窄格式）和 `tla.Bool`。
用类型构造值，例如 `tla.Int32(0)`、`tla.Float32(1.5)`。

循环下标、坐标，以及会在运行时 `if` / `tla.range` / `while` 中更新的单元素状态，
请使用 `Numeric` 值。Python 字面量用 `as_numeric` 提升；改类型用 `Numeric.to`；
按位宽重解释用 `Numeric.bitcast`；按位 / 数学运算如 `~Integer`、`Float.sqrt`。

运算符 `+` `-` `*` `/` `//` `**` 与比较运算走核内标量单元；但在
`tla.vec.func(mode="simt")` 区域内各自变为对应的逐线程 op（`tla.simt_add`、
`tla.simt_cmp` 等）。见 [SIMT 向量计算](simt.md#simt-向量计算)。

约束说明：

- 优先使用具体类型（`Int32`、`Float32` 等）。抽象基类 `Numeric` / `Integer` /
  `Float` 不可直接构造。
- 参与设备侧控制流或计算时，须在 `@tla.kernel` 函数体内使用。
- 在运行时 `if` / `tla.range` / `while` 中对名字重新赋值时，该值须是 `Numeric`
  （由 `as_numeric` 或具体类型如 `tla.Int32(...)` 得到）。普通 Python
  `int` / `float` / `bool` 无法作为运行时状态跨过上述控制流。

## 本页符号

| 符号 | 说明 |
|------|------|
| [`tla.cast`](#tlacast) | 由 `obj` 构造类型为 `type_` 的具体 `Numeric`。 |
| [`tla.Numeric.to`](#tlanumericto) | 将 CATLASS Python 的 `Numeric` 转换为 `dtype` 指定的类型。 |
| [`tla.Numeric.bitcast`](#tlanumericbitcast) | 将标量 `Numeric` 的位型重新解释为**相同位宽**的另一种具体类型（不做数值转换）。 |
| [`tla.as_numeric`](#tlaas_numeric) | 将 Python 标量转换为 CATLASS Python 的 `Numeric`。 |
| [`tla.Integer.__invert__`](#tlainteger__invert__) | 整数 `Numeric` 的按位取反：写 `~Integer`。 |
| [`tla.Float.sqrt`](#tlafloatsqrt) | 标量浮点的平方根。 |
| [`tla.Float.floor`](#tlafloatfloor) | 标量浮点向负无穷取整。 |
| [`tla.Float.trunc`](#tlafloattrunc) | 标量浮点向零取整。 |
| [`tla.Float.roundeven`](#tlafloatroundeven) | 标量浮点就近取整到最近整数，中点取偶。 |
| [`tla.Float.round`](#tlafloatround) | 标量浮点就近取整到最近整数，中点远离零。 |
| [`tla.ceil_div`](#tlaceil_div) | 将两个整数相除并向上取整。 |
| [`tla.fast_div_get_divisor`](#tlafast_div_get_divisor) | 为固定除数 `divisor` 预计算无符号快速除法所需的 `FastDivDivisor`。 |

## `tla.cast`

**源码：** [`catlass.base_dsl.typing.cast`](../../../../catlass/base_dsl/typing.py)

功能说明：

由 `obj` 构造类型为 `type_` 的具体 `Numeric`。

函数原型：

```python
tla.cast(obj: Any, type_: type['Numeric']) -> 'Numeric'
```

参数说明：

- `obj`（`Any`）：源值（Python 标量或 `Numeric`）。必填。
- `type_`（`type[Numeric]`）：具体目标 `Numeric` 子类。必填。

约束说明：

- 建议在 `@tla.kernel` 函数体内调用。
- `type_` 须为具体 `Numeric` 子类（不是抽象基类 `Numeric` / `Integer` /
  `Float`），除非 `obj` 已属于该抽象族。
- 不支持的源/目标组合会抛出 `TypeError`。

调用示例：

```python
@tla.kernel
def kernel() -> None:
    x = tla.cast(0, tla.Int32)
    y = tla.cast(1.5, tla.Float32)
    tla.make_coord(x, y.to(tla.Int32))
```

---

## `tla.Numeric.to`

**源码：** [`catlass.base_dsl.typing.Numeric.to`](../../../../catlass/base_dsl/typing.py)

功能说明：

将 CATLASS Python 的 `Numeric` 转换为 `dtype` 指定的类型。

函数原型：

```python
tla.Numeric.to(dtype: Any, *, round_mode: Any = None) -> Any
```

参数说明：

- `dtype`（`type[Numeric] | type[int] | type[float] | type[bool]`）：
  目标类型。传入具体的 `Numeric` 子类时，返回该类型的值。传入 Python
  `int` / `float` / `bool` 时，若值仍是 Host 常量，则提取 Host 侧 Python
  标量。必填。
- `round_mode`（`ScalarRoundMode | None`）：浮点舍入模式：
  `NEAREST_EVEN`、`NEAREST_AWAY`、`FLOOR`、`CEIL`、`ODD`；省略或
  `TRUNC` 表示 float→int 向零截断。可选，默认 `None`。

约束说明：

- 优先在 `@tla.kernel` 函数体内调用。
- 转换为 CATLASS Python 标量时，`dtype` 须为 `Numeric` 类的具体子类。
- 此处使用 `tla.params.ScalarRoundMode`；不要传入 `tla.params.RoundMode`。
- 在 SIMT 区域外，设备端标量从 `Float32` 转为 `BFloat16` 时固定按最近值舍入，
  中点取偶。所有 NaN 都转换为 `0x7FFF`，原有符号和载荷被丢弃。
  `BFloat16` 转为 `Float32` 时保留符号位、指数位和尾数位。两种类型之间的编译期转换也采用这些规则。
- 在 SIMT 区域外，将设备端 `HiFloat8`、`Float4E1M2x2` 或 `Float4E2M1x2`
  转为 `Float32` 时，源标量可以来自运行时分支或由循环携带。
  打包 FP4 转换解码字节的低 4 位，跳过高 4 位中的第二个 FP4 值。
- 这五条转换要求 `round_mode=None`。
- 不支持的源/目标组合会抛出 `TypeError`。

调用示例：

```python
@tla.kernel
def kernel(n: int) -> None:
    x = tla.as_numeric(n).to(tla.Int32)
    y = tla.Float32(1.5).to(
        tla.Int32, round_mode=tla.params.ScalarRoundMode.FLOOR
    )
    tla.make_coord(x, y)
```

---

## `tla.Numeric.bitcast`

**源码：** [`catlass.base_dsl.typing.Numeric.bitcast`](../../../../catlass/base_dsl/typing.py)

功能说明：

将标量 `Numeric` 的位型重新解释为**相同位宽**的另一种具体类型（不做数值转换）。

函数原型：

```python
tla.Numeric.bitcast(dtype: type['Numeric']) -> 'Numeric'
```

参数说明：

- `dtype`（`type[Numeric]`）：相同位宽的具体目标类型。必填。

约束说明：

- 优先在 `@tla.kernel` 函数体内调用。
- `dtype` 须为具体 `Numeric`，且与源值位宽相同；否则抛出 `TypeError` /
  `ValueError`。
- 同类型 bitcast 为 no-op，返回 `self`。

调用示例：

```python
bits = tla.Float32(1.0).bitcast(tla.Int32)
```

---

## `tla.as_numeric`

**源码：** [`catlass.base_dsl.typing.as_numeric`](../../../../catlass/base_dsl/typing.py)

功能说明：

将 Python 标量转换为 CATLASS Python 的 `Numeric`。

函数原型：

```python
tla.as_numeric(obj: Any) -> Numeric
```

参数说明：

- `obj`（`bool | int | float | Numeric`）：Python 标量或已有的 `Numeric`。必填。

约束说明：

- 结果用作运行时状态（控制流重绑定、循环边界等）时，优先在 `@tla.kernel`
  函数体内调用。
- 也可在 Host 侧从 Python 标量构造，用于 staging。
- 已有的 `Numeric` 原样返回。Python `bool` 转为 `Bool`，`float` 转为 `Float32`。
  有符号 32 位范围内的 Python `int` 转为 `Int32`，超出该范围时转为 `Int64`。
- 不接受用户自定义对象与非标量容器；无法转换时抛出 `ValueError`。

调用示例：

```python
@tla.kernel
def kernel(limit: int) -> None:
    index = tla.as_numeric(0)
    if limit > 0:
        index = index + 1
    tla.make_coord(index, 0)
```

---

## `tla.Integer.__invert__`

**源码：** [`catlass.base_dsl.typing.Integer.__invert__`](../../../../catlass/base_dsl/typing.py)

功能说明：

整数 `Numeric` 的按位取反：写 `~Integer`。

函数原型：

```python
tla.Integer.__invert__() -> 'Integer'
```

参数说明：

- 无。对具体整数 `Numeric` 使用一元 `~` 运算符。

约束说明：

- 建议在 `@tla.kernel` 函数体内调用。
- 接收者须为具体整数 `Numeric`。

调用示例：

```python
@tla.kernel
def kernel() -> None:
    flags = ~tla.Int32(0)
    tla.make_coord(flags, 0)
```

---

## `tla.Float.sqrt`

**源码：** [`catlass.base_dsl.typing.Float.sqrt`](../../../../catlass/base_dsl/typing.py)

功能说明：

标量浮点的平方根。

函数原型：

```python
tla.Float.sqrt() -> 'Float'
```

参数说明：

- （除 `self` 外无额外参数）

约束说明：

- 设备侧值须在 `@tla.kernel` 函数体内调用。
- 在非 `mode="simt"` 时仅支持 `Float32`（`Float16` / `BFloat16` 抛 `TypeError`）；
  请先 `.to(tla.Float32)`，或在 `tla.vec.func(mode="simt")` 内调用。

调用示例：

```python
@tla.kernel
def kernel() -> None:
    r = tla.Float32(4.0).sqrt()
    tla.make_coord(r.to(tla.Int32), 0)
```

---

## `tla.Float.floor`

**源码：** [`catlass.base_dsl.typing.Float.floor`](../../../../catlass/base_dsl/typing.py)

功能说明：

标量浮点向负无穷取整。

函数原型：

```python
tla.Float.floor() -> 'Float'
```

参数说明：

- （除 `self` 外无额外参数）

约束说明：

- 须在 `@tla.kernel` 函数体内调用。
- 运行时标量仅支持在 `tla.vec.func(mode="simt")` 内调用（f16/f32/bf16）；
  在该区域外调用抛 `TypeError`。
- f16/f32/bf16 浮点常量先转换为声明的元素类型，再用 Python `math.floor()` 取整；
  NaN 与 ±Inf 原样返回，`-0.0` 返回 `+0.0`。
- 其他浮点类型（如 `Float64`）无论运行时标量还是常量都抛 `TypeError`。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=64):
    tid, _, _ = tla.arch.thread_idx()
    out[tid] = tla.Float32(-1.5).floor()
```

---

## `tla.Float.trunc`

**源码：** [`catlass.base_dsl.typing.Float.trunc`](../../../../catlass/base_dsl/typing.py)

功能说明：

标量浮点向零取整。

与 `tla.math.trunc` 为同一操作（也可通过 `tla.trunc` 调用；两者是同一个函数对象），作用于标量值。

函数原型：

```python
tla.Float.trunc() -> 'Float'
```

参数说明：

- （除 `self` 外无额外参数）

约束说明：

- 运行时值须在 `@tla.kernel` 函数体内调用。
- 仅支持 `Float16`、`Float32` 和 `BFloat16`；其他浮点类型抛 `TypeError`。
- 运行时形态仅支持在 `tla.vec.func(mode="simt")` 内调用；SIMT 区域外调用会被拒绝：
  直接调用抛 `TypeError`，编译 kernel 时报告为 `UnsupportedExecutionLowering`。
- 浮点常量在编译期折叠：先按声明类型的精度物化（`BFloat16(1.999)`
  视为 `2.0`），再向零取整；`1.7` 折叠为 `1.0`，`-1.3` 为 `-1.0`，
  `0.25` 与 `-0.25` 为 `0.0`。结果为零时为 `+0.0`，因此 `-0.0` 与 `-0.5`
  折叠为 `+0.0`。NaN 返回 NaN，`+Inf` 返回 `+Inf`，`-Inf` 返回 `-Inf`。
  常量折叠按默认非饱和口径处理特殊值，不模拟运行时全局浮点饱和设置；
  全局浮点饱和仅作用于运行时值。
- 对运行时值，取整结果为零时为 `+0.0`。f32 的 NaN、`+Inf`、`-Inf` 保持不变；
  f16/bf16 跟随全局浮点饱和设置：启用饱和时 NaN 返回 `0`，`+Inf` 返回最大有限值，
  `-Inf` 返回绝对值最大的负有限值；未启用饱和（默认）时 NaN 返回 NaN，
  `+Inf` 返回 `+Inf`，`-Inf` 返回 `-Inf`。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=64):
    tid, _, _ = tla.arch.thread_idx()
    out[tid] = tla.Float32(1.7).trunc()
```

---

## `tla.Float.roundeven`

**源码：** [`catlass.base_dsl.typing.Float.roundeven`](../../../../catlass/base_dsl/typing.py)

功能说明：

标量浮点就近取整到最近整数，中点取偶。

与 `tla.math.roundeven` 为同一操作（也可通过 `tla.roundeven` 调用；两者是同一个函数对象），作用于标量值。

函数原型：

```python
tla.Float.roundeven() -> 'Float'
```

参数说明：

- （除 `self` 外无额外参数）

约束说明：

- 运行时值须在 `@tla.kernel` 函数体内调用。
- 仅支持 `Float16`、`Float32` 和 `BFloat16`；其他浮点类型抛 `TypeError`。
- 运行时形态仅支持在 `tla.vec.func(mode="simt")` 内调用；SIMT 区域外调用会被拒绝：
  直接调用抛 `TypeError`，编译 kernel 时报告为 `UnsupportedExecutionLowering`。
- 浮点常量在编译期折叠：先按声明类型的精度物化（`Float16(1.4999)`
  视为 `1.5`），再按中点取偶取整；结果为零时为 `+0.0`，因此
  `-0.0` 与 `-0.5` 折叠为 `+0.0`；NaN 返回 NaN，`+Inf` 返回 `+Inf`，
  `-Inf` 返回 `-Inf`。常量折叠按默认非饱和口径处理特殊值，不模拟运行时
  全局浮点饱和设置；全局浮点饱和仅作用于运行时值。
- 对运行时值，取整结果为零时为 `+0.0`。f32 的 NaN、`+Inf`、`-Inf` 保持不变；
  f16/bf16 跟随全局浮点饱和设置：启用饱和时 NaN 返回 `0`，`+Inf` 返回最大有限值，
  `-Inf` 返回绝对值最大的负有限值；未启用饱和（默认）时 NaN 返回 NaN，
  `+Inf` 返回 `+Inf`，`-Inf` 返回 `-Inf`。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=64):
    tid, _, _ = tla.arch.thread_idx()
    out[tid] = tla.Float32(1.5).roundeven()
```

---

## `tla.Float.round`

**源码：** [`catlass.base_dsl.typing.Float.round`](../../../../catlass/base_dsl/typing.py)

功能说明：

标量浮点就近取整到最近整数，中点远离零。

与 `tla.math.round` 为同一操作（也可通过 `tla.round` 调用；两者是同一个函数对象），作用于标量值。

函数原型：

```python
tla.Float.round() -> 'Float'
```

参数说明：

- （除 `self` 外无额外参数）

约束说明：

- 运行时值须在 `@tla.kernel` 函数体内调用。
- 仅支持 `Float16`、`Float32` 和 `BFloat16`；其他浮点类型抛 `TypeError`。
- 运行时形态仅支持在 `tla.vec.func(mode="simt")` 内调用；SIMT 区域外调用会被拒绝：
  直接调用抛 `TypeError`，编译 kernel 时报告为 `UnsupportedExecutionLowering`。
- 浮点常量在编译期折叠：先按声明类型的精度物化（`Float16(0.4999)`
  视为 `0.5`），再按中点远离零取整（`0.5` 得 `1`，`-0.5` 得 `-1`，
  `2.5` 得 `3`，`-2.5` 得 `-3`）；结果为零时为 `+0.0`，因此
  `-0.0` 与 `-0.4` 折叠为 `+0.0`；NaN 返回 NaN，`+Inf` 返回 `+Inf`，
  `-Inf` 返回 `-Inf`。常量折叠按默认非饱和口径处理特殊值，不模拟运行时全局浮点饱和设置；
  全局浮点饱和仅作用于运行时值。
- 对运行时值，取整结果为零时为 `+0.0`。f32 的 NaN、`+Inf`、`-Inf` 保持不变；
  f16/bf16 跟随全局浮点饱和设置：启用饱和时 NaN 返回 `0`，
  `+Inf` 返回最大有限值，`-Inf` 返回绝对值最大的负有限值；未启用饱和（默认）时
  NaN 返回 NaN，`+Inf` 返回 `+Inf`，`-Inf` 返回 `-Inf`。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=64):
    tid, _, _ = tla.arch.thread_idx()
    out[tid] = tla.Float32(0.5).round()
```

---

## `tla.ceil_div`

**源码：** [`catlass.core_api.ceil_div`](../../../../catlass/core_api.py)

功能说明：

将两个整数相除并向上取整。除数为 0 时返回 0。两个参数均为 Python `int` 时返回 Python `int`，其余情况返回 `tla.Int32`。

函数原型：

```python
tla.ceil_div(num1: int | Int32, num2: int | Int32) -> int | Int32
```

参数说明：

- `num1`：被除数，类型为 Python `int` 或 `tla.Int32`。
- `num2`：除数，类型为 Python `int` 或 `tla.Int32`。

约束说明：

- 两个操作数均须在 0～2,147,483,647 范围内（含上下限）。调用方须保证运行时传入的值也满足此约束。超出此范围的行为未规定。
- 常量操作数可在宿主端使用，也可在 kernel 追踪时折叠。运行时操作数可在 kernel 标量代码中使用。

调用示例：

```python
import catlass.tla as tla

tile_count = tla.ceil_div(129, 64)
zero = tla.ceil_div(129, 0)
```

---

## `tla.fast_div_get_divisor`

**源码：** [`catlass.core_api.fast_div_get_divisor`](../../../../catlass/core_api.py)

功能说明：

为固定除数 `divisor` 预计算无符号快速除法所需的 `FastDivDivisor`。返回对象提供 `magic`、`shift` 和归一化后的 `divisor_mlir`，应通过反射运算符使用：`x // fd` 计算 `(x + mulhi_w(x, magic)) >> shift`，`x % fd` 返回 `x - quotient * divisor`。商与余数均为与除数同宽的 `UInt32` / `UInt64`。

当除数位于 `[1, INT32_MAX]`（`i32`）或 `[1, INT64_MAX]`（`i64`），且被除数不超过 `INT32_MAX` / `INT64_MAX` 时，预计算结果精确。除数必须非零且非负（即大于 0），`shift` 小于操作数位宽。运行期值不会做动态校验，须由调用方保证这些约束。`magic` 是同宽的无符号位模式，可能超过 `INT_MAX`；`shift` 是预计算得到的移位量。

应在 `tla.vec.func` 之外创建该对象。其 `x // fd` / `x % fd` 运算符随后也可在 `tla.vec.func(mode="simt")` 内使用，此时走 per-thread 的 `__umulhi` / `__umul64hi` 路径。

函数原型：

```python
tla.fast_div_get_divisor(divisor: Any) -> FastDivDivisor
```

参数说明：

- `divisor`：`UInt32` / `UInt64` 标量、裸整数 SSA、运行期 kernel 标量参数或 Python `int`。`Numeric` 或 SSA 按位宽转换；Python `int` 按数值范围转换。

约束说明：

- 必须在 `@tla.kernel` 装饰的 kernel 函数内调用。
- 必须位于 `tla.cube()` 或 `tla.vector()` 区域，且在 `tla.vec.func` 之外（预计算本身是标量单元代码）。
- 反射运算符 `x // fd` / `x % fd` 额外支持放在 `tla.vec.func(mode="simt")` 内。
- 除数必须非零、非负，且不超过 `INT32_MAX`（32 位变体）或 `INT64_MAX`（64 位变体）；大于 `INT32_MAX` 的 Python `int` 会选择 64 位变体。运行期值不做校验。
- `shift` 小于操作数位宽（32 或 64 位）。
- 后续 `x // fd` / `x % fd` 的被除数同样不得超过 `INT32_MAX` / `INT64_MAX`（运行期值由调用方保证）。
- 仅支持 Ascend 950（3510）。

调用示例：

```python
with tla.vector():
    fd = tla.fast_div_get_divisor(divisor)
    quotient = x // fd   # 反射 __rfloordiv__
    remainder = x % fd   # 反射 __rmod__
    magic, shift = fd.magic, fd.shift
```
