---
nav_order: 54
---

<!--
Manually maintained Chinese Language reference.
Generated English source of truth: docs/en/api/language/simd/compare_select.md
(from python/tla_dsl/tools/generate_kernel_api_reference.py + English docstrings).
Translate/update this file by hand when the English reference changes.
Do not regenerate this file from a glossary.
-->

# 比较与选择

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

## 本页符号

| 符号 | 说明 |
|------|------|
| [`tla.where`](#tlawhere) | 按 mask 在两路 vector 或 predicate mask 间逐元素选择；在 SIMT 区域内也可在两路 per-thread 标量间选择。 |
| [`tla.cmp`](#tlacmp) | 逐元素比较操作数并返回 `MaskSSA`。 |

## `tla.where`

**源码：** [`catlass.core_api.where`](../../../../../catlass/core_api.py)

功能说明：

按 mask 在两路 vector 或 predicate mask 间逐元素选择；在 SIMT 区域内也可在两路 per-thread 标量间选择。

函数原型：

```python
tla.where(mask: Any, x: Any, y: Any) -> Any
```

参数说明：

- `mask`（`MaskSSA | Bool`）：选择掩码；真取 `x`，假取 `y`。可为整 vector 的 `MaskSSA`，或 SIMT 区域内比较得到的 `Bool`。必填。
- `x`（`VectorSSA | MaskSSA | Numeric`）：掩码为真时的取值。必填。
- `y`（`VectorSSA | MaskSSA | Numeric`）：掩码为假时的取值。必填。

约束说明：

- 在 SIMD 模式下，可用 64-lane `MaskSSA` 从两个同类型的双 VL `Int64` 或 `UInt64` 向量中逐元素选择。掩码为真时选 `x`，为假时选 `y`。
- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.vec.func()` 内调用；SIMD 路径的操作数必须属于同一类别。
- MaskSSA 路径中，操作数和选择掩码必须具有完全相同的类型。
- VectorSSA 路径中，元素类型须为 Bool、i8/u8、i16/u16、i32/u32、f16/bf16/f32、i64/u64、f8e4m3fn/f8e5m2、hif8 或 f4e2m1x2/f4e1m2x2；Bool 以 b8 存储字节为单位选择，低精度格式按其字节/数对载体选择。
- per-thread 形式要求 `mode="simt"`，并生成 `tla.simt_where`。

调用示例：

```python
with tla.vec.func(mode="simd"):
    z = tla.where(m, x_reg, y_reg)
```

## `tla.cmp`

**源码：** [`catlass.core_api.cmp`](../../../../../catlass/core_api.py)

功能说明：

逐元素比较操作数并返回 `MaskSSA`。

函数原型：

```python
tla.cmp(lhs: VectorSSA, rhs: VectorSSA | Numeric | bool | int | float, mode: str, *, mask: MaskSSA | None = None) -> MaskSSA
```

参数说明：

- `lhs`（`VectorSSA`）：比较左操作数。必填。
- `rhs`（`VectorSSA | Numeric | bool | int | float`）：比较右操作数（可为标量或 vector）。必填。
- `mode`（`str`）：比较模式。必填。

  | 取值 | 含义 |
  | --- | --- |
  | `lt` | 小于 |
  | `le` | 小于等于 |
  | `gt` | 大于 |
  | `ge` | 大于等于 |
  | `eq` | 等于 |
  | `ne` | 不等于 |

- `mask`（`MaskSSA | None`）：执行掩码。仅比较启用的 lane，禁用的 lane 返回假。可选，默认 `None`，表示启用全部 lane。

约束说明：

- 须在 `@tla.kernel` 装饰的函数的 SIMD 向量区域内调用。
- 单 VL 的向量间比较及向量与标量的比较支持 f16/bf16/f32、i8/i16/i32/i64 和 u8/u16/u32/u64。
- 双 VL 比较的左操作数是元素类型为 `tla.Int64` 或 `tla.UInt64` 的 `VectorSSA[dtype, 2]`。右操作数可以是同元素类型的双 VL 向量、同元素类型的标量，或在该类型取值范围内的整数字面量。返回的掩码和显式传入的执行掩码均为 64 个 lane。

调用示例：

```python
with tla.vec.func():
    m = tla.cmp(x_reg, y_reg, mode="lt")
    matches = tla.cmp(lhs_vlx2, rhs_vlx2, mode="lt", mask=active)
```
