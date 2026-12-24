---
nav_order: 55
---

<!--
Manually maintained Chinese Language reference.
Generated English source of truth: docs/en/api/language/simd/fill.md
(from python/tla_dsl/tools/generate_kernel_api_reference.py + English docstrings).
Translate/update this file by hand when the English reference changes.
Do not regenerate this file from a glossary.
-->

# 数据填充

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

## 本页符号

| 符号 | 说明 |
|------|------|
| [`tla.full`](#tlafull) | 用标量填充 vector SSA，或将 vector 寄存器的 lane 0 广播到全寄存器。 |
| [`tla.arange`](#tlaarange) | 创建单调递增或递减的一维 vector SSA（`base` + `order`）。 |

## `tla.full`

**源码：** [`catlass.core_api.full`](../../../../../catlass/core_api.py)

功能说明：

用标量填充 vector SSA，或将 vector 寄存器的 lane 0 广播到全寄存器。使用 `length=tla.arch.VLx2` 时，广播到寄存器对。

函数原型：

```python
tla.full(value: bool | int | float | Numeric | VectorSSA, dtype: type[Numeric], *, mask: Any | None = None, length: _Sentinel | None = None) -> VectorSSA
```

参数说明：

- `length`（`_Sentinel | None`）：`tla.arch.VLx2` 将值广播到双 VL 向量。可选，默认 `None`。
- `value`（`bool | int | float | Numeric | VectorSSA`）：填充常量、运行期
  标量 SSA，或待广播 lane 0 的 vector 寄存器。必填。
- `dtype`（`type[Numeric]`）：vector 元素类型。必填。支持 Bool、`i8`/`u8`、
  `i16`/`u16`、`i32`/`u32`、`i64`/`u64`、`f16`、`bf16`、`f32`、`f8e4m3fn`、
  `f8e5m2`、`f8e8m0`、`hif8`、`f4e2m1x2`、`f4e1m2x2`、`ComplexFloat16` 和 `ComplexFloat32`。
- `mask`（`MaskSSA | None`）：谓词哪些 lane 被写入。可选；默认写全部 lane。

约束说明：

- 使用 `length=tla.arch.VLx2` 且 `dtype` 为 `Int64` 或 `UInt64` 时，输入可为同类型标量、取值范围内的整数字面量或同类型寄存器对。寄存器源广播第 0 个元素。显式掩码包含 64 个 lane。
- 复数结果要求传入同类型标量。显式掩码按复数元素计数。`ComplexFloat16` 在 1 VL 和 2 VL 下分别需要 64 和 128 个 lane，`ComplexFloat32` 分别需要 32 和 64 个 lane。[复数寄存器布局](../../../kernel_development/core_concepts/reg_tensor.md#复数寄存器布局)
- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.vec.func(mode="simd")` 内调用；`value` 须为 Python 标量字面量、
  Host `Numeric`、运行期标量 SSA（如 kernel 标量实参或 tensor `[]` 取值），
  或 VectorSSA。运行期标量须为目标元素类型或其广播载体：
  Bool、`hif8`、`f8e8m0`、`f4e2m1x2`/`f4e1m2x2` 经 `i8` 字节载体广播，
  无符号整型经同宽 signless 载体广播，复数标量提供实部和虚部分量。对 `f16`/`bf16`
  vector，运行期标量须经 tensor 元素读取（`tensor[i]`）传入，不要把 16 位浮点
  kernel 标量 ABI 形参与 SIMD helper 的标量调用组合使用（见
  `tests/end_to_end/full_scalar_broadcast_op.py`）。
- `f4e2m1x2` / `f4e1m2x2` 的标量是一个已编码的 pair 字节（低半字节在前），
  不是两个独立的 FP4 值；`hif8` 须显式给出编码字节（暂无 Host 编码器）；
  `f8e8m0` 须为可表示范围内（2⁻¹²⁷ ~ 2¹²⁷）的 2 的整数次幂，例如 0.5、
  1.0 和 2.0。
- `f8e4m3fn` / `f8e5m2` 的 trace-time 标量必须能由目标格式精确表示；前端
  遇到不可精确表示的值会报错，不做舍入。请传入已舍入的值（例如 0.125），
  或传入显式转换后的运行期标量。
- 64 位广播由链接的 bitcode helper 实现。
- 当 `value` 为 vector 时只取 lane 0：结果的每个 lane 都取该 lane，源的其余 lane
  被忽略；它的元素类型须与 `dtype` 一致。
- 不带 `length` 时，`i64`/`u64` 的向量 `value` 必须是完整的寄存器（32 个 lane）。
- 若提供 `mask`，须与结果元素类型匹配。

调用示例：

```python
with tla.vec.func(mode="simd"):
    zeros = tla.full(0.0, dtype=tla.Float32)
    all_lanes, _ = tla.update_mask(64, tla.Float32)
    total = src.reduce(tla.ReductionOp.ADD, mask=all_lanes)
    spread = tla.full(total, dtype=tla.Float32)
    head = tla.full(src, dtype=tla.Float32)  # 取 src 的 lane 0
```

---

## `tla.arange`

**源码：** [`catlass.core_api.arange`](../../../../../catlass/core_api.py)

功能说明：

创建单调递增或递减的一维 vector SSA（`base` + `order`）。

函数原型：

```python
tla.arange(base: bool | int | float | Numeric = 0, *, order: str = 'increase', dtype: type[Numeric], length: _Sentinel | None = None) -> VectorSSA
```

参数说明：

- `length`（`_Sentinel | None`）：`tla.arch.VLx2` 生成包含 64 个元素的双 VL `Int64` 向量。可选，默认 `None`。
- `base`（`bool | int | float | Numeric`）：起始基数。可选，默认 `0`。
- `order`（`str`）：`'increase'` 递增或 `'decrease'` 递减。可选，默认 `'increase'`。
- `dtype`（`type[Numeric]`）：vector 元素类型。必填。支持 `Int8`/`Int16`/`Int32`/
  `Int64`/`Float16`/`Float32`。

约束说明：

- 在 SIMD 模式下，`length=tla.arch.VLx2` 与 `dtype=tla.Int64` 生成 64 个元素。递增时相对于 `base` 的偏移为 0 到 63，递减时为 63 到 0。
- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.vec.func()` 内调用；`order` 仅支持 `increase` / `decrease`。
- `base` 须为整数值。整数 `dtype` 下 lane 索引越界会回绕（如 `Int8` 的第 128 个
  lane 为 `-128`）。浮点 `dtype` 的 `base` 须为编译期整数常量；它先舍入到结果
  类型，再在浮点域相加，因此不会回绕。浮点索引仅在可精确表示时准确。

调用示例：

```python
with tla.vec.func(mode="simd"):
    lane_idx = tla.arange(base=0, order="increase", dtype=tla.Int32)
```
