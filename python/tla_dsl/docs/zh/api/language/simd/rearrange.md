---
nav_order: 57
---

<!--
Manually maintained Chinese Language reference.
Generated English source of truth: docs/en/api/language/simd/rearrange.md
(from python/tla_dsl/tools/generate_kernel_api_reference.py + English docstrings).
Translate/update this file by hand when the English reference changes.
Do not regenerate this file from a glossary.
-->

# 数据重排

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

提供 vector 寄存器或 predicate mask 的 lane 交插与解交插操作。

## 本页符号

| 符号 | 说明 |
|------|------|
| [`tla.pack`](#tlapack) | 输入为 `MaskSSA` 时，将源掩码写入结果掩码的所选半区，结果的 lane 数为输入的两倍；`mask<256>` 源的结果仍为 `mask<256>`。 |
| [`tla.unpack`](#tlaunpack) | 输入为 `MaskSSA` 时，返回所选半区的掩码，lane 数为输入的一半。 |
| [`tla.interleave`](#tlainterleave) | 从 `src0` 下标为 0 的元素开始，交替取出 `src0` 和 `src1` 的元素。 |
| [`tla.deinterleave`](#tladeinterleave) | 按 `src0` 在前、`src1` 在后的顺序拼接为一个序列，下标从 0 开始。 |

## `tla.pack`

**源码：** [`catlass.core_api.pack`](../../../../../catlass/core_api.py)

功能说明：

输入为 `MaskSSA` 时，将源掩码写入结果掩码的所选半区，结果的 lane 数为输入的两倍；`mask<256>` 源的结果仍为 `mask<256>`。输入为整数向量时，截取每个元素的低 8、16 或 32 位，返回位宽减半的无符号整数。单 VL 向量的结果写入目标寄存器的所选半区，双 VL 向量的结果写满目标寄存器并保留元素顺序。

函数原型：

```python
tla.pack(src: VectorSSA | MaskSSA, *, part: RegPart) -> VectorSSA | MaskSSA
```

参数说明：

- `src`（`VectorSSA | MaskSSA`）：源寄存器值。必填。
- `part`（`tla.RegPart`）：输入为掩码或单 VL 向量时，用 `LOW` 或 `HIGH` 选择目标半区。双 VL 向量使用 `LOW`。必填。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体及 `tla.vec.func(mode="simd")` 内调用。
- 掩码输入支持 `mask<32> -> mask<64>`、`mask<64> -> mask<128>`、`mask<128> -> mask<256>` 和 `mask<256> -> mask<256>`。`mask<256>` 源的结果保持 256 个 lane：结果 lane `i`（`LOW`）或 lane `128 + i`（`HIGH`）取源 lane `2 * i`，另一半区为 0，源的奇数 lane 被丢弃。
- 单 VL 向量类型对（目标 <- 源）包括 `UInt8 <- Int16/UInt16`、`UInt16 <- Int32/UInt32` 和 `UInt32 <- Int64/UInt64`。输入须填满一个 256 字节寄存器。输入为 64 位元素时，结果的另一半区填零。输入为 16 位或 32 位元素时，结果的另一半区未定义。
- 双 VL 的 `VectorSSA[tla.Int64, 2]` 或 `VectorSSA[tla.UInt64, 2]` 包含 64 个元素。使用 `part=tla.RegPart.LOW` 时，结果保留每个输入元素的低 32 位，为包含 64 个元素的单 VL `UInt32` 向量。
- 双 VL 示例中的 `src64_ub` 和 `dst32_ub` 均为包含 64 个元素的连续 UB tile。源 tile 的元素类型为 `Int64` 或 `UInt64`，目标 tile 的元素类型为 `UInt32`。

调用示例：

```python
with tla.vec.func(mode="simd"):
    packed = tla.pack(src, part=tla.RegPart.LOW)
    narrow = tla.pack(src_reg, part=tla.RegPart.HIGH)
    load_x2 = tla.params.NormalLoadParams(length=tla.arch.VLx2)
    low_words = tla.pack(src64_ub.load(load_x2), part=tla.RegPart.LOW)
    dst32_ub.store(low_words)
```

---

## `tla.unpack`

**源码：** [`catlass.core_api.unpack`](../../../../../catlass/core_api.py)

功能说明：

输入为 `MaskSSA` 时，返回所选半区的掩码，lane 数为输入的一半。输入为整数向量时，单 VL 结果取源寄存器的所选半区，双 VL 结果取整个源寄存器。有符号元素做符号扩展，无符号元素做零扩展。结果元素的位宽为源元素的两倍。

函数原型：

```python
tla.unpack(src: VectorSSA | MaskSSA, *, part: RegPart, length: _Sentinel | None = None) -> VectorSSA | MaskSSA
```

参数说明：

- `src`（`VectorSSA | MaskSSA`）：源寄存器值。必填。
- `part`（`tla.RegPart`）：返回掩码或单 VL 向量时，用 `LOW` 或 `HIGH` 选择源半区。必填。设置 `length=tla.arch.VLx2` 时，使用 `LOW` 扩展源寄存器的所有 lane。
- `length`（`_Sentinel | None`）：`None` 生成单 VL 结果，`tla.arch.VLx2` 生成双 VL 结果。可选，默认 `None`。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体及 `tla.vec.func(mode="simd")` 内调用。
- 掩码输入支持 `mask<256> -> mask<128>`、`mask<128> -> mask<64>` 和 `mask<64> -> mask<32>`。
- 向量类型对（目标 <- 源）包括 `Int16 <- Int8`、`UInt16 <- UInt8`、`Int32 <- Int16`、`UInt32 <- UInt16`、`Int64 <- Int32` 和 `UInt64 <- UInt32`。
- 向量输入须填满一个 256 字节寄存器。单 VL 结果的 lane 数为源的一半。
- 设置 `length=tla.arch.VLx2` 时，输入须为完整的 64-lane `tla.Int32` 或 `tla.UInt32` 向量，且 `part=tla.RegPart.LOW`。结果保留 lane 顺序和符号性，分别包含 64 个 `tla.Int64` 或 `tla.UInt64` 元素。
- 双 VL 示例中的 `valid` 为写入 `dst64_ub` 的元素数，`dst64_ub` 是包含 64 个连续 `tla.Int64` 元素的 UB tile。

调用示例：

```python
with tla.vec.func(mode="simd"):
    mask_wide = tla.unpack(src_mask, part=tla.RegPart.LOW)
    wide = tla.unpack(src_reg, part=tla.RegPart.HIGH)
    wide64 = tla.unpack(src32_reg, part=tla.RegPart.LOW)  # Int32 -> Int64，符号扩展
    wide64_x2 = tla.unpack(src32_reg, part=tla.RegPart.LOW, length=tla.arch.VLx2)
    active, _ = tla.update_mask(valid, dtype=tla.Int64, length=tla.arch.VLx2)
    dst64_ub.store(wide64_x2, mask=active)
```

---

## `tla.interleave`

**源码：** [`catlass.core_api.interleave`](../../../../../catlass/core_api.py)

功能说明：

从 `src0` 下标为 0 的元素开始，交替取出 `src0` 和 `src1` 的元素。第一个结果包含交织序列的前半段，第二个结果包含后半段。

对于 `Int64` 或 `UInt64`，一个双 VL 向量是占用两个向量寄存器的 `VectorSSA` 值。每个寄存器包含 32 个元素，共 64 个元素。使用 `tla.params.NormalLoadParams(length=tla.arch.VLx2)` 可将包含 64 个元素的 UB tile 加载为双 VL 向量。

以两个双 VL 输入 `a = [a0, ..., a63]` 和 `b = [b0, ..., b63]` 为例，两个结果的元素顺序如下。

```text
lo = [a0, b0, ..., a31, b31]
hi = [a32, b32, ..., a63, b63]
```

函数原型：

```python
tla.interleave(src0: VectorSSA | MaskSSA, src1: VectorSSA | MaskSSA) -> tuple[VectorSSA, VectorSSA] | tuple[MaskSSA, MaskSSA]
```

参数说明：

- `src0`（`VectorSSA` 或 `MaskSSA`）：偶数 lane 输入。必填。
- `src1`（`VectorSSA` 或 `MaskSSA`）：与 `src0` 类别和类型相同的奇数 lane 输入。必填。

约束说明：

- 双 VL 形式须在 `tla.vec.func(mode="simd")` 内调用。两个输入须为元素类型相同的双 VL 向量（`Int64` 或 `UInt64`），两个结果均为该类型的双 VL 向量。
- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.vec.func()` 内调用；输入类型须匹配。MaskSSA 仅支持 `mask<64>`、`mask<128>` 和 `mask<256>`；不支持 `mask<32>`/b64。
- 单 VL 的 `VectorSSA` 支持 bool、i8/i16/i32、u8/u16/u32 和 f16/bf16/f32。Bool 每个 lane 占 1 字节（b8，256 个 lane），重排方式与 i8 相同。
- 使用 `MaskSSA` 重排掩码。

调用示例：

```python
with tla.vec.func(mode="simd"):
    lo, hi = tla.interleave(a, b)
    mask_lo, mask_hi = tla.interleave(mask0, mask1)
```

---

## `tla.deinterleave`

**源码：** [`catlass.core_api.deinterleave`](../../../../../catlass/core_api.py)

功能说明：

按 `src0` 在前、`src1` 在后的顺序拼接为一个序列，下标从 0 开始。第一个结果包含偶数位置的元素，第二个结果包含奇数位置的元素。

对于 `Int64` 或 `UInt64`，一个双 VL 向量是占用两个向量寄存器的 `VectorSSA` 值。每个寄存器包含 32 个元素，共 64 个元素。使用 `tla.params.NormalLoadParams(length=tla.arch.VLx2)` 可将包含 64 个元素的 UB tile 加载为双 VL 向量。

以两个双 VL 输入 `a = [a0, ..., a63]` 和 `b = [b0, ..., b63]` 为例，两个结果的元素顺序如下。

```text
even = [a0, a2, ..., a62, b0, b2, ..., b62]
odd  = [a1, a3, ..., a63, b1, b3, ..., b63]
```

函数原型：

```python
tla.deinterleave(src0: VectorSSA | MaskSSA, src1: VectorSSA | MaskSSA) -> tuple[VectorSSA, VectorSSA] | tuple[MaskSSA, MaskSSA]
```

参数说明：

- `src0`（`VectorSSA` 或 `MaskSSA`）：拼接输入的前半部分。必填。
- `src1`（`VectorSSA` 或 `MaskSSA`）：与 `src0` 类别和类型相同的后半部分。必填。

约束说明：

- 双 VL 形式须在 `tla.vec.func(mode="simd")` 内调用。两个输入须为元素类型相同的双 VL 向量（`Int64` 或 `UInt64`），两个结果均为该类型的双 VL 向量。
- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.vec.func()` 内调用；两路 vector 的元素类型与 lane 数须匹配。
- MaskSSA 的输入和输出类型必须完全一致，仅支持 `mask<64>`、`mask<128>` 和 `mask<256>`；不支持 `mask<32>`/b64。
- 单 VL 的 `VectorSSA` 支持 bool、i8/i16/i32、u8/u16/u32 和 f16/bf16/f32。Bool 每个 lane 占 1 字节（b8，256 个 lane），重排方式与 i8 相同。
- 使用 `MaskSSA` 重排掩码。

调用示例：

```python
with tla.vec.func(mode="simd"):
    even, odd = tla.deinterleave(a, b)
    mask_even, mask_odd = tla.deinterleave(mask0, mask1)
```
