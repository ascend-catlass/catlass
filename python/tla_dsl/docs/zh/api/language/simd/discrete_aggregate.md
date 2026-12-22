---
nav_order: 56
---

<!--
Manually maintained Chinese Language reference.
Generated English source of truth: docs/en/api/language/simd/discrete_aggregate.md
(from python/tla_dsl/tools/generate_kernel_api_reference.py + English docstrings).
Translate/update this file by hand when the English reference changes.
Do not regenerate this file from a glossary.
-->

# 离散与聚合

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

按索引 gather、将寄存器数据 scatter 到 UB，以及带 mask 的归约（`VectorSSA.reduce`）。

## 本页符号

| 符号 | 说明 |
|------|------|
| [`tla.VectorSSA.reduce`](#tlavectorssareduce) | 在 mask 下对本寄存器驻留 vector 做归约。 |
| [`tla.gather`](#tlagather) | 按元素或按 32 字节数据块收集数据到寄存器。 |
| [`tla.scatter`](#tlascatter) | 将寄存器数据按相对于 `dst` 基地址的元素偏移离散写入 UB。 |

## `tla.VectorSSA.reduce`

**源码：** [`catlass.core_api.VectorSSA.reduce`](../../../../../catlass/core_api.py)

功能说明：

在 mask 下对本寄存器驻留 vector 做归约。`mode` 选择归约范围：

- `ReduceMode.INTER_BLOCK`（默认）对所有 lane 归约。单 VL 输入支持
  `ADD`、`MAX` 和 `MIN`，返回单 lane 片段。可用
  `tla.full(fragment, dtype=...)` 广播到一个 VL。双 VL 输入支持
  `ADD` 和 `MAX`，返回同类型的双 VL 向量，归约结果位于 lane 0。
  将输入的元素类型传给
  `tla.full(result, dtype=..., length=tla.arch.VLx2)`，可将 lane 0
  广播到两个 VL。
- `ReduceMode.INTRA_BLOCK`：对每个 32 字节数据块独立归约
  （`tla.ReductionOp.ADD` / `MAX` / `MIN`）；每个块的结果连续写入
  返回 vector 的最低有效 lane（packed）；未被块结果占用的 lane 置 0，
  全屏蔽块的结果 lane 为恒等值（见约束说明）。结果除 i16/u16 的
  `ADD` 返回加宽的 32 位结果（见约束说明）外，与操作数的 shape 和
  元素类型一致。
- `ReduceMode.PAIR_WISE`：将每两个相邻 lane 相加（仅支持
  `tla.ReductionOp.ADD`）；成对和写入返回 vector 的最低有效 lane，
  高半部分 lane 置 0。被 mask 屏蔽的源 lane 按 0 处理。

函数原型：

```python
tla.VectorSSA.reduce(kind: ReductionOp, *, mode: ReduceMode = ReduceMode.INTER_BLOCK, mask: Any, init_value: Any | None = None, reduction_profile: Any | None = None) -> Any
```

参数说明：

- `kind`（`ReductionOp`）：归约种类（`ADD`、`MAX` 或 `MIN`）。
  `PAIR_WISE` 仅接受 `ADD`。必填。
- `mode`（`ReduceMode`）：归约范围。可选，默认 `ReduceMode.INTER_BLOCK`。
- `mask`（`MaskSSA`）：哪些 lane 参与。必填。
- `init_value`：预留；当前仅支持 `None`。可选，默认 `None`。
- `reduction_profile`：预留；当前仅支持 `None`。可选，默认 `None`。

约束说明：

- 双 VL 归约要求在 SIMD 模式下使用 `Int64` 或 `UInt64` 向量、
  `ReduceMode.INTER_BLOCK` 和显式的 64 lane 掩码。对于 `ADD`，
  当掩码屏蔽 lane 0 时，即使其他 lane 参与归约，lane 0 的结果也为 0。
- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.vec.func()` 内调用；`INTRA_BLOCK` 与 `PAIR_WISE` 须在
  `tla.vec.func(mode="simd")` 内调用。
- 单 VL 输入的元素类型为 f16/f32/i16/i32/u16/u32。
  `PAIR_WISE` 仅支持 f16/f32。
- `init_value` 与 `reduction_profile` 须省略或为 `None`。
- `INTER_BLOCK`：完全 mask 掉的块得到硬件恒等值：`ADD` 为 0；`MAX`
  为元素类型最小值（浮点为负无穷），`MIN` 为元素类型最大值（浮点为
  正无穷）。
- `INTRA_BLOCK` 的 i16/u16 源 `ADD` 返回底层指令加宽后的 32 位结果
  （与 vcadd 相同）：结果 lane 数按 32 位结果 lane 减半并向上取整
  （尾块最后一个有效元素仍保留其加宽 lane）、元素类型为 i32/u32，
  且不做转回 16 位的 cast。超出源类型范围的块内累加和在 i32/u32
  结果中保持精确。
- `PAIR_WISE`：该归约模式仅支持 `ADD`，mask
  合并模式为 ZEROING，即高位 lane 为 0。f16 vector 全有效时，
  lane 0..63 保存成对和，lane 64..127 为 0。

调用示例：

```python
with tla.vec.func(mode="simd"):
    m = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
    total = src_reg.reduce(tla.ReductionOp.ADD, mask=m)
    broadcast = tla.full(total, dtype=tla.Float32)
    packed = src_reg.reduce(
        tla.ReductionOp.ADD, mode=tla.ReduceMode.INTRA_BLOCK, mask=m
    )
    sums = src_reg.reduce(
        tla.ReductionOp.ADD, mode=tla.ReduceMode.PAIR_WISE, mask=m
    )
```

---

## `tla.gather`

**源码：** [`catlass.core_api.gather`](../../../../../catlass/core_api.py)

功能说明：

按元素或按 32 字节数据块收集数据到寄存器。

`GatherMode.BLOCK` 从 UB Tensor 读取 8 个数据块。`y` 的前 8 个 `UInt32` 值是相对源视图起点的字节偏移，可重复、可乱序。结果占满一个 256 字节的寄存器，元素类型与源相同。禁用块在原位置置零。

`GatherMode.ELEMENT` 默认支持两种单 VL 形态。

- **UB→Reg**：`x` 为 UB 上的 `Tensor`，`y` 为 `Int32` 或 `UInt16` 索引，`mask` 可选。使用 `Int32` 索引时，结果的**逻辑有效 lane 数**取自源视图 `x.origin_shape` 的乘积，与索引向量长度无关。Python 无法通过 `VectorSSA` 属性读取该计数。动态 `origin_shape` 对应动态有效宽。可用 `tla.tile_view` 将较大分配的前缀设为逻辑窗口。`UInt8` 或 `UInt16` 源配合 `UInt16` 索引时返回 128 个 `UInt16` 元素，`UInt8` 源元素零扩展。
- **Reg→Reg**：`x` 为 `VectorSSA`；`y` 为与 `x` 元素位宽相同的整数索引
  （`i8`/`u8`、`i16`/`u16` 或 `i32`/`u32`）；`result[i] = x[y[i] % VL]`。
  `y` 的有效 lane 数可以多于 `x`，多出的索引不参与结果，结果保留 `x` 的
  **逻辑**有效 lane 数。无 `mask`。源元素类型含整数与
  `f16`/`bf16`/`f32`（见约束说明）。

函数原型：

```python
tla.gather(x: Tensor | VectorSSA, y: VectorSSA, *, mode: GatherMode = GatherMode.ELEMENT, mask: MaskSSA | None = None, length: _Sentinel | None = None) -> VectorSSA
```

参数说明：

- `x`（`Tensor | VectorSSA`）：源 tile（UB）或源寄存器。必填。
- `y`（`VectorSSA`）：元素索引或字节偏移。必填。
- `mode`（`GatherMode`）：收集粒度。可选，默认 `GatherMode.ELEMENT`。
- `mask`（`MaskSSA | None`）：仅适用于 UB 读取。可选，默认 `None` 启用所有元素或数据块。按块时，`mask<64>` 的前 8 个谓词各控制一个数据块。单 VL 按元素读取时，掩码按结果元素类型的**物理**掩码 lane 数校验（例如 `f32` 对应 64 个 lane），与 `origin_shape` 的乘积无关。当 `origin_shape=(16,)` 时，可用 `tla.create_mask(pattern=tla.mask.VL16, dtype=tla.Float32)` 启用这 64 个物理 lane 中的前 16 个。
- `length`（`None | tla.arch.VLx2`）：可选，默认 `None`。在 `GatherMode.ELEMENT` 下使用 `tla.arch.VLx2` 进行双 VL 收集。

约束说明：

- 双 VL 收集要求在 SIMD 模式下使用步长为 1 的一维 `Int64` 或 `UInt64` UB 张量。索引须为完整的 64 lane `VectorSSA[UInt32]` 或 `VectorSSA[UInt64, 2]`。每个 `UInt64` 索引只取低 32 位。各启用的索引以源 tile 起点为基准，须落在源 tile 的范围内。结果固定为 64 个 lane，元素类型与源 tile 相同，源 tile 可以包含超过 64 个元素。显式掩码须包含 64 个 lane。
- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.vec.func()` 内调用。
- Tensor 源须位于 UB。
- 按块读取须在 SIMD 区域中调用。UB 源类型支持 `i8/u8`、`i16/u16`、`i32/u32`、`i64/u64`、`f16`、`bf16` 和 `f32`。有效的 `UInt32` 偏移数量须在编译期确定且至少为 8，偏移值可在运行时计算。视图基址和每个启用块的偏移须按 32 字节对齐，每个启用块须完整落在源缓冲区内。
- 按块读取要求源视图为一维或二维。即使批次大小为 1，也不支持三维视图。支持的布局为 `RowMajor`、`ColumnMajor`、`VectorLayout`、`zN` 和 `zNUnAlign`，不支持 `nZ` 和 `L0Clayout`。
- 单 VL 按元素读取（UB→Reg）时，使用 `Int32` 或 `UInt16` 索引均要求 `x.origin_shape` 的静态乘积在 `1 .. 256 / sizeof(源元素)` 范围内。可用 `tla.tile_view` 限制较大 UB 缓冲区的源视图大小。使用 `Int32` 索引时，该乘积决定结果的逻辑有效宽度。省略掩码会启用全部物理 lane。若只需启用前几个 lane，须显式指定前缀掩码。
- Reg→Reg：`y` 的有效 lane 数须不少于 `x`；更宽的索引允许，多余 lane 被忽略。

调用示例：

```python
with tla.vec.func(mode="simd"):
    # tile_view 逻辑宽 16；物理 f32 mask 仍为 64。
    x16 = tla.tile_view(ub_f32, tla.make_shape(16), tla.make_coord(0))
    m16 = tla.create_mask(pattern=tla.mask.VL16, dtype=tla.Float32)
    vals = tla.gather(x16, idx_i32, mask=m16)
    w_brc = tla.gather(w, idx_u16)  # Reg→Reg
    m4 = tla.create_mask(pattern=tla.mask.VL4, dtype=tla.UInt32)
    blocks = tla.gather(ub_f32, offsets_u32, mode=tla.GatherMode.BLOCK, mask=m4)
```

---

## `tla.scatter`

**源码：** [`catlass.core_api.scatter`](../../../../../catlass/core_api.py)

功能说明：

将寄存器数据按相对于 `dst` 基地址的元素偏移离散写入 UB。
有效 lane `j` 写入 `dst[indices[j]] = src[j]`；8 位数据则取 `src[2*j]`。
目标 layout 不对偏移进行缩放。

函数原型：

```python
tla.scatter(dst: Tensor, src: VectorSSA, indices: VectorSSA, *, mask: MaskSSA | None = None) -> None
```

参数说明：

- `dst`（`Tensor`）：UB 目标，与 `src` 的 dtype 一致。双 VL 源要求目标为一维张量，步长为 1。
- `src`（`VectorSSA`）：单 VL 寄存器支持 i8/u8/i16/u16/i32/u32/i64/u64/f16/bf16/f32。双 VL 寄存器对包含 64 个 `Int64` 或 `UInt64` 元素。
- `indices`（`VectorSSA`）：无符号元素偏移。单 VL 源使用单 VL 索引寄存器，
  8 位或 16 位数据使用 `UInt16`，32 位数据使用 `UInt32`，64 位数据使用 `UInt32`
  或 `UInt64`。单 VL 的 64 位数据也支持双 VL `UInt64` 索引寄存器对。
  双 VL 源使用完整的单 VL `UInt32` 寄存器或双 VL `UInt64` 寄存器对。
  `UInt64` 索引仅使用低 32 位。
- `mask`（`MaskSSA | None`）：单 VL 源的 8 位或 16 位数据使用 128 个 lane，32 位数据使用 64 个 lane，64 位数据使用 32 个 lane。双 VL 源使用 64 个 lane。`None` 表示所有 lane 有效。被屏蔽的目标元素保留原值。

约束说明：

- 须在 `@tla.kernel` 及 `tla.vec.func(mode="simd")` 内调用。
- 调用者须保证目标基地址 32 字节对齐，有效索引指向目标分配范围内的不同元素。对于双 VL 源，有效索引以目标 tile 起点为基准，且须落在该 tile 内。
- 对于单 VL 源，索引数量须覆盖源的全部有效 lane，8 位数据需要
  `ceil(valid_lanes / 2)` 个索引。单 VL 的 64 位数据最多使用前 32 个索引，
  双 VL `UInt64` 索引寄存器对也遵循此规则。
- `i64`/`u64` 数据使用对齐、满宽的 `DIST_NORM` load。单 VL 数据的对齐
  `DIST_NORM` store 可省略掩码，双 VL 的 `Tensor.store` 须显式传入
  64 lane 的 `MaskSSA`。单 VL 和双 VL 的 `tla.scatter` 均可省略掩码。
- GM 与 UB 之间支持双向 `RowMajor` copy，同时支持 GM→UB 的
  `VectorLayout` copy。copy 的具体约束见 `tla.copy` 路由表。

调用示例：

```python
with tla.vector():
    with tla.vec.func(mode="simd"):
        tla.scatter(dst_ub, values, indices_u32)
```
