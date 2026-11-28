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

## `tla.VectorSSA.reduce`

**源码：** [`catlass.core_api.VectorSSA.reduce`](../../../../../catlass/core_api.py)

功能说明：

在 mask 下对本寄存器驻留 vector 做归约。`mode` 选择归约范围：

- `ReduceMode.INTER_BLOCK`（默认）：跨全部 lane 归约
  （`tla.ReductionOp.ADD` / `MAX` / `MIN`），得到单 lane 片段。
  可用 `tla.full(fragment, dtype=...)` 再广播回全宽。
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

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.vec.func()` 内调用；`INTRA_BLOCK` 与 `PAIR_WISE` 须在
  `tla.vec.func(mode="simd")` 内调用。
- 元素类型须为 f16/f32/i16/i32/u16/u32 之一。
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

按索引从 UB tile 或寄存器 gather 元素。

两种形态：

- **UB→Reg**：`x` 为 UB 上的 `Tensor`；`y` 为 `i32` 索引；可选 `mask`。
  结果的**逻辑有效 lane 数**取自 `x` 的 `origin_shape` 乘积（源 tile 视图），
  **不是**索引向量长度。该计数不是可从 Python 读取的 `VectorSSA` 属性。
  动态 `origin_shape` 对应动态有效宽。若只需更大分配的前缀作逻辑窗口，
  请用逻辑 `tla.tile_view`。
- **Reg→Reg**：`x` 为 `VectorSSA`；`y` 为与 `x` 元素位宽相同的整数索引
  （`i8`/`u8`、`i16`/`u16` 或 `i32`/`u32`）；`result[i] = x[y[i] % VL]`。
  `y` 的有效 lane 数可以多于 `x`，多出的索引不参与结果，结果保留 `x` 的
  **逻辑**有效 lane 数。无 `mask`。源元素类型含整数与
  `f16`/`bf16`/`f32`（见约束说明）。

函数原型：

```python
tla.gather(x: Tensor | VectorSSA, y: VectorSSA, *, mask: MaskSSA | None = None) -> VectorSSA
```

参数说明：

- `x`（`Tensor | VectorSSA`）：源 tile（UB）或源寄存器。必填。
- `y`（`VectorSSA`）：索引 vector 寄存器。必填。
- `mask`（`MaskSSA | None`）：仅 UB→Reg 可选执行掩码；`None` 表示全有效。可选，默认 `None`。显式 mask 按结果元素类型的**物理** mask lane 数校验（例如 `f32` → 64 lane），**不是**按 `origin_shape` 乘积。当 `origin_shape=(16,)` 时，可用 `tla.create_mask(pattern=tla.mask.VL16, dtype=tla.Float32)` 打开这 64 个物理 lane 中的前 16 个。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.vec.func()` 内调用。
- Tensor 源须位于 UB。
- UB→Reg：逻辑有效宽来自 `x.origin_shape`。该乘积为静态时须落在 `1 .. 256 / sizeof(元素)`（结果 dtype 的寄存器容量）；更大 UB 缓冲请用 `tla.tile_view` 裁到上限内。省略 mask 不会把 gather 裁到该逻辑宽（lowering 使用全有效 mask）。仅用 `tla.tile_view` 缩小只设定逻辑窗口，若还需要更少的有效 mask lane，仍须显式前缀 mask。
- Reg→Reg：`y` 的有效 lane 数须不少于 `x`；更宽的索引允许，多余 lane 被忽略。

调用示例：

```python
with tla.vec.func(mode="simd"):
    # tile_view 逻辑宽 16；物理 f32 mask 仍为 64。
    x16 = tla.tile_view(ub_f32, tla.make_shape(16), tla.make_coord(0))
    m16 = tla.create_mask(pattern=tla.mask.VL16, dtype=tla.Float32)
    vals = tla.gather(x16, idx_i32, mask=m16)
    w_brc = tla.gather(w, idx_u16)  # Reg→Reg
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

- `dst`（`Tensor`）：UB 目标，与 `src` 的 dtype 一致。
- `src`（`VectorSSA`）：一个寄存器，元素类型为
  i8/u8/i16/u16/i32/u32/i64/u64/f16/bf16/f32。
- `indices`（`VectorSSA`）：无符号元素偏移；8/16 位数据使用 u16，
  32 位数据使用 u32，64 位数据使用 u32 或 u64。
- `mask`（`MaskSSA | None`）：8/16 位数据使用 128 lane mask，
  32 位使用 64 lane，64 位使用 32 lane。`None` 表示全部有效；
  被屏蔽的目标元素保留原值。

约束说明：

- 须在 `@tla.kernel` 及 `tla.vec.func(mode="simd")` 内调用。
- 调用者须保证目标基地址 32 字节对齐，有效索引唯一且位于目标分配范围内。
- 源与索引各占用一个 256 字节寄存器。索引数量须覆盖源的全部有效 lane；
  8 位数据需要 ceil(valid_lanes / 2) 个索引。
- 64 位数据仅使用前 32 个 u32 索引；u64 索引仅使用低 32 位。
- `i64`/`u64` 数据可通过对齐、满宽的 `DIST_NORM` load，以及对齐且不带
  显式 mask 的 `DIST_NORM` store 在 UB 与寄存器之间搬运。GM 与 UB 之间支持
  双向 `RowMajor` copy，同时支持 GM→UB 的 `VectorLayout` copy。
  copy 的具体约束见 `tla.copy` 路由表。

调用示例：

```python
with tla.vector():
    with tla.vec.func(mode="simd"):
        tla.scatter(dst_ub, values, indices_u32)
```
