---
nav_order: 1
---

<!--
Manually maintained Chinese Language reference.
Generated English source of truth: docs/en/api/language/layout_tensor.md
(from python/tla_dsl/tools/generate_kernel_api_reference.py + English docstrings).
Translate/update this file by hand when the English reference changes.
Do not regenerate this file from a glossary.
-->

# Layout 与 Tensor

[语言参考](index.md) | [API 速查](../quick_reference.md)

Shape / Coord / Stride / Layout / Tensor 等前端结构化值的构造与视图，以及指针相关辅助接口。

## 本页符号

| 符号 | 说明 |
|------|------|
| [`tla.make_shape`](#tlamake_shape) | 构造 shape；分量可为嵌套 tuple。 |
| [`tla.make_coord`](#tlamake_coord) | 构造坐标树。 |
| [`tla.make_stride`](#tlamake_stride) | 构造 stride（嵌套规则与 `make_shape` 相同）。 |
| [`tla.make_layout`](#tlamake_layout) | 由 shape / stride 合成 layout。 |
| [`tla.make_layout_with_tag`](#tlamake_layout_with_tag) | 由扁平的矩阵或批矩阵 shape、元素类型与 layout tag 构造片上 `!tla.layout`。 |
| [`tla.tile_view`](#tlatile_view) | 在 `!tla.tensor` 源上按 tile 坐标粒度创建 tile 视图。 |
| [`tla.get_tile`](#tlaget_tile) | 从 tensor 提取扁平二维或三维子 tile（共享源缓冲）。 |
| [`tla.make_tensor`](#tlamake_tensor) | 由显式指针、layout 与可选 coord 构造 tensor。 |
| [`tla.make_rmem_tensor`](#tlamake_rmem_tensor) | 按指定的元素类型和布局（或形状）在 `rmem` 中分配张量。 |
| [`tla.make_tensor_like`](#tlamake_tensor_like) | 按参考 tile 的结构化元数据，在给定指针上构造同形态 tensor。 |
| [`tla.make_ptr`](#tlamake_ptr) | 由地址值构造指针。 |
| [`tla.recast_ptr`](#tlarecast_ptr) | 仅改变 `!tla.ptr` 的逻辑元素类型（不做 swizzle）。 |

## `tla.make_shape`

**源码：** [`catlass.core_api.make_shape`](../../../../catlass/core_api.py)

功能说明：

构造 shape；分量可为嵌套 tuple。

在 `@tla.kernel` 内：构造打包的 `!tla.shape`。在 kernel 外：同一
`_Shape` 类型，承载 Host int 树，供 `tla.make_layout` /
Host `tla.make_tensor` 使用。

函数原型：

```python
tla.make_shape(*components: IndexTree) -> TlaShape
```

参数说明：

- *`components`*（`IndexTree`）：shape 各维分量。`zN` / `nZ` /
  `L0Clayout` / `zNUnAlign` 的物理布局用嵌套 tuple。必填。Host 路径：仅 Python int。

约束说明：

- Kernel 路径：须在 `@tla.kernel` 内。
- Host 路径：无 frontend；仅 int 树。
- 至少提供 1 个 shape 分量。
- 线性 shape 可为一维 `(N,)`、二维 `(M, N)` 或三维 `(B, M, N)`。
- `zN` / `nZ` / `L0Clayout` / `zNUnAlign`：在 `make_layout` / `make_tensor` 中要用嵌套物理 shape `((m0, m1), (n0, n1))`。只写二维 `(M, N)` **不合法**；须改成嵌套，或使用 `make_tensor_like(..., layoutTag=zN)`（由逻辑二维 `origin_shape` 自动换算）。

调用示例：

```python
# 线性一维：
shape_1d = tla.make_shape(32)

# RowMajor / ColumnMajor（逻辑二维）：
shape = tla.make_shape(256, 128)

# zN 物理 shape（f16，逻辑 128x64）：
# m0=16，m1=8（=128/16）；n0=16，n1=4（=64/16）
zn_shape = tla.make_shape((16, 8), (16, 4))
```

---

## `tla.make_coord`

**源码：** [`catlass.core_api.make_coord`](../../../../catlass/core_api.py)

功能说明：

构造坐标树。

在 `@tla.kernel` 内：构造打包的 `!tla.coord`。在 kernel 外：同一
`_Coord` 类型，承载 Host int 树。

函数原型：

```python
tla.make_coord(*components: IndexTree) -> TlaCoord
```

参数说明：

- *`components`*（`IndexTree`）：coord 各维分量。必填。Host 路径：仅 Python int。

约束说明：

- Kernel 路径：须在 `@tla.kernel` 内。
- Host 路径：无 frontend；仅 int 树。
- 至少提供 1 个 coord 分量。

调用示例：

```python
coord = tla.make_coord(block_row, 0)
```

---

## `tla.make_stride`

**源码：** [`catlass.core_api.make_stride`](../../../../catlass/core_api.py)

功能说明：

构造 stride（嵌套规则与 `make_shape` 相同）。

在 `@tla.kernel` 内：构造打包的 `!tla.stride`。在 kernel 外：同一
`_Stride` 类型，承载 Host int 树。

函数原型：

```python
tla.make_stride(*components: IndexTree) -> TlaStride
```

参数说明：

- *`components`*（`IndexTree`）：stride 各维分量。必填。Host 路径：仅 Python int。

  常见写法：

  | 布局 | 典型 `make_stride(...)` | 含义 |
  | --- | --- | --- |
  | RowMajor / ColumnMajor / VectorLayout 一维 `(N,)` | `(1,)` | 沿该维的单位步长 |
  | RowMajor 二维 `(M, N)` | `(N, 1)` | 行方向每次跨 `N` 个元素；列方向跨 1 |
  | ColumnMajor 二维 `(M, N)` | `(1, M)` | 行方向跨 1；列方向每次跨 `M` 个元素 |
  | `zN` / `nZ` / … | 嵌套 `((s00, s01), (s10, s11))` | 与物理 `shape` 同结构；数值须匹配对应 layout |

  `zN`、`nZ` 和 `zNUnAlign` 的 C0 为 32 字节，M 方向分块大小为 16。`每块C0元素数 = 32 // sizeof(dtype)`（f16→16，f32→8），`每分块元素数 = 每块C0元素数 * 16`。

  `L0Clayout` 使用 16×16 分形块，每个分形块包含 256 个元素。

约束说明：

- Kernel 路径：须在 `@tla.kernel` 内。
- Host 路径：无 frontend；仅 int 树。
- 至少提供 1 个 stride 分量。
- 对 `zN` / `nZ` / `L0Clayout` / `zNUnAlign`，stride 数值须匹配
  layout（见示例）；`make_tensor` 会按 `shape` + `layoutTag` 检查。

调用示例：

```python
# 线性一维：
stride_1d = tla.make_stride(1)

# RowMajor 二维（逻辑 256x128，紧凑存放）：
stride = tla.make_stride(128, 1)

# f16 zN，逻辑尺寸 (128, 64)：
# shape = ((16, 8), (16, 4))
# stride = ((每块C0元素数，每分块元素数),
#           (1, 向上取整到16的M * 每块C0元素数))
#        = ((16, 256), (1, 2048))
zn_stride = tla.make_stride((16, 256), (1, 2048))

# f16 nZ，同一逻辑 (128, 64)：
# shape = ((16, 8), (16, 4))
# stride = ((1, 向上取整到16的N * 每块C0元素数),
#           (每块C0元素数，每分块元素数))
#        = ((1, 1024), (16, 256))
nz_stride = tla.make_stride((1, 1024), (16, 256))
```

---

## `tla.make_layout`

**源码：** [`catlass.core_api.make_layout`](../../../../catlass/core_api.py)

功能说明：

由 shape / stride 合成 layout。

在 `@tla.kernel` 内：构造 `!tla.layout`（对应 `tla.make_layout`）；
`shape` / `stride` 须来自 `make_shape` / `make_stride`。

在 kernel 外：同一 `_Layout` 类型；`shape` / `stride` 来自 Host
`make_shape` / `make_stride`（或等价 int 树），供
Host `tla.make_tensor` 使用。

函数原型：

```python
tla.make_layout(shape: Any, stride: Any, *, origin_shape: Any | None = None, layoutTag: _LayoutTag | None = None) -> TlaLayout
```

参数说明：

- `shape`（`_Shape` | int 树）：由 `tla.make_shape` 构造；Host 也可传 Python int 树。RowMajor / ColumnMajor 可写 `(N,)`、`(M, N)` 或 `(B, M, N)`。线性 layout 做成 tensor 的条件由 `tla.make_tensor` 检查。NZ 类布局使用 `((m0, m1), (n0, n1))`，也可在前面增加一个标量批次维，写作 `(B, (m0, m1), (n0, n1))`。
- `stride`（`_Stride` | int 树）：由 `tla.make_stride` 构造；Host 也可传与 `shape` 同嵌套的 int 树。
- `origin_shape`（`_Shape` | int 树 | None）：逻辑工作尺寸。可选，默认 `None`
  （推断；Host 上省略时等于 `shape`）。
- `layoutTag`（`_LayoutTag | None`）：布局标签，见 [布局标签](system.md#布局标签)。
  可选，默认 `None`（`RowMajor`）。

约束说明：

- Kernel 路径：须在 `@tla.kernel` 内；`shape` / `stride` 为 `make_shape` / `make_stride`（SSA）。
- Host 路径：无 frontend；Host `make_shape` / `make_stride` 或 int 树；结果供
  Host `tla.make_tensor`，不是 Kernel IR。
- RowMajor / ColumnMajor 省略 `origin_shape` 时推断为 `shape`；
  `zN` / `nZ` / `L0Clayout` / `zNUnAlign` 在 Kernel 上从
  `shape=((m0,m1),(n0,n1))` 推断为 `(m0*m1, n0*n1)`；Host 省略 origin 时默认等于 `shape`。
- **不要**给 `zN` / `nZ` / `L0Clayout` / `zNUnAlign` 配普通二维
  `shape`，检查会失败。请写嵌套物理 shape，或用
  `make_tensor_like(ptr, like, layoutTag=...)` 由 `like.origin_shape` 自动换算。

调用示例：

```python
# RowMajor 一维：
layout_1d = tla.make_layout(
    tla.make_shape(32),
    tla.make_stride(1),
    layoutTag=tla.arch.RowMajor,
)

# RowMajor 二维：
layout = tla.make_layout(
    tla.make_shape(256, 128),
    tla.make_stride(128, 1),
    layoutTag=tla.arch.RowMajor,
)

# 显式 f16 zN（逻辑 128x64 → 嵌套物理 + 二维 origin）：
# 前：逻辑 ND tile 为 (128, 64)。
zn = tla.make_layout(
    tla.make_shape((16, 8), (16, 4)),
    tla.make_stride((16, 256), (1, 2048)),
    origin_shape=tla.make_shape(128, 64),  # 拷贝/切块用的逻辑尺寸
    layoutTag=tla.arch.zN,
)
# 后：layout.shape 为 zN 打包；layout.origin_shape 仍为 (128, 64)。
```

---

## `tla.make_layout_with_tag`

**源码：** [`catlass.core_api.make_layout_with_tag`](../../../../catlass/core_api.py)

功能说明：

由扁平的矩阵或批矩阵 shape、元素类型与 layout tag 构造片上 `!tla.layout`。

函数原型：

```python
tla.make_layout_with_tag(shape: tuple, dtype: Any, layoutTag: _LayoutTag | None = None) -> TlaLayout
```

参数说明：

- `shape`（`tuple`）：扁平逻辑 extent `(rows, cols)` 或 `(batch, rows, cols)`。每个叶子为
  `int` 或运行时 `Numeric`（动态叶子）。必填。
- `dtype`（`Numeric` 子类）：元素类型；决定重映射物理树的 C0/分块几何。必填。
- `layoutTag`（`_LayoutTag | None`）：布局标签，见 [布局标签](system.md#布局标签)。
  可选，默认 `None`（`RowMajor`）。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 合成后的 layout 可通过 `tla.make_tensor(ptr, layout)` 用于片上指针，
  也可用于已按相应 tag 预打包的 GM 缓冲区，例如 `zN` 或 `nZ` 权重。
  普通 Host 内存的布局来自 Host tensor，不通过本接口绑定。
- `shape` 必须是扁平二元组或三元组；嵌套树与 `None` 叶子会被拒绝。
  默认批次间距覆盖填充后的完整矩阵存储；显式布局可指定独立间距。
- 结果 layout 的 origin shape 等于 `shape`（对齐后的 extent）；配合
  `tla.make_tensor(ptr, layout)` 落到片上指针。
- 本接口仅支持：`RowMajor`、`ColumnMajor`、`zN`、`nZ`、`zZMxScale`、
  `nNMxScale`、`L0Clayout`、`zNUnAlign`。
- `zZMxScale` / `nNMxScale` 要求元素类型为 `tla.Float8E8M0`。GM 侧
  MxScale tag 会被拒绝。

调用示例：

```python
# fp8 zN tile：M 运行时裁剪，K 向上取整到 64：
lay = tla.make_layout_with_tag((m_valid, k_l0), dtype_a, tla.arch.zN)
t_l1a = tla.make_tensor(l1a, lay)
```

---

## `tla.tile_view`

**源码：** [`catlass.core_api.tile_view`](../../../../catlass/core_api.py)

功能说明：

在 `!tla.tensor` 源上按 tile 坐标粒度创建 tile 视图。

函数原型：

```python
tla.tile_view(source: Tensor, shape: _Shape, coord: _Coord) -> TlaTensor
```

参数说明：

- `source`（`Tensor`）：源 `!tla.tensor`。必填。
- `shape`（`_Shape`）：tile 形状，由 `tla.make_shape` 构造。必填。
- `coord`（`_Coord`）：tile 坐标，由 `tla.make_coord` 构造（tile 粒度）。必填。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- `coord` 以 tile 粒度传入，前端会按 `shape` 换算为元素偏移。

调用示例：

```python
tile = tla.tile_view(
    source, tla.make_shape(256, 128), tla.make_coord(block_row, 0)
)
```

---

## `tla.get_tile`

**源码：** [`catlass.core_api.get_tile`](../../../../catlass/core_api.py)

功能说明：

从 tensor 提取扁平二维或三维子 tile（共享源缓冲）。

函数原型：

```python
tla.get_tile(tensor: Tensor, coord: TlaCoord, shape: TlaShape) -> TlaTensor
```

参数说明：

- `tensor`（`Tensor`）：源 `!tla.tensor`。必填。
- `coord`（`TlaCoord`）：由 `tla.make_coord` 得到的起点，相对源的扁平
  二维或三维元素偏移。必填。
- `shape`（`TlaShape`）：由 `tla.make_shape` 得到的请求 tile extent，
  扁平二维或三维，与源的逻辑秩相同。必填。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- `coord` 和 `shape` 须为扁平二维或三维。一维 `coord` 和 `shape` 会被拒绝。
- 结果的 `coord` 为 `coord + source.coord`。结果的 `origin_shape` 为按源有效范围裁剪后的请求 `shape`，物理 `shape` 由裁剪结果重新生成，`stride` 保持不变。
- `coord` 偏移必须落在源的 `origin_shape` 内——裁剪只缩短 extent，不会钳制偏移。
- 结果保留源张量的 layout tag。

调用示例：

```python
# 将 L1 A tile 的 K-pad 尾部清零（见 Tensor.fill）：
pad = tla.get_tile(t_l1a, tla.make_coord(0, k_valid),
                   tla.make_shape(m, k_l0 - k_valid))
pad.fill(0)
```

---

## `tla.make_tensor`

**源码：** [`catlass.core_api.make_tensor`](../../../../catlass/core_api.py)

功能说明：

由显式指针、layout 与可选 coord 构造 tensor。

在 `@tla.kernel` 内：构造打包的 `!tla.tensor` IR。
在 kernel 外：同一入口用 Host `tla.make_ptr` / `tla.make_layout`
直绑 Host tensor（无 DLPack）。

函数原型：

```python
tla.make_tensor(ptr: Pointer, layout: TlaLayout, coord: CoordLike | None = None) -> TlaTensor
```

参数说明：

- `ptr`（`Pointer`）：底层数据指针（Kernel 为 `!tla.ptr`，或 Host `make_ptr`）。必填。
- `layout`（`TlaLayout`）：tensor 布局，由 `tla.make_layout` 构造。必填。
- `coord`（`CoordLike | None`）：可选起始坐标；缺省视为零坐标。可选，默认 `None`。

约束说明：

- Kernel 路径：须在 `@tla.kernel` 内；指针、layout、coord 须匹配目标地址空间与 dtype。
- Host 路径使用 Host `make_ptr` 和 `make_layout`。嵌套 NZFamily 2*2 树必须满足
  布局约束，并使用平坦的逻辑 `origin_shape=(M, N)`。支持满足布局约束的局部视图。
  需验证完整 remap 和 DLPack 缓冲区时，使用 `from_dlpack`。Host 路径忽略 `loc`。
- `coord` 缺省为零坐标，秩与 layout 一致（秩 2 用 `make_coord(0, 0)`，秩 1 用 `make_coord(0)`）。元素类型与地址空间来自 `ptr`；layout tag、shape、stride、origin 来自 layout（未给 `origin_shape` 时 origin 默认为 `shape`）。
- Kernel 内 `make_tensor` 接受一维、二维或三维线性 layout。Kernel 内构造的一维线性 tensor，静态 stride 须为 `1`。一维 `RowMajor` 和一维 `ColumnMajor` 可以使用动态 stride；一维 `VectorLayout` 的动态 stride 会被拒绝。
- Host `make_tensor` 可绑定一维 `RowMajor`、`ColumnMajor` 或 `VectorLayout`。该 Host tensor 作为 GM kernel 参数的条件，见 [`tla.kernel`](../runtime/kernel_entry.md#tlakernel) 中的表「GM tensor 实参」。
- Kernel 路径支持 `RowMajor`、`ColumnMajor`、`VectorLayout`、`zN`、`nZ`、`L0Clayout`、
  `zNUnAlign`、片上 MX scale 标签 `zZMxScale` 和 `nNMxScale`，以及 GM MX scale 标签
  `RowMajorMxScaleA`、`ColMajorMxScaleA`、`RowMajorMxScaleB` 和 `ColMajorMxScaleB`。
  对于使用 `zN` / `nZ` / `L0Clayout` / `zNUnAlign` 的二维视图，物理 `shape` / `stride`
  为嵌套 2×2，逻辑 coord / `origin_shape` 仍是二维 `(M, N)`。若 `make_layout`
  省略 `origin_shape`，则从物理 shape 推断逻辑尺寸（例如 `(m0*m1, n0*n1)`）。
- Kernel 内部的批矩阵视图在物理 shape 和 stride 前增加标量批次维，
  origin 和坐标为扁平 `(B, M, N)`。批次 stride 以元素为单位，允许描述
  存储互不重叠的交错 NZ 矩阵。Kernel 内的批矩阵视图支持 GM→L1 `copy` 和
  `get_tile`。Host 通过 `from_dlpack` 绑定 NZ 布局时，逻辑形状为二维 `(M, N)`。
- 完整 Kernel 编译要求 `ptr` 具备底层存储；可运行 kernel 中片上指针的推荐形式是 `allocate`（可选再经 `recast_ptr`）。

调用示例：

```python
# Kernel IR：
tensor = tla.make_tensor(ptr, layout, coord=tla.make_coord(0, 0))

# Host 直绑（无 DLPack）：
host = tla.make_tensor(
    tla.make_ptr(tla.Float16, int(buf.data_ptr()), tla.AddressSpace.gm),
    tla.make_layout(
        tla.make_shape(128, 64),
        tla.make_stride(64, 1),
        layoutTag=tla.arch.RowMajor,
    ),
)
```

---

## `tla.make_rmem_tensor`

**源码：** [`catlass.core_api.make_rmem_tensor`](../../../../catlass/core_api.py)

功能说明：

按指定的元素类型和布局（或形状）在 `rmem` 中分配张量。元素未初始化。用常量或运行时整数下标访问单个元素。

张量通常分配在栈上。

函数原型：

```python
tla.make_rmem_tensor(layout_or_shape: _Layout | _Shape | int | tuple, dtype: type[Numeric]) -> Tensor
```

参数说明：

- `layout_or_shape`（`_Layout | _Shape | int | tuple`）：`tla.make_layout` 创建的静态布局、`tla.make_shape` 创建的静态形状、正整数或由正整数组成的非空元组。
- `dtype`（`type[Numeric]`）：元素类型。支持 `Bool`、8 位、16 位、32 位和 64 位的有符号与无符号整数，以及 `Float16`、`BFloat16`、`Float32` 和 `Float64`。

返回值：

- `Tensor`：位于 `AddressSpace.rmem` 中的张量，支持标量元素访问。

约束说明：

- 在 `@tla.kernel` 内调用。
- 自定义布局支持 `RowMajor`、`ColumnMajor` 和 `VectorLayout`。各维长度须为正，步长不能为负。若指定 `origin_shape`，须与 `shape` 相同。
- 写入元素后再读取。

补充说明：

使用静态下标访问 RMEM 张量时，编译器可能把 RMEM 元素保存在寄存器里。需要把数组放到栈上时，使用哪份栈空间取决于执行 `tla.make_rmem_tensor` 调用的核或线程。

- 在 Cube Core 上执行的调用使用该核的 AI Core 栈，包括 `tla.cube()` 里的调用。
- 在 Vector Core 上执行且位于 SIMT 向量函数之外的调用，使用该核的 AI Core 栈。这包括 `tla.vector()` 里的外层标量代码。
- 在 `tla.vec.func` 的 `mode="simt"` 区域内调用时，使用当前 SIMT 线程的栈。

每个执行核和每个 SIMT 线程都有各自的栈空间。数组只占用它所在的那份栈空间。

> 栈溢出警告
>
> 避免分配过大的 RMEM 数组。数组和同一个栈上的其他局部数据共用栈空间。总用量超过这个栈的上限时，可能发生栈溢出。
>
> - 如果 kernel 所需的 AI Core 栈空间超出 `aicore_stack_size`，加载可能失败并报 `acl.rt.binary_load_from_data failed with ret=107000`。可在 CANN 日志中查找 `min stack size is ... bytes, larger than current process configured stack size ... bytes`，确认是否为栈空间不足。
> - 设备检测到 SIMT 栈溢出时，CANN 可能报告 `VEC_ERR_DC_STACK_ADDR_OVFL_T0`（`The VEC SIMT stack overflows.`）。

调用示例：

```python
@tla.kernel
def local_table(out: tla.Tensor, i: tla.Int32, value: tla.Int32) -> None:
    table = tla.make_rmem_tensor((4, 8), tla.Int32)
    table[i, 2] = value
    out[0] = table[i, 2]
```

---

## `tla.make_tensor_like`

**源码：** [`catlass.core_api.make_tensor_like`](../../../../catlass/core_api.py)

功能说明：

按参考 tile 的结构化元数据，在给定指针上构造同形态 tensor。

函数原型：

```python
tla.make_tensor_like(ptr: Pointer, like: Tensor, layoutTag: _LayoutTag | None = None) -> TlaTensor
```

参数说明：

- `ptr`（`Pointer`）：目标数据指针。必填。
- `like`（`Tensor`）：参考 tile，提供结构化 tensor 元数据。必填。
- `layoutTag`（`_LayoutTag | None`）：覆盖参考 tile 的布局标签。可选，默认 `None`。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 参考 tile 须提供可用的结构化 tensor 元数据。
- 元素类型来自 `ptr` 的 `!tla.ptr` 指向类型；仅接受片上目标指针。

调用示例：

```python
dst = tla.make_tensor_like(ptr, like=src_tile, layoutTag=tla.arch.RowMajor)
```

---

## `tla.make_ptr`

**源码：** [`catlass.core_api.make_ptr`](../../../../catlass/core_api.py)

功能说明：

由地址值构造指针。

在 `@tla.kernel` 内：构造 `!tla.ptr`。在 kernel 外：同一 `Pointer` 类型，
持有 Host 地址，供 Host `tla.make_tensor` 使用（无 MLIR）；
`value` 须为 Python `int` 地址。

函数原型：

```python
tla.make_ptr(dtype: type[Numeric] | None, value: int | mlir_ir.Value | Numeric, mem_space: AddressSpace = AddressSpace.gm, *, assumed_align: int | None = None) -> Pointer
```

参数说明：

- `dtype`（`type[Numeric] | None`）：指针指向的元素类型；`None` 表示 `Int8`。必填。
- `value`（`int | mlir_ir.Value | Numeric`）：地址值。必填。Host 路径要求 `int`。
- `mem_space`（`AddressSpace`）：指针所在地址空间。可选，默认 `AddressSpace.gm`。
- `assumed_align`（`int | None`）：假定对齐字节数。可选，默认 `None`。

约束说明：

- Kernel 路径：须在 `@tla.kernel` 内；整型地址位宽须与目标 `mem_space` 匹配。
- Host 路径：无 frontend；结果仅供 Host `tla.make_tensor`。

调用示例：

```python
ptr = tla.make_ptr(tla.Float16, addr, mem_space=tla.AddressSpace.gm)
```

---

## `tla.recast_ptr`

**源码：** [`catlass.core_api.recast_ptr`](../../../../catlass/core_api.py)

功能说明：

仅改变 `!tla.ptr` 的逻辑元素类型（不做 swizzle）。

函数原型：

```python
tla.recast_ptr(ptr: Pointer, *, dtype: type[Numeric]) -> Pointer
```

参数说明：

- `ptr`（`Pointer`）：待重解释的指针。必填。
- `dtype`（`type[Numeric]`）：新的元素类型。必填。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 仅改变逻辑元素类型，不改变地址与 swizzle。

调用示例：

```python
ptr_f32 = tla.recast_ptr(ptr_f16, dtype=tla.Float32)
```
