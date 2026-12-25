---
nav_order: 6
---

<!--
Manually maintained Chinese Language reference.
Generated English source of truth: docs/en/api/language/simt.md
(from python/tla_dsl/tools/generate_kernel_api_reference.py + English docstrings).
Translate/update this file by hand when the English reference changes.
Do not regenerate this file from a glossary.
-->

# SIMT 向量计算

[语言参考](index.md) | [API 速查](../quick_reference.md)

SIMT 是逐线程的向量执行模式，以 `tla.vec.func(mode="simt", thread_block_dim=...)` 进入。
函数体描述每个线程执行的代码。线程通过 `tla.arch.thread_idx()` 获取自身索引，使用 `tensor[index]` 读写 GM／UB 中的元素，并通过标量运算处理数据。支持的接口和限制见下方说明。

```python
with tla.vector():
    with tla.vec.func(mode="simt", thread_block_dim=400):
        tid, _, _ = tla.arch.thread_idx()
        nthreads, _, _ = tla.arch.thread_block_dim()
        for i in tla.range(tid, 400, nthreads):
            gm_c[i] = gm_a[i] + gm_b[i]
    tla.pipe_barrier(tla.pipes.ALL)
```

子节顺序与 [SIMD 向量计算](simd/index.md#simd-向量计算) 对齐：先说明区域能写什么，再说明线程如何搬数与计算。
线程索引 / block 几何 / `sync_threads` 见 [系统变量访问](system.md#系统变量访问)。

## 本页符号

| 符号 | 说明 |
|------|------|
| [`tla.arch.mul_hi`](#tlaarchmul_hi) | 返回同一线程中两个整数的完整乘积的高半部分，结果类型与输入相同。 |
| [`tla.math.log1p`](#tlamathlog1p) | 计算逐线程标量加一后的自然对数。 |
| [`tla.math.rsqrt`](#tlamathrsqrt) | 计算逐线程标量的平方根倒数。 |
| [`tla.math.erfc`](#tlamatherfc) | 计算逐线程 f32 标量的互补误差函数值。 |
| [`tla.math.erfinv`](#tlamatherfinv) | 计算逐线程 f32 标量的逆误差函数值。 |
| [`tla.math.expm1`](#tlamathexpm1) | 对逐线程 f32 标量 `x` 计算 `e**x - 1`。 |
| [`tla.math.signbit`](#tlamathsignbit) | 检测逐线程 f32 标量的符号位。 |
| [`tla.math.isnan`](#tlamathisnan) | 每个线程返回一个 `Bool`，输入为静默 NaN 或信号 NaN 时返回真，与符号位无关。 |
| [`tla.math.isinf`](#tlamathisinf) | 每个线程返回一个 `Bool`，输入为正无穷或负无穷时返回真。 |
| [`tla.math.isfinite`](#tlamathisfinite) | 每个线程返回一个 `Bool`，输入为正规数、次正规数、正零或负零时返回真。 |

## 区域范围

区域由 `tla.vec.func` 声明（见 [作用域和控制流](scopes.md)），负责几何规则、
每 block 至多 2048 线程，以及捕获规则：标量运行期值，以及通过 `t.ptr` /
`t.ptr_with_coord` 读取的 tensor 指针。片上 scratch 用
`tla.allocate` 分配（见 [资源管理](resources.md)）：若在区域内通过
`tensor[i]` 访问，须在区域外完成分配并建好视图；直接使用裸指针时也可在区域内
分配。分配后在 `tla.vector()` 内做 pipe barrier，如上例。

**SIMT 区域内可写内容**

函数体是逐线程标量代码，可用：

- 对 `gm` / `ub` tensor 的元素访问（`tensor[i]`、`tensor[i] = value`）——见下方
  [元素访问](#元素访问)。
- tensor 指针：`tensor.ptr`（原始存储基址）与 `tensor.ptr_with_coord`（视图起始地址），
  支持元素偏移运算——见下方 [指针访问](#指针访问)。
- 对 `gm` / `ub` 元素的原子加、减、最大值、原子比较交换、原子按位或与原子交换（`tla.arch.atomic_add(ptr, value)`、`tla.arch.atomic_sub(ptr, value)`、`tla.arch.atomic_max(ptr, value)`、`tla.arch.atomic_cas(ptr, compare, value)`、`tla.arch.atomic_or(ptr, value)`、`tla.arch.atomic_exch(ptr, value)`）——见
  [系统变量访问](system.md#系统变量访问)。
- 对 `Numeric` 的标量算术、比较、选择与转换，各自生成逐线程 op——见下方
  [基础算术](#基础算术)、[比较与选择](#比较与选择)、[类型转换](#类型转换)。
- `tla.range` 循环与运行期 `if`。
- `tla.print`：逐线程标量、格式化字符串及 GM／UB 前缀，见 [调试与打印](debug.md)。
- `tla.arch.warp_reduce_sync`：对 Warp 内的活跃线程执行 add/max/min 归约——见
  [系统变量访问](system.md#系统变量访问)。
- Warp 数据交换 `tla.arch.shuffle_sync` / `shuffle_sync_up` /
  `shuffle_sync_down` / `shuffle_sync_bfly`：在 Warp 内按 Lane ID 交换寄存器数据——见
  [系统变量访问](system.md#系统变量访问)。
- Warp 查询 `tla.arch.warpsize` / `lane_idx` / `lanemask_eq` / `lanemask_lt` /
  `lanemask_le` / `lanemask_gt` / `lanemask_ge` / `activemask` / `vote_ballot_sync` / `vote_all_sync` / `vote_any_sync`——见 [系统变量访问](system.md#系统变量访问)。
- `tla.arch.thread_idx` / `thread_block_dim` / `sync_threads`，以及 launch 级
  `tla.arch.block_idx` / `block_num`——见 [系统变量访问](system.md#系统变量访问)。

编译时会拒绝：

- 寄存器向量与 mask 相关——`VectorSSA` / `MaskSSA`、[SIMD 向量计算](simd/index.md#simd-向量计算)
  下的算术与 mask 接口、`Tensor.load` / `Tensor.store`、`tla.full`、
  `tla.create_mask`。这些接口用于 SIMD 寄存器向量编程。
- `tla.copy`：DMA 需要捕获 tensor 本身，而 SIMT 区域只能捕获标量运行期值和
  tensor 指针。可在进入区域前完成搬数，或让各线程直接按索引访问全局内存。
- `tla.local_mem_bar`、`tla.data_sync_barrier`、`tla.pipe_barrier`、`tla.nop`。
- `tla.arch.atomic_min`：标量 PIPE_S 原子操作。在 MIX 核中，必须在
  `tla.vector()` 或 `tla.cube()` 内调用。仅非 MIX 核允许在顶层调用。
  不得在 `tla.vec.func` 内调用，包括 `mode="simt"`。见
  [系统变量访问](system.md#tlaarchatomic_min)。
- 任意 `tla.vec.func` 内的 `while`；迭代请用 `tla.range`。
- 嵌套的 `tla.vec.func`。

## 元素访问

线程通过对 `gm`、`ub` 或 `rmem` tensor 的元素访问搬数：`value = tensor[i]` 与
`tensor[i] = value`，生成逐线程 `tla.simt_load` / `tla.simt_store`。布局须为
`RowMajor`、`ColumnMajor` 或 `VectorLayout`，逻辑秩为 1 或 2；除 `Bool` 外不支持亚字节元素类型。
二者文档见 [标量读](data_movement/scalar_get.md) 与 [标量写](data_movement/scalar_set.md)。

```python
with tla.vec.func(mode="simt", thread_block_dim=256):
    tid, _, _ = tla.arch.thread_idx()
    gm_out[tid] = gm_in[tid]
```

## 指针访问

`tensor.ptr` 返回 tensor 的原始存储基址（`Pointer`）；`tensor.ptr_with_coord`
返回视图起始地址，即该基址向前 `coord[0]*stride[0] + coord[1]*stride[1]` 个
元素处。二者在 kernel 标量代码与 SIMT 区域内均可用，且都支持元素偏移运算
（`t.ptr + offset`）。Dynamic-GM Tensor 形参以 `arg.ptr` /
`arg.ptr_with_coord` 暴露同样的两个属性。

`tla.tile_view` 的坐标按 tile 粒度给出，因此 8 行 shape 上的
`tla.make_coord(block, 0)` 使视图从第 `block*8` 行开始。运行期坐标（如
`tla.arch.block_idx()` 或循环变量）受支持：偏移由该视图的
`tile_view` / `tla.make_tensor` 操作数计算得出。经运行期控制流选择的视图没有
唯一来源：应在各分支先取 `t.ptr_with_coord`（或 `t.ptr` 取原始基址），再选择指针
（如 `va.ptr_with_coord if cond else vb.ptr_with_coord`），不要先选择 tensor。

`ptr_with_coord` 要求线性布局（`RowMajor`、`ColumnMajor` 或
`VectorLayout`）且逻辑秩为 1 或 2，因为偏移只覆盖两个维度。在 SIMT 区域内读取
`t.ptr` 会把 tensor 的存储作为一个裸指针 launch 参数传入（GM 或 UB，静态
shape）；`ptr_with_coord` 复用区域元素访问已有的视图指针，不占用额外参数。

打包的亚字节元素类型（如 `tla.Float4E2M1`）仍按逻辑元素计偏移：两个 FP4
元素共用一个字节，地址按每元素半个字节前进，因此视图起点必须是 2 的倍数。
编译期已知起点落在半字节处会报错；运行期起点同样须为偶数，并按打包系数换算，
与 Ascend C 的 FP4 地址换算一致。

```python
row = tla.arch.block_idx()
tail = tla.tile_view(gm_out, tla.make_shape(8, 16), tla.make_coord(row, 0))

with tla.vec.func(mode="simt", thread_block_dim=256):
    tid, _, _ = tla.arch.thread_idx()
    view_ptr = tail.ptr_with_coord  # 原始基址 + row*8 行
    raw_ptr = tail.ptr              # 原始存储基址
```

## 基础算术

`Numeric` 上的算术与一元 math 在 SIMT 区域内仍用与 SIMD 相同的写法，但生成逐线程
op：`+` / `-` / `*` / `/` 变为 `tla.simt_add` / `simt_sub` / `simt_mul` /
`simt_div`；`tla.exp` / `log` / `abs` / `sqrt` / `floor` / `trunc` / `roundeven` / `round` / `max` / `min` 变为对应的
`simt_` 形态。`tla.math.ceil` 及其兼容别名 `tla.ceil` 均生成 `tla.simt_ceil`。`tla.math.round` 及其兼容别名 `tla.round` 均生成 `tla.simt_round`。条目与 [SIMD 向量计算 / 基础算术](simd/arithmetic.md#基础算术) 共用，各条约束说明中写明
SIMT 形态。

`tla.exp`、`tla.log`、`tla.math.floor`（兼容别名 `tla.floor`）、`tla.math.ceil`（兼容别名 `tla.ceil`）、`tla.math.trunc`（兼容别名 `tla.trunc`）、`tla.math.roundeven`（兼容别名 `tla.roundeven`）、`tla.math.round`（兼容别名 `tla.round`）、`tla.math.log1p` 和 `tla.math.rsqrt` 的标量形态仅支持在 `tla.vec.func(mode="simt")` 内调用。`tla.math.sin`、`tla.math.cos`、`tla.math.tan`、`tla.math.asin`、`tla.math.acos`、`tla.math.atan`、`tla.math.sinh`、`tla.math.cosh` 和 `tla.math.tanh` 也仅支持在 SIMT 区域内调用。

`tla.math.erfc`、`tla.math.erfinv` 和 `tla.math.expm1` 仅支持在 SIMT 区域内调用，每个线程接收并返回一个 `Float32` 标量。

`tla.math.signbit`（兼容别名 `tla.signbit`）仅支持在 SIMT 区域内调用，每个线程接收一个 `Float32` 标量，并返回一个 `Int32` 符号位。

[`tla.math.fma`](simd/arithmetic.md#tlamathfma) 对三个同类型标量（f16、bf16 或 f32）执行融合乘加，返回值与输入同类型。[`tla.math.rem`](simd/arithmetic.md#tlamathrem) 计算与被除数同号的 f32 余数。两个接口均仅支持在 SIMT 区域内调用。两个接口的顶层别名分别为 `tla.fma` 和 `tla.rem`。

[`tla.math.log2`](simd/arithmetic.md#tlamathlog2) 和 [`tla.math.log10`](simd/arithmetic.md#tlamathlog10) 的标量形态仅在 SIMT 区域内可用。输入支持 f16、bf16、f32，返回值与输入同类型。标量调用省略 `mask` 并使用默认的 `mode`。对应的兼容别名分别为 `tla.log2` 和 `tla.log10`。

```python
with tla.vec.func(mode="simt", thread_block_dim=256):
    tid, _, _ = tla.arch.thread_idx()
    x = gm_in[tid]
    gm_out[tid] = tla.sqrt(tla.exp(x) + tla.abs(x))
```

### `tla.arch.mul_hi`

**源码** [`catlass.core_api.arch_mul_hi`](../../../../catlass/core_api.py)

说明

返回两个线程内整数标量完整乘积的高半部分，结果类型与操作数相同。32 位输入返回第 63～32 位，64 位输入返回第 127～64 位。

原型

```python
tla.arch.mul_hi(
    lhs: Int32 | UInt32 | Int64 | UInt64,
    rhs: Int32 | UInt32 | Int64 | UInt64,
) -> Int32 | UInt32 | Int64 | UInt64
```

参数

- `lhs`（`Int32 | UInt32 | Int64 | UInt64`）为左操作数，必填。
- `rhs`（`Int32 | UInt32 | Int64 | UInt64`）为右操作数，必填。

约束

- 仅在 Ascend 950PR&950DT系列产品的 SIMT 向量函数内调用。
- 两个操作数须是同一种受支持的整数类型。操作数类型决定乘积的有符号性。
- 字面量使用对应的整数类型显式构造。

示例

```python
with tla.vector():
    with tla.vec.func(mode="simt", thread_block_dim=128):
        tid, _, _ = tla.arch.thread_idx()
        dst[tid] = tla.arch.mul_hi(lhs[tid], rhs[tid])
```

---

### `tla.math.log1p`

**源码：** [`catlass.core_api.log1p`](../../../../catlass/core_api.py)

功能说明：

计算逐线程标量加一后的自然对数。

`tla.math.log1p` 是推荐名称，别名 `tla.log1p` 指向同一个函数。

函数原型：

```python
tla.math.log1p(x: Float32 | float) -> Float32
```

参数说明：

- `x`（`Float32 | float`）：必填。输入标量。

约束说明：

- 在 `@tla.kernel` 和 `tla.vec.func(mode="simt")` 区域内调用。
- 标量操作数和结果均为 Float32。Python float 字面量会转换为 Float32。
- 不支持 VectorSSA 操作数和执行掩码。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=256):
    tid, _, _ = tla.arch.thread_idx()
    gm_out[tid] = tla.math.log1p(gm_in[tid])
```

### `tla.math.rsqrt`

**源码：** [`catlass.core_api.rsqrt`](../../../../catlass/core_api.py)

功能说明：

计算逐线程标量的平方根倒数。生成逐线程的 `tla.simt_rsqrt` 操作。

`tla.math.rsqrt` 是推荐名称，别名 `tla.rsqrt` 指向同一个函数。

函数原型：

```python
tla.math.rsqrt(x: Float16 | BFloat16 | Float32 | float) -> Float16 | BFloat16 | Float32
```

参数说明：

- `x`（`Float16 | BFloat16 | Float32 | float`）：必填。输入标量。

约束说明：

- 在 `@tla.kernel` 和 `tla.vec.func(mode="simt")` 区域内调用。
- 结果类型与标量输入类型相同。Python float 字面量会转换为 Float32。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=256):
    tid, _, _ = tla.arch.thread_idx()
    gm_out[tid] = tla.math.rsqrt(gm_in[tid])
```

---

### `tla.math.erfc`

**源码：** [`catlass.core_api.erfc`](../../../../catlass/core_api.py)

功能说明：

计算逐线程 f32 标量的互补误差函数值。

有两个调用方式：`tla.math.erfc`（正式名）和 `tla.erfc`（兼容别名）；两者是同一个函数对象。

函数原型：

```python
tla.math.erfc(operand: Numeric) -> Numeric
```

参数说明：

- `operand`（`Numeric`）：源 f32 标量。必填。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.vec.func(mode="simt")` 内调用。
- 操作数和结果的类型均为 `tla.Float32`。
- 调用底层 SIMT `erfcf` 数学函数。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=256):
    y = tla.math.erfc(x)
```

---

### `tla.math.erfinv`

**源码：** [`catlass.core_api.erfinv`](../../../../catlass/core_api.py)

功能说明：

计算逐线程 f32 标量的逆误差函数值。输入为 -1 和 1 时分别返回负无穷和正无穷，超出 [-1, 1] 时返回 NaN。

有两个调用方式：`tla.math.erfinv`（正式名）和 `tla.erfinv`（兼容别名）；两者是同一个函数对象。

函数原型：

```python
tla.math.erfinv(operand: Numeric) -> Numeric
```

参数说明：

- `operand`（`Numeric`）：源 f32 标量。必填。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.vec.func(mode="simt")` 内调用。
- 操作数和结果的类型均为 `tla.Float32`。
- 调用底层 SIMT `erfinvf` 数学函数。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=256):
    y = tla.math.erfinv(x)
```

---

### `tla.math.expm1`

**源码：** [`catlass.core_api.expm1`](../../../../catlass/core_api.py)

功能说明：

对逐线程 f32 标量 `x` 计算 `e**x - 1`。

有两个调用方式：`tla.math.expm1`（正式名）和 `tla.expm1`（兼容别名）；两者是同一个函数对象。

函数原型：

```python
tla.math.expm1(operand: Numeric) -> Numeric
```

参数说明：

- `operand`（`Numeric`）：源 f32 标量。必填。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.vec.func(mode="simt")` 内调用。
- 操作数和结果的类型均为 `tla.Float32`。
- 调用底层 SIMT `expm1f` 数学函数。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=256):
    y = tla.math.expm1(x)
```

---

### `tla.math.signbit`

**源码：** [`catlass.core_api.signbit`](../../../../catlass/core_api.py)

功能说明：

检测逐线程 f32 标量的符号位。

有两个调用方式：`tla.math.signbit`（正式名）和 `tla.signbit`（兼容别名）；两者是同一个函数对象。

符号位为 1 时结果为 `1`，否则为 `0`。该规则同样适用于负零、负无穷和负 NaN（结果为 `1`），以及正零、正无穷和正 NaN（结果为 `0`）。

函数原型：

```python
tla.math.signbit(operand: Numeric) -> Int32
```

参数说明：

- `operand`（`Numeric`）：源 f32 标量。必填。

返回值说明：

- `Int32`：符号位，`0` 或 `1`。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.vec.func(mode="simt")` 内调用。
- 操作数的类型须为 `tla.Float32`，结果的类型为 `tla.Int32`。
- 调用底层 SIMT `signbit(float)` 数学函数。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=256):
    y = tla.math.signbit(x)
```

---

## 比较与选择

标量比较生成 `tla.simt_cmp` 并返回 `Bool`。将这个 `Bool` 传给 `tla.where` 会生成 `tla.simt_where`。共用的选择接口见 [SIMD 向量计算 / 比较与选择](simd/compare_select.md#比较与选择)。

`tla.math.isnan`、`tla.math.isinf` 和 `tla.math.isfinite` 对浮点标量进行逐线程判定，每个线程返回一个 `Bool`。

```python
with tla.vec.func(mode="simt", thread_block_dim=256):
    tid, _, _ = tla.arch.thread_idx()
    a = gm_a[tid]
    gm_out[tid] = tla.where(a > 0.0, a, -a)
```

### `tla.math.isnan`

**源码：** [`catlass.core_api.isnan`](../../../../catlass/core_api.py)

功能说明：

每个线程返回一个 `Bool`。输入为静默 NaN 或信号 NaN 时返回真，与符号位无关。`tla.math.isnan` 与 `tla.isnan` 是同一个函数。

函数原型：

```python
tla.math.isnan(operand: Float16 | BFloat16 | Float32 | float, *, mask: None = None) -> Bool
```

参数说明：

- `operand`（`Float16 | BFloat16 | Float32 | float`）：浮点标量。Python 的 `float` 按 `Float32` 处理。
- `mask`（`None`）：只能省略此关键字参数或传入 `None`。

约束说明：

- 在 `@tla.kernel` 装饰的函数中，仅可在 `tla.vec.func(mode="simt")` 区域内调用。
- 支持的标量类型为 `Float16`、`BFloat16` 和 `Float32`。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=128):
    tid, _, _ = tla.arch.thread_idx()
    flag = tla.math.isnan(src[tid])
    dst[tid] = tla.where(flag, 1, 0)
```

---

### `tla.math.isinf`

**源码：** [`catlass.core_api.isinf`](../../../../catlass/core_api.py)

功能说明：

每个线程返回一个 `Bool`。输入为正无穷或负无穷时返回真。`tla.math.isinf` 与 `tla.isinf` 是同一个函数。

函数原型：

```python
tla.math.isinf(operand: Float16 | BFloat16 | Float32 | float, *, mask: None = None) -> Bool
```

参数说明：

- `operand`（`Float16 | BFloat16 | Float32 | float`）：浮点标量。Python 的 `float` 按 `Float32` 处理。
- `mask`（`None`）：只能省略此关键字参数或传入 `None`。

约束说明：

- 在 `@tla.kernel` 装饰的函数中，仅可在 `tla.vec.func(mode="simt")` 区域内调用。
- 支持的标量类型为 `Float16`、`BFloat16` 和 `Float32`。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=128):
    tid, _, _ = tla.arch.thread_idx()
    flag = tla.math.isinf(src[tid])
    dst[tid] = tla.where(flag, 1, 0)
```

---

### `tla.math.isfinite`

**源码：** [`catlass.core_api.isfinite`](../../../../catlass/core_api.py)

功能说明：

每个线程返回一个 `Bool`。输入为正规数、次正规数、正零或负零时返回真。`tla.math.isfinite` 与 `tla.isfinite` 是同一个函数。

函数原型：

```python
tla.math.isfinite(operand: Float32 | float, *, mask: None = None) -> Bool
```

参数说明：

- `operand`（`Float32 | float`）：浮点标量。Python 的 `float` 按 `Float32` 处理。
- `mask`（`None`）：只能省略此关键字参数或传入 `None`。

约束说明：

- 在 `@tla.kernel` 装饰的函数中，仅可在 `tla.vec.func(mode="simt")` 区域内调用。
- 仅支持 `Float32` 标量。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=128):
    tid, _, _ = tla.arch.thread_idx()
    flag = tla.math.isfinite(src[tid])
    dst[tid] = tla.where(flag, 1, 0)
```

---

## 类型转换

`Numeric.to` 在 SIMT 区域内生成逐线程 `tla.simt_cast`，区域外走核内标量转换；
条目见 [标量计算](values_types.md)。寄存器向量的 `tla.cast` 没有逐线程对应物。

```python
with tla.vec.func(mode="simt", thread_block_dim=256):
    tid, _, _ = tla.arch.thread_idx()
    gm_f32[tid] = gm_f16[tid].to(tla.Float32)
```
