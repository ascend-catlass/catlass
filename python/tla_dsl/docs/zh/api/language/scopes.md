---
nav_order: 11
---

<!--
Manually maintained Chinese Language reference.
Generated English source of truth: docs/en/api/language/scopes.md
(from python/tla_dsl/tools/generate_kernel_api_reference.py + English docstrings).
Translate/update this file by hand when the English reference changes.
Do not regenerate this file from a glossary.
-->

# 作用域与控制流

[语言参考](index.md) | [API 速查](../quick_reference.md)

Cube / Vector / `vec.func` 区域以及 kernel 侧循环范围。

从这些 region 内调用的外层 `def`、`tla.Constexpr` 函数入参与 `@tla.jit` helper，须遵守本节各 region 约束，以及所用算子条目的「约束说明」。

## 本页符号

| 符号 | 说明 |
|------|------|
| [`tla.range`](#tlarange) | 创建前端动态循环范围（支持 Python `range` 形态）。 |
| [`tla.range_constexpr`](#tlarange_constexpr) | 创建前端静态范围，用于可展开的 Python 循环。 |
| [`tla.cube`](#tlacube) | 进入 cube 核区域（矩阵乘与相关搬运）。 |
| [`tla.vector`](#tlavector) | 进入 vector 核区域（vector 搬运与同步）。 |
| [`tla.vec.func`](#tlavecfunc) | 进入 vector 函数区域（`tla.vec.func`），模式为 `simd` 或 `simt`。 |

## `tla.range`

**源码：** [`catlass.core_api.range`](../../../../catlass/core_api.py)

功能说明：

创建前端动态循环范围（支持 Python `range` 形态）。

函数原型：

```python
tla.range(start: IndexLike, end: IndexLike | None = None, step: IndexLike | None = None, *, unroll: int = -1, unroll_full: bool = False) -> _ast_helpers.FrontendRange
```

参数说明：

- `start`（`IndexLike`）：循环起点。省略 `end` 时，`start` 表示终点，循环从 0 开始。必填。
- `end`（`IndexLike | None`）：循环终点，不包含在迭代范围内。默认值为 `None`。
- `step`（`IndexLike | None`）：步长。负步长表示倒序迭代，默认步长为 1。
- `unroll`（`int`）：仅限关键字传入的编译期整数。默认值 `-1` 表示由编译器决定是否展开。
  `1` 表示禁止展开，`2` 至 `2147483647` 表示请求按指定倍数展开。
- `unroll_full`（`bool`）：仅限关键字传入的编译期布尔值。设置为 `True` 时请求完全展开。
  默认值为 `False`，启用时要求 `unroll=-1`。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 循环体须符合设备侧循环的控制流规则。
- 只有 `tla.vec.func(mode="simt", ...)` 内的循环可使用显式展开提示。
  内置 `range` 只接受位置参数。
- 编译器决定能否按请求展开。迭代次数在运行时确定的循环可能无法完全展开。
  如需在构建 kernel 时展开循环，请使用 `tla.range_constexpr`。
- 在 SIMT 区域中，编译器将 `tla.arch.thread_block_dim()` 折叠为该区域声明的尺寸。
  如果步长由 kernel 的运行时参数传入，展开后仍可能需要逐次检查边界。

调用示例：

```python
@tla.kernel
def increment(src: tla.Tensor, dst: tla.Tensor, n: tla.Int32):
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=128):
            tid, _, _ = tla.arch.thread_idx()
            step, _, _ = tla.arch.thread_block_dim()
            for i in tla.range(tid, n, step, unroll=4):
                dst[i] = src[i] + 1
        tla.pipe_barrier(tla.pipes.ALL)
```

---

## `tla.range_constexpr`

**源码：** [`catlass.core_api.range_constexpr`](../../../../catlass/core_api.py)

功能说明：

创建前端静态范围，用于可展开的 Python 循环。

函数原型：

```python
tla.range_constexpr(start: int, end: int | None = None, step: int | None = None) -> range
```

参数说明：

- `start`（`int`）：编译期循环起点（或当 `end` 缺省时的终点）。必填。
- `end`（`int | None`）：编译期循环终点（不含）。可选，默认 `None`。
- `step`（`int | None`）：编译期步长；缺省为 1。可选，默认 `None`。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 起止与步长须为编译期常量，用于可展开循环。
- 边界也可来自 `tla.as_numeric(...)` 等编译期 Numeric 值。
- 迭代次数达到 64 次及以上时发出 `DSLOptimizationWarning`，但继续展开；大循环应优先用 `tla.range(...)`。

调用示例：

```python
for k in tla.range_constexpr(0, 4):
    ...
```

---

## `tla.cube`

**源码：** [`catlass.core_api.cube`](../../../../catlass/core_api.py)

功能说明：

进入 cube 核区域（矩阵乘与相关搬运）。

函数原型：

```python
tla.cube() -> TlaRegion
```

参数说明：

无。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 用于包裹 cube 侧矩阵乘与相关搬运。

调用示例：

```python
with tla.cube():
    tla.mmad(acc=l0c, lhs=l0a, rhs=l0b, init_c=True)
```

---

## `tla.vector`

**源码：** [`catlass.core_api.vector`](../../../../catlass/core_api.py)

功能说明：

进入 vector 核区域（vector 搬运与同步）。

函数原型：

```python
tla.vector() -> TlaRegion
```

参数说明：

无。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 用于包裹 vector 侧搬运与同步；`tla.vec.func` 须嵌套在其内。

调用示例：

```python
with tla.vector():
    tla.copy(dst=x_ub, src=x_gm)
```

---

## `tla.vec.func`

**源码：** [`catlass.core_api._vec_func`](../../../../catlass/core_api.py)

功能说明：

进入 vector 函数区域（`tla.vec.func`），模式为 `simd` 或 `simt`。

函数原型：

```python
tla.vec.func(*, mode: str = 'simd', thread_block_dim: int | tuple[int, int, int] | list[int] | None = None) -> TlaRegion
```

参数说明：

- `mode`（`str`）：`simd`（默认，寄存器 vector / mask）或 `simt`（SIMT）。可选，默认 `"simd"`。
- `thread_block_dim`（`int | tuple[int, int, int] | list[int] | None`）：SIMT thread-block 形状；仅在 `mode="simt"` 时有效。传入 `int n` 表示 `(n, 1, 1)`。可选，默认 `None`。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须嵌套在 `tla.vector()` 内。
- 寄存器 vector / mask API 与 `local_mem_bar` 须在此区域内调用。
- `mode` 须为 `"simd"` 或 `"simt"`。
- `thread_block_dim` 在 `mode="simt"` 时必填，在 `mode="simd"` 时禁止。
- `thread_block_dim` 各分量须为正，乘积不超过 2048。
- SIMT 区域可从 kernel 体捕获标量运行期值，以及通过 `t.ptr` / `t.ptr_with_coord` 读取的 tensor 指针；`index` 类型的捕获会被拒绝。
- SIMT：片上 scratch 用 `tla.allocate` 分配；通过 `tensor[i]` 访问时须在区域外完成分配并建好视图，直接使用裸指针时也可在区域内分配；用 `tla.arch.thread_idx` / `thread_block_dim` 索引，用 `tla.arch.sync_threads` 同步。
- `mode="simt"`：前端拒绝在区域内创建 tensor/view（`make_tensor` / `make_tensor_like` / `get_tile` / `tile_view` 须在区域外；`allocate` 的结果作为裸指针使用时允许在区域内调用）。`mode="simd"`：前端**不**拒绝区域内的 `make_tensor` / `get_tile` / `tile_view`，可以编译通过；推荐把持久访存基址放在 `tla.vec.func` **外**建好（通常 `tla.allocate` 再 `tla.make_tensor`，或区域外 `get_tile`），以便 lowering 使用稳定基址，区域内再用 `tla.tile_view`（或继续构造）取工作窗口。

调用示例：

```python
# 推荐：持久基址在 vec.func 外；区内用 tile_view 取窗。
# mode="simd" 下 make_tensor / get_tile 也可编译（与 simt 不同）。
ub_ptr = tla.allocate(256, tla.Float32, tla.AddressSpace.ub, 256)
base_ub = tla.make_tensor(
    ub_ptr,
    tla.make_layout(
        tla.make_shape(256),
        tla.make_stride(1),
        layoutTag=tla.arch.RowMajor,
    ),
)
with tla.vector():
    with tla.vec.func(mode="simd"):
        view = tla.tile_view(
            base_ub, tla.make_shape(64), tla.make_coord(0))
        x_reg = view.load()
        # `y_reg` 表示已有的向量寄存器；此处省略其生成过程。
        z = tla.add(x_reg, y_reg)
```
