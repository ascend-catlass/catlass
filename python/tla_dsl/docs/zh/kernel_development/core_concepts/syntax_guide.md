---
nav_order: 10
---

# 语法约束

CATLASS Python 采用 Python 作为 kernel 描述语言，但受 NPU 架构、性能等因素限制，CATLASS Python 并不支持完整的 Python 语言特性。只有部分 Python 写法能够被映射为有意义的 NPU 指令。本文介绍这些限制。

## 基本概念

### `@tla.kernel` 与 `@tla.jit` 装饰器

- `@tla.kernel`：NPU kernel 入口，当前不支持直接调用。须先通过
  `compiled = tla.compile(kernel, *sample_args)` 显式编译，再通过
  `compiled(*runtime_args, block_num=...)` 启动。
- `@tla.jit` 用于定义可包含设备操作和运行时控制流的辅助函数。JIT 辅助函数不能直接调用 `@tla.kernel` 函数。kernel 由 Host 调用编译后的函数启动。

### 值、分支与循环的动态与静态

静态值在编译期确定，动态值在运行时确定。分支和循环何时执行还取决于具体写法。

| 类别 | 判定 | 例子 |
| --- | --- | --- |
| 静态 | 编译期确定 | 字面量、`tla.Constexpr[T]` 参数、`tla.const_expr(...)` 的值 |
| 动态 | 运行时确定 | 张量元素、`tla.arch.block_idx()`、`tla.arch.block_num()`、动态循环的循环变量及其运算结果（运行时变量类型为 `tla.Int32`/`tla.Bool` 等 `tla.*` 标量类型） |

由此区分两类控制流：

- **动态分支/循环**：依赖运行时值的 `if` 和 `while` 在 NPU 上执行。动态区域受提前退出、携带状态结构等约束。
- **编译期分支/展开**：编译期条件（例如 `if True:`、`if tla.const_expr(...)`）在构建 kernel 时选择分支。使用 `tla.range_constexpr(...)` 按编译期边界展开循环体。两种形式均不产生对应的 NPU 分支或循环指令。

在 kernel 及其调用的 `@tla.jit` 辅助函数中，`for i in range(...)` 和 `for i in tla.range(...)` 的计数循环语义相同。即使边界是常量，两者也在 NPU 上执行。在普通 Host Python 代码中，`range(...)` 沿用 Python 语义。

在 SIMT 区域中，用 `step, _, _ = tla.arch.thread_block_dim()` 取得线程块宽度。编译器将 `step` 折叠为该区域声明的宽度。例如，`tla.range(tid, n, step, unroll=4)` 请求每组处理 4 次迭代。即使最后一组不足 4 次，循环仍只访问原有索引。如果步长由 kernel 的运行时参数传入，展开后仍可能需要逐次检查边界。展开可能增加寄存器用量，建议按实际输入测量性能。

### 编译期求值

kernel 调用的普通 Python 辅助函数在编译期于 Host 执行，可以计算编译期常量，也可以调用受支持的 TLA API。辅助函数包含运行时控制流时，使用 `@tla.jit` 装饰。

需要显式声明"这个参数是编译期常数"时，用注解 `tla.Constexpr[T]`（如 `reverse: tla.Constexpr[bool]`）；`tla.const_expr(...)` 将条件标记为编译期可求值。

**示例：host 函数与 `tla.range_constexpr` 的编译期常量展开**

=== "原始代码"

    ```python
    def host_square(x: int) -> int:
        return x * x

    @tla.kernel
    def const_expand_kernel() -> None:
        n = host_square(3)      # 参数为字面量，编译期求值为 9
        for i in tla.range_constexpr(n):  # 编译期展开
            tla.make_coord(i, 0)
    ```

=== "编译期展开后"

    ```python
    @tla.kernel
    def const_expand_kernel() -> None:
        tla.make_coord(0, 0)
        tla.make_coord(1, 0)
        tla.make_coord(2, 0)
        tla.make_coord(3, 0)
        tla.make_coord(4, 0)
        tla.make_coord(5, 0)
        tla.make_coord(6, 0)
        tla.make_coord(7, 0)
        tla.make_coord(8, 0)
    ```

### 编译期展开

需要小规模、有意的编译期展开时，使用 `tla.range_constexpr(...)`。边界须为编译期 Python 整数（也可来自 `tla.as_numeric(...)` 等编译期 Numeric 值）；Python 在构建 kernel 时执行循环并展开循环体。迭代次数达到 64 次及以上时，CATLASS 会在展开前发出一条 `DSLOptimizationWarning`，但**仍会继续展开**。运行期计数循环使用内建 `range(...)` 或 `tla.range(...)`。

```python
@tla.kernel
def static_stages(count: tla.Constexpr[int]) -> None:
    for stage in tla.range_constexpr(count):
        emit_stage(stage)
```

编译期 `while` 使用 `while tla.const_expr(condition):`，告警行为相同；条件写错可能导致编译无法终止，有界重复更推荐 `tla.range_constexpr(...)`。

## 控制流限制

### 三种 for

| 写法 | 语义 | 适用场景 |
| --- | --- | --- |
| `for i in range(...)` 或 `for i in tla.range(...)` | 设备侧计数循环 | 边界可为编译期整数或运行时整数 |
| `for i in tla.range_constexpr(...)` | 编译期展开 | 边界为编译期整数 |

循环目标须为简单局部变量名，作用域限于循环内。两种设备侧写法均接受 `end`、`start, end` 或 `start, end, step` 这三种位置参数形式，并支持负步长。

### 动态 if 与 while

- 条件依赖运行时变量时，`if`/`while` 编译为NPU分支/循环；两个分支、循环体与条件区域都会生成NPU代码。
- 动态 if/while 体内的赋值目标受限，按出现位置区分：

| 语句 | 动态 if/while 体内 | 动态 for 体内 |
| --- | --- | --- |
| 局部名赋值 `x = v`、复合赋值 `x += 1` | 支持 | 支持 |
| 元组/列表解包 `(a, b) = v` | 支持 | 支持 |
| 张量下标写入 `out[i] = v` | 支持（切片除外） | 支持（切片除外） |
| 属性赋值 `obj.attr = v` | 不支持 | 不支持 |
| `del` | 不支持 | 不支持 |
| 调用已定义的裸辅助函数或闭包 | 支持，见[辅助函数调用约束](#dynamic-helper-constraints) | 支持，见[辅助函数调用约束](#dynamic-helper-constraints) |

状态变更统一通过局部名重新绑定实现，不依赖对象属性或容器元素变更；张量下标写入 `out[i] = v` 是例外（支持，切片赋值 `out[a:b] = v` 除外）。

<a id="dynamic-helper-constraints"></a>

动态 `if`、`while` 和 `for` 均校验赋值目标，并拒绝属性赋值与 `del`。在动态区域调用的裸辅助函数不能声明 `global` 或 `nonlocal`；辅助函数自身包含运行时控制流时，使用 `@tla.jit`。

### 提前退出与 else

动态区域内 `return`/`break`/`continue`/`raise` 均不支持；动态 `for`/`while` 不支持 `else` 子句。NPU循环没有跳出指令与调用栈，提前退出改用条件跳过，或用标志变量记录结果、循环结束后读取。

### 变量作用域与携带状态

- 区域外使用的变量须在进入区域前初始化。
- 循环变量在循环结束后不可使用。
- 在分支或循环之间传递的变量（携带变量），各路径赋值的结构与类型须一致；支持的容器为 tuple/list/dict/dataclass 等。

### 编译期分支

条件为字面量 `True`/`False` 或 `tla.const_expr(...)` 时，`if` 在编译期选择分支，不生成NPU分支；两侧分支体仍会被检查。配合 `tla.Constexpr[T]` 参数用于编译期分发。

### with 区域

NPU 中存在cube核与vector核，在Python中被抽象为两个可使用`with`进入的区域。

- **Cube 区域**：用 `with tla.cube(...)` 进入，承载cube核上的运算。
- **Vector 区域**：用 `with tla.vector(...)` 进入，承载vector核上的运算。
  - **Vector SIMD VF 子区域**： 用 `tla.vec.func(mode="simd")` 进入，承载[Reg Vector 计算](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/API/ascendcopapi/docs/api/SIMD-API/%E5%9F%BA%E7%A1%80API/Reg%E7%9F%A2%E9%87%8F%E8%AE%A1%E7%AE%97/%E6%A6%82%E8%BF%B0.md)子函数。

约束：

- 一个 `with` 仅允许一个上下文管理器；多个上下文管理器时不报错，但区域不会生成。
- 区域内定义的临时值不可在区域外使用。
- 区域内对外层变量的重新绑定由前端自动处理（生成 `nonlocal`），无需手写。

## 常用内容速查

### 表达式运算符支持

| 运算符 | 支持情况 |
| --- | --- |
| `+` `-` `*` `/` `//` `%`、一元负号 `-x` | 支持 |
| 位运算 `& \| ^ ~ << >>` | 支持 |
| 比较 `== != < <= > >=` | 支持 |
| `is`/`is not`/`in`/`not in` | 部分支持（仅适用于 host 值） |
| `and or not`（短路）、条件表达式 `x if c else y` | 支持 |
| `**`（幂） | Python 常量按 Python 语义求值。设备侧幂运算要求同 dtype 的浮点标量，运行时整数幂运算不支持。 |
| 下标读取 `meta[i]` | 张量和元组支持运行时下标。Python 列表要求下标在编译期确定。 |

### 内置关键字支持

下文按功能列出 Python 的 36 个内置关键字。两个支持列沿用[值、分支与循环的动态与静态](#值分支与循环的动态与静态)中的定义。

- **静态支持**＝按 Python（host）语义在编译期求值，不生成NPU指令；
- **动态支持**＝在 NPU 上对运行时变量执行；
- “部分支持”表示存在例外。“不支持”表示该用法会报错或没有 NPU 语义。具体限制列在“说明”列。“—”表示该关键字没有对应的静态或动态用法。

#### 字面量

| 关键字 | 静态支持 | 动态支持 | 说明 |
| --- | --- | --- | --- |
| `True`/`False` | 支持 | — | Python 布尔常量。作为 `if` 条件时属于[编译期分支](#编译期分支)，不生成 NPU 分支指令 |
| `None` | 部分支持 | 不支持 | 没有对应的NPU类型，不能作为标量参与计算。仅在编译期有占位语义：张量 `data_ptr=None` 视为未绑定（归一为 `0`）、索引中的动态维度标记、作为内核实参时跳过类型推断 |

#### 逻辑运算

| 关键字 | 静态支持 | 动态支持 | 说明 |
| --- | --- | --- | --- |
| `and`/`or` | 支持 | 支持 | 与 Python 一致支持短路求值：`a and b` 等价于 `b if a else a`，`a or b` 等价于 `a if a else b`。操作数为动态值时惰性计算，只执行实际需要的一侧；结果类型是操作数的类型，不一定是布尔 |
| `not` | 支持 | 支持 | 逻辑取反，结果恒为布尔（`Bool`） |

#### 比较与成员

| 关键字 | 静态支持 | 动态支持 | 说明 |
| --- | --- | --- | --- |
| `is`/`is not` | 支持 | 不支持 | 仅适用于 host 值，按 Python 身份比较（`left is right`）求值；运行时变量上没有"身份"概念，不生成NPU指令 |
| `in`/`not in` | 支持 | 不支持 | 仅适用于 host 值，按 Python 成员测试求值；运行时变量上的成员判断需改用其他方式。`for x in ...` 的迭代语义见[循环](#循环) |

#### 分支

| 关键字 | 静态支持 | 动态支持 | 说明 |
| --- | --- | --- | --- |
| `if`/`elif`/`else` | 支持 | 支持 | 条件编译期已知（字面量、`tla.Constexpr[T]` 参数、`tla.const_expr(...)`）时编译期直接选择一侧，不生成NPU分支（两侧分支体仍会被检查）；条件依赖运行时变量时编译为NPU分支。动态分支内赋值的约束见[动态 if 与 while](#动态-if-与-while) |
| `match`/`case`（软关键字） | 不支持 | 不支持 | 模式匹配不在支持范围内（动态区域内会报错） |

#### 循环

| 关键字 | 静态支持 | 动态支持 | 说明 |
| --- | --- | --- | --- |
| `for` | 支持 | 支持 | `tla.range_constexpr` 在编译期展开。内建 `range` 与 `tla.range` 生成 NPU 循环。循环目标须为简单局部变量名，循环变量只在循环内有效 |
| `while` | 支持 | 支持 | 条件编译期已知时按 host 循环执行（不生成NPU指令）；条件依赖运行时变量时编译为NPU循环。动态 while 同样受携带状态、不能提前退出等约束 |
| `break`/`continue` | 支持 | 不支持 | 只在编译期展开的 host 循环内有效（作用于展开过程）；动态循环没有跳出指令，会报错，提前退出请改用条件跳过或标志变量（见[提前退出与 else](#提前退出与-else)） |
| `else`（`for`/`while` 的 else） | 支持 | 不支持 | `if` 的 `else` 见[分支](#分支)。`for`/`while` 的 `else` 仅静态循环可用（按 host 语义），动态循环报 for-else/while-else 错误 |

#### 函数与作用域

| 关键字 | 静态支持 | 动态支持 | 说明 |
| --- | --- | --- | --- |
| `def` | 支持 | 调用已定义函数 | 可调用已经定义的裸辅助函数或带 `@tla.jit` 的辅助函数。含运行时控制流的辅助函数使用 `@tla.jit` 装饰 |
| `lambda` | 支持 | 不支持 | 仅按普通 Python 求值，不生成NPU指令；动态条件内不允许使用 |
| `return` | 支持 | 不支持 | kernel 函数体的正常返回可用；动态区域内不允许提前返回（无调用栈、无跳出指令），需用条件跳过改写 |
| `yield`/`yield from` | 不支持 | 不支持 | 生成器语义不在支持范围内 |
| `async`/`await` | 不支持 | 不支持 | 异步语义不在支持范围内 |
| `global`/`nonlocal` | 不支持 | 不支持 | 手写没有NPU语义；`with` 区域对外层变量的重绑定由前端自动生成 `nonlocal`，无需手写（见[with 区域](#with-区域)） |

#### 区域与上下文

| 关键字 | 静态支持 | 动态支持 | 说明 |
| --- | --- | --- | --- |
| `with` | 支持 | — | 用于进入NPU区域：`tla.cube`（cube 核）、`tla.vector`/`tla.vec.func`（vector 核）。区域结构编译期确定，一个 `with` 仅一个上下文管理器；区域内的临时值不可在区域外使用 |
| `as` | 支持 | 不支持 | 随 `with ... as x`（目标须为局部变量名）或 `import ... as` 使用；`except ... as` 因 `except` 不支持而不可用 |

#### 模块与类

| 关键字 | 静态支持 | 动态支持 | 说明 |
| --- | --- | --- | --- |
| `import`/`from` | 支持 | 不支持 | 模块级 `import` 可用，编译期（宿主进程内）加载，不在NPU侧执行；`from x import y` 同理 |
| `class` | 部分支持 | 不支持 | kernel 内嵌套类定义不支持；模块级 dataclass 可作为动态区域的携带状态容器（见[变量作用域与携带状态](#变量作用域与携带状态)） |

#### 异常与断言

| 关键字 | 静态支持 | 动态支持 | 说明 |
| --- | --- | --- | --- |
| `try`/`except`/`finally` | 部分支持 | 不支持 | 动态区域内报错；区域外按 host 语义编译期执行，结果不可依赖，不建议用异常做流程控制 |
| `raise` | 部分支持 | 不支持 | 区域外按 host 语义执行（命中即编译期抛错）；动态区域内与 `return`/`break`/`continue` 一并禁止 |
| `assert` | 部分支持 | 不支持 | 编译期按 host 求值，失败直接导致编译报错；作用于运行时变量时没有NPU语义 |

#### 变量与内存

| 关键字 | 静态支持 | 动态支持 | 说明 |
| --- | --- | --- | --- |
| `pass` | 支持 | 支持 | 空操作，不产生任何指令，可用于占位 |
| `del` | 部分支持 | 不支持 | 动态 if/while/for 体内报 "does not support deletion"；区域外按 host 语义执行（删除编译期局部变量） |

### 内置函数支持

| 内置函数 | 在 kernel 代码中的用法 |
| --- | --- |
| `any(values)` / `all(values)` | 传一个可迭代对象作为位置参数，其中的元素须为 Python `bool` 或 `tla.Bool` 标量。不支持把数值当布尔值，也不支持关键字参数。 |
| `bool(x)` | 传一个 Python `bool` 或 `tla.Bool` 标量作为位置参数。不支持整数或浮点数作为参数。无参的 `bool()` 在编译期求值得到 `False`。 |
| `min()` / `max()` | 比较运行时标量时，传一个或多个标量位置参数，或传长度在编译期已知的非空列表或元组。Python 常量转换后各值的 dtype 须相同。`key` 和 `default` 仅用于编译期 Python 求值。 |
| `abs(x)` | 支持在编译期对 Python 数值求绝对值，也支持设备侧有符号整数和浮点标量。无符号整数标量返回原值。不支持向量参数。 |
| `pow(x, y)` | 在参与编译的函数中不支持，即使参数是常量。设备侧幂运算对同 dtype 的浮点标量使用 `x ** y`。 |
| `range()` | `for i in range(...)` 支持一到三个位置参数，边界即使为常量也在设备侧执行循环。编译期展开使用 `tla.range_constexpr(...)`。 |

当 `and` 或 `or` 的左操作数为运行时值时，右操作数不能直接调用 `any`、`all` 或 `bool`。
右操作数可使用已求得的布尔标量。

例如，`count` 为 `tla.Int64` 时，可写 `min(count, tla.Int64(64))`。
`tla.vec.func` 内的 SIMD 或 SIMT 运算可使用 [`tla.min`](../../api/language/simd/arithmetic.md#tlamin) 和 [`tla.max`](../../api/language/simd/arithmetic.md#tlamax)。

### 运行期标量 `min` / `max`

```python
@tla.kernel
def group_bound_kernel(full_groups: int, my_start: int, groups_per_block: int) -> None:
    # 取两个运行时上界中较小的一个。
    end = min(full_groups, my_start + groups_per_block)
    # 后续计算省略。
```

## 实例

示例改编自 `tla/kernel` 与 `dsl_tutorials`。完整可运行版本见[参考资料](#参考资料)。

### 动态 if：分支内改变量须先初始化

动态 `if` 中，分支外要使用的变量须先初始化、再在分支内重新赋值。

```python
@tla.kernel
def dynamic_if_kernel(limit: int) -> None:
    for i in tla.range(0, limit, 1):
        coord = i                     # 先初始化
        if i == 0:
            coord = i + 1             # 分支内重新赋值
        else:
            coord = i + 2             # 另一分支同样赋值
        tla.make_coord(coord, 0)      # 分支结束后使用
```

错误写法：

```python
    for i in tla.range(0, limit, 1):
        if i == 0:
            coord = i + 1             # 仅在分支内定义
        tla.make_coord(coord, 0)      # SyntaxError: ... must be initialized before the if
```

### 动态 if：分支间传值

各分支给同一组变量赋不同值，分支结束后统一使用。

```python
@tla.kernel
def select_kernel(limit: int) -> None:
    for i in tla.range(0, limit, 1):
        coord = i                     # 先初始化
        offset = i + 1
        if i == 0:
            coord = i + 2             # 各分支给同一组变量赋不同值
            offset = i + 3
        else:
            coord = i + 4
            offset = i + 5
        tla.make_coord(coord, offset) # 分支结束后使用
```

### 动态 for：携带状态跨迭代

动态循环不支持提前退出；循环内重新赋值的变量在迭代间自动传递，各次赋值的类型须一致。

```python
@tla.kernel
def carried_state_kernel(mem_src: tla.Tensor, mem_out: tla.Tensor) -> None:
    with tla.vector():
        src_ptr = tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256)
        out_ptr = tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256)
        src_ub = tla.make_tensor_like(src_ptr, mem_src, tla.arch.RowMajor)
        out_ub = tla.make_tensor_like(out_ptr, mem_out, tla.arch.RowMajor)
        tla.copy(src_ub, mem_src)
        with tla.vec.func(mode="simd"):
            value = src_ub.load()     # 先初始化
            for _ in tla.range(2):    # 动态循环
                value = tla.abs(value)  # 状态跨迭代传递
            out_ub.store(value)
        tla.copy(mem_out, out_ub)
```

错误写法：

```python
    with tla.vec.func(mode="simd"):
        for _ in tla.range(2):
            break                     # SyntaxError: ... does not support return, break, continue, or raise
```

### 动态 for：按分块循环

按 tile 分块循环，每次迭代处理一个分块。

```python
@tla.kernel
def tile_loop_kernel(mem: tla.Tensor, out: tla.Tensor) -> None:
    with tla.vector():
        src_ptr = tla.allocate(256, tla.Float32, tla.AddressSpace.ub, 256)
        dst_ptr = tla.allocate(256, tla.Float32, tla.AddressSpace.ub, 256)
        src_ub = tla.make_tensor_like(src_ptr, mem, tla.arch.RowMajor)
        dst_ub = tla.make_tensor_like(dst_ptr, out, tla.arch.RowMajor)
        tla.copy(src_ub, mem)
        with tla.vec.func(mode="simd"):
            for i in tla.range(0, 4, 1):              # 按分块循环
                src_tile = tla.tile_view(src_ub, tla.make_shape(64), tla.make_coord(i))
                dst_tile = tla.tile_view(dst_ub, tla.make_shape(64), tla.make_coord(i))
                dst_tile.store(tla.abs(src_tile.load()))
        tla.copy(out, dst_ub)
```

### 编译期分支

条件编译期已知时，编译期直接选择一侧，不生成NPU分支。

```python
@tla.kernel
def constexpr_if_kernel(flag: tla.Constexpr[bool]) -> None:
    if tla.const_expr(flag):          # 编译期分支
        tla.make_coord(1, 0)
    else:
        tla.make_coord(2, 0)
```

### with 区域

NPU操作放在 `tla.vector()` 区域内，vector 计算包在 `tla.vec.func(mode="simd")` 中。

```python
@tla.kernel
def vec_region_kernel(mem_a: tla.Tensor, mem_b: tla.Tensor, mem_c: tla.Tensor) -> None:
    with tla.vector():
        a_ptr = tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256)
        b_ptr = tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256)
        c_ptr = tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256)
        a_ub = tla.make_tensor_like(a_ptr, mem_a, tla.arch.RowMajor)
        b_ub = tla.make_tensor_like(b_ptr, mem_b, tla.arch.RowMajor)
        c_ub = tla.make_tensor_like(c_ptr, mem_c, tla.arch.RowMajor)
        tla.copy(a_ub, mem_a)
        tla.copy(b_ub, mem_b)
        with tla.vec.func(mode="simd"):
            c_ub.store(a_ub.load() + b_ub.load())
        tla.copy(mem_c, c_ub)
        tla.pipe_barrier(tla.pipes.ALL)
```

### struct-like args

用`@dataclass`创建的类实例可以作为kernel入参，也可以在kernel内创建。

```python
from __future__ import annotations
from dataclasses import dataclass
import catlass.tla as tla

@dataclass(frozen=True, kw_only=True)
class TilingData:
    TILE_M: tla.Constexpr[int]    # 编译期常量，不进 ABI,生成的IR不占用入参
    tiling_gm_out: tla.Tensor     # 支持tla.Tensor入参
    tiling_int16: tla.Int16       # Int16 标量
    tiling_float: tla.Float32     # Float32 标量
    tiling_int: int               # Python int, 编译期为int，运行期为tla.Int32

@dataclass(frozen=True)
class Info:
    tile_m: int
    tile_n: int

def print_tiling(tiling: TilingData):
    tla.print("tiling_int={}", tiling.tiling_int)

@tla.kernel
def struct_arg_kernel(tiling: TilingData, out: tla.Tensor) -> None:
    out[0] = tiling.tiling_int16
    ptr = tla.allocate(tiling.TILE_M, tla.Int32, tla.AddressSpace.ub, 256)
    print_tiling(tiling)    # 在kernel内作为其他函数的参数使用，跟普通变量一致
    info = Info(tile_m=tiling.tiling_int, tile_n=tiling.tiling_int)  # 在kernel侧实例化


tiling = TilingData(
    TILE_M=128, tiling_gm_out=out,
    tiling_int16=tla.Int16(128), tiling_float=tla.Float32(1.0), tiling_int=128,
)
artifact = tla.compile(struct_arg_kernel, tiling, out)
artifact(tiling, out)
```

当字段为受支持的运行时值时，dataclass 实例可承载设备侧状态。重新绑定整个实例，并在各分支及迭代中保持类型和字段结构一致。

**实例使用范围**:

- 在host侧创建实例，作为kernel入参，字段类型支持标量和tensor
- 在kernel侧创建实例

**dataclass 允许自定义的选项**：仅 `frozen/kw_only`，其他参数不支持修改为非默认值。`frozen=True`实例化后不支持修改字段值，`kw_only=True`时实例化时必须显式指定key，例如`tiling=TilingData(TILE_M=128, tiling_int16=tla.Int16(128), **other_fields)`，不支持`tiling=TilingData(128, 128, ...)`

**`tla.Constexpr[...]` 字段**：

- 视作编译期常量：kernel内只读，可用于`tla.allocate`、`tla.range_constexpr`等。
- 不进入 kernel ABI / IR：`tla.func` 无对应块参数。

**入参支持的类型**：

- `tla.*` 标量：`tla.Bool`、`tla.Int8/16/32/64`、`tla.UInt8/16/32/64`、`tla.Float16/32`、`tla.BFloat16`。
- 纯 Python 标量：`bool`→`i1`、`int`→`i32`、`float`→`f32`。
- `tla.Tensor`。

**注意**：字段实际类型由**字段值**决定（与 Python 动态语义一致），构造 dataclass 时不会强制转换成注解类型。

### 错误信息速查

| 错误信息（关键词） | 原因 | 处理 |
| --- | --- | --- |
| `does not support return, break, continue, or raise` | 动态区域内提前退出 | 条件跳过，或用标志变量记录结果 |
| `does not support for-else`/`while-else` | 动态循环带 else | 移除 else，逻辑移入循环体 |
| `requires a simple local name target` | for 目标为 `pair[0]` 等 | 使用单个局部变量名 |
| `induction variables cannot be used after the loop` | 循环结束后使用循环变量 | 循环内将所需值存入预先初始化的变量 |
| `must be initialized before the if/loop` | 变量仅在分支或循环内定义，区域外使用 | 在区域前初始化 |
| `only supports assignments to local names, tuples/lists of local names` | 动态区域内给属性赋值，例如 `obj.attr = v` | 重绑局部名，或使用受支持的张量、指针下标写入 |
| `cannot declare global or nonlocal bindings` | 动态区域内调用声明了 `global` 或 `nonlocal` 的裸辅助函数 | 显式传递参数和返回需要更新的值 |
| `structure`/`expected i32` | 各分支或迭代间变量结构或类型不一致 | 各路径保持结构与类型一致 |
| `'**' is only supported for float types` | 整型幂运算 | 使用乘法 |

## 参考资料

- 控制流使用示例：[`scalar_index_control_flow.py`](../../../../../../examples/python/tla_dsl/dsl_tutorials/tensor_index/scalar_index_control_flow.py)、[`basic_vadd.py`](../../../../../../examples/python/tla_dsl/tla/kernel/vec/basic_vadd/basic_vadd.py)、[`register_control_flow.py`](../../../../../../examples/python/tla_dsl/dsl_tutorials/vector_simd_ops/register_control_flow.py)
- 控制流 AST 实现：[`ast_preprocessor.py`](../../../../catlass/base_dsl/ast_preprocessor.py)、[`tla_ast_decorators.py`](../../../../catlass/tla_ast_decorators.py)
- 控制流测试用例参考：[`test_frontend_branching.py`](../../../../tests/test_frontend_branching.py)、[`test_frontend_for_range.py`](../../../../tests/test_frontend_for_range.py)、[`test_frontend_while.py`](../../../../tests/test_frontend_while.py)、[`test_frontend_with.py`](../../../../tests/test_frontend_with.py)
