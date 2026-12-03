---
nav_order: 20
---

# 控制流

TLA kernel 可以用 Python 代码在编译期计算静态配置。

## 编译期 Python 代码

kernel 和 `@tla.jit` 辅助函数可以使用编译期已知的 Python 函数、lambda、嵌套函数、闭包、类构造器、属性和绑定方法。普通 Python 辅助函数在编译期于 Host 执行，可以调用受支持的 TLA API。

```python
class TileConfig:
    def __init__(self, width: int):
        self.width = width

    @property
    def half_width(self) -> int:
        return self.width // 2


@tla.kernel
def kernel(limit: int) -> None:
    config = TileConfig(64)
    offset = (lambda value: value + 1)(config.half_width)
    tla.make_coord(offset, limit)
```

## 运行时控制流与提升

`if` 或 `while` 的条件依赖设备侧运行时值时，会形成运行时控制流。编译期 Python 条件按 Python 语义求值。`range(...)` 和 `tla.range(...)` 计数循环在设备侧执行，即使边界为常量。在运行时区域内给已有的 Python 标量绑定赋值时，使用 `tla.as_numeric(...)` 显式提升右侧值。

```python
@tla.kernel
def kernel(limit: int) -> None:
    index = tla.as_numeric(0)
    if limit > 0:
        index = index + 1
    tla.make_coord(index, 0)
```

用对字面量 list/tuple 元素的推导式组合固定运行时集合，并将每个携带值用 `tla.as_numeric` 包裹：

```python
state = [tla.as_numeric(value) for value in (0, 1)]
```

容器字面量、部分提升的集合与动态集合迭代对象不是运行时提升形式。

在运行时控制流内被更新之后，再读取编译期绑定是不受支持的。请保留提升后的值，或在运行时区域内计算后续使用。

## 对象边界

当 dataclass 字段是受支持的运行时值时，可以在运行时控制流中构造、携带和重新绑定 dataclass 值。其他用户定义对象仅在编译期使用，不能作为 kernel 的运行时参数、传给 `tla.as_numeric(...)` 或在运行时控制流中修改。设备可见的修改请使用 tensor 存储，且只提升受支持的标量值或用受支持的推导式组装的固定集合。

## `@tla.jit`

辅助函数中的分支或循环依赖运行时值时，使用 `@tla.jit` 装饰该函数。kernel 和其他 JIT 辅助函数都可以调用它。JIT 辅助函数不能直接调用 `@tla.kernel` 函数。从 Host 编译和启动 kernel 的用法见[编译与启动](compile_and_launch.md)。
