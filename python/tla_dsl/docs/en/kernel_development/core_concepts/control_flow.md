---
nav_order: 20
---

# Control Flow

A TLA kernel can use Python code to compute static configuration at compile time.

## Compile-time Python code

Kernels and `@tla.jit` helpers can use Python functions, lambdas, nested functions, closures, class constructors, properties, and bound methods known at compile time. Ordinary Python helpers run on the Host during compilation and can call supported TLA APIs.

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

## Runtime control flow and promotion

An `if` or `while` condition that depends on a device-time value creates runtime control flow. Compile-time Python conditions are evaluated as Python. A counted loop using `range(...)` or `tla.range(...)` runs on the device even with constant bounds. To assign to an existing Python scalar binding inside a runtime region, explicitly promote the assigned value with `tla.as_numeric(...)`.

```python
@tla.kernel
def kernel(limit: int) -> None:
    index = tla.as_numeric(0)
    if limit > 0:
        index = index + 1
    tla.make_coord(index, 0)
```

Compose a fixed runtime collection with a comprehension over a literal list/tuple of elements, wrapping every carried value with `tla.as_numeric`:

```python
state = [tla.as_numeric(value) for value in (0, 1)]
```

Container literals, partially promoted collections, and dynamic collection iterables are not runtime promotion forms.

Reading a compile-time binding after it has been updated inside runtime control flow is unsupported. Keep the promoted value or compute the later use inside the runtime region.

## Object boundary

Dataclass values may be constructed, carried, and rebound in runtime control flow when their fields are supported runtime values. Other user-defined objects are for compile-time use. They cannot be passed as runtime kernel arguments or to `tla.as_numeric(...)`, or be mutated in runtime control flow. Use tensor stores for device-visible mutation and promote only supported scalar values or fixed collections assembled with the supported comprehensions.

## `@tla.jit`

Decorate a helper with `@tla.jit` when its branches or loops depend on runtime values. Kernels and other JIT helpers can call it. A JIT helper cannot directly call an `@tla.kernel` function. To compile and launch a kernel from the Host, see [Compile and Launch](compile_and_launch.md).
