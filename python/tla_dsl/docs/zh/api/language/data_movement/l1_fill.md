---
nav_order: 71
---

# L1常数填充（tla.Tensor.fill）

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

[数据搬运](index.md)

API：`tla.Tensor.fill`

**源码：** [`catlass.tla.tensor._Tensor.fill`](../../../../../catlass/tla/tensor.py)

## 函数原型

```python
tla.Tensor.fill(value: int | float) -> None
```

公共索引见 [数据搬运](index.md)。本页只写 **L1 常数填充** 相关说明。

## 功能说明

用一个编译期数值填满当前 L1 tile 的逻辑范围。

## 参数

- `value`（`int | float`，必填）：没有 `params` 和 `scale`。trace 期标量，按目标类型编码。整数目标要求取值范围内的
  `int`；f16/bf16/f32 目标接受 `int` 或 `float`，有限值转换时溢出会报错。
  FP4/FP8 要求目标格式能精确表示的有限值；超出有限值范围或无法精确表示时编译报错，不进行舍入。
  E8M0 要求能精确表示的正二次幂，范围为 ``[2**-127, 2**127]``；
  零、负数和非二次幂会报错。

## 约束

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用，并嵌套在 `tla.cube()` 内。
- 目的地须为 L1 tensor。操作数类型使用 ``zN`` 或 ``nZ``；
  E8M0 scale 使用 ``zZMxScale`` 或 ``nNMxScale``。
- 填充范围为 ``[coord, coord + origin_shape)``。操作数 C0 轴两端按 32 字节单元
  向上对齐。MX scale 的 M/N 轴按 16 对齐，scale-group 轴按 2 对齐；
  每个 ``16*2`` 分形占用 32 字节。起点处不完整的单元保持不动；
  最后一个单元可能包含逻辑范围外的物理 Padding，分配容量必须覆盖该 Padding。
  空区域不执行写入。
- 支持的元素类型：``i16/u16/f16/bf16/i32/u32/f32``、打包的 fp4/fp8 操作数
  （``f4e2m1``/``f4e1m2``/``f8e4m3fn``/``f8e5m2``）以及 ``f8e8m0``。
  不支持 8 位整数目的地。

## 调用示例

16×16 的 `zN` 用 Float16，填 `float`。同形状的 `nZ` 用 Int32，填 `int`。fp8 与 fp4 填该格式能精确表示的 `1.0`。fp8 的 C0 是 32，分配 16×32 个元素；fp4 的 C0 是 64，分配 16×64 个元素。逻辑形状仍是 16×16。

```python
with tla.cube():
    # Float16 的 zN，填 1.0
    zn = tla.make_tensor(
        tla.allocate(16 * 16, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 16), tla.Float16, tla.arch.zN),
    )
    zn.fill(1.0)

    # Int32 的 nZ，填 0
    nz = tla.make_tensor(
        tla.allocate(16 * 16, tla.Int32, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 16), tla.Int32, tla.arch.nZ),
    )
    nz.fill(0)

    # Float8E4M3FN 的 zN，填 1.0
    fp8 = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float8E4M3FN, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 16), tla.Float8E4M3FN, tla.arch.zN),
    )
    fp8.fill(1.0)

    # Float4E2M1 的 zN，填 1.0
    fp4 = tla.make_tensor(
        tla.allocate(16 * 64, tla.Float4E2M1, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 16), tla.Float4E2M1, tla.arch.zN),
    )
    fp4.fill(1.0)
```

`f8e8m0` 的 A 侧是 `(16, 2)` 的 `zZMxScale`，B 侧是 `(2, 16)` 的 `nNMxScale`。`2.0` 是范围内的正二次幂。

```python
with tla.cube():
    # Float8E8M0 的 zZMxScale，填 2.0
    sa = tla.make_tensor(
        tla.allocate(16 * 2, tla.Float8E8M0, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 2), tla.Float8E8M0, tla.arch.zZMxScale),
    )
    sa.fill(2.0)

    # Float8E8M0 的 nNMxScale，填 2.0
    sb = tla.make_tensor(
        tla.allocate(2 * 16, tla.Float8E8M0, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((2, 16), tla.Float8E8M0, tla.arch.nNMxScale),
    )
    sb.fill(2.0)
```

---

[数据搬运](index.md)
