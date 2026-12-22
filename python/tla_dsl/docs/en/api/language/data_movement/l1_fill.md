---
nav_order: 71
---

# L1 constant fill (tla.Tensor.fill)

[Language Reference](../index.md) | [API Quick Reference](../../quick_reference.md)

[Data Movement](index.md)

API: `tla.Tensor.fill`

**Source:** [`catlass.tla.tensor._Tensor.fill`](../../../../../catlass/tla/tensor.py)

## Prototype

```python
tla.Tensor.fill(value: int | float) -> None
```

The index is in [Data Movement](index.md). This page covers only **L1 constant fill**.

## Description

Fill the logical range of the current L1 tile with one compile-time numeric value.

## Parameters

- `value` (`int | float`, required): There are no `params` and no `scale`. It is a trace-time scalar, encoded as the destination type. An integer destination requires an `int` inside the value range. An f16, bf16, or f32 destination accepts an `int` or a `float`, and a finite value that overflows on conversion is an error. FP4 and FP8 require a finite value that the destination format can represent exactly. A value outside the finite range, or a value that cannot be represented exactly, is a compile error, and no rounding is applied. E8M0 requires a positive power of two that can be represented exactly, in the range ``[2**-127, 2**127]``. Zero, a negative value, and a non-power of two are errors.

## Constraints

- Call it inside a kernel function body decorated with `@tla.kernel`, nested inside `tla.cube()`.
- The destination must be an L1 tensor. An operand type uses ``zN`` or ``nZ``. An E8M0 scale uses ``zZMxScale`` or ``nNMxScale``.
- The filled range is ``[coord, coord + origin_shape)``. Both ends of an operand C0 axis are aligned up to 32-byte units. An MX scale aligns the M or N axis to 16 and the scale-group axis to 2. Each ``16*2`` fractal occupies 32 bytes. An incomplete unit at the start is left unchanged. The last unit may contain physical padding outside the logical range, and the allocated capacity must cover that padding. An empty region performs no write.
- Supported element types: ``i16/u16/f16/bf16/i32/u32/f32``, packed fp4 and fp8 operands (``f4e2m1`` / ``f4e1m2`` / ``f8e4m3fn`` / ``f8e5m2``), and ``f8e8m0``. An 8-bit integer destination is not supported.

## Example

The 16 by 16 `zN` tile is Float16 and is filled with a `float`. The `nZ` tile of the same shape is Int32 and is filled with an `int`. fp8 and fp4 are filled with `1.0`, which those formats represent exactly. The fp8 C0 is 32, so the allocation is 16 by 32 elements. The fp4 C0 is 64, so the allocation is 16 by 64 elements. The logical shape stays 16 by 16.

```python
with tla.cube():
    # Float16 zN, fill 1.0
    zn = tla.make_tensor(
        tla.allocate(16 * 16, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 16), tla.Float16, tla.arch.zN),
    )
    zn.fill(1.0)

    # Int32 nZ, fill 0
    nz = tla.make_tensor(
        tla.allocate(16 * 16, tla.Int32, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 16), tla.Int32, tla.arch.nZ),
    )
    nz.fill(0)

    # Float8E4M3FN zN, fill 1.0
    fp8 = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float8E4M3FN, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 16), tla.Float8E4M3FN, tla.arch.zN),
    )
    fp8.fill(1.0)

    # Float4E2M1 zN, fill 1.0
    fp4 = tla.make_tensor(
        tla.allocate(16 * 64, tla.Float4E2M1, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 16), tla.Float4E2M1, tla.arch.zN),
    )
    fp4.fill(1.0)
```

The A-side `f8e8m0` tile is `(16, 2)` `zZMxScale`. The B-side tile is `(2, 16)` `nNMxScale`. `2.0` is a positive power of two inside the allowed range.

```python
with tla.cube():
    # Float8E8M0 zZMxScale, fill 2.0
    sa = tla.make_tensor(
        tla.allocate(16 * 2, tla.Float8E8M0, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 2), tla.Float8E8M0, tla.arch.zZMxScale),
    )
    sa.fill(2.0)

    # Float8E8M0 nNMxScale, fill 2.0
    sb = tla.make_tensor(
        tla.allocate(2 * 16, tla.Float8E8M0, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((2, 16), tla.Float8E8M0, tla.arch.nNMxScale),
    )
    sb.fill(2.0)
```

---

[Data Movement](index.md)
