---
nav_order: 35
---

# RegTensor

In SIMD code, `VectorSSA` represents a value held in vector registers. `VectorSSA[dtype]` and `VectorSSA[dtype, 1]` use one register (1 VL), while `VectorSSA[dtype, 2]` uses two registers (2 VL). APIs that support 2 VL can select the register pair with `length=tla.arch.VLx2`. See [Vector Length](../../api/language/system.md#vector-length).

## Complex register layout

The real and imaginary components of `ComplexFloat16` are each a `Float16`, and those of `ComplexFloat32` are each a `Float32`. In the diagram, `Ri` and `Ii` are the real and imaginary components of complex element `i`.

```text
GM / UB    [R0, I0, R1, I1, R2, I2, ...]
1 VL       Reg0 [R0, I0, R1, I1, R2, I2, ...]
2 VL       Reg0 [R0, R1, R2, ...]
           Reg1 [I0, I1, I2, ...]
```

GM, UB, and 1 VL registers interleave the real and imaginary components. A 2 VL aligned load separates the interleaved components, placing real components in the first register and imaginary components in the second. Components at the same position in the two registers belong to the same complex element. A 2 VL `tla.full` produces the same layout directly, and `tla.add` adds the real and imaginary components independently. A 2 VL aligned store interleaves the components again when writing to UB. [Aligned load](../../api/language/data_movement/load_aligned.md) · [Aligned store](../../api/language/data_movement/store_aligned.md) · [`tla.full`](../../api/language/simd/fill.md#tlafull) · [`tla.add`](../../api/language/simd/arithmetic.md#tlaadd)

Each vector register on Ascend 950 holds 256 bytes. The table shows how many logical complex elements fit at full register capacity. One mask lane corresponds to both components of one complex element. [Query the vector register size in bytes](../../api/language/system.md#tlaarchget_vec_len_in_bytes) · [Mask APIs](../../api/language/simd/mask.md)

| Type | Elements in 1 VL | Elements in 2 VL |
|------|-----------------:|-----------------:|
| `ComplexFloat16` | 64 | 128 |
| `ComplexFloat32` | 32 | 64 |
