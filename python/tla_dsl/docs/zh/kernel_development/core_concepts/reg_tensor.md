---
nav_order: 35
---

# RegTensor

在 SIMD 代码中，`VectorSSA` 表示向量寄存器中的值。`VectorSSA[dtype]` 和 `VectorSSA[dtype, 1]` 使用一个寄存器（1 VL），`VectorSSA[dtype, 2]` 使用两个寄存器（2 VL）。支持 2 VL 的接口可通过 `length=tla.arch.VLx2` 选用双寄存器布局。详见[向量长度](../../api/language/system.md#向量长度)。

## 复数寄存器布局

`ComplexFloat16` 的实部和虚部各为一个 `Float16`，`ComplexFloat32` 的实部和虚部各为一个 `Float32`。下图中 `Ri` 和 `Ii` 分别表示第 `i` 个复数元素的实部和虚部。

```text
GM / UB    [R0, I0, R1, I1, R2, I2, ...]
1 VL       Reg0 [R0, I0, R1, I1, R2, I2, ...]
2 VL       Reg0 [R0, R1, R2, ...]
           Reg1 [I0, I1, I2, ...]
```

GM、UB 和 1 VL 寄存器均按实部、虚部交错存放。2 VL 对齐载入将交错分量分开，实部进入第一个寄存器，虚部进入第二个寄存器，因此两个寄存器中同一位置的分量属于同一个复数元素。2 VL 的 `tla.full` 直接生成相同布局，`tla.add` 分别对实部和虚部相加。2 VL 对齐写回会将分量重新交错后写入 UB。[对齐载入](../../api/language/data_movement/load_aligned.md) · [对齐写回](../../api/language/data_movement/store_aligned.md) · [`tla.full`](../../api/language/simd/fill.md#tlafull) · [`tla.add`](../../api/language/simd/arithmetic.md#tlaadd)

Ascend 950 的每个向量寄存器容纳 256 字节。下表列出满宽寄存器可容纳的逻辑复数元素数。掩码的一个 lane 对应一个复数元素的两个分量。[查询向量寄存器字节数](../../api/language/system.md#tlaarchget_vec_len_in_bytes) · [掩码接口](../../api/language/simd/mask.md)

| 类型 | 1 VL 元素数 | 2 VL 元素数 |
|------|-----------:|-----------:|
| `ComplexFloat16` | 64 | 128 |
| `ComplexFloat32` | 32 | 64 |
