---
nav_order: 37
---

# L0C to L1 data movement (tla.copy)

[Language Reference](../index.md) | [API Quick Reference](../../quick_reference.md)

[Data Movement](index.md)

API: `tla.copy`

## Prototype

```python
tla.copy(dst: Tensor, src: Tensor, params: CopyParams | None = None, *, scale: Tensor | None = None, cache_policy: CachePolicy | None = None) -> None
```

Shared description and constraints are in [tla.copy](index.md#tla-copy). This page covers only **L0C to L1**.

## Description

Write the accumulator in L0C to L1 through Fixpipe. The only destination layout is `zN`. `NO_QUANT` also includes a pure type conversion, for example `f32` to `f16`. A quantized copy is also only `zN`.

```text
accumulator -> optional quant -> optional ReLU -> write out
```

## Parameters

- `dst` (`Tensor`, required): L1 tile, layout `zN`.
- `src` (`Tensor`, required): L0C tile.
- `params` (positional, omitted by default): Omit it, or pass `tla.params.CopyL0C2DstParams`. When omitted, each field takes the default in the table below. Fields are in the table "tla.params.CopyL0C2DstParams".
- `scale` (keyword only): Omit it.
- `cache_policy` (keyword only): Omit it. The destination is not GM.

### Fields

Table: `tla.params.CopyL0C2DstParams`

| Field | Type | Default | Description |
|---|---|---|---|
| `unit_flag` | `int` | `0` | Compile-time flag. Only `{0, 0b11}` is allowed. Values are in the table "unit_flag" below. `unit_flag` of `tla.mmad` / `tla.mmad_mx` also allows `0b10`. |
| `relu_enable` | `bool` | `False` | Apply ReLU after quantization. Only when that row of the support table on this page has `relu=True`. |
| `quant_mode` | `tla.params.QuantMode` | `NO_QUANT` | Values are in the table "quant_mode" below. |
| `quant_scale` | `float \| tla.Float32 \| None` | `None` | Required only when `quant_mode` is `PER_TENSOR`. A Python `float` or a runtime `tla.Float32`. |
| `quant_offset` | `int \| tla.Int32 \| None` | `None` | Meaningful only when `quant_mode` is `PER_TENSOR`. Signed 9-bit, range `[-256, 255]`. A static `int` is checked by the frontend. A runtime value outside the range is truncated to 9 bits in the Fixpipe encoding. After it is set, the destination element type must be `i8`. |
| `quant_tensor` | `Tensor \| None` | `None` | Required only when `quant_mode` is `PER_CHANNEL`. Dequantization-parameter tile. |
| `l0c2ub_mode` | `tla.params.L0C2UBMode` | `NO_SPLIT_VEC_0` | This route accepts only the default `NO_SPLIT_VEC_0`: no split, vector slot 0. |
| `atomic_mode` | `tla.params.AtomicMode` | `NONE` | This route accepts only the default `NONE`: no atomic operation. |

Table: unit_flag

| Value | Meaning |
|---|---|
| `0` | Do not enable unit flag. This copy does not join the unit-flag handshake between Fixpipe and `tla.mmad` or `tla.mmad_mx`. The caller orders L0C reads and writes with pipe synchronization. |
| `0b11` | Enable unit flag. After Fixpipe finishes reading L0C, it turns the unit flag off, so a later `tla.mmad` or `tla.mmad_mx` can write that L0C again. Enable this copy together with the `tla.mmad` or `tla.mmad_mx` that writes this L0C: when accumulation runs along K, the earlier calls use `0b10`, and the last call and this copy use `0b11`. |

Table: quant_mode

| Value | Meaning |
|---|---|
| `NO_QUANT` | Do not quantize on the path. A pure type conversion allowed by the support table on this page is still allowed. |
| `PER_TENSOR` | The whole tile shares one `quant_scale`, with optional `quant_offset`. |
| `PER_CHANNEL` | One parameter per output channel, placed in `quant_tensor`. |

## Constraints

- The only destination is `zN`. A quantized copy is also only `zN`.
- The path is (l0c acc) -> quant (optional) -> relu (optional) -> write out to L1. `relu_enable=True` only when that row of the support table on this page has `relu=True`.
- `NO_QUANT` includes a pure data-type conversion, such as `f32` to `f16` or `f32` to `bf16`.
- `l0c2ub_mode` accepts only the default `NO_SPLIT_VEC_0`. The `split_mode` column of the support table on this page is `-`.
- `atomic_mode` accepts only the default `NONE`.
- The PER_CHANNEL dequantization parameter (`tla.params.CopyL0C2DstParams.quant_tensor`) is a rank-1 `VectorLayout` tile in the `L1` address space, with element type `u64` and unit stride. Each element carries the dequantization parameter shared by every element of one output channel, so the length must match the destination tile's channel count exactly (`originShape[1]` after `tile_view` crops it). When both lengths are static, a mismatch is a compile error.
- This page can be used under `@tla.kernel(core_ratio=tla.arch.C1V1)`.

## Support table

| `dst` | `dst_layout` | `split_mode` | `quant_mode` | `relu` | `src_dtype`:`dst_dtype` |
|-----|------------|------------|------------|------|-----------------------|
|`l1`|`zN`|`-`|`NO_QUANT`|`False`|`f32`: `f32`,`f16`,`bf16`<br>`i32`: `i32`|
|`l1`|`zN`|`-`|`NO_QUANT`|`True`|`f32`: `f32`,`f16`,`bf16`<br>`i32`: `i32`|
|`l1`|`zN`|`-`|`PER_TENSOR`|`False`|`f32`: `f16`,`bf16`,`i8`<br>`i32`: `f16`,`bf16`,`i8`|
|`l1`|`zN`|`-`|`PER_TENSOR`|`True`|`f32`: `f16`,`bf16`,`i8`<br>`i32`: `f16`,`bf16`,`i8`|
|`l1`|`zN`|`-`|`PER_CHANNEL`|`False`|`f32`: `f16`,`bf16`,`i8`<br>`i32`: `f16`,`bf16`,`i8`|
|`l1`|`zN`|`-`|`PER_CHANNEL`|`True`|`f32`: `f16`,`bf16`,`i8`<br>`i32`: `f16`,`bf16`,`i8`|

## Example

The only destination is `zN`. A 16 by 32 Float32 accumulator can be stored as Float32, Float16, or BFloat16 of that shape. `unit_flag` is `0b11`. `relu_enable=True` applies ReLU after quantization.

```python
with tla.cube():
    l0_c = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float32, tla.AddressSpace.l0c, 1024),
        tla.make_layout_with_tag((16, 32), tla.Float32, tla.arch.L0Clayout),
    )
    l1_f32 = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float32, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Float32, tla.arch.zN),
    )
    l1_f16 = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    l1_bf16 = tla.make_tensor(
        tla.allocate(16 * 32, tla.BFloat16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.BFloat16, tla.arch.zN),
    )

    # Float32, L0C to zN
    tla.copy(l1_f32, l0_c)
    # Float32 stored as Float16
    tla.copy(l1_f16, l0_c)
    # Float32 stored as BFloat16
    tla.copy(l1_bf16, l0_c)
    # unit_flag = 0
    tla.copy(l1_f32, l0_c, tla.params.CopyL0C2DstParams(unit_flag=0))
    # unit_flag = 0b11
    tla.copy(l1_f32, l0_c, tla.params.CopyL0C2DstParams(unit_flag=0b11))
    # Apply ReLU
    tla.copy(l1_f32, l0_c, tla.params.CopyL0C2DstParams(relu_enable=True))
```

`PER_TENSOR` into a Float16 `zN` tile passes only `quant_scale`. `quant_offset` is paired with an Int8 destination. The shape stays 16 by 32, which covers the i8 C0.

```python
with tla.cube():
    l0_c = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float32, tla.AddressSpace.l0c, 1024),
        tla.make_layout_with_tag((16, 32), tla.Float32, tla.arch.L0Clayout),
    )
    l1_f16 = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    l1_i8 = tla.make_tensor(
        tla.allocate(16 * 32, tla.Int8, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Int8, tla.arch.zN),
    )

    # PER_TENSOR, then ReLU
    tla.copy(
        l1_f16,
        l0_c,
        tla.params.CopyL0C2DstParams(
            quant_mode=tla.params.QuantMode.PER_TENSOR,
            quant_scale=0.5,
            relu_enable=True,
        ),
    )

    # PER_TENSOR into Int8, with quant_offset
    tla.copy(
        l1_i8,
        l0_c,
        tla.params.CopyL0C2DstParams(
            quant_mode=tla.params.QuantMode.PER_TENSOR,
            quant_scale=0.5,
            quant_offset=0,
        ),
    )
```

`quant_tensor` is 32 `UInt64` values on L1, equal to the destination N. The destination tile is still 16 by 32 `zN`.

```python
with tla.cube():
    # PER_CHANNEL, scale vector length equals N
    l0_c = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float32, tla.AddressSpace.l0c, 1024),
        tla.make_layout_with_tag((16, 32), tla.Float32, tla.arch.L0Clayout),
    )
    l1_f16 = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    quant = tla.make_tensor(
        tla.allocate(32, tla.UInt64, tla.AddressSpace.l1, 32),
        tla.make_layout(
            tla.make_shape(32),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    tla.copy(
        l1_f16,
        l0_c,
        tla.params.CopyL0C2DstParams(
            quant_mode=tla.params.QuantMode.PER_CHANNEL,
            quant_tensor=quant,
            relu_enable=True,
        ),
    )
```

---

[Data Movement](index.md)
