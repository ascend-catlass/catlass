---
nav_order: 36
---

# L0C to GM data movement (tla.copy)

[Language Reference](../index.md) | [API Quick Reference](../../quick_reference.md)

[Data Movement](index.md)

API: `tla.copy`

## Prototype

```python
tla.copy(dst: Tensor, src: Tensor, params: CopyParams | None = None, *, scale: Tensor | None = None, cache_policy: CachePolicy | None = None) -> None
```

Shared description and constraints are in [tla.copy](index.md#tla-copy). This page covers only **L0C to GM**.

## Description

Write the accumulator in L0C to GM through Fixpipe. `NO_QUANT` also includes a pure type conversion, for example `f32` to `f16`. This page can set `atomic_mode`.

```text
accumulator -> optional quant scale -> optional ReLU -> optional quant offset -> atomic op with the old GM value -> write out
```

Leave `l0c2ub_mode` at its default. A split along M or N is in [L0C to UB](l0c_to_ub.md).

## Parameters

- `dst` (`Tensor`, required): GM tile.
- `src` (`Tensor`, required): L0C tile.
- `params` (positional, omitted by default): Omit it, or pass `tla.params.CopyL0C2DstParams`. When omitted, each field takes the default in the table below. Fields are in the table "tla.params.CopyL0C2DstParams".
- `scale` (keyword only): Omit it.
- `cache_policy` (keyword only, omitted by default): Optional. It applies to the GM destination. The value is `tla.params.CachePolicy.NORMAL` or `tla.params.CachePolicy.DISABLE`.

### Fields

Table: `tla.params.CopyL0C2DstParams`

| Field | Type | Default | Description |
|---|---|---|---|
| `unit_flag` | `int` | `0` | Compile-time flag. Only `{0, 0b11}` is allowed. Values are in the table "unit_flag" below. `unit_flag` of `tla.mmad` / `tla.mmad_mx` also allows `0b10`. |
| `relu_enable` | `bool` | `False` | Apply ReLU to the scaled value, before `quant_offset` is added. Only when that row of the support table on this page has `relu=True`. |
| `quant_mode` | `tla.params.QuantMode` | `NO_QUANT` | Values are in the table "quant_mode" below. |
| `quant_scale` | `float \| tla.Float32 \| None` | `None` | Required only when `quant_mode` is `PER_TENSOR`. A Python `float` or a runtime `tla.Float32`. |
| `quant_offset` | `int \| tla.Int32 \| None` | `None` | Meaningful only when `quant_mode` is `PER_TENSOR`. Signed 9-bit, range `[-256, 255]`. A static `int` is checked by the frontend. A runtime value outside the range is truncated to 9 bits in the Fixpipe encoding. After it is set, the destination element type must be `i8` or `u8`. |
| `quant_tensor` | `Tensor \| None` | `None` | Required only when `quant_mode` is `PER_CHANNEL`. Dequantization-parameter tile. |
| `l0c2ub_mode` | `tla.params.L0C2UBMode` | `NO_SPLIT_VEC_0` | This route accepts only that default: no split, vector slot 0. |
| `atomic_mode` | `tla.params.AtomicMode` | `NONE` | After conversion and quantization (scale, ReLU, offset), combine atomically with the old GM value. The compiler turns atomics on and off. `tla.arch.set_ctrl` is not required. Values are in the table "atomic_mode" below. |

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

Table: atomic_mode

| Value | Meaning |
|---|---|
| `NONE` | Do not change CTRL, and follow the current atomic state. Atomics are off at kernel entry, so this is an overwrite when atomics were not turned on earlier. If atomics were turned on earlier through `tla.arch.set_ctrl`, `NONE` or omitting `params` still follows that state. Restoring an overwrite requires setting `atomic_format` to `AtomicFormat.DISABLED`. |
| `ADD` | Atomic add with the old GM value. The compiler turns atomics on and off around this copy. |
| `MAX` | Atomic maximum with the old GM value. The on and off behavior matches `ADD`. |
| `MIN` | Atomic minimum with the old GM value. The on and off behavior matches `ADD`. |

GM element types supported for atomic writeback: `i8`, `i16`, `i32`, `f16`, `bf16`, and `f32`. A value moved out of L0C first takes the selected type conversion, quantization, or ReLU, and then takes part in the atomic operation.

## Constraints

- The path is (l0c acc) -> quant scale (optional) -> relu (optional) -> quant offset (optional) -> write out to GM. ReLU acts on the scaled value before the offset, so `relu_enable=True` with a negative `quant_offset` still writes negative values. `relu_enable=True` only when that row of the support table on this page has `relu=True`.
- `NO_QUANT` includes a pure data-type conversion, such as `f32` to `f16` or `f32` to `bf16`.
- When a 1-byte destination (`i8` / `u8` / `f8e4m3fn` / `hif8`) is written to GM, the written axis is not rounded up to 32 elements.
- The PER_CHANNEL dequantization parameter (`tla.params.CopyL0C2DstParams.quant_tensor`) is a rank-1 `VectorLayout` tile in the `L1` address space, with element type `u64` and unit stride. Each element carries the dequantization parameter shared by every element of one output channel, so the length must match the destination tile's channel count exactly (`originShape[1]` after `tile_view` crops it). When both lengths are static, a mismatch is a compile error.
- A GM destination with the `zN` layout keeps whole fractal columns: `f32` output rides the channel split and needs `unit_flag = 0`, and the quant modes stop at `i8` / `u8`. Both copy operands describe compact static `(M, N)` tiles with zero coordinates and matching shapes, so build the destination in the kernel over a GM pointer with `layoutTag=tla.arch.zN`; a `zN` GM kernel argument is dynamic and is refused. `N` is a multiple of 8 for `f32`, 16 for `f16` / `bf16` and 32 for `i8` / `u8`, with `M <= 65535` and `N <= 4095`. Per-channel quant needs `N <= 512`.
- This page can be used under `@tla.kernel(core_ratio=tla.arch.C1V1)`.

## Support table

| `dst` | `dst_layout` | `split_mode` | `quant_mode` | `relu` | `src_dtype`:`dst_dtype` |
|-----|------------|------------|------------|------|-----------------------|
|`gm`|`RowMajor`|`-`|`NO_QUANT`|`False`|`f32`: `f32`,`f16`,`bf16`<br>`i32`: `i32`|
|`gm`|`ColumnMajor`|`-`|`NO_QUANT`|`False`|`f32`: `f32`,`f16`,`bf16`<br>`i32`: `i32`|
|`gm`|`RowMajor`|`-`|`NO_QUANT`|`True`|`f32`: `f32`,`f16`,`bf16`<br>`i32`: `i32`|
|`gm`|`ColumnMajor`|`-`|`NO_QUANT`|`True`|`f32`: `f32`,`f16`,`bf16`<br>`i32`: `i32`|
|`gm`|`RowMajor`|`-`|`PER_TENSOR`|`False`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`gm`|`RowMajor`|`-`|`PER_TENSOR`|`True`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`gm`|`ColumnMajor`|`-`|`PER_TENSOR`|`False`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`gm`|`ColumnMajor`|`-`|`PER_TENSOR`|`True`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`gm`|`RowMajor`|`-`|`PER_CHANNEL`|`False`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`gm`|`RowMajor`|`-`|`PER_CHANNEL`|`True`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`gm`|`ColumnMajor`|`-`|`PER_CHANNEL`|`False`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`gm`|`ColumnMajor`|`-`|`PER_CHANNEL`|`True`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`gm`|`zN`|`-`|`NO_QUANT`|`False`|`f32`: `f32`,`f16`,`bf16`|
|`gm`|`zN`|`-`|`NO_QUANT`|`True`|`f32`: `f32`,`f16`,`bf16`|
|`gm`|`zN`|`-`|`PER_TENSOR`|`False`|`f32`: `i8`,`u8`<br>`i32`: `i8`,`u8`|
|`gm`|`zN`|`-`|`PER_TENSOR`|`True`|`f32`: `i8`,`u8`<br>`i32`: `i8`,`u8`|
|`gm`|`zN`|`-`|`PER_CHANNEL`|`False`|`f32`: `i8`,`u8`<br>`i32`: `i8`,`u8`|
|`gm`|`zN`|`-`|`PER_CHANNEL`|`True`|`f32`: `i8`,`u8`<br>`i32`: `i8`,`u8`|

## Example

The accumulator is 16 by 32 Float32 with `L0Clayout`. The matching row-major GM tile is an overwrite. A Float16 or BFloat16 destination is a pure type conversion. The column-major GM tile has column stride 1 and row stride 16. `unit_flag` is `0` or `0b11`. The L2 hint applies to this GM tile. A name ending in `_addr` is the GM address received by the kernel.

```python
with tla.cube():
    l0_c = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float32, tla.AddressSpace.l0c, 1024),
        tla.make_layout_with_tag((16, 32), tla.Float32, tla.arch.L0Clayout),
    )
    gm_f32 = tla.make_tensor(
        tla.make_ptr(tla.Float32, gm_f32_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(16, 32),
            tla.make_stride(32, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    gm_f16 = tla.make_tensor(
        tla.make_ptr(tla.Float16, gm_f16_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(16, 32),
            tla.make_stride(32, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    gm_bf16 = tla.make_tensor(
        tla.make_ptr(tla.BFloat16, gm_bf16_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(16, 32),
            tla.make_stride(32, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    gm_col = tla.make_tensor(
        tla.make_ptr(tla.Float32, gm_col_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(16, 32),
            tla.make_stride(1, 16),
            layoutTag=tla.arch.ColumnMajor,
        ),
    )

    # Float32, L0C to row-major
    tla.copy(gm_f32, l0_c)
    # Float32 stored as Float16
    tla.copy(gm_f16, l0_c)
    # Float32 stored as BFloat16
    tla.copy(gm_bf16, l0_c)
    # Float32, L0C to column-major
    tla.copy(gm_col, l0_c)
    # unit_flag = 0
    tla.copy(gm_f32, l0_c, tla.params.CopyL0C2DstParams(unit_flag=0))
    # unit_flag = 0b11
    tla.copy(gm_f32, l0_c, tla.params.CopyL0C2DstParams(unit_flag=0b11))
    # Apply ReLU
    tla.copy(gm_f32, l0_c, tla.params.CopyL0C2DstParams(relu_enable=True))
    # Bypass L2
    tla.copy(gm_f32, l0_c, cache_policy=tla.params.CachePolicy.DISABLE)
    # Use L2
    tla.copy(gm_f32, l0_c, cache_policy=tla.params.CachePolicy.NORMAL)
```

`quant_scale` of `PER_TENSOR` is a `float`. With `quant_offset`, the destination is 16 by 32 Int8 with row stride 32.

```python
with tla.cube():
    l0_c = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float32, tla.AddressSpace.l0c, 1024),
        tla.make_layout_with_tag((16, 32), tla.Float32, tla.arch.L0Clayout),
    )
    gm_f32 = tla.make_tensor(
        tla.make_ptr(tla.Float32, gm_f32_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(16, 32),
            tla.make_stride(32, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    gm_i8 = tla.make_tensor(
        tla.make_ptr(tla.Int8, gm_i8_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(16, 32),
            tla.make_stride(32, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )

    # PER_TENSOR with ReLU
    tla.copy(
        gm_f32,
        l0_c,
        tla.params.CopyL0C2DstParams(
            quant_mode=tla.params.QuantMode.PER_TENSOR,
            quant_scale=0.5,
            relu_enable=True,
        ),
    )

    # PER_TENSOR into Int8, with quant_offset
    tla.copy(
        gm_i8,
        l0_c,
        tla.params.CopyL0C2DstParams(
            quant_mode=tla.params.QuantMode.PER_TENSOR,
            quant_scale=0.5,
            quant_offset=0,
        ),
    )
```

`quant_tensor` is a `VectorLayout` of 32 `UInt64` values on L1. Its length equals the destination N.

```python
with tla.cube():
    # PER_CHANNEL, scale vector length equals N
    l0_c = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float32, tla.AddressSpace.l0c, 1024),
        tla.make_layout_with_tag((16, 32), tla.Float32, tla.arch.L0Clayout),
    )
    gm_f32 = tla.make_tensor(
        tla.make_ptr(tla.Float32, gm_f32_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(16, 32),
            tla.make_stride(32, 1),
            layoutTag=tla.arch.RowMajor,
        ),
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
        gm_f32,
        l0_c,
        tla.params.CopyL0C2DstParams(
            quant_mode=tla.params.QuantMode.PER_CHANNEL,
            quant_tensor=quant,
        ),
    )
```

The atomic store uses the same Float32 GM tile. Call `ADD`, `MAX`, and `MIN` once each. Restore an overwrite by setting `atomic_format` to `DISABLED`.

```python
with tla.cube():
    l0_c = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float32, tla.AddressSpace.l0c, 1024),
        tla.make_layout_with_tag((16, 32), tla.Float32, tla.arch.L0Clayout),
    )
    gm_f32 = tla.make_tensor(
        tla.make_ptr(tla.Float32, gm_f32_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(16, 32),
            tla.make_stride(32, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )

    # Atomic add
    tla.copy(gm_f32, l0_c, tla.params.CopyL0C2DstParams(atomic_mode=tla.params.AtomicMode.ADD))
    # Atomic max
    tla.copy(gm_f32, l0_c, tla.params.CopyL0C2DstParams(atomic_mode=tla.params.AtomicMode.MAX))
    # Atomic min
    tla.copy(gm_f32, l0_c, tla.params.CopyL0C2DstParams(atomic_mode=tla.params.AtomicMode.MIN))
    # Turn atomic off and overwrite again
    tla.arch.set_ctrl(tla.params.CTRLValue(atomic_format=tla.params.AtomicFormat.DISABLED))
```

---

[Data Movement](index.md)
