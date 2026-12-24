---
nav_order: 38
---

# L0C to UB data movement (tla.copy)

[Language Reference](../index.md) | [API Quick Reference](../../quick_reference.md)

[Data Movement](index.md)

API: `tla.copy`

## Prototype

```python
tla.copy(dst: Tensor, src: Tensor, params: CopyParams | None = None, *, scale: Tensor | None = None, cache_policy: CachePolicy | None = None) -> None
```

Shared description and constraints are in [tla.copy](index.md#tla-copy). This page covers only **L0C to UB**.

## Description

Write the accumulator in L0C to UB through Fixpipe.

```text
accumulator -> optional quant -> optional ReLU -> write out
```

A 1-byte destination rounds the written axis up to 32 elements. The row pitch must cover that tail. Otherwise the extra elements overlap the next row.

```text
written-axis index   0 .......... 31 | 32 ...
1-byte destination   [ written out to here even when shorter than 32 ]
```

`NO_QUANT` also includes a pure type conversion, for example `f32` to `f16`. Whether to split along M or N is decided by `l0c2ub_mode`, which corresponds to the `split_mode` column of the support table on this page.

## Parameters

- `dst` (`Tensor`, required): UB tile.
- `src` (`Tensor`, required): L0C tile.
- `params` (positional, omitted by default): Omit it, or pass `tla.params.CopyL0C2DstParams`. When omitted, each field takes the default in the table below. Fields are in the table "tla.params.CopyL0C2DstParams".
- `scale` (keyword only): Omit it.
- `cache_policy` (keyword only): Omit it. The destination is not GM.

### Fields

Table: `tla.params.CopyL0C2DstParams`

| Field | Type | Default | Description |
|---|---|---|---|
| `unit_flag` | `int` | `0` | Compile-time flag. Only `{0, 0b11}` is allowed. Values are in the table "unit_flag" below. `unit_flag` of `tla.mmad` / `tla.mmad_mx` also allows `0b10`. |
| `relu_enable` | `bool` | `False` | Apply ReLU after quantization. Only when that row of the support table on this page has `relu=True`. A `split` row cannot turn it on. |
| `quant_mode` | `tla.params.QuantMode` | `NO_QUANT` | Values are in the table "quant_mode" below. Under `split`, only `NO_QUANT` is accepted, and a pure type conversion is not allowed. |
| `quant_scale` | `float \| tla.Float32 \| None` | `None` | Required only when `quant_mode` is `PER_TENSOR`. A Python `float` or a runtime `tla.Float32`. |
| `quant_offset` | `int \| tla.Int32 \| None` | `None` | Meaningful only when `quant_mode` is `PER_TENSOR`. Signed 9-bit, range `[-256, 255]`. A static `int` is checked by the frontend. A runtime value outside the range is truncated to 9 bits in the Fixpipe encoding. After it is set, the destination element type must be `i8` or `u8`. |
| `quant_tensor` | `Tensor \| None` | `None` | Required only when `quant_mode` is `PER_CHANNEL`. Dequantization-parameter tile. |
| `l0c2ub_mode` | `tla.params.L0C2UBMode` | `NO_SPLIT_VEC_0` | Values are in the table "l0c2ub_mode" below. |
| `atomic_mode` | `tla.params.AtomicMode` | `NONE` | This route accepts only the default `NONE`: no atomic operation. |

Table: unit_flag

| Value | Meaning |
|---|---|
| `0` | Do not enable unit flag. This copy does not join the unit-flag handshake between Fixpipe and `tla.mmad` or `tla.mmad_mx`. The caller orders L0C reads and writes with pipe synchronization. |
| `0b11` | Enable unit flag. After Fixpipe finishes reading L0C, it turns the unit flag off, so a later `tla.mmad` or `tla.mmad_mx` can write that L0C again. Enable this copy together with the `tla.mmad` or `tla.mmad_mx` that writes this L0C: when accumulation runs along K, the earlier calls use `0b10`, and the last call and this copy use `0b11`. |

Table: quant_mode

| Value | Meaning |
|---|---|
| `NO_QUANT` | Do not quantize on the path. A pure type conversion allowed by the support table on this page is still allowed. A `split` row has none of those conversions. |
| `PER_TENSOR` | The whole tile shares one `quant_scale`, with optional `quant_offset`. |
| `PER_CHANNEL` | One parameter per output channel, placed in `quant_tensor`. |

Table: l0c2ub_mode

| Value | `split_mode` in the support table | Meaning |
|---|---|---|
| `NO_SPLIT_VEC_0` | `nosplit` | No split, vector slot 0 |
| `NO_SPLIT_VEC_1` | `nosplit` | No split, vector slot 1 |
| `SPLIT_M` | `split` | Split along M |
| `SPLIT_N` | `split` | Split along N |

A `L0Clayout` (NZ) destination lists `SPLIT_M` and `SPLIT_N` as separate rows of the support table, named after the mode.

## Constraints

- When the destination is `(ub, ColumnMajor)`, only `nosplit` is supported.
- Under `split`, every quant_mode and relu is disabled, and there is no pure cast. Only `f32` to `f32` and `i32` to `i32` are allowed.
- Native NZ export uses `L0Clayout` on both L0C and UB, with `nosplit`, `SPLIT_M` or `SPLIT_N`. Both copy operands describe compact static `(M, N)` tiles with zero coordinates and matching `f32` or `i32` element types, with no quant_mode or ReLU. Positive extents satisfy `M <= 65535` and `N <= 4095`. `SPLIT_M` needs `M % 32 == 0`: each AIV reserves space for `(M/2, N)` and receives its half of the rows in 16×16 fractals, with 16 contiguous columns per row and a column-block stride of `(M/2) * 16` elements. After FIX completion, create a compact `(M/2, N)` `L0Clayout` view over the local UB tile. `SPLIT_N` needs `N % 32 == 0`: each AIV reserves space for `(M, N/2)` and receives its contiguous half of the fractal columns, with a column-block stride of `M * 16` elements. After FIX completion, create a compact `(M, N/2)` `L0Clayout` view over the local UB tile. `nosplit` needs `M % 16 == 0` and `N % 16 == 0`: the AIV picked by `NO_SPLIT_VEC_0` or `NO_SPLIT_VEC_1` reserves space for the whole `(M, N)`. Use a cross-core flag to order reads after FIX.
- `relu_enable=True` only when that row of the support table on this page has `relu=True`. `NO_QUANT` includes a pure data-type conversion, such as `f32` to `f16` or `f32` to `bf16`. A `split` row has none of those conversions.
- For a 1-byte destination (`i8` / `u8` / `f8e4m3fn` / `hif8`), Fixpipe rounds the written axis up to 32 elements by the block length regardless of `unit_flag`. The written axis is `N` for RowMajor and `M` for ColumnMajor. A static UB row pitch must be `>= RoundUp(written axis, 32)` (`stride0` for RowMajor, `stride1` for ColumnMajor). Otherwise the extra written part overlaps the next row or goes out of range. Prefer aligning the written axis itself to 32. If `unit_flag != 0`, mmad still counts fractals by 16, and a static written axis that is not aligned can also hang. The frontend therefore requires `N % 32 == 0` (RowMajor) or `M % 32 == 0` (ColumnMajor). `unit_flag=0` only removes the hang. The row pitch must still cover the RoundUp write, and mmad must switch to flag synchronization. Dynamic shape and stride skip this static check (caller convention).
- The PER_CHANNEL dequantization parameter (`tla.params.CopyL0C2DstParams.quant_tensor`) is a rank-1 `VectorLayout` tile in the `L1` address space, with element type `u64` and unit stride. Each element carries the dequantization parameter shared by every element of one output channel, so the length must match the destination tile's channel count exactly (`originShape[1]` after `tile_view` crops it). When both lengths are static, a mismatch is a compile error.
- `atomic_mode` accepts only the default `NONE`.
- Under `@tla.kernel(core_ratio=tla.arch.C1V1)` (Ascend 950 CV 1:1), `L0C` to `UB` and `L1` to `UB` are rejected. Replace `L0C` to `UB` with a move through `GM`: first [L0C to GM](l0c_to_gm.md), then [GM to UB](gm_to_ub.md).

## Support table

| `dst` | `dst_layout` | `split_mode` | `quant_mode` | `relu` | `src_dtype`:`dst_dtype` |
|-----|------------|------------|------------|------|-----------------------|
|`ub`|`RowMajor`|`nosplit`|`NO_QUANT`|`False`|`f32`: `f32`,`f16`,`bf16`<br>`i32`: `i32`|
|`ub`|`RowMajor`|`split`|`NO_QUANT`|`False`|`f32`: `f32`<br>`i32`: `i32`|
|`ub`|`L0Clayout`|`nosplit`|`NO_QUANT`|`False`|`f32`: `f32`<br>`i32`: `i32`|
|`ub`|`L0Clayout`|`SPLIT_M`|`NO_QUANT`|`False`|`f32`: `f32`<br>`i32`: `i32`|
|`ub`|`L0Clayout`|`SPLIT_N`|`NO_QUANT`|`False`|`f32`: `f32`<br>`i32`: `i32`|
|`ub`|`ColumnMajor`|`nosplit`|`NO_QUANT`|`False`|`f32`: `f32`,`f16`,`bf16`<br>`i32`: `i32`|
|`ub`|`RowMajor`|`nosplit`|`NO_QUANT`|`True`|`f32`: `f32`,`f16`,`bf16`<br>`i32`: `i32`|
|`ub`|`ColumnMajor`|`nosplit`|`NO_QUANT`|`True`|`f32`: `f32`,`f16`,`bf16`<br>`i32`: `i32`|
|`ub`|`RowMajor`|`nosplit`|`PER_TENSOR`|`False`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`ub`|`RowMajor`|`nosplit`|`PER_TENSOR`|`True`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`ub`|`ColumnMajor`|`nosplit`|`PER_TENSOR`|`False`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`ub`|`ColumnMajor`|`nosplit`|`PER_TENSOR`|`True`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`ub`|`RowMajor`|`nosplit`|`PER_CHANNEL`|`False`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`ub`|`RowMajor`|`nosplit`|`PER_CHANNEL`|`True`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`ub`|`ColumnMajor`|`nosplit`|`PER_CHANNEL`|`False`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`ub`|`ColumnMajor`|`nosplit`|`PER_CHANNEL`|`True`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|

## Example

The row-major UB tile is 16 by 32 Float32 with row stride 32. All four `l0c2ub_mode` values use that tile. The column-major UB tile has column stride 1 and row stride 16, and it is not split.

```python
with tla.cube():
    l0_c = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float32, tla.AddressSpace.l0c, 1024),
        tla.make_layout_with_tag((16, 32), tla.Float32, tla.arch.L0Clayout),
    )
    ub_f32 = tla.make_tensor(
        tla.allocate(512, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(16, 32),
            tla.make_stride(32, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    ub_col = tla.make_tensor(
        tla.allocate(512, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(16, 32),
            tla.make_stride(1, 16),
            layoutTag=tla.arch.ColumnMajor,
        ),
    )

    # No split, vector core 0
    tla.copy(ub_f32, l0_c, tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0))
    # No split, vector core 1
    tla.copy(ub_f32, l0_c, tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1))
    # Split on M
    tla.copy(ub_f32, l0_c, tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M))
    # Split on N
    tla.copy(ub_f32, l0_c, tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_N))
    # Column-major, no split, vector core 0
    tla.copy(ub_col, l0_c, tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0))
```

Without a split, the same Float32 accumulator can be stored to a 16 by 32 Float16 or BFloat16 row-major UB tile. `unit_flag=0b11` and `relu_enable=True` apply to the Float32 UB tile.

```python
with tla.cube():
    l0_c = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float32, tla.AddressSpace.l0c, 1024),
        tla.make_layout_with_tag((16, 32), tla.Float32, tla.arch.L0Clayout),
    )
    ub_f32 = tla.make_tensor(
        tla.allocate(512, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(16, 32),
            tla.make_stride(32, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    ub_f16 = tla.make_tensor(
        tla.allocate(512, tla.Float16, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(16, 32),
            tla.make_stride(32, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    ub_bf16 = tla.make_tensor(
        tla.allocate(512, tla.BFloat16, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(16, 32),
            tla.make_stride(32, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )

    # Float32 stored as Float16
    tla.copy(ub_f16, l0_c)
    # Float32 stored as BFloat16
    tla.copy(ub_bf16, l0_c)
    # unit_flag = 0b11
    tla.copy(ub_f32, l0_c, tla.params.CopyL0C2DstParams(unit_flag=0b11))
    # Apply ReLU
    tla.copy(ub_f32, l0_c, tla.params.CopyL0C2DstParams(relu_enable=True))
```

A Float32 `PER_TENSOR` destination passes only `quant_scale`. `quant_offset` is paired with a 16 by 32 Int8 UB tile. The `PER_CHANNEL` `quant_tensor` is 32 `UInt64` values on L1.

```python
with tla.cube():
    l0_c = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float32, tla.AddressSpace.l0c, 1024),
        tla.make_layout_with_tag((16, 32), tla.Float32, tla.arch.L0Clayout),
    )
    ub_f32 = tla.make_tensor(
        tla.allocate(512, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(16, 32),
            tla.make_stride(32, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    ub_i8 = tla.make_tensor(
        tla.allocate(512, tla.Int8, tla.AddressSpace.ub, 32),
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

    # PER_TENSOR, then ReLU
    tla.copy(
        ub_f32,
        l0_c,
        tla.params.CopyL0C2DstParams(
            quant_mode=tla.params.QuantMode.PER_TENSOR,
            quant_scale=0.5,
            relu_enable=True,
        ),
    )

    # PER_TENSOR into Int8, with quant_offset
    tla.copy(
        ub_i8,
        l0_c,
        tla.params.CopyL0C2DstParams(
            quant_mode=tla.params.QuantMode.PER_TENSOR,
            quant_scale=0.5,
            quant_offset=0,
        ),
    )

    # PER_CHANNEL, scale vector length equals N
    tla.copy(
        ub_f32,
        l0_c,
        tla.params.CopyL0C2DstParams(
            quant_mode=tla.params.QuantMode.PER_CHANNEL,
            quant_tensor=quant,
        ),
    )
```

---

[Data Movement](index.md)
