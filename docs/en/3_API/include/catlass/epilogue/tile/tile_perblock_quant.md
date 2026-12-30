# TilePerBlockQuant

> [Code Location](../../../../../../../include/catlass/epilogue/tile/tile_perblock_quant.hpp)

[TOC]

## Function

`TilePerBlockQuant` implements per-block E4M3 quantization in the epilogue stage: it takes the maximum absolute value of one `m*n` result block in Unified Buffer, quantizes the whole block into `float8_e4m3_t` with that maximum, and outputs one fp32 scaling factor.

- Applicability: `Arch::Ascend950` (including `Arch::Ascend950NX_RZ` and `Arch::Ascend950NX_ZR`)
- Style: TLA (operands are encapsulated using `tla::Tensor`, and micro-architecture intrinsic instructions are used internally.)
- Computing process: `amax = max(max|x|, 1e-12)`, `scale = amax / 448`, `dst = E4M3(x * 448 / amax)`

## Template Prototype

```cpp
template <
    class ArchTag_,       // Architecture tag (static assertion for the Ascend 950 series only)
    class ElementSrc_,    // Source element type (static assertion for bfloat16_t)
    class ElementDst_,    // Destination element type (static assertion for float8_e4m3_t)
    class ElementScale_   // Scaling factor element type (static assertion for float)
>
struct TilePerBlockQuant;
```

| Parameter| Description|
| :------ | :------ |
| `ArchTag_` | Only the Ascend 950 series is supported, with compile-time assertion checks.|
| `ElementSrc_` | Source element type. Only `bfloat16_t` is supported.|
| `ElementDst_` | Destination element type. Only `float8_e4m3_t` is supported.|
| `ElementScale_` | Scaling factor element type. Only `float` is supported.|

## APIs

```cpp
template <class TensorSrc, class TensorDst, class TensorScale>
void operator()(
    TensorSrc const &ubIn,      // Source Unified Buffer TLA tensor (RowMajor, bfloat16_t)
    TensorDst const &ubOut,     // Destination Unified Buffer TLA tensor (RowMajor, float8_e4m3_t)
    TensorScale const &ubScale, // Scaling factor Unified Buffer TLA tensor (VectorLayout, float)
    uint16_t nLoops             // Number of whole-vector loops
)
```

| Parameter| Description|
| :------ | :------ |
| `ubIn` | Unified Buffer TLA tensor, type `bfloat16_t`, layout `RowMajor`|
| `ubOut` | Unified Buffer TLA tensor, type `float8_e4m3_t`, layout `RowMajor`|
| `ubScale` | Scaling factor, type `float`, layout `VectorLayout`|
| `nLoops` | Number of whole-vector loops, computed by the caller as `CeilDivision(m * n, VL_SIZE)`|

## Alignment Constraints

The component reads and writes `nLoops * VL_SIZE` elements flat from the Unified Buffer base addresses and is not aware of any row stride, where `VL_SIZE = BYTE_PER_VECTOR_FRACTAL / sizeof(bfloat16_t) = 128`. The caller has to meet the following constraints:

- Both Unified Buffer blocks must be packed to `m*n` elements, that is, the row stride equals the column count; with a row stride larger than the column count, the flat access picks up data of the neighbouring row.
- The base addresses of the source and destination Unified Buffer blocks must be aligned to 32Byte (`BYTE_PER_BLK`).
- When `m*n` is not a multiple of `VL_SIZE`, the tail vector reads and writes past the end of the block into the neighbouring Unified Buffer block, so the caller has to reserve at least one vector (256Byte) behind the block, or make `m*n` a multiple of `VL_SIZE`.
- When the destination Unified Buffer block is moved by [CopyUb2GmTla](./copy_ub_to_gm_tla.md) and the number of bytes per row is not a multiple of 32Byte, the call has to pass `tla::Bool<true>{}` (`copyUbToGmDst(dstTensor, srcTensor, tla::Bool<true>{})`) so that the component consumes every row exactly with `PaddingMode::Compact`; otherwise all rows after row 0 are shifted.
- The block maximum is clamped to `1e-12`, so an all-zero block and a subnormal block produce data 0 and `scale` = `1e-12 / 448` (finite), and no NaN appears.

## Examples

```cpp
#include "catlass/epilogue/tile/tile_perblock_quant.hpp"

using namespace Catlass::Epilogue::Tile;

constexpr uint32_t M = 128;
constexpr uint32_t N = 128;
constexpr uint32_t VL_SIZE = BYTE_PER_VECTOR_FRACTAL / sizeof(bfloat16_t);

using QuantOp = TilePerBlockQuant<Arch::Ascend950, bfloat16_t, float8_e4m3_t, float>;
using LayoutScale = detail::TagToLayout_t<float, layout::VectorLayout>;

auto srcLayout = tla::MakeLayout<bfloat16_t, layout::RowMajor>(M, N);
auto dstLayout = tla::MakeLayout<float8_e4m3_t, layout::RowMajor>(M, N);
LayoutScale scaleLayout = tla::MakeLayout(8);

AscendC::LocalTensor<bfloat16_t> ubIn;
AscendC::LocalTensor<float8_e4m3_t> ubOut;
AscendC::LocalTensor<float> ubScale;

auto srcTensor = tla::MakeTensor(ubIn, srcLayout, Arch::PositionUB{});
auto dstTensor = tla::MakeTensor(ubOut, dstLayout, Arch::PositionUB{});
auto scaleTensor = tla::MakeTensor(ubScale, scaleLayout, Arch::PositionUB{});

QuantOp quantOp;
quantOp(srcTensor, dstTensor, scaleTensor, static_cast<uint16_t>(AscendC::CeilDivision(M * N, VL_SIZE)));
```
