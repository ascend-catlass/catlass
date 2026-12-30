# CopyL0CToUBTla

> [Code Location](../../../../../../../include/catlass/gemm/tile/copy_l0c_to_ub.hpp)

[TOC]

## Function

`CopyL0CToUBTla` is a template that moves the matrix multiply-accumulate result from L0C (the Accumulator Buffer, also referred to as `CO1`) to the Unified Buffer (UB, also referred to as `VECCALC`). This movement is a prerequisite for Vector engine post-processing such as activation functions and custom operators.

This template differs from [CopyL0CToGm](./copy_l0c_to_gm/README.md) in its destination. CopyL0CToUBTla places the data in UB that the Vector engine can directly access, enabling flexible intermediate processing without incurring additional GM read-back overhead.

> **Restriction**: Only the TLA style is supported. Only the Ascend 950 architecture is supported. Atlas A2 does not have the L0C → UB channel.
>
> **Dependencies**: This module depends on `ScaleGranularity`, `CopyL0CToDstQuantMode`, and `CopyL0CToUBMode` defined in [copy_l0c_to_dst](./copy_l0c_to_dst/README.md).

## Template Prototype

```cpp
template <
    class ArchTag,                                               // Architecture tag: only Arch::Ascend950
    class TensorSrc,                                             // Source TLA tensor (L0C, CO1)
    class TensorDst,                                             // Destination TLA tensor (UB, VECCALC)
    CopyL0CToUBMode CopyMode = CopyL0CToUBMode::NO_SPLIT,        // Data movement mode
    ScaleGranularity DEQUANT_GRANULARITY = ScaleGranularity::NO_QUANT,  // Quantization granularity
    bool ReluEnable = false,                                     // Whether to enable ReLU
    class Enable = void                                          // SFINAE dispatch
>
struct CopyL0CToUBTla {
    static_assert(DEPENDENT_FALSE<ArchTag>, "Unsupported copy l0c to ub.");
};
```

- `CopyMode`: movement mode. The options are `NO_SPLIT`, `SPLIT_M` (M dimension split in half), and `SPLIT_N` (N dimension split in half with 32‑alignment).
- `TensorDst` must be `VECCALC`. ND layouts support `RowMajor` and `ColumnMajor` (`ColumnMajor` supports only `NO_SPLIT`). An NZ destination layout uses `MakeLayoutL0C`.

## Partial Specialization Implementation

| CopyMode | M Processing| N Processing| dualDstCtl | Movement Instruction|
| :------ | :------ | :------ | :------ | :------ |
| `NO_SPLIT` | RowMajor: original M; ColumnMajor: `RoundUp(M, ELE_NUM_PER_BLK)` (32 for 1-byte)| RowMajor: `RoundUp(N, ELE_NUM_PER_BLK)` (32 for 1-byte); ColumnMajor: original N| — | `AscendC::Fixpipe` + `CFG_ROW_MAJOR_UB` / `CFG_COLUMN_MAJOR_UB` |
| `SPLIT_M` | `RoundUp(M, 2)` | `RoundUp(N, ELE_NUM_PER_BLK)`| `1` | `AscendC::Fixpipe` + `CFG_ROW_MAJOR_UB` |
| `SPLIT_N` | Original M| `RoundUp(N, 32)` | `2` | `AscendC::Fixpipe` + `CFG_ROW_MAJOR_UB` |

- `ELE_NUM_PER_BLK = BYTE_PER_BLK / sizeof(ElementDst)`, where `BYTE_PER_BLK` is 32 Byte. The value is 8 for FP32 and 16 for FP16 and BF16.
- The `NO_SPLIT` RowMajor overload that takes `subBlockId` sets `nSize` to the original N of `originShape` and does not apply the `RoundUp(N, ELE_NUM_PER_BLK)` rule in the table above.
- NZ specializations fill `dstStride` from the `MakeLayoutL0C` fractal layout and do not use the ND M/N processing rules in the table above.

## APIs

```cpp
template <class TensorDst, class TensorSrc>
void operator()(
    TensorDst const &dstTensor,    // Destination tensor (Unified Buffer, VECCALC, RowMajor or ColumnMajor)
    TensorSrc const &srcTensor,    // Source tensor (L0C, CO1)
    uint8_t unitFlag = 0           // Unit flag
);
```

`NO_SPLIT` also provides the `operator()(dstTensor, srcTensor, subBlockId, unitFlag)` overload, which writes the whole tile into the UB of the selected Vector sub-core.

Static constraints:

- `TensorDst::Layout` is `RowMajor` or `ColumnMajor` (`ColumnMajor` supports only `NO_SPLIT`); an NZ destination layout is `MakeLayoutL0C`.
- `TensorSrc::position == CO1`.
- `TensorDst::position == VECCALC`.
- The ND destination UB base offset and outer stride must be multiples of `ELE_NUM_PER_BLK` elements, which is 32 Byte alignment. The outer stride is the row stride `stride(0)` for `RowMajor` and the leading stride `stride(1)` for `ColumnMajor`.
- The caller supplies the destination stride, and `CopyL0CToUBTla` writes that value into Fixpipe `dstStride` unchanged. When the outer stride of a dense layout is not aligned to `ELE_NUM_PER_BLK`, keep the logical `originShape` and pad the physical outer stride to a multiple of `ELE_NUM_PER_BLK`: use `RoundUp(n, ELE_NUM_PER_BLK)` as the row stride of `RowMajor(m, n)`, and `RoundUp(m, ELE_NUM_PER_BLK)` as the leading stride of `ColumnMajor(m, n)`. The caller may also set the physical layout dimension to the aligned length, for example `MakeLayout<float, layout::RowMajor>(m, RoundUp(n, ELE_NUM_PER_BLK))`.
- Row-wise address rounding applies only to the `RowMajor` (`CFG_ROW_MAJOR_UB`) specializations: for a dense `RowMajor(m, n)` tensor with `n % ELE_NUM_PER_BLK != 0`, row `i` starts at `RoundDown(i * n, ELE_NUM_PER_BLK)` relative to the destination base and overwrites the tail of row `i - 1`. This formula does not apply to `ColumnMajor`, which advances along `stride(1)`, or to NZ (`MakeLayoutL0C`) fractal specializations.

## Examples

### NO_SPLIT

```cpp
#include "catlass/gemm/tile/copy_l0c_to_ub.hpp"
#include "tla/tensor.hpp"

using namespace Catlass::Gemm::Tile;
using namespace tla;

const int M = 128;
const int N = 256;

auto srcLayout = tla::MakeLayout<float, layout::zN>(M, N);
auto dstLayout = tla::MakeLayout<float, layout::RowMajor>(M, N);

auto srcTensor = tla::MakeTensor(srcL0CTensor, srcLayout, Arch::PositionL0C{});
auto dstTensor = tla::MakeTensor(dstUBTensor, dstLayout, Arch::PositionUB{});

CopyL0CToUBTla<Arch::Ascend950, decltype(srcTensor), decltype(dstTensor)> copyOp;
copyOp(dstTensor, srcTensor);
```

In the example above, FP32 `N = 256` already satisfies the `ELE_NUM_PER_BLK = 8` and 32 Byte alignment requirement. When the logical column count is not aligned, for example 20 FP32 columns, keep the logical `originShape` at 20 and pad the physical row stride to `RoundUp(n, ELE_NUM_PER_BLK)`, which is 24:

```cpp
const int M = 128;
const int NLogical = 20;
const int NPadded = RoundUp(NLogical, 8); // FP32: ELE_NUM_PER_BLK = 8, result is 24
auto dstLayout = tla::MakeLayout(
    tla::MakeShape(M, NLogical),
    tla::MakeStride(static_cast<int64_t>(NPadded), tla::Int<1>{}),
    tla::MakeShape(M, NLogical));
```

For a `ColumnMajor` layout whose logical row count is not aligned, pad the leading stride to `RoundUp(m, ELE_NUM_PER_BLK)`:

```cpp
const int MLogical = 20;
const int N = 256;
const int MPadded = RoundUp(MLogical, 8); // FP32: ELE_NUM_PER_BLK = 8, result is 24
auto dstLayout = tla::MakeLayout(
    tla::MakeShape(MLogical, N),
    tla::MakeStride(tla::Int<1>{}, static_cast<int64_t>(MPadded)),
    tla::MakeShape(MLogical, N));
```

### SPLIT_M

```cpp
CopyL0CToUBTla<Arch::Ascend950, decltype(srcTensor), decltype(dstTensor),
    CopyL0CToUBMode::SPLIT_M> copyOp;
copyOp(dstTensor, srcTensor);
```

### SPLIT_N

```cpp
CopyL0CToUBTla<Arch::Ascend950, decltype(srcTensor), decltype(dstTensor),
    CopyL0CToUBMode::SPLIT_N> copyOp;
copyOp(dstTensor, srcTensor);
```

### RE_QUANT + ReLU

```cpp
CopyL0CToUBTla<Arch::Ascend950, decltype(srcTensor), decltype(dstTensor),
    CopyL0CToUBMode::NO_SPLIT, ScaleGranularity::NO_QUANT, true> copyOp;
copyOp(dstTensor, srcTensor);
```
