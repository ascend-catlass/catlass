# TileBroadcastInplaceByColumn

> [Code Location](../../../../../../../include/catlass/epilogue/tile/tile_broadcast_inplace_by_column.hpp)

[TOC]

## Function

`TileBroadcastInplaceByColumn` copies the first 32 B block of each UB matrix row to every other block in that row in place. The first block remains unchanged. With `B = 32 / sizeof(ElementCompute)`, the result is `out[r, c] = in[r, c % B]`.

Each row must contain a positive number of complete blocks, so `TileShape_::COLUMN` must be a positive multiple of `B`. For a tile with multiple rows, each row can contain at most 65535 blocks because the stride fields in `CopyRepeatParams` are 16 bits wide. The compiler checks both the row width and the stride. To broadcast the first scalar across a row, first fill that row's entire first block with the scalar. Initializing only the first column also propagates the remaining contents of the first block.

- Applicability: all architectures (no architecture specialization)
- Style: non-TLA, directly operating on `AscendC::LocalTensor`
- Broadcasting using `AscendC::Copy` and `CopyRepeatParams`

## Template Prototype

```cpp
template <
    class ArchTag_,         // Architecture tag
    class ComputeType_,     // Computation data type (including Element)
    class TileShape_        // Tile shape type (including ROW and COLUMN)
>
struct TileBroadcastInplaceByColumn;
```

| Parameter| Description|
| :------ | :------ |
| `ArchTag_` | Architecture tag|
| `ComputeType_` | Computation data type. The element type is obtained through `ComputeType_::Element`.|
| `TileShape_` | Tile shape. `TileShape_::ROW` indicates the number of rows, and `TileShape_::COLUMN` indicates the number of columns.|

## APIs

```cpp
void operator()(
    AscendC::LocalTensor<ElementCompute> const &ubInOut   // Unified Buffer input and output tensors (in-place)
)
```

| Parameter| Description|
| :------ | :------ |
| `ubInOut` | Contiguous row-major UB matrix. The first block of each row supplies the data to replicate. |

## Examples

For `broadcast<half, 8, 64>(ubInOut)`, each row contains four blocks. Fill the first 16 elements of each row with its scalar before the call. All 64 elements in the row then equal that scalar.

```cpp
#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/epilogue/tile/tile_broadcast_inplace_by_column.hpp"

template<class T, uint32_t M, uint32_t N>
CATLASS_DEVICE void broadcast(AscendC::LocalTensor<T> const& ubInOut)
{
    using namespace Catlass;
    using ComputeType = Gemm::GemmType<T, layout::RowMajor>;
    using TileShape = MatrixShape<M, N>;
    Epilogue::Tile::TileBroadcastInplaceByColumn<Arch::AtlasA2, ComputeType, TileShape> op;
    op(ubInOut);
}
```
