# TileBroadcastInplaceByColumn

> [代码位置](../../../../../../../include/catlass/epilogue/tile/tile_broadcast_inplace_by_column.hpp)

[TOC]

## 功能说明

`TileBroadcastInplaceByColumn` 将 UB 矩阵每行的首个 32 B 数据块原地复制到该行的其余数据块。首块保持不变。设 `B = 32 / sizeof(ElementCompute)`，则 `out[r, c] = in[r, c % B]`。

每行必须包含正整数个完整数据块，即 `TileShape_::COLUMN` 为 `B` 的正整数倍。多行 Tile 的每行块数不得超过 65535，以适配 `CopyRepeatParams` 的 16 位步长字段。行宽和步长约束在编译期检查。若要将首列标量广播到整行，调用方须先用该行首列的值填满首块。仅初始化首列会导致首块中其余元素也被重复复制。

- 适用范围：所有架构（无架构特化）
- 风格：非 TLA，直接操作 `AscendC::LocalTensor`
- 通过 `AscendC::Copy` + `CopyRepeatParams` 实现广播

## 模板原型

```cpp
template <
    class ArchTag_,         // 架构标签
    class ComputeType_,     // 计算数据类型（含 Element）
    class TileShape_        // Tile 形状类型（含 ROW 和 COLUMN）
>
struct TileBroadcastInplaceByColumn;
```

| 模板参数       | 说明                                                             |
| :------------- | :--------------------------------------------------------------- |
| `ArchTag_`     | 架构标签                                                         |
| `ComputeType_` | 计算数据类型，通过 `ComputeType_::Element` 获取元素类型          |
| `TileShape_`   | Tile 形状，`TileShape_::ROW` 为行数，`TileShape_::COLUMN` 为列数 |

## 调用接口

```cpp
void operator()(
    AscendC::LocalTensor<ElementCompute> const &ubInOut   // UB 输入输出 Tensor（原地）
)
```

| 参数      | 说明                                                    |
| :-------- | :------------------------------------------------------ |
| `ubInOut` | 按行连续存储的 UB 矩阵，每行首块提供该行的广播数据。 |

## 调用示例

以 `broadcast<half, 8, 64>(ubInOut)` 为例，每行包含 4 个数据块。调用前将每行的前 16 个元素填为该行的标量，调用后该行的 64 个元素均等于该标量。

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
