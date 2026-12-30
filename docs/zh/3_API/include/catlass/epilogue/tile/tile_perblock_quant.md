# TilePerBlockQuant

> [代码位置](../../../../../../../include/catlass/epilogue/tile/tile_perblock_quant.hpp)

[TOC]

## 功能说明

`TilePerBlockQuant` 实现 epilogue 阶段的 per-block E4M3 量化：对 UB 上的一个 `m*n` 结果块求绝对值最大值，按该最大值把整块量化为 `float8_e4m3_t`，并输出一个 fp32 缩放系数。

- 适用范围：`Arch::Ascend950`（含 `Arch::Ascend950NX_RZ`、`Arch::Ascend950NX_ZR`）
- 风格：TLA（使用 `tla::Tensor` 封装操作数，内部使用微架构 intrinsic 指令）
- 计算流程：`amax = max(max|x|, 1e-12)`，`scale = amax / 448`，`dst = E4M3(x * 448 / amax)`

## 模板原型

```cpp
template <
    class ArchTag_,       // 架构标签（静态断言仅 Ascend 950 系列）
    class ElementSrc_,    // 源元素类型（静态断言 bfloat16_t）
    class ElementDst_,    // 目标元素类型（静态断言 float8_e4m3_t）
    class ElementScale_   // 缩放系数元素类型（静态断言 float）
>
struct TilePerBlockQuant;
```

| 模板参数        | 说明                                              |
| :-------------- | :------------------------------------------------ |
| `ArchTag_`      | 仅支持 Ascend 950 系列，编译期断言检查            |
| `ElementSrc_`   | 源元素类型，仅支持 `bfloat16_t`                   |
| `ElementDst_`   | 目标元素类型，仅支持 `float8_e4m3_t`              |
| `ElementScale_` | 缩放系数元素类型，仅支持 `float`                  |

## 调用接口

```cpp
template <class TensorSrc, class TensorDst, class TensorScale>
void operator()(
    TensorSrc const &ubIn,      // 源 UB TLA Tensor（RowMajor, bfloat16_t）
    TensorDst const &ubOut,     // 目标 UB TLA Tensor（RowMajor, float8_e4m3_t）
    TensorScale const &ubScale, // 缩放系数 UB TLA Tensor（VectorLayout, float）
    uint16_t nLoops             // 整向量循环次数
)
```

| 参数      | 说明                                                                 |
| :-------- | :------------------------------------------------------------------- |
| `ubIn`    | UB TLA Tensor，类型 `bfloat16_t`，布局 `RowMajor`                    |
| `ubOut`   | UB TLA Tensor，类型 `float8_e4m3_t`，布局 `RowMajor`                 |
| `ubScale` | 缩放系数，类型 `float`，布局 `VectorLayout`                          |
| `nLoops`  | 整向量循环次数，调用方按 `CeilDivision(m * n, VL_SIZE)` 计算         |

## 对齐约束

组件从 UB 基地址起按 `nLoops * VL_SIZE` 个元素平铺读写，不感知行距，其中 `VL_SIZE = BYTE_PER_VECTOR_FRACTAL / sizeof(bfloat16_t) = 128`。调用方需要满足下列约束：

- 源、目的 UB 块必须是 `m*n` 个元素的紧凑排布，即行距等于列数；行距大于列数时平铺读写会取到相邻行的数据。
- 源、目的 UB 缓冲区的基地址需要按 32Byte（`BYTE_PER_BLK`）对齐。
- `m*n` 不是 `VL_SIZE` 的整数倍时，尾向量会越过块尾读写相邻 UB 缓冲区，调用方需要在块后预留至少一个向量（256Byte）的空间，或保证 `m*n` 是 `VL_SIZE` 的整数倍。
- 目的 UB 块交给 [CopyUb2GmTla](./copy_ub_to_gm_tla.md) 搬运时，若每行字节数不是 32Byte 的整数倍，需要在调用时传入 `tla::Bool<true>{}`（`copyUbToGmDst(dstTensor, srcTensor, tla::Bool<true>{})`），组件按 `PaddingMode::Compact` 逐行精确消费，否则第 0 行之后的数据会整体错位。
- 块最大值按 `1e-12` 钳位，全零块与次正规块的数据为 0、`scale` 为 `1e-12 / 448`（有限），不会产生 NaN。

## 调用示例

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
