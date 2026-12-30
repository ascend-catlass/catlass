# CopyL0CToUBTla

> [代码位置](../../../../../../../include/catlass/gemm/tile/copy_l0c_to_ub.hpp)

[TOC]

## 功能说明

`CopyL0CToUBTla` 模板负责将矩阵乘累加结果从 L0C（Accumulator Buffer，`CO1`）搬运到 UB（Unified Buffer，`VECCALC`），供 Vector 引擎执行逐元素后处理操作（如激活函数、自定义算子等）。

与 [CopyL0CToGm](./copy_l0c_to_gm/README.md) 不同，UB 搬运的目的地是 Vector 计算单元可直接访问的 Unified Buffer，可实现 GM 写回前的中间处理。

> **限制**：仅支持 TLA 风格，仅支持 Ascend 950 架构。Atlas A2 无 L0C→UB 通道。
>
> **依赖**：本模块依赖 [copy_l0c_to_dst](./copy_l0c_to_dst/README.md) 中定义的 `ScaleGranularity`、`CopyL0CToDstQuantMode` 和 `CopyL0CToUBMode`。

## 模板原型

```cpp
template <
    class ArchTag,                                               // 架构标签：仅 Arch::Ascend950
    class TensorSrc,                                             // 源 TLA tensor（L0C, CO1）
    class TensorDst,                                             // 目标 TLA tensor（UB, VECCALC）
    CopyL0CToUBMode CopyMode = CopyL0CToUBMode::NO_SPLIT,        // 搬运模式
    ScaleGranularity DEQUANT_GRANULARITY = ScaleGranularity::NO_QUANT,  // 量化粒度
    bool ReluEnable = false,                                     // 是否开启 ReLU
    class Enable = void                                          // SFINAE 分派
>
struct CopyL0CToUBTla {
    static_assert(DEPENDENT_FALSE<ArchTag>, "Unsupported copy l0c to ub.");
};
```

- `CopyMode`：搬运模式，选用 `NO_SPLIT`、`SPLIT_M`（M 维度对半拆）或 `SPLIT_N`（N 维度 32 对齐拆）。
- `TensorDst` 位置必须为 `VECCALC`。ND Layout 支持 `RowMajor` 与 `ColumnMajor`（`ColumnMajor` 仅支持 `NO_SPLIT`）。NZ 目的 Layout 使用 `MakeLayoutL0C`。

## 偏特化实现

| CopyMode   | M 处理                              | N 处理                               | dualDstCtl | 搬运指令                                |
| :--------- | :---------------------------------- | :----------------------------------- | :--------- | :-------------------------------------- |
| `NO_SPLIT` | RowMajor：原始 M；ColumnMajor：`RoundUp(M, ELE_NUM_PER_BLK)`（1-byte 时为 32） | RowMajor：`RoundUp(N, ELE_NUM_PER_BLK)`（1-byte 时为 32）；ColumnMajor：原始 N | —          | `AscendC::Fixpipe` + `CFG_ROW_MAJOR_UB` / `CFG_COLUMN_MAJOR_UB` |
| `SPLIT_M`  | `RoundUp(M, 2)`                     | `RoundUp(N, ELE_NUM_PER_BLK)`        | `1`        | `AscendC::Fixpipe` + `CFG_ROW_MAJOR_UB` |
| `SPLIT_N`  | 原始 M                              | `RoundUp(N, 32)`                     | `2`        | `AscendC::Fixpipe` + `CFG_ROW_MAJOR_UB` |

- `ELE_NUM_PER_BLK = BYTE_PER_BLK / sizeof(ElementDst)`，其中 `BYTE_PER_BLK` 为 32 Byte。FP32 时该值为 8，FP16 与 BF16 时该值为 16。
- `NO_SPLIT` 且带 `subBlockId` 的 RowMajor 重载将 `nSize` 设为 `originShape` 的原始 N，不执行上表中的 `RoundUp(N, ELE_NUM_PER_BLK)`。
- NZ 特化按 `MakeLayoutL0C` 分形排布填写 `dstStride`，不使用上表中的 ND M/N 处理规则。

## 调用接口

```cpp
template <class TensorDst, class TensorSrc>
void operator()(
    TensorDst const &dstTensor,    // 目标 tensor（UB, VECCALC, RowMajor 或 ColumnMajor）
    TensorSrc const &srcTensor,    // 源 tensor（L0C, CO1）
    uint8_t unitFlag = 0           // unit 标志位
);
```

`NO_SPLIT` 另提供 `operator()(dstTensor, srcTensor, subBlockId, unitFlag)` 重载，用于把整块结果写入指定 Vector 子核的 UB。

静态约束：

- `TensorDst::Layout` 为 `RowMajor` 或 `ColumnMajor`（`ColumnMajor` 仅支持 `NO_SPLIT`）；NZ 目的 Layout 为 `MakeLayoutL0C`。
- `TensorSrc::position == CO1`。
- `TensorDst::position == VECCALC`。
- ND 目的 UB 的基址偏移与外层 stride 必须是 `ELE_NUM_PER_BLK` 个元素的整数倍，对应 32 Byte 对齐。`RowMajor` 的外层 stride 为行距 `stride(0)`，`ColumnMajor` 的外层 stride 为前导距 `stride(1)`。
- 目的 stride 由调用方给出，`CopyL0CToUBTla` 把该值原样写入 Fixpipe `dstStride`。稠密布局的外层 stride 未按 `ELE_NUM_PER_BLK` 对齐时，保持逻辑 `originShape`，并把物理外层 stride 填充到 `ELE_NUM_PER_BLK` 的整数倍：`RowMajor(m, n)` 的行距取 `RoundUp(n, ELE_NUM_PER_BLK)`，`ColumnMajor(m, n)` 的前导距取 `RoundUp(m, ELE_NUM_PER_BLK)`。调用方也可以直接把 layout 的物理维度取为对齐后的长度，例如 `MakeLayout<float, layout::RowMajor>(m, RoundUp(n, ELE_NUM_PER_BLK))`。
- 按行寻址的逐行地址取整仅适用于 `RowMajor`（`CFG_ROW_MAJOR_UB`）特化：稠密 `RowMajor(m, n)` 且 `n % ELE_NUM_PER_BLK != 0` 时，第 `i` 行起始位置相对目的基址为 `RoundDown(i * n, ELE_NUM_PER_BLK)`，并覆盖第 `i - 1` 行尾部。该公式不适用于按 `stride(1)` 推进的 `ColumnMajor`，也不适用于 NZ（`MakeLayoutL0C`）分形特化。

## 调用示例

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

上例中 FP32 的 `N = 256` 已满足 `ELE_NUM_PER_BLK = 8` 的 32 Byte 对齐要求。逻辑列数未对齐时，例如 FP32 的 20 列，逻辑 `originShape` 保持 20，物理行距填充到 `RoundUp(n, ELE_NUM_PER_BLK)` 即 24：

```cpp
const int M = 128;
const int NLogical = 20;
const int NPadded = RoundUp(NLogical, 8); // FP32：ELE_NUM_PER_BLK = 8，结果为 24
auto dstLayout = tla::MakeLayout(
    tla::MakeShape(M, NLogical),
    tla::MakeStride(static_cast<int64_t>(NPadded), tla::Int<1>{}),
    tla::MakeShape(M, NLogical));
```

`ColumnMajor` 布局在逻辑行数未对齐时，把前导距填充到 `RoundUp(m, ELE_NUM_PER_BLK)`：

```cpp
const int MLogical = 20;
const int N = 256;
const int MPadded = RoundUp(MLogical, 8); // FP32：ELE_NUM_PER_BLK = 8，结果为 24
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
