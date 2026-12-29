# Block Epilogue Flash Attention Softmax（Ascend 950）

> [代码位置](../../../../../../../include/catlass/epilogue/block/block_epilogue_fa_softmax_ascend950.hpp)

## 功能说明

- [BlockEpilogue](./block_epilogue.md)偏特化实现，用于 Ascend 950 上 Flash Attention Infer 的 Online Softmax 计算。
- 支持通过模板参数启用 Attention Mask 与 P 矩阵静态量化。

## 模板形态

```cpp
template <
    class L1TileShape_,
    class PType_,
    class SType_,
    class MaskType_,
    bool ATTENTION_MASK_FLAG_,
    bool ENABLE_P_SCALE_>
class BlockEpilogue<
    EpilogueAscend950FASoftmax<ATTENTION_MASK_FLAG_, ENABLE_P_SCALE_>,
    L1TileShape_,
    PType_,
    SType_,
    MaskType_>;
```

其中：

- `L1TileShape_`：L1 Tile 形状，`S1_BASE_SIZE = get<0>(L1TileShape_)`，`S2_BASE_SIZE = get<1>(L1TileShape_)`。
- `HALF_S1_BASE_SIZE = S1_BASE_SIZE >> 1`。
- `FLOAT_REP_SIZE = 64`，`DOUBLE_FLOAT_REP_SIZE = 128`，分别为单个与两个 FP32 向量包含的元素数。

## CanImplement 接口

### 序列长度校验

```cpp
CATLASS_HOST_DEVICE
static constexpr Status CanImplement(int64_t qSeqlen, int64_t kvSeqlen);
```

- 校验 `qSeqlen` 与 `kvSeqlen` 对应的序列长度是否落在当前 Softmax Tile 的可实现范围内。
- 返回 `Status::kSuccess` 表示可以实现，返回 `Status::kInvalid` 表示不支持。

### Tile 粒度校验

```cpp
CATLASS_HOST_DEVICE
static constexpr Status CanImplement(uint32_t m, uint32_t n, bool isUpdate);
```

- `m`：当前 Query Tile 分配到单个 AIV 的行数。
- `n`：当前 KV Tile 的列数。
- `isUpdate`：当前 KV Tile 是否更新 Online Softmax 的运行状态。
- 返回 `Status::kSuccess` 表示可以实现，返回 `Status::kInvalid` 表示不支持。

## 约束说明

### 序列长度约束

- `qSeqlen > 0` 且 `kvSeqlen > 0`，否则返回 `Status::kInvalid`。
- 取最大有效 Tile：`rows = min(qSeqlen, S1_BASE_SIZE)`，`cols = min(kvSeqlen, S2_BASE_SIZE)`；校验最大 Tile 即可覆盖尾块。
- split-M 将奇数行 Query Tile 多出的一行分配给第一个 AIV，因此单 AIV 处理行数为 `ceil(rows / 2)`，即 `(rows + 1) / 2`。
- 仅后续 KV Tile 更新运行状态，`isUpdate = kvSeqlen > S2_BASE_SIZE`；单个 KV Tile 内不执行运行状态更新。
- 序列长度校验等价于调用 `CanImplement((rows + 1) / 2, cols, kvSeqlen > S2_BASE_SIZE)`。

### Tile 粒度约束

- `n != 0`。
- `n <= S2_BASE_SIZE`。
- `n <= DOUBLE_FLOAT_REP_SIZE`，即 `n <= 128`；归约最多读取两个 FP32 向量。
- `m <= HALF_S1_BASE_SIZE`，即 `m <= S1_BASE_SIZE >> 1`。
- 当 `isUpdate == true` 时，`m <= FLOAT_REP_SIZE`，即 `m <= 64`；每次运行状态更新在每个 AIV 上最多处理一个 FP32 向量。
- 上述任一条件不满足时返回 `Status::kInvalid`。

### 等价序列长度约束

- 单 AIV 行数：`ceil(min(qSeqlen, S1_BASE_SIZE) / 2) <= S1_BASE_SIZE >> 1`。
- KV 列数：`min(kvSeqlen, S2_BASE_SIZE) <= 128`。
- 当 `kvSeqlen > S2_BASE_SIZE` 时，还需满足 `ceil(min(qSeqlen, S1_BASE_SIZE) / 2) <= 64`。
- 默认 `S1_BASE_SIZE = 128`、`S2_BASE_SIZE = 128` 时，上述单 AIV 行数与 KV 列数上界自动满足，`qSeqlen <= 0` 或 `kvSeqlen <= 0` 是唯一会返回 `Status::kInvalid` 的情况。
