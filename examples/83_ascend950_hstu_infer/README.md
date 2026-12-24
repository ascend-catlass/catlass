# HstuInfer Example Readme

## 功能说明

- 算子功能：实现不含 RAB 编码的 HSTU（Hierarchical Sequential Transduction Units）推理注意力计算。样例使用 Cube-Vector 融合计算，支持可选的 causal 乘法掩码。
- 计算公式：

  $$
  \begin{aligned}
  S &= QK^T \\
  P &= \mathrm{siluScale}\cdot S\cdot\sigma(S) \\
  O &= PV
  \end{aligned}
  $$

  其中 $Q$、$K$、$V$ 分别为查询、键和值，$O$ 为输出；启用 causal 掩码时对 $P$ 逐元素应用掩码。计算按 batch 和注意力头分别进行。

- 支持产品型号：Ascend 950PR&950DT系列产品。

## 样例参数说明

`totalQTokens` 和 `totalKvTokens` 分别为各 batch 的 Q 和 KV 序列长度之和；`headDim` 对应命令行的 `embeddingSize`。分页时 `numBlocks` 为实际分配的 KV block 数，`maxNumBlocks` 为单个 batch 所需的最大 block 数。

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `Q` | Input | TND：`(totalQTokens, numHeads, headDim)`；NTD：`(numHeads, totalQTokens, headDim)` | `fp16` | 查询张量。 |
| `K` | Input | 非分页 TND：`(totalKvTokens, kvHeads, headDim)`；非分页 NTD：`(kvHeads, totalKvTokens, headDim)`；分页：`(numBlocks, pagedBlockSize, kvHeads, headDim)` | `fp16` | 键张量；分页时采用 NHD 布局。 |
| `V` | Input | 非分页 TND：`(totalKvTokens, kvHeads, headDim)`；非分页 NTD：`(kvHeads, totalKvTokens, headDim)`；分页：`(numBlocks, pagedBlockSize, kvHeads, headDim)` | `fp16` | 值张量；分页时采用 NHD 布局。 |
| `q_seqlen` | Input | `(batch + 1,)` | `int64` | 各 batch 的 Q 序列长度前缀和。 |
| `kv_seqlen` | Input | `(batch + 1,)` | `int64` | 各 batch 的 KV 序列长度前缀和。 |
| `block_table` | Input | `(batch, maxNumBlocks)` | `int32` | 分页模式下逻辑 block 到物理 block 的映射。 |
| `O` | Output | TND：`(totalQTokens, numHeads, headDim)`；NTD：`(numHeads, totalQTokens, headDim)` | `fp16` | HSTU 推理结果。 |

## 使用范围说明

本样例实现 HSTU 推理注意力，支持变长序列、NTD/TND 布局、causal 乘法掩码和分页 KV Cache。

支持范围：

- `embeddingSize <= 256`；`numHeads == kvHeads`，不支持 GQA/MQA。
- `maskType` 为 `0`（不使用掩码）或 `1`（causal 乘法掩码）。
- `pagedBlockSize` 为 `0` 时不分页；分页模式下，生成的数据文件需要满足下述分页文件大小要求。
- 定长数据的 `kvSeqlen` 须不小于 `qSeqlen`。变长模式下，生成脚本对每个 batch 随机生成 `[1, qSeqlen]` 范围内的 Q 长度，并在 `[该 Q 长度, qSeqlen + kvSeqlen]` 内生成 KV 长度。
- 分页模式下，样例加载的 K/V 文件按 `batch * maxNumBlocks` 个 block 计算大小；生成脚本只写入各 batch 实际 block 数的总和。使用生成脚本时各 batch 的 block 数须相等，才能与加载大小一致。

推荐范围：

- Q/K/V 数值范围为 `[-1, 1]`，以降低过大动态范围对精度比较的影响。

## 代码组织

```text
83_ascend950_hstu_infer
├── README.md
├── ascend950_hstu_infer.cpp  # 参数解析、数据加载和算子执行
├── gen_data.py  # 生成输入和参考数据
├── kernel
│   └── hstu_infer.hpp  # HSTU kernel 实现
├── launcher
│   └── hstu_infer_launcher.hpp  # tiling 配置和 kernel 启动
└── CMakeLists.txt
```

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
83_ascend950_hstu_infer batch qSeqlen kvSeqlen numHeads kvHeads embeddingSize isVariedLen siluScale [--dtype DTYPE] [--layout LAYOUT] [--datapath DATA_PATH] [--device DEVICE_ID] [--mask MASK_TYPE] [--paged_block_size PAGED_BLOCK_SIZE]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `batch` | 无 | batch 数量，须为正整数。 |
| `qSeqlen` | 无 | 定长 Q 长度或变长 Q 的上界，须为正整数。 |
| `kvSeqlen` | 无 | 定长 KV 长度或变长 KV 的上界计算参数，须为正整数。 |
| `numHeads` | 无 | Q 头数，须为正整数。 |
| `kvHeads` | 无 | KV 头数，须为正整数。 |
| `embeddingSize` | 无 | 每个头的维度，须为正整数。 |
| `isVariedLen` | 无 | 数据生成模式：`0` 为定长，`1` 为变长。 |
| `siluScale` | 无 | SiLU 缩放系数。 |
| `--dtype` | `half` | 数据类型，本样例支持 `half`。 |
| `--layout` | `TND` | Q/O 和非分页 KV 布局：`NTD` 或 `TND`。 |
| `--datapath` | `./examples/83_ascend950_hstu_infer/data` | 输入与参考数据目录，相对于运行时工作目录。 |
| `--device` | `0` | 设备 ID。 |
| `--mask` | `0` | 掩码模式，须与数据生成时一致。 |
| `--paged_block_size` | `0` | 分页 KV block 大小，须与数据生成时一致。 |

生成测试数据命令如下：

```bash
python3 examples/83_ascend950_hstu_infer/gen_data.py batch qSeqlen kvSeqlen numHeads kvHeads embeddingSize isVariedLen siluScale layout str_dtype mask_type paged_block_size data_path
```

上述命令行参数具体说明如下，所有参数均为必填：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `batch` | 无 | batch 数量。 |
| `qSeqlen` | 无 | Q 长度参数。 |
| `kvSeqlen` | 无 | KV 长度参数。 |
| `numHeads` | 无 | Q 头数。 |
| `kvHeads` | 无 | KV 头数。 |
| `embeddingSize` | 无 | 每个头的维度。 |
| `isVariedLen` | 无 | `0` 为定长，`1` 为变长。 |
| `siluScale` | 无 | SiLU 缩放系数。 |
| `layout` | 无 | `NTD` 或 `TND`。 |
| `str_dtype` | 无 | 本样例使用 `half`。 |
| `mask_type` | 无 | `0` 为无掩码，`1` 为 causal 乘法掩码。 |
| `paged_block_size` | 无 | `0` 为非分页，正数为分页 block 大小。 |
| `data_path` | 无 | 数据输出目录。 |

### 执行示例

1. 在项目根目录配置 CANN 环境并编译样例：

    ```bash
    source /usr/local/Ascend/cann/set_env.sh
    bash scripts/build.sh -DCATLASS_ARCH=3510 83_ascend950_hstu_infer
    ```

2. 在项目根目录生成数据并运行样例。数据生成依赖 NumPy 和 PyTorch；以下示例使用 NTD、定长和非分页模式：

    ```bash
    python3 examples/83_ascend950_hstu_infer/gen_data.py 2 256 256 8 8 256 0 0.003 NTD half 0 0 ./examples/83_ascend950_hstu_infer/data
    ./output/bin/83_ascend950_hstu_infer 2 256 256 8 8 256 0 0.003 --device 0 --dtype half --layout NTD --mask 0 --paged_block_size 0
    ```

3. 输出包含以下内容，表示精度比较通过：

    ```text
    Compare success.
    ```

## 补充说明

### 数据文件

生成脚本写入 `q.bin`、`k.bin`、`v.bin`、`q_seqlen.bin`、`kv_seqlen.bin`、`q_ntokens.bin`、`kv_ntokens.bin`、`golden.bin` 和 `golden_dtype.bin`；分页模式额外写入 `block_table.bin`。前两个 token 数文件是 `int32` 标量，`golden.bin` 为 `fp32` 参考输出，`golden_dtype.bin` 为 `fp16` 参考输出。可执行程序读取 `golden.bin` 做比较。

### 静态 tiling 配置

本样例使用一组静态 Tiling 值（见 [hstu_infer_launcher.hpp](launcher/hstu_infer_launcher.hpp)），当前配置为：

```c++
static constexpr uint32_t headDimCfg = 256;

const uint32_t qkL1TileM = 96;
const uint32_t qkL1TileN = 256;
const uint32_t qkL1TileK = headDimCfg;   // 256
const uint32_t qkL0TileM = 96;
const uint32_t qkL0TileN = 256;
const uint32_t qkL0TileK = 64;

const uint32_t pvL1TileM = 96;
const uint32_t pvL1TileN = headDimCfg;   // 256
const uint32_t pvL1TileK = 256;          // 必须等于 qkL1TileN
const uint32_t pvL0TileM = 96;
const uint32_t pvL0TileN = 256;
const uint32_t pvL0TileK = 64;
```

需满足约束：

- `qkL1TileN` 必须与 `pvL1TileK` 相等（P 由 Silu 阶段直接产出，作为 PV 的 K 维）；
- `qkL1TileM/N` 必须与 Silu Epilogue 的 UB Tile M/N 一致；
- 各级 buffer（L1/L0A/L0B/L0C/UB）大小不得超出硬件容量。

调整 `headDimCfg` 等参数时需满足上述约束。

### 实现原理

### 算子特性

| 特性 | 说明 |
| --- | --- |
| 硬件 | Ascend 950（Atlas A5，`CATLASS_ARCH=3510`） |
| 核函数形态 | mix 核（`__mix__(1, 2)`）：1 个 AIC（Cube）+ 2 个 AIV 子块（Vector） |
| 数据类型 | half（fp16），S/P 中间结果分别为 fp32 / half |
| Q/O 布局 | `NTD`（numHeads, seqLen, headDim）或 `TND`（seqLen, numHeads, headDim） |
| KV 布局 | 非分页：`NTD` / `TND`；分页：`NHD`（numBlocks, blockSize, kvHeads, headDim） |
| Paged KV Cache | 通过 `--paged_block_size` 启用，基于 block table 间接寻址 |
| 变长序列 | 通过 `q_seqlen` / `kv_seqlen` 前缀和（cu_seqlen）数组描述每个 batch 的实际长度 |
| Mask | `--mask 1` 启用 causal 掩码（乘法掩码，`mask[i,j] = 1 if j <= i`） |
| CV 流水 | 2 级 CV stage（`CV_STAGES=2`）乒乓流水，PV 提前一拍发射（`PRE_LAUNCH_NUM=1`） |

### 总体流程

```text
                 GM (q / k / v)
                      │
        ┌─────────────┴──────────────┐
        │       Cube (AIC)           │        Vector (AIV0 / AIV1)
        │  ┌──────────────────────┐  │        ┌──────────────────────────┐
        │  │ QK MMAD: S = Q·K^T   │──┼──────► │ Silu: P = scale·S·σ(S)   │
        │  │ S(fp32) 写入 UB       │  │  flag  │ P(half) 写入 L1 (A1)     │
        │  └──────────────────────┘  │        │ （可选 causal mask）      │
        │  ┌──────────────────────┐  │        └───────────┬──────────────┘
        │  │ PV MMAD: O = P·V     │◄─┼──────◄─────────────┘
        │  │ O 写回 GM             │  │  flag
        │  └──────────────────────┘  │
        └────────────────────────────┘
```

- **QK 阶段（Cube）**：Q 每任务加载一次到 L1 并跨 KV 块复用，K 从 GM 加载，`S = Q·K^T` 以 fp32 累加并写入 UB。
- **Silu 阶段（Vector）**：从 UB 读取 S，做 `siluScale · S · sigmoid(S)` 逐元素激活（maskType=1 时同时应用 causal 乘法掩码），结果 P（half）写入 L1 的 A1 位置。
- **PV 阶段（Cube）**：以 P 为矩阵 A、V 为矩阵 B，累加计算 `O = P·V` 并写回 GM。PV 的 L0C 结果常驻（`ENABLE_PV_RESIDENT_L0C = true`），跨 KV block 累加。

### 跨核同步

采用 `CROSS_CORE_SYNC_MODE_4` 硬件 flag 实现 Cube 与 Vector 间的生产者-消费者同步：

- `QK_TO_SILU_FLAG_ID`（AIC → AIV）：Cube 通知 Vector S 数据就绪；
- `SILU_TO_PV_FLAG_ID`（AIV → AIC）：Vector 通知 Cube P 数据就绪；
- 两个 AIV 子块（AIV0/AIV1）的 flag 以 `FLAG_ID_MAX = 16` 偏移区分，避免硬件 flag 竞争。

### 任务划分

- 以 `(qSeqBlock, qHead)` 为最小任务粒度，`qSeqBlock` 大小为 `QK L1TileM`；
- 所有 core 以 `globalTaskIdx = coreIdx` 起步、步长 `coreNum` 静态领取任务；
- KV 方向按 `QK L1TileN` 分块循环，通过 `cvStageId` 在 2 级 CV stage 间乒乓切换；
- maskType=1 时，`validKvSeqlen = min(kvSeqlen, Q_BLOCK_SIZE * qSeqBlockIdx + actualQSeqLen)`，跳过当前 Q 块全被掩蔽的 KV 块。

### Paged KV Cache

启用分页（`--paged_block_size > 0`）时：

- K/V 按 `NHD` 布局组织：`(numBlocks, pagedBlockSize, kvHeads, headDim)`；
- 通过 `block_table`（shape 为 `[batch, maxNumBlocks]`）完成逻辑 KV 序列到物理 block 的映射；生成脚本以 `int32` 保存，kernel 将其按 `uint32` 索引读取；
- Kernel 内由 `PagedTensor` 封装 block table 间接寻址，逐 block 完成 K/V 的搬运。
