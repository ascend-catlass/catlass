# MLA Example Readme

[English](README_en.md)

## 功能说明

本样例实现基于分页 KV 缓存的多头潜在注意力（MLA）。Kernel 按序列和 Query 头分别计算注意力，并按页表读取 latent 缓存和 RoPE 缓存。latent 缓存同时用作 K 的 latent 分量和 V。

$$
\begin{aligned}
S &= Q_{\mathrm{latent}}K_{\mathrm{latent}}^{\mathsf{T}} + Q_{\mathrm{rope}}K_{\mathrm{rope}}^{\mathsf{T}} \quad \text{(QK)} \\
s &= 1 / \sqrt{512 + 64} = 1 / 24 \\
P &= \operatorname{Softmax}_{\mathrm{KV}}(sS) \\
O &= PV = PK_{\mathrm{latent}}
\end{aligned}
$$

Softmax 沿 KV 序列计算。

支持产品型号：Ascend 950PR&950DT系列产品

## 样例参数说明

设 `T = sum(qSeqlenList)` 为 Query token 总数，`M = ceil(max(kvSeqlenList) / blockSize)` 为页表每行的长度。

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `query_nope` | Input | `[T, numHeads, 512]` | `fp16` / `bf16` | Query 的 latent 分量 |
| `query_rope` | Input | `[T, numHeads, 64]` | `fp16` / `bf16` | Query 的 RoPE 分量 |
| `key_cache` | Input | `[numBlocks, blockSize, 1, 512]` | `fp16` / `bf16` | 分页 latent 缓存，同时用作 K 的 latent 分量和 V |
| `key_rope_cache` | Input | `[numBlocks, blockSize, 1, 64]` | `fp16` / `bf16` | 分页 RoPE 缓存 |
| `qSeqlenList` | Input | `[batch]` | int32 | 每条序列的 Query 长度，取值 1～4 |
| `kvSeqlenList` | Input | `[batch]` | int32 | 每条序列的 KV 长度，取值 1～16384 |
| `block_table` | Input | `[batch, M]` | int32 | 每条序列从逻辑页到物理页的映射，有效页号范围为 `[0, numBlocks)` |
| `output` | Output | `[T, numHeads, 512]` | `fp16` / `bf16` | 注意力输出，类型与 Query 一致 |

## 使用范围说明

### 支持范围

- 批量 `batch` 为 1～374。`qSeqlenList` 和 `kvSeqlenList` 均包含 `batch` 个元素，各序列的 Query 长度为 1～4，KV 长度为 1～16384。
- Query 头数 `numHeads` 支持 16、32、64 和 128。KV 头数固定为 1，本样例不使用注意力 Mask。
- KV 页长 `blockSize` 固定为 128。KV 缓存页数 `numBlocks` 须为正数。数据生成器为每条序列预留 `M` 个独立页，因此要求 `numBlocks >= batch * M`。
- 四个浮点输入须使用相同数据类型。fp16 和 bf16 分别实例化同一套 Kernel 组件。

详见[固定分块策略](#固定分块策略)和 [MLA 设计方案](mla_design.md)。

## 代码组织

```text
107_ascend950_mla
├── CMakeLists.txt  # 样例构建配置
├── README.md       # 中文使用说明
├── README_en.md    # 英文使用说明
├── gen_data.py     # 生成输入、页表和 CPU 参考结果
├── mla.cpp         # 解析参数、组装组件、管理内存、启动 Kernel 并校验精度
└── mla_design.md   # Ascend 950 MLA 算子设计
```

## 使用示例

### 命令行参数

运行样例的通用命令如下。

```bash
107_ascend950_mla batch "qSeqlenList" "kvSeqlenList" numHeads numBlocks blockSize \
    [--dtype DTYPE] [--datapath DATA_PATH] [--device DEVICE_ID]
```

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `batch` | 无 | 序列数 |
| `qSeqlenList` | 无 | 逗号分隔的 Query 长度列表 |
| `kvSeqlenList` | 无 | 逗号分隔的 KV 长度列表 |
| `numHeads` | 无 | Query 头数 |
| `numBlocks` | 无 | KV 缓存页数 |
| `blockSize` | 无 | 每页 token 数，传入 `128` |
| `--dtype` | `half` | `half` 对应 fp16，`bf16` 对应 bf16 |
| `--datapath` | `../../examples/107_ascend950_mla/data` | 输入与参考数据目录，默认路径以 `output/bin` 为运行目录 |
| `--device` | `0` | 运行设备 ID |

生成数据的通用命令如下，7 个位置参数均须显式填写。

```bash
python3 examples/107_ascend950_mla/gen_data.py \
    batch "qSeqlenList" "kvSeqlenList" numHeads numBlocks blockSize dtype
```

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `batch` | 无 | 序列数 |
| `qSeqlenList` | 无 | 逗号分隔的 Query 长度列表 |
| `kvSeqlenList` | 无 | 逗号分隔的 KV 长度列表 |
| `numHeads` | 无 | Query 头数 |
| `numBlocks` | 无 | KV 缓存页数，至少为 `batch * M` |
| `blockSize` | 无 | 每页 token 数，传入 `128` |
| `dtype` | 无 | `half` 对应 fp16，`bf16` 对应 bf16。生成 bf16 数据需要安装 `ml_dtypes` |

### 执行示例

在已安装 CANN toolkit 的 Linux 环境中，从仓库根目录执行。环境脚本路径随安装位置调整。

1. 加载 CANN 环境并编译样例。

    ```bash
    source /usr/local/Ascend/cann/set_env.sh
    bash scripts/build.sh 107_ascend950_mla -DCATLASS_ARCH=3510
    ```

2. 安装依赖后，按下列命令运行 FP16 和 BF16 样例。每组分配 `4 * ceil(1024 / 128) = 32` 页，生成器使用 NumPy 随机种子 `1`。两组命令会覆盖同一 `data/` 目录中的文件，先生成并运行一组，再执行另一组。

    ```bash
    python3 -m pip install numpy ml_dtypes

    # FP16
    python3 examples/107_ascend950_mla/gen_data.py \
        4 "1,2,3,4" "128,256,512,1024" 16 32 128 half
    ./output/bin/107_ascend950_mla \
        4 "1,2,3,4" "128,256,512,1024" 16 32 128 \
        --dtype half --datapath examples/107_ascend950_mla/data --device 0

    # BF16
    python3 examples/107_ascend950_mla/gen_data.py \
        4 "1,2,3,4" "128,256,512,1024" 16 32 128 bf16
    ./output/bin/107_ascend950_mla \
        4 "1,2,3,4" "128,256,512,1024" 16 32 128 \
        --dtype bf16 --datapath examples/107_ascend950_mla/data --device 0
    ```

3. 核对回显。每次运行通过[精度判定](#精度判定)时，程序返回 `0` 并输出以下结果。

    ```text
    Compare success.
    ```

## 补充说明

### 实现文件

- [ascend950_mla.hpp](../../include/catlass/gemm/kernel/ascend950_mla.hpp) 调度 QK、Softmax、PV 和 FlashDecoding。
- [ascend950_mla_params.hpp](../../include/catlass/gemm/kernel/ascend950_mla_params.hpp) 定义固定分块常量、输入约束和任务元数据。`kLatent`、`kRope` 和 `kSoftmaxScale` 定义 C++ 使用的 latent 维度、RoPE 维度和缩放系数。`gen_data.py` 按相同的 QK 维度计算缩放系数。
- QK 和 PV 的 Block 实现位于 `include/catlass/gemm/block/block_mmad_ascend950_mla*.hpp`。Softmax 和输出归约位于 `include/catlass/epilogue/block/block_epilogue_ascend950_mla*.hpp`。

### 固定分块策略

每个任务处理一组 Query 头和一个 KV 分片。每组有 32 个 Query 头，`numHeads` 为 16 时使用 16 个。KV tile 包含 128 个 token，每个 KV 分片最多处理 2048 个 token，尾块和尾分片按实际长度处理。每条序列的任务数为 `ceil(numHeads / 32) * ceil(kvLen / 2048)`。

Host 按输入顺序计算任务前缀、地址偏移和有效长度。Kernel 只在本批所有序列都只有一个 KV 分片时直接写最终输出。只要任一序列需要多个分片，整批序列都写出局部输出（Partial O）和 log-sum-exp（LSE），再由 FlashDecoding 按各序列的实际分片数归并。头分组大小、KV tile 大小和 KV 分片上限均为固定常量。

QK 将结果直接写入 UB，Softmax 将中间结果传入 L1，PV 通过双缓冲 UB 传递输出。Softmax 将 FP32 中间值分为低精度主值 `P_hi` 和残差 `P_lo`。PV 累加两部分乘积，行和由转换前的 FP32 值计算。流水同步约束 Query 缓冲区和这对 P 缓冲区的复用。

### 精度判定

数据生成器在 CPU 上以 FP32 计算参考结果并写入 `golden.bin`。FP16 使用仓库的 `CompareData`，BF16 使用 `CompareDataBfloat16`。`computeNum` 取本批最大 KV 长度。主程序还检查参考结果和 NPU 输出的所有元素是否为有限值。[比较函数](../common/golden/compare_data.hpp)

所有元素须满足 `abs(actual - golden) <= rtol * max(floor, abs(golden))`。比较失败时，程序返回非零退出码。

| 输入类型 | `floor` | 最大 KV 长度小于 2048 时的 `rtol` | 最大 KV 长度大于或等于 2048 时的 `rtol` |
| --- | --- | --- | --- |
| `fp16` | `1` | `1/256` | `1/128` |
| `bf16` | `1/256` | `1/128` | `1/64` |
