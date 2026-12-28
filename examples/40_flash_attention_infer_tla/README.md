# FlashAttentionInferTla Example Readme

## 功能说明

- 算子功能：支持分页 KV cache、GQA/MQA 和 causal mask 的 Flash Attention 推理。功能与 [23_flash_attention_infer](../23_flash_attention_infer/README.md) 相同。
- 计算公式：

  $$
    \begin{aligned}
    O &= \mathrm{softmax}\left(\frac{QK^{\mathrm{T}}}{\sqrt{d}} + M\right) \times V
    \end{aligned}
  $$

  $Q$ 为查询矩阵，$K$、$V$ 为分页 KV cache。$d$ 为 `headDim`，$M$ 为掩码。各张量的 shape 见下表，掩码模式和头数约束见使用范围说明。

- 支持产品型号：Atlas A2系列产品、Atlas A3系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `query` | Input | `(qTokenNum, numHeads, headDim)` | `fp16 / bf16` | 查询矩阵，layout 支持 `RowMajor` |
| `keyCache` | Input | `(numBlocks, blockSize, kvHeads, headDim)` | `fp16 / bf16` | 分页 KV cache 的 K |
| `valueCache` | Input | `(numBlocks, blockSize, kvHeads, headDim)` | `fp16 / bf16` | 分页 KV cache 的 V |
| `blockTable` | Input | `(batch, ceil(kvSeqlen / blockSize))` | `int32` | 每个逻辑块对应的分页 KV cache 物理块号 |
| `qSeqLengths` | Input | `(batch,)` | `int64` | 逐 batch 的 Query 序列长度；`isVariedLen=0` 时均为 `qSeqlen` |
| `kvSeqLengths` | Input | `(batch,)` | `int64` | 逐 batch 的 KV 序列长度；`isVariedLen=0` 时均为 `kvSeqlen` |
| `mask` | Input | `(1024, 1024)` | `fp16 / bf16` | 上三角 causal 掩码，仅 `maskType=1` 时需要 |
| `output` | Output | `(qTokenNum, numHeads, headDim)` | `fp16 / bf16` | 注意力计算结果，layout 支持 `RowMajor` |

## 使用范围说明

样例使用 TLA（Tensor Level Abstraction）模板实现 Flash Attention 推理。启动时调用 `CanImplement` 校验参数，失败则退出。

支持范围：

- `batch`、`qSeqlen`、`kvSeqlen`、`numHeads`、`kvHeads` 均须大于 0。
- `numHeads` 须为 `kvHeads` 的正整数倍（`numHeads % kvHeads == 0`），且 `qSeqlen <= kvSeqlen`。
- `headDim`（`headSize` / `embeddingSize`）固定为 `128`，`blockSize` 固定为 `128`。
- `isVariedLen` 仅支持 `0`：各 batch 的 `qSeqlen`、`kvSeqlen` 相同，因此 `qTokenNum = batch * qSeqlen`，`numBlocks = batch * ceil(kvSeqlen / blockSize)`。
- `maskType` 仅支持 `0`（无 mask）和 `1`（causal mask）。
- `gen_data.py` 的 `cacheMode` 仅支持 `1`（Paged Attention）。
- `gen_data.py` 从 [-1, 1] 范围内均匀采样 `query`、`keyCache` 和 `valueCache`。扩大采样范围可能使绝对误差超过比较阈值。

## 代码组织

```text
40_flash_attention_infer_tla
├── README.md
├── README_en.md
├── gen_data.py  # 生成测试数据和 golden 结果
├── kernel_common.hpp  # 公共常量、tiling 数据结构与辅助函数
├── fai.cpp  # 参数解析、CanImplement 校验、Kernel 启动与结果比较
├── fai_kernel.cpp  # 基于 TLA 模板的 Flash Attention 推理 Kernel
├── fai_tiling.cpp  # Host 侧 tiling 计算
└── CMakeLists.txt
```

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
./40_flash_attention_infer_tla batch qSeqlen kvSeqlen numHeads kvHeads headSize isVariedLen maskType [--dtype DTYPE] [--datapath DATA_PATH] [--device DEVICE_ID]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `batch` | 无 | batch 大小 |
| `qSeqlen` | 无 | query 序列长度，须满足 `qSeqlen <= kvSeqlen` |
| `kvSeqlen` | 无 | key/value 序列长度 |
| `numHeads` | 无 | query 头数，须为 `kvHeads` 的正整数倍 |
| `kvHeads` | 无 | key/value 头数 |
| `headSize` | 无 | 头维度（`embeddingSize`），仅支持 `128` |
| `isVariedLen` | 无 | 是否使用变长序列，仅支持 `0` |
| `maskType` | 无 | mask 类型，`0` 表示无 mask，`1` 表示 causal mask |
| `--dtype` | `half` | 数据类型，`half` 表示 FP16，`bf16` 表示 BF16，须与 `gen_data.py` 的 `dtype` 一致 |
| `--datapath` | `../../examples/40_flash_attention_infer_tla/data` | 输入数据路径 |
| `--device` | `0` | 指定运行设备 ID |

生成测试数据：

```bash
python3 examples/40_flash_attention_infer_tla/gen_data.py batch qSeqlen kvSeqlen numHeads kvHeads headSize isVariedLen maskType dtype cacheMode
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `batch` | 无 | batch 大小 |
| `qSeqlen` | 无 | query 序列长度，须满足 `qSeqlen <= kvSeqlen` |
| `kvSeqlen` | 无 | key/value 序列长度 |
| `numHeads` | 无 | query 头数，须为 `kvHeads` 的正整数倍 |
| `kvHeads` | 无 | key/value 头数 |
| `headSize` | 无 | 头维度，仅支持 `128` |
| `isVariedLen` | 无 | 是否使用变长序列，仅支持 `0` |
| `maskType` | 无 | mask 类型，`0` 表示无 mask，`1` 表示 causal mask |
| `dtype` | 无 | 数据类型，`half` 表示 FP16，`bf16` 表示 BF16，须与可执行文件的 `--dtype` 一致 |
| `cacheMode` | 无 | 缓存模式，仅支持 `1`（Paged Attention） |

`gen_data.py` 校验 10 个位置参数的个数和取值。参数缺失、多余或取值无效时，脚本报错退出。

生成的文件位于样例目录的 `data/` 下。

```text
data/
├── q.bin  # 输入数据
├── k.bin  # 输入数据
├── v.bin  # 输入数据
├── block_table.bin  # 输入数据
├── q_seqlen.bin  # 输入数据
├── kv_seqlen.bin  # 输入数据
├── q_ntokens.bin  # 序列信息
├── kv_ntokens.bin  # 序列信息
├── dataext.bin  # 序列信息
├── mask.bin  # 掩码输入（仅 maskType=1 时生成）
├── golden.bin  # golden 数据
├── golden_gpu.bin  # golden 数据
├── golden_lse.bin  # golden 数据
└── golden_gpu_lse.bin  # golden 数据
```

### 执行示例

1. 进入项目根目录，编译样例代码生成相应的算子可执行文件。

    ```bash
    bash scripts/build.sh 40_flash_attention_infer_tla
    ```

2. 设置 `dtype` 后生成测试数据，再进入 `output/bin` 运行样例。示例使用 `bf16`，将 `dtype` 改为 `half` 可运行 FP16。

    ```bash
    dtype="bf16"
    python3 examples/40_flash_attention_infer_tla/gen_data.py 1 177 512 1 1 128 0 1 "$dtype" 1
    cd output/bin
    ./40_flash_attention_infer_tla 1 177 512 1 1 128 0 1 --dtype "$dtype" --device 0
    cd ../..
    ```

3. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    Compare success.
    ```

## 补充说明

编译步骤见 [CATLASS 快速上手](../../docs/zh/1_Practice/01_quick_start.md#编译执行)。

以下完整 shell 脚本默认使用 `bf16`，将 `dtype` 改为 `half` 可运行 FP16。

```bash
batch=1
qSeqlen=177
kvSeqlen=512
numHeads=1
kvHeads=1
headSize=128
isVariedLen=0
maskType=1
dtype="bf16"
cacheMode=1
device=0

function build() {
    rm -rf build
    rm -rf output
    bash scripts/build.sh 40_flash_attention_infer_tla
}

function gen_data() {
    python3 examples/40_flash_attention_infer_tla/gen_data.py $batch $qSeqlen $kvSeqlen $numHeads $kvHeads $headSize $isVariedLen $maskType "$dtype" $cacheMode
    echo "Data gen finished"
}

function run_kernel() {
    echo 'Case: B=' $batch ' qS=' $qSeqlen ' kvS=' $kvSeqlen ' qN=' $numHeads ' kvN=' $kvHeads ' D=' $headSize ' mask=' $maskType
    cd output/bin/
    ./40_flash_attention_infer_tla $batch $qSeqlen $kvSeqlen $numHeads $kvHeads $headSize $isVariedLen $maskType --device $device --dtype "$dtype"
}

build
gen_data
run_kernel
```
