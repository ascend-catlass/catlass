# FmhaBackward Example Readme

## 功能说明

- 算子功能：实现 Ascend 950 上的 FMHA（FlashAttentionScoreGrad）反向计算。输入 Q/K/V、前向输出 O、输出梯度 dO 与前向 log-sum-exp（LSE），输出 dQ/dK/dV，用于大模型训练与微调的反向传播。
- 计算公式：以单 batch、单 q head 为视角，记其对应的 KV head 为 $g$、映射到 $g$ 的 q head 集合为 $\mathcal{G}(g)$，$i$、$j$、$c$ 分别索引 query 行、key 行与 head 维：

  $$
    \begin{aligned}
    S_{i,j} &= \mathrm{scale}\,(Q_i K_j^{\top}) + M_{i,j}, \\
    P_{i,j} &= \exp(S_{i,j} - \mathrm{LSE}_i), \\
    D_i &= \sum_{c} dO_{i,c}\,O_{i,c}, \\
    dp_{i,j} &= \sum_{c} dO_{i,c}\,V_{j,c}, \\
    dS_{i,j} &= P_{i,j}\,(dp_{i,j} - D_i), \\
    dQ_i &= \mathrm{scale}\sum_{j} dS_{i,j}\,K_j, \\
    dK_j &= \mathrm{scale}\sum_{h \in \mathcal{G}(g)}\sum_{i} dS^{(h)}_{i,j}\,Q^{(h)}_i, \\
    dV_j &= \sum_{h \in \mathcal{G}(g)}\sum_{i} P^{(h)}_{i,j}\,dO^{(h)}_i.
    \end{aligned}
  $$

  其中 $S_q$、$S_{kv}$ 为当前 batch 的 query/key 行数，$H_q$、$H_{kv}$ 为 Q/KV 头数；形状中的 `D` 表示 head 维（`headsize`）。$Q$、$O$、$dO$、$dQ$ 的形状为 `[S_q, H_q, D]`，$K$、$V$、$dK$、$dV$ 的形状为 `[S_kv, H_kv, D]`，$LSE$ 的形状为 `[S_q, H_q]`；每个 (batch, head) 的 $S$、$P$、$dp$、$dS$ 形状为 `[S_q, S_kv]`，$D_i$ 是逐 (token, head) 的标量。$M$ 为 mask：无 mask 时为 0，causal 时取 `mask_min_value`（默认 `-40000`）。

  $P$ 与 $dS$ 在进入 Cube 矩阵乘前按输入 dtype（`half`/`bf16`）量化：$P$ 供 $dV$，$dS$ 供 $dQ$ 与 $dK$。$dS$ 不携带 `scale`，避免近零值在低精度下进入次正规区而放大相对误差。

  其中 $dQ$、$dK$、$dV$ 是 merged Post 之后的最终梯度：$dQ$、$dK$ 的 `scale` 在 merged Post 中乘在 fp32 部分和上（$dK$ 在 GQA 归约之后乘），workspace 中 merged Post 之前的量只是未缩放部分和，不是最终梯度。$D_i$ 由 PreD 预核一次算完。

- 支持产品型号：Ascend 950PR&950DT系列产品（`CATLASS_ARCH=3510`）。

## 代码组织

样例侧文件与职责如下：

```text
105_ascend950_fmha_backward/
├── CMakeLists.txt              # 编译目标：105_ascend950_fmha_backward
├── README.md                   # 中文说明
├── README_en.md                # 英文说明
├── fab.cpp                     # host：读数据、host padding、workspace/tiling、三次 launch、golden 比对
├── fab_data_io.h               # host：shape_info.json 解析与 bin 读取
├── fab_tiling.h                # host tiling：任务切分、min-max 分核、派发方式、确定性 tiling
├── fab_tiling_data.h           # host/device 共享的 tiling 结构
├── fab_kernel.hpp              # kernel：Ascend950FAGBackward 主核、PreD/PreLse、merged Post、跨核同步
├── fab_kernel_common.hpp       # kernel 公共件：参数结构、L1/UB 布局
├── fab_kernel_pool.hpp         # kernel 缓冲池：槽位与事件旗账本
├── gen_data.py                 # 数据脚本：生成输入与 golden，写 shape_info.json
└── ascend950_fmha_bwd.md       # 设计文档：数据流、调度、同步与验证口径
```

## 使用范围说明

### 支持范围

- 阶段：仅反向；不含 forward 与 generation。
- mask：无 mask 与左上对齐 causal（`FAB_BAND_LEFT_UP_CAUSAL`）；不含滑动窗口、document mask、加性 mask 与 ALiBi。
- 变体：MHA（`qHeads == kvHeads`）与 MQA/GQA（`kvHeads < qHeads`，`qHeads % kvHeads == 0`）。`kvHeads == 1` 且 `qHeads ∈ {1, 8, 16}` 是测试覆盖口径（1:1、8:1、16:1）；其它合法组合可运行，但不在测试覆盖内。不含 MLA。
- dtype：`half` / `bf16`，不含 `fp8` / `int8`。
- headSize：64 / 128 / 192 / 256；Q/K 与 V 共用同一 head 维（`D_qk == D_v`）。
- 序列：定长（各 batch 等长）与 varlen（`cu_seqlens`，长度 `batch + 1`）；不含 paged KV。
- softmax：标准 `scale = 1/√D`，由 `shape_info.json` 的 `scale` 字段给出；不含 softcapping、attention sinks 与 dropout。
- 确定性：启用 `--deterministic` 后 dQ/dK/dV 逐位可复现，默认关闭。
- 注意力形态：自注意力（`q == k`），要求 `total_q == total_kv` 且 `cu_seqlens_q.bin` 与 `cu_seqlens_kv.bin` 逐项相等。

上述约束中，下列各项由 host 在读取 `shape_info.json` 之后、任何分配与 launch 之前校验，不满足时显式报错并以 exit 1 退出：

- 自注意力：`total_q == total_kv`，且 `cu_seqlens_q` 与 `cu_seqlens_kv` 逐项相等；
- 头数：`qHeads > 0`、`0 < kvHeads <= qHeads`、`qHeads % kvHeads == 0`；
- dtype：`dtype` 只能是 `half` 或 `bf16`（字段缺失或其它取值直接拒绝）；
- headSize：`headsize` 只能是 `64` / `128` / `192` / `256`（kernel 只实例化这四个模板）。

序列长度本身不是 host 拒绝条件：host 按每段 `seqlen` 补齐到 128 的倍数后运行，任意正整数序列长度均可运行。

## 样例参数说明

张量采用 packed TND 布局：token 轴把各 batch 的序列首尾相接，`cu_seqlens` 标出边界。

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `Q` | Input | `[total_q, qHeads, D]` | `fp16/bf16` | Query |
| `K` | Input | `[total_kv, kvHeads, D]` | `fp16/bf16` | Key |
| `V` | Input | `[total_kv, kvHeads, D]` | `fp16/bf16` | Value |
| `O` | Input | `[total_q, qHeads, D]` | `fp16/bf16` | 前向输出，参与 `D = rowsum(dO * O)` |
| `dO` | Input | `[total_q, qHeads, D]` | `fp16/bf16` | 输出梯度 |
| `LSE` | Input | `[total_q, qHeads]` | `fp32` | 前向 log-sum-exp，kernel 用它重算 P |
| `cu_seqlens_q` | Input | `[batch + 1]` | `int64` | Q 侧前缀和，首元素为 0 |
| `cu_seqlens_kv` | Input | `[batch + 1]` | `int64` | KV 侧前缀和；当前要求与 Q 侧逐项相等 |
| `dQ` | Output | `[total_q, qHeads, D]` | `fp16/bf16` | Q 梯度，merged Post 后已乘 `scale` |
| `dK` | Output | `[total_kv, kvHeads, D]` | `fp16/bf16` | K 梯度，GQA 归约后乘 `scale` |
| `dV` | Output | `[total_kv, kvHeads, D]` | `fp16/bf16` | V 梯度，不乘 `scale` |

## 使用示例

以下命令均在仓库根目录执行。

### 命令行参数

```bash
./output/bin/105_ascend950_fmha_backward <data_dir> [--device N] [--core-num N] [--no-verify]
                                        [--cases-file LIST] [--deterministic]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `<data_dir>` | 必选 | 输入数据目录，包含 `shape_info.json` 与输入 / golden bin |
| `--device N` | `0` | 运行设备 ID |
| `--core-num N` | `0` | 使用的核数；`0` 表示使用平台 AIC 核数 |
| `--no-verify` | 关 | 跳过 golden 比对 |
| `--cases-file LIST` | 空 | 批量运行；每行一个 `<data_dir>`，空行与 `#` 开头的行跳过 |
| `--deterministic` | 关 | 确定性 tiling，dQ/dK/dV 逐位可复现 |

数据由随样例提供的 [gen_data.py](./gen_data.py) 生成，通用命令如下：

```bash
python3 examples/105_ascend950_fmha_backward/gen_data.py <batch> <seqlen_list> <num_heads> <kv_heads> <head_size> <mask> <dtype> [data_dir]
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `<batch>` | 必选 | batch 大小，即序列条数 |
| `<seqlen_list>` | 必选 | 逗号分隔的各 batch 序列长度；单个值广播到每个 batch |
| `<num_heads>` | 必选 | Q 头数 `qHeads` |
| `<kv_heads>` | 必选 | KV 头数 `kvHeads`；要求 `0 < kvHeads <= num_heads` 且 `num_heads % kv_heads == 0` |
| `<head_size>` | 必选 | head 维 `D`，取 64 / 128 / 192 / 256 |
| `<mask>` | 必选 | `0` 为无 mask，`1` 为左上对齐 causal |
| `<dtype>` | 必选 | `half` 或 `bf16` |
| `[data_dir]` | 样例目录下的 `data/` | 输出目录，写入 `shape_info.json` 与输入 / golden bin |

### 执行示例

1. 编译样例代码，生成算子可执行文件。

    ```bash
    source /usr/local/Ascend/cann/set_env.sh
    bash scripts/build.sh 105_ascend950_fmha_backward -DCATLASS_ARCH=3510
    ```

    产物为 `output/bin/105_ascend950_fmha_backward`。

2. 生成数据并运行。生成命令会在 `examples/105_ascend950_fmha_backward/data` 新建数据目录（已存在时覆盖同名文件），该目录同时作为执行命令的 `<data_dir>`。

    ```bash
    python3 examples/105_ascend950_fmha_backward/gen_data.py 2 256,128 8 1 128 1 half examples/105_ascend950_fmha_backward/data
    ./output/bin/105_ascend950_fmha_backward examples/105_ascend950_fmha_backward/data --device 0
    ```

3. 核对输出。精度比对通过时回显：

    ```text
    [verify] RESULT: PASS
    ```

    若 golden 三件套缺失或尺寸不符，回显 `[verify] RESULT: SKIP` 并列出缺失项；任一元素超出容差则回显 `[verify] RESULT: FAIL`。`--no-verify` 跳过比对。

## 补充说明

### 数据文件与 golden 映射

`<data_dir>` 由 `gen_data.py` 生成，包含元信息与下列 bin：

| 文件 | shape | dtype | 说明 |
| --- | --- | --- | --- |
| `shape_info.json` | — | — | 元信息 |
| `q.bin` | `[total_q, qHeads, D]` | `fp16/bf16` | Q |
| `k.bin` / `v.bin` | `[total_kv, kvHeads, D]` | `fp16/bf16` | K / V |
| `o.bin` | `[total_q, qHeads, D]` | `fp16/bf16` | 前向输出 O |
| `d_o.bin` | `[total_q, qHeads, D]` | `fp16/bf16` | 输出梯度 dO |
| `lse.bin` | `[total_q, qHeads]` | `fp32` | 前向 log-sum-exp |
| `cu_seqlens_q.bin` / `cu_seqlens_kv.bin` | `[batch + 1]` | `int64` | 前缀和 |
| `golden_dq.bin` | `[total_q, qHeads, D]` | `fp16/bf16` | dQ 参考结果 |
| `golden_dk.bin` / `golden_dv.bin` | `[total_kv, kvHeads, D]` | `fp16/bf16` | dK / dV 参考结果 |

`shape_info.json` 记录 `batch`、`seqlens`、`total_q`、`total_kv`、`headsize`、`qheadnum`、`kvheadnum`、`gqa`、`dtype`、`mask`、`cu_seqlens`、`scale` 与 `mask_min_value`；host 与 golden 以其中的 `scale` 为准。

### 库路径 Block 组件与既有 FAG 对照

样例不维护 Block 私有副本。Block 级 MM 组件位于库路径 `include/catlass/gemm/block/`：`BlockMmadFAGQK950` 计算 $S = Q @ K^{\top}$，`BlockMmadFAGPV950` 计算 $dp = dO @ V^{\top}$，`BlockMmadFAGDQ950` 计算 $dQ = dS @ K$，`BlockMmadFAGKV950` 计算 dK/dV；headSize 64 的 MM2 另走 `BlockMmadFAGQKSched950` 分步调度，事件与槽位 id 由 `FAG950` 事件表统一。四个组件由 `include/catlass/gemm/dispatch_policy.hpp` 中的 `MmadFAGQK950` / `MmadFAGPV950` / `MmadFAGDQ950` / `MmadFAGKV950` 选择。

仓库既有的 `block_mmad_fag_dqkv.hpp` / `block_mmad_fag_sdp.hpp`（`BlockMmadFAG` / `BlockMmadFagSdp`，`MmadAtlasA2FagdQKV` / `MmadAtlasA2FagSdp`）面向 Atlas A2，使用 A2 的 FIX/M/CrossCore 事件表与 L0C 用法；Ascend 950 的事件 id、L0C 槽位与跨核 mode 与 A2 不兼容，因此本样例另立 `BlockMmadFAG*950` 家族并自建 `FAG950` 事件表。两者在语义上同为 FAG 的 Block 级 MM 组件，但不能互相替换。

### 设计文档

算子设计、调度、同步点与验证口径见 [ascend950_fmha_bwd.md](./ascend950_fmha_bwd.md)。
