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

  其中 $S_q$、$S_{kv}$ 为当前 batch 的 query/key 行数，$H_q$、$H_{kv}$ 为 Q/KV 头数；形状中的 `D` 表示 head 维（`headsize`）。$Q$、$O$、$dO$、$dQ$ 的形状为 `(S_q, H_q, D)`，$K$、$V$、$dK$、$dV$ 的形状为 `(S_kv, H_kv, D)`，$LSE$ 的形状为 `(S_q, H_q)`；每个 (batch, head) 的 $S$、$P$、$dp$、$dS$ 形状为 `(S_q, S_kv)`，$D_i$ 是逐 (token, head) 的标量。$M$ 为 mask：无 mask 时为 0，causal 时取 `mask_min_value`（默认 `-40000`）。

- 支持产品型号：Ascend 950PR&950DT系列产品

## 样例参数说明

张量采用 packed TND 布局：token 轴把各 batch 的序列首尾相接，`cu_seqlens` 标出边界。

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `Q` | Input | `(total_q, qHeads, D)` | `fp16 / bf16` | Query 输入张量，packed TND 布局 |
| `K` | Input | `(total_kv, kvHeads, D)` | `fp16 / bf16` | Key 输入张量，packed TND 布局，数据类型与 `Q` 一致 |
| `V` | Input | `(total_kv, kvHeads, D)` | `fp16 / bf16` | Value 输入张量，packed TND 布局，数据类型与 `Q` 一致 |
| `O` | Input | `(total_q, qHeads, D)` | `fp16 / bf16` | 前向输出，参与 `D = rowsum(dO * O)`，packed TND 布局，数据类型与 `Q` 一致 |
| `dO` | Input | `(total_q, qHeads, D)` | `fp16 / bf16` | 输出梯度，packed TND 布局，数据类型与 `Q` 一致 |
| `LSE` | Input | `(total_q, qHeads)` | `fp32` | 前向 log-sum-exp，kernel 用它重算 P |
| `cu_seqlens_q` | Input | `(batch + 1)` | `int64` | Q 侧前缀和，首元素为 0 |
| `cu_seqlens_kv` | Input | `(batch + 1)` | `int64` | KV 侧前缀和；当前要求与 Q 侧逐项相等 |
| `dQ` | Output | `(total_q, qHeads, D)` | `fp16 / bf16` | Q 梯度输出，merged Post 后已乘 `scale`，packed TND 布局，数据类型与 `Q` 一致 |
| `dK` | Output | `(total_kv, kvHeads, D)` | `fp16 / bf16` | K 梯度输出，GQA 归约后乘 `scale`，packed TND 布局，数据类型与 `Q` 一致 |
| `dV` | Output | `(total_kv, kvHeads, D)` | `fp16 / bf16` | V 梯度输出，不乘 `scale`，packed TND 布局，数据类型与 `Q` 一致 |

## 使用范围说明

本样例为 Ascend 950 上的 FMHA（FlashAttentionScoreGrad）反向传播算子样例，采用 packed TND 布局，支持定长与变长自注意力反向计算；相对 `00_basic_matmul` 扩展了变长序列、GQA/MQA 与 causal 掩码能力，不包含前向计算与 generation。

支持范围：

- 阶段：仅反向；不含 forward 与 generation。
- mask：无 mask 与左上对齐 causal（`FAB_BAND_LEFT_UP_CAUSAL`）；不含滑动窗口、document mask、加性 mask 与 ALiBi。
- 变体：MHA（`qHeads == kvHeads`）与 MQA/GQA（`kvHeads < qHeads` 且 `qHeads % kvHeads == 0`）。当前测试覆盖 `kvHeads == 1` 且 `qHeads` 为 1 / 8 / 16（1:1、8:1、16:1）；其它合法组合可运行，但不在当前覆盖内。不含 MLA。
- headSize：64 / 128 / 192 / 256；Q/K 与 V 共用同一 head 维（`D_qk == D_v`）。
- 序列：定长（各 batch 等长）与 varlen（`cu_seqlens`，长度 `batch + 1`）；不含 paged KV。
- softmax：标准 `scale = 1 / sqrt(D)`，由 `shape_info.json` 的 `scale` 字段给出；不含 softcapping、attention sinks 与 dropout。
- 确定性：启用 `--deterministic` 后 dQ/dK/dV 逐位可复现，默认关闭。
- 注意力形态：自注意力（`q == k`），要求 `total_q == total_kv` 且 `cu_seqlens_q.bin` 与 `cu_seqlens_kv.bin` 逐项相等。
- 序列长度：host 按每段 `seqlen` 补齐到 128 的倍数后运行，任意正整数长度可用；空段会被拒绝。
- 输入校验：host 在读取 `shape_info.json` 之后、任何分配与 launch 之前校验 `batch` / `total_q` / `total_kv` 大于 0、自注意力形态、头数（`qHeads > 0`、`0 < kvHeads <= qHeads`、`qHeads % kvHeads == 0`）、`dtype`、`headsize` 与 `cu_seqlens`（`cu_seqlens_q.bin` / `cu_seqlens_kv.bin` 与 `shape_info.json` 的 `cu_seqlens` 一致，长度 `batch + 1`、首项为 0、末项等于 total、逐段严格递增）；不满足时显式报错并以 exit 1 退出。

## 代码组织

样例侧文件与职责如下：

```text
105_ascend950_fmha_backward
├── CMakeLists.txt
├── README.md
├── README_en.md                # 英文说明
├── ascend950_fmha_bwd.md       # 设计文档：数据流、调度、同步与验证口径
├── fab.cpp                     # host：读数据、host padding、workspace/tiling、三次 launch、golden 比对
├── fab_data_io.h               # host：shape_info.json 解析与 bin 读取
├── fab_tiling.h                # host tiling：任务切分、min-max 分核、派发方式、确定性 tiling
├── fab_tiling_data.h           # host/device 共享的 tiling 结构
├── fab_kernel.hpp              # kernel：Ascend950FAGBackward 主核、PreD/PreLse、merged Post、跨核同步
├── fab_kernel_common.hpp       # kernel 公共件：参数结构、L1/UB 布局
├── fab_kernel_pool.hpp         # kernel 缓冲池：槽位与事件旗账本
└── gen_data.py                 # 数据脚本：生成输入与 golden，写 shape_info.json
```

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
105_ascend950_fmha_backward <data_dir> [--device N] [--core-num N] [--no-verify] [--cases-file LIST] [--deterministic]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `<data_dir>` | 无 | 输入数据目录，包含 `shape_info.json` 与输入 / golden bin |
| `--device` | `0` | 指定运行设备 ID |
| `--core-num` | 自动 | 省略时请求设备的 AIC 核数。显式指定时须传入正整数，传入 `0` 会报错。传给 tiling 的核数取请求核数、设备 AIC 核数和 `FAB_MAX_CORE_NUM`（64）中的最小值。 |
| `--no-verify` | 关 | 跳过 golden 比对 |
| `--cases-file` | 空 | 批量运行；每行一个 `<data_dir>`，空行与 `#` 开头的行跳过 |
| `--deterministic` | 关 | 确定性 tiling，dQ/dK/dV 逐位可复现 |

数据由随样例提供的 [gen_data.py](./gen_data.py) 生成。生成测试数据命令行如下：

```bash
python3 examples/105_ascend950_fmha_backward/gen_data.py <batch> <seqlen_list> <num_heads> <kv_heads> <head_size> <mask> <dtype> [data_dir]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `<batch>` | 无 | batch 大小，即序列条数，须大于 0 |
| `<seqlen_list>` | 无 | 逗号分隔的各 batch 序列长度；单个值广播到每个 batch，每段长度须大于 0 |
| `<num_heads>` | 无 | Q 头数 `qHeads` |
| `<kv_heads>` | 无 | KV 头数 `kvHeads`；要求 `0 < kvHeads <= num_heads` 且 `num_heads % kv_heads == 0` |
| `<head_size>` | 无 | head 维 `D`，取 64 / 128 / 192 / 256 |
| `<mask>` | 无 | `0` 为无 mask，`1` 为左上对齐 causal |
| `<dtype>` | 无 | `half` 或 `bf16` |
| `[data_dir]` | 样例目录下的 `data/` | 输出目录，写入 `shape_info.json` 与输入 / golden bin |

### 执行示例

1. 进入项目根目录，加载 CANN 环境，编译样例代码生成相应的算子可执行文件。

    ```bash
    source /path/to/cann/set_env.sh
    bash scripts/build.sh 105_ascend950_fmha_backward -DCATLASS_ARCH=3510
    ```

    产物为 `output/bin/105_ascend950_fmha_backward`。

2. 生成测试数据，并切换到可执行文件的编译目录 `output/bin` 执行算子样例程序。生成命令会在 `examples/105_ascend950_fmha_backward/data` 新建数据目录（已存在时覆盖同名文件）。

    ```bash
    python3 examples/105_ascend950_fmha_backward/gen_data.py 2 256,128 8 1 128 1 half examples/105_ascend950_fmha_backward/data
    cd output/bin
    ./105_ascend950_fmha_backward ../../examples/105_ascend950_fmha_backward/data --device 0
    ```

3. 核对输出。精度比对通过时回显：

    ```text
    [verify] RESULT: PASS
    ```

    若 golden 三件套缺失或尺寸不符，回显 `[verify] RESULT: SKIP` 并列出缺失项；任一元素超出容差则回显 `[verify] RESULT: FAIL`。`--no-verify` 跳过比对。

## 补充说明

### 实现细节

- 样例仅走浮点注意力反向路径，不包含 `fp8` / `int8` 量化。
- $P$ 与 $dS$ 在进入 Cube 矩阵乘前按输入 dtype（`fp16` / `bf16`）量化：$P$ 供 $dV$，$dS$ 供 $dQ$ 与 $dK$。$dS$ 不携带 `scale`，避免近零值在低精度下进入次正规区而放大相对误差。
- $dQ$、$dK$、$dV$ 是 merged Post 之后的最终梯度：$dQ$、$dK$ 的 `scale` 在 merged Post 中乘在 fp32 部分和上（$dK$ 在 GQA 归约之后乘），workspace 中 merged Post 之前的量只是未缩放部分和，不是最终梯度。$D_i$ 由 PreD 预核一次算完。

### 数据文件与 golden 映射

`<data_dir>` 由 `gen_data.py` 生成，包含元信息与下列 bin：

| 文件 | shape | dtype | 说明 |
| --- | --- | --- | --- |
| `shape_info.json` | — | — | 元信息 |
| `q.bin` | `(total_q, qHeads, D)` | `fp16 / bf16` | Q |
| `k.bin` / `v.bin` | `(total_kv, kvHeads, D)` | `fp16 / bf16` | K / V |
| `o.bin` | `(total_q, qHeads, D)` | `fp16 / bf16` | 前向输出 O |
| `d_o.bin` | `(total_q, qHeads, D)` | `fp16 / bf16` | 输出梯度 dO |
| `lse.bin` | `(total_q, qHeads)` | `fp32` | 前向 log-sum-exp |
| `cu_seqlens_q.bin` / `cu_seqlens_kv.bin` | `(batch + 1)` | `int64` | 前缀和 |
| `golden_dq.bin` | `(total_q, qHeads, D)` | `fp16 / bf16` | dQ 参考结果 |
| `golden_dk.bin` / `golden_dv.bin` | `(total_kv, kvHeads, D)` | `fp16 / bf16` | dK / dV 参考结果 |

`shape_info.json` 记录 `batch`、`seqlens`、`total_q`、`total_kv`、`headsize`、`qheadnum`、`kvheadnum`、`gqa`、`dtype`、`mask`、`cu_seqlens`、`scale` 与 `mask_min_value`；host 与 golden 以其中的 `scale` 为准。

### 库路径 Block 组件与既有 FAG 对照

样例不维护 Block 私有副本。Block 级 MM 组件位于库路径 `include/catlass/gemm/block/`：`BlockMmadFAGQK950` 计算 $S = Q @ K^{\top}$，`BlockMmadFAGPV950` 计算 $dp = dO @ V^{\top}$，`BlockMmadFAGDQ950` 计算 $dQ = dS @ K$，`BlockMmadFAGKV950` 计算 dK/dV；headSize 64 的 MM2 另走 `BlockMmadFAGQKSched950` 分步调度，事件与槽位 id 由 `FAG950` 事件表统一。四个组件由 `include/catlass/gemm/dispatch_policy.hpp` 中的 `MmadFAGQK950` / `MmadFAGPV950` / `MmadFAGDQ950` / `MmadFAGKV950` 选择。

仓库既有的 `block_mmad_fag_dqkv.hpp` / `block_mmad_fag_sdp.hpp`（`BlockMmadFAG` / `BlockMmadFagSdp`，`MmadAtlasA2FagdQKV` / `MmadAtlasA2FagSdp`）面向 Atlas A2，使用 A2 的 FIX/M/CrossCore 事件表与 L0C 用法；Ascend 950 的事件 id、L0C 槽位与跨核 mode 与 A2 不兼容，因此本样例另立 `BlockMmadFAG*950` 家族并自建 `FAG950` 事件表。两者在语义上同为 FAG 的 Block 级 MM 组件，但不能互相替换。

### 设计文档

算子设计、调度、同步点与验证口径见 [ascend950_fmha_bwd.md](./ascend950_fmha_bwd.md)。
