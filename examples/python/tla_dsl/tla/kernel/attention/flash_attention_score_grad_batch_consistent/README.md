# FlashAttentionScoreGradBatchConsistent Example Readme

## 功能说明

- 算子功能：基于 CATLASS Python（`catlass.tla`）实现的 Ascend 950DT Flash Attention 反向算子
  （单次 launch）。给定前向张量、上游梯度与前向统计量，返回 dQ、dK、dV；输出与 batch 划分
  方式无关（batch consistent）。
- 计算公式：设 `S = scale_value · (QKᵀ)`，`P = exp(S − softmax_max) / softmax_sum`，
  `O = P·V`，`D_i = rowsum(dO_i ⊙ O_i)`，则

  $$
  \begin{aligned}
  dP &= dO\, V^{\top} \\
  dS &= P \odot (dP - D) \\
  dQ &= scale\_value \cdot \mathrm{IO}(dS)\, K \\
  dK &= scale\_value \cdot \sum_{\text{query}} \mathrm{IO}(dS)^{\top} Q \\
  dV &= \sum_{\text{query}} \mathrm{IO}(P)^{\top} dO
  \end{aligned}
  $$

  其中 `IO(·)` 表示进入 MM3/4/5 前把 P 与未缩放 dS cast 到输入/输出 dtype；矩阵乘在 FP32 中
  累加，写回输出 dtype 时只舍入一次。dQ/dK 的 `scale_value` 在完整 FP32 和之后各乘一次；
  dV 不乘。FP32 累加是精度实现，不等于精确实数求和。

### Mask 模式

- `sparse_mode=0`：no mask，`atten_mask=None`，前向/反向均不附加掩码。
- `sparse_mode=3`：right-down causal，保留 `j <= i + (Sk − Sq)` 的位置；`atten_mask` 为
  `2048×2048` 的 bool/uint8 上三角矩阵（`torch.ones(2048,2048).triu_(1)` 语义）。反向按下标生成掩码，传入张量仅用于接口兼容和形状、类型校验，
  不读取其元素，也不支持自定义掩码。
- 反向必须使用**与其掩码一致的因果前向**得到的 `attention_in` / `softmax_max` /
  `softmax_sum`，不能把 no-mask 的前向统计量再在反向加掩码。

### Batch 一致性

本样例保证 batch 一致性：同一份数据，无论整批运行还是按样本拆分运行，dQ/dK/dV 逐位一致。

1. 属主由 `(batch, kv_head, kv_shard, q_shard)` 唯一确定。`P` 为 KV 分片数，`R` 为 Q 分片数，
   P/R 只依赖单样本逻辑形状，Q 分片使用固定逻辑并行目标 32；batch 大小、batch 内位置及
   设备核数不改变分片。实际 Cube 核数仅决定工作包的物理分配。固定分片保持跨设备相同的
   归约分组，但跨设备逐位一致仍需核对计算行为，不能仅凭分片相同保证。
2. 每个 KV 分片写私有 FP32 dQ slice；POST 按 KV shard 升序归约，dK/dV 在 R>1 时按固定
   q_shard 升序归约。累加树不随 batch 组成变化。
3. 命令行样例把整批的前向数据按样本切片后重新调用 `run()`，与整批结果按 int16 位比较
   （含 ±0），不重新计算前向统计量。

### 单 kernel 调度

实现只声明一个 `@tla.kernel`，每次 `run()` 只 launch 一次。裁剪与属主映射通过编译期参数
特化，PRE、主流水和 POST 共用一份实现：

- dense：保留完整 Q/KV 遍历和属主 grid-stride 分配，不执行 causal 空 partial 清零。
- causal：跳过完全遮蔽的块。PRE 为无贡献的梯度分片写零，每个参与清零的 AIV 只初始化一次片上零块，
  后续写零复用同一零块。
- 非方形 causal 使用固定 grid-stride 分配。方形 causal 在 `T > 32` 且属主组为偶数时加细 Q 分片，
  并使用镜像属主配对；其余方形使用原分片。这里 `T = G * ceil(Sq/128)`，`G = N1/N2`，
  32 是固定的逻辑并行目标。
- 全可见的 causal 满块走无掩码 SIMD；跨越掩码边界的满 Q 块用 `update_mask`，
  Q 尾块按有效范围计算。

各路径均保留 right-down mask 语义，每个属主内部的贡献顺序及 POST 归并顺序固定。
调度不使用持久 NPU 映射表或映射缓存。

### 主流水与归并

Cube 的 `mm_12` 为当前任务计算 QKᵀ 和 dOVᵀ。`mm345` 消费上一项任务，计算 dQ、dK、dV，
并在当前 KV 块的最后一项 Q 任务结束时写回 dK 和 dV。两个模块在同一次 kernel launch 中运行。
相邻 KV 块之间连续推进任务：下一块的 MM1/2 可以先于上一块最后一次 MM3/4/5 发出，
只在一个属主的任务链末尾收尾；跨块延续流水不改变梯度的属主或累加顺序。

K/V 使用两槽缓冲。每槽在对应的最后一次片上读取完成后才允许覆盖；输入、分数与输出
缓冲分别等待自己的可读或可写信号。Cube 与 Vector 使用 mode 2 信号交接。
MAIN 到 POST 的全局同步保留，以保证所有私有梯度已经写入工作区。

POST 对 dQ 及 `R > 1` 的 dK/dV 按 64 行分块归并。`R = 1` 时，dK/dV 在 Cube 累加后由
FIX 转换并直接写入输出，dK 在写出时乘 `scale_value`。dK/dV 无需经过完整的 FP32 工作区再由
POST 搬运和转换。流水的预取和缓冲复用不改变同一路径内的浮点归并顺序。

## 样例参数说明

```python
dq, dk, dv, empty, empty = flash_attention_score_grad_batch_consistent.run(
    query, key, value, dy, head_num, input_layout,
    softmax_max=..., softmax_sum=..., attention_in=...,
    atten_mask=..., scale_value=..., keep_prob=1.0, sparse_mode=...,
)
```

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `query` | Input | BNSD `(B, N1, Sq, D)` / BSND `(B, Sq, N1, D)` | `float16/bfloat16` | Q 序列 |
| `key` | Input | BNSD `(B, N2, Sk, D)` / BSND `(B, Sk, N2, D)` | 同 `query` | K 序列；`N1` 须被 `N2` 整除 |
| `value` | Input | 同 `key` | 同 `query` | V 序列 |
| `dy` | Input | 同 `query` | 同 `query` | 上游梯度 dO |
| `head_num` | Input | 标量 | `int` | `N1` |
| `input_layout` | Input | 标量 | `str` | `"BNSD"` 或 `"BSND"` |
| `softmax_max` | Input | `(B, N1, Sq, 8)` | `float32` | 前向 softmax max；统计量布局固定，不随 `input_layout` 改变，须与 query 同设备 |
| `softmax_sum` | Input | 同 `softmax_max` | `float32` | 前向 softmax sum |
| `attention_in` | Input | 同 `query` | 同 `query` | 前向输出 O |
| `atten_mask` | Input | `(2048, 2048)` | `bool/uint8` | 仅 `sparse_mode=3` 必填，张量元素不参与计算 |
| `scale_value` | Input | 标量 | `float` | 默认 `1.0`。前向使用自定义 `scale` 时，传入相同的值。 |
| `sparse_mode` | Input | 标量 | `int` | `0` 或 `3` |
| `keep_prob` | Input | 标量 | `float` | 必须为 1.0（不支持 dropout） |
| `dq` | Output | 同 `query` | 同 `query` | Q 梯度 |
| `dk` | Output | 同 `key` | 同 `key` | K 梯度 |
| `dv` | Output | 同 `value` | 同 `value` | V 梯度 |
| `empty`, `empty` | Output | `(0,)` | 同 `query` | 与官方五输出 ABI 对齐的空张量 |

shape 中各简写含义：

| 简写 | 含义 | 对应命令行参数 |
| --- | --- | --- |
| `B` | batch 数 | `--batch` |
| `Sq` | Q 序列长度 | `--qseqlen` |
| `Sk` | KV 序列长度 | `--kvseqlen` |
| `N1` | Q 头数 | `--headnum` |
| `N2` | KV 头数 | `--kvheadnum` |
| `D` | 头维度，16 的倍数且最大 128 | `--headdim` |

## 使用范围说明

- 硬件：Ascend 950DT。
- dtype：`float16` 与 `bfloat16`。分数矩阵 S、dP、向量计算与累加均以 FP32 进行；`P` 与未缩放
  `dS` 在进入后续矩阵乘（MM3/4/5）前 cast 到输入/输出 dtype；`softmax_max/softmax_sum` 为 FP32。
- 布局：仅 BNSD 与 BSND（不支持 BSH/TND）。
- 头维度：`D <= 128` 且为 16 的倍数；`D < 128` 时 host 自动零填充到 128 执行，返回前切片回
  原维度；`D > 128` 抛 `NotImplementedError`。
- 分组：`N1` 必须是 `N2` 的整数倍（g=1 为 MHA，g>1 为 GQA，`N2=1` 即 MQA）。
- 掩码：仅 no mask 与 right-down causal（`sparse_mode=0/3`）；不支持 `atten_mask` 的
  `sparse_mode=1` 与 left-up causal `2`。
- 序列：支持方形与非方形（Sq≠Sk），尾块按逻辑有效行访问。
- 不支持：pse/padding_mask/softmax_in/prefix/sink、dropout、非 dense 累积长度；显式报错。

## 使用示例

### 调用示例

CATLASS Python 环境搭建见 [TLA 样例说明](../../../../README.md)。在 CATLASS 仓库根目录执行。
同一设备上的相同形状、dtype、布局和掩码配置复用进程内编译产物。
每次发射传入当次的 `scale_value`，改变该值仍可复用产物。缓存只保存编译产物。

```python
import torch
import torch_npu  # noqa: F401
import sys

sys.path.append("examples/python/tla_dsl/tla/kernel/attention"
                "/flash_attention_score_grad_batch_consistent")
import flash_attention_score_grad_batch_consistent as fa_grad

b, sq, sk, n1, n2, d = 2, 333, 777, 8, 2, 128
q = torch.randn(b, n1, sq, d, dtype=torch.bfloat16, device="npu:0")
k = torch.randn(b, n2, sk, d, dtype=torch.bfloat16, device="npu:0")
v = torch.randn(b, n2, sk, d, dtype=torch.bfloat16, device="npu:0")
dy = torch.randn(b, n1, sq, d, dtype=torch.bfloat16, device="npu:0")
scale = d ** -0.5

out, smax, ssum, *_ = torch_npu.npu_fusion_attention(
    q, k, v, n1, "BNSD", scale=scale, sparse_mode=0)
dq, dk, dv, _, _ = fa_grad.run(
    q, k, v, dy, n1, "BNSD",
    softmax_max=smax, softmax_sum=ssum, attention_in=out,
    scale_value=scale, keep_prob=1.0, sparse_mode=0)
print(dq.shape, dk.shape, dv.shape)
```

### 命令行参数

```text
flash_attention_score_grad_batch_consistent.py [-h] [--device DEVICE]
                                               [--dtype {fp16,bf16}]
                                               [--batch BATCH]
                                               [--qseqlen QSEQLEN]
                                               [--kvseqlen KVSEQLEN]
                                               [--headnum HEADNUM]
                                               [--kvheadnum KVHEADNUM]
                                               [--headdim HEADDIM]
                                               [--layout {BNSD,BSND}]
                                               [--sparse {0,3}] [--seed SEED]
                                               [--skip-batch-check]
                                               [--compile-only]
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--device` | `0` | NPU 设备号 |
| `--dtype` | `bf16` | 输入/输出数据类型：`fp16` 或 `bf16` |
| `--batch` | `2` | batch 数 |
| `--qseqlen` | `333` | Q 序列长度 |
| `--kvseqlen` | `777` | KV 序列长度 |
| `--headnum` | `8` | Q 头数，须被 `--kvheadnum` 整除 |
| `--kvheadnum` | `2` | KV 头数 |
| `--headdim` | `128` | 头维度，16 的倍数且 ≤128 |
| `--layout` | `BNSD` | 输入布局：`BNSD` 或 `BSND` |
| `--sparse` | `0` | `0` no mask；`3` right-down causal |
| `--seed` | `0` | 随机种子 |
| `--skip-batch-check` | 关闭 | 跳过整批与逐样本的逐位一致性比对 |
| `--compile-only` | 关闭 | 只用 dummy 统计量编译候选，不跑前向、参考与预热 |

### 执行示例

脚本内置独立的 FP32 反向参考（P/dS 先 cast 到 io dtype 再进入第二段矩阵乘、FP32 累加），
逐 batch 打印 dq/dk/dv 的 `bad_count/total`、`max_abs`、`max_rel`；逐元素判据固定为

有限值用 `abs_err <= 0.005 + 0.01 * abs(ref)`，要求 `bad_count = 0`。
无穷值仅在两侧同号时通过，NaN 一律计为失败。batch 检查把整批同一份前向数据按样本切片，
重新调用 `run()` 后与整批结果按 int16 位比较（含 ±0），打印 `batch_invariance_mismatch`。
末行 `RESULT PASS` / `RESULT FAIL`，失败时进程返回非 0。

```bash
# 编译（与运行分开；600s 上限）
timeout 600s python examples/python/tla_dsl/tla/kernel/attention/flash_attention_score_grad_batch_consistent/flash_attention_score_grad_batch_consistent.py --device 0 --compile-only

# 默认：BNSD、sparse=0、bf16、B=2、Sq=333、Sk=777，并做 batch 一致性比对（60s 上限）
timeout -k 5 60s python examples/python/tla_dsl/tla/kernel/attention/flash_attention_score_grad_batch_consistent/flash_attention_score_grad_batch_consistent.py --device 0

# BSND + right-down causal
timeout -k 5 60s python examples/python/tla_dsl/tla/kernel/attention/flash_attention_score_grad_batch_consistent/flash_attention_score_grad_batch_consistent.py --device 0 --layout BSND --sparse 3
```

末行输出示例：

```text
batch 0: dq=(0 bad/340992, max_abs=..., max_rel=...) dk=(0 bad/198912, ...) dv=(0 bad/198912, ...)
batch 1: dq=(0 bad/340992, max_abs=..., max_rel=...) dk=(0 bad/198912, ...) dv=(0 bad/198912, ...)
tolerance: atol=0.005 rtol=0.01 required_bad=0
batch_invariance_mismatch=0
layout=BNSD sparse=0 dtype=bf16 shape=(2,333,777,8,128)
RESULT PASS
```
