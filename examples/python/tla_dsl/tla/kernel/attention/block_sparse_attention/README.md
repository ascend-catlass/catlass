# BlockSparseAttention（块稀疏注意力推理）端到端示例

## 功能说明

基于 CATLASS Python 执行块稀疏注意力推理。每个 Query 块只读取块掩码选中的 KV 块。Query 和 KV 可以分别指定块内有效前缀。**Q、K、V 当前仅支持 BNSD 布局的 MXFP8 输入**。

对批次 `b`、Query 头 `h` 上的有效 Query 行 `q`，令 `hkv` 为对应的 KV 头，`Ksel` 为掩码选中且位于有效前缀和实际序列长度内的 Key 行集合。

$$
s_{q,k}=\operatorname{scale}\,Q_{b,h,q}\cdot K_{b,hkv,k},\qquad
O_{b,h,q}=\frac{\sum_{k\in K_{\mathrm{sel}}}\exp(s_{q,k})V_{b,hkv,k}}
{\sum_{k\in K_{\mathrm{sel}}}\exp(s_{q,k})}.
$$

默认的注意力缩放系数为 `1 / sqrt(128)`。启用 LSE 时，同时返回每个有效 Query 行的 `logsumexp`。有效 Query 行没有可见的 KV 时，输出为零，LSE 为负无穷。内核跳过无效 Query 行，`block_sparse_attention()` 将这些位置预填为同样的值。

支持产品型号为 Ascend 950PR。

## 代码组织

```text
block_sparse_attention/
├── block_sparse_attention.py     # Python 接口、命令行和精度校验
├── bsa_runtime.py                # 输入校验、缓冲区分配、编译缓存与启动
├── kernel.py                     # Cube/Vector 流水和任务划分
├── bsa_common.py                 # 共享配置、常量和设备辅助函数
├── stage_mask.py                 # 块掩码压缩和计数
├── stage_memory.py               # 分级搬运
├── stage_softmax.py              # Online Softmax 和 P 量化
├── stage_rescale.py              # 累计结果合并与输出归一化
├── golden.py                     # FP64 CPU 参考实现
└── README.md
```

Python 接口直接将 BNSD 输入传给内核，注意力输出和可选 LSE 也使用 BNSD 布局。命令行保留 CPU 原始输入供精度检查使用。

同一个 kernel 先根据块掩码为每个 Query 块提取可见的 KV 块索引，再仅对这些 KV 块计算注意力。计算时逐块更新 Online Softmax 的归一化统计量和输出累加值，最后归一化得到注意力输出。

## 样例参数说明

Python 接口 `block_sparse_attention(inputs, ...)` 接收 `BSAInputs` 中的输入张量及可选关键字参数，返回 `(attentionOut, logSumExp)`。

| 参数 | 属性 | shape | dtype / 类型 | 说明 |
| --- | --- | --- | --- | --- |
| `q` | Input | `(B, H, Sq, D)` | `uint8` | Query 的 E4M3FN 原始字节。 |
| `k`、`v` | Input | `(B, Hkv, Sk, D)` | `uint8` | Key、Value 的 E4M3FN 原始字节。 |
| `qs` | Input | `(B, H, Sq, 2, 2)` | `uint8` | Query 的 E8M0 scale，每 32 个头维元素共享一个 scale。 |
| `ks` | Input | `(B, Hkv, Sk, 2, 2)` | `uint8` | Key 的 E8M0 scale，分组方式与 `qs` 相同。 |
| `vs` | Input | `(B, Hkv, ceil(Sk / 64), D, 2)` | `uint8` | Value 的 E8M0 scale。末维对应每个 64 行组的前、后 32 行。 |
| `mask` | Input | `(B, H, Cq, Ck)` | `int8` | 非零值选中对应的 Query、KV 块对。 |
| `effective` | Input（可选） | `(B, H, E, 2)` | `int32` | 最后一维分别存储 Query 和 KV 的块内有效行数。 |
| `qlens`、`klens` | Input（可选） | 各 `(B,)` | `int64` | 各批的实际 Q/KV 长度。两者同时提供或同时省略。 |
| `block_shape` | 关键字参数 | — | `tuple[int, int]` | Q/KV 块长，默认 `(128, 128)`。 |
| `block_num` | 关键字参数 | — | `int` | 启动使用的 Cube Core 数。默认 `-1`，表示使用设备可用的全部 Cube Core。 |
| `output_dtype` | 关键字参数 | — | `torch.dtype` | 注意力输出类型，默认 `torch.float16`，也可设为 `torch.bfloat16`。 |
| `lse` | 关键字参数 | — | `bool` | 是否返回 FP32 LSE，默认 `False`。 |
| `scale_value` | 关键字参数 | — | `float` 或 `None` | 注意力缩放系数。默认 `None`，表示使用 `1 / sqrt(D)`。 |
| `attentionOut` | Output | `(B, H, Sq, D)` | `float16/bfloat16` | 注意力输出，dtype 由 `output_dtype` 指定。 |
| `logSumExp` | Output（可选） | `(B, H, Sq, 1)` | `float32` | 每个 Query 行的 LSE。`lse=False` 时返回 `None`。 |

Python 接口从输入张量的 shape 读取各维度。下表列出 shape 中的简写及命令行样例生成输入时使用的参数。

| 简写 | 含义 | 对应命令行参数 |
| --- | --- | --- |
| `B` | 批次数。 | `--batch` |
| `Sq` | Q 的物理序列长度。 | `--qseqlen` |
| `Sk` | KV 的物理序列长度。 | `--kvseqlen` |
| `H` | Query 头数，须为 `Hkv` 的正整数倍。 | `--headnum` |
| `Hkv` | KV 头数。 | `--kvheadnum` |
| `D` | 头维度，固定为 128。 | — |
| `Cq` | 掩码覆盖的 Query 块数。命令行样例用 `Sq` 除以 Q 块长并向上取整。 | `--qseqlen`、`--q-block` |
| `Ck` | 掩码覆盖的 KV 块数。命令行样例用 `Sk` 除以 KV 块长并向上取整。 | `--kvseqlen`、`--kv-block` |
| `E` | `effective` 的块数。命令行样例生成 `effective` 时取 `max(Cq, Ck)`。 | — |

### 静态与动态参数

同一进程在同一 NPU 上按静态配置缓存已编译的 kernel。静态配置包括 `block_shape`、实际启动的 Cube Core 数、`output_dtype`、`lse`、`scale_value`，以及是否提供 `effective`。首次使用新的静态配置时准备对应的 kernel。

`B`、`H`、`Hkv`、`Sq`、`Sk`、`Cq`、`Ck`、`E` 和输入张量的内容均在运行时读取。物理 shape 或张量地址改变后，再次调用 `block_sparse_attention()` 会为本次输入准备缓冲区，并在静态配置相同时直接复用已缓存的 kernel。

## 使用范围说明

输入张量须连续存储并位于同一 NPU。批次数、头数及 Q/KV 的物理序列长度均须为正整数。

| 参数 | 合法范围与约束 |
| --- | --- |
| Q/K/V 与 scale | 头维度为 128。K 和 V 的 shape 相同，`H` 是 `Hkv` 的正整数倍。V scale 每批从第一行开始分组，包括不足 64 行的尾组。 |
| `qlens`、`klens` | 省略时使用物理序列长度。提供时，各批实际长度分别位于 `[0, Sq]` 和 `[0, Sk]`。 |
| `mask`、`block_shape` | `Cq`、`Ck` 为正整数。Q/KV 块长为 64 的正整数倍，掩码须覆盖每批各自的实际序列长度。 |
| `effective` | `E >= max(Cq, Ck)`，并要求 Q/KV 块长均为 128。`effective[b, h, i, 0]` 作用于第 `i` 个 Query 块，`effective[b, h, j, 1]` 作用于第 `j` 个 KV 块。有效行数分别裁剪到 `[0, 128]`，并受实际序列长度限制。 |
| `block_num` | 可为 `-1`，也可指定 `[1, C]` 内的整数。`C` 由 `torch.npu.get_device_properties(device.index).cube_core_num` 查询。 |
| `scale_value` | 使用默认值或指定有限数。 |

设 `R = ceil(Ck / 32) * 32`。掩码索引和计数缓冲区分别有 `B * H * Cq * R` 和 `B * H * Cq` 个 INT32 元素。

QK 使用 FP32 累加，结果以 FP16 传给 Vector 核，P 的量化 scale 使用 FP16 乘法估算指数。命令行用独立的 FP64 CPU 参考检查输出，要求各批各头的最大输出 NRMSE 小于 0.04。启用 LSE 时，有限 LSE 的最大绝对误差须不超过 0.04。校验同时检查无可见 KV 的输出和无效 Query 行的哨兵值。

## 使用示例

先按[快速开始](../../../../../../../python/tla_dsl/docs/zh/quick_start.md)安装 CATLASS Python，并加载 CANN 环境。

### 命令行参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--device` | `0` | 当前可见设备中的逻辑 NPU 编号。 |
| `--qseqlen`、`--kvseqlen` | `117`、`512` | Q/KV 的物理序列长度。启用 `--varlen` 时，这两个值也是各批实际长度的上限。 |
| `--headnum`、`--kvheadnum` | `8`、`1` | Query 和 KV 头数。 |
| `--batch` | `1` | 批次数，须为正整数。 |
| `--dtype` | `bf16` | 输出类型，可选 `fp16` 或 `bf16`。 |
| `--block-num` | `-1` | 启动使用的 Cube Core 数。 |
| `--varlen` | `False` | 为各批分别在 `[1, qseqlen]` 和 `[1, kvseqlen]` 内抽取实际长度。 |
| `--keep-probability` | `0.5` | 随机块掩码保留每个 Q/KV 块对的概率，范围为 `[0, 1]`。 |
| `--q-block`、`--kv-block` | 各 `128` | Q/KV 块长。设置有效前缀时，两侧块长均须为 128。 |
| `--effective-x`、`--effective-y` | 未设置 | 各 Query 块和 KV 块的有效前缀长度。只设置一侧时，另一侧取 128。 |
| `--lse` | `False` | 返回并校验 FP32 LSE。 |
| `--sentinel` | `-7.0` | 输出预填的哨兵值，用于检查无效 Query 行，须为有限数。 |
| `--seed` | `0` | 输入数据、缩放因子、掩码和实际序列长度的随机种子。 |
| `--perf-only` | `False` | 发射一次完整 kernel，跳过 CPU 参考校验。 |
| `-h`、`--help` | — | 打印命令行帮助并退出。 |

### 执行示例

以下命令从仓库根目录执行。

```bash
# BNSD 输入和 BF16 输出
python examples/python/tla_dsl/tla/kernel/attention/block_sparse_attention/block_sparse_attention.py --device 0

# BNSD 变长输入、BF16 输出和 FP32 LSE
python examples/python/tla_dsl/tla/kernel/attention/block_sparse_attention/block_sparse_attention.py \
  --device 0 --varlen --batch 2 --dtype bf16 \
  --qseqlen 257 --effective-x 114 --effective-y 97 --lse

# 单卡上板冒烟
python -m pytest tests/dsl_battery/test_battery.py --run-battery --device 0 -p no:randomly \
  -k 'block-sparse-attention-bnsd'
```

常规运行打印 `output_nrmse`，启用 LSE 时还打印 `max_lse_error`。校验通过时打印 `passed=True`，校验失败时退出码为 1。

### Python 接口

从仓库根目录将样例目录加入 `PYTHONPATH`。

```bash
export PYTHONPATH="$PWD/examples/python/tla_dsl${PYTHONPATH:+:$PYTHONPATH}"
```

下例使用调用方提供的 BNSD 输入张量。输入及其 scale 和块掩码均符合[使用范围说明](#使用范围说明)。

```python
import torch
import torch_npu

from tla.kernel.attention.block_sparse_attention.block_sparse_attention import (
    BSAInputs,
    block_sparse_attention,
)
from tla.kernel.attention.block_sparse_attention.bsa_runtime import BSARunner

inputs = BSAInputs(q=q, k=k, v=v, qs=qs, ks=ks, vs=vs, mask=mask)
attention_out, log_sum_exp = block_sparse_attention(inputs, lse=True)

block_num = torch.npu.get_device_properties(q.device.index).cube_core_num
runner = BSARunner(
    inputs, lse=True, attention_blocks=block_num, mask_blocks=2 * block_num
).prepare_execution()
attention_out, log_sum_exp = runner.run_prepared()
```

`BSARunner` 绑定构造时传入的张量及输出、掩码工作缓冲区。原地更新输入后可再次调用 `run_prepared()`，返回同一组输出缓冲区。调用方可以通过 `output` 和 `lse_output` 传入预填的缓冲区，保留无效 Query 行的值。物理 shape 或张量存储改变时，创建新的 `BSARunner` 或再次调用 `block_sparse_attention()`。
