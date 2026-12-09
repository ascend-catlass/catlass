# Flex Attention

本样例在 Ascend 950 的注意力推理前向内核中融合自定义分数和掩码回调。输入使用逻辑 BSND 布局，同一批次中的样本共享 Q 长度 `Sq` 和 KV 长度 `Sk`。两者可以不同，也无需是 128 的倍数。当前暂不支持变长 TND 输入。只传掩码回调时，前向遍历全部 KV 块。用同一回调在 NPU 上建表后，多次前向可复用块表并跳过全遮挡块。

## 性能

在 Ascend 950PR 单卡上对比了 13 组自定义掩码和分数回调。对照为同卡 torch_npu 2.13.0 通过 torch.compile 编译的 Flex Attention 前向。下表给出各场景加速比（对照耗时 / CATLASS 耗时）的几何平均值，括号内为 CATLASS 用时更短的场景数。

| 执行方式 | NPU 核耗时加速比 | 同步 API 耗时加速比 |
| --- | ---: | ---: |
| 复用块表，仅执行前向 | **1.61x** (13/13) | 1.26x (13/13) |
| 每次重建块表并执行前向 | **1.67x** (12/13) | 1.33x (12/13) |

13 组场景涵盖 7B GQA 的 4K 预填充、16K 滑窗、分块预填充、Prefix-LM、按头分数偏置和 Soft-Cap，头维度包括 64、96、128，复用块表时 CATLASS 在全部 13 组中的前向核耗时均低于对照。8 段文档打包用例在每次重建时较慢（标量 SIMT 建表核耗时 222.24 μs），跨层复用块表时 CATLASS 前向仅需 55.24 μs，对照为 67.26 μs。

<details markdown="1">
<summary>13 组设备耗时与测量条件</summary>

以下数据基于本样例当前实现、CANN 9.2.0、PyTorch 2.13.0+cpu、torch_npu 2.13.0 和 Triton-Ascend 3.6.0.post2 实测，实际耗时随软硬件版本变化。每个场景以独立进程和空缓存启动，两端共享连续 BNSD 输入。CATLASS 直读预建的 BSND 转置视图并输出 BSND，对照输出 BNSD。两端均返回输出和逐行 log-sum-exp（LSE），并通过 CPU FP32 参考校验。所有场景通过掩码回调建表，12 组使用 `@simd`，文档打包使用标量 SIMT。Soft-Cap 的向量回调用 `exp(-abs(s))` 计算等价的分数修正。

排除编译和 5 次预热后，正逆序交替采样 5 组，每组 10 次，取组均值的中位数。设备耗时累加每次调用的 NPU 核时间。同步 API 单独关闭 profiler 测量，每次调用后立即同步。对照使用 `torch.compile(backend="inductor", fullgraph=True, dynamic=False)` 编译调用 `torch.nn.attention.flex_attention.flex_attention` 的包装函数。复用路径提前建表。每次重建时，CATLASS 依次调用建表和前向接口，对照将建表和前向联合编译。

设备耗时按“对照 / CATLASS（加速比）”列出。`B` 为批次大小，`Hq/Hkv` 为 Q 和 KV 的头数，`D` 为头维度。

| 场景 | B, Sq/Sk, Hq/Hkv, D, 类型 | 复用块表 (μs) | 重建块表并前向 (μs) |
| --- | --- | ---: | ---: |
| 7B GQA 因果预填充 | 1, 4096/4096, 32/8, 128, BF16 | 667.38 / 502.17 (1.33x) | 690.67 / 520.43 (1.33x) |
| 16K 因果滑窗（宽 128） | 1, 16384/16384, 8/2, 128, FP16 | 144.54 / 111.17 (1.30x) | 809.06 / 455.62 (1.78x) |
| 多批次因果滑窗（宽 256） | 4, 2048/2048, 16/16, 128, FP16 | 222.03 / 129.55 (1.71x) | 250.04 / 146.44 (1.71x) |
| 分块预填充，Q 和 KV 均有尾块 | 2, 700/3500, 16/4, 128, BF16 | 88.68 / 65.18 (1.36x) | 123.37 / 91.47 (1.35x) |
| 双向滑窗（左右各 256） | 2, 4096/4096, 16/16, 64, FP16 | 213.72 / 157.09 (1.36x) | 272.16 / 187.34 (1.45x) |
| Prefix-LM（前缀长度 1024） | 1, 4096/4096, 16/4, 128, BF16 | 329.50 / 250.41 (1.32x) | 385.21 / 274.49 (1.40x) |
| 按头线性分数偏置与因果掩码 | 1, 4096/4096, 8/8, 128, BF16 | 274.91 / 164.36 (1.67x) | 320.82 / 190.09 (1.69x) |
| Soft-Cap `2*tanh(s/2)` 与因果掩码 | 1, 2304/2304, 8/4, 128, BF16 | 120.70 / 71.18 (1.70x) | 145.60 / 86.19 (1.69x) |
| 头维度 96 的 GQA 因果注意力 | 1, 1536/1536, 12/3, 96, BF16 | 60.34 / 31.51 (1.92x) | 81.18 / 41.53 (1.95x) |
| 偶数头滑窗、奇数头因果 | 1, 1792/1792, 8/2, 128, FP16 | 76.75 / 29.39 (2.61x) | 146.08 / 59.06 (2.47x) |
| 大批次短序列因果注意力 | 16, 384/384, 4/4, 64, FP16 | 33.36 / 19.26 (1.73x) | 49.74 / 22.33 (2.23x) |
| `Sq > Sk`，全遮挡行与单列尾块 | 2, 513/257, 6/2, 128, BF16 | 19.29 / 8.55 (2.26x) | 43.30 / 11.44 (3.79x) |
| 8 段文档打包，标量 SIMT 掩码 | 1, 4096/4096, 8/2, 128, FP16 | 67.26 / 55.24 (1.22x) | 165.36 / 277.15 (0.60x) |

</details>

## 运行

按[快速开始](../../../../../../../python/tla_dsl/docs/zh/quick_start.md)准备 CATLASS、CANN、PyTorch 和 torch_npu，在仓库根目录运行以下命令。示例用 CPU FP32 参考校验输出和每行注意力分数的 log-sum-exp（LSE）。

```bash
python examples/python/tla_dsl/experimental/kernel/attention/flex_attention/example.py --device 0
python examples/python/tla_dsl/experimental/kernel/attention/flex_attention/example.py --device 0 --dtype bf16 --head-dim 96 --simd-score --sparse
```

## 因果滑动窗口示例

示例将最后一个 query 与最后一个 key 对齐。设 Q 和 K 的长度分别为 `Sq` 和 `Sk`，第 `q_idx` 个 query 对应的当前位置是 `end = q_idx + Sk - Sq`。样例里的 `causal_sliding_window_mask` 回调保留当前位置和它之前最多 63 个 key。例如已有 128 个历史 token，现在处理 129 个新 token。Q 长 129，K 长 257，query 0 对齐 key 128，可以看到 key 65 到 128，含两个端点。

只需要这个可见范围时，可以直接给 `flash_attn_func` 传 `window_size=(63, 0)`，省去 mask 回调。这里把规则写成函数，是为了让同一个函数既能在前向中逐 token 判断，也能提前生成可复用的块表。下面第一次调用遍历所有 KV 块，第二次使用块表，并核对两次的输出和 LSE。两个辅助标量分别表示窗口宽度 64，以及分数系数 0.75。每个点积先乘默认的 `1/sqrt(D)`，再由 score 回调乘 0.75，最后应用掩码和 softmax。

将下面的 Python 代码保存为仓库外的 `flex_window.py`。在仓库根目录执行以下命令，并将脚本路径替换为实际保存位置。

```bash
PYTHONPATH="$PWD/examples/python/tla_dsl${PYTHONPATH:+:$PYTHONPATH}" python /path/to/flex_window.py
```

```python
import torch
import torch_npu
from experimental.kernel.attention.flex_attention import (
    compute_block_sparsity,
    flash_attn_func,
    simd,
)


def causal_sliding_window_mask(
    b, h, q_idx, kv_idx, seqlen_info, aux_tensors, aux_scalars
):
    end = q_idx + seqlen_info.seqlen_k - seqlen_info.seqlen_q
    return (kv_idx <= end) & (kv_idx > end - aux_scalars[0])


@simd
def vector_scale_score(
    score, b, h, q_idx, kv_idx, seqlen_info, aux_tensors, aux_scalars
):
    return score * aux_scalars[1]


q = torch.randn(1, 129, 2, 96, device="npu:0", dtype=torch.bfloat16)
k = torch.randn(1, 257, 1, 96, device=q.device, dtype=q.dtype)
v = torch.randn_like(k)
aux_scalars = (64, 0.75)
args = dict(
    mask_mod=causal_sliding_window_mask,
    score_mod=vector_scale_score,
    aux_scalars=aux_scalars,
    return_lse=True,
)
out, lse = flash_attn_func(q, k, v, **args)

blocks = compute_block_sparsity(
    tile_m=128,
    tile_n=128,
    batch_size=q.size(0),
    num_heads=q.size(2),
    seqlen_q=q.size(1),
    seqlen_k=k.size(1),
    mask_mod=causal_sliding_window_mask,
    aux_tensors=None,
    device=q.device,
    aux_scalars=aux_scalars,
)
sparse_out, sparse_lse = flash_attn_func(q, k, v, block_sparse_tensors=blocks, **args)
torch.testing.assert_close(sparse_out, out, atol=0.05, rtol=0)
torch.testing.assert_close(sparse_lse, lse, atol=0.05, rtol=0)
```

## Python 接口

### `flash_attn_func` · 推理前向

最简调用为 `out, lse = flash_attn_func(q, k, v)`。`q`、`k`、`v` 之后的参数只能按关键字传入。三个输入必须在同一 NPU 上，使用相同的 FP16 或 BF16 类型，且 `requires_grad=False`。NPU 存储格式为普通 ND 或 NCHW，两种格式下的逻辑轴序均为 BSND。各维度为正，头维度 `D` 取 64、96 或 128。

| 参数 | 默认值 | 类型、形状与作用 |
| --- | --- | --- |
| `q` | 必填 | Query 张量，逻辑形状为 `[B, Sq, Hq, D]`。 |
| `k`、`v` | 必填 | Key、value 张量，形状均为 `[B, Sk, Hkv, D]`。`Hq` 是 `Hkv` 的整数倍，包括多头和分组查询注意力。 |
| `softmax_scale` | `None` | FP32 有限范围内的缩放系数，作用于 QK 点积。默认取 `1/sqrt(D)`。 |
| `causal` | `False` | 设为 `True` 时使用右对齐因果掩码，即把窗口右边界设为当前对齐的 key。 |
| `window_size` | `(None, None)` | 二元组或两元素列表。左右两侧分别取 `None` 或整数（不含布尔值）。非负整数是距对齐位置的最大可见距离，含端点。`None` 或负整数表示该侧无界。例如 `(-1, 0)` 表示右对齐因果掩码。 |
| `score_mod` | `None` | 回调接收已缩放的分数，返回修改后的分数，随后应用掩码和 softmax。 |
| `mask_mod` | `None` | 回调对每个 query/key 位置返回是否可见。传入回调时，由回调决定可见范围，前向忽略 `causal` 和 `window_size` 指定的边界。 |
| `aux_tensors` | `None` | 传给回调的列表或元组，元素是与 Q 同设备的连续、非空、无需梯度的只读张量，至少一维。可用 bool、8/16/32/64 位有符号及无符号整数、FP16、BF16、FP32。省略此参数时，`mask_mod` 收到 `None`，`score_mod` 收到空元组 `()`。 |
| `aux_scalars` | `None` | 传给回调的标量列表或元组，可用 `bool`、`int`、`float` 或 `tla.Numeric`。Python 整数须在有符号 int32 范围内，有限浮点值须在 FP32 范围内。显式 NaN 和正负无穷可传给回调。仅在非空时向回调传递此参数。 |
| `block_sparse_tensors` | `None` | 块表决定访问哪些 KV 块。有部分可见块时，前向须同传建表用的 `mask_mod`，以及该掩码读取的相同辅助数据。只传 `mask_mod` 时，前向遍历全部 KV 块。 |
| `return_lse` | `False` | 设为 `True` 时额外计算每个 query 行的 log-sum-exp（LSE）。 |

序列长度上限为 `2**31 - 128`。任务数 `B * Hq * ceil(Sq/128)`、启用的内置窗口的中间坐标及块表的最大元素索引须在有符号 int32 范围内。Q/K/V 的存储偏移可使用 64 位寻址。

始终返回 `(out, lse)`。`out` 是与 Q 同形状、同 dtype 的连续 BSND 张量。`lse` 默认为 `None`，启用时是形状为 `[B, Hq, Sq]` 的 FP32 张量。全遮挡行的输出为零，LSE 为负无穷。

来自 BNSD 的张量用 `x.transpose(1, 2)` 传入。Q/K/V 分别检查。内核直读要求首地址和 B/S/H 三个轴的字节步长均按 16 字节对齐，D 轴步长为 1 个元素。对于 FP16/BF16，S 的有效步长须为 8 到 65528 之间的 8 的倍数（单位为元素）。S 为 1 时，按 D 个元素作为有效行距，原 S 步长可以为零。满足这些条件的 QKV 投影切片、B/H 广播和行间部分重叠的只读切片可直读。多行序列广播或首地址未对齐时，仅复制需要整理的输入。

### `compute_block_sparsity` · 用掩码建表

| 参数 | 默认值 | 类型与作用 |
| --- | --- | --- |
| `tile_m`、`tile_n` | 必填 | Q 和 KV 的块大小，均传整数 128。 |
| `batch_size`、`num_heads` | 必填 | 正整数，分别传批大小 `B` 和 query 头数 `Hq`。 |
| `seqlen_q`、`seqlen_k` | 必填 | 正整数，分别传 `Sq` 和 `Sk`，两者可不同。 |
| `mask_mod` | 必填 | 使用与前向相同的可见性回调。 |
| `aux_tensors` | 必填 | 掩码读取的辅助张量，约束同前向。没有辅助张量时显式传 `None`。 |
| `device` | 必填 | 创建块表的 NPU 设备，一般传 `q.device`。 |
| `aux_scalars` | `None` | 标量列表或元组。掩码读取的值须与前向一致，例如窗口宽度。 |

返回的 `BlockSparseTensorsTorch` 记录块编号和计数。部分可见块内哪些位置可见，由前向再次调用同一掩码决定。若规则只选择整块，可单独传块表。只变更 Q/K/V 的值可复用原表。序列长度、掩码规则或掩码读取的数据变化时须重新建表。B 或 Hq 变化后，只有表的维度仍兼容且共享它的各批次或头具有相同可见范围时才能复用。换设备时，须将表张量移到 Q 所在设备，或在该设备重新建表。

## 回调与块表

- `h` 是 query 头号，`q_idx` 和 `kv_idx` 分别是序列内坐标。普通 Python 函数或 `@tla.jit` helper 使用标量 SIMT。`@simd` 单独标记任一回调，处理 64 个 lane。每个 lane 的结果只取决于自身的逻辑坐标 `(b, h, q_idx, kv_idx)`、分数和辅助输入。坐标是 64-lane Int32 向量，建表和前向可沿不同的轴分组。掩码和分数规则以逻辑坐标计算，不能依赖物理 lane 编号或同组其他 token。SIMD score 返回 FP32 向量，SIMD mask 使用 `tla.cmp` 等操作返回谓词。见 [example.py](example.py) 中四种组合。
- mask 按位置传参；score 的前三项按位置传入，其余按示例中的参数名传入。
- `compute_block_sparsity` 精确分类 `128*128` 块。空块跳过，部分可见块执行 mask，完全可见块继续执行 score 和尾块边界处理。

本例最后一个 Q 块只含 query 128，可见 key 为 193 到 256。KV 块 0（key 0 到 127）整块跳过。块 1（128 到 255）部分可见，需要逐 token 判断。尾块 2 只有 key 256，所有有效位置都可见。因此这个 Q 块的部分可见列表为 `[1]`，完全可见列表为 `[2]`。

手工提供块表时，构造 `BlockSparseTensorsTorch` 并指定 `block_size=(128, 128)`。`mask_block_cnt` 和 `mask_block_idx` 保存部分可见块的数量和 KV 块编号。可选的 `full_block_cnt` 和 `full_block_idx` 成对提供，表示完全可见块。

这些张量均使用与 Q 同一 NPU 上的连续 `int32` 存储。计数形状为 `[B, Hq, ceil(Sq/128)]`，索引多一个容量维，容量可以为零。任一张量的 B 或 Hq 维可取 1，以便在批次或 query 头之间共享。每行只读取计数指定的前几项。计数不能超过容量，有效块编号须在 KV 块范围内，同一行的两份列表内及列表间均不能重复。变长和反向字段保留默认值 `None`。

## 代码导览

| 从哪里读起 | 文件 | 读这部分可以了解什么 |
| --- | --- | --- |
| 运行滑窗示例 | [README.md](README.md)、[README_en.md](README_en.md)、[example.py](example.py) | 两份 README 给出中英文接口说明。脚本定义因果滑窗和分数缩放回调，并用 CPU FP32 参考结果校验输出及可选的 LSE。 |
| 跟踪一次前向调用 | [\_\_init\_\_.py](__init__.py)、[interface.py](interface.py) | 包入口导出公开接口。沿 `flash_attn_func` 可以看到 Q/K/V 布局检查、按需复制、输出分配，以及编译结果的复用和内核启动。 |
| 理解稀疏块表 | [compute_block_sparsity.py](compute_block_sparsity.py)、[block_sparsity.py](block_sparsity.py) | 前者在 NPU 上按 `mask_mod` 分类，将部分可见和完全可见的 KV 块分别写入表中。后者定义 `BlockSparseTensorsTorch`，并检查计数和索引张量的形状、类型与设备。 |
| 跟踪前向内核 | [flash_fwd.py](flash_fwd.py)、[cube_stages.py](cube_stages.py) | `flex_attention_kernel` 选择 KV 块并调度流水。Cube 上的两次矩阵乘分别在 `_qk_mmad` 和 `_pv_mmad` 中实现。 |
| 阅读回调和在线 softmax | [modifiers.py](modifiers.py)、[seqlen_info.py](seqlen_info.py)、[softmax.py](softmax.py) | `modifiers.py` 执行标量或 SIMD 回调，`seqlen_info.py` 定义回调可读取的 Q/KV 长度等信息。`softmax.py` 更新每行的最大值与指数和，合并各块的输出并完成归一化。 |
| 查看编译和设备测试 | [test_flex_attention_lowering.py](../../../../../../../python/tla_dsl/tests/test_flex_attention_lowering.py)、[test_flex_attention.py](../../../../../../../tests/dsl_battery/test_flex_attention.py)、[test_battery.py](../../../../../../../tests/dsl_battery/test_battery.py) | 前端测试覆盖混合回调、非法返回类型、窗口边界及大跨度寻址。设备测试覆盖输入布局、块表、单列尾块、字节类型辅助张量及跨流的输入存储生命周期。测试入口还注册了四种回调组合的命令行用例。 |

### 单块执行流程

对一个参与计算的 KV 块，Cube 先计算转置后的注意力分数 `K @ Q.T`。向量侧缩放分数，执行配置的 `score_mod` 和 `mask_mod`，再用在线 softmax 得到本块的未归一化权重 P。块表中标记为完全可见的块跳过 `mask_mod`，仍执行配置的 `score_mod` 并处理尾块边界。随后 Cube 计算 `P @ V`，向量侧根据更新后的行最大值调整先前的累加结果，再加上本块贡献。最后一个块处理完毕后，向量侧按行归一化并写回输出。
