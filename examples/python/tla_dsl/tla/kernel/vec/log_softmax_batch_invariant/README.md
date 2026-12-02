# LogSoftmaxBatchInvariant Example Readme

## 功能说明

- 算子功能：对输入的最后一维逐行计算 `log_softmax`，并提供反向与 autograd 入口；基于 CATLASS Python 实现的 AIV kernel，覆盖 `float32` / `float16` / `bfloat16`。
- batch 一致性：每行由单核独立算完，行内归约顺序只由列宽决定（编译期固定），无跨核归约、无原子加，因此同一行结果与 batch 总行数和 batch 划分无关。
- 计算公式：

  $$
  y_{r,i} = x_{r,i} - m_r - \log\sum_j e^{x_{r,j}-m_r}, \quad m_r=\max_j x_{r,j}
  $$

  $$
  dx_{r,i} = g_{r,i} - e^{y_{r,i}}\sum_j g_{r,j}
  $$

- 支持产品型号：Ascend 950PR&950DT系列产品

## 参数说明

```python
y  = log_softmax.run(x, half_to_float=False)      # 正向
dx = log_softmax.log_softmax_bwd_dsl(y, g)        # 反向
y  = log_softmax.npu_log_softmax_bi_dsl(x, dim=-1) # autograd 入口
```

| 参数 | 属性 | shape | dtype | 说明 |
| ----- | ----- | ----- | ----- | ----- |
| `x` | Input | 任意维，最后一维为 `N` | `float32` / `float16` / `bfloat16` | 前维压平成行；非连续输入在 host 侧 `contiguous()` |
| `y` | Output | 同 `x` | 与 `x` 一致（`half_to_float=True` 时为 `float32`） | 逐行 `log_softmax` 结果 |
| `g` | Input | 同 `y` | 与 `y` 一致 | 反向的上游梯度 |
| `dx` | Output | 同 `y` | 与 `y` 一致 | `log_softmax` 反向梯度 |
| `half_to_float` | Input | 标量 | `bool` | 半精度输入时是否输出 `float32`，默认 `False`，仅正向支持 |

## 约束说明

| 项目 | 约束 |
| ----- | -------- |
| 输入维度 | 任意；前维压平成行，算完还原原 shape，最后一维须非空 |
| 列宽 | 任意；非对齐部分由 host 补 `-inf` / `0`，算后切回 |
| dtype | `float32` / `float16` / `bfloat16`；计算恒为 `float32`，核内升宽/降宽 |
| 反向 | 仅支持与 `y` 同 dtype 的输入与输出 |
| autograd | 仅支持最后一维；输入/输出同 dtype，梯度回输入 dtype（不含 `half_to_float`） |
| 设备 | `x` 与输出位于同一 NPU |
| 编译 | 编译选项固定 `--npu-arch 3510`；block 数取设备 `vector_core_num`，按 `(行数, 列宽, dtype, 路径)` 特化并缓存 |

## 实现说明

- 行按 `block_idx + k·block_num` 跨核分发，行数与列宽均无上限；每行在一个 AIV 内完成 max 与求和，无跨核归约与原子操作。
- host 按 `min(UB 可容纳行数, 行数/64)` 与列宽选择路径：该值 ≥8 且列宽 ≤3072 时合批（多行一批共享搬运）；整行能驻留 UB 时整行处理；否则走流式。整行阈值为可用 UB 248 KiB：半精度及反向 f32 为 21120，正向 f32 为 31744。
- 流式路径对 GM 每行读两遍：先 online logsumexp（片内 max 与指数和跨片重缩放累加），再重读逐片写出；正向整片搬运采用双缓冲软件流水，搬运与计算在 MTE2 与 VECTOR 管线间硬件级重叠。
- `float16` / `bfloat16` 用 `CastParams(reg_slot=ZERO/ONE)` 分离偶/奇 lane 加宽到 `float32` 计算，收窄时两半相加还原连续布局；`half_to_float` 时在核内反置换直接产出 `float32`。
- 反向将输出原地复用（`o` 复用 `g` 的 f32 工作区、`o` 半精度复用 `y` 输入缓冲），半精度合批每元素 18 Byte 降到 12 Byte。
- 列宽 ≤3072 时合批循环摊平（编译期常量），更大列宽保留运行期循环，避免摊平超出向量寄存器栈。

## 使用示例

准备好 CANN、PyTorch、torch_npu 与 CATLASS Python 环境，导入样例模块后调用 `run`：

```python
import torch
import torch_npu  # noqa: F401

import log_softmax

x = torch.randn(64, 1024, dtype=torch.float16, device="npu:0")
y = log_softmax.run(x)                      # 正向
g = torch.randn_like(y)
dx = log_softmax.log_softmax_bwd_dsl(y, g)  # 反向
print(y.shape, y.dtype, dx.shape, dx.dtype)

ref = torch.log_softmax(x.float(), dim=-1)
print(torch.allclose(y.float(), ref, rtol=1e-2, atol=1e-2))
```

执行结果如下，说明样例执行成功：

```text
torch.Size([64, 1024]) torch.float16 torch.Size([64, 1024]) torch.float16
True
```
