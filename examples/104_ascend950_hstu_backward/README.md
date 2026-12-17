# HstuBackward Example Readme

## 功能说明

- 算子功能：计算 HSTU 注意力的反向梯度，输出 `qGrad`、`kGrad`、`vGrad` 及可选的 `dRab`，支持 `fp16` / `bf16`、packed TND 变长序列、可选相对注意力偏置（RAB），以及无掩码与右下对齐因果掩码。
- 计算公式：

  $$
    \begin{aligned}
    X &= \alpha \cdot (Q K^{T} + \text{RAB}) \\
    A &= \text{silu\_scale} \cdot \text{MASK} \odot \text{SiLU}(X) \\
    GV &= \text{grad} \cdot V^{T} \\
    dP &= \alpha \cdot \text{silu\_scale} \cdot \text{MASK} \odot \text{SiLU}'(X) \odot GV \\
    qGrad &= dP \cdot K \\
    kGrad &= dP^{T} \cdot Q \\
    vGrad &= A^{T} \cdot \text{grad} \\
    dRab &= dP
    \end{aligned}
  $$

  其中对每个 batch 和 head，$Q$、$K$、$V$ 分别为形如 `(Lq, Dqk)`、`(Lk, Dqk)`、`(Lk, Dv)` 的输入张量（全局按 packed TND 拼接）；$\text{grad}$ 为形如 `(Lq, Dv)` 的上游输出梯度；$\text{RAB}$ 为可选相对注意力偏置，形如 `(maxLq, maxLk)`（未启用 RAB 时省略该项且不输出 `dRab`）；$\text{MASK}$ 为形如 `(Lq, Lk)` 的掩码矩阵（无掩码时为全 1，右下对齐因果掩码保留 `k <= q + Lk - Lq`）；$\alpha$ 与 $\text{silu\_scale}$ 为标量缩放系数；$qGrad$、$kGrad$、$vGrad$ 及可选的 $dRab$ 分别为对应输出梯度，维度与 $Q$、$K$、$V$、$\text{RAB}$ 一致。

- 支持产品型号：Ascend 950PR&950DT系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `Q` | Input | `(totalQ, H, Dqk)` | `fp16 / bf16` | Query 输入张量，packed TND 布局 |
| `K` | Input | `(totalK, H, Dqk)` | `fp16 / bf16` | Key 输入张量，packed TND 布局，数据类型与 `Q` 一致 |
| `V` | Input | `(totalK, H, Dv)` | `fp16 / bf16` | Value 输入张量，packed TND 布局，数据类型与 `Q` 一致 |
| `grad` | Input | `(totalQ, H, Dv)` | `fp16 / bf16` | 上游输出梯度，packed TND 布局，数据类型与 `Q` 一致 |
| `RAB` | Input | `(B, H, maxLq, maxLk)` | `fp16 / bf16` | 可选相对注意力偏置（启用 `--rab 1` 时生效），数据类型与 `Q` 一致 |
| `seqOffsetsQ` | Input | `(B + 1)` | `int32` | Query 序列各 batch 的 packed token 前缀和偏移 |
| `seqOffsetsK` | Input | `(B + 1)` | `int32` | Key/Value 序列各 batch 的 packed token 前缀和偏移 |
| `qGrad` | Output | `(totalQ, H, Dqk)` | `fp16 / bf16` | Query 梯度输出，packed TND 布局，数据类型与 `Q` 一致 |
| `kGrad` | Output | `(totalK, H, Dqk)` | `fp16 / bf16` | Key 梯度输出，packed TND 布局，数据类型与 `Q` 一致 |
| `vGrad` | Output | `(totalK, H, Dv)` | `fp16 / bf16` | Value 梯度输出，packed TND 布局，数据类型与 `Q` 一致 |
| `dRab` | Output | `(B, H, maxLq, maxLk)` | `fp16 / bf16` | 可选相对注意力偏置梯度（启用 `--rab 1` 时输出），数据类型与 `Q` 一致 |

## 使用范围说明

本样例为 Ascend 950 上的 HSTU 注意力反向传播算子样例，在单个 MIX_AIC_1_2 Kernel 内完成 QK/GV 计算、SiLU 反向与梯度写回；相对基础矩阵乘样例扩展了变长序列、可选相对注意力偏置与右下对齐因果掩码能力，不包含前向计算。

支持范围：

- `B`、`H` 及每个样本的实际长度 `Lq`、`Lk` 均须大于 0。
- `seqOffsetsQ` 和 `seqOffsetsK` 均从 0 开始，分别累计各样本 Q 和 K 的实际 token 长度。
- `maxLq` 和 `maxLk` 须分别覆盖全部样本的实际序列长度。
- 因果掩码保留 `k <= q + Lk - Lq` 的位置，使用当前样本的实际长度计算。
- 编译期头维度通过编译宏 `HSTU_BACKWARD_HEAD_DIM_QK` 和 `HSTU_BACKWARD_HEAD_DIM_V` 设置，默认均为 `64`，两者可不同，均须为 `16` 到 `256`（含）之间且 16 对齐（16 的倍数）。

## 代码组织

```text
104_ascend950_hstu_backward
├── CMakeLists.txt
├── README.md
├── README_en.md                # 英文样例说明文档
├── ascend950_hstu_backward.md  # 算子分层架构与数据流设计文档
├── hstu_backward.cpp           # 样例主程序，构造输入、管理设备资源并校验梯度
└── hstu_backward_tiling.h      # 编译期头维度分块选择、工作区规划与内核分派头文件
```

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
104_ascend950_hstu_backward [--device <id>] [--dtype <fp16|bf16>] [--causal <0|1>] [--rab <0|1>]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `--device` | `0` | 指定运行设备 ID |
| `--dtype` | `fp16` | 输入输出数据类型，支持 `fp16` 和 `bf16` |
| `--causal` | `0` | 掩码模式：`0` 为无掩码，`1` 为右下对齐因果掩码 |
| `--rab` | `1` | 是否启用相对注意力偏置（RAB）及 `dRab` 输出：`0` 为关闭，`1` 为启用 |

### 执行示例

1. 加载 CANN 环境，并在项目根目录编译样例代码生成相应的算子可执行文件（Ascend 950 需指定 `-DCATLASS_ARCH=3510`；如需修改头维度，可通过 `CMAKE_ASC_FLAGS` 附加 `-DHSTU_BACKWARD_HEAD_DIM_QK=<值> -DHSTU_BACKWARD_HEAD_DIM_V=<值>`）。

    ```bash
    source /path/to/cann/set_env.sh
    bash scripts/build.sh 104_ascend950_hstu_backward -DCATLASS_ARCH=3510
    ```

2. 切换到可执行文件的编译目录 `output/bin`，执行算子样例程序（设备号根据可见设备调整，host 按数据类型与掩码选择对应预编译入口）。

    ```bash
    cd output/bin
    # FP16 默认模式（device=0, dtype=fp16, causal=0, rab=1）
    ./104_ascend950_hstu_backward

    # BF16 + 因果掩码 + RAB 模式
    ./104_ascend950_hstu_backward --device 0 --dtype bf16 --causal 1 --rab 1
    ```

3. 样例构造单头输入（Q 长度 5，K 长度 3，每行首元素为 1、其余为 0；启用 RAB 时偏置为 1），分配工作区并启动一次内核后，对照 CPU 按有效 Q/K 位置累计的期望值逐项检查所有梯度。执行结果如下，说明样例执行成功，精度通过：

    ```text
    Gradient check passed
    ```

## 补充说明

- **库侧 Kernel 与设计文档**：核内计算与梯度汇总由 `include/catlass/gemm/kernel/hstu_backward.hpp` 组织，各层职责与数据流详见 [算子设计说明](ascend950_hstu_backward.md)。
- **头维度联动说明**：调整头维度编译宏后需重新编译本样例及需要使用的 104 预编译库。PyTorch optest 从加载的库读取两个头维度并构造输入，ATK 用例的输入维度需与该库一致。四条 PyTorch 调用路径由 `tests/optest/tests/test_104_ascend950_hstu_backward.py` 覆盖。

### PyTorch optest 验证

五个 optest 用例将设备输出与 FP32 CPU 参考结果按输出类型舍入后逐元素比较。FP16 使用 `rtol=0.002, atol=0.0002`，BF16 使用 `rtol=0.012, atol=0.001`。填充区和因果掩码排除的 `dRab` 元素必须严格为零。

在 Ascend 950PR、CANN 9.1.0-beta.1 上，分别以 `Dqk/Dv=64/64`、`256/128` 运行五个用例。每个用例使用八个种子（原种子分别加 0、100、…、700），共 80 组。下表列出各梯度的最大绝对误差。在参考值绝对值至少为 0.01 的元素中，FP16 的最大相对误差为 1.004%（dQ），BF16 为 3.371%（dK）。

| 输出类型 | dQ | dK | dV | dRab |
| --- | ---: | ---: | ---: | ---: |
| FP16 | 4.88e-4 | 4.88e-4 | 9.77e-4 | 2.44e-4 |
| BF16 | 1.95e-3 | 3.91e-3 | 1.95e-3 | 4.88e-4 |

如果 optest 的流同步失败，104 入口抛出包含 ACL 错误码的 C++ 异常。工作区池继续持有该次调用的 `deviceTiling` 和 `dqAccum`，因为此时无法确认设备已停止访问它们。这两块工作区会保留到测试进程退出。在同一进程反复重试会累积设备内存。遇到该异常时应结束该测试进程，重新启动后再运行。
