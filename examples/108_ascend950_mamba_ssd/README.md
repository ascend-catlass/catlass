# Mamba2Ssd Example Readme

## 功能说明

- 算子功能：实现 Mamba2 的分块 SSD（State Space Duality），支持 FP16、BF16、分组 B/C 系数、D 残差、Z 门控、非零初始状态，以及中间状态和最终状态输出；host 生成输入与 chunk 内前缀和，以 batch/head 为任务，同一任务的全部 chunk 由同一个 AI Core 顺序处理，AIC 完成四次矩阵乘，两个 AIV 完成向量运算和状态递推。
- 计算公式：

  $$
    \begin{aligned}
    H_t &= \exp(A_h\Delta_t)H_{t-1} + \Delta_t x_t b_t^{\mathsf T} \\
    y_t^{\mathrm{ssm}} &= H_t c_t
    \end{aligned}
  $$

  其中 $t$ 为 chunk 内的 token 位置，$A_h$ 为当前 head 的衰减参数，$\Delta_t$ 为离散步长，$x_t$、$b_t$、$c_t$ 分别为序列输入、状态写入系数和状态读出系数，$H_t$ 为递推状态，$y_t^{\mathrm{ssm}}$ 为状态读出结果；启用 D 残差时加上 $d\odot x_t$，启用 Z 门控时再乘以 $\operatorname{SiLU}(z_t)$。

- 支持产品型号：Ascend 950PR&950DT系列产品

## 样例参数说明

`Bsz` 为 batch 数，对应代码中的维度 `B`；`EH` 为展开后的 head 数，`G` 为 B/C 系数的分组数，`NC` 为 chunk 数。`L` 为 chunk 长度，`P` 为每个 head 的通道数，`N` 为状态维度；`P` 对应编译期参数 `MAMBA_SSD_D`。同组的 `EH / G` 个 head 共用 B/C 系数。张量按下表维序连续存储。

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `x` | Input | `(Bsz, EH, P, NC, L)` | `fp16 / bf16` | 序列输入，layout支持`RowMajor` |
| `B` | Input | `(Bsz, G, N, NC, L)` | `fp16 / bf16` | 状态写入系数，layout支持`RowMajor`，数据类型与 `x` 一致 |
| `C` | Input | `(Bsz, G, N, NC, L)` | `fp16 / bf16` | 状态读出系数，layout支持`RowMajor`，数据类型与 `x` 一致 |
| `delta` | Input | `(Bsz, EH, NC, L)` | `fp16 / bf16` | 每个 token 的离散步长，layout支持`RowMajor`，数据类型与 `x` 一致 |
| `cumsumDelta` | Input | `(Bsz, EH, NC, L)` | `fp32` | 每个 chunk 内包含当前位置的 `cumsum(A * delta)`，layout支持`RowMajor` |
| `D` | Input | `(EH, 1)` 或 `(EH, P)` | `fp16 / bf16` | `--has-d 1` 时启用，按 head 或按通道提供的残差系数，layout支持`RowMajor`，数据类型与 `x` 一致 |
| `Z` | Input | `(Bsz, EH, P, NC, L)` | `fp16 / bf16` | `--has-z 1` 时启用，SiLU 门控输入，layout支持`RowMajor`，数据类型与 `x` 一致 |
| `initialState` | Input | `(Bsz, EH, P, N)` | `fp16 / bf16` | `--has-initial-state 1` 时提供非零初态，缺省为零，layout支持`RowMajor`，数据类型与 `x` 一致 |
| `y` | Output | `(Bsz, EH, P, NC, L)` | `fp16 / bf16` | 序列输出，layout支持`RowMajor`，数据类型与 `x` 一致 |
| `intermediateStates` | Output | `(Bsz, EH, NC, P, N)` | `fp16 / bf16` | `--store-intermediate-state 1` 时输出每个 chunk 更新后的状态，layout支持`RowMajor`，数据类型与 `x` 一致 |
| `fState` | Output | `(Bsz, EH, P, N)` | `fp16 / bf16` | 最后一个 chunk 更新后的状态，layout支持`RowMajor`，数据类型与 `x` 一致 |

## 使用范围说明

本样例为 Ascend 950 上的 Mamba2 SSD 算子样例，相对 `00_basic_matmul` 基线扩展了分块状态递推、分组 B/C 系数、D 残差、Z 门控、可选初态与逐 chunk 状态输出；A 由调用方与 delta 相乘并在每个 chunk 内计算前缀和，作为 `cumsumDelta` 输入，每个 head 的状态各维共享同一衰减系数，不包含反向计算。

支持范围：

- 编译期参数：chunk 长度 `L`、通道数 `P`、状态维度 `N` 默认分别为 128、64、128，须满足 32 对齐及源码中的片上容量约束；更改形状需要重新编译。
- 运行时形状：`EH` 能被 `G` 整除，同组 `EH / G` 个 head 共用 B/C 系数；序列长度为 `NC * L`，只支持完整 chunk。
- 参数校验：host 在参数解析阶段会拒绝零值、负数、溢出等非法形状/`--repeat` 取值、不受支持的 `--dtype` 取值，以及 `--d-has-hdim 1` 未同时启用 `--has-d 1` 的情形，报错并以非零退出码结束；Kernel 入口进一步校验形状参数范围与 `EH % G == 0`。
- D、Z 与初态：D 支持关闭、按 head 广播或按通道提供，Z 为可选 SiLU 门控，`initialState` 缺省为零。
- 当 `NC * L > 65535` 时，GM 到 L1 的 ND2NZ 搬运采用逐行路径。

## 代码组织

```text
108_ascend950_mamba_ssd
├── README.md
├── README_en.md            # 英文使用说明
├── mamba_ssd.cpp           # 参数解析、输入生成、ACL 资源管理和结果导出
├── mamba_ssd_launch.hpp    # 数据类型与功能开关分派，组装并启动 Kernel
├── ssd_design.md           # 算法、数据布局和流水设计
└── CMakeLists.txt
```

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
108_ascend950_mamba_ssd B EH G NC [options]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `B` | 无，必填 | batch 数，对应 `batch`，须为正整数 |
| `EH` | 无，必填 | 展开后的 head 数，对应 `expandedHeads`，须为正整数 |
| `G` | 无，必填 | B/C 系数分组数，对应 `groupCount`，须为正整数且能整除 `EH` |
| `NC` | 无，必填 | chunk 数，对应 `chunkCount`，须为正整数 |
| `--dtype` | `bf16` | 低精度张量类型，支持 `fp16`、`bf16` |
| `--device` | `0` | 当前进程可见的设备 ID |
| `--seed` | `0` | 随机输入种子 |
| `--repeat` | `1` | 同一 stream 上重复执行的次数，须为正整数，并检查输出一致性 |
| `--verify` | `1` | 默认校验输出，纯性能测试可设为 `0` |
| `--has-d` | `0` | `1` 启用 D 残差 |
| `--d-has-hdim` | `0` | 启用 D 时，`0` 为按 head 广播，`1` 为按通道提供；取 `1` 时须同时启用 `--has-d 1` |
| `--has-z` | `0` | `1` 启用 Z 门控 |
| `--has-initial-state` | `0` | `1` 生成非零初态，`0` 使用零初态 |
| `--store-intermediate-state` | `0` | `1` 输出每个 chunk 的更新状态 |
| `--dump-dir` | 无 | 将输入和结果导出到指定的已存在目录 |
| `--help` | 无 | 打印参数说明 |

### 执行示例

1. 进入项目根目录，编译样例代码生成相应的算子可执行文件。

    ```bash
    bash scripts/build.sh -DCATLASS_ARCH=3510 108_ascend950_mamba_ssd
    ```

2. 切换到可执行文件的编译目录 `output/bin`，执行算子样例程序；`--dtype` 支持 `fp16` 和 `bf16` 两种变体。

    ```bash
    cd output/bin

    # FP16
    ./108_ascend950_mamba_ssd 1 8 2 32 --device 0 --dtype fp16 \
        --has-d 1 --d-has-hdim 1 --has-z 1

    # BF16
    ./108_ascend950_mamba_ssd 1 8 2 32 --device 0 --dtype bf16 \
        --has-d 1 --d-has-hdim 1 --has-z 1
    ```

3. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    [verify] RESULT: PASS
    ```

## 补充说明

### 精度校验

样例入口以 CPU FP64 逐 token 递推和同精度分块参考校验 Y、最终状态及启用时的中间状态，判据沿用 [check_precision](../../tests/mamba_ssd_reference.py) 的双标杆阈值。精度失败时输出 `[verify] RESULT: FAIL` 并返回非零退出码。校验在设备执行和计时结束后进行。

可执行文件调用构建时源码目录中的参考脚本，使用 `PATH` 中的 `python3`。默认使用临时目录保存校验数据，校验后删除；指定 `--dump-dir` 时保留导出文件。`--repeat` 检查重复执行的输出一致性，`SSD completed` 表示设备执行完成，随后输出精度校验结果。

### 库侧组件

| 文件 | 作用 |
| --- | --- |
| `include/catlass/gemm/kernel/mamba_ssd.hpp` | 任务调度、片上空间和跨组件同步 |
| [Gemm Block](../../include/catlass/gemm/block/) | 四个 Mmad 和状态前处理 |
| [Epilogue Block](../../include/catlass/epilogue/block/) | Intra、状态读出、状态更新和输出处理 |
| [Gemm策略](../../include/catlass/gemm/dispatch_policy.hpp)、[Epilogue策略](../../include/catlass/epilogue/dispatch_policy.hpp) | 组件分派策略和共享容量约定 |

矩阵乘和基础搬运复用 CATLASS Tile。向量计算在对应 Block 内完成，W、BTilde 和低精度状态使用带 Padding 的 NZ 布局写入 UB，再搬入紧密 L1。输入输出布局、计算公式和同步关系见 [设计说明](ssd_design.md)。英文使用说明见 [README_en.md](./README_en.md)。

### 编译期参数

L/D/N 通过 `MAMBA_SSD_L`、`MAMBA_SSD_D`、`MAMBA_SSD_N` 编译宏设置，其中 `MAMBA_SSD_D` 对应参数表中的通道数 `P`。更改形状需要重新编译，例如：

```bash
bash scripts/build.sh -DCATLASS_ARCH=3510 \
    '-DCMAKE_ASC_FLAGS=-DMAMBA_SSD_L=96 -DMAMBA_SSD_D=32 -DMAMBA_SSD_N=96' \
    108_ascend950_mamba_ssd
```

### 输入生成

Host 通过 `--seed` 为各张量建立独立的 `std::mt19937` 随机流，使用均匀分布生成输入，并使用实际低精度 delta 计算每个 chunk 内的 FP32 前缀和。`x`、`B`、`C` 取 `[-0.5, 0.5]`，`delta` 取 `[0.001, 0.01]`，`A` 取 `[-1.0, -0.1]`，`D` 取 `[0.1, 1.0]`，`Z` 取 `[-1.0, 1.0]`，`initialState` 取 `[-0.1, 0.1]`。Kernel 直接接收 `cumsumDelta`，其定义为包含当前位置的 `cumsum(A * delta)`。`Catlass::Gemm::Kernel::Mamba2SsdParams` 描述 GM 地址和运行时维度，调用方负责内存分配及 stream 同步。

### 测试

在配置好 Ascend 950 CANN 环境、需要 Python、pytest 和 NumPy 的 Linux 系统上，从仓库根目录运行样例回归：

```bash
DEVICE_ID=0 python3 -m pytest tests/test_example.py -k 108_ascend950_mamba_ssd -v
```

12 组计算用例覆盖 FP16/BF16、主要功能开关、分组、多 batch、核组复用和 NC 511/512/513。每组重复执行 3 次，检查输出一致性，并以 CPU FP64 逐 token 递推和同精度分块计算验证 Y、最终状态及启用时的中间状态。另有 2 组用例检查复用导出目录时的文件清理和结果精度。数值参考见 [mamba_ssd_reference.py](../../tests/mamba_ssd_reference.py)，测试只在 Ascend 950 上执行。
