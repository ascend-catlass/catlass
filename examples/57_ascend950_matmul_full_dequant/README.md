# MatmulFullDequant Example Readme

## 功能说明

- 算子功能：完成 int8 矩阵乘，并在搬出时按 X1 与 X2 各自的量化模式把 int32 的累加结果反量化为 `fp16`。AIC 核完成矩阵乘并把 L0C 上的结果搬到 UB，AIV 核按 M 方向 1:2 切分后完成缩放、加偏置与写回。
- 计算公式：

  $$
    \begin{aligned}
    C &= (A \times B) \times S^{x2} \times S^{x1} + Bias \\
    C_{i,j} &= \left(\sum_{k} A_{i,k}B_{k,j}\right) S^{x2}_{j} S^{x1}_{i} + Bias_{j}
    \end{aligned}
  $$

  其中$A$和$B$分别是形如`(m,k)`、`(k,n)`的 int8 输入矩阵，$C$是形如`(m,n)`的`fp16`输出矩阵；$S^{x2}_{j}$是 X2 的缩放因子，per-channel 模式下逐列取值、per-tensor 模式下为标量；$S^{x1}_{i}$是 X1 的缩放因子，per-token 模式下逐行取值、per-tensor 模式下为标量，X1 不使用量化模式时取 1；$Bias_{j}$是逐列偏置。

- 支持产品型号：Ascend 950PR&950DT系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `A` | Input | `(m,k)` | `int8` | 左矩阵（X1），layout 支持 `RowMajor` |
| `B` | Input | `(k,n)` | `int8` | 右矩阵（X2），layout 支持 `RowMajor`，数据类型与左矩阵一致 |
| `X1Scale` | Input | `(m,)` 或 `()` | `fp32` | X1 的缩放因子，per-token 模式下为长度`m`的向量、per-tensor 模式下为标量；X1 不使用量化模式时不读取 |
| `X2Scale` | Input | `(n,)` 或 `()` | `fp32` | X2 的缩放因子，per-channel 模式下为长度`n`的向量、per-tensor 模式下为标量 |
| `Bias` | Input | `(n,)` | `fp32` | 逐列偏置，仅在带`has_bias`时读取 |
| `C` | Output | `(m,n)` | `fp16` | 矩阵乘并反量化后的结果，layout 支持 `RowMajor` |

## 使用范围说明

本样例在`00_basic_matmul`基线之上把矩阵乘结果的反量化融合进搬出流程，数据类型与布局组合不可切换，不提供转置、NZ 格式输入与`deviceId`参数。

支持范围：

- X1 的量化模式、X2 的量化模式与 Bias 的组合仅支持下表列出的 8 种：

  | X1 的量化模式 | X2 的量化模式 | 带有 Bias |
  | --- | --- | --- |
  | per_token | per_tensor | 否 |
  | per_token | per_channel | 否 |
  | per_tensor | per_channel | 否 |
  | default | per_channel | 否 |
  | per_token | per_tensor | 是 |
  | per_token | per_channel | 是 |
  | default | per_tensor | 是 |
  | default | per_channel | 是 |

- `default`即`QuantMode::NONE`，表示 X1 不使用量化模式；它在 X2 上不受支持。
- `X1Scale`的元素个数在 per-token 模式下须等于`m`、在 per-tensor 模式下为 1；`X2Scale`的元素个数在 per-channel 模式下须等于`n`、在 per-tensor 模式下为 1；`Bias`的元素个数须等于`n`。
- `m`、`n`、`k`须为正整数且不超过`UINT32_MAX`，0 值、负数、非数字与超出范围的取值在参数解析阶段被拒绝，不会进入设备初始化。
- `m`、`n`、`k`不要求对齐到分块大小，尾块由`BlockSchedulerAswt`与 epilogue 处理。
- Kernel 的`CanImplement`要求`m`、`n`、`k`非 0、A/B/C/X2Scale 指针非空，并按量化模式要求 X1Scale 或 Bias 指针非空；epilogue 的各路 UB 缓冲（L0C 搬出缓冲、X1/X2 缩放因子、偏置与双缓冲反量化输出）之和超过 UB 容量时判定为不可实现，Ascend 950PR&950DT系列产品的 UB 容量为 248KB。

## 代码组织

```text
57_ascend950_matmul_full_dequant
├── README.md
├── matmul_full_dequant.cpp  # 主文件，int8 矩阵乘与反量化融合实现
├── scripts
│   └── gen_data.py  # 生成测试数据（input/ 与 output/）
└── CMakeLists.txt
```

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
57_ascend950_matmul_full_dequant [m] [n] [k] [x1_quant_mode] [x2_quant_mode] [has_bias]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `m` | 无 | 左矩阵`A`的 m 轴大小 |
| `n` | 无 | 右矩阵`B`的 n 轴大小 |
| `k` | 无 | `A`/`B`矩阵的 k 轴大小 |
| `x1_quant_mode` | 无 | X1 的量化模式，取值`per_token`、`per_tensor`或`default` |
| `x2_quant_mode` | 无 | X2 的量化模式，取值`per_tensor`或`per_channel` |
| `has_bias` | 无 | 可选，填写`has_bias`时读取`bias.bin`并在反量化结果上加偏置；不填表示不带偏置 |

生成测试数据命令行如下：

```bash
# 不带 Bias
python3 scripts/gen_data.py --shape "64 64 64" --x1_quant_mode per_token --x2_quant_mode per_channel

# 带 Bias
python3 scripts/gen_data.py --shape "64 64 64" --x1_quant_mode per_token --x2_quant_mode per_channel --has_bias
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `--shape` | 无 | 矩阵形状，以空格分隔的`m n k`，如`"64 64 64"` |
| `--x1_quant_mode` | 无 | X1 的量化模式，取值`per_token`、`per_tensor`或`default` |
| `--x2_quant_mode` | 无 | X2 的量化模式，取值`per_tensor`或`per_channel` |
| `--has_bias` | 不启用 | 携带时额外生成`input/bias.bin` |

### 执行示例

1. 进入项目根目录，编译样例代码生成相应的算子可执行文件（本样例为 Ascend 950 算子，需指定`-DCATLASS_ARCH=3510`）。

    ```bash
    bash scripts/build.sh 57_ascend950_matmul_full_dequant -DCATLASS_ARCH=3510
    ```

2. 生成测试数据，切换到可执行文件的编译目录`output/bin`并执行算子样例程序。

    ```bash
    cd examples/57_ascend950_matmul_full_dequant
    # 不带 Bias
    python3 scripts/gen_data.py --shape "64 64 64" --x1_quant_mode per_token --x2_quant_mode per_channel
    # 带 Bias
    # python3 scripts/gen_data.py --shape "64 64 64" --x1_quant_mode per_token --x2_quant_mode per_channel --has_bias
    cd ../../output/bin
    cp -r ../../examples/57_ascend950_matmul_full_dequant/input/ .
    cp -r ../../examples/57_ascend950_matmul_full_dequant/output/ .
    # 不带 Bias
    ./57_ascend950_matmul_full_dequant 64 64 64 per_token per_channel
    # 带 Bias
    # ./57_ascend950_matmul_full_dequant 64 64 64 per_token per_channel has_bias
    ```

3. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    Compare success.
    ```

## 补充说明

- 反量化的执行顺序为：先把 int32 的累加结果转成 fp32，按 X2 的缩放因子缩放，再按 X1 的缩放因子缩放，最后加 Bias 并转成`fp16`写回。
- 本样例使用`Gemm::MmadPingpong<ArchTag, true>`流水与`BlockSchedulerAswt`分核，`L1TileShape`为`(128, 256, 256)`、`L0TileShape`为`(128, 256, 128)`，AIV 侧的 epilogue 按 M 方向 1:2 切分。
- 环境准备与通用编译流程参考[快速开始](../../docs/zh/1_Practice/01_quick_start.md#编译执行)。
