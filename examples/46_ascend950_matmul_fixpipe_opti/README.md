# MatmulFixpipeOpti Example Readme

## 功能说明

- 算子功能：基于 TLA 的 Ascend 950 矩阵乘计算。每个基本块计算完成后，L0C 中的结果经 L0C 到 UB 的数据通路搬出到 UB，再由 Vector 核写回 Global Memory。输出类型与累加器类型一致时启用双目标模式控制（dualDstCtrl），结果按 M 轴拆分为两路，并行写入同一 Cube 核对应的两个 Vector 核各自 UB，本样例输出与累加器同为 `fp32`，该模式生效；每个 Vector 核的 UB 独立启用双缓冲，使 L0C 到 UB 的搬运与 UB 到 Global Memory 的搬运重叠。分核采用 ASWT 调度，尾部基本块支持在核间拆分。
- 计算公式：

  $$
    \begin{aligned}
    C &= A \times B \\
    C_{i,j} &= \Sigma_{k} A_{i,k}B_{k,j}
    \end{aligned}
  $$

  其中 $A$ 和 $B$ 分别是形如 `(m,k)`、`(k,n)` 的输入矩阵，$C$ 是形如 `(m,n)` 的输出矩阵。

- 支持产品型号：Ascend 950PR&950DT系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `A` | Input | `(m,k)` | `fp16` | 左矩阵，layout 支持 `RowMajor` |
| `B` | Input | `(k,n)` | `fp16` | 右矩阵，layout 支持 `ColumnMajor`，数据类型与左矩阵一致 |
| `C` | Output | `(m,n)` | `fp32` | 经 Fixpipe 搬出的矩阵乘结果，layout 支持 `RowMajor` |

本样例固定使用 `fp16` 输入与 `fp32` 输出，A、B、C 的 layout 分别为 `RowMajor`、`ColumnMajor`、`RowMajor`，不提供转置与 NZ 格式输入开关；调整数据类型或布局需修改样例源码后重新编译。

## 使用范围说明

本样例在 `00_basic_matmul` 基线之上，将 L0C 结果改为经 UB 中转搬出，针对 Fixpipe 在 M、N 轴非对齐时搬出效率低的问题。

支持范围：

- `m`、`n`、`k` 须为正整数且不超过 `UINT32_MAX`；0 值、负数与非数字参数在参数解析阶段被拒绝，不会进入设备初始化。
- M、N 无需对齐到 L1 分块大小，尾部基本块按实际大小计算；Fixpipe 按 32Byte 对齐后的宽度搬出，补齐部分不写回 Global Memory。

推荐范围：

- M、N 非对齐的负载相对 `matmul_fixpipe` 有收益：`M=567、N=488、K=399` 时加速比为 1.03，`M=2058、N=2038、K=256` 时为 1.64；M、N 均对齐时（`M=2048、N=2048、K=256`）为 0.99，无收益。数据取自[设计文档](./matmul_fixpipe_opti.md)的性能收益表，测试环境为 Ascend 950、CANN 9.0.0。

## 代码组织

```text
46_ascend950_matmul_fixpipe_opti
├── README.md
├── matmul_fixpipe_opti.md  # 设计文档
├── matmul_fixpipe_opti.cpp  # 主文件
└── CMakeLists.txt
```

## 使用示例

### 命令行参数

```bash
46_ascend950_matmul_fixpipe_opti [m] [n] [k] [deviceId]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `m` | 无 | A 矩阵的 m 轴大小 |
| `n` | 无 | B 矩阵的 n 轴大小 |
| `k` | 无 | A/B 矩阵的 k 轴大小 |
| `deviceId` | `0` | 指定运行设备 ID |

### 执行示例

1. 进入项目根目录，编译样例代码生成相应的算子可执行文件（本样例为 Ascend 950 算子，需指定 `-DCATLASS_ARCH=3510`）。

    ```bash
    bash scripts/build.sh 46_ascend950_matmul_fixpipe_opti -DCATLASS_ARCH=3510
    ```

2. 切换到可执行文件的编译目录 `output/bin`，执行算子样例程序。

    ```bash
    cd output/bin
    ./46_ascend950_matmul_fixpipe_opti 2058 2038 256 0
    ```

3. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    Compare success.
    ```

## 补充说明

- 环境准备与通用编译流程参考[快速开始](../../docs/zh/1_Practice/01_quick_start.md#编译执行)。
