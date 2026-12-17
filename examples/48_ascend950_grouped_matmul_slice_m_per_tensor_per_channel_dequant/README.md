# GroupedMatmulSliceMPerTensorPerChannelDequant Example Readme

## 功能说明

- 算子功能：将 A 矩阵按 M 轴切分为多个分组，每个分组与对应的 B 分块完成矩阵乘，并在 Fixpipe 搬出时按 per-tensor 或 per-channel 粒度将结果反量化为 `fp16`；分组边界由累加形式的 `GroupList` 给出。
- 计算公式：

  $$
    \begin{aligned}
    C^{(g)} &= A^{(g)} \times B^{(g)} \\
    C_{i,j} &= \left(\sum_{k} A_{i,k}B^{(g)}_{k,j}\right) \times S_j
    \end{aligned}
  $$

  其中 $A$ 为形如 `(m,k)` 的输入矩阵，$B$ 为形如 `(g,k,n)` 的分组输入矩阵，$C$ 为形如 `(m,n)` 的输出矩阵；$A^{(g)}$ 是 A 在第 g 个分组内的 M 段，$B^{(g)}$ 是 B 的第 g 个分块，$S_j$ 是第 j 列的缩放因子。per-tensor 模式下各列使用同一标量缩放因子，per-channel 模式下第 j 列使用独立的 $S_j$。

- 支持产品型号：Ascend 950PR&950DT系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `A` | Input | `(m,k)` | `int8` | 左矩阵，layout 支持 `RowMajor` |
| `B` | Input | `(g,k,n)` | `int8` | 分组右矩阵，第 g 个分块与 A 的第 g 个 M 段相乘，layout 支持 `RowMajor` |
| `GroupList` | Input | `(g,)` | `int64` | M 轴分组的累加边界，第 g 个元素为前 g 组的 M 行数之和 |
| `PerChannelScale` | Input | `(n,)` | `uint64_t` | per-channel 缩放因子，第 j 个元素承载第 j 列的 fp32 缩放因子 |
| `scalePerTensor` | Input | `()` | `fp32` | per-tensor 模式使用的标量缩放因子 |
| `C` | Output | `(m,n)` | `fp16` | 分组矩阵乘并反量化后的结果，layout 支持 `RowMajor` |

## 使用范围说明

本样例在 `00_basic_matmul` 基线之上按 M 轴分组执行矩阵乘，并在 Fixpipe 搬出时完成反量化；数据类型与布局组合不可切换，不提供转置与 NZ 格式输入开关，调整时需修改样例源码并重新编译。

支持范围：

- `GroupList` 为长度等于分组数的非递减累加边界，末项须等于 m；分组数须大于 0 且不大于 m。
- `PerChannelScale` 的元素个数须等于 n；per-tensor 模式不使用该输入。
- `quantMode` 仅支持 `0`（per-tensor）与 `1`（per-channel），其它取值在参数解析阶段被拒绝，不会进入设备初始化。

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
48_ascend950_grouped_matmul_slice_m_per_tensor_per_channel_dequant group_count m n k quant_mode [device_id]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `group_count` | 无 | M 轴分组数，须大于 0 且不大于 m |
| `m` | 无 | A 矩阵的 M 轴大小 |
| `n` | 无 | B 矩阵的 N 轴大小 |
| `k` | 无 | A/B 矩阵的 K 轴大小 |
| `quant_mode` | 无 | 反量化模式：`0` 为 per-tensor，`1` 为 per-channel |
| `device_id` | `0` | 指定运行设备 ID |

### 执行示例

1. 进入项目根目录，编译样例代码生成相应的算子可执行文件（本样例为 Ascend 950 算子，需指定 `-DCATLASS_ARCH=3510`）。

    ```bash
    bash scripts/build.sh 48_ascend950_grouped_matmul_slice_m_per_tensor_per_channel_dequant -DCATLASS_ARCH=3510
    ```

2. 切换到可执行文件的编译目录 `output/bin`，执行算子样例程序。

    ```bash
    cd output/bin
    # per-tensor 反量化
    ./48_ascend950_grouped_matmul_slice_m_per_tensor_per_channel_dequant 32 512 1024 2048 0 0
    # per-channel 反量化
    ./48_ascend950_grouped_matmul_slice_m_per_tensor_per_channel_dequant 32 512 1024 2048 1 0
    ```

3. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    Compare success.
    ```

## 补充说明

Fixpipe 随路量化/反量化：对于特定的输入输出数据类型，Fixpipe 支持在计算结果从 CO1 搬出到 Global Memory 时，通过配置量化/反量化模式与参数，对 C 矩阵元素执行量化或反量化操作。量化场景下 A、B 为 `fp16`、C 为 `int8_t`；反量化场景下 A、B 为 `int8_t`、C 为 `fp16`，即本样例的场景。示意图见 [Fixpipe 量化](../../docs/assets/images/fixpipe_quant.png) 与 [Fixpipe 反量化](../../docs/assets/images/fixpipe_dequant.png)。

Fixpipe 提供两种粒度的随路量化/反量化模式：per-tensor 对整个 Tensor 使用唯一缩放因子，可降低存储与计算成本，但精度相对较低；per-channel 对每个通道使用独立缩放因子，同一通道内共享同一缩放因子，精度更好，但存储与计算成本更高。

本样例默认使用 `Gemm::MmadDequant` DispatchPolicy，其模板参数如下：

| 模板参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `ArchTag` | 无 | 指定架构型号 |
| `ENABLE_UNIT_FLAG` | `false` | 是否开启 UnitFlag，本样例为 `true` |
| `USE_HF32_MODE` | `false` | 是否启用 HF32，仅 `fp32` 类型支持 |
| `L0C_STAGES` | `1` | 指定 L0C 的缓冲区数量，设置为 2 即可启用 L0C 双缓冲 |
| `ENABLE_L1_RESIDENT` | `false` | 是否开启 L1 常驻 |
| `L1A_STAGES` | `2` | L1 上加载矩阵 A 的 Buffer 数量 |
| `L1B_STAGES` | `2` | L1 上加载矩阵 B 的 Buffer 数量 |
| `L0A_STAGES` | `2` | L0 上加载矩阵 A 的 Buffer 数量 |
| `L0B_STAGES` | `2` | L0 上加载矩阵 B 的 Buffer 数量 |

本样例的 `L1TileShape` 为 `(256, 256, 256)`，`L0TileShape` 为 `(256, 256, 64)`，分核使用 `BlockSchedulerAswt`。

设矩阵 Shape 为 `M N K`，L1 上的分块大小为 `m1 n1 k1`，M 方向的分块数量 `mTiles = CeilDiv(M, m1)`，N 方向的分块数量 `nTiles = CeilDiv(N, n1)`，总任务数为 `taskBlocks = mTiles * nTiles`，在以下两种情况下可以选择开启 `ENABLE_L1_RESIDENT`：

1. `mTiles = 1`，且 `nTiles > CoreNum`，且 `K < 2 * k1`。此时还可以设置 `L0C_STAGES = 2`（需要关闭 `ENABLE_UNIT_FLAG`），如果空间不足无法设置 `L0C_STAGES = 2`，则将 `n1` 设置为原来的一半。
2. `nTiles = 1`，且 `mTiles > CoreNum`，且 `K < 2 * k1`。此时还可以设置 `L0C_STAGES = 2`（需要关闭 `ENABLE_UNIT_FLAG`），如果空间不足无法设置 `L0C_STAGES = 2`，则将 `m1` 设置为原来的一半。

环境准备与通用编译流程参考[快速开始](../../docs/zh/1_Practice/01_quick_start.md#编译执行)。
