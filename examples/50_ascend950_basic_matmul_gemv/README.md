# BasicMatmulGemv Example Readme

## 功能说明

- 算子功能：完成基础矩阵向量乘（GEMV）计算。左矩阵退化为单行向量，按一维向量布局搬运参与计算，右矩阵与输出仍为二维布局。
- 计算公式：

  $$
    \begin{aligned}
    C &= A \times B \\
    C_{j} &= \Sigma_{k} A_{k}B_{k,j}
    \end{aligned}
  $$

  其中$A$是形如`(1,k)`的输入行向量，$B$是形如`(k,n)`的输入矩阵，$C$是形如`(1,n)`的输出行向量。

- 支持产品型号：Ascend 950PR&950DT系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `A` | Input | `(1,k)` | `fp32` | 左向量，layout 支持 `VectorLayout` |
| `B` | Input | `(k,n)` | `fp32` | 右矩阵，layout 支持 `ColumnMajor`，数据类型与左矩阵一致 |
| `C` | Output | `(1,n)` | `fp32` | 矩阵向量乘结果，layout 支持 `RowMajor` |

本样例固定使用 `fp32` 输入输出，A、B、C 的 layout 分别为 `VectorLayout`、`ColumnMajor`、`RowMajor`，不提供转置与 NZ 格式输入开关；调整数据类型或布局需修改样例源码后重新编译。

## 使用范围说明

本样例在 `00_basic_matmul` 基线之上把左矩阵退化为单行向量（GEMV），A 按一维向量布局搬运，未在 M 轴引入多行切分。

支持范围：

- `m` 须为 `1`；其它取值在设备初始化之前被拒绝并返回非零状态。
- `m`、`n`、`k` 须为正整数且不超过 `UINT32_MAX`；0 值、负数、非数字与超上限取值在参数解析阶段被拒绝，不会进入设备初始化。

推荐范围：

- `k <= 2048`

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
50_ascend950_basic_matmul_gemv [m] [n] [k] [deviceId]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `m` | 无 | A 向量的 m 轴大小，须为 `1` |
| `n` | 无 | B 矩阵的 n 轴大小 |
| `k` | 无 | A/B 矩阵的 k 轴大小 |
| `deviceId` | `0` | 指定运行设备 ID |

### 执行示例

1. 进入项目根目录，编译样例代码生成相应的算子可执行文件（本样例为 Ascend 950 算子，需指定 `-DCATLASS_ARCH=3510`）。

    ```bash
    bash scripts/build.sh 50_ascend950_basic_matmul_gemv -DCATLASS_ARCH=3510
    ```

2. 切换到可执行文件的编译目录 `output/bin`，执行算子样例程序。

    ```bash
    cd output/bin
    ./50_ascend950_basic_matmul_gemv 1 128 127 0
    ```

3. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    Compare success.
    ```

## 补充说明

本样例默认使用 `Gemm::MmadPingpong` DispatchPolicy，其模板参数如下：

| 模板参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `ArchTag` | 无 | 指定架构型号 |
| `ENABLE_UNIT_FLAG` | `false` | 是否开启 UnitFlag |
| `USE_HF32_MODE` | `false` | 是否启用 HF32，仅 `fp32` 类型支持 |
| `L0C_STAGES` | `1` | 指定 L0C 的缓冲区数量，设置为 2 即可启用 L0C 双缓冲 |
| `ENABLE_L1_RESIDENT` | `false` | 是否开启 L1 常驻 |
| `L1A_STAGES` | `2` | L1 上加载矩阵 A 的 Buffer 数量，本样例为 `1` |
| `L1B_STAGES` | `2` | L1 上加载矩阵 B 的 Buffer 数量，本样例为 `1` |
| `L0A_STAGES` | `2` | L0 上加载矩阵 A 的 Buffer 数量，本样例为 `1` |
| `L0B_STAGES` | `2` | L0 上加载矩阵 B 的 Buffer 数量，本样例为 `1` |

本样例的 `L1TileShape` 为 `(128, 128, 256)`，`L0TileShape` 为 `(128, 128, 128)`，分核使用 `GemmIdentityBlockSwizzle<3, 1>`。

设矩阵 Shape 为 `M N K`，L1 上的分块大小为 `m1 n1 k1`，M 方向的分块数量 `mTiles = CeilDiv(M, m1)`，N 方向的分块数量 `nTiles = CeilDiv(N, n1)`。本样例的 M 恒为 1，即 `mTiles = 1`；当 `nTiles > CoreNum` 且 `K < 2 * k1` 时可选择开启 `ENABLE_L1_RESIDENT`，此时还可以设置 `L0C_STAGES = 2`（需要关闭 `ENABLE_UNIT_FLAG`），如果空间不足无法设置 `L0C_STAGES = 2`，则将 `n1` 设置为原来的一半。

环境准备与通用编译流程参考[快速开始](../../docs/zh/1_Practice/01_quick_start.md#编译执行)。
