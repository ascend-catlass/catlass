# StridedBatchedMatmulTla Example Readme

## 功能说明

- 算子功能：执行具有独立矩阵跨度和 batch 跨度的批量矩阵乘，两个目标分别采用首维或中间维 batch 轴的 A。
- 计算公式：

  $$
    \begin{aligned}
    C_{b} &= A_{b} \times B_{b} \\
    C_{b,i,j} &= \Sigma_{l=0}^{k-1} A_{b,i,l}B_{b,l,j}
    \end{aligned}
  $$

  A、B、C 的逻辑形状分别为 `(batch,m,k)`、`(batch,k,n)`、`(batch,m,n)`，物理跨度由命令行指定。

- 支持产品型号：Atlas A2系列产品、Atlas A3系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `A` | Input | 逻辑 `(batch,m,k)` | fp16 | 左矩阵，layout 支持 `RowMajor`（默认）和 `ColumnMajor` |
| `B` | Input | 逻辑 `(batch,k,n)` | fp16 | 右矩阵，layout 支持 `RowMajor`（默认）和 `ColumnMajor` |
| `C` | Output | `(batch,m,n)` | fp16 | 批量矩阵乘结果，layout 支持 `RowMajor` |

## 使用范围说明

本样例使用 TLA 显式描述矩阵和 batch 跨度，L1 分块为 `(128,256,256)`，L0 分块为 `(128,256,64)`。

支持范围：

- 基础目标的 A/B batch 轴在首维；`45_strided_transposed_batched_matmul_tla` 的 A batch 轴位于矩阵两维之间。B 在两个目标中均为首维 batch。
- 所有 lda/ldb/ldc、strideA/B/C 单位为元素，均须为正。A/B 的最小 leading dimension 为 row 时的列数或 col 时的行数；中间维 batch 的 A 还须加上 `(batch-1)*strideA`。C 要求 `ldc >= n`。
- 首维 batch 的 stride 须覆盖完整矩阵的最后元素；C 要求 `strideC >= (m-1)*ldc+n`。默认跨度连续，可通过命令行增加Padding。

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
# 首维batch变体
45_strided_batched_matmul_tla batch m n k [deviceId] [lda ldb ldc] [strideA strideB strideC] [layoutA layoutB]
```

```bash
# A中间维batch变体
45_strided_transposed_batched_matmul_tla batch m n k [deviceId] [lda ldb ldc] [strideA strideB strideC] [layoutA layoutB]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `batch/m/n/k` | 无 | batch数量与逻辑矩阵维度 |
| `deviceId` | `0` | 指定运行设备ID |
| `lda/ldb/ldc` | 按布局推导的连续跨度 | 组内三个参数须一起提供，且须先提供deviceId |
| `strideA/strideB/strideC` | 按leading dimension推导 | 组内三个参数须一起提供，且须先提供lda/ldb/ldc |
| `layoutA/layoutB` | `row row` | 两个布局token须位于最后，支持row/col，大小写不敏感 |

### 执行示例

1. 在项目根目录分别编译两个变体。

    ```bash
    # 首维batch变体
    bash scripts/build.sh 45_strided_batched_matmul_tla
    ```

    ```bash
    # A中间维batch变体
    bash scripts/build.sh 45_strided_transposed_batched_matmul_tla
    ```

2. 从output/bin分别执行。

    ```bash
    cd output/bin
    # 首维batch变体
    ./45_strided_batched_matmul_tla 5 256 512 1024 0
    ```

    ```bash
    # A中间维batch变体，同样从output/bin运行
    ./45_strided_transposed_batched_matmul_tla 5 256 512 1024 0
    ```

3. 两个变体成功回显均为：

    ```text
    Compare success.
    ```

## 补充说明

快速入门见[quickstart](../../docs/zh/1_Practice/01_quick_start.md#编译执行)。物理排列由batch位置与矩阵layout共同决定：基础目标A在row/col时分别为(batch,m,k)/(batch,k,m)，中间维batch目标分别为(m,batch,k)/(k,batch,m)；B在row/col时分别为(batch,k,n)/(batch,n,k)。

原源码可修改transA/transB常量以探索其他batch轴布局；当前两个编译目标仅提供上述两种，其他组合需要改源码后重新编译，不作为运行时能力。以下保留stride/layout使用示例（从output/bin运行）：

```bash
./45_strided_batched_matmul_tla 5 256 512 1024 row col
./45_strided_batched_matmul_tla 5 256 512 1024 0 row col
./45_strided_batched_matmul_tla 5 256 512 1024 0 1100 600 600
./45_strided_batched_matmul_tla 5 256 512 1024 0 1100 600 600 300000 700000 500000
./45_strided_batched_matmul_tla 5 256 512 1024 0 1100 600 600 1200000 700000 500000 col row
```
