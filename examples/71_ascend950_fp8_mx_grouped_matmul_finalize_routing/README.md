# FP8MxGroupedMatmulFinalizeRouting Example Readme

## 功能说明

- 算子功能：执行分组 MX FP8 矩阵乘，并按路由索引聚合加权结果。确定性版按列分块，非确定性版采用窗口调度并支持尾块拆分。
- 计算公式：

  $$
  \begin{aligned}
  C_p &= \operatorname{Dequant}(A_p)\operatorname{Dequant}(B_{g(p)}) + \mathrm{Bias}_{g(p)} \\
  \mathrm{Out}_{j,:} &= \sum_{p:\mathrm{RowIndex}_p=j}\mathrm{Logit}_p C_p + S_j
  \end{aligned}
  $$

  其中 $p$ 为输入行，$g(p)$ 为该行所属的分组。启用共享专家输入时，$S_j$ 为对应行的加权共享专家输出，其余行取零。

- 支持产品型号：Ascend 950PR&950DT系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `A` | Input | `(m,k)` | `float8_e4m3_t` / `float8_e5m2_t` | 左矩阵，layout 支持 `RowMajor` |
| `B` | Input | `(problem_count,k,n)` 或 `(problem_count,n,k)` | `float8_e4m3_t` / `float8_e5m2_t` | 分组右矩阵，数据类型与左矩阵一致，layout 支持 `RowMajor`（默认）和 `ColumnMajor` |
| `MxScaleA` | Input | `(m,ceil(k/64),2)` | `float8_e8m0_t` | 左矩阵微缩放因子 |
| `MxScaleB` | Input | `(problem_count,ceil(k/64),n,2)` 或 `(problem_count,n,ceil(k/64),2)` | `float8_e8m0_t` | 右矩阵微缩放因子，转置状态与 B 一致 |
| `GroupList` | Input | `(problem_count,)` | `int64` | 各组行数或前缀和 |
| `Bias` | Input | `(problem_count,n)` | `bf16` | 可选的分组偏置 |
| `Logit` | Input | `(m,)` | `fp32` | 路由行权重 |
| `RowIndex` | Input | `(m,)` | `int64` | 对应的输出行索引 |
| `SharedInput` | Input | `(batch/data_parallel_size,n)` | `bf16` | 可选的共享专家输入，行数取整数商 |
| `shared_input_weight` | Input | 标量 | `fp32` | 共享专家输入权重 |
| `shared_input_offset` | Input | 标量 | `uint32` | 共享专家输入映射到输出的起始行 |
| `Out` | Output | `(batch,n)` | `fp32` | 路由聚合结果，layout 支持 `RowMajor` |

## 使用范围说明

本样例在基础矩阵乘的基础上增加按 M 轴分组、微缩放和路由聚合。

支持范围：

- B 与 MxScaleB 的转置状态一致。路由索引位于 `[0,batch)`。
- 启用共享专家输入时，其行数须大于 0，起始行与行数之和须小于等于 `batch`。

推荐范围：

- `k <= 2048`。

## 代码组织

```text
71_ascend950_fp8_mx_grouped_matmul_finalize_routing
├── README.md
├── 71_ascend950_fp8_mx_grouped_matmul_finalize_routing.md  # 算子设计
├── fp8_mx_grouped_matmul_finalize_routing.cpp  # 确定性版
├── fp8_mx_grouped_matmul_finalize_routing_no_deter.cpp  # 非确定性版
├── gen_data_compare.py  # 生成数据并比对精度
└── CMakeLists.txt
```

## 使用示例

### 命令行参数

```bash
# 确定性版
./output/bin/71_ascend950_fp8_mx_grouped_matmul_finalize_routing problem_count m n k trans_b group_list_type enable_bias batch data_parallel_size enable_shared_input shared_input_weight shared_input_offset quant_type [device_id]
```

```bash
# 非确定性版
./output/bin/71_ascend950_fp8_mx_grouped_matmul_finalize_routing_no_deter problem_count m n k trans_b group_list_type enable_bias batch data_parallel_size enable_shared_input shared_input_weight shared_input_offset quant_type [device_id]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `problem_count` | 无 | 分组数 |
| `m` | 无 | 输入总行数 |
| `n` | 无 | 输出列数 |
| `k` | 无 | 归约维度 |
| `trans_b` | 无 | 0 为 RowMajor，1 为 ColumnMajor |
| `group_list_type` | 无 | 0 为前缀和，1 为各组行数 |
| `enable_bias` | 无 | 是否读取 Bias，取 0 或 1 |
| `batch` | 无 | 输出行数 |
| `data_parallel_size` | 无 | 数据并行数 |
| `enable_shared_input` | 无 | 是否读取共享专家输入，取 0 或 1 |
| `shared_input_weight` | 无 | 共享专家权重 |
| `shared_input_offset` | 无 | 共享专家输出起始行 |
| `quant_type` | 无 | `float8_e4m3fn` 或 `float8_e5m2` |
| `device_id` | 0 | 设备 ID |

生成测试数据命令行如下，脚本会运行对应变体并比对精度：

```bash
# 确定性版
python3 examples/71_ascend950_fp8_mx_grouped_matmul_finalize_routing/gen_data_compare.py problem_count m n k trans_b group_list_type enable_bias batch dp enable_shared_input shared_input_weight shared_input_offset quant_type device_id --deter
```

```bash
# 非确定性版
python3 examples/71_ascend950_fp8_mx_grouped_matmul_finalize_routing/gen_data_compare.py problem_count m n k trans_b group_list_type enable_bias batch dp enable_shared_input shared_input_weight shared_input_offset quant_type device_id
```

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `problem_count` | 无 | 分组数 |
| `m` | 无 | 输入总行数 |
| `n` | 无 | 输出列数 |
| `k` | 无 | 归约维度 |
| `trans_b` | 无 | 0 为 RowMajor，1 为 ColumnMajor |
| `group_list_type` | 无 | 0 为前缀和，1 为各组行数 |
| `enable_bias` | 无 | 是否读取 Bias，取 0 或 1 |
| `batch` | 无 | 输出行数 |
| `dp` | 无 | 数据并行数 |
| `enable_shared_input` | 无 | 是否读取共享专家输入，取 0 或 1 |
| `shared_input_weight` | 无 | 共享专家权重 |
| `shared_input_offset` | 无 | 共享专家输出起始行 |
| `quant_type` | 无 | `float8_e4m3fn` 或 `float8_e5m2` |
| `device_id` | 无 | 设备 ID，生成脚本要求显式指定 |
| `--deter` | 关闭 | 生成脚本专用，运行确定性变体 |

### 执行示例

1. 从项目根目录编译两个变体。

    ```bash
    # 确定性版
    bash scripts/build.sh 71_ascend950_fp8_mx_grouped_matmul_finalize_routing -DCATLASS_ARCH=3510
    # 非确定性版
    bash scripts/build.sh 71_ascend950_fp8_mx_grouped_matmul_finalize_routing_no_deter -DCATLASS_ARCH=3510
    ```

2. 从项目根目录生成输入、运行对应变体并进行精度比对。

    ```bash
    # 确定性版
    python3 examples/71_ascend950_fp8_mx_grouped_matmul_finalize_routing/gen_data_compare.py 4 128 128 128 0 0 0 16 2 0 0.0 0 float8_e5m2 0 --deter
    # 非确定性版
    python3 examples/71_ascend950_fp8_mx_grouped_matmul_finalize_routing/gen_data_compare.py 4 128 128 128 0 0 0 16 2 0 0.0 0 float8_e5m2 0
    ```

3. 精度通过时输出：

    ```text
    Compare success.
    ```

## 补充说明

### 特殊说明

- 当前example中的L1TileShape(256,256,256)和L0TileShape(256,256,128)。AIC完成矩阵乘后结果写入GM workspace，AIV从workspace读取进行后处理。
- groupList中未指定的部分将不会参与更新。如groupList为(3,4,5)，m为20，则仅前12行参与计算，其余行不影响输出。
- 当前实现为 mix kernel，CMakeLists.txt 中通过 `catlass_example_add_executable(... mix ...)` 指定，编译时需开启 `L2_CACHE_HINT` 宏定义。
- AIC/AIV通过CrossCore Flag实现tile粒度的流水线化交替执行，避免全局同步。

### 确定性版与非确定性版（no_deter）差异

| 对比项         | 确定性版                                                | 非确定性版（no_deter）                                                        |
| -------------- | ------------------------------------------------------- | ----------------------------------------------------------------------------- |
| Kernel         | `GroupedMxMatmulFinalizeRoutingTla`                   | `GroupedMxMatmulFinalizeRoutingNoDeterTla`                                  |
| BlockScheduler | `ColumnBlockSwizzle`（按列分块调度）                  | `GemmGroupedAswtTailSplitSwizzle`（滚动核分配 + 窗口调度）                  |
| BlockEpilogue  | `BlockEpilogueFinalizeRouting`（AIV按N维切分）        | `BlockEpilogueFinalizeRoutingNoDeter`（AIV按M维切分）                       |
| 尾块处理       | 无尾块拆分                                              | 支持尾部tile多核拆分（`UpdateTailTile`），最后一个group在满足条件时自动启用 |
| 可执行文件     | `71_ascend950_fp8_mx_grouped_matmul_finalize_routing` | `71_ascend950_fp8_mx_grouped_matmul_finalize_routing_no_deter`              |

- 非确定性版采用 `GemmGroupedAswtTailSplitSwizzle` 调度器，`startBlockIdx_` 跨 group 滚动，提升多核利用率和尾块负载均衡，适用于对确定性无要求的场景。
- 两版的输入参数、数据格式、精度计算逻辑完全一致，仅调度与AIV后处理切分方向不同。
