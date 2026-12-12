# Syrk Example Readme

## 功能说明

- 算子功能：执行批量对称秩 K 更新。常规版支持原矩阵与其转置相乘并累加残差，批量基础版使用两个独立操作数，多项式版增加缩放、残差和对角项。
- 计算公式：

  $$
  \begin{aligned}
  D_\mathrm{regular} &= \alpha X X^T + \beta Y \\
  D_\mathrm{basic} &= \operatorname{sym}_{\mathrm{lower}}(X X_t^T) \\
  D_\mathrm{poly} &= \operatorname{sym}_{\mathrm{lower}}(\alpha X X_t^T + \beta R) + \delta I
  \end{aligned}
  $$

  其中输入 $X$ 和 $X_t$ 的逻辑形状为 `(batch,m,k)`，$Y$、$R$ 和输出 $D$ 的形状为 `(batch,m,m)`。`sym_lower` 表示将下三角结果镜像到上三角。

- 支持产品型号：Ascend 950PR&950DT系列产品。

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `X` | Input | `(batch,m,k)` | `bf16` | 左矩阵，layout 支持 `RowMajor` |
| `Xt` | Input | `(batch,m,k)` | `bf16` | 批量基础版和多项式版的独立右操作数，参与乘法时对应列主序右矩阵 |
| `Y` | Input | `(batch,m,m)` | `bf16` | 常规版的对称输入，layout 支持 `RowMajor` |
| `R` | Input | `(batch,m,m)` | `bf16` | 多项式版的对称残差，layout 支持 `RowMajor` |
| `D` | Output | `(batch,m,m)` | `bf16` / `fp32` | 对称结果，layout 支持 `RowMajor`。批量基础版输出 fp32，另外两版输出 bf16 |

## 使用范围说明

本样例在基础矩阵乘的基础上按下三角调度，再将结果写到对称位置。

支持范围：

- 批量基础版和多项式版满足 `32 <= m <= 8192`、`0 < k <= 65536`，且 `batch*m*k` 和 `batch*m*m` 均小于等于 67108864。
- 上述两个变体的 `--splitk` 取 `1`、`2`、`4`、`8`、`16` 或 `32`。大于 1 时，M 须为 32 的倍数，K 较短时实际切片数量可能减少。

推荐范围：

- `k <= 2048`。

## 代码组织

```text
84_ascend950_syrk
├── README.md
├── syrk_tla.cpp  # 常规批量 SYRK
├── batched_basic_syrk.cpp  # 支持独立操作数的批量基础版
├── syrk_polynomial.cpp  # 多项式版
├── syrk_example.h  # 变体参数、数据和结果校验
├── syrk_splitk.h  # Split-K 调度
└── CMakeLists.txt
```

## 使用示例

### 命令行参数

```bash
# 常规版
84_ascend950_syrk m k [device_id]
84_ascend950_syrk m k batch alpha beta [device_id]
```

```bash
# 批量基础版
84_ascend950_batched_basic_syrk m k batch [device_id] [--splitk N]
```

```bash
# 多项式版
84_ascend950_syrk_polynomial m k batch alpha beta diagonal [device_id] [--splitk N]
```

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `m` | 无 | 输入矩阵行数及输出边长 |
| `k` | 无 | 归约维度 |
| `batch` | 常规版短参数形式为 1 | 批次数 |
| `alpha` | 常规版短参数形式为 1.0 | 矩阵乘缩放系数 |
| `beta` | 常规版短参数形式为 1.0 | 残差缩放系数 |
| `diagonal` | 无 | 多项式版对角增量 |
| `device_id` | 0 | NPU 设备 ID |
| `--splitk` | 1 | 批量基础版和多项式版的 K 切片数 |

### 执行示例

1. 从项目根目录编译三个可执行变体。

    ```bash
    bash scripts/build.sh 84_ascend950_syrk -DCATLASS_ARCH=3510
    bash scripts/build.sh 84_ascend950_batched_basic_syrk -DCATLASS_ARCH=3510
    bash scripts/build.sh 84_ascend950_syrk_polynomial -DCATLASS_ARCH=3510
    ```

2. 切换到 `output/bin` 运行。程序自行生成输入和参考结果。

    ```bash
    cd output/bin
    # 常规版
    ./84_ascend950_syrk 1024 1024 1 1.0 1.0 0
    # 批量基础版
    ./84_ascend950_batched_basic_syrk 300 513 2 0
    # 多项式版
    ./84_ascend950_syrk_polynomial 160 513 2 0.75 -0.25 1.25 0
    ```

3. 精度通过时输出包含：

    ```text
    Compare success
    ```

## 补充说明

常规版的 AIC 按下三角分块计算，将 FP32 中间结果与转置写入逐核双缓冲 workspace。AIV 通过 `BlockEpilogueSyrkAxpby` 读取中间结果，完成矩阵缩放及残差累加。编译流程见[快速入门](../../docs/zh/1_Practice/01_quick_start.md#编译执行)。
