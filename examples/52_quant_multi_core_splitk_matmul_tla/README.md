# QuantMultiCoreSplitkMatmulTla Example Readme

## 功能说明

- 算子功能：完成量化多核切 K 矩阵乘，归约各核心部分结果后应用逐通道、逐行反量化系数。
- 计算公式：

  $$
    \begin{aligned}
    D_{i,j} &= perTokenScale_i \times scale_j \times \Sigma_{l=0}^{k-1} A_{i,l}B_{l,j}
    \end{aligned}
  $$

  A、B、D 的形状分别为 `(m,k)`、`(k,n)`、`(m,n)`。

- 支持产品型号：Atlas A2系列产品、Atlas A3系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `A` | Input | `(m,k)` | int8 | 左矩阵，layout 支持 `RowMajor` |
| `B` | Input | 逻辑 `(k,n)`，物理 `(n,k)` | int8 | 右矩阵，layout 支持 `ColumnMajor` |
| `scale` | Input | `(1,n)` | fp32 | 逐通道反量化系数，layout 支持 `RowMajor` |
| `perTokenScale` | Input | `(1,m)` | fp32 | 逐行反量化系数，layout 支持 `RowMajor` |
| `D` | Output | `(m,n)` | bf16 | 多核部分和归约并反量化的结果，layout 支持 `RowMajor` |

## 使用范围说明

本样例将K划分到多个核心，再归约累加结果并反量化；使用TLA表达布局，L1分块为 `(128,256,512)`，L0分块为 `(128,256,128)`。当前可执行程序不提供dtype或layout运行时切换。

## 代码组织

```text
52_quant_multi_core_splitk_matmul_tla
├── README.md
├── 52_quant_multi_core_splitk_matmul_tla.md  # 设计文档
├── quant_multi_core_splitk_matmul_tla.cpp  # 量化多核切K矩阵乘
└── CMakeLists.txt
```

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
52_quant_multi_core_splitk_matmul_tla [m] [n] [k] [deviceId]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `m` | 无 | 左矩阵行数与输出行数 |
| `n` | 无 | 右矩阵列数与输出列数 |
| `k` | 无 | 矩阵乘归约维度 |
| `deviceId` | `0` | 指定运行设备ID |

### 执行示例

1. 进入项目根目录，编译样例代码生成相应的算子可执行文件。

    ```bash
    bash scripts/build.sh 52_quant_multi_core_splitk_matmul_tla
    ```

2. 切换到可执行文件的编译目录 `output/bin`，执行算子样例程序。

    ```bash
    cd output/bin
    ./52_quant_multi_core_splitk_matmul_tla 256 512 1024 0
    ```

3. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    Compare success.
    ```

## 补充说明

快速入门见[quickstart](../../docs/zh/1_Practice/01_quick_start.md#编译执行)，实现设计见[设计文档](52_quant_multi_core_splitk_matmul_tla.md)。样例在host侧生成输入并进行精度比较，性能分析须独立统计kernel运行时间。
