# PaddingMatmul Example Readme

## 功能说明

- 算子功能：通过显式补零将输入矩阵搬运到对齐的工作区，再执行矩阵乘计算。
- 计算公式：

  $$
    \begin{aligned}
    C &= A \times B \\
    C_{i,j} &= \Sigma_{l=0}^{k-1} A_{i,l}B_{l,j}
    \end{aligned}
  $$

  其中 $A$、$B$ 的逻辑形状分别为 `(m,k)`、`(k,n)`，$C$ 的形状为 `(m,n)`。

- 支持产品型号：Atlas A2系列产品、Atlas A3系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `A` | Input | `(m,k)` | fp16 | 左矩阵，layout 支持 `RowMajor` |
| `B` | Input | `(k,n)` | fp16 | 右矩阵，layout 支持 `ColumnMajor`，数据类型与左矩阵一致 |
| `C` | Output | `(m,n)` | fp16 | 补零后矩阵乘结果，layout 支持 `RowMajor` |

## 使用范围说明

本样例相对基础矩阵乘增加显式补零工作区，工作区对齐参数为 256，支持输入 K 维非对齐的情况。L1 分块为 `(128,256,256)`，L0 分块为 `(128,256,64)`。

推荐范围：

- `m >= 256`、`n >= 256`、`256 < k <= 3072`，且 K 轴非 512Byte 对齐。

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
04_padding_matmul [m] [n] [k] [deviceId]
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
    bash scripts/build.sh 04_padding_matmul
    ```

2. 切换到可执行文件的编译目录 `output/bin`，执行算子样例程序。

    ```bash
    cd output/bin
    ./04_padding_matmul 256 512 1024 0
    ```

3. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    Compare success.
    ```

## 补充说明

编译执行的通用步骤可参考 [quickstart](../../docs/zh/1_Practice/01_quick_start.md#编译执行)。推荐范围沿用原文所指的 `102_dynamic_optimized_matmul` 泛化工程路由结论；此处仅作为使用建议，不宣称超出该范围会被 `CanImplement` 拦截。
