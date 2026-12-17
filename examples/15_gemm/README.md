# Gemm Example Readme

## 功能说明

- 算子功能：完成带缩放系数的基础矩阵乘与残差累加计算，结果直接写回 X 矩阵。
- 计算公式：

  $$
    \begin{aligned}
    D &= \alpha \times (A \times B) + \beta \times X \\
    D_{i,j} &= \alpha \times \Sigma_{k} A_{i,k}B_{k,j} + \beta \times X_{i,j}
    \end{aligned}
  $$

  其中 $A$、$B$、$X$ 的逻辑形状分别为 `(m,k)`、`(k,n)`、`(m,n)`，输出 $D$ 形状为 `(m,n)`；$\alpha$、$\beta$ 为标量缩放系数。

- 支持产品型号：Atlas A2系列产品、Atlas A3系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `A` | Input | `(m,k)` | `fp32` | 左矩阵，layout 支持 `RowMajor` |
| `B` | Input | `(k,n)` | `fp32` | 右矩阵，layout 支持 `RowMajor` |
| `X` | Input | `(m,n)` | `fp32` | 残差矩阵，layout 支持 `RowMajor` |
| `alpha` | Input | `()` | `fp32` | 矩阵乘结果缩放系数 |
| `beta` | Input | `()` | `fp32` | 残差项缩放系数 |
| `D` | Output | `(m,n)` | `fp32` | 缩放累加结果，layout 支持 `RowMajor`，样例中写回 X 所在缓冲 |

## 使用范围说明

本样例相对基础矩阵乘增加 epilogue 缩放累加（`alpha`、`beta` 运行时随机生成，不从命令行传入）与 128 对齐的 workspace 布局，L1 分块为 `(128,128,128)`，L0 分块为 `(128,128,64)`。

支持范围：

- `m`、`n`、`k` 须为正整数；非正数或非数字入参在命令行解析阶段报错退出。

推荐范围：

- `k <= 2048`

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
15_gemm [m] [n] [k] [deviceId]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `m` | 无 | A 矩阵的 m 轴大小 |
| `n` | 无 | B 矩阵的 n 轴大小 |
| `k` | 无 | A/B 矩阵的 k 轴大小 |
| `deviceId` | `0` | 指定运行设备ID |

### 执行示例

1. 进入项目根目录，编译样例代码生成相应的算子可执行文件。

    ```bash
    bash scripts/build.sh 15_gemm
    ```

2. 切换到可执行文件的编译目录 `output/bin`，执行算子样例程序。

    ```bash
    cd output/bin
    ./15_gemm 256 512 1024 0
    ```

3. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    Compare success.
    ```

## 补充说明

编译执行的通用步骤可参考 [quickstart](../../docs/zh/1_Practice/01_quick_start.md#编译执行)。
