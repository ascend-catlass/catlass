# MatmulSilu Example Readme

## 功能说明

- 算子功能：完成矩阵乘并在 epilogue 中融合 SiLU（Swish）激活，输出 `SiLU(A × B)`。
- 计算公式：

  $$
    \begin{aligned}
    D &= \mathrm{SiLU}(A \times B) \\
    \mathrm{SiLU}(x) &= x \times \mathrm{Sigmoid}(x) = \frac{x}{1 + e^{-x}}
    \end{aligned}
  $$

  其中 $A$、$B$ 分别是形如 `(m,k)`、`(k,n)` 的输入矩阵，$D$ 是形如 `(m,n)` 的输出矩阵。

- 支持产品型号：Atlas A2系列产品、Atlas A3系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `A` | Input | `(m,k)` | `fp16` | 左矩阵，layout 支持 `RowMajor` |
| `B` | Input | `(k,n)` | `fp16` | 右矩阵，layout 支持 `RowMajor` |
| `D` | Output | `(m,n)` | `fp16` | 矩阵乘并 SiLU 激活后的结果，layout 支持 `RowMajor` |

## 使用范围说明

本样例基于 `06_optimized_matmul`，在其基础上融合 SiLU epilogue（`TileElemWiseSilu`），L1 分块为 `(128,256,256)`，L0 分块为 `(128,256,64)`。

支持范围：

- `m`、`n`、`k` 须为正整数；取 0 时在命令行解析阶段报错退出。

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
28_matmul_silu [m] [n] [k] [deviceId]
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
    bash scripts/build.sh 28_matmul_silu
    ```

2. 切换到可执行文件的编译目录 `output/bin`，执行算子样例程序。

    ```bash
    cd output/bin
    ./28_matmul_silu 256 512 1024 0
    ```

3. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    Compare success.
    ```

## 补充说明

- SiLU（Swish）在实现中通过 `Sigmoid` 计算：`SiLU(x) = x * Sigmoid(x)`，`Sigmoid(x) = 1 / (1 + e^{-x})`；与 GELU 样例（27）共用同一套 epilogue 框架，仅激活函数不同。
- 编译执行的通用步骤可参考 [quickstart](../../docs/zh/1_Practice/01_quick_start.md#编译执行)。
