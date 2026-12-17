# MatmulGelu Example Readme

## 功能说明

- 算子功能：完成矩阵乘并在 epilogue 中融合 GELU 激活，输出 `Gelu(A × B)`；GELU 采用 tanh 近似形式。
- 计算公式：

  $$
    \begin{aligned}
    D &= \mathrm{Gelu}(A \times B) \\
    \mathrm{Gelu}(x) &= \frac{x}{1 + e^{-1.595769 \times (x + 0.044715 x^{3})}}
    \end{aligned}
  $$

  其中 $A$、$B$ 分别是形如 `(m,k)`、`(k,n)` 的输入矩阵，$D$ 是形如 `(m,n)` 的输出矩阵。tanh 近似到单 Sigmoid 形式的推导见「补充说明」。

- 支持产品型号：Atlas A2系列产品、Atlas A3系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `A` | Input | `(m,k)` | `fp16` | 左矩阵，layout 支持 `RowMajor` |
| `B` | Input | `(k,n)` | `fp16` | 右矩阵，layout 支持 `RowMajor` |
| `D` | Output | `(m,n)` | `fp16` | 矩阵乘并 GELU 激活后的结果，layout 支持 `RowMajor` |

## 使用范围说明

本样例基于 `06_optimized_matmul`，在其基础上融合 GELU epilogue（`TileElemWiseGelu`），L1 分块为 `(128,256,256)`，L0 分块为 `(128,256,64)`。

支持范围：

- `m`、`n`、`k` 须为正整数；取 0 时在命令行解析阶段报错退出。

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
27_matmul_gelu [m] [n] [k] [deviceId]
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
    bash scripts/build.sh 27_matmul_gelu
    ```

2. 切换到可执行文件的编译目录 `output/bin`，执行算子样例程序。

    ```bash
    cd output/bin
    ./27_matmul_gelu 256 512 1024 0
    ```

3. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    Compare success.
    ```

## 补充说明

- GELU（tanh 近似）到单 Sigmoid 形式的推导：

  $$
    \begin{aligned}
    \mathrm{Tanh}(x) &= \frac{e^{x}-e^{-x}}{e^{x}+e^{-x}} = 1 - 2 \times (1 - \mathrm{Sigmoid}(2x)) = 2 \times \mathrm{Sigmoid}(2x) - 1 \\
    \mathrm{Sigmoid}(x) &= \frac{1}{1 + e^{-x}}
    \end{aligned}
  $$

  令 $Z = \sqrt{2/\pi} \times (x + 0.044715 x^{3})$，代入 $\mathrm{Gelu}(x) = 0.5 x (1 + \mathrm{Tanh}(Z))$，化简得 $\mathrm{Gelu}(x) = x \times \mathrm{Sigmoid}(2Z)$。

  再取近似 $\sqrt{8/\pi} \approx 1.595769$，并展开 Sigmoid，最终得到实现使用的形式：

  $$
    \mathrm{Gelu}(x) = \frac{x}{1 + e^{-1.595769 \times (x + 0.044715 x^{3})}}
  $$

- 编译执行的通用步骤可参考 [quickstart](../../docs/zh/1_Practice/01_quick_start.md#编译执行)。
