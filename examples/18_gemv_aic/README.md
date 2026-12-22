# GemvAic Example Readme

## 功能说明

- 算子功能：使用 AIC 计算矩阵与向量的乘积，再通过向量计算完成缩放和加法。
- 计算公式：

  $$
    \begin{aligned}
    Z &= \alpha A X + \beta Y
    \end{aligned}
  $$

  其中 $A$ 为形状为 `(m,n)` 的矩阵，$X$ 为长度为 `n` 的向量，$Y$ 和 $Z$ 为长度为 `m` 的向量，$\alpha$ 和 $\beta$ 为标量。

- 支持产品型号：Atlas A2/A3系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `A` | Input | `(m,n)` | `fp32` | 输入矩阵，layout 支持 `RowMajor`，不转置 |
| `X` | Input | `(n,)` | `fp32` | 输入向量，layout 支持 `VectorLayout` |
| `Y` | Input | `(m,)` | `fp32` | 加法输入向量，layout 支持 `VectorLayout`，与 `Z` 复用设备缓冲区 |
| `alpha` | Input | 标量 | `fp32` | 矩阵向量乘积的缩放系数，由程序在 `[-1, 1]` 内随机生成 |
| `beta` | Input | 标量 | `fp32` | 向量 `Y` 的缩放系数，由程序在 `[-1, 1]` 内随机生成 |
| `Z` | Output | `(m,)` | `fp32` | 缩放相加后的输出向量，layout 支持 `VectorLayout` |

## 使用范围说明

本样例计算矩阵与向量的乘积，并融合缩放与向量加法。

支持范围：

- `m`、`n` 为正整数，命令行上限为 `INT_MAX`，实际规模受主机和设备可用内存限制。

推荐范围：

- `m` 取 32 的倍数，`n` 取 512 的倍数，以匹配 L1 分块。

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
18_gemv_aic [m] [n] [deviceId]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `m` | 无 | 矩阵 `A` 的行数 |
| `n` | 无 | 矩阵 `A` 的列数 |
| `deviceId` | `0` | 指定运行设备ID |

### 执行示例

1. 进入项目根目录，编译样例代码生成相应的算子可执行文件。

    ```bash
    bash scripts/build.sh 18_gemv_aic
    ```

2. 切换到可执行文件的编译目录 `output/bin`，执行算子样例程序。

    ```bash
    cd output/bin
    ./18_gemv_aic 256 512 0
    ```

3. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    Compare success.
    ```
