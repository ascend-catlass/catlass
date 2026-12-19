# GemvAiv Example Readme

## 功能说明

- 算子功能：完成矩阵向量乘计算
- 计算公式：

  $$
    z = \alpha(A \times x) + \beta y
  $$

  其中$A$是形如`(m,n)`的输入矩阵，$x$和$y$分别是形如`(n,)`、`(m,)`的输入向量，$z$是形如`(m,)`的输出向量，$\alpha$和$\beta$为标量。

- 支持产品型号：Atlas A2系列产品、Atlas A3系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `A` | Input | `(m,n)` | `fp32` | 输入矩阵，layout支持`RowMajor` |
| `x` | Input | `(n,)` | `fp32` | 输入向量 |
| `y` | Input | `(m,)` | `fp32` | 累加向量 |
| `alpha` | Input | `(1,)` | `fp32` | 乘积缩放系数 |
| `beta` | Input | `(1,)` | `fp32` | 累加系数 |
| `z` | Output | `(m,)` | `fp32` | 计算结果 |

## 使用范围说明

本样例为AIV核fp32矩阵向量乘实现，UB Tile大小为`32*512`。

推荐范围：

- `m ≥ 32、n ≥ 512`

## 使用示例

### 命令行参数

```bash
17_gemv_aiv [m] [n] [deviceId]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `m` | 无 | A 矩阵的 m 轴大小 |
| `n` | 无 | x 向量的 n 轴大小 |
| `deviceId` | `0` | 指定运行设备ID |

### 执行示例

1. 进入项目根目录，编译样例代码生成相应的算子可执行文件。

    ```bash
    bash scripts/build.sh 17_gemv_aiv
    ```

2. 切换到可执行文件的编译目录 `output/bin`，执行算子样例程序。

    ```bash
    cd output/bin
    ./17_gemv_aiv 256 512 0
    ```

3. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    Compare success.
    ```

## 补充说明

- 获取代码之后编译样例的完整流程可参考[quickstart](../../docs/zh/1_Practice/01_quick_start.md#编译执行)。
- `m`、`n` 任一小于或等于0时，程序输出 `Invalid argument: require <参数名> > 0, got "<原始输入>"`，并以非零退出码结束，不会启动算子。
