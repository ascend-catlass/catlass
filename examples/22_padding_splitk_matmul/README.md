# PaddingSplitkMatmul Example Readme

## 功能说明

- 算子功能：完成带 padding 的 split-K 矩阵乘。A、B 在 GM 搬入 L1 前按 256 元素对齐做 padding，K 轴再切分给多个核计算部分和，最终经 `SplitkReduceAdd` 累加并转为 fp16 输出；`m`、`n` 较小时可提高 Cube 核利用率。
- 计算公式：

  $$
    \begin{aligned}
    C &= A \times B \\
    C_{i,j} &= \Sigma_{k} A_{i,k}B_{k,j}
    \end{aligned}
  $$

  其中 $A$、$B$ 分别是形如 `(m,k)`、`(k,n)` 的输入矩阵，$C$ 是形如 `(m,n)` 的输出矩阵；K 轴切分后的部分和由 ReduceAdd 累加得到 $C$。

- 支持产品型号：Atlas A2系列产品、Atlas A3系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `A` | Input | `(m,k)` | `fp16` | 左矩阵，layout 支持 `RowMajor` |
| `B` | Input | `(k,n)` | `fp16` | 右矩阵，layout 支持 `ColumnMajor` |
| `C` | Output | `(m,n)` | `fp16` | 矩阵乘结果，layout 支持 `RowMajor`，内部按 fp32 累加后转为 fp16 |

## 使用范围说明

本样例为 `09_splitk_matmul` 的 padding 版本：A/B 按 256 元素（fp16 即 512B）对齐 padding 后沿 K 轴分核，部分和经 `SplitkReduceAdd` 累加并转为 fp16；L1 分块为 `(128,256,256)`，L0 分块为 `(128,256,64)`。当 `m > n` 时使用 swizzle 方向 0，否则使用方向 1。

支持范围：

- `m`、`n`、`k` 须为正整数；取 0 时在命令行解析阶段报错退出。

推荐范围：

- `ceil(m/128) * ceil(n/256) <= 12` 且 `k > 5120`，或 `ceil(m/128) * ceil(n/256) <= 2` 且 `k > 1024`
- `k` 非 512B 对齐时 padding 收益更明显

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
22_padding_splitk_matmul [m] [n] [k] [deviceId]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `m` | 无 | A 矩阵的 m 轴大小 |
| `n` | 无 | B 矩阵的 n 轴大小 |
| `k` | 无 | A/B 矩阵的 k 轴大小，同时是切分维度 |
| `deviceId` | `0` | 指定运行设备ID |

### 执行示例

1. 进入项目根目录，编译样例代码生成相应的算子可执行文件。

    ```bash
    bash scripts/build.sh 22_padding_splitk_matmul
    ```

2. 切换到可执行文件的编译目录 `output/bin`，执行算子样例程序。

    ```bash
    cd output/bin
    ./22_padding_splitk_matmul 256 512 5128 0
    ```

3. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    Compare success.
    ```

## 补充说明

- 本样例与 `09_splitk_matmul` 的区别在于 A/B 先做 padding 再切 K 分核，适用于 `m`、`n` 较小、K 非 512B 对齐的场景；具体路由结论以 `102_dynamic_optimized_matmul` 的泛化工程为准。
- 编译执行的通用步骤可参考 [quickstart](../../docs/zh/1_Practice/01_quick_start.md#编译执行)。
