# MatmulRelu Example Readme

## 功能说明

- 算子功能：完成矩阵乘并在 epilogue 中融合 ReLU 激活，输出 `ReLU(A × B)`；采用 `MmadAtlasA2Preload` 预取调度，并在 A/B 的 stride 非对齐时按 96KB 计算长度做搬入前 padding。
- 计算公式：

  $$
    \begin{aligned}
    out &= \mathrm{ReLU}(A \times B) \\
    out_{i,j} &= \max\left(0,\ \Sigma_{k} A_{i,k}B_{k,j}\right)
    \end{aligned}
  $$

  其中 $A$、$B$ 分别是形如 `(m,k)`、`(k,n)` 的输入矩阵，$out$ 是形如 `(m,n)` 的输出矩阵。

- 支持产品型号：Atlas A2系列产品、Atlas A3系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `A` | Input | `(m,k)` | `fp16` | 左矩阵，layout 支持 `RowMajor` |
| `B` | Input | `(k,n)` | `fp16` | 右矩阵，layout 支持 `ColumnMajor` |
| `C` | Output | `(m,n)` | `fp16` | 矩阵乘并 ReLU 激活后的结果，layout 支持 `RowMajor` |

## 使用范围说明

本样例基于 `06_optimized_matmul`，在其基础上融合 ReLU epilogue，并对 A/B 增加搬入前 padding（计算长度 96KB）。当 A 为 `RowMajor`、B 为 `ColumnMajor` 时，L1 分块为 `(128,256,256)`、L0 分块为 `(128,256,64)`；`m > n` 时使用 swizzle 方向 0，否则方向 1。

支持范围：

- `m`、`n`、`k` 须为正整数；取 0 时在命令行解析阶段报错退出。
- A 的行 stride 与 B 的列 stride 若未按 256 元素对齐，样例会在搬入 L1 前自动 padding，无需额外参数。

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
26_matmul_relu [m] [n] [k] [deviceId]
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
    bash scripts/build.sh 26_matmul_relu
    ```

2. 切换到可执行文件的编译目录 `output/bin`，执行算子样例程序。

    ```bash
    cd output/bin
    ./26_matmul_relu 256 512 1024 0
    ```

3. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    Compare success.
    ```

## 补充说明

- 样例的 8 条实现分支由 `m > n` 与 A/B 是否需要 padding 组合决定，编译期即实例化，运行时自动选择。
- 编译执行的通用步骤可参考 [quickstart](../../docs/zh/1_Practice/01_quick_start.md#编译执行)。
