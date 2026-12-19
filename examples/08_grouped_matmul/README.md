# GroupedMatmul Example Readme

## 功能说明

- 算子功能：完成沿K轴切分的分组矩阵乘（Grouped Matmul）计算，各组共用同一份左矩阵 `A` 和右矩阵 `B`，仅K轴的累加区间不同。
- 计算公式：

  $$
    \begin{aligned}
    C_i &= A_i \times B_i, \quad 0 \le i < g \\
    C_{i,j} &= \Sigma_{k} A_{i,k}B_{k,j}
    \end{aligned}
  $$

  其中 $g$ 为分组数量，第 $i$ 组的 $A_i$、$B_i$ 分别是 `A`、`B` 在K轴上同一区间内的切片，形状分别为 `(m,k_i)`、`(k_i,n)`，$C_i$ 是形如 `(m,n)` 的输出矩阵。

- 支持产品型号：Atlas A2系列产品、Atlas A3系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `A` | Input | `(m,k)` | `fp16` | 左矩阵，各组共用，layout支持`ColumnMajor` |
| `B` | Input | `(k,n)` | `fp16` | 右矩阵，各组共用，layout支持`RowMajor` |
| `C` | Output | `(g,m,n)` | `fp16` | 各组矩阵乘结果，共 $g$ 个形如 `(m,n)` 的矩阵依次排布，layout支持`RowMajor` |

## 使用范围说明

本样例基于通用的分组矩阵乘 kernel，演示沿K轴切分的分组场景：各组共用 `A`、`B`，仅K轴的累加区间不同。相对00_basic_matmul，本样例启用了Preload调度，L1 Tile大小为 `128*256*256`。

支持范围：

- 分组数量满足 `1 <= problem_count <= 256`。
- `m`、`n`、`k` 均须大于0。

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
08_grouped_matmul [problem_count] [m] [n] [k] [deviceId]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `problem_count` | 无 | 分组数量，取值范围1～256 |
| `m` | 无 | A 矩阵的 m 轴大小 |
| `n` | 无 | B 矩阵的 n 轴大小 |
| `k` | 无 | A/B 矩阵的 k 轴大小，各组在该轴上切分 |
| `deviceId` | `0` | 指定运行设备ID |

### 执行示例

1. 进入项目根目录，编译样例代码生成相应的算子可执行文件。

    ```bash
    bash scripts/build.sh 08_grouped_matmul
    ```

2. 切换到可执行文件的编译目录 `output/bin`，执行算子样例程序。

    ```bash
    cd output/bin
    ./08_grouped_matmul 128 512 1024 2048 0
    ```

3. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    Compare success.
    ```

## 补充说明

- 各组在K轴上的切分点由样例在 `0`～`k` 之间随机生成，切分点重合时对应分组的K轴长度为0。
- 编译相应的算子可执行文件的方法可参考[CATLASS快速上手](../../docs/zh/1_Practice/01_quick_start.md#编译执行)。
- `problem_count`、`m`、`n`、`k` 任一小于或等于 0 时，程序输出 `Invalid argument: require <参数名> > 0, got "<原始输入>".`；分组数量不满足 `1 <= problem_count <= 256` 时，程序输出 `Unsupported group count: require 1 <= problem_count <= 256.`。两种情况下程序均以非零退出码结束，不会启动算子。精度比对失败时，程序输出 `Compare failed. Error count: <错误个数>` 并以非零退出码结束。
