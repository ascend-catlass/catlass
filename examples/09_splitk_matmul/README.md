# SplitKMatmul Example Readme

## 功能说明

- 算子功能：沿 K 轴进行多核切分，先计算各切片的部分和，再由 ReduceAdd kernel 归约为矩阵乘结果。
- 计算公式：

  $$
    \begin{aligned}
    C &= \sum_s A[:,K_s] \times B[K_s,:] \\
    C_{i,j} &= \Sigma_{l=0}^{k-1} A_{i,l}B_{l,j}
    \end{aligned}
  $$

  其中 $A$、$B$ 的逻辑形状分别为 `(m,k)`、`(k,n)`，$K_s$ 表示互不重叠且覆盖 K 轴的切片，$C$ 的形状为 `(m,n)`。

- 支持产品型号：Atlas A2/A3系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `A` | Input | `(m,k)` | `fp16` | 左矩阵，layout 支持 `RowMajor` |
| `B` | Input | `(k,n)` | `fp16` | 右矩阵，layout 支持 `ColumnMajor` |
| `C` | Output | `(m,n)` | `fp16` | 多核部分和归约后的矩阵乘结果，layout 支持 `RowMajor` |

## 使用范围说明

本样例相对基础矩阵乘通过切 K 增加并行任务数，适用于输出分块数量不足的深 K 场景。L1 分块为 `(128,256,256)`，L0 分块为 `(128,256,64)`；工作区部分和使用 `fp32`，归约后转换为输出类型，工作区不是外部输入或输出。

推荐范围：

- 令 `blocks = ceil(m/128)*ceil(n/256)`，满足 `blocks <= 12` 且 `k > 5120`，或 `blocks <= 2` 且 `k > 1024`。

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
09_splitk_matmul [m] [n] [k] [deviceId]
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
    bash scripts/build.sh 09_splitk_matmul
    ```

2. 切换到可执行文件的编译目录 `output/bin`，执行算子样例程序。

    ```bash
    cd output/bin
    ./09_splitk_matmul 256 512 1024 0
    ```

3. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    Compare success.
    ```

## 补充说明

本样例为多核切 K 模板（MultiCoreSplitk），通过沿 K 轴切分提升分块数不足时的并行度。输入非 512Byte 对齐时可参考 `22_padding_splitk_matmul`，推荐范围沿用原文引用的 `102_dynamic_optimized_matmul` 泛化工程路由结论。
