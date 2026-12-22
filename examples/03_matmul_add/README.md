# MatmulAdd Example Readme

## 功能说明

- 算子功能：完成矩阵乘计算，并在 epilogue 中逐元素加上输入矩阵。
- 计算公式：

  $$
    \begin{aligned}
    D &= A \times B + X \\
    D_{i,j} &= \Sigma_{l=0}^{k-1} A_{i,l}B_{l,j} + X_{i,j}
    \end{aligned}
  $$

  其中 $A$、$B$ 的形状分别为 `(m,k)`、`(k,n)`，$X$ 和 $D$ 的形状均为 `(m,n)`。

- 支持产品型号：Atlas A2/A3系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `A` | Input | `(m,k)` | `fp16` | 左矩阵，layout 支持 `RowMajor` |
| `B` | Input | `(k,n)` | `fp16` | 右矩阵，layout 支持 `RowMajor` |
| `X` | Input | `(m,n)` | `fp16` | 逐元素加法输入，layout 支持 `RowMajor` |
| `D` | Output | `(m,n)` | `fp16` | 矩阵乘与逐元素加法融合结果，layout 支持 `RowMajor` |

## 使用范围说明

本样例在基础矩阵乘后融合逐元素加法，输入 `X` 与输出 `D` 复用同一设备缓冲区。L1 分块为 `(128,256,256)`，L0 分块为 `(128,256,64)`；根据 `m > n` 选择 swizzle 方向。

支持范围：

- `X` 与输出矩阵形状相同，不执行广播。

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
03_matmul_add [m] [n] [k] [deviceId]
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
    bash scripts/build.sh 03_matmul_add
    ```

2. 切换到可执行文件的编译目录 `output/bin`，执行算子样例程序。

    ```bash
    cd output/bin
    ./03_matmul_add 256 512 1024 0
    ```

3. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    Compare success.
    ```
