# GroupedMatmulSliceK Example Readme

## 功能说明

- 算子功能：按累计分组边界沿 K 轴切分左右矩阵，为每组输出独立矩阵乘结果。
- 计算公式：

  $$
    \begin{aligned}
    s_0 &= 0,\quad s_{g+1} = \mathrm{GroupList}_g \\
    C_g &= A[:,s_g:s_{g+1}] \times B[s_g:s_{g+1},:]
    \end{aligned}
  $$

  其中 $A$、$B$ 的逻辑形状分别为 `(m,k)`、`(k,n)`，每组输出为 `(m,n)`，分组数量为 `problemCount`。

- 支持产品型号：Atlas A2系列产品、Atlas A3系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `A` | Input | `(m,k)` | fp16 | 左矩阵，layout 支持 `ColumnMajor` |
| `B` | Input | `(k,n)` | fp16 | 右矩阵，layout 支持 `RowMajor`，数据类型与左矩阵一致 |
| `GroupList` | Input | `(problemCount,)` | int64 | K 轴累计分组结束位置 |
| `C` | Output | `(problemCount,m,n)` | fp16 | 各组矩阵乘结果，每组 layout 支持 `RowMajor` |

## 使用范围说明

本样例相对基础矩阵乘增加 K 轴分组与异步预加载，L1 分块为 `(128,256,256)`，L0 分块为 `(128,256,64)`。

支持范围：

- `GroupList` 单调不减，最后一个结束位置不超过 `k`；相邻结束位置可以相同，对应空分组。
- 命令行由样例内部生成分组边界，不从外部文件读取。

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
05_grouped_matmul_slice_k [problemCount] [m] [n] [k] [deviceId]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `problemCount` | 无 | 分组数量 |
| `m` | 无 | 左矩阵行数与每组输出行数 |
| `n` | 无 | 右矩阵列数与每组输出列数 |
| `k` | 无 | 所有分组的归约维度总长度 |
| `deviceId` | `0` | 指定运行设备ID |

### 执行示例

1. 进入项目根目录，编译样例代码生成相应的算子可执行文件。

    ```bash
    bash scripts/build.sh 05_grouped_matmul_slice_k
    ```

2. 切换到可执行文件的编译目录 `output/bin`，执行算子样例程序。

    ```bash
    cd output/bin
    ./05_grouped_matmul_slice_k 128 512 1024 2048 0
    ```

3. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    Compare success.
    ```

## 补充说明

编译执行的通用步骤可参考 [quickstart](../../docs/zh/1_Practice/01_quick_start.md#编译执行)。
