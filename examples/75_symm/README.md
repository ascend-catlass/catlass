# Symm Example Readme

## 功能说明

- 算子功能：由选定三角镜像生成完整对称矩阵后，执行左侧或右侧对称矩阵乘。
- 计算公式：

  $$
    \begin{aligned}
    C &= S B, && symmSide=0 \\
    C &= A S, && symmSide=1
    \end{aligned}
  $$

  S 为对称方阵；左侧模式由A的有效三角恢复S，右侧模式由B的有效三角恢复S。输出形状为 `(m,n)`。

- 支持产品型号：Atlas A2系列产品、Atlas A3系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `A` | Input | `(m,k)` | fp32 | 左矩阵，layout 支持 `RowMajor`；symmSide=0时为对称矩阵 |
| `B` | Input | `(k,n)` | fp32 | 右矩阵，layout 支持 `RowMajor`；symmSide=1时为对称矩阵 |
| `C` | Output | `(m,n)` | fp32 | 对称矩阵乘结果，layout 支持 `RowMajor` |

## 使用范围说明

本样例的host数据生成器提供完整对称矩阵，kernel根据所选三角区域决定分块direct/transpose加载路径。左侧模式L1=(128,256,128)、L0=(128,256,32)；右侧模式L1=(256,128,128)、L0=(256,128,32)。

支持范围：

- `symmSide=0` 要求 `m == k`，`symmSide=1` 要求 `k == n`。
- `symmFill=1` 选择上三角分块路径，`symmFill=0` 选择下三角分块路径；输入须包含完整对称数据，不将另一半置零。

推荐范围：

- `k <= 2048`。

## 代码组织

```text
75_symm
├── README.md
├── 75_symm.md  # 对称矩阵乘设计
├── symm.cpp  # 左右侧与上下三角实现
└── CMakeLists.txt
```

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
75_symm m n k [deviceId] [symmSide] [symmFill]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `m/n/k` | 无 | 矩阵逻辑维度 |
| `deviceId` | `0` | 指定运行设备ID |
| `symmSide` | `0` | 0左侧、1右侧 |
| `symmFill` | `1` | 0下三角、1上三角 |

### 执行示例

1. 进入项目根目录，编译样例代码生成相应的算子可执行文件。

    ```bash
    bash scripts/build.sh 75_symm
    ```

2. 从output/bin分别运行四种模式。

    ```bash
    cd output/bin
    ./75_symm 128 256 128 0 0 1
    ./75_symm 128 256 128 0 0 0
    ./75_symm 256 128 128 0 1 1
    ./75_symm 256 128 128 0 1 0
    ```

3. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    Compare success.
    ```

## 补充说明

设计说明见[75_symm.md](75_symm.md)。原展示规模的左侧模式为 `768 4096 768`，右侧模式为 `4096 768 768`，上下三角均可选择，参数顺序同上述命令。原说明中的仅读取有效三角表述不作为元素级存储保证：当前host实际镜像生成完整对称矩阵。矩阵layout与内部transpose加载路径为不同概念。
