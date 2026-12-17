# W4A8Matmul Example Readme

## 功能说明

- 算子功能：将打包的有符号四位权重转换为八位整数后执行矩阵乘，再应用逐张量缩放系数。
- 计算公式：

  $$
    \begin{aligned}
    C &= 1.5 \times A \times \mathrm{unpack}(B) \\
    C_{i,j} &= 1.5 \times \Sigma_{l=0}^{k-1} A_{i,l}B_{l,j}
    \end{aligned}
  $$

  其中 $A$、$B$ 的逻辑形状分别为 `(m,k)`、`(k,n)`，$C$ 的形状为 `(m,n)`，`unpack` 表示按有符号四位整数解包。

- 支持产品型号：Atlas A2系列产品、Atlas A3系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `A` | Input | `(m,k)` | int8 | 激活矩阵，layout 支持 `RowMajor` |
| `B` | Input | 逻辑 `(k,n)`，字节存储 `(k,ceil(n/2))` | `AscendC::int4b_t` | 打包权重，layout 支持 `RowMajor` |
| `scalar` | Input | `()` | fp32 | 逐张量缩放系数，样例中设为 1.5 |
| `C` | Output | `(m,n)` | fp16 | 缩放后的矩阵乘结果，layout 支持 `RowMajor` |

## 使用范围说明

本样例在矩阵乘前增加权重解包，实际实例的 L1 分块为 `(128,256,512)`，L0 分块为 `(128,256,128)`，根据 `m > n` 选择 swizzle 方向。

支持范围：

- 权重两个元素打包为一个字节，先出现的元素放在低四位；N 为奇数时，每行末尾补一个零元素，逻辑 N 不变。
- 使用 `gen_data.py` 生成 A 和未打包 B 时，其元素值域均为 `[-8,7]`。
- 数据生成与可执行程序的 M/N/K 必须一致，缩放系数均为 1.5。

## 代码组织

```text
32_w4a8_matmul
├── README.md
├── gen_data.py  # 生成打包输入与精度标杆数据
├── w4a8.cpp  # 权重解包、矩阵乘与逐张量缩放实现
└── CMakeLists.txt
```

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
32_w4a8_matmul [m] [n] [k] [deviceId]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `m` | 无 | 激活矩阵行数与输出行数 |
| `n` | 无 | 权重逻辑列数与输出列数 |
| `k` | 无 | 矩阵乘归约维度 |
| `deviceId` | `0` | 指定运行设备ID |

生成测试数据命令行如下：

```bash
python3 gen_data.py [m] [n] [k]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `m` | 无 | 与可执行程序一致的激活矩阵行数 |
| `n` | 无 | 与可执行程序一致的权重逻辑列数 |
| `k` | 无 | 与可执行程序一致的归约维度 |

### 执行示例

1. 进入项目根目录，编译样例代码生成相应的算子可执行文件。

    ```bash
    bash scripts/build.sh 32_w4a8_matmul
    ```

2. 先生成数据，再切换到 `output/bin` 执行算子样例程序。

    ```bash
    cd examples/32_w4a8_matmul
    python3 gen_data.py 860 4535 5712
    cd ../../output/bin
    ./32_w4a8_matmul 860 4535 5712 0
    ```

3. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    Compare success.
    ```

## 补充说明

编译执行的通用步骤可参考 [quickstart](../../docs/zh/1_Practice/01_quick_start.md#编译执行)。数据保存到样例目录的 `data` 下：`inputA.dat` 为激活输入，`inputB.dat` 为打包权重，`expected.dat` 为标杆结果；另输出 `inputC.dat` 作为输出类型参考。可执行程序使用相对路径读取数据，因此从 `output/bin` 运行。
