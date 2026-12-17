# W4A4MatmulPerTokenPerChannelDequant Example Readme

## 功能说明

- 算子功能：对有符号四位整数矩阵执行矩阵乘，应用逐通道及逐行反量化系数。
- 计算公式：

  $$
    \begin{aligned}
    T &= \mathrm{fp16}(A \times B) \\
    D_{i,j} &= perTokenScale_i \times T_{i,j} \times scale_j
    \end{aligned}
  $$

  A、B、D 的逻辑形状分别为 `(m,k)`、`(k,n)`、`(m,n)`。

- 支持产品型号：Atlas A2系列产品、Atlas A3系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `A` | Input | 逻辑 `(m,k)`，字节 `(m,k/2)` | `AscendC::int4b_t` | 左矩阵，layout 支持 `RowMajor` |
| `B` | Input | 逻辑 `(k,n)`，字节 `(n/64,k/16,16,32)` | `AscendC::int4b_t` | 右矩阵，layout 支持 `zN` |
| `scale` | Input | `(n,)` | uint64 | 逐通道系数编码，每个元素的低32位存放系数的位模式，高32位为零 |
| `perTokenScale` | Input | `(m,)` | fp32 | 逐行反量化系数 |
| `D` | Output | `(m,n)` | bf16 | 逐行、逐通道反量化后的矩阵乘结果，layout 支持 `RowMajor` |

## 使用范围说明

本样例将矩阵乘与两级反量化融合，L1 分块为 `(128,256,1024)`，L0 分块为 `(128,256,256)`。

支持范围：

- `n % 64 == 0`，`k % 16 == 0`；两个逻辑元素打包到一个字节，低四位在前。
- 数据生成器的 `transB=0` 与当前可执行程序匹配；`transB=1` 需要按补充说明修改源码，不属于当前程序的运行时切换能力。

## 代码组织

```text
38_w4a4_matmul_per_token_per_channel_dequant
├── README.md
├── gen_data.py  # 打包输入、编码系数与生成标杆
├── w4a4_matmul_per_token_per_channel_dequant.cpp  # 融合反量化矩阵乘
└── CMakeLists.txt
```

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
38_w4a4_matmul_per_token_per_channel_dequant [m] [n] [k] [deviceId]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `m` | 无 | 左矩阵行数与输出行数 |
| `n` | 无 | 右矩阵列数与输出列数 |
| `k` | 无 | 矩阵乘归约维度 |
| `deviceId` | `0` | 指定运行设备ID |

生成测试数据命令行如下：

```bash
python3 gen_data.py m n k [transB]
```

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `m/n/k` | 无 | 与可执行程序一致的逻辑维度 |
| `transB` | `0` | 当前程序使用0；1仅用于修改源码后的nZ路径 |

### 执行示例

1. 进入项目根目录，编译样例代码生成相应的算子可执行文件。

    ```bash
    bash scripts/build.sh 38_w4a4_matmul_per_token_per_channel_dequant
    ```

2. 生成数据后从 `output/bin` 执行。

    ```bash
    cd examples/38_w4a4_matmul_per_token_per_channel_dequant
    python3 gen_data.py 256 512 1024
    cd ../../output/bin
    ./38_w4a4_matmul_per_token_per_channel_dequant 256 512 1024 0
    ```

3. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    Compare success.
    ```

## 补充说明

快速入门见[quickstart](../../docs/zh/1_Practice/01_quick_start.md#编译执行)。数据写入样例目录data，包含inputA.dat、inputB.dat、inputScale.dat、inputPerTokenScale.dat和expected.dat，程序从output/bin按相对路径读取。

以下保留修改源码后的另一布局实验方法；它不属于当前可执行程序的运行时能力：

当前样例右矩阵采用NZ排布（即`LayoutB`为`layout::zN`，详见[`layout.hpp`](../../include/catlass/layout/layout.hpp)），如需修改为`layout::nZ`格式，请对`examples/38_w4a4_matmul_per_token_per_channel_dequant/w4a4_matmul_per_token_per_channel_dequant.cpp`做调整：

```diff
- using LayoutB = layout::zN;
+ using LayoutB = layout::nZ;
```

并在生成测试例时补充`transB`参数置1（默认为0），完整测试过程如下：

```bash
# 算子编译
bash scripts/build.sh 38_w4a4_matmul_per_token_per_channel_dequant --clean

# 生成测试数据
cd examples/38_w4a4_matmul_per_token_per_channel_dequant/
# python gen_data.py <M> <N> <K> <transB>
python gen_data.py 256 512 1024 1

cd ../..

# 进行测试
cd output/bin/
# 可执行文件名 |矩阵m轴|n轴|k轴|Device ID
./38_w4a4_matmul_per_token_per_channel_dequant 256 512 1024 0
```
