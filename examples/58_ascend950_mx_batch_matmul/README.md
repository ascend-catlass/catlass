# MxBatchedMatmul Example Readme

## 功能说明

- 算子功能：完成 MX（微缩放）量化 Batch 矩阵乘计算，包含 FP8、FP4 两个可执行变体。两者共享 `MxBatchedMatmulTla` kernel，按 M/N 大小选择恒等块 swizzle 的调度方向，使用不同的数据类型及分块配置
- 计算公式：

  $$
    \begin{aligned}
    C_{b,i,j} &= \Sigma_{t=0}^{k-1}\hat{A}_{b,i,t}\hat{B}_{b,t,j} \\
    \hat{A}_{b,i,t} &= A_{b,i,t}\cdot MxScaleA_{b,i,\lfloor t/32\rfloor} \\
    \hat{B}_{b,t,j} &= B_{b,t,j}\cdot MxScaleB_{b,\lfloor t/32\rfloor,j}
    \end{aligned}
  $$

  其中 A、B 分别是形如 `(b,m,k)`、`(b,k,n)` 的输入矩阵，C 是形如 `(b,m,n)` 的输出矩阵，b 为 batch 数；沿 K 轴每32个元素共享一个微缩放因子。

- 支持产品型号：Ascend 950PR&950DT系列产品

## 样例参数说明

FP8 变体：

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `A` | Input | `(b,m,k)` | `float8_e4m3_t` | 左矩阵，layout支持`RowMajor` |
| `B` | Input | `(b,k,n)` | `float8_e4m3_t` | 右矩阵，layout支持`ColumnMajor` |
| `MxScaleA` | Input | `(b,m,ceil(k/32))` | `float8_e8m0_t` | 左矩阵的微缩放因子 |
| `MxScaleB` | Input | `(b,ceil(k/32),n)` | `float8_e8m0_t` | 右矩阵的微缩放因子 |
| `C` | Output | `(b,m,n)` | `bf16` | 按 batch 反量化后的矩阵乘输出，layout支持`RowMajor` |

FP4 变体：

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `A` | Input | `(b,m,k)` | `float4_e2m1x2_t` | 左矩阵，layout支持`RowMajor` |
| `B` | Input | `(b,k,n)` | `float4_e2m1x2_t` | 右矩阵，layout支持`ColumnMajor` |
| `MxScaleA` | Input | `(b,m,ceil(k/32))` | `float8_e8m0_t` | 左矩阵的微缩放因子 |
| `MxScaleB` | Input | `(b,ceil(k/32),n)` | `float8_e8m0_t` | 右矩阵的微缩放因子 |
| `C` | Output | `(b,m,n)` | `fp32` | 按 batch 反量化后的矩阵乘输出，layout支持`RowMajor` |

## 使用范围说明

本样例在基础矩阵乘上增加微缩放反量化与 batch 维度。FP8 变体的 L1/L0 分块为`256*256*256`、`256*256*128`，FP4 变体的 L1/L0 分块为`256*256*512`、`256*256*256`。

支持范围：

- FP4变体在`batchSize > 1`时要求`k % 2 == 0`

推荐范围：

- `m >= 256`、`n >= 256`
- `k`为32的倍数
- `k <= 2048`

## 代码组织

```text
58_ascend950_mx_batch_matmul
├── README.md
├── CMakeLists.txt
├── fp8_mx_batch_matmul.cpp  # FP8 变体样例主程序
├── fp4_mx_batch_matmul.cpp  # FP4 变体样例主程序
├── gen_data.py  # 生成 FP8 变体的测试数据（data/input/ 与 data/golden/）
└── gen_data_fp4.py  # 生成 FP4 变体的测试数据（data_fp4/input/ 与 data_fp4/golden/）
```

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
# FP8 变体
58_ascend950_fp8_mx_batch_matmul [batchSize] [m] [n] [k] [deviceId]
```

```bash
# FP4 变体
58_ascend950_fp4_mx_batch_matmul [batchSize] [m] [n] [k] [deviceId]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `batchSize` | 无 | batch 数 |
| `m` | 无 | A 矩阵的 m 轴大小 |
| `n` | 无 | B 矩阵的 n 轴大小 |
| `k` | 无 | A/B 矩阵的 k 轴大小 |
| `deviceId` | `0` | 指定运行设备ID |

生成测试数据命令行如下：

```bash
# FP8 变体
python3 gen_data.py [batch] [m] [n] [k] [trans_a] [trans_b]
```

```bash
# FP4 变体
python3 gen_data_fp4.py [batch] [m] [n] [k] [trans_a] [trans_b]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `batch` | 无 | batch 数 |
| `m` | 无 | A 矩阵的 m 轴大小 |
| `n` | 无 | B 矩阵的 n 轴大小 |
| `k` | 无 | A/B 矩阵的 k 轴大小 |
| `trans_a` | 无 | 本样例为`0`，对应左矩阵行主序 |
| `trans_b` | 无 | 本样例为`1`，对应右矩阵列主序 |

### 执行示例

1. 进入项目根目录，编译样例代码生成相应的算子可执行文件。

    ```bash
    # FP8 变体
    bash scripts/build.sh 58_ascend950_fp8_mx_batch_matmul -DCATLASS_ARCH=3510
    # FP4 变体
    bash scripts/build.sh 58_ascend950_fp4_mx_batch_matmul -DCATLASS_ARCH=3510
    ```

2. 在项目根目录生成测试数据并执行样例。程序按项目根目录下的相对路径读取数据。

    ```bash
    # FP8 变体，数据位于 data/
    python3 examples/58_ascend950_mx_batch_matmul/gen_data.py 5 256 512 1024 0 1
    ./output/bin/58_ascend950_fp8_mx_batch_matmul 5 256 512 1024 0
    ```

    ```bash
    # FP4 变体，数据位于 data_fp4/
    python3 examples/58_ascend950_mx_batch_matmul/gen_data_fp4.py 5 256 512 1024 0 1
    ./output/bin/58_ascend950_fp4_mx_batch_matmul 5 256 512 1024 0
    ```

3. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    Compare success.
    ```

## 补充说明

参数表中的 scale shape 为逻辑形状。实际存储将`ceil(k/32)`补齐到偶数，相邻两个 scale 连续存储。默认布局下，MxScaleA、MxScaleB 的物理形状分别为`(b,m,ceil(k/64),2)`、`(b,n,ceil(k/64),2)`；末维的2承载两个相邻分组的因子，不是每组各增加两个因子。补齐的分组使用1作为缩放因子。

FP4 沿连续的 K 维将两个元素打包为一个字节，K 为奇数时末尾补零。当前kernel的批次跨度按逻辑尺寸`m*k`、`k*n`计算，未包含每行补齐元素，所以奇数K仅用于单batch，多batch在设备初始化前拒绝。生成脚本的其它转置组合是工具能力，两个可执行文件不会自动切换布局；运行这些组合需同步修改源码中的布局。

`batchSize`、`m`、`n`、`k`为0时，样例在设备初始化前退出；CanImplement失败或精度比对失败时，释放资源并返回非零。参数解析保持原有`GroupedGemmOptions`。
