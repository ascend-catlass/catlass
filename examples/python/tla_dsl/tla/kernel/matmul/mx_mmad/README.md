# MxMatmul Example Readme

## 功能说明

- 算子功能：完成微缩放（MX Scale）矩阵乘计算，k 轴上每 32 个元素共享一个 E8M0 的 2 的幂缩放因子
- 计算公式：

  $$
    \begin{aligned}
    C &= A \times B \\
    C_{i,j} &= \Sigma_{k} (A_{i,k} s^{A}_{i,\lfloor k/32 \rfloor})(B_{k,j} s^{B}_{\lfloor k/32 \rfloor,j})
    \end{aligned}
  $$

  其中$A$和$B$分别是形如`(m,k)`，`(k,n)`的输入矩阵，$C$是形如`(m,n)`的输出矩阵，$s^{A}$和$s^{B}$分别是形如`(m,ceil(k/32))`，`(ceil(k/32),n)`的 E8M0 分块缩放因子矩阵。

- 支持产品型号：Ascend 950PR&950DT系列产品

## 样例参数说明

| 参数       | 属性 |shape|dtype| 说明                                                             |
| ---------- | ------ | --------|---------|----------------------------------------------- |
| `A`        | Input  | `(m,k)` | `f8e4m3fn/f8e5m2/f4e2m1/f4e1m2` | 左矩阵，支持 `RowMajor`、`ColumnMajor` 和 `zN`。FP4 输入仅支持 `RowMajor` 或 `zN`。 |
| `scale_A`  | Input  | `(m,ceil(k/32))` | `f8e8m0` | 左矩阵的分块缩放因子，k 轴上每 32 个元素对应一个，layout与左矩阵一致 |
| `B`        | Input  | `(k,n)` | `f8e4m3fn/f8e5m2/f4e2m1/f4e1m2` | 右矩阵，支持 `ColumnMajor`、`RowMajor` 和 `nZ`。FP4 输入仅支持 `ColumnMajor` 或 `nZ`。 |
| `scale_B`  | Input  | `(ceil(k/32),n)` | `f8e8m0` | 右矩阵的分块缩放因子，k 轴上每 32 个元素对应一个，layout与右矩阵一致 |
| `C`        | Output | `(m,n)` | `f32` | 矩阵乘结果，layout仅支持`RowMajor` |

## 使用范围说明

左右输入矩阵的元素位宽必须一致。同位宽的输入可以使用不同编码，支持 FP8 与 FP8、FP4 与 FP4 的组合。W4A8 使用 FP8 激活和 FP4 权重，计算前将权重扩展为 FP8。

推荐范围：

- `m ≥ 256、n ≥ 256、k ≥ 256`
- `K` 取 32 的整数倍可避免末尾出现不满 32 个元素的缩放分组。FP4 沿 `K` 每字节打包两个值。`K` 为奇数时，末字节的空位补零，逻辑 `K` 仍取原值。
- 为控制累加误差并避免计算超时，建议 `M`、`N`、`K` 均不超过 122880，GM 总分配不超过 10 GiB。A、B 和 FP32 输出 C 的存储量按字节估算，FP8 为 `M*K + K*N + 4*M*N`，FP4 为 `(M + N) * ceil(K / 2) + 4*M*N`。GM 总分配还包括缩放因子缓冲区和布局填充。

## 代码组织

```plain
./mx_mmad
├── mx_matmul.py
├── mx_matmul_bias.py
├── w4a8_mx_matmul.py
├── gen_data.py
├── README.md
└── README_en.md
```

| 文件 | 概述 |
|------|------|
| [**`mx_matmul.py`**](mx_matmul.py) | MX 矩阵乘。 |
| [**`mx_matmul_bias.py`**](mx_matmul_bias.py) | 带 bias 的 MX 矩阵乘。 |
| [**`w4a8_mx_matmul.py`**](w4a8_mx_matmul.py) | 使用 MXFP8 激活和 MXFP4 权重。Vector Core 将权重扩展为 FP8 后交给 Cube Core 计算。 |
| [**`gen_data.py`**](gen_data.py) | 共用的输入与参考数据生成。 |

## 使用示例

### 命令行参数

```bash
mx_matmul.py [--m m] [--n n] [--k k] [--layout-a layoutA] [--layout-b layoutB] [--case case] [--device deviceId] [--block-num blockNum]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `m` | `256` | A 矩阵的 m 轴大小 |
| `n` | `512` | B 矩阵的 n 轴大小 |
| `k` | `1024` | A/B 矩阵的 k 轴大小 |
| `layoutA` | `row` | A 矩阵的layout，支持 `row`、`col` 和 `zN` |
| `layoutB` | `col` | B 矩阵的layout，支持 `row`、`col` 和 `nZ` |
| `case` | `f8e4m3fn,f8e4m3fn` | A/B 矩阵的数据类型，重复该参数可在一个进程内运行多个用例 |
| `deviceId` | `0` | 指定运行设备ID |
| `blockNum` | `-1` | 使用的 AIC 核数，`-1`表示自动取满 |

### 执行示例

1. 进入项目根目录，参考[快速上手](../../../../../../../python/tla_dsl/docs/zh/quick_start.md)准备样例代码的运行环境。

2. 在项目根目录下执行算子样例程序。

    ```bash
    python examples/python/tla_dsl/tla/kernel/matmul/mx_mmad/mx_matmul.py --m 512 --n 512 --k 512 --device 0
    ```

3. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    SUMMARY passed=1/1
    ```
