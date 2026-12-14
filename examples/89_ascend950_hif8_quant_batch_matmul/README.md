# HiFloat8QuantBatchMatmul Example Readme

## 功能说明

- 算子功能：完成 HiFloat8 输入的量化批矩阵乘计算，通过 Fixpipe 在矩阵乘累加结果上叠加 bias，并按 per-tensor 或 per-channel 方式做反量化，输出 `bfloat16_t`。
- 计算公式：

  $$
    \begin{aligned}
    out_{b,i,j} &= \left(\Sigma_{t} x1_{b,i,t} \cdot x2_{b,t,j} + bias_{j}\right) \cdot \mathrm{trunc}(s)
    \end{aligned}
  $$

  per-channel 反量化时按列取 scale：

  $$
    \begin{aligned}
    out_{b,i,j} &= \left(\Sigma_{t} x1_{b,i,t} \cdot x2_{b,t,j} + bias_{j}\right) \cdot \mathrm{trunc}(x2Scale_{j})
    \end{aligned}
  $$

  其中 $x1$、$x2$ 分别是 batch 下形如 `(m,k)`、`(k,n)` 的输入矩阵，$bias$ 是形如 `(n,)` 的偏置向量，$s$ 是 per-tensor 组合反量化 scale，$x2Scale_{j}$ 是第 $j$ 列的反量化 scale，$out$ 是 batch 下形如 `(m,n)` 的输出矩阵，$b$ 为 batch 数。

- 支持产品型号：Ascend 950PR&950DT系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `x1` | Input | `(batch,m,k)` | `hifloat8_t` | 左矩阵，layout支持`RowMajor`；离线数据以 `uint8` 保存 HiF8 原始编码 |
| `x2` | Input | `(batch,k,n)` | `hifloat8_t` | 右矩阵，layout支持`RowMajor` |
| `bias` | Input | `(n,)` | `fp32` | 偏置向量，加在矩阵乘累加结果上；长度参数为 `0` 时各元素为 0 |
| `perTensorScale` | Input | 标量 | `fp32` | per-tensor 组合反量化 scale，仅在 per-tensor 方式下参与计算 |
| `perChannelScale` | Input | `(n,)` | `uint64_t` | per-channel 反量化编码字，每列一个，仅在 per-channel 方式下参与计算 |
| `out` | Output | `(batch,m,n)` | `bf16` | 反量化后的批矩阵乘输出，layout支持`RowMajor` |

## 使用范围说明

本样例在基础批矩阵乘上增加 HiFloat8 输入、Fixpipe 反量化与 bias 叠加，不含 Padding/Preload 等优化；反量化方式由右矩阵量化模式决定，per-tensor 与 per-channel 共用同一个可执行文件。

支持范围：

- 右矩阵量化模式 `x2quantmode` 为 `0` 或 `1` 时按 per-tensor 方式反量化，为 `2` 时按 per-channel 方式反量化。

## 代码组织

```text
89_ascend950_hif8_quant_batch_matmul
├── README.md
├── CMakeLists.txt
├── gen_data
│   └── gen_data.py  # 生成离线测试数据（gen_data/data/）
└── quant_batch_matmul.cpp  # 样例主程序
```

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
89_ascend950_hif8_quant_batch_matmul [batch] [M] [K] [N] [bias] [x1quantmode] [x2quantmode] [deviceId]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `batch` | 无 | batch 数 |
| `M` | 无 | 每 batch 左矩阵的 m 轴大小 |
| `K` | 无 | 左或右矩阵的 k 轴大小 |
| `N` | 无 | 每 batch 右矩阵的 n 轴大小 |
| `bias` | 无 | bias 长度：`0`（无 bias）或 `N` |
| `x1quantmode` | 无 | 左矩阵量化模式：`0`(NO_QUANT) \| `1`(PER_TENSOR) \| `2`(PER_CHANNEL)，仅用于生成测试数据，不改变算子执行 |
| `x2quantmode` | 无 | 右矩阵量化模式：`0`(NO_QUANT) \| `1`(PER_TENSOR) \| `2`(PER_CHANNEL)，为 `2` 时按 per-channel 方式反量化 |
| `deviceId` | `0` | 指定运行设备ID |

生成测试数据命令行如下：

```bash
python3 examples/89_ascend950_hif8_quant_batch_matmul/gen_data/gen_data.py [batch] [M] [K] [N] [bias] [x1quantmode] [x2quantmode] [seed]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `batch` | 无 | batch 数 |
| `M` | 无 | 每 batch 左矩阵的 m 轴大小 |
| `K` | 无 | 左或右矩阵的 k 轴大小 |
| `N` | 无 | 每 batch 右矩阵的 n 轴大小 |
| `bias` | 无 | bias 长度：`0`（无 bias）或 `N` |
| `x1quantmode` | 无 | 左矩阵量化模式：`1` 时生成 `[1.0, 2.0)` 内的 x1Scale，其它取值 x1Scale 取 `1.0` |
| `x2quantmode` | 无 | 右矩阵量化模式：`0`、`1` 生成 per-tensor 组合 scale，`2` 生成 per-channel scale |
| `seed` | `20260803` | 随机种子 |

### 执行示例

1. 进入项目根目录，编译样例代码生成相应的算子可执行文件。

    ```bash
    bash scripts/build.sh 89_ascend950_hif8_quant_batch_matmul -DCATLASS_ARCH=3510
    ```

2. 在项目根目录生成测试数据并执行样例。程序按项目根目录下的相对路径读取数据。

    ```bash
    python3 examples/89_ascend950_hif8_quant_batch_matmul/gen_data/gen_data.py 2 128 256 128 0 0 2
    ./output/bin/89_ascend950_hif8_quant_batch_matmul 2 128 256 128 0 0 2 0
    ```

3. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    Compare success.
    ```

## 补充说明

离线数据文件 `tensor_a.bin`、`tensor_b.bin` 保存 HiF8 的 `uint8` 原始编码；`bias.bin`、`dequant_scale.bin`、`golden_out.bin` 使用 `fp32`，`quant_scale.bin` 使用 `uint64` 编码字。`golden_out.bin` 的参考精度与算子的 `bfloat16_t` 输出精度不同。

反量化 scale 由 `gen_data.py` 按量化模式生成：per-tensor（`x2quantmode` 为 `0` 或 `1`）只把一个组合标量 `trunc(x1Scale · x2Scale)` 写入 `dequant_scale.bin`，作为 `perTensorScale` 传入；per-channel（`x2quantmode` 为 `2`）按列把 `trunc(x2Scale_j)` 编码为 `uint64_t` 字写入 `quant_scale.bin`，作为 `perChannelScale` 传入，此时 x1Scale 不参与，`dequant_scale.bin` 只提供占位值。`trunc` 指 Fixpipe 截断 `fp32` scale 的低 13 位，per-channel 编码字另置 bit 46 作为标记。

`x1quantmode` 只作用于数据生成脚本：取 `1` 时生成 `[1.0, 2.0)` 内的 x1Scale，其它取值 x1Scale 取 `1.0`。

K 按原始长度下发，不在 Host 侧补零。`batch`、`M`、`K`、`N` 须为正整数，参数解析阶段校验，非法值直接退出。
