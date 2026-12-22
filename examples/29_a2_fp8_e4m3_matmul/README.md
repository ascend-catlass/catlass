# A2Fp8E4M3Matmul Example Readme

## 功能说明

- 算子功能：完成 FP8 E4M3 输入的矩阵乘（软件模拟实现）。输入 A、B 以 FP8 E4M3 存放，先按 per-tensor 量化参数反量化成 FP16，再用 FP16 做矩阵乘、以 FP32 累加，最终输出 FP16。
- 计算公式：

  $$
    \begin{aligned}
    C &= \mathrm{dequant}(A) \times \mathrm{dequant}(B) \\
    \mathrm{dequant}(X) &= X \times \mathrm{scale}_{X}\ (\text{per-tensor})
    \end{aligned}
  $$

  其中 $A$、$B$ 分别是形如 `(m,k)`、`(k,n)` 的 FP8 E4M3 输入矩阵，$C$ 是形如 `(m,n)` 的 `fp16` 输出矩阵；本样例的反量化系数固定为 1，零点固定为 0。

- 支持产品型号：Atlas A2/A3系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `A` | Input | `(m,k)` | `float8_e4m3_t` | 左矩阵，layout 支持 `RowMajor` |
| `B` | Input | `(k,n)` | `float8_e4m3_t` | 右矩阵，layout 支持 `RowMajor` |
| `C` | Output | `(m,n)` | `fp16` | 反量化后的矩阵乘结果，layout 支持 `RowMajor` |

## 使用范围说明

本样例以软件方式模拟 FP8 矩阵乘：prologue 阶段把 FP8 反量化为 FP16（`MmadAtlasA2PingpongSliceKWithPrologue`），L1 分块为 `(128,256,256)`，L0 分块为 `(128,256,64)`。相较 FP16 Matmul，本样例在大 shape 场景下有明显显存收益。

支持范围：

- `m`、`n`、`k` 须为正整数；可执行文件接受的最大维度值为 INT_MAX，实际规模还受可用内存限制。
- 矩阵 A 和 B 均采用行主序（`RowMajor`）。

## 代码组织

```text
29_a2_fp8_e4m3_matmul
├── README.md
├── gen_data.py  # 生成 FP8 输入与 golden 数据（input/ 与 output/）
├── fp8_matmul.cpp  # FP8 反量化 + 矩阵乘实现
└── CMakeLists.txt
```

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
29_a2_fp8_e4m3_matmul m n k [deviceId]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `m` | 无 | A 矩阵的 m 轴大小 |
| `n` | 无 | B 矩阵的 n 轴大小 |
| `k` | 无 | A/B 矩阵的 k 轴大小 |
| `deviceId` | `0` | 指定运行设备ID |

生成测试数据命令行如下：

```bash
python gen_data.py m n k 0 0
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `m` / `n` / `k` | 无 | 矩阵维度，须与随后执行算子时一致 |
| `trans_a` | 无 | 本样例固定为 `0`，对应左矩阵行主序 |
| `trans_b` | 无 | 本样例固定为 `0`，对应右矩阵行主序 |

### 执行示例

1. 进入项目根目录，编译样例代码生成相应的算子可执行文件。

    ```bash
    bash scripts/build.sh 29_a2_fp8_e4m3_matmul
    ```

2. 生成 `input/a_8.bin`、`input/b_8.bin` 和 `output/expected_data.bin`，再回到项目根目录执行样例。执行参数须与生成数据时的形状一致。

    ```bash
    cd examples/29_a2_fp8_e4m3_matmul
    python gen_data.py 256 512 1024 0 0
    cd ../..
    ./output/bin/29_a2_fp8_e4m3_matmul 256 512 1024 0
    ```

3. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    Compare success.
    ```

## 补充说明

- 小 shape 场景的 tiling 调优可参考 [matmul 优化指导](../../docs/zh/1_Practice/11_matmul_optimization.md#tileshape调整)。
- 编译执行的通用步骤可参考 [quickstart](../../docs/zh/1_Practice/01_quick_start.md#编译执行)。
