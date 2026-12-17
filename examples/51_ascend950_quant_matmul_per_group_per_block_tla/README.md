# QuantMatmulPerGroupPerBlockTla Example Readme

## 功能说明

- 算子功能：完成左矩阵按 group、右矩阵按 block 的 int8 量化矩阵乘，Cube 侧分块计算后在 Vector 侧完成反量化与累加，并输出 `fp16` 结果。
- 计算公式：

  $$
    \begin{aligned}
    C_{i,j} &= \sum_{k} A_{i,k} \cdot S1_{i,\lfloor k/128 \rfloor} \cdot B_{k,j} \cdot S2_{\lfloor k/128 \rfloor,\lfloor j/128 \rfloor}
    \end{aligned}
  $$

  其中 $A$ 为形如 `(m,k)` 的 int8 左矩阵，$B$ 为形如 `(k,n)` 的 int8 右矩阵，$S1$ 为形如 `(m,ceil(k/128))` 的 per-group 缩放因子，$S2$ 为形如 `(ceil(k/128),ceil(n/128))` 的 per-block 缩放因子，$C$ 为形如 `(m,n)` 的 `fp16` 输出矩阵。

- 支持产品型号：Ascend 950PR&950DT系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `A` | Input | `(m,k)` | `int8` | 左矩阵，layout 支持 `RowMajor`，沿 K 轴每 128 个元素为一组共享一个缩放因子 |
| `B` | Input | `(k,n)` | `int8` | 右矩阵，layout 支持 `RowMajor`，沿 K、N 轴各 128 个元素为一块共享一个缩放因子，数据类型与左矩阵一致 |
| `X1Scale` | Input | `(m,ceil(k/128))` | `fp32` | 左矩阵的 per-group 反量化缩放因子，layout 支持 `RowMajor` |
| `X2Scale` | Input | `(ceil(k/128),ceil(n/128))` | `fp32` | 右矩阵的 per-block 反量化缩放因子，layout 支持 `RowMajor` |
| `C` | Output | `(m,n)` | `fp16` | 反量化后的矩阵乘结果，layout 支持 `RowMajor` |

本样例固定使用 `int8` 输入、`fp32` 缩放因子与 `fp16` 输出，`A`、`B`、`C` 均为 `RowMajor`，不提供转置与 NZ 格式输入开关，也未启用 Bias；调整数据类型或布局需修改样例源码后重新编译。

## 使用范围说明

本样例在 `00_basic_matmul` 基线之上引入量化输入：左矩阵按 group 量化、右矩阵按 block 量化，Cube 侧分块计算后由 Vector 侧反量化并累加，最终输出 `fp16`。

支持范围：

- 左矩阵的 group 大小固定为 128（沿 K 轴每 128 个元素共享一个缩放因子），右矩阵的 block 大小固定为 128×128（沿 K、N 轴各 128 个元素共享一个缩放因子）；样例不提供调整该参数的命令行开关。
- `m`、`n`、`k` 须为正整数且不超过 `UINT32_MAX`；0 值、负数、非数字与超上限取值在参数解析阶段被拒绝，不会进入设备初始化。
- M、N、K 无需按 Tile 大小对齐，尾块由分核调度与 epilogue 处理。

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
51_ascend950_quant_matmul_per_group_per_block_tla [m] [n] [k] [deviceId]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `m` | 无 | A 矩阵的 m 轴大小 |
| `n` | 无 | B 矩阵的 n 轴大小 |
| `k` | 无 | A/B 矩阵的 k 轴大小 |
| `deviceId` | `0` | 指定运行设备 ID |

### 执行示例

1. 进入项目根目录，编译样例代码生成相应的算子可执行文件（本样例为 Ascend 950 算子，需指定 `-DCATLASS_ARCH=3510`）。

    ```bash
    bash scripts/build.sh 51_ascend950_quant_matmul_per_group_per_block_tla -DCATLASS_ARCH=3510
    ```

2. 切换到可执行文件的编译目录 `output/bin`，执行算子样例程序。

    ```bash
    cd output/bin
    ./51_ascend950_quant_matmul_per_group_per_block_tla 128 128 128 0
    ```

3. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    Compare success.
    ```

## 补充说明

- 实现流程：Cube 侧按 L0 Tile 沿 K 轴切块，每次计算 `baseK` 个元素后把结果搬运到 UB；Vector 侧取该块左矩阵的 group 缩放因子与右矩阵的 block 缩放因子，与块内数据相乘并在 Vector 上累加，最后按 `fp16` 输出。
- 本样例使用 `Gemm::MmadPingpongPertile<ArchTag, false>`，`L1TileShape` 为 `(256, 128, 128)`，`L0TileShape` 为 `(256, 128, 128)`，分核使用 `BlockSchedulerAswt`。
- 样例不启用 Bias：`ElementBias` 固定为 `void`，`ptrBias` 传入空指针。
- 环境准备与通用编译流程参考[快速开始](../../docs/zh/1_Practice/01_quick_start.md#编译执行)。
