# MatmulFullLoadA Example Readme

## 功能说明

- 算子功能：执行矩阵乘。每个基本块在 L1 全载左矩阵分块，右矩阵分块采用双缓冲搬运。
- 计算公式：

  $$
  C_{i,j} = \sum_{t=0}^{k-1} A_{i,t} B_{t,j}
  $$

  其中 $A$、$B$、$C$ 分别为形如 `(m,k)`、`(k,n)`、`(m,n)` 的矩阵。

- 支持产品型号：Ascend 950PR&950DT系列产品。

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `A` | Input | `(m,k)` | `fp16` | 左矩阵，layout 支持 `RowMajor` |
| `B` | Input | `(k,n)` | `fp16` | 右矩阵，layout 支持 `RowMajor` |
| `C` | Output | `(m,n)` | `fp16` | 矩阵乘结果，layout 支持 `RowMajor` |

## 使用范围说明

本样例将 A 分块沿 K 轴全载至 L1，在计算不同 N 块时复用。L1 分块为 `(256,256,128)`，L0 分块为 `(256,256,32)`。

支持范围：

- `k <= 768`。A 全载与 B 双缓冲的总容量为 `256*k*2 + 128*256*2*2` 字节，须小于等于 512 KiB。

推荐范围：

- 大 N 的窄 A 场景，例如 `n >= 2048`。

## 使用示例

### 命令行参数

```bash
73_ascend950_matmul_full_loadA m n k [device_id]
```

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `m` | 无 | A 的行数 |
| `n` | 无 | B 的列数 |
| `k` | 无 | 归约维度 |
| `device_id` | 0 | NPU 设备 ID |

### 执行示例

1. 从项目根目录编译。

    ```bash
    bash scripts/build.sh 73_ascend950_matmul_full_loadA -DCATLASS_ARCH=3510
    ```

2. 运行可执行文件。

    ```bash
    cd output/bin
    ./73_ascend950_matmul_full_loadA 256 512 256 0
    ```

3. 精度通过时输出：

    ```text
    Compare success.
    ```

## 补充说明

- 当 `m <= 256` 时，样例使用 `GemmIdentityBlockSwizzle`。当 `m > 256` 时，使用 `GemmIdentityBlockSwizzleL1FullLoad` 将相邻块分配给同一核，提高 A 分块复用。
- 以 32 个 Cube 核为例，常用调度策略按核号轮转，全载调度策略让各核连续处理多块。N 较小时复用减少，性能可能低于基础矩阵乘。
- 编译流程见[快速入门](../../docs/zh/1_Practice/01_quick_start.md#编译执行)。
