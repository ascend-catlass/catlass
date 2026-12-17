# BasicMatmulPreloadZN Example Readme

## 功能说明

- 算子功能：完成基础矩阵乘计算，采用 `MmadAtlasA2Preload` 预取调度策略；B 矩阵在内存中以 `zN` 分形布局存放，GM 到 L1 读取 B 时无需执行 ND2NZ 随路转换。
- 计算公式：

  $$
    \begin{aligned}
    C &= A \times B \\
    C_{i,j} &= \Sigma_{k} A_{i,k}B_{k,j}
    \end{aligned}
  $$

  其中 $A$、$B$ 分别是形如 `(m,k)`、`(k,n)` 的输入矩阵，$C$ 是形如 `(m,n)` 的输出矩阵。

- 支持产品型号：Atlas A2系列产品、Atlas A3系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `A` | Input | `(m,k)` | `fp16` | 左矩阵，layout 支持 `RowMajor` |
| `B` | Input | `(k,n)` | `fp16` | 右矩阵，layout 支持 `zN` |
| `C` | Output | `(m,n)` | `fp16` | 矩阵乘结果，layout 支持 `RowMajor` |

## 使用范围说明

本样例基于 `00_basic_matmul`，改用 `MmadAtlasA2Preload` 预取调度策略与 `zN` 分形布局的 B 输入，L1 分块为 `(128,256,256)`，L0 分块为 `(128,256,64)`。

支持范围：

- B 为 `zN` 分形布局，逻辑维度须满足 `k % 16 == 0` 且 `n % 16 == 0`（`16 = 32 / sizeof(fp16)`）；不满足时样例输出 `BasicMatmulPreloadZN cannot be implemented!`，释放已分配资源后以非零退出码结束。
- `m`、`n`、`k` 须为正整数；取 0 时在命令行解析阶段报错退出。

推荐范围：

- `m >= 256`、`n >= 256`、`256 < k <= 3072`

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
21_basic_matmul_preload_zN [m] [n] [k] [deviceId]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `m` | 无 | A 矩阵的 m 轴大小 |
| `n` | 无 | B 矩阵的 n 轴大小 |
| `k` | 无 | A/B 矩阵的 k 轴大小 |
| `deviceId` | `0` | 指定运行设备ID |

### 执行示例

1. 进入项目根目录，编译样例代码生成相应的算子可执行文件。

    ```bash
    bash scripts/build.sh 21_basic_matmul_preload_zN
    ```

2. 切换到可执行文件的编译目录 `output/bin`，执行算子样例程序。

    ```bash
    cd output/bin
    ./21_basic_matmul_preload_zN 256 512 1024 0
    ```

3. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    Compare success.
    ```

## 补充说明

- 本样例与 `06_optimized_matmul` 使用相同的 `MmadAtlasA2Preload` 调度策略与分块，区别在于 B 以 `zN` 分形布局存放，省去 GM 到 L1 的 ND2NZ 随路转换。
- B 的布局在源码中固定为 `zN`；若改用 `nZ`（对应转置语义），需同时修改 `basic_matmul_preload_zN.cpp` 的 `LayoutB` 与 `basic_matmul_preload.hpp` 的 `ToUnderlyingArguments()` 并重新编译。该切换属源码级改动，不在本样例命令行支持范围内。
- 编译执行的通用步骤可参考 [quickstart](../../docs/zh/1_Practice/01_quick_start.md#编译执行)。
