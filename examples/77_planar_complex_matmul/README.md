# PlanarComplexMatmul Example Readme

## 功能说明

 - 算子功能：完成平面复数矩阵乘计算。复数矩阵以实部、虚部分离的 planar complex 形式输入，样例输出实部与虚部两路结果。
 - 计算公式：

$$
\begin{aligned}
    A &= A_{real} + iA_{imag} \\
    B &= B_{real} + iB_{imag} \\
    C &= A \times B \\
    C_{real} &= A_{real} \times B_{real} - A_{imag} \times B_{imag} \\
    C_{imag} &= A_{real} \times B_{imag} + A_{imag} \times B_{real}
    \end{aligned}
$$

  其中 `A_real`、`A_imag` 是形如 `(m, k)` 的左矩阵实部和虚部，`B_real`、`B_imag` 是形如 `(k, n)` 的右矩阵实部和虚部，`C_real`、`C_imag` 是形如 `(m, n)` 的输出矩阵实部和虚部。

- 支持产品型号：Atlas A2系列产品、Atlas A3系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `A_real` | Input | `(m,k)` | fp16 | 左矩阵实部，layout 支持 `RowMajor` |
| `A_imag` | Input | `(m,k)` | fp16 | 左矩阵虚部，layout 支持 `RowMajor` |
| `B_real` | Input | 逻辑 `(k,n)`，物理 `(n,k)` | fp16 | 右矩阵实部，layout 支持 `ColumnMajor` |
| `B_imag` | Input | 逻辑 `(k,n)`，物理 `(n,k)` | fp16 | 右矩阵虚部，layout 支持 `ColumnMajor` |
| `C_real` | Output | `(m,n)` | fp32 | 复数矩阵乘结果实部，layout 支持 `RowMajor` |
| `C_imag` | Output | `(m,n)` | fp32 | 复数矩阵乘结果虚部，layout 支持 `RowMajor` |

## 使用范围说明

本样例以四个独立实数输入表示复数矩阵，使用L1=(128,256,256)、L0=(128,256,64)。当K>=6000且 `ceil(M/128)*ceil(N/256)/CubeCoreNum >= 3` 时选择FourPass，否则选择Fused；核心数通过运行时平台接口查询。M<N时对A虚部取负，否则对B虚部取负。

支持范围：

- 当前可执行程序不提供类型/layout运行时切换。
- 不传 `--datapath` 时随机生成输入并跳过精度比较；传入目录时读四路输入、写两路输出，由Python脚本比较。

推荐范围：

- `k <= 2048`。

## 代码组织

```text
77_planar_complex_matmul
├── README.md
├── 77_planar_complex_matmul.md  # 设计文档
├── gen_data_compare.py  # 四路输入生成、执行及两路标杆比较
├── planar_complex_matmul.cpp  # Fused/FourPass自动分发
└── CMakeLists.txt
```

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
77_planar_complex_matmul m n k [deviceId] [--datapath DATA_PATH]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `m/n/k` | 无 | 逻辑矩阵维度 |
| `deviceId` | `0` | 指定运行设备ID |
| `--datapath` | 无 | 输入/输出目录，不传则不进行精度比较 |

生成测试数据及比较命令行如下：

```bash
python3 examples/77_planar_complex_matmul/gen_data_compare.py m n k [deviceId] [--seed SEED] [--blas_threads THREADS] [--max_rel_err LIMIT] [--save_path PATH] [--clean true|false]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `m/n/k` | 无 | 与可执行程序一致 |
| `deviceId` | `0` | 指定运行设备ID |
| `--seed` | `42` | 数据随机种子 |
| `--blas_threads` | `8` | CPU标杆线程数 |
| `--max_rel_err` | `5e-2` | 原比较脚本精度判据上限 |
| `--save_path` | `.` | 存放data/golden的父目录 |
| `--clean` | `true` | 结束后删除该父目录下的data/golden；false保留 |

### 执行示例

1. 从项目根目录构建。

    ```bash
    bash scripts/build.sh 77_planar_complex_matmul
    ```

2. 从项目根目录生成数据、运行并比较。分别验证两个自动分发变体的两种取负方向；指定独立路径并保留结果。

    ```bash
    # Fused，A虚部取负
    python3 examples/77_planar_complex_matmul/gen_data_compare.py 256 512 1024 --save_path ../../env/77-fused-a --clean false
    # Fused，B虚部取负
    python3 examples/77_planar_complex_matmul/gen_data_compare.py 512 256 1024 --save_path ../../env/77-fused-b --clean false
    # FourPass，A虚部取负（64个tile，本机20个Cube Core）
    python3 examples/77_planar_complex_matmul/gen_data_compare.py 1024 2048 6000 --save_path ../../env/77-fourpass-a --clean false
    # FourPass，B虚部取负
    python3 examples/77_planar_complex_matmul/gen_data_compare.py 2048 1024 6000 --save_path ../../env/77-fourpass-b --clean false
    ```

3. 四个命令均输出以下精度成功回显：

    ```text
    比较结果：Compare success
    ```

## 补充说明

设计见[77_planar_complex_matmul.md](77_planar_complex_matmul.md)。FourPass示例用于显式验证分发能力，不作为推荐性能区间；其他核心数上须满足上述分发条件。旧示例直接执行 `./77_planar_complex_matmul 256 512 1024 0` 仅作调度/执行演示，当前程序回显done而非旧文档中的20次平均耗时，不能将跳过validation视为精度通过。

输入文件为inputA_real.dat/inputA_imag.dat/inputB_real.dat/inputB_imag.dat，输出为outputC_real.dat/outputC_imag.dat；golden目录包含goldenC_real.dat/goldenC_imag.dat。脚本自动定位output/bin可执行程序，默认save_path=.、clean=true的原行为保持；示例通过独立save_path及clean=false保留本轮结果。

实现复用device_gemm.hpp，PlanarComplexGemm统一编排FourPass/Fused，NegateMatrixAiv负责虚部取负，block_mmad_planar_complex_fused_tla.hpp实现双stage K循环与L0C分时复用；MmadPlanarComplexFused策略启用ENABLE_SHUFFLE_K。
