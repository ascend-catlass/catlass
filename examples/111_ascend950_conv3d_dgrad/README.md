# Conv3dDgrad Example Readme

## 功能说明

- 算子功能：根据前向输出梯度 `dY`、权重 `W` 和前向输入形状计算普通三维卷积的输入梯度 `dX`；支持分组卷积、stride、dilation 与对称 padding，不支持转置卷积。内部使用 FP32 累加并在设备端转换为输出 dtype，仅计算输入梯度，不计算权重梯度和 bias 梯度。
- 计算公式：

  $$
  \begin{aligned}
  O_q &= \left\lfloor\frac{I_q+2p_q-d_q(K_q-1)-1}{s_q}\right\rfloor+1, \\
  C_i &= C_{\mathrm{in}}/G,\quad C_o=C_{\mathrm{out}}/G,\quad
  g=\left\lfloor c_i/C_i\right\rfloor, \\
  u_q &= (i_q+p_q-k_qd_q)/s_q, \\
  \mathrm{dX}_{n,c_i,\mathbf{i}}
  &= \sum_{c_o=gC_o}^{(g+1)C_o-1}
     \sum_{\mathbf{k}\in\mathcal{K}}
     W_{c_o,c_i-gC_i,\mathbf{k}}\,
     \mathrm{dY}_{n,c_o,\mathbf{u}}.
  \end{aligned}
  $$

  其中，`q` 遍历空间轴 `D,H,W`；`I_q`、`O_q`、`K_q`、`s_q`、`d_q`、`p_q` 分别表示输入尺寸、前向输出尺寸、卷积核尺寸、stride、dilation 和对称 padding。`G` 为 groups，`C_in`、`C_out` 为总通道数，`C_i`、`C_o` 为每组通道数。`n` 为 batch 索引，`c_i`、`c_o` 为全局通道索引。`i`、`k`、`u` 分别为空间输入、卷积核和输出索引向量，卷积核索引集合 $\mathcal{K}$ 中每个轴满足 `0 <= k_q < K_q`。仅当所有 `u_q` 均为整数且满足 `0 <= u_q < O_q` 时计入对应项，否则该项贡献为零。

- 支持产品型号：Ascend 950PR&950DT系列产品

## 样例参数说明

设 `N` 为 batch 大小，`Cin`、`Cout` 分别为前向卷积的输入、输出通道数，`Di`/`Hi`/`Wi` 为前向输入空间尺寸，`Do`/`Ho`/`Wo` 为前向输出空间尺寸；张量按下表维序连续存储。

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `dY` | Input | `(N, Cout, Do, Ho, Wo)` | `fp16 / bf16` | 前向输出梯度，layout支持`NCDHW` |
| `W` | Input | `(Cout, Cin/groups, Kd, Kh, Kw)` | `fp16 / bf16` | 权重，layout支持`OIDHW`，数据类型与 `dY` 一致，输入通道维为每组通道数 |
| `dX` | Output | `(N, Cin, Di, Hi, Wi)` | `fp16 / bf16` | 输入梯度，layout支持`NCDHW`，数据类型与 `dY` 一致 |

前向输入形状由几何位置参数提供，无需传入前向输入张量。

## 使用范围说明

本样例为 Ascend 950 上的三维卷积输入梯度样例，相对 `00_basic_matmul` 基线扩展了三维卷积反向窗口展开与分组卷积支持，提供 Packed、Pointwise 和 Gather 三条路径，默认使用 Packed 并在不满足快速路径条件时回退到 Gather。

支持范围：

- 支持普通三维分组卷积，要求 `Cin % groups == 0`、`Cout % groups == 0`，支持通道尾部；不支持转置卷积。
- 样例命令的 D/H/W 三轴 padding 均为对称 padding，每轴只指定一个值并同时作用于该轴两侧；optest 接口支持每轴前后独立的 padding。
- 每个轴的参数以及 `N`、`Cin`、`Cout`、`groups` 分别 `<= INT32_MAX`；输入、输出和卷积核的空间体积各自 `<= UINT32_MAX`；`dY`、`W`、`dX` 的元素数量各自 `<= INT64_MAX / 2`，此处除法为整数除法，以满足每个元素占 2 Byte 时的寻址范围。
- 默认 `MODE` 为 `Packed`，快速路径要求 `groups=1`、`Cin`/`Cout <= 65520`、各轴（含深度轴）前后 padding 相等且 `padding <= (kernel - 1) * dilation`、`(kernel - 1) * dilation - padding <= 255`，H/W 轴还要求展开后长度 `<= 65535`、`kernel <= 511`、`dilation <= 255`，并满足打包工作区寻址、搬运字段宽度和所选分块的 L1 容量限制；不满足上述约束的合法请求回退到 Gather。将 `MODE` 配置为 `Pointwise` 时，要求各空间轴 `kernel=1`、`stride=1`、padding 为 0、`groups=1`、`Cin`/`Cout` 为 16 的倍数且输入空间体积 `<= INT32_MAX`，其他合法请求回退到 Gather。不满足几何与寻址约束的无效请求在 launch 前拒绝。

## 代码组织

```text
111_ascend950_conv3d_dgrad
├── README.md
├── README_en.md                 # 英文使用说明
├── ascend950_conv3d_dgrad.md    # 分层与数据流设计
├── conv3d_dgrad.cpp             # 静态分块、类型组装与入口
├── gen_data.py                  # 生成输入和 CPU FP32 标杆
└── CMakeLists.txt
```

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
111_ascend950_conv3d_dgrad N Cin Di Hi Wi Cout Kd Kh Kw \
    sD sH sW dD dH dW pD pH pW dtype \
    [deviceId]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `N` | 无 | batch 大小 |
| `Cin` | 无 | 前向卷积输入通道数 |
| `Di`、`Hi`、`Wi` | 无 | 前向输入的深度、高度、宽度 |
| `Cout` | 无 | 前向卷积输出通道数 |
| `Kd`、`Kh`、`Kw` | 无 | 卷积核的深度、高度、宽度 |
| `sD`、`sH`、`sW` | 无 | D/H/W 方向的 stride |
| `dD`、`dH`、`dW` | 无 | D/H/W 方向的 dilation |
| `pD`、`pH`、`pW` | 无 | D/H/W 方向的对称 padding，每轴两侧取相同值 |
| `dtype` | 无（必填） | 输入数据类型，支持 `float16`、`bfloat16` |
| `deviceId` | `0` | 指定运行设备 ID，可取值 0 到 7 |


数据由随样例提供的 [gen_data.py](./gen_data.py) 生成。生成测试数据命令行如下：

```bash
python3 examples/111_ascend950_conv3d_dgrad/gen_data.py \
    N Cin Di Hi Wi Cout Kd Kh Kw \
    sD sH sW dD dH dW pD pH pW dtype [groups]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `N` | 无 | batch 大小 |
| `Cin` | 无 | 前向卷积输入通道数 |
| `Di`、`Hi`、`Wi` | 无 | 前向输入的深度、高度、宽度 |
| `Cout` | 无 | 前向卷积输出通道数 |
| `Kd`、`Kh`、`Kw` | 无 | 卷积核的深度、高度、宽度 |
| `sD`、`sH`、`sW` | 无 | D/H/W 方向的 stride |
| `dD`、`dH`、`dW` | 无 | D/H/W 方向的 dilation |
| `pD`、`pH`、`pW` | 无 | D/H/W 方向的对称 padding，每轴两侧取相同值 |
| `dtype` | 无（必填） | 输入数据类型，支持 `float16`、`bfloat16` |
| `groups` | `1` | 卷积分组数，须为正整数且整除 `Cin`、`Cout` |

生成器要求各维度、卷积核、stride、dilation 为正数、padding 非负、`Cin`/`Cout` 能被 `groups` 整除且前向输出尺寸为正，否则报错退出；数据写入当前目录的 `data/` 目录，包含 `dy.bin`、`weight.bin` 和 CPU FP32 参考结果 `golden.bin`。

### 执行示例

以下示例采用 `3*3*3` 卷积核，前向输入形状为 `(1, 16, 3, 8, 8)`，stride、dilation 均为 `(1, 1, 1)`，对称 padding 为 `(1, 1, 1)`，`groups=1`；按输出尺寸公式得到前向输出梯度 `dY` 的形状为 `(1, 16, 3, 8, 8)`。

1. 进入项目根目录，加载 CANN 环境，编译样例代码生成相应的算子可执行文件。将环境脚本路径替换为实际安装路径，编译器、CMake 的 ASC 包和运行库使用同一套 CANN 环境。

    ```bash
    source /path/to/ascend-toolkit/set_env.sh
    bash scripts/build.sh 111_ascend950_conv3d_dgrad -DCATLASS_ARCH=3510
    ```

    产物为 `output/bin/111_ascend950_conv3d_dgrad`。

2. 生成测试数据，并切换到可执行文件的编译目录 `output/bin` 执行算子样例程序。生成脚本和算子程序必须在同一工作目录执行，因为两者都使用当前目录下的 `data/`；两条命令的 shape、卷积参数、dtype 和 groups 须一致。FP16 与 BF16 两组命令使用同一 `data/` 目录，需先执行一组再执行另一组。

    ```bash
    cd output/bin

    # FP16
    python3 ../../examples/111_ascend950_conv3d_dgrad/gen_data.py \
        1 16 3 8 8 16 3 3 3 1 1 1 1 1 1 1 1 1 float16
    ./111_ascend950_conv3d_dgrad \
        1 16 3 8 8 16 3 3 3 1 1 1 1 1 1 1 1 1 float16 0 5 20

    # BF16
    python3 ../../examples/111_ascend950_conv3d_dgrad/gen_data.py \
        1 16 3 8 8 16 3 3 3 1 1 1 1 1 1 1 1 1 bfloat16
    ./111_ascend950_conv3d_dgrad \
        1 16 3 8 8 16 3 3 3 1 1 1 1 1 1 1 1 1 bfloat16 0 5 20
    ```

3. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    Compare success.
    ```

## 补充说明

### 测试接口

optest 接口支持每轴前后 padding，此能力与上文使用对称 padding 的样例命令分别说明。

### 公共组件与静态配置

- `examples/common/dgrad_operation.hpp`：由 `Rank` 统一选择 CLI 解析和 Torch 维度映射，共用 Tile/Block/Kernel 类型组装、参数构造和 `RunPacked`、`RunPointwise`、`RunGather`；使用原有 `DeviceConv` / `DeviceGemm` 适配器启动。
- `examples/common/dgrad_geometry.hpp`：2D/3D 共用的卷积几何、寻址条件、工作区布局计算与 Torch 参数映射；2D 使用深度为 1 的 NCDHW 视图。
- `examples/common/dgrad_example.hpp`：命令行解析、资源管理、数据读取与数值比较。
- `include/catlass/conv/`：Kernel 负责多核调度，Block 负责核内流水，Tile 负责搬运和布局转换。原有公共组件及接口保持不变。

修改源码中的配置后重新编译；样例不读取 shape 配置表，不进行运行时性能搜索。optest 编译同一份源码。

| 模式/配置 | 默认值 | 用途 |
| --- | --- | --- |
| `MODE` | `DgradExample::Mode::Packed` | 使用打包后的卷积流水 |
| `FmapL1` | `Conv2dFmapL1Shape<8, 32, 4>` | 输出空间 H/W 分块与归约通道块数 |
| `FilterL1` | `Conv2dFilterL1Shape<128, 4>` | 输出通道分块与归约通道块数 |
| `ConvL0` | `Conv2dL0Shape<256, 128, 64>` | Packed 的 M/N/K 分块 |
| `GatherTile` | `GemmShape<64, 32, 32>` | Gather 的空间行数、输出通道数、归约块大小 |
| `GemmL1` / `GemmL0` | `256*256*256` / `256*256*64` | Pointwise GEMM 的 M/N/K 分块 |

`Packed` 复用现有 dY 展开/打包、权重反序打包和卷积计算组件，直接写回 NCHW/NCDHW。GM 工作区保存打包后的 dY、权重和零 bias，每段按 512 Byte 对齐；不保存额外的完整 dX 副本。每次调用重新打包，因此计时须包含这些任务。

`Packed` 的快速路径要求 `groups=1`、对称且可转换的 padding，并满足搬运字段宽度及所选分块的 L1 容量限制。超出此路径范围的合法形状使用 Gather；无效卷积形状在 launch 前拒绝。L0 对齐和容量在编译期检查。L1 的卷积核覆盖范围随 shape 变化，运行时检查实际占用，不搜索其他 Tile。

将 `MODE` 改为 `DgradExample::Mode::Pointwise` 可选择 1×1 卷积的 GEMM 实现：要求各空间轴卷积核和 stride 均为 1、padding 为 0、`groups=1`、Cin/Cout 为 16 的倍数且空间体积不超过 `INT32_MAX`。其他合法形状回退到 Gather。将 `MODE` 改为 `DgradExample::Mode::Gather` 可直接使用可配置的向量化 Gather；不满足向量寻址契约时使用单行、64 位寻址兜底。

主提交版的 Packed 路径使用 `PackedDgradStorage`：dY 的深度切片为 `NC1HWC0`，反序权重的深度切片为 `CI1KHKWCOCI0`，dX 为连续 NCDHW 视图（2D 深度为 1）。物理归约通道跨度取 `cin1()*cin0()`，尾通道由打包阶段补零；布局语义由策略类型指定。此接口在编译期只接受该打包契约。

本样例提供可配置的 Packed、Pointwise 和 Gather 路径。Raw/SmallC0、Direct OIHW、局部 stride=2 等额外专用配置不在此静态接口的支持范围内；独立性能实现中的这些配置不能直接套用到本接口。

不同模式对应不同计算/存储契约。配置固定后，运行时只推导几何、有效长度、任务数和工作区；默认配置不保证所有 shape 的最优性能。

样例在执行前输出 `Dgrad path: Packed`、`Pointwise` 或 `Gather`。默认配置允许按支持条件回退；路径验证可通过 `-DCATLASS_DGRAD_MODE=0/1/2` 分别固定 Gather/Packed/Pointwise，并设置 `-DCATLASS_DGRAD_STRICT_MODE=1` 禁止 Packed 或 Pointwise 回退。不满足强制模式条件时，程序在 launch 前报错。

不同强制模式使用独立构建目录。在仓库根目录构建强制 Packed 模式：

```bash
cmake -S . -B build-dgrad-packed -DCATLASS_ARCH=3510 '-DCMAKE_ASC_FLAGS=-DCATLASS_DGRAD_MODE=1 -DCATLASS_DGRAD_STRICT_MODE=1'
cmake --build build-dgrad-packed --target 111_ascend950_conv3d_dgrad -j2
```

编译产物为 `build-dgrad-packed/examples/111_ascend950_conv3d_dgrad/111_ascend950_conv3d_dgrad`。按“执行示例”生成数据，使用该编译产物运行并核对路径回显与精度结果。其他模式将编译宏改为 0 或 2，并使用另一个构建目录；不支持的强制模式形状应在 launch 前报错。

optest 位于本仓 `tests/optest/`。分层和数据流见 [设计说明](ascend950_conv3d_dgrad.md)。

### 精度与退出码

精度比较成功时输出 `Compare success.` 并返回退出码 `0`；数值不匹配时输出 `Compare failed.` 并返回退出码 `1`。非法参数、不支持的几何或执行错误在捕获异常后以退出码 `1` 结束。程序检查数据文件大小与数值有限性，并通过 `golden::CompareData` 比较完整输出与单标杆；更改几何或 dtype 后须重新生成 `data/` 下的数据。
