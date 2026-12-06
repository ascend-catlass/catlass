# Conv3dDgrad Example Readme

## 功能说明

- 算子功能：根据前向输出梯度 `dY`、权重 `W` 和前向输入形状计算普通卷积的输入梯度 `dX`。`dY`、`dX` 使用连续 NCDHW 布局，权重使用连续 OIDHW 布局。支持 FP16、BF16，内部使用 FP32 累加并在设备端转换为输出 dtype。仅计算输入梯度，不计算权重梯度和 bias 梯度。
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

- 支持产品型号：Ascend 950PR&950DT系列产品。

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `dY` | Input | `(N,Cout,Do,Ho,Wo)` | `fp16` / `bf16` | 前向输出梯度，连续 NCDHW 排布。 |
| `W` | Input | `(Cout,Cin/groups,Kd,Kh,Kw)` | `fp16` / `bf16` | 权重，连续 OIDHW 排布，输入通道维为每组通道数。 |
| `dX` | Output | `(N,Cin,Di,Hi,Wi)` | `fp16` / `bf16` | 输入梯度，连续 NCDHW 排布。 |

三个张量使用相同 dtype。前向输入形状由几何位置参数提供，无需传入前向输入张量。

## 使用范围说明

支持范围：

- 维度、卷积核尺寸、stride、dilation 和 `groups` 为正，padding 非负，每个轴的前向输出尺寸为正。
- `Cin % groups == 0`、`Cout % groups == 0`；支持通道尾部。
- 样例命令使用每轴对称 padding，不支持转置卷积。
- 每个轴的参数以及 `N`、`Cin`、`Cout`、`groups` 分别 `<= INT32_MAX`；输入、输出和卷积核的空间体积各自 `<= UINT32_MAX`。
- `dY`、`W`、`dX` 的元素数量各自 `<= INT64_MAX / 2`，此处除法为整数除法，以满足每个元素占 2 Byte 时的寻址范围。
- `CanImplement` 检查几何和寻址范围。Packed、Pointwise 另有下文所列路径约束，不满足这些约束的合法请求使用 Gather；无效请求在 launch 前拒绝。

## 代码组织

```text
111_ascend950_conv3d_dgrad
├── CMakeLists.txt  # 构建目标
├── README.md  # 中文使用说明
├── README_en.md  # 英文使用说明
├── ascend950_conv3d_dgrad.md  # 分层与数据流设计
├── conv3d_dgrad.cpp  # 静态分块、类型组装与入口
└── gen_data.py  # 生成输入和 CPU FP32 标杆
```

## 使用示例

### 命令行参数

算子通用命令如下：

```bash
output/bin/111_ascend950_conv3d_dgrad N Cin Di Hi Wi Cout Kd Kh Kw sD sH sW dD dH dW pD pH pW dtype [deviceId] [warmup] [iterations] [groups]
```

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `N` | 无 | batch 大小 |
| `Cin / Cout` | 无 | 前向卷积输入、输出通道数 |
| `Di / Hi / Wi` | 无 | 前向输入空间尺寸 |
| `Kd / Kh / Kw` | 无 | 卷积核尺寸 |
| `sD / sH / sW` | 无 | 每轴 stride |
| `dD / dH / dW` | 无 | 每轴 dilation |
| `pD / pH / pW` | 无 | 每轴对称 padding |
| `dtype` | 无 | `float16` 或 `bfloat16` |
| `deviceId` | `0` | 设备编号，范围为 0～7 |
| `warmup` | `5` | 预热次数，允许为 0 |
| `iterations` | `20` | 计时调用次数，必须为正 |
| `groups` | `1` | 卷积分组数 |

所有参数按位置传入；指定后面的可选参数时，须先提供其前面的可选参数，且 `warmup + iterations <= INT32_MAX`。几何参数和 `dtype` 均为必填项。表中的斜线仅用于并列参数名，命令中各值分别传入。

生成器通用命令如下：

```bash
python3 examples/111_ascend950_conv3d_dgrad/gen_data.py N Cin Di Hi Wi Cout Kd Kh Kw sD sH sW dD dH dW pD pH pW dtype [groups]
```

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `N` | 无 | batch 大小 |
| `Cin / Cout` | 无 | 前向卷积输入、输出通道数 |
| `Di / Hi / Wi` | 无 | 前向输入空间尺寸 |
| `Kd / Kh / Kw` | 无 | 卷积核尺寸 |
| `sD / sH / sW` | 无 | 每轴 stride |
| `dD / dH / dW` | 无 | 每轴 dilation |
| `pD / pH / pW` | 无 | 每轴对称 padding |
| `dtype` | 无 | `float16` 或 `bfloat16` |
| `groups` | `1` | 卷积分组数 |

### 执行示例

加载 CANN 环境后，以下命令均在仓库根目录执行。数据生成依赖 CPU PyTorch 和 NumPy。

1. 编译。

    ```bash
    bash scripts/build.sh 111_ascend950_conv3d_dgrad -DCATLASS_ARCH=3510
    ```

2. 生成数据并执行。两个命令均使用当前目录的 `data/`，因此每种 dtype 都先生成再运行。生成器写入输入 dtype 的 `data/dy.bin`、`data/weight.bin`，并使用这些量化后的输入计算 CPU FP32 `data/golden.bin`。

    ```bash
    # FP16
    python3 examples/111_ascend950_conv3d_dgrad/gen_data.py 1 16 3 8 8 16 3 3 3 1 1 1 1 1 1 1 1 1 float16
    output/bin/111_ascend950_conv3d_dgrad 1 16 3 8 8 16 3 3 3 1 1 1 1 1 1 1 1 1 float16 0 5 20
    # BF16
    python3 examples/111_ascend950_conv3d_dgrad/gen_data.py 1 16 3 8 8 16 3 3 3 1 1 1 1 1 1 1 1 1 bfloat16
    output/bin/111_ascend950_conv3d_dgrad 1 16 3 8 8 16 3 3 3 1 1 1 1 1 1 1 1 1 bfloat16 0 5 20
    ```

3. 核对回显。数值比较成功时输出：

    ```text
    Compare success.
    ```

    退出码 `0` 表示本次运行精度检查通过。数值不匹配时输出 `Compare failed.` 并返回 `1`；非法参数或执行错误也返回非零退出码。程序检查文件大小与数值有限性，并通过 `golden::CompareData` 比较完整输出与单标杆。更改几何或 dtype 后须重新生成数据。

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

### 计时口径

`CATLASS average time` 是预热后 `iterations` 次调用的主机提交与流完成平均耗时，不包含输入上传、输出下载和 CPU 比较。设备任务耗时使用 profiling 采集。更改配置后的性能需重新测量，不能用其他静态配置的结果代替。
