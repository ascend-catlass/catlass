# Conv2dWgrad Example Readme

## 功能说明

- 算子功能：计算 Ascend 950 上二维卷积的权重梯度。输入为前向输出梯度 dY 和前向输入 X，输出为权重梯度 dW；支持 FP16/BF16、stride、dilation、对称 padding，仅支持 `groups=1`，不支持转置卷积。
- 计算公式：

  $$
    \begin{aligned}
    dW[o,i,k_h,k_w] =& \sum_{n=0}^{N-1}\sum_{h_o=0}^{H_o-1}\sum_{w_o=0}^{W_o-1}
    dY[n,o,h_o,w_o] \\
    &\cdot X[n,i,\ h_o s_H+k_h d_H-p_H,\ w_o s_W+k_w d_W-p_W] \\
    &\cdot \mathbf{1}[0\le h_i<H_i]\cdot\mathbf{1}[0\le w_i<W_i]
    \end{aligned}
  $$

  其中 $h_i=h_o s_H+k_h d_H-p_H$、$w_i=w_o s_W+k_w d_W-p_W$ 是对应的输入坐标；越界位置按 0 处理，$\mathbf{1}[\cdot]$ 为有效性指示函数。$N$、$C_{in}$、$C_{out}$ 分别为 batch、输入通道数和输出通道数；$H_i/W_i$ 为输入空间尺寸，$H_o/W_o$ 为输出空间尺寸；$K_h/K_w$ 为卷积核尺寸；$s_H/s_W$ 为 stride；$d_H/d_W$ 为 dilation；$p_H/p_W$ 为对称 padding。

- 各空间轴的输出尺寸（CLI 使用对称 padding）：

  $$
    \begin{aligned}
    H_o &= \left\lfloor\frac{H_i+2p_H-d_H(K_h-1)-1}{s_H}\right\rfloor+1 \\
    W_o &= \left\lfloor\frac{W_i+2p_W-d_W(K_w-1)-1}{s_W}\right\rfloor+1
    \end{aligned}
  $$

- 支持产品型号：Ascend 950PR&950DT系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| dY | Input | `(N, Cout, Ho, Wo)` | fp16 / bf16 | 前向输出梯度，本样例的输入；NCHW 排布 |
| X | Input | `(N, Cin, Hi, Wi)` | fp16 / bf16 | 前向输入；NCHW 排布，按原始连续内存读取 |
| dW | Output | `(Cout, Cin, Kh, Kw)` | fp16 / bf16 | 权重梯度；OIHW 连续排布 |

## 使用范围说明

本样例面向普通二维卷积的权重梯度计算，默认使用 WholeWindow 路径，支持：

- `groups=1`，不支持转置卷积。
- dY、X、dW 均为 FP16 或 BF16，计算使用 FP32 累加并在设备上转换为输出类型。
- H/W padding 为对称 padding，每个方向的 padding 不超过对应卷积核尺寸。
- 有 padding 的默认 WholeWindow 配置要求 `Kh*Kw<=9`（`TAP_TILE=9`）。无 padding 时 `Kh*Kw` 可以大于 9，由多个 tap 组累加完成，不属于默认 9 tap 配置的限制。
- `Identity1x1` 只适用于 `Kh=Kw=1`、`stride=1`、`dilation=1`、`Hi=Ho`、`Wi=Wo`、padding 全 0 的几何；其他几何使用 WholeWindow。模式在源码中选择，修改后需要重新编译。
- 卷积核、stride、dilation、padding 受描述符字段宽度限制，超出时直接拒绝。
- 任务空间（`batch * Cout * Ho * Wo`）不超过 2^32-1。
- 声明的 dY 尺寸必须与上述输出尺寸公式一致；输入尺寸、卷积核、stride、dilation 必须为正，padding 非负。

## 代码组织

```text
110_ascend950_conv2d_wgrad
├── README.md
├── conv2d_wgrad.cpp   # 静态 Tiling、样例入口和 Kernel 启动
├── gen_data.py        # 生成 x/dy/golden 测试数据
└── CMakeLists.txt
```

## 使用示例

### 命令行参数

生成器需要显式指定 `dtype`，不提供默认值：

```bash
python3 examples/110_ascend950_conv2d_wgrad/gen_data.py \
    <N> <Cin> <Hi> <Wi> <Cout> <Ho> <Wo> <Kh> <Kw> \
    <sH> <sW> <dH> <dW> <pH> <pW> <dtype>
```

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `N` | 无 | batch 大小 |
| `Cin` | 无 | 输入通道数 |
| `Hi` | 无 | 输入高度 |
| `Wi` | 无 | 输入宽度 |
| `Cout` | 无 | 输出通道数 |
| `Ho` | 无 | 输出高度，必须与输出尺寸公式一致 |
| `Wo` | 无 | 输出宽度，必须与输出尺寸公式一致 |
| `Kh` | 无 | 高度方向卷积核大小 |
| `Kw` | 无 | 宽度方向卷积核大小 |
| `sH` | 无 | 高度方向 stride |
| `sW` | 无 | 宽度方向 stride |
| `dH` | 无 | 高度方向 dilation |
| `dW` | 无 | 宽度方向 dilation |
| `pH` | 无 | 高度方向对称 padding |
| `pW` | 无 | 宽度方向对称 padding |
| `dtype` | 无（必填） | 输入数据类型，取 `float16` 或 `bfloat16` |

可执行程序：

```bash
./output/bin/110_ascend950_conv2d_wgrad \
    <N> <Cin> <Hi> <Wi> <Cout> <Ho> <Wo> <Kh> <Kw> \
    <sH> <sW> <dH> <dW> <pH> <pW> <dtype> [splitk] [device_id] [warmup] [iterations]
```

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `N` | 无 | batch 大小 |
| `Cin` | 无 | 输入通道数 |
| `Hi` | 无 | 输入高度 |
| `Wi` | 无 | 输入宽度 |
| `Cout` | 无 | 输出通道数 |
| `Ho` | 无 | 输出高度 |
| `Wo` | 无 | 输出宽度 |
| `Kh` | 无 | 高度方向卷积核大小 |
| `Kw` | 无 | 宽度方向卷积核大小 |
| `sH` | 无 | 高度方向 stride |
| `sW` | 无 | 宽度方向 stride |
| `dH` | 无 | 高度方向 dilation |
| `dW` | 无 | 宽度方向 dilation |
| `pH` | 无 | 高度方向对称 padding |
| `pW` | 无 | 宽度方向对称 padding |
| `dtype` | `float16` | 输入数据类型，取 `float16` 或 `bfloat16` |
| `splitk` | `1` | split-K 请求份数，实际份数不超过归约块数 |
| `device_id` | `0` | 运行设备 ID |
| `warmup` | `5` | 预热次数，允许为 0 |
| `iterations` | `20` | 计时执行次数，必须为正数 |

### 执行示例

以下命令均从仓库根目录执行，生成器与可执行程序使用同一个 `data/` 工作目录。

1. 编译样例（Ascend 950 需指定 `-DCATLASS_ARCH=3510`）。

    ```bash
    bash scripts/build.sh 110_ascend950_conv2d_wgrad -DCATLASS_ARCH=3510
    ```

2. 生成数据并执行。

    FP16：

    ```bash
    python3 examples/110_ascend950_conv2d_wgrad/gen_data.py \
        1 17 9 11 19 9 11 3 3 1 1 1 1 1 1 float16

    ./output/bin/110_ascend950_conv2d_wgrad \
        1 17 9 11 19 9 11 3 3 1 1 1 1 1 1 float16 1 0 5 20
    ```

    BF16（重新生成数据）：

    ```bash
    python3 examples/110_ascend950_conv2d_wgrad/gen_data.py \
        1 17 9 11 19 9 11 3 3 1 1 1 1 1 1 bfloat16

    ./output/bin/110_ascend950_conv2d_wgrad \
        1 17 9 11 19 9 11 3 3 1 1 1 1 1 1 bfloat16 1 0 5 20
    ```

3. 精度检查通过时，程序回显：

    ```text
    Compare success.
    ```

## 补充说明

- **模式选择与分块**：`StaticTiling` 位于 `conv2d_wgrad.cpp`，修改模式或分块后必须重新编译，不能通过现有 CLI 切换。
  - `WholeWindow`：默认模式，任意合法几何均可用；每个任务归约一个 `2*216` 的输出块，dY 按 `[M,K]` 暂存，X 按输出块对应的输入窗口搬入。
  - `Identity1x1`：仅适用于 `Kh=Kw=1`、`stride=1`、`dilation=1`、`Hi=Ho`、`Wi=Wo`、padding 全 0；此时 dW 等价于 `dY^T x X` 的矩阵乘，M=Cout、N=Cin、K=`batch*Ho*Wo`。
  - 默认 WholeWindow 配置为 DyL1 `<64,432>`、XL1 `<2,216,48>`、L0 `<64,144,64>`、L0B 三级缓冲；Identity1x1 使用 DyL1 `<128,432>`、XL1 `<2,216,128>`、L0 `<128,128,128>`、L0B 二级缓冲。
- **Tiling 调整**：dY 按 `[M,K]` 暂存，X 按输出块对应的输入窗口和通道块搬入，MMAD 的 N 方向覆盖卷积核位置与 16 个输入通道。可从默认 WholeWindow 配置按以下顺序调整：
  1. 选择计算模式；不满足 Identity1x1 几何时只能使用 WholeWindow。
  2. 调整 L0 M/N/K，受 L0A/L0B 双缓冲容量限制，N 同时决定 `TAP_TILE`。
  3. 调整 XL1 的 H/W、通道块和 L0B 级数，受 L1/L0B 容量约束。
  4. 调整 split-K 份数，平衡多核利用率和累加/同步开销。
- **workspace 契约**：split-K 的 FP32 累加缓冲通过 CATLASS 的 workspace 契约提供。调用方用 `GetWorkspaceSize()` 取得字节数并分配，再随 `Initialize()` 传入；漏传时 `Initialize()` 返回 `Status::kInvalid`，不会启动 Kernel。
- **与 3D 的差异**：3D 样例（`109_ascend950_conv3d_wgrad`）默认实例受 `TAP_TILE=9` 限制；2D 在无 padding 时可通过多个 tap 组支持 `Kh*Kw>9`，3D 无 padding 更大卷积核需要 MultiTap 配置。
- **退出码**：0 表示精度检查通过；1 为参数错误；2 为不支持的几何或数据文件异常；3 为精度不匹配。
- 编译与执行环境准备参考 [quickstart](../../docs/zh/1_Practice/01_quick_start.md#编译执行)。
