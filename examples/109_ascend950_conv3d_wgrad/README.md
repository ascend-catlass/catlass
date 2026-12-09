# Conv3dWgrad Example Readme

## 功能说明

- 算子功能：计算 Ascend 950 上三维卷积的权重梯度。输入为前向输出梯度 dY 和前向输入 X，输出为权重梯度 dW；支持 FP16/BF16、stride、dilation、对称 padding，仅支持 `groups=1`，不支持转置卷积。
- 计算公式：

  $$
    \begin{aligned}
    dW[o,i,k_d,k_h,k_w] =& \sum_{n=0}^{N-1}\sum_{d_o=0}^{D_o-1}\sum_{h_o=0}^{H_o-1}\sum_{w_o=0}^{W_o-1}
    dY[n,o,d_o,h_o,w_o] \\
    &\cdot X[n,i,\ d_o s_D+k_d d_D-p_D,\ h_o s_H+k_h d_H-p_H,\ w_o s_W+k_w d_W-p_W] \\
    &\cdot \mathbf{1}[0\le d_i<D_i]\cdot\mathbf{1}[0\le h_i<H_i]\cdot\mathbf{1}[0\le w_i<W_i]
    \end{aligned}
  $$

  其中 $d_i=d_o s_D+k_d d_D-p_D$、$h_i=h_o s_H+k_h d_H-p_H$、$w_i=w_o s_W+k_w d_W-p_W$ 是对应的输入坐标；越界位置按 0 处理，$\mathbf{1}[\cdot]$ 为有效性指示函数。$N$、$C_{in}$、$C_{out}$ 分别为 batch、输入通道数和输出通道数；$D_i/H_i/W_i$ 为输入空间尺寸，$D_o/H_o/W_o$ 为输出空间尺寸；$K_d/K_h/K_w$ 为卷积核尺寸；$s_D/s_H/s_W$ 为 stride；$d_D/d_H/d_W$ 为 dilation；$p_D/p_H/p_W$ 为对称 padding。2D 情形去掉深度轴即可。

- 各空间轴的输出尺寸（CLI 使用对称 padding）：

  $$
    \begin{aligned}
    D_o &= \left\lfloor\frac{D_i+2p_D-d_D(K_d-1)-1}{s_D}\right\rfloor+1 \\
    H_o &= \left\lfloor\frac{H_i+2p_H-d_H(K_h-1)-1}{s_H}\right\rfloor+1 \\
    W_o &= \left\lfloor\frac{W_i+2p_W-d_W(K_w-1)-1}{s_W}\right\rfloor+1
    \end{aligned}
  $$

- 支持产品型号：Ascend 950PR&950DT系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| dY | Input | `(N, Cout, Do, Ho, Wo)` | fp16 / bf16 | 前向输出梯度，本样例的输入；NCDHW 排布 |
| X | Input | `(N, Cin, Di, Hi, Wi)` | fp16 / bf16 | 前向输入；NCDHW 排布，按原始连续内存读取 |
| dW | Output | `(Cout, Cin, Kd, Kh, Kw)` | fp16 / bf16 | 权重梯度；OIDHW 连续排布 |

## 使用范围说明

本样例面向普通三维卷积的权重梯度计算，默认实例支持：

- `groups=1`，不支持转置卷积。
- dY、X、dW 均为 FP16 或 BF16，计算使用 FP32 累加并在设备上转换为输出类型。
- CLI 的深度、H、W padding 均为对称 padding；每个方向的 padding 不超过对应卷积核尺寸。
- 默认实例一次归约覆盖的 H/W 卷积核位置数不超过 `TAP_TILE=9`，即默认命令支持 `Kh*Kw<=9`。`Kh*Kw>9` 的无 padding 卷积核需要改用补充说明中的 MultiTap 配置并重新编译，不属于默认命令的支持范围。
- 卷积核、stride、dilation、padding 受描述符字段宽度限制，超出时直接拒绝。
- 任务空间（`batch * Cout * Do * Ho * Wo`）不超过 2^32-1。
- 声明的 dY 尺寸必须与上述输出尺寸公式一致；输入尺寸、卷积核、stride、dilation 必须为正，padding 非负。

## 代码组织

```text
109_ascend950_conv3d_wgrad
├── README.md
├── conv3d_wgrad.cpp   # 静态 Tiling、样例入口和 Kernel 启动
├── gen_data.py        # 生成 x/dy/golden 测试数据
└── CMakeLists.txt
```

## 使用示例

### 命令行参数

生成器需要显式指定 `dtype`，不提供默认值：

```bash
python3 examples/109_ascend950_conv3d_wgrad/gen_data.py \
    <N> <Cin> <Di> <Hi> <Wi> <Cout> <Do> <Ho> <Wo> \
    <Kd> <Kh> <Kw> <sD> <sH> <sW> <dD> <dH> <dW> \
    <pD> <pH> <pW> <dtype>
```

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `N` | 无 | batch 大小 |
| `Cin` | 无 | 输入通道数 |
| `Di` | 无 | 输入深度 |
| `Hi` | 无 | 输入高度 |
| `Wi` | 无 | 输入宽度 |
| `Cout` | 无 | 输出通道数 |
| `Do` | 无 | 输出深度，必须与输出尺寸公式一致 |
| `Ho` | 无 | 输出高度，必须与输出尺寸公式一致 |
| `Wo` | 无 | 输出宽度，必须与输出尺寸公式一致 |
| `Kd` | 无 | 深度方向卷积核大小 |
| `Kh` | 无 | 高度方向卷积核大小 |
| `Kw` | 无 | 宽度方向卷积核大小 |
| `sD` | 无 | 深度方向 stride |
| `sH` | 无 | 高度方向 stride |
| `sW` | 无 | 宽度方向 stride |
| `dD` | 无 | 深度方向 dilation |
| `dH` | 无 | 高度方向 dilation |
| `dW` | 无 | 宽度方向 dilation |
| `pD` | 无 | 深度方向对称 padding |
| `pH` | 无 | 高度方向对称 padding |
| `pW` | 无 | 宽度方向对称 padding |
| `dtype` | 无（必填） | 输入数据类型，取 `float16` 或 `bfloat16` |

可执行程序：

```bash
./output/bin/109_ascend950_conv3d_wgrad \
    <N> <Cin> <Di> <Hi> <Wi> <Cout> <Do> <Ho> <Wo> \
    <Kd> <Kh> <Kw> <sD> <sH> <sW> <dD> <dH> <dW> \
    <pD> <pH> <pW> <dtype> [splitk] [device_id] [warmup] [iterations]
```

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `N` | 无 | batch 大小 |
| `Cin` | 无 | 输入通道数 |
| `Di` | 无 | 输入深度 |
| `Hi` | 无 | 输入高度 |
| `Wi` | 无 | 输入宽度 |
| `Cout` | 无 | 输出通道数 |
| `Do` | 无 | 输出深度 |
| `Ho` | 无 | 输出高度 |
| `Wo` | 无 | 输出宽度 |
| `Kd` | 无 | 深度方向卷积核大小 |
| `Kh` | 无 | 高度方向卷积核大小 |
| `Kw` | 无 | 宽度方向卷积核大小 |
| `sD` | 无 | 深度方向 stride |
| `sH` | 无 | 高度方向 stride |
| `sW` | 无 | 宽度方向 stride |
| `dD` | 无 | 深度方向 dilation |
| `dH` | 无 | 高度方向 dilation |
| `dW` | 无 | 宽度方向 dilation |
| `pD` | 无 | 深度方向对称 padding |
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
    bash scripts/build.sh 109_ascend950_conv3d_wgrad -DCATLASS_ARCH=3510
    ```

2. 生成数据并执行。

    FP16：

    ```bash
    python3 examples/109_ascend950_conv3d_wgrad/gen_data.py \
        1 17 4 9 11 19 2 9 11 3 3 3 1 1 1 1 1 1 0 1 1 float16

    ./output/bin/109_ascend950_conv3d_wgrad \
        1 17 4 9 11 19 2 9 11 3 3 3 1 1 1 1 1 1 0 1 1 float16 1 0 5 20
    ```

    BF16（重新生成数据）：

    ```bash
    python3 examples/109_ascend950_conv3d_wgrad/gen_data.py \
        1 17 4 9 11 19 2 9 11 3 3 3 1 1 1 1 1 1 0 1 1 bfloat16

    ./output/bin/109_ascend950_conv3d_wgrad \
        1 17 4 9 11 19 2 9 11 3 3 3 1 1 1 1 1 1 0 1 1 bfloat16 1 0 5 20
    ```

3. 精度检查通过时，程序回显：

    ```text
    Compare success.
    ```

## 补充说明

- **大卷积核与 MultiTap**：默认实例的 `TAP_TILE=9`。需要支持无 H/W padding 的更大卷积核时，可把 `TAP_TILE` 提高到 `Kh*Kw`、通道块降到 1 个（`Conv3dWgradXL1Shape<1, 2, 54, 16>`），并按预算缩小 `BASE_M`、`L0Tile` 的 K 和 `L0B_STAGES`；已验证 `5*5*5`、`7*7*7`、`9*9*9`、`11*11*11`。超过 121 taps 的无 padding 卷积核使用 MultiTap 实例：`TAP_TILE` 保持 9、每任务 1 个通道块、多个 tap 组累加；`12*12*12` 与 `13*13*13` 已验证。有 H/W padding 的 MultiTap 仍会被拒绝。这些配置都需要修改源码后重新编译，不能通过 CLI 切换。
- **深度 padding 接口**：Kernel 支持 `padFront`/`padBack`，但本样例 CLI 只提供一个深度 padding 值，构造参数时前后两侧相同，即样例只对外提供对称 padding。
- **测试覆盖**：`tests/optest` 的 109 接入默认、LargeStride、LargeTap（5×5～11×11）和 MultiTap（12×12/13×13）四个固定实例，并按 `Kh*Kw` 做几何选择，不做性能搜索。
- **workspace 契约**：split-K 的 FP32 累加缓冲通过 CATLASS 的 workspace 契约提供。调用方用 `GetWorkspaceSize()` 取得字节数并分配，再随 `Initialize()` 传入；漏传时 `Initialize()` 返回 `Status::kInvalid`，不会启动 Kernel。Kernel 每次 launch 前清零该缓冲，纯 padding tile 和空 depth tap 的输出为 0。
- **Tiling 调整**：dY 按 `[M,K]` 暂存，M 为输出通道数，K 为归约位置数（`batch*Do*Ho*Wo`）；X 按输出块对应的输入窗口和通道块搬入。`StaticTiling` 位于 `conv3d_wgrad.cpp`，修改后需重新编译。可按以下顺序调整：
  1. 确定 `TAP_TILE` 与 L0 的 N：N 需等于 `TAP_TILE*16*通道块数`。
  2. 调整 L0 M/K，受 L0A/L0B 双缓冲容量限制。
  3. 调整 Chunk 与 XL1，受 L1 缓冲容量限制。
  4. 调整 split-K 份数，平衡多核利用率和累加/同步开销。
- **2D 与 3D 差异**：2D 样例在无 padding 时允许 `Kh*Kw>9`；3D 默认实例受 `TAP_TILE=9` 限制。3D 把深度 tap 与 H/W tap 组一起折叠进 N，2D 只折叠 H/W tap 组。
- **退出码**：0 表示精度检查通过；1 为参数错误；2 为不支持的几何或数据文件异常；3 为精度不匹配。
- 编译与执行环境准备参考 [quickstart](../../docs/zh/1_Practice/01_quick_start.md#编译执行)。
