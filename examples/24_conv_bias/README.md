# ConvBias Example Readme

## 功能说明

- 算子功能：完成带偏置的 3D 卷积（Conv3d + Bias），输入与权重使用 `NDC1HWC0` / `KDC1KHKWN1N0C0` 私有分形布局，输出写回 `NDC1HWC0` 布局。
- 计算公式：

  $$
    \begin{aligned}
    \text{out}(N_i, C_{out_j}) &= \text{bias}(C_{out_j}) + \sum_{k=0}^{C_{in}-1} \text{weight}(C_{out_j}, k) \star \text{input}(N_i, k) \\
    D_o &= [(D_i + 2 \times p_D - d_D \times (K_d - 1) - 1) / s_D] + 1 \\
    H_o &= [(H_i + 2 \times p_H - d_H \times (K_h - 1) - 1) / s_H] + 1 \\
    W_o &= [(W_i + 2 \times p_W - d_W \times (K_w - 1) - 1) / s_W] + 1
    \end{aligned}
  $$

  其中 $\star$ 表示互相关计算；输入 shape 为 $(N, C_{in}, D_i, H_i, W_i)$，权重 shape 为 $(C_{out}, C_{in}, K_d, K_h, K_w)$，输出 shape 为 $(N, C_{out}, D_o, H_o, W_o)$；$s$、$d$、$p$ 分别为 stride、dilation、padding。

- 支持产品型号：Atlas A2系列产品、Atlas A3系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `input` | Input | `(batch,cin,di,hi,wi)` | `fp16` | 卷积输入特征图，layout 支持 `NDC1HWC0`；落盘排布为 `[batch, di, cin1, hi, wi, cin0]`，`cin0 = 16`、`cin1 = ceilDiv(cin, cin0)` |
| `weight` | Input | `(cout,cin,kd,kh,kw)` | `fp16` | 卷积权重，layout 支持 `KDC1KHKWN1N0C0`；落盘排布为 `[kd*cin1*kh*kw, n1, n0, cin0]`，`n0 = 16`、`n1 = ceilDiv(cout, n0)` |
| `bias` | Input | `(cout,)` | `fp16` | 逐输出通道偏置，layout 支持 `VectorLayout` |
| `output` | Output | `(batch,cout,do,ho,wo)` | `fp16` | 卷积输出，layout 支持 `NDC1HWC0`；落盘排布为 `[batch, do, cout1, ho, wo, cout0]` |

## 使用范围说明

本样例默认采用 w 轴全载的基础 Conv3D 实现，不含 weight bypass、L1 double buffer、pointwise 与 w 轴切分等优化分支；`CoreTileShape = (2,2,2,2)`、`FmapL1TileShape = (16,1,1)`、`FilterL1TileShape = (1,1,16)`、`L0TileShape = (16,16,16)`。当补零、卷积核高宽、地址偏移或归约长度超出默认路径支持范围时，使用[分块回退路径](../../include/catlass/conv/block/block_conv3d_gather.hpp)，整窗补零的位置只输出偏置。

支持范围：

- `stride`、`dilation` 三个方向均不能为 0；`kd`、`kh`、`kw`、`cin0`、`cin1`、`cout` 均不能为 0。
- 各方向补零后的输入长度须能用 `uint32_t` 表示；单侧补零超过 255、卷积核高度或宽度超过 511，或归约长度超过 65535 时使用分块回退路径，SplitK 路径需使用 AIC+AIV 混合启动并传入非空 workspace。
- `batch`、`di`、`hi`、`wi` 须为正整数。
- 卷积核有效感受野不得大于补零后的输入：`di + 2*padD >= dD*(kd-1)+1`、`hi + 2*padH >= dH*(kh-1)+1`、`wi + 2*padW >= dW*(kw-1)+1`。
- L1 搬运量需满足（w 轴全载）：

  $$
    \begin{aligned}
    weightL1Size &= K_h \times K_w \times 512 \\
    hoInL1Max &= 16 / W_o + 2 \\
    hiInL1Max &= \min(H_i,\ (hoInL1Max - 1) \times s_H + 1 + (K_h - 1) \times d_H) \\
    inputL1Size &= hiInL1Max \times W_i \times 32 \\
    weightL1Size &+ inputL1Size + 64 < 524288
    \end{aligned}
  $$

- 上述任一条件不满足时，样例打印 `[ERROR]Invalid input parameters!` 并以非零退出码结束，不下发算子。

## 代码组织

```text
24_conv_bias
├── README.md
├── gen_data.py  # 生成输入与 golden 数据（fmap/weight/bias/golden 四个 bin）
├── conv_bias.cpp  # Conv3d + Bias 的 AscendC 实现
└── CMakeLists.txt
```

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
24_conv_bias [batch] [di] [cin1] [hi] [wi] [cin0] [cout] [kd] [kh] [kw] [sD] [sH] [sW] [dD] [dH] [dW] [pD] [pH] [pW] [deviceId]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `batch` | `1` | 输入 batch 大小 |
| `di` | `1` | 输入深度 |
| `cin1` | `1` | 输入通道分块数，`cin1 = ceilDiv(cin, cin0)` |
| `hi` | `2` | 输入高度 |
| `wi` | `9` | 输入宽度 |
| `cin0` | `16` | 输入通道分块大小（固定 16） |
| `cout` | `1` | 输出通道数 |
| `kd` | `1` | 卷积核深度 |
| `kh` | `1` | 卷积核高度 |
| `kw` | `1` | 卷积核宽度 |
| `sD` / `sH` / `sW` | `1` | 三个方向的卷积步幅 |
| `dD` / `dH` / `dW` | `1` | 三个方向的膨胀系数 |
| `pD` / `pH` / `pW` | `0` | 三个方向的补零大小 |
| `deviceId` | `0` | 指定运行设备ID |

生成测试数据命令行如下：

```bash
# 生成输入与 golden 数据，参数含义与上面的可执行文件一一对应
python3 ./examples/24_conv_bias/gen_data.py 32 64 1 32 48 128 1 1 1 1 1 1 1 1 1 0 0 0 float16
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `batch` | 无 | 输入 batch 大小 |
| `cin` | 无 | 输入通道数（脚本内部换算 `cin1 = ceilDiv(cin, 16)`） |
| `di` / `hi` / `wi` | 无 | 输入深度、高度、宽度 |
| `cout` | 无 | 输出通道数 |
| `kd` / `kh` / `kw` | 无 | 卷积核深度、高度、宽度 |
| `sD` / `sH` / `sW` | 无 | 三个方向的卷积步幅 |
| `dD` / `dH` / `dW` | 无 | 三个方向的膨胀系数 |
| `pD` / `pH` / `pW` | 无 | 三个方向的补零大小 |
| `dtype` | 无 | 数据类型，取值 `float16` 或 `bfloat16` |

### 执行示例

1. 生成测试数据（在当前目录生成 `data/`，含 `fmap.bin`、`weight.bin`、`bias.bin`、`golden.bin`）。

    ```bash
    python3 ./examples/24_conv_bias/gen_data.py 32 64 1 32 48 128 1 1 1 1 1 1 1 1 1 0 0 0 float16
    ```

2. 进入项目根目录，编译样例代码生成相应的算子可执行文件。

    ```bash
    bash scripts/build.sh 24_conv_bias
    ```

3. 在生成 `data/` 的目录下执行算子样例程序（样例按相对路径 `./data` 读取数据，输入 shape 须与第 1 步生成的数据一致）。

    ```bash
    # 可执行文件位于 <项目根目录>/output/bin，需在包含 data/ 的目录下运行
    <项目根目录>/output/bin/24_conv_bias 32 1 4 32 48 16 128 1 1 1 1 1 1 1 1 1 0 0 0 0
    ```

4. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    Compare success.
    ```

## 补充说明

- 样例从可执行文件所在目录的相对路径 `./data/` 读取数据，因此需在生成数据时所在目录（或把 `data/` 拷到该目录）运行可执行文件。
- `cin0` 与 `n0` 固定为 16，`cin1` 由输入通道数向上取整得到，参数需保证二者乘积覆盖真实通道数。
- 编译执行的通用步骤可参考 [quickstart](../../docs/zh/1_Practice/01_quick_start.md#编译执行)。
