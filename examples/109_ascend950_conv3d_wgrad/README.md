# Conv3dWgrad Example Readme

## 功能说明

- 算子功能：实现 Ascend 950 上的三维卷积权重梯度计算，输入为前向输出梯度 dY 和前向输入 X，输出为权重梯度 dW；支持 stride、dilation、对称 padding 与 split-K 归约，仅支持 `groups=1`，不支持转置卷积。
- 计算公式：

  $$
    \begin{aligned}
    dW[o,i,k_d,k_h,k_w] =& \sum_{n=0}^{N-1}\sum_{d_o=0}^{D_o-1}\sum_{h_o=0}^{H_o-1}\sum_{w_o=0}^{W_o-1}
    dY[n,o,d_o,h_o,w_o] \\
    &\cdot X[n,i,\ d_o s_D+k_d d_D-p_D,\ h_o s_H+k_h d_H-p_H,\ w_o s_W+k_w d_W-p_W] \\
    D_o &= \left\lfloor\frac{D_i+2p_D-d_D(K_d-1)-1}{s_D}\right\rfloor+1 \\
    H_o &= \left\lfloor\frac{H_i+2p_H-d_H(K_h-1)-1}{s_H}\right\rfloor+1 \\
    W_o &= \left\lfloor\frac{W_i+2p_W-d_W(K_w-1)-1}{s_W}\right\rfloor+1
    \end{aligned}
  $$

  其中 $N$ 为 batch 大小，$C_{in}$、$C_{out}$ 分别为输入通道数和输出通道数，$D_i/H_i/W_i$ 为输入空间尺寸，$D_o/H_o/W_o$ 为输出空间尺寸，$K_d/K_h/K_w$ 为卷积核尺寸，$s_D/s_H/s_W$ 为 stride，$d_D/d_H/d_W$ 为 dilation，$p_D/p_H/p_W$ 为对称 padding；越界输入位置按 0 处理。CLI 对每个轴只指定一个 padding 值，并同时作用于该轴两侧。

- 支持产品型号：Ascend 950PR&950DT系列产品

## 样例参数说明

设 `batch` 为 N、`cin` 为 Cin、`cout` 为 Cout、`dout` 为 Do、`ho` 为 Ho、`wo` 为 Wo；张量按下表维序连续存储。

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `dY` | Input | `(N, Cout, Do, Ho, Wo)` | `fp16 / bf16` | 前向输出梯度，layout支持`NCDHW` |
| `X` | Input | `(N, Cin, Di, Hi, Wi)` | `fp16 / bf16` | 前向输入，layout支持`NCDHW`，数据类型与 `dY` 一致 |
| `dW` | Output | `(Cout, Cin, Kd, Kh, Kw)` | `fp16 / bf16` | 卷积权重梯度，layout支持`OIDHW`，数据类型与 `dY` 一致 |

## 使用范围说明

本样例为 Ascend 950 上的三维卷积权重梯度样例，相对 `00_basic_matmul` 基线扩展了三维卷积窗口展开与 split-K 归约，仅支持 `groups=1` 的普通卷积，不支持转置卷积。

支持范围：

- `groups=1`，仅普通三维卷积，不含转置卷积。
- CLI 的 D/H/W 三轴 padding 均为对称 padding，每轴只指定一个值并同时作用于该轴两侧；H/W 方向每侧 padding 须不超过对应卷积核尺寸，超出时 `CanImplement` 返回失败。
- 默认静态配置的 `TAP_TILE=9`，一次归约覆盖的 H/W 卷积核位置须满足 `Kh * Kw <= 9`；`Kh * Kw > 9` 的无 padding 卷积核需改用补充说明中的 LargeTap 或 MultiTap 配置并重新编译，不属于默认命令的支持范围。
- 字段与容量约束：`CanImplement` 要求 `Kd/Kh/Kw`、`strideD`、`dilationD/H/W`、padding 不超过 255，`strideH/strideW` 不超过 63，`Kd * Kh * Kw <= 65535`、`Cin/Cout <= 65535`，且默认静态配置的 L1/L0C 分块容量须能容纳问题；超出时拒绝。
- 输出几何与任务空间：声明的 `dY` 输出尺寸须与上述输出尺寸公式一致，且任务空间 `batch * Cout * Do * Ho * Wo` 不超过 `2^32 - 1`；不满足时 `CanImplement` 拒绝并以退出码 2 结束。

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

执行样例命令如下：

```bash
109_ascend950_conv3d_wgrad batch cin di hi wi cout dout ho wo kd kh kw \
    strideD strideH strideW dilationD dilationH dilationW \
    padFront padTop padLeft [dtype] [splitk] [deviceId]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `batch` | 无 | batch 大小 |
| `cin` | 无 | 输入通道数 |
| `di`、`hi`、`wi` | 无 | 输入的深度、高度、宽度 |
| `cout` | 无 | 输出通道数 |
| `dout`、`ho`、`wo` | 无 | 输出梯度的深度、高度、宽度，须与输出尺寸公式一致 |
| `kd`、`kh`、`kw` | 无 | 卷积核的深度、高度、宽度 |
| `strideD`、`strideH`、`strideW` | 无 | D/H/W 方向的 stride |
| `dilationD`、`dilationH`、`dilationW` | 无 | D/H/W 方向的 dilation |
| `padFront`、`padTop`、`padLeft` | 无 | D/H/W 方向的对称 padding，每轴两侧取相同值 |
| `dtype` | `float16` | 输入数据类型，支持 `float16`、`bfloat16` |
| `splitk` | `1` | split-K 请求份数，实际份数不超过归约块数 |
| `deviceId` | `0` | 指定运行设备 ID |


数据由随样例提供的 [gen_data.py](./gen_data.py) 生成。生成测试数据命令行如下：

```bash
python3 examples/109_ascend950_conv3d_wgrad/gen_data.py \
    batch cin di hi wi cout dout ho wo kd kh kw \
    strideD strideH strideW dilationD dilationH dilationW \
    padFront padTop padLeft dtype
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `batch` | 无 | batch 大小 |
| `cin` | 无 | 输入通道数 |
| `di`、`hi`、`wi` | 无 | 输入的深度、高度、宽度 |
| `cout` | 无 | 输出通道数 |
| `dout`、`ho`、`wo` | 无 | 输出梯度的深度、高度、宽度，须与输出尺寸公式一致 |
| `kd`、`kh`、`kw` | 无 | 卷积核的深度、高度、宽度 |
| `strideD`、`strideH`、`strideW` | 无 | D/H/W 方向的 stride |
| `dilationD`、`dilationH`、`dilationW` | 无 | D/H/W 方向的 dilation |
| `padFront`、`padTop`、`padLeft` | 无 | D/H/W 方向的对称 padding，每轴两侧取相同值 |
| `dtype` | 无（必填） | 输入数据类型，支持 `float16`、`bfloat16` |

生成器要求各尺寸、卷积核、stride、dilation 为正数、padding 非负，且输出尺寸与卷积几何一致，否则报错退出；数据写入当前目录的 `data/` 目录，包含 `x.bin`、`dy.bin` 和 CPU 参考结果 `golden.bin`。

### 执行示例

以下示例采用 `3*3*3` 卷积核，输入为 `(1, 17, 4, 9, 11)`，输出梯度 `dY` 为 `(1, 19, 2, 9, 11)`，stride、dilation 均为 `(1, 1, 1)`，padding 为 `(0, 1, 1)`。

1. 进入项目根目录，加载 CANN 环境，编译样例代码生成相应的算子可执行文件。将环境脚本路径替换为实际安装路径，编译器、CMake 的 ASC 包和运行库使用同一套 CANN 环境。

    ```bash
    source /path/to/ascend-toolkit/set_env.sh
    bash scripts/build.sh 109_ascend950_conv3d_wgrad -DCATLASS_ARCH=3510
    ```

    产物为 `output/bin/109_ascend950_conv3d_wgrad`。

2. 生成测试数据，并切换到可执行文件的编译目录 `output/bin` 执行算子样例程序。生成脚本和算子程序必须在同一工作目录执行，因为两者都使用当前目录下的 `data/`；两条命令的 shape、卷积参数和 dtype 须一致。FP16 与 BF16 两组命令使用同一 `data/` 目录，需先执行一组再执行另一组。

    ```bash
    cd output/bin

    # FP16
    python3 ../../examples/109_ascend950_conv3d_wgrad/gen_data.py \
        1 17 4 9 11 19 2 9 11 3 3 3 1 1 1 1 1 1 0 1 1 float16
    ./109_ascend950_conv3d_wgrad \
        1 17 4 9 11 19 2 9 11 3 3 3 1 1 1 1 1 1 0 1 1 float16 1 0 5 20

    # BF16
    python3 ../../examples/109_ascend950_conv3d_wgrad/gen_data.py \
        1 17 4 9 11 19 2 9 11 3 3 3 1 1 1 1 1 1 0 1 1 bfloat16
    ./109_ascend950_conv3d_wgrad \
        1 17 4 9 11 19 2 9 11 3 3 3 1 1 1 1 1 1 0 1 1 bfloat16 1 0 5 20
    ```

3. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    Compare success.
    ```

## 补充说明

- **大卷积核与 MultiTap**：默认实例的 `TAP_TILE=9`。需要支持无 H/W padding 的更大卷积核时，可把 `TAP_TILE` 提高到 `Kh*Kw`、通道块降到 1 个（`Conv3dWgradXL1Shape<1, 2, 54, 16>`），并按预算缩小 `BASE_M`、`L0Tile` 的 K 和 `L0B_STAGES`；已验证 `5*5*5`、`7*7*7`、`9*9*9`、`11*11*11`。超过 121 taps 的无 padding 卷积核使用 MultiTap 实例：`TAP_TILE` 保持 9、每任务 1 个通道块、多个 tap 组累加；`12*12*12` 与 `13*13*13` 已验证。有 H/W padding 的 MultiTap 仍会被拒绝。这些配置都需要修改源码后重新编译，不能通过 CLI 切换。
- **深度 padding 接口**：Kernel 支持 `padFront`/`padBack`，但本样例 CLI 只提供一个深度 padding 值，构造参数时前后两侧相同，即样例只对外提供对称 padding。
- **测试覆盖**：`tests/optest` 的 109 接入默认、LargeStride、LargeTap 和 MultiTap 四个固定实例，按几何范围依次尝试，不做性能搜索。
- **workspace 契约**：split-K 的 FP32 累加缓冲通过 CATLASS 的 workspace 契约提供。调用方用 `GetWorkspaceSize()` 取得字节数并分配，再随 `Initialize()` 传入；漏传时 `Initialize()` 返回 `Status::kInvalid`，不会启动 Kernel。Kernel 每次 launch 前清零该缓冲，纯 padding tile 和空 depth tap 的输出为 0。
- **Tiling 调整**：dY 按 `[M,K]` 暂存，M 为输出通道数，K 为归约位置数（`batch*Do*Ho*Wo`）；X 按输出块对应的输入窗口和通道块搬入。`StaticTiling` 位于 `conv3d_wgrad.cpp`，修改后需重新编译。可按以下顺序调整：
  1. 确定 `TAP_TILE` 与 L0 的 N：`FUSED_BLOCKS` 由 L0 的 N 是否大于 `TAP_TILE*16` 决定，`L0B_WIDTH = TAP_TILE*16*FUSED_BLOCKS`。
  2. 调整 L0 M/K，受 L0A/L0B 双缓冲容量限制。
  3. 调整 Chunk 与 XL1，受 L1 缓冲容量限制。
  4. 调整 split-K 份数，平衡多核利用率和累加/同步开销。
- **2D 与 3D 差异**：2D 样例在无 padding 时允许 `Kh*Kw>9`；3D 默认实例受 `TAP_TILE=9` 限制。3D 把深度 tap 与 H/W tap 组一起折叠进 N，2D 只折叠 H/W tap 组。
- **退出码**：0 表示精度检查通过；1 为参数错误；2 为不支持的几何或数据文件异常；3 为精度不匹配。
- **数据生成依赖**：运行数据生成脚本前需安装 `torch` 与 `numpy`；输入和参考结果按连续内存读写，无需预转换。
- 编译与执行环境准备参考 [quickstart](../../docs/zh/1_Practice/01_quick_start.md#编译执行)。
