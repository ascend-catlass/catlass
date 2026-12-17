# Conv2dWgrad Example Readme

## 功能说明

- 算子功能：实现 Ascend 950 上的二维卷积权重梯度计算，输入为前向输出梯度 dY 和前向输入 X，输出为权重梯度 dW；支持 stride、dilation、对称 padding 与 split-K 归约，仅支持 `groups=1`，不支持转置卷积。
- 计算公式：

  $$
    \begin{aligned}
    dW[o,i,k_h,k_w] =& \sum_{n=0}^{N-1}\sum_{h_o=0}^{H_o-1}\sum_{w_o=0}^{W_o-1}
    dY[n,o,h_o,w_o] \\
    &\cdot X[n,i,\ h_o s_H+k_h d_H-p_H,\ w_o s_W+k_w d_W-p_W] \\
    H_o &= \left\lfloor\frac{H_i+2p_H-d_H(K_h-1)-1}{s_H}\right\rfloor+1 \\
    W_o &= \left\lfloor\frac{W_i+2p_W-d_W(K_w-1)-1}{s_W}\right\rfloor+1
    \end{aligned}
  $$

  其中 $N$ 为 batch 大小，$C_{in}$、$C_{out}$ 分别为输入通道数和输出通道数，$H_i/W_i$ 为输入空间尺寸，$H_o/W_o$ 为输出空间尺寸，$K_h/K_w$ 为卷积核尺寸，$s_H/s_W$ 为 stride，$d_H/d_W$ 为 dilation，$p_H/p_W$ 为对称 padding；越界输入位置按 0 处理。CLI 对每个轴只指定一个 padding 值，并同时作用于该轴两侧。

- 支持产品型号：Ascend 950PR&950DT系列产品

## 样例参数说明

设 `batch` 为 N、`cin` 为 Cin、`cout` 为 Cout、`ho` 为 Ho、`wo` 为 Wo；张量按下表维序连续存储。

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `dY` | Input | `(N, Cout, Ho, Wo)` | `fp16 / bf16` | 前向输出梯度，layout支持`NCHW` |
| `X` | Input | `(N, Cin, Hi, Wi)` | `fp16 / bf16` | 前向输入，layout支持`NCHW`，数据类型与 `dY` 一致 |
| `dW` | Output | `(Cout, Cin, Kh, Kw)` | `fp16 / bf16` | 卷积权重梯度，layout支持`OIHW`，数据类型与 `dY` 一致 |

## 使用范围说明

本样例为 Ascend 950 上的二维卷积权重梯度样例，相对 `00_basic_matmul` 基线扩展了二维卷积窗口展开与 split-K 归约，默认使用 WholeWindow 路径，仅支持 `groups=1` 的普通卷积，不支持转置卷积。

支持范围：

- `groups=1`，仅普通二维卷积，不含转置卷积。
- CLI 的 H/W 两轴 padding 均为对称 padding，每轴只指定一个值并同时作用于该轴两侧；H/W 每侧 padding 须不超过对应卷积核尺寸，超出时 `CanImplement` 返回失败。
- 默认静态配置为 WholeWindow，`TAP_TILE=9`：有 padding 时 `Kh * Kw <= 9`；padding 全 0 时允许 `Kh * Kw > 9`，由多个 tap 组累加完成。
- `Identity1x1` 仅适用于 `Kh=Kw=1`、`stride=1`、`dilation=1`、`Hi=Ho`、`Wi=Wo`、padding 全 0 的几何；模式在源码中选择，修改后需要重新编译，不属于默认命令的运行时切换能力。
- 字段与容量约束：`CanImplement` 要求 `Kh/Kw`、`dilationH/W`、padding 不超过 255，`strideH/strideW` 不超过 63，`Kh * Kw <= 65535`、`Cin/Cout <= 65535`，且所用静态配置的 L1/L0C 分块容量须能容纳问题；超出时拒绝。
- 输出几何与任务空间：声明的 `dY` 输出尺寸须与上述输出尺寸公式一致，且任务空间 `batch * Cout * Ho * Wo` 不超过 `2^32 - 1`；不满足时 `CanImplement` 拒绝并以退出码 2 结束。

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

执行样例命令如下：

```bash
110_ascend950_conv2d_wgrad batch cin hi wi cout ho wo kh kw \
    strideH strideW dilationH dilationW padTop padLeft \
    [dtype] [splitk] [deviceId]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `batch` | 无 | batch 大小 |
| `cin` | 无 | 输入通道数 |
| `hi`、`wi` | 无 | 输入的高度、宽度 |
| `cout` | 无 | 输出通道数 |
| `ho`、`wo` | 无 | 输出梯度的高度、宽度，须与输出尺寸公式一致 |
| `kh`、`kw` | 无 | 卷积核的高度、宽度 |
| `strideH`、`strideW` | 无 | H/W 方向的 stride |
| `dilationH`、`dilationW` | 无 | H/W 方向的 dilation |
| `padTop`、`padLeft` | 无 | H/W 方向的对称 padding，每轴两侧取相同值 |
| `dtype` | `float16` | 输入数据类型，支持 `float16`、`bfloat16` |
| `splitk` | `1` | split-K 请求份数，实际份数不超过归约块数 |
| `deviceId` | `0` | 指定运行设备 ID |


数据由随样例提供的 [gen_data.py](./gen_data.py) 生成。生成测试数据命令行如下：

```bash
python3 examples/110_ascend950_conv2d_wgrad/gen_data.py \
    batch cin hi wi cout ho wo kh kw \
    strideH strideW dilationH dilationW padTop padLeft dtype
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `batch` | 无 | batch 大小 |
| `cin` | 无 | 输入通道数 |
| `hi`、`wi` | 无 | 输入的高度、宽度 |
| `cout` | 无 | 输出通道数 |
| `ho`、`wo` | 无 | 输出梯度的高度、宽度，须与输出尺寸公式一致 |
| `kh`、`kw` | 无 | 卷积核的高度、宽度 |
| `strideH`、`strideW` | 无 | H/W 方向的 stride |
| `dilationH`、`dilationW` | 无 | H/W 方向的 dilation |
| `padTop`、`padLeft` | 无 | H/W 方向的对称 padding，每轴两侧取相同值 |
| `dtype` | 无（必填） | 输入数据类型，支持 `float16`、`bfloat16` |

生成器要求各尺寸、卷积核、stride、dilation 为正数、padding 非负，且输出尺寸与卷积几何一致，否则报错退出；数据写入当前目录的 `data/` 目录，包含 `x.bin`、`dy.bin` 和 CPU 参考结果 `golden.bin`。

### 执行示例

以下示例采用 `3*3` 卷积核，输入为 `(1, 17, 9, 11)`，输出梯度 `dY` 为 `(1, 19, 9, 11)`，stride、dilation 均为 `(1, 1)`，padding 为 `(1, 1)`。

1. 进入项目根目录，加载 CANN 环境，编译样例代码生成相应的算子可执行文件。将环境脚本路径替换为实际安装路径，编译器、CMake 的 ASC 包和运行库使用同一套 CANN 环境。

    ```bash
    source /path/to/ascend-toolkit/set_env.sh
    bash scripts/build.sh 110_ascend950_conv2d_wgrad -DCATLASS_ARCH=3510
    ```

    产物为 `output/bin/110_ascend950_conv2d_wgrad`。

2. 生成测试数据，并切换到可执行文件的编译目录 `output/bin` 执行算子样例程序。生成脚本和算子程序必须在同一工作目录执行，因为两者都使用当前目录下的 `data/`；两条命令的 shape、卷积参数和 dtype 须一致。FP16 与 BF16 两组命令使用同一 `data/` 目录，需先执行一组再执行另一组。

    ```bash
    cd output/bin

    # FP16
    python3 ../../examples/110_ascend950_conv2d_wgrad/gen_data.py \
        1 17 9 11 19 9 11 3 3 1 1 1 1 1 1 float16
    ./110_ascend950_conv2d_wgrad \
        1 17 9 11 19 9 11 3 3 1 1 1 1 1 1 float16 1 0 5 20

    # BF16
    python3 ../../examples/110_ascend950_conv2d_wgrad/gen_data.py \
        1 17 9 11 19 9 11 3 3 1 1 1 1 1 1 bfloat16
    ./110_ascend950_conv2d_wgrad \
        1 17 9 11 19 9 11 3 3 1 1 1 1 1 1 bfloat16 1 0 5 20
    ```

3. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    Compare success.
    ```

## 补充说明

- **模式选择与分块**：`StaticTiling` 位于 `conv2d_wgrad.cpp`，修改模式或分块后必须重新编译，不能通过现有 CLI 切换。默认 `MODE` 为 `WholeWindow`。
  - `WholeWindow`：默认模式，任意合法几何均可用；每个任务归约一个 `2*216` 的输出块，dY 按 `[M,K]` 暂存，X 按输出块对应的输入窗口搬入。
  - `Identity1x1`：仅适用于 `Kh=Kw=1`、`stride=1`、`dilation=1`、`Hi=Ho`、`Wi=Wo`、padding 全 0；此时 dW 等价于 `dY^T x X` 的矩阵乘，M=Cout、N=Cin、K=`batch*Ho*Wo`。
  - 默认 WholeWindow 配置为 DyL1 `<64,432>`、XL1 `<2,216,48>`、L0 `<64,144,64>`、L0B 三级缓冲；Identity1x1 使用 DyL1 `<128,432>`、XL1 `<2,216,128>`、L0 `<128,128,128>`、L0B 二级缓冲。
- **Tiling 调整**：dY 按 `[M,K]` 暂存，X 按输出块对应的输入窗口和通道块搬入，MMAD 的 N 方向覆盖卷积核位置与 16 个输入通道。可从默认 WholeWindow 配置按以下顺序调整：
  1. 选择计算模式；不满足 Identity1x1 几何时只能使用 WholeWindow。
  2. 调整 L0 M/N/K，受 L0A/L0B 双缓冲容量限制，N 同时决定 `TAP_TILE`。
  3. 调整 XL1 的 H/W、通道块和 L0B 级数，受 L1/L0B 容量约束。
  4. 调整 split-K 份数，平衡多核利用率和累加/同步开销。
- **workspace 契约**：split-K 的 FP32 累加缓冲通过 CATLASS 的 workspace 契约提供。调用方用 `GetWorkspaceSize()` 取得字节数并分配，再随 `Initialize()` 传入；漏传时 `Initialize()` 返回 `Status::kInvalid`，不会启动 Kernel。Kernel 每次 launch 前清零该缓冲。
- **与 3D 的差异**：3D 样例（`109_ascend950_conv3d_wgrad`）默认实例受 `TAP_TILE=9` 限制；2D 在无 padding 时可通过多个 tap 组支持 `Kh*Kw>9`，有 padding 时同样受 `Kh*Kw<=9` 限制；3D 无 padding 更大卷积核需要 MultiTap 配置。
- **退出码**：0 表示精度检查通过；1 为参数错误；2 为不支持的几何或数据文件异常；3 为精度不匹配。
- **数据生成依赖**：运行数据生成脚本前需安装 `torch` 与 `numpy`；输入和参考结果按连续内存读写，无需预转换。
- 编译与执行环境准备参考 [quickstart](../../docs/zh/1_Practice/01_quick_start.md#编译执行)。
