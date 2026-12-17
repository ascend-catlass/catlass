# Conv3d Example Readme

## 功能说明

- 算子功能：实现带 bias 的三维前向卷积，支持 `fp16` / `bf16`、stride、对称 padding 和 dilation；乘加使用 FP32 累加，写回时转换为输出类型。
- 计算公式：固定一个输出位置和输出通道，将对应的输入窗口与该通道的卷积核逐元素相乘并求和，再加上该通道的 bias。

  $$
    \begin{aligned}
    y_{n,o,d_o,h_o,w_o} &= b_o + \sum_{i=0}^{C_{in}-1}\sum_{k_d}\sum_{k_h}\sum_{k_w}
    x_{n,i,d_i,h_i,w_i}\,w_{o,i,k_d,k_h,k_w}, \\
    d_i &= d_o s_D + k_d d_D - p_D, \\
    h_i &= h_o s_H + k_h d_H - p_H, \\
    w_i &= w_o s_W + k_w d_W - p_W, \\
    O &= \left\lfloor
    \frac{I + 2p - \left(1 + (K - 1)d\right)}{s}
    \right\rfloor + 1
    \end{aligned}
  $$

  其中 $n$、$i$、$o$ 分别索引 batch、输入通道和输出通道；输入窗口与该通道的卷积核逐元素相乘后，对全部输入通道与卷积核位置求和；输入坐标 $d_i/h_i/w_i$ 越出输入范围的位置取 0；$1+(K-1)d$ 为该轴的有效卷积核长度，D、H、W 三轴分别套用输出长度公式，$I$、$K$、$p$、$s$、$d$、$O$ 分别对应该轴的输入长度、卷积核长度、单侧补零量、步长、膨胀率和输出长度。步长决定输入窗口的起点，膨胀率决定窗口内的采样间隔；对称 padding 在两侧各补一次，因此公式中使用 $2p$。

- 支持产品型号：Ascend 950PR&950DT系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `fmap` | Input | `(N, Cin, Di, Hi, Wi)` | `fp16 / bf16` | 输入特征图，layout支持`NCDHW` |
| `weight` | Input | `(Cout, Cin, Kd, Kh, Kw)` | `fp16 / bf16` | 卷积权重，layout支持`OIDHW`，数据类型与 `fmap` 一致 |
| `bias` | Input | `(Cout)` | `fp16 / fp32` | 每个输出通道一个偏置值；数据类型与 `fmap` 联动，`fmap` 为 `bf16` 时取 `fp32` |
| `output` | Output | `(N, Cout, Do, Ho, Wo)` | `fp16 / bf16` | 卷积结果，layout支持`NCDHW`，数据类型与 `fmap` 一致 |

## 使用范围说明

本样例面向 Ascend 950 上的三维前向卷积，适用于使用 `1*1*1`、`3*3*3`、`5*5*5`、`7*7*7` 等常见卷积核的三维卷积，例如步长为 1 的卷积、步长为 2 的下采样和膨胀卷积；相对 `00_basic_matmul` 基线扩展了三维卷积窗口展开与输出通道偏置，仅支持 `groups=1` 的普通前向卷积，不支持转置卷积。

支持范围：

- `groups=1`，仅普通三维前向卷积，不含转置卷积。
- `stride`、`dilation` 和 `padding` 按 D/H/W 顺序填写；每轴只指定一个 `padding` 值，同时作用于该轴两侧。
- 参数校验：host 在参数解析阶段要求输入尺寸、卷积核、`stride` 与 `dilation` 为正整数，`padding` 为非负整数，零值（`padding` 除外）与负值会被拒绝；`fmap` 与 `weight` 的 `Cin` 须一致，无法推导输出尺寸的卷积参数组合会在启动前报错并以非零退出码结束。
- 每轴有效卷积核须满足 `dilation * (K - 1) + 1 <= I + 2 * padding`，否则无法产生输出尺寸，host 报错 `Invalid Conv3D output dimensions` 并以非零退出码结束。
- H/W 方向传给 Load3D 的参数受字段宽度限制，超出时直接拒绝：H/W 步长 `1 <= sH/sW <= 63`，H/W 膨胀率 `1 <= dH/dW <= 255`，H/W 补零量 `0 <= pH/pW <= 255`，卷积核高、宽 `1 <= Kh/Kw <= 511` 且 `Kh * Kw * 16 <= 65535`，输入高、宽 `1 <= Hi/Wi <= 65535`，对齐后的输入通道数 `ceil(Cin / 16) * 16 <= 65535`。
- D 方向由软件计算索引，适用上述各轴共用的约束以及输出尺寸和索引范围检查。

## 代码组织

```text
106_ascend950_conv3d
├── README.md
├── ascend950_conv3d.md  # 卷积分块与流水设计
├── conv3d.cpp           # 配置分块、启动算子并校验输出
├── gen_data.py          # 生成输入、权重、bias 和 CPU 参考结果
└── CMakeLists.txt
```

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
106_ascend950_conv3d batch cin di hi wi cout kd kh kw sD sH sW dD dH dW pD pH pW dtype [device_id]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `batch` | 无 | 输入批量数 |
| `cin` | 无 | 输入通道数 |
| `di`、`hi`、`wi` | 无 | 输入的深度、高度、宽度 |
| `cout` | 无 | 输出通道数 |
| `kd`、`kh`、`kw` | 无 | 卷积核的深度、高度、宽度 |
| `sD`、`sH`、`sW` | 无 | D/H/W 方向的步长 |
| `dD`、`dH`、`dW` | 无 | D/H/W 方向的膨胀率 |
| `pD`、`pH`、`pW` | 无 | D/H/W 方向的单侧补零量，两侧取相同值 |
| `dtype` | 无 | 输入和权重的数据类型，支持 `float16`、`bfloat16` |
| `device_id` | `0` | 运行设备编号 |


数据由随样例提供的 [gen_data.py](./gen_data.py) 生成。生成测试数据命令行如下：

```bash
python3 examples/106_ascend950_conv3d/gen_data.py n cin di hi wi cout kd kh kw sd sh sw dd dh dw pd ph pw dtype
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `n` | 无 | 输入批量数，对应算子程序的 `batch` |
| `cin` | 无 | 输入通道数 |
| `di`、`hi`、`wi` | 无 | 输入的深度、高度、宽度 |
| `cout` | 无 | 输出通道数 |
| `kd`、`kh`、`kw` | 无 | 卷积核的深度、高度、宽度 |
| `sd`、`sh`、`sw` | 无 | D/H/W 方向的步长 |
| `dd`、`dh`、`dw` | 无 | D/H/W 方向的膨胀率 |
| `pd`、`ph`、`pw` | 无 | D/H/W 方向的单侧补零量，两侧取相同值 |
| `dtype` | 无 | 生成的输入和权重的数据类型，支持 `float16`、`bfloat16` |

### 执行示例

以下小卷积采用 `1*3*3` 卷积核：输入 `(1, 16, 1, 10, 18)`，权重 `(32, 16, 1, 3, 3)`，stride、dilation 均为 `(1, 1, 1)`，padding 为 `(0, 0, 0)`，输出为 `(1, 32, 1, 8, 16)`，数据类型为 `fp16`。

1. 进入项目根目录，加载 CANN 环境，编译样例代码生成相应的算子可执行文件。将环境脚本路径替换为实际安装路径，编译器、CMake 的 ASC 包和运行库使用同一套 CANN 环境。

    ```bash
    source /path/to/ascend-toolkit/set_env.sh
    bash scripts/build.sh 106_ascend950_conv3d -DCATLASS_ARCH=3510
    ```

    产物为 `output/bin/106_ascend950_conv3d`。

2. 生成测试数据，并切换到可执行文件的编译目录 `output/bin` 执行算子样例程序。生成脚本和算子程序必须在同一工作目录执行，因为两者都使用当前目录下的 `data/`；两条命令的 shape、卷积参数和 dtype 须一致。

    ```bash
    cd output/bin
    python3 ../../examples/106_ascend950_conv3d/gen_data.py \
        1 16 1 10 18 32 1 3 3 1 1 1 1 1 1 0 0 0 float16
    ./106_ascend950_conv3d \
        1 16 1 10 18 32 1 3 3 1 1 1 1 1 1 0 0 0 float16 0 5 20
    ```

    生成的数据文件如下。

    ```text
    data
    ├── fmap.bin     # NCDHW 输入
    ├── weight.bin   # Cout/Cin/Kd/Kh/Kw 权重
    ├── bias.bin     # 输出通道 bias
    └── golden.bin   # NCDHW，CPU FP32 标杆结果
    ```

3. 核对结果。出现以下输出，表示算子结果与 CPU 参考结果的精度比较通过。

    ```text
    Compare success.
    ```

## 补充说明

- 运行数据生成脚本前需安装 `torch` 与 `numpy`；输入和权重无需预转换，直接按 `NCDHW` / `OIDHW` 连续内存读取。
- 编译与执行环境准备见 [快速开始](../../docs/zh/1_Practice/01_quick_start.md#编译执行)。

### 模式选择

模式和分块由 `conv3d.cpp` 中的 `StaticTiling` 在编译时确定。切换到 `GeneralHw` 时，将 `MODE` 设为 `Conv3dMode::GeneralHw`，按源码中的 HW 参考配置填写输出块高、宽和分块参数，然后重新编译。

| 模式 | 计算方式 | 选择依据 |
| --- | --- | --- |
| `GeneralFlatM` | 将输出 H/W 展平为连续的 M 区间，可跨行计算；输入搬运覆盖所涉及行的完整宽度 | 可作为起始配置，适合沿连续空间区间划分任务。当分块覆盖多行或大部分行宽时，可利用已搬入的输入数据 |
| `GeneralHw` | 按 `OUTPUT_H * OUTPUT_W` 的二维输出块计算，只搬运对应输入区域 | 当 FlatM 搬入整行、当前块却只使用其中一部分时，可尝试 HW 切分宽度，减少无用搬运 |

HW 切块也可能增加卷积窗口之间的重复搬运，并产生更多尾块。

### Tiling 参数

M 表示输出空间点数，N 表示输出通道数，K 表示归约元素数。主要参数如下：

| 参数 | 含义 |
| --- | --- |
| `CORE_N` | 一个核心工作项覆盖的输出通道数 |
| `FmapL1Tile = ConvFmapL1Shape<M, 1, A平面数>` | 输入 L1 的 M 分块和 K 平面数上限 |
| `FilterL1Tile = ConvFilterL1Shape<1, B平面数, N>` | 权重 L1 的 K 平面数上限和 N 分块 |
| `L0Tile = ConvL0Shape<M, K, N>` | L0 分块，参数顺序为 M/K/N |
| `OUTPUT_H/W` | HW 模式的输出块高、宽；FlatM 填写 0 |

默认使用 `GeneralFlatM`，`CORE_N=32`。AL1 为 `<128,1,1>`，BL1 为 `<1,1,32>`，L0 为 `<128,16,32>`（M/K/N）。

### 分块约束

分块需满足对齐和容量要求：M/N/K 按 16 对齐，L1 M/N 分别为 L0 M/N 的整数倍；HW 还要求 L1 M 等于 L0 M，且输出块 H/W 乘积不超过 L0 M。实际输入和输出允许存在尾块，不要求 shape 整除分块。

#### L1 K 平面与 L0 K 的对齐

L1 的 K 参数以“平面”为单位，L0 的 K 参数以“归约元素”为单位：

- 一个 K 平面包含 `Kh * Kw * 16` 个元素。
- 整个归约包含 `Kd * ceil(Cin / 16)` 个 K 平面。
- AL1、BL1 填写的平面数是各自的上限，实际值在上限内根据问题大小、对齐和 L1 容量派生。

当 L1 沿 K 分成多段时，中间完整分段的元素数必须是 L0K 的整数倍。设每段实际平面数为 P，则要求：

```text
(P * Kh * Kw * 16) % L0K == 0
```

等价地，P 必须是 `L0K / gcd(Kh * Kw * 16, L0K)` 的整数倍，其中 gcd 表示最大公约数。
该要求分别作用于 AL1 和 BL1。派生时向下取满足对齐的平面数，不会为了对齐超过用户填写的上限；
若无法容纳一个有效分段，则配置报错。

**尾块例外：** 若一段覆盖整个归约，则不要求总 K 整除 L0K；最后一次 L0 计算允许尾块。
多段归约的最后一段同样允许尾块，但中间完整分段仍须满足上述对齐。

例如，`Kh=Kw=3` 时，每个平面为144个元素：

| L0K | 多段归约的平面数对齐要求 | 示例 |
| --- | --- | --- |
| 16 | 1个平面 | 144能被16整除 |
| 32 | 2个平面 | 2个平面为288个元素，能被32整除 |
| 64 | 4个平面 | 4个平面为576个元素，能被64整除 |

例如总平面数大于2时，平面数上限填2、L0K填64无法形成有效中间分段；若整个归约仅有2个平面，
则可一次覆盖全部归约，最后一个 L0 K 块处理尾部。两种情况都仍须满足 L1/L0 容量限制。
因此，增大 L0K 前需要同时检查平面数上限；L0K=16可消除这一平面分段对齐限制，但不保证所有 shape 都满足容量要求。

### 调整顺序

可从默认 FlatM 配置或注释中的 HW 配置开始，按以下顺序调整：

1. **选择输出区域。** 先比较两种模式的输入搬运范围。HW 的 H/W 乘积尽量利用 L0 M，同时避免切块产生过多窗口重复搬运。
2. **调整 L0 M/N/K。** 增大 M 可在单块内复用权重，增大 N 可复用输入，但都会增加缓冲占用及尾块开销。输出空间或通道数较小时，可比较更小的 M/N。增大 K 可减少归约循环次数，但受 L0A/B 双缓冲容量限制。
3. **调整 L1 和核心分块。** FlatM 可增大 L1 M，一次搬运供多个 L0 M 块使用；增大 L1 N 可供多个 L0 N 块使用。增大 `CORE_N` 可减少通道方向任务，但应避免任务过少而无法利用多核。
4. **调整 K 平面数。** 权重完整 K 能放入 L1，且 L1 N 覆盖 `CORE_N` 时，可驻留权重并跨 M 块复用。无法完整驻留时，需要权衡分段次数与双缓冲空间，平面数并非越大越好。

任务划分、驻留、单双缓冲和遍历顺序根据所填分块自动派生。

### 耗时口径

程序打印的 `CATLASS average time` 包含 Host 提交和流同步时间。比较分块配置时，先确认精度通过，再用 msprof 在相同 shape、dtype 和设备环境下采集 Kernel 耗时。
