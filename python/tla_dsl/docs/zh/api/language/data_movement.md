---
nav_order: 3
---

<!--
Manually maintained Chinese Language reference.
Generated English source of truth: docs/en/api/language/data_movement.md
(from python/tla_dsl/tools/generate_kernel_api_reference.py + English docstrings).
Translate/update this file by hand when the English reference changes.
Do not regenerate this file from a glossary.
-->

# 数据搬运

[语言参考](index.md) | [API 速查](../quick_reference.md)

片上与全局内存之间的 tensor 拷贝，以及 UB 寄存器 load/store。

## `tla.copy`

**源码：** [`catlass.core_api.copy`](../../../../catlass/core_api.py)

功能说明：

将 tile 从 `src` 拷到 `dst`。支持的通路与 dtype 见约束说明后的表格。

函数原型：

```python
tla.copy(dst: Tensor, src: Tensor, params: CopyParams | None = None, *, scale: Tensor | None = None, cache_policy: CachePolicy | None = None) -> None
```

参数说明：

- `dst`（`Tensor`）：目的 tile。必填。
- `src`（`Tensor`）：源 tile。必填。
- `params`（`CopyParams | None`）：通路参数，包括 `CopyL0C2DstParams`、
  `CopyGmToUbParams`、`CopyUbToGmParams`、`CopyPadParams` 或 `CopyL12UBParams`。默认 `None`
  （精确字节拷贝 / 无 pad / fixpipe 默认行为）。各类字段见下。
    - `CopyL0C2DstParams`：L0C → GM/L1/UB 的 fixpipe 选项。支持的
      dtype/quant/relu/split 组合见下方 Cube fixpipe 通路表。字段：
        - `unit_flag`（`int`，默认 `0`）：编译期标志，仅允许 `{0, 0b11}`。
          与 `tla.mmad` / `tla.mmad_mx` 的 `unit_flag`（另允许 `0b10`）不同。
        - `relu_enable`（`bool`，默认 `False`）：在通路表允许的路由上，
          quant 之后可选做 ReLU。
        - `quant_mode`（`QuantMode`，默认 `NO_QUANT`）：见下表。
        - `quant_scale`（`float | tla.Float32 | None`，默认 `None`）：
          `quant_mode` 为 `PER_TENSOR` 时必填。可为 Python `float` 或运行期
          `tla.Float32` 标量。
        - `quant_offset`（`int | tla.Int32 | None`，默认 `None`）：仅在
          `PER_TENSOR` 下有意义。可为 Python `int` 或运行期 `tla.Int32`。
          二者均须落在有符号 9bit Offset 域 `[-256, 255]`（前端检查静态 `int`；
          运行期值由调用方保证，越界会在 Fixpipe 编码中按 9bit 截断）。一旦设置，
          目的元素类型须为 `i8` 或 `u8`。
        - `quant_tensor`（`Tensor | None`，默认 `None`）：`quant_mode` 为
          `PER_CHANNEL` 时必填（dequant 参数 tile）。
        - `l0c2ub_mode`（`L0C2UBMode`，默认 `NO_SPLIT_VEC_0`）：L0C→UB 的
          split 选择，对应 fixpipe 表的 `split_mode` 列（见下表）。
        - `atomic_mode`（`AtomicMode`，默认 `NONE`）：L0C→GM **随路**原子写回
          （转换 / quant / ReLU 之后）；无需 `tla.arch.set_ctrl`。细则见约束与
          `AtomicMode` 表；枚举同 `CopyUbToGmParams.atomic_mode`。
    - `CopyGmToUbParams`：GM → UB 载入选项。字段：
        - `compact`（`bool`，默认 `False`）：Ascend 950 上为 `True` 时，按有效
          行宽紧密排列目的 UB 行（见约束说明）。须匹配 RowMajor extent/类型。
    - `CopyUbToGmParams`：UB → GM 写回选项。字段：
        - `atomic_mode`（`AtomicMode`，默认 `NONE`）：**随路**原子写回（无需
          `tla.arch.set_ctrl`）；见下方 `AtomicMode` 表。
        - `compact`（`bool`，默认 `False`）：Ascend 950 上为 `True` 时写回紧密
          UB 行（见约束说明）。与非 `NONE` 的 `atomic_mode` **互斥**。
    - `CopyPadParams`：开启 DataCopyPad（`isPad=true`；GM→UB 或
      GM→L1 VectorLayout→VectorLayout）。支持的通路与 dtype 见下方
      CopyPad 通路表。可选字段（可同时设置，各自默认 `0`）：
        - `left_padding`：最内维**左侧**填充的元素个数（编译期 int，或运行期
          整型/index SSA）。不得为 bool/`tla.Bool`/i1。
        - `right_padding`：最内维**右侧**填充的元素个数（类型规则同
          `left_padding`）。
        - `padding_value`：填充区写入值。默认 `0` 表示零填充。
    - `CopyL12UBParams` 用于 C1V2 混合内核中的 L1→UB。编译期参数
      `l12ub_mode`（`L12UBMode`）取 `NO_SPLIT_VEC_0`（默认）或
      `NO_SPLIT_VEC_1`，分别搬入向量核 0 或 1 的 UB。
- `scale`（`Tensor | None`）：L1 上的 OCP `f8e8m0` 共享指数 tile，用于
  L1→L0A/L0B 的 MX load。以 `i8`/`u8` 存储；目的为 L0A 时 tag
  `tla.arch.zZMxScale`，为 L0B 时 tag `tla.arch.nNMxScale`。默认 `None`。
- `cache_policy`（`CachePolicy | None`）：可选的 L2 缓存提示，作用于本次
  copy 的 GM 端点（`DISABLE` / `NORMAL`）。`GM→*` 打在 GM 源上，`*→GM` 打在
  GM 目的上；不存在 GM→GM 拷贝路由。默认 `None`（省略 hint，BC 使用
  NORMAL）。非 GM 路由上显式传入任意值（含 `NORMAL`）都会报错，应省略该参数。

`CopyL0C2DstParams.quant_mode` 取值：

| 取值 | 含义 |
|---|---|
| `NO_QUANT` | 不做随路 quant |
| `PER_TENSOR` | 须提供 `quant_scale`；可选 `quant_offset` |
| `PER_CHANNEL` | 须提供 `quant_tensor` |

`CopyL0C2DstParams.l0c2ub_mode` 取值：

| 取值 | 含义 |
|---|---|
| `NO_SPLIT_VEC_0` | 不拆分，vector slot 0 |
| `NO_SPLIT_VEC_1` | 不拆分，vector slot 1 |
| `SPLIT_M` | 沿 M 拆分 |
| `SPLIT_N` | 沿 N 拆分 |

`AtomicMode` 取值（`CopyL0C2DstParams.atomic_mode` /
`CopyUbToGmParams.atomic_mode`）：

| 取值 | 含义 |
|---|---|
| `NONE` | 本次不改 CTRL，沿用当前原子状态（kernel 入口关闭原子；**不是**强制普通覆盖写） |
| `ADD` | 随路与 GM 旧值原子加；编译器在本次搬运前后自动开关原子 |
| `MAX` | 随路与 GM 旧值原子取最大；编译器在本次搬运前后自动开关原子 |
| `MIN` | 随路与 GM 旧值原子取最小；编译器在本次搬运前后自动开关原子 |

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.cube()` 或 `tla.vector()` 内调用。
- 拷贝大小按各 tile 的 `origin_shape`。
- UB→GM / L0C→GM 可用 `params.atomic_mode` 做**随路**原子写回
  （`ADD` / `MAX` / `MIN`）：编译器在本次搬运前后自动开关原子，
  **无需** `tla.arch.set_ctrl`。默认 `NONE`（或省略 `params`）**不改** CTRL，
  沿用当前原子状态。Kernel 入口关闭原子，故未手动改 CTRL 时 `NONE`/两参
  copy 为覆盖写。若曾用 `tla.arch.set_ctrl` 打开原子，后续 `NONE`/省略
  `params` 的 copy 仍会沿用；要恢复覆盖写，须将 `atomic_format` 设为
  `AtomicFormat.DISABLED`。原子写回支持的 GM 元素类型为
  i8、i16、i32、f16、bf16 和 f32。L0C 搬出的值先经过所选的类型转换、量化或 ReLU，再参与原子运算。
  UB 到 GM 搬运可省略 `params`，或传入 `CopyUbToGmParams`。该参数对象的
  `atomic_mode` 必须是 `AtomicMode` 枚举成员，默认值为 `AtomicMode.NONE`。
- 当 `params` 为 `CopyPadParams`：通路与 dtype 见下方 CopyPad 通路表。
  侧边计数不得为 bool/`tla.Bool`/i1；静态侧边须满足 pad 字节 ≤32B；两端
  extent 亦为静态时，目的最内维 ≥ src + left + right。
- 静态 `padding_value` 按源元素 dtype 传入。`i1` 使用 `bool` 或 `tla.Bool`，
  整数类型使用裸 `int` 或同类型 Numeric，`f16`、`bf16`、`f32` 和 `f64` 使用裸
  `float` 或同类型 Numeric。对于 `hif8`、`f8e4m3fn`、`f8e5m2`、`f4e2m1x2`、
  `f4e1m2x2` 和 `i4x2`，向 `padding_value` 传入整数，取 `padding_value` 的低 8 位
  作为填充字节。
- 运行期 `padding_value` 接受整型或 `index` 值，其二进制位按源元素 dtype 解释。
  `i1` 的填充值必须是静态值。
- `i64`、`u64` 和 `f64` 只支持零填充。静态填充值须为 `0`，传入运行期值时后端始终填 `0`。
- Ascend 950 上，两个逻辑秩为 3 的视图 `(B, M, N)` 启用批量 GM→L1 布局转换。
  `f8e4m3fn` 和 `f8e5m2` 支持 RowMajor→zN 和 ColumnMajor→nZ。
  `f8e8m0` 支持下表的四条 GM MX scale 通路。
  批次数取自 `origin_shape[0]`，源、目的矩阵间距分别取各自 layout 的首维 stride，
  以元素为单位；内部矩阵 stride 保持二维语义。两端逻辑 extent 必须一致，包括运行时值。
  批次数或矩阵 extent 为零时不发起 DMA。
  其他三维 layout/dtype 组合在编译期报错，不回退到二维拷贝。
- 批量拷贝要求 `params=None`、`scale=None`，批次数为 0～65535，目的批次 stride
  为正、按 32 字节对齐且不超过 65535 个 32 字节块。`f8e8m0` 源矩阵间距必须保持指数对。
  运行时几何参数须满足相同约束。调用方提供足够底层存储，并保证目的矩阵互不重叠；
  允许交错 NZ 布局。
- 在 Ascend 950 上，`CopyGmToUbParams(compact=True)` 将行紧密载入 UB，
  `CopyUbToGmParams(compact=True)` 从 UB 写回紧密排列的行。两种模式都要求源和目的
  为有效尺寸、元素类型一致的 RowMajor tile。支持的元素类型见对应通路。
  两端列 stride 均须为 1，UB 行 stride 须等于有效行宽，GM 行 stride 可以更大。
  使用运行时几何参数时，调用方须保证 GM 行 stride 覆盖有效行宽，且有效尺寸可在一次
  DMA 请求中搬运。compact 载入的 UB 目的地址须按 32 字节对齐。
- packed fp4 在搬运前转换描述符的通路（GM→UB、UB→GM 与 UB→L1）按字节
  搬运：两个 fp4 元素共用一个字节，因此各 tile 最内层的 `origin_shape`、
  最内层起始坐标，以及转换时被折半的 stride，三者均须为偶数，任一为奇数
  都会错开半个字节。被折半的 stride 为：`RowMajor` tile 的行 stride，
  `zN` tile 的 C0 列间距；因此 UB→L1 的 `zN` 目的 tile 同样受此约束。
  仅在运行期才确定的取值无法证明为偶数，因此一并拒绝。Cube 的 GM→L1 fp4
  通路保持 fp4 计数，不受此约束；`tla.experimental.mx_to` 仍接受奇数尺寸
  的 tile，该 tile 只是无法经由字节描述符搬运。
- `scale` 仅对 L1→L0A/L0B 有效；由此加载的 tile 随后须由 `tla.mmad_mx` 消费。
- 当 MX scale 目的位于 L1（`zZMxScale` / `nNMxScale`）时，源 tile 须覆盖 L1 整行，
  并按行堆叠 scale block。仅在行 pitch 为编译期常量时可检查。
- UB→UB 按整 32 字节块计数，行向上取整。起始未 32B 对齐、或多行 pitch
  容不下取整行时拒绝。目的 tag 为 `ColumnMajor` 时为转置：tile 形状须为
  整块 16×C0，1 字节类型为 32×32。
- L1→UB 在 Ascend 950 C1V2 内核的 `tla.cube()` 中执行。形状、步长和坐标可在运行期确定。有效地址须按 32 字节对齐。调用方须保证访问范围有效，搬运参数符合 MTE1 的取值范围。源视图为空时跳过搬运。
    - 两端均为 `VectorLayout` 时，搬运长度取源视图的长度。源总字节数须为 32 的倍数，目的视图须容纳源的全部元素。
    - 两端均为 `RowMajor` 时，有效形状 `origin_shape` 须相同，列步长为 1。一条 DMA 指令搬运全部行。若任一端存在行间隔，每行对应一块。源行宽和两端行步长以字节计均须为 32 的倍数，两端行步长均须覆盖行宽。
    - 分形和 MX scale 通路的两端须有相同的二维有效形状，块步长按 32 字节对齐。分形视图的列坐标按 C0 对齐，MX scale 坐标按 16×2（`zZMxScale`）或 2×16（`nNMxScale`）对齐。分配空间和步长须覆盖完整的 C0 或 scale 分组，含尾部填充。
- GM→L1 的线性搬运使用一维 `VectorLayout`。
- L1→BiasTable 用 `VectorLayout` 连续搬运，用 `RowMajor` 按行搬运。
  `RowMajor` 的源和目的视图须有相同的 `origin_shape`，列步长为 1，行步长
  至少等于列数。形状、行步长和坐标可在运行期确定。L1 和 BiasTable 的有效地址
  分别按 32 和 64 字节对齐，目的须容纳源的全部元素。支持 `f32`→`f32`、
  `i32`→`i32`、`f16`→`f32` 和 `bf16`→`f32`。调用方须保证访问范围和搬运参数有效。
    - 连续的 `RowMajor` 搬运和 `VectorLayout` 类型转换要求源总字节数为 64 的倍数。
    - 搬运多行 `RowMajor` 且任一行步长大于列数时，源每行字节数须为 64 的倍数。
      `stride[0] - origin_shape[1]` 按各自 dtype 换算为字节后，L1 块间隔须为 32 字节的倍数，BiasTable 块间隔须为 64 字节的倍数，使每个目的行的起始地址按 64 字节对齐。
- PER_CHANNEL 反量化参数（`CopyL0C2DstParams.quant_tensor`）为位于 `L1`
  地址空间的 rank-1 `VectorLayout` tile，元素类型 `u64`、单位 stride。
  每个元素携带一个输出通道内全部元素共享的反量化参数，因此长度须与目的
  tile 通道数精确一致（`tile_view` 裁剪后的 `originShape[1]`）。两侧长度
  均为静态时不相等即编译报错。
- `@tla.kernel(core_ratio=tla.arch.C1V1)`（Ascend 950 CV 1:1）下拒绝
  `L0C`→`UB` 与 `L1`→`UB` 通路：`L0C`→`UB` 改为经 `GM` 搬运，先
  `L0C`→`GM`，再 `GM`→`UB`。
- L0C→UB 的 1-byte 目的（`i8`/`u8`/`f8e4m3fn`/`hif8`）：Fixpipe **不论**
  `unit_flag` 都会把写出维（RowMajor 的 `N` / ColumnMajor 的 `M`）按块长
  上取整到 32 元素。静态 UB 行距须 `>= RoundUp(写出维, 32)`（RowMajor 的
  `stride0`，ColumnMajor 的 `stride1`），否则多写部分会踩到下一行或越界。
  首选把写出维本身对齐到 32。若 `unit_flag != 0`，mmad 仍按 16 计分形，
  静态写出维未对齐还会挂死，前端因此要求 `N % 32 == 0`（RowMajor）或
  `M % 32 == 0`（ColumnMajor）。`unit_flag=0` **只消除挂死**，行距仍须覆盖
  RoundUp 写出（且 mmad 须改走 flag 同步）。动态 shape/stride 不做该静态
  校验（调用方约定）。**GM** 上的 1-byte 目的不受此限。
- **预打包 `GM` tile：** 已按分形顺序存放的缓冲区可用 `zN` 或转置排布的
  `nZ` tag 描述，并拷贝到相同布局的 L1 tile，不再重排数据。GM 源 tag 仅使用
  对齐的 `zN` / `nZ`；UB↔L1 中 UB 端的 `zNUnAlign` 沿 M 轴紧凑存储，GM 端的
  `zNUnAlign` 则表示供 `tla.experimental.img2col` 使用的 NC1HWC0 特征图。
  两端容量均须覆盖 Padding：`zN` 为 `ceil(M/16) * 16` 行，`nZ` 为
  `ceil(M/C0) * C0` 行、`ceil(N/16) * 16` 列；搬运以完整分形为单位，
  最后一个行组也会完整搬运。
- 整 tile DMA 使用 `tla.copy`。寄存器级 UB 非对齐访问请改用
  `tensor.load` / `tensor.store`，并传入 `UnalignLoadParams` /
  `UnalignStoreParams`。
- **尺寸未按 32 字节对齐时：** C0 为 32 字节。ND GM↔UB 时，优先让主导维的
  字节数是 32 的倍数。否则保持 `origin_shape` 为真实尺寸并放大物理
  layout，或改用非对齐 load/store。

无 scale 的 Cube 拷贝通路，`tla.copy(dst, src, scale=None)`

|`src_addr`|`src_layout`|`dst_addr`|`dst_layout`|`dtypes`|
|----------|------------|----------|------------|--------|
|`gm`|`RowMajor`|`l1`|`zN`|`f32`,`f16`,`bf16`,`i8`,`i1`,`hif8`,`i16`,`i32`,`u8`,`u16`,`u32`,`f8e4m3fn`,`f8e5m2`,`f4e2m1`,`f4e1m2`|
|`gm`|`ColumnMajor`|`l1`|`nZ`|`f32`,`f16`,`bf16`,`i8`,`i1`,`hif8`,`i16`,`i32`,`u8`,`u16`,`u32`,`f8e4m3fn`,`f8e5m2`,`f4e2m1`,`f4e1m2`|
|`gm`|`zN`|`l1`|`zN`|`f32`,`f16`,`bf16`,`i8`,`i16`,`i32`,`u8`,`u16`,`u32`,`i1`,`hif8`,`f8e4m3fn`,`f8e5m2`,`f4e2m1`,`f4e1m2`|
|`gm`|`nZ`|`l1`|`nZ`|`f32`,`f16`,`bf16`,`i8`,`i16`,`i32`,`u8`,`u16`,`u32`,`i1`,`hif8`,`f8e4m3fn`,`f8e5m2`,`f4e2m1`,`f4e1m2`|
|`gm`|`zNUnAlign`|`l1`|`zNUnAlign`|`f16`,`bf16`,`f32`,`i32`,`u32`,`i8`,`u8`,`hif8`,`f8e4m3fn`,`f8e5m2`|
|`gm`|`RowMajorMxScaleA`|`l1`|`zZMxScale`|`f8e8m0`|
|`gm`|`ColMajorMxScaleA`|`l1`|`zZMxScale`|`f8e8m0`|
|`gm`|`RowMajorMxScaleB`|`l1`|`nNMxScale`|`f8e8m0`|
|`gm`|`ColMajorMxScaleB`|`l1`|`nNMxScale`|`f8e8m0`|
|`gm`|`VectorLayout`|`l1`|`VectorLayout`|`f32`,`f16`,`bf16`,`i8`,`i1`,`i16`,`i32`,`i64`,`u8`,`u16`,`u32`,`u64`,`f64`,`f8e4m3fn`,`f8e5m2`,`hif8`|
|`l1`|`zN`|`ub`|`RowMajor`|`f32`,`f16`,`bf16`,`i8`,`i1`,`i16`,`i32`,`u8`,`u16`,`u32`,`f8e4m3fn`,`f8e5m2`,`hif8`,`f4e2m1`,`f4e1m2`|
|`l1`|`zN`|`ub`|`zN`|`f32`,`f16`,`bf16`,`i8`,`i1`,`i16`,`i32`,`u8`,`u16`,`u32`,`f8e4m3fn`,`f8e5m2`,`hif8`,`f4e2m1`,`f4e1m2`|
|`l1`|`zN`|`ub`|`zNUnAlign`|`f32`,`f16`,`bf16`,`i8`,`f8e4m3fn`,`f8e5m2`,`hif8`|
|`l1`|`zZMxScale`|`ub`|`zZMxScale`|`f8e8m0`|
|`l1`|`nNMxScale`|`ub`|`nNMxScale`|`f8e8m0`|
|`l1`|`RowMajor`|`ub`|`RowMajor`|`f32`,`f16`,`bf16`,`i8`,`i1`,`i16`,`i32`,`u8`,`u16`,`u32`,`f8e4m3fn`,`f8e5m2`,`hif8`,`f4e2m1`,`f4e1m2`,`f8e8m0`|
|`l1`|`VectorLayout`|`ub`|`VectorLayout`|`f32`,`f16`,`bf16`,`i8`,`i1`,`i16`,`i32`,`u8`,`u16`,`u32`,`f8e4m3fn`,`f8e5m2`,`hif8`,`f4e2m1`,`f4e1m2`,`f8e8m0`|
|`l1`|`VectorLayout`|`biasbuf`|`VectorLayout`|`f32`,`i32`,`f16`,`bf16`|
|`l1`|`RowMajor`|`biasbuf`|`RowMajor`|`f32`,`i32`,`f16`,`bf16`|
|`l1`|`zN`|`l0a`|`zN`|`f32`,`f16`,`bf16`,`i8`,`u32`,`f8e4m3fn`,`f8e5m2`,`hif8`,`f4e2m1`,`f4e1m2`|
|`l1`|`nZ`|`l0a`|`zN`|`f32`,`f16`,`bf16`,`i8`,`u32`,`f8e4m3fn`,`f8e5m2`,`hif8`,`f4e2m1`,`f4e1m2`|
|`l1`|`VectorLayout`|`l0a`|`VectorLayout`|`f32`,`f16`,`bf16`,`i8`,`f8e4m3fn`,`f8e5m2`,`hif8`|
|`l1`|`zN`|`l0b`|`nZ`|`f32`,`f16`,`bf16`,`i8`,`u32`,`f8e4m3fn`,`f8e5m2`,`hif8`,`f4e2m1`,`f4e1m2`|
|`l1`|`nZ`|`l0b`|`nZ`|`f32`,`f16`,`bf16`,`i8`,`u32`,`f8e4m3fn`,`f8e5m2`,`hif8`,`f4e2m1`,`f4e1m2`|

带 scale 的 Cube 拷贝通路（供 `tla.mmad_mx`），即
`tla.copy(dst=l0a|l0b, src=l1, scale=scale)`；scale 仅支持 `f8e8m0`，
且 scale 的 `l1->l0` 不支持转置。

|`src_addr`|`src_layout`|`dst_addr`|`dst_layout`|`scale_addr`|`scale_layout`|`dtypes`|
|----------|------------|----------|------------|------------|--------------|--------|
|`l1`|`zN`|`l0a`|`zN`|`l1`|`zZMxScale`|`f8e4m3fn`,`f8e5m2`,`f4e2m1`,`f4e1m2`|
|`l1`|`nZ`|`l0a`|`zN`|`l1`|`zZMxScale`|`f8e4m3fn`,`f8e5m2`,`f4e2m1`,`f4e1m2`|
|`l1`|`zN`|`l0b`|`nZ`|`l1`|`nNMxScale`|`f8e4m3fn`,`f8e5m2`,`f4e2m1`,`f4e1m2`|
|`l1`|`nZ`|`l0b`|`nZ`|`l1`|`nNMxScale`|`f8e4m3fn`,`f8e5m2`,`f4e2m1`,`f4e1m2`|

Cube fixpipe 通路：从 L0C 拷到 GM/L1/UB。
fixpipe 支持随路 quant 与 relu；quant 模式支持 `NO_QUANT`、`PER_TENSOR`、`PER_CHANNEL`。
规则：

- 链路为 (l0c acc) → quant（可选）→ relu（可选）→ 写出到 dst。
- `NO_QUANT` 含纯数据类型转换，如 `f32`→`f16`、`f32`→`bf16`。
- 目的为 UB 时额外有 `split_mode`：nosplit（`NO_SPLIT_VEC_0`、`NO_SPLIT_VEC_1`）与
  split（`SPLIT_M`、`SPLIT_N`）。
- 目的为 `(ub, ColumnMajor)` 时仅支持 `nosplit`。
- UB 的 `split` 模式下禁用任何 quant_mode/relu，也不做纯 cast，仅允许
  `f32`→`f32` 与 `i32`→`i32`。
- 原生 NZ 写出使用 `SPLIT_M`，L0C 源和 UB 目的均采用 `L0Clayout`。两个拷贝操作数均描述紧凑的静态 `(M, N)` Tile，坐标均为零，元素类型同为 `f32` 或同为 `i32`。两个维度均为正数，且满足 `M % 32 == 0`、`N % 16 == 0`、`M <= 65535` 和 `N <= 4095`。每个 AIV 为 `(M/2, N)` 预留空间，并以 16×16 分形块接收对应的一半行。块内每行连续存放 16 列，列块步长为 `(M/2) * 16` 个元素。FIX 完成后，在本地 UB Tile 上构造紧凑的 `(M/2, N)` `L0Clayout` 视图。使用跨核标志保证 AIV 在 FIX 完成后读取。
- 目的为 L1 的量化拷贝仅支持 `zN` 布局。
- L0C→UB 的 1-byte 目的（`i8`/`u8`/`f8e4m3fn`/`hif8`）：Fixpipe **不论**
  `unit_flag` 都会把写出维（RowMajor 的 `N` / ColumnMajor 的 `M`）按块长
  上取整到 32 元素。静态 UB 行距须 `>= RoundUp(写出维, 32)`（RowMajor 的
  `stride0`，ColumnMajor 的 `stride1`），否则多写部分会踩到下一行或越界。
  首选把写出维本身对齐到 32。若 `unit_flag != 0`，mmad 仍按 16 计分形，
  静态写出维未对齐还会挂死，前端因此要求 `N % 32 == 0`（RowMajor）或
  `M % 32 == 0`（ColumnMajor）。`unit_flag=0` **只消除挂死**，行距仍须覆盖
  RoundUp 写出（且 mmad 须改走 flag 同步）。动态 shape/stride 不做该静态
  校验（调用方约定）。**GM** 上的 1-byte 目的不受此限。

|`dst`|`dst_layout`|`split_mode`|`quant_mode`|`relu`|`src_dtype`:`dst_dtype`|
|-----|------------|------------|------------|------|-----------------------|
|`gm`|`RowMajor`|`-`|`NO_QUANT`|`False`|`f32`: `f32`,`f16`,`bf16`<br>`i32`: `i32`|
|`gm`|`ColumnMajor`|`-`|`NO_QUANT`|`False`|`f32`: `f32`,`f16`,`bf16`<br>`i32`: `i32`|
|`l1`|`zN`|`-`|`NO_QUANT`|`False`|`f32`: `f32`,`f16`,`bf16`<br>`i32`: `i32`|
|`ub`|`RowMajor`|`nosplit`|`NO_QUANT`|`False`|`f32`: `f32`,`f16`,`bf16`<br>`i32`: `i32`|
|`ub`|`RowMajor`|`split`|`NO_QUANT`|`False`|`f32`: `f32`<br>`i32`: `i32`|
|`ub`|`L0Clayout`|`SPLIT_M`|`NO_QUANT`|`False`|`f32`: `f32`<br>`i32`: `i32`|
|`ub`|`ColumnMajor`|`nosplit`|`NO_QUANT`|`False`|`f32`: `f32`,`f16`,`bf16`<br>`i32`: `i32`|
|`gm`|`RowMajor`|`-`|`NO_QUANT`|`True`|`f32`: `f32`,`f16`,`bf16`<br>`i32`: `i32`|
|`gm`|`ColumnMajor`|`-`|`NO_QUANT`|`True`|`f32`: `f32`,`f16`,`bf16`<br>`i32`: `i32`|
|`l1`|`zN`|`-`|`NO_QUANT`|`True`|`f32`: `f32`,`f16`,`bf16`<br>`i32`: `i32`|
|`ub`|`RowMajor`|`nosplit`|`NO_QUANT`|`True`|`f32`: `f32`,`f16`,`bf16`<br>`i32`: `i32`|
|`ub`|`ColumnMajor`|`nosplit`|`NO_QUANT`|`True`|`f32`: `f32`,`f16`,`bf16`<br>`i32`: `i32`|
|`gm`|`RowMajor`|`-`|`PER_TENSOR`|`False`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`gm`|`RowMajor`|`-`|`PER_TENSOR`|`True`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`gm`|`ColumnMajor`|`-`|`PER_TENSOR`|`False`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`gm`|`ColumnMajor`|`-`|`PER_TENSOR`|`True`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`ub`|`RowMajor`|`nosplit`|`PER_TENSOR`|`False`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`ub`|`RowMajor`|`nosplit`|`PER_TENSOR`|`True`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`ub`|`ColumnMajor`|`nosplit`|`PER_TENSOR`|`False`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`ub`|`ColumnMajor`|`nosplit`|`PER_TENSOR`|`True`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`gm`|`RowMajor`|`-`|`PER_CHANNEL`|`False`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`gm`|`RowMajor`|`-`|`PER_CHANNEL`|`True`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`gm`|`ColumnMajor`|`-`|`PER_CHANNEL`|`False`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`gm`|`ColumnMajor`|`-`|`PER_CHANNEL`|`True`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`ub`|`RowMajor`|`nosplit`|`PER_CHANNEL`|`False`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`ub`|`RowMajor`|`nosplit`|`PER_CHANNEL`|`True`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`ub`|`ColumnMajor`|`nosplit`|`PER_CHANNEL`|`False`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`ub`|`ColumnMajor`|`nosplit`|`PER_CHANNEL`|`True`|`f32`: `f32`,`f16`,`bf16`,`i8`,`u8`,`f8e4m3fn`,`hif8`<br>`i32`: `f16`,`bf16`,`i8`,`u8`|
|`l1`|`zN`|`-`|`PER_TENSOR`|`False`|`f32`: `f16`,`bf16`,`i8`<br>`i32`: `f16`,`bf16`,`i8`|
|`l1`|`zN`|`-`|`PER_TENSOR`|`True`|`f32`: `f16`,`bf16`,`i8`<br>`i32`: `f16`,`bf16`,`i8`|
|`l1`|`zN`|`-`|`PER_CHANNEL`|`False`|`f32`: `f16`,`bf16`,`i8`<br>`i32`: `f16`,`bf16`,`i8`|
|`l1`|`zN`|`-`|`PER_CHANNEL`|`True`|`f32`: `f16`,`bf16`,`i8`<br>`i32`: `f16`,`bf16`,`i8`|

Vector 拷贝通路

|`src_addr`|`src_layout`|`dst_addr`|`dst_layout`|`dtypes`|
|----------|------------|----------|------------|--------|
|`gm`|`RowMajor`|`ub`|`RowMajor`|`i64`,`u64`,`f64`,`f32`,`f16`,`bf16`,`i32`,`i16`,`i8`,`i1`,`u32`,`u16`,`u8`,`f8e4m3fn`,`f8e5m2`,`f8e8m0`,`f4e2m1`,`f4e1m2`,`i4x2`,`hif8`,`f4e2m1x2`,`f4e1m2x2`|
|`gm`|`VectorLayout`|`ub`|`VectorLayout`|`i64`,`u64`,`f64`,`i1`,`f32`,`f16`,`bf16`,`i32`,`i16`,`i8`,`u32`,`u16`,`u8`,`f8e4m3fn`,`f8e5m2`,`f4e2m1`,`f4e1m2`,`hif8`,`f4e2m1x2`,`f4e1m2x2`,`i4x2`|
|`ub`|`RowMajor`|`gm`|`RowMajor`|`i64`,`u64`,`f64`,`f32`,`f16`,`bf16`,`i32`,`i16`,`i8`,`i1`,`u32`,`u16`,`u8`,`f8e4m3fn`,`f8e5m2`,`f8e8m0`,`f4e2m1`,`f4e1m2`,`i4x2`,`hif8`,`f4e2m1x2`,`f4e1m2x2`|
|`ub`|`VectorLayout`|`gm`|`VectorLayout`|`i64`,`u64`,`f64`,`i1`,`f32`,`f16`,`bf16`,`i32`,`i16`,`i8`,`u32`,`u16`,`u8`,`f8e4m3fn`,`f8e5m2`,`f4e2m1`,`f4e1m2`,`hif8`,`f4e2m1x2`,`f4e1m2x2`,`i4x2`|
|`ub`|`RowMajor`|`ub`|`RowMajor`|`f32`,`f16`,`bf16`,`i32`,`i16`,`i8`,`i1`,`u32`,`u16`,`u8`,`i64`,`u64`,`f64`,`f8e4m3fn`,`f8e5m2`,`f8e8m0`,`f4e2m1`,`f4e1m2`,`hif8`,`i4x2`|
|`ub`|`RowMajor`|`ub`|`ColumnMajor`|`f32`,`f16`,`bf16`,`i32`,`i16`,`i8`,`i1`,`u32`,`u16`,`u8`,`f8e4m3fn`,`f8e5m2`,`f8e8m0`,`hif8`,`i4x2`|
|`ub`|`RowMajor`|`l1`|`zN`|`f32`,`f16`,`bf16`,`i8`,`i1`,`i16`,`i32`,`u8`,`u16`,`u32`,`f8e4m3fn`,`f8e5m2`,`hif8`,`f4e2m1`,`f4e1m2`|
|`ub`|`zN`|`l1`|`zN`|`f32`,`f16`,`bf16`,`i8`,`i1`,`i16`,`i32`,`u8`,`u16`,`u32`,`f8e4m3fn`,`f8e5m2`,`hif8`,`f4e2m1`,`f4e1m2`|
|`ub`|`zNUnAlign`|`l1`|`zN`|`f32`,`f16`,`bf16`,`i8`,`f8e4m3fn`,`f8e5m2`,`hif8`|
|`ub`|`zZMxScale`|`l1`|`zZMxScale`|`f8e8m0`|
|`ub`|`nNMxScale`|`l1`|`nNMxScale`|`f8e8m0`|

CopyPad 通路：`tla.copy(dst, src, params=CopyPadParams(...))`。
开启 AscendC DataCopyPad（`isPad=true`），覆盖 Vector 的 GM→UB 与 Cube 的
GM→L1 VectorLayout→VectorLayout。下表列出各通路支持的 dtype。
填充元素个数和 `padding_value` 的要求见上方约束。

|`src_addr`|`src_layout`|`dst_addr`|`dst_layout`|`dtypes`|
|----------|------------|----------|------------|--------|
|`gm`|`RowMajor`|`ub`|`RowMajor`|`f32`,`f16`,`bf16`,`i32`,`u32`,`i16`,`u16`,`i8`,`u8`,`i1`,`i64`,`u64`,`f64`,`hif8`,`f8e4m3fn`,`f8e5m2`,`f4e2m1x2`,`f4e1m2x2`,`i4x2`|
|`gm`|`VectorLayout`|`ub`|`VectorLayout`|`f32`,`f16`,`bf16`,`i32`,`u32`,`i16`,`u16`,`i8`,`u8`,`i1`,`i64`,`u64`,`f64`,`hif8`,`f8e4m3fn`,`f8e5m2`,`f4e2m1x2`,`f4e1m2x2`,`i4x2`|
|`gm`|`VectorLayout`|`l1`|`VectorLayout`|`f32`,`f16`,`bf16`,`i32`,`u32`,`i16`,`u16`,`i8`,`u8`,`i1`,`i64`,`u64`,`f64`,`hif8`|

调用示例：

```python
# --- 1) 对齐 GM ↔ UB（RowMajor，满足 32 字节对齐） ---
# 前：x_gm[i, j] 为 ND 数据；x_ub 为空。origin_shape==(M, N)。
with tla.vector():
    tla.copy(dst=x_ub, src=x_gm)
    tla.copy(
        dst=x_ub,
        src=x_gm,
        cache_policy=tla.params.CachePolicy.DISABLE,
    )  # 可选：对 GM 源设置 L2 Cache 提示
    # 后：对 origin_shape 内所有逻辑 (i, j)，x_ub[i, j] == x_gm[i, j]。
    tla.copy(dst=y_gm, src=y_ub)

# --- 2) ND → zN：GM RowMajor → L1 zN（排布变化） ---
l1_a = tla.make_tensor_like(l1_ptr, gm_a, layoutTag=tla.arch.zN)
with tla.cube():
    tla.copy(dst=l1_a, src=gm_a)

# --- 3) M 不是 16 的倍数：zNUnAlign ---
l1_unalign = tla.make_tensor_like(l1_ptr, gm_tile, layoutTag=tla.arch.zNUnAlign)
with tla.cube():
    tla.copy(dst=l1_unalign, src=gm_tile)

# 批量拷贝 f8e4m3fn 或 f8e5m2 时，两个 tensor 的 layout 都携带批次数和间距。
# src_step 和 dst_step 是独立的元素间距。
src3 = tla.make_tensor(src_ptr, tla.make_layout(
    tla.make_shape(batch_count, valid_rows, 128),
    tla.make_stride(src_step, 128, 1)))
dst3 = tla.make_tensor(dst_ptr, tla.make_layout(
    tla.make_shape(batch_count, (16, 8), (32, 4)),
    tla.make_stride(dst_step, (32, 512), (1, 4096)),
    origin_shape=tla.make_shape(batch_count, valid_rows, 128),
    layoutTag=tla.arch.zN))
with tla.cube():
    tla.copy(dst3, src3)

# --- 4) 预打包 GM zN：按块搬运，不改变排布 ---
# Host 缓冲区已按 zN 排布，并补齐到 ceil(M/16) * 16 行。
# 两端使用相同布局树，搬运不再重排数据。
gm_zn = tla.make_tensor(
    gm_ptr, tla.make_layout_with_tag((m_pad16, k), dtype_a, tla.arch.zN)
)
l1_zn = tla.make_tensor_like(l1_ptr, gm_zn, tla.arch.zN)
with tla.cube():
    tla.copy(dst=l1_zn, src=gm_zn)

# --- 5) 预打包 GM nZ：转置排布的对应搬运 ---
# nZ 的两轴分别补齐到 ceil(M/C0) * C0 行、ceil(N/16) * 16 列，
# 搬运按完整 C0 行组进行，两端缓冲区均须覆盖该容量。
gm_nz = tla.make_tensor(
    gm_ptr, tla.make_layout_with_tag((m_pad_c0, n_pad16), dtype_a, tla.arch.nZ)
)
l1_nz = tla.make_tensor_like(l1_ptr, gm_nz, tla.arch.nZ)
with tla.cube():
    tla.copy(dst=l1_nz, src=gm_nz)

# --- 6) 一维连续数据：VectorLayout ---
# 一行 bias 用一维连续元素表示，不使用 (1, N) tile。搬运两端使用
# 相同 tag：先从 GM 搬到 L1，
# 再从 L1 搬到 bias table 缓冲区。
gm_bias = tla.tile_view(gm_bias_full, tla.make_shape(n), tla.make_coord(0))
l1_bias = tla.make_tensor_like(l1_bias_ptr, gm_bias, tla.arch.VectorLayout)
l0_bias = tla.make_tensor_like(l0_bias_ptr, l1_bias, tla.arch.VectorLayout)
with tla.cube():
    tla.copy(dst=l1_bias, src=gm_bias)
    tla.copy(dst=l0_bias, src=l1_bias)
    tla.mmad(l0_c, l0_a, l0_b, init_c=True, unit_flag=0, bias=l0_bias)

# 相关（寄存器路径，不是 tla.copy）：UB ↔ vector 寄存器非对齐访问
#   with tla.vec.func(mode="simd"):
#       x_reg = x_ub.load(tla.params.UnalignLoadParams())
#       y_ub.store(y_reg, tla.params.UnalignStoreParams())
```

---

## `tla.Tensor.load`

**源码：** [`catlass.tla.tensor._Tensor.load`](../../../../catlass/tla/tensor.py)

功能说明：

将本 UB tensor tile 载入 vector 或 mask SSA（`tile.load`）。
`NormalLoadParams(length=tla.arch.VLx2)` 从连续的 64 元素 `Int64` 或 `UInt64` UB tile 得到 `VectorSSA[dtype, 2]`。

函数原型：

```python
tla.Tensor.load(params: LoadParams | None = None, *, mask: MaskSSA | None = None) -> MaskSSA | VectorSSA | tuple[VectorSSA, VectorSSA] | tuple[MaskSSA | VectorSSA | tuple[VectorSSA, VectorSSA], _Tensor]
```

参数说明：

- `params`（`LoadParams | None`）：载入模式。可选，默认 `None`。
    - `NormalLoadParams(length=tla.arch.VLx2)` 或 `UnalignLoadParams(length=tla.arch.VLx2)` 返回 `VectorSSA[dtype, 2]`。
    - `None` / `NormalLoadParams` / `UnalignLoadParams` /
      `BlockLoadParams` → `VectorSSA`（`DIST_DINTLV_B8` / `DIST_DINTLV_B16` / `DIST_DINTLV_B32` 时为两个向量的二元组）。
    - `MaskLoadParams` → `MaskSSA`。
    - `NormalLoadParams`：
        - `length`（`_Sentinel | None`）：`tla.arch.VLx2` 选择 `VectorSSA[dtype, 2]`，要求
          `DIST_NORM` 搭配 `POST_MODE_NORMAL` 或 `POST_MODE_UPDATE`。默认 `None` 选择单 VL。
        - `load_dist`（`str`）：`tla.params.LoadDist` token。默认 `DIST_NORM`。

          | 取值 | 含义 |
          | --- | --- |
          | `DIST_NORM` | 默认连续载入 |
          | `DIST_BRC_B8` | 单个 b8 元素广播到全部 256 个 lane |
          | `DIST_BRC_B32` | 单个 b32 元素广播到全部 lane |
          | `DIST_DINTLV_B8` | 对 512 字节解交织，返回两个保持源元素类型的向量（b8 类型为 256 lane，`u16` 为 128 lane） |
          | `DIST_DINTLV_B16` | 对 512 字节解交织。`i16`、`u16`、`f16` 或 `bf16` 返回两个 128-lane 向量。`u32` 返回两个 64-lane 向量。 |
          | `DIST_DINTLV_B32` | 按 32 位字解交织，返回两个向量。支持 `f32`、`i32`、`u32`、`i64`、`u64` 和 `f64`。 |
          | `DIST_US_B8` / `DIST_US_B16` | 2 倍上采样 |
          | `DIST_DS_B8` / `DIST_DS_B16` | 读取 512 字节，每隔一个 b8/b16 元素保留一个，填充一个完整向量 |
          | `DIST_BRC_B16` | 单个 b16 元素广播 |
          | `DIST_UNPACK_B8` | 读取 128 个 b8 元素，每个元素后插入一个零字节，填充一个 256-lane 向量 |
          | `DIST_UNPACK_B16` | b16 零扩展到双倍宽度 |
          | `DIST_UNPACK_B32` | 读取 32 个 b32 元素，每个元素后插入一个全零 b32 元素，填充一个 64-lane 向量 |
          | `DIST_UNPACK4_B8` | 固定读取 64 字节到寄存器字节位置 0、4、…、252，其余寄存器字节置零 |
          | `DIST_E2B_B16` / `DIST_E2B_B32` | 元素到 DataBlock 广播 |
          | `DIST_BLK` | 一个 32 字节 DataBlock 广播到全部 8 个 |

        - `post_mode`（`str`）：`POST_MODE_NORMAL`（默认）或 `POST_MODE_UPDATE`。
        - `post_update_stride`（`Any`）是 `post_mode=POST_MODE_UPDATE` 时的元素步长。
          默认 `None` 表示按 `tile_extent`（`origin_shape`）推进。显式传入 `0` 时保持当前地址。
    - `UnalignLoadParams`：
        - `length`（`_Sentinel | None`）：`DIST_NORM` 下，`tla.arch.VLx2` 选择一对寄存器，
          默认 `None` 选择单 VL。
        - `load_dist`（`str`）默认为 `DIST_NORM`。
          `DIST_DINTLV_B8`、`DIST_DINTLV_B16` 和 `DIST_DINTLV_B32` 选择双路搬入，
          要求使用 `POST_MODE_UPDATE`。
        - `post_mode`（`str`）：`POST_MODE_NORMAL`（默认）或 `POST_MODE_UPDATE`。
        - `post_update_stride`（`Any`）默认为 `None`。使用 `POST_MODE_UPDATE` 时，
          `None` 表示按 `origin_shape` 推进。显式传入 `0` 时保持当前地址，结果包含零个有效 lane。
          有效步长以元素为单位，单路范围为 `[0, VL]`，双路范围为 `[0, 2 * VL]`。
          `VL` 是一个 256 字节寄存器可容纳的元素数。
    - `BlockLoadParams`：
        - `block_stride`（`int`）：块头间隔，单位为 32B DataBlock；`0` 时将首块
          复制到全部 8 槽。默认 `0`。
        - `post_mode`（`str`）：`POST_MODE_NORMAL`（默认）或 `POST_MODE_UPDATE`。
        - `repeat_stride`（`Any`）：编译期地址预偏移（32B 块单位）；
          `POST_MODE_UPDATE` 时为推进步长。默认 `0`。
    - `MaskLoadParams`：
        - `load_dist`（`str`）：`tla.params.MaskLoadDist` token。默认
          `DIST_NORM`。

          | 取值 | 含义 |
          | --- | --- |
          | `DIST_NORM` | bit-packed 掩码载入 |
          | `DIST_US` | bit 上采样 |
          | `DIST_DS` | bit 下采样 |

        - `post_mode`（`str`）：`POST_MODE_NORMAL` 或 `POST_MODE_UPDATE`。
        - `post_update_stride`（`Any`）：MaskReg UPDATE 的非负步长，单位为字节。
          默认值为 `0`，载入掩码后返回同一地址的 tile。
- `mask`（`MaskSSA | None`）：`BlockLoadParams` 在两种 post 模式下均可使用的 mask。
  32 字节 DataBlock 内只要有一个元素启用，就载入整块。只有块内全部元素被屏蔽时，
  对应的结果块才置零。每个启用块的全部 32 字节都须在 UB 内可读。默认 `None` 启用全部块。

约束说明：

- 对齐的 `NormalLoadParams` 可使用 `length=tla.arch.VLx2`，以 `DIST_NORM` 从连续的 64 元素 `Int64` 或 `UInt64` UB tile 载入。在 UPDATE 模式下，返回寄存器对和下一块 tile。
- 对连续 64 元素的 `Int64` 或 `UInt64` UB tile 使用 `UnalignLoadParams(length=tla.arch.VLx2)`，搬运模式为 `DIST_NORM`。`POST_MODE_NORMAL` 返回一个双 VL 向量。`POST_MODE_UPDATE` 的步长范围为 0 到 64 个元素，调用还返回下一块 tile。
- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.vec.func(mode="simd")` 内调用；源 tile 须位于 UB。
- 实际读取范围须位于可用 UB 地址空间内。
- 结果宽度（向量载入）：默认对齐 ``DIST_NORM``（及对应的非对齐单寄存器载入）跟随源 tile 的 ``origin_shape``。其他**向量载入**分布——包括 ``DIST_BLK``、``DIST_BRC_*``、``DIST_US_B*`` / ``DIST_DS_B*``、``DIST_UNPACK_*``、``DIST_E2B_*``、``DIST_DINTLV_*`` 以及 ``BlockLoadParams``——在源 tile ``origin_shape`` 更小时仍返回**满 VL** 寄存器；双向量 ``DIST_DINTLV_*`` 返回两个满宽向量。不适用于 ``MaskLoadParams``。普通 ``MaskLoadDist.DIST_NORM``（默认 ``MaskLoadParams()``）按 UB 元素类型的物理 VL lane 数定宽（``256 / sizeof(T)``），例如 ``UInt8`` → ``mask<256>``、``UInt16`` → ``mask<128>``，与更小的 tile ``origin_shape`` 无关；``MaskLoadDist.DIST_US`` / ``DIST_DS`` 的 mask 宽度在静态 tile-shape 乘积属于 ``{32,64,128,256}`` 时取该乘积，否则为 256（见下文 ``DIST_US`` / ``DIST_DS`` mask 约束）。
- Mask 载入 `DIST_NORM` 要求 UB 元素类型为 b8/b16/b32/b64 标量。
- 带位宽后缀的分布模式通常使用对应的元素存储位宽。对齐载入还支持 `u32` 搭配
  `DIST_BRC_B8/B16` 或 `DIST_DINTLV_B16`、`u8` 搭配 `DIST_UNPACK_B16`、
  `u16` 搭配 `DIST_DINTLV_B8`，以及 b64 搭配 `DIST_DINTLV_B32`。
  搬运按分布指定的位宽执行，坐标和结果向量沿用源元素类型。
  `DIST_BLK` 支持 b8/b16/b32。单向量 b64 载入可使用 `DIST_NORM` 或完整 32 lane 的
  `UnalignLoadParams` 载入。
- 对于单字节源元素，`DIST_DINTLV_B8` 支持 `i1`（Bool，按一个字节存储）、`i8`、`u8`、
  `f8E4M3FN`、`f8E5M2`、`hif8`、`f8e8m0`、`f4e2m1x2`、`f4e1m2x2` 和 `i4x2`。
  每个寄存器容纳 256 个单字节元素。一次载入读取 `2 * 256 = 512` 字节，返回两个保持源元素类型的
  完整向量，依次保存偶数、奇数位置的元素。例如输入 `[a0, a1, a2, a3, ...]`
  对应输出 `[a0, a2, ...]` 和 `[a1, a3, ...]`。实际读取地址须按 32 字节
  对齐，全部 512 字节均须有效，读取范围不取决于 tile shape。
  FP4 的每个打包元素占一个字节，包含两个 FP4 值。载入按打包字节解交织，保持字节内两个值的顺序。
  每个结果包含 256 个打包元素，即 512 个 FP4 值。载入保留 `f8e8m0` 的每个原始字节，包括
  `0xFF` NaN 编码。
- 使用 `u16` 时，`DIST_DINTLV_B8` 从按 32 字节对齐的地址读取 256 个
  `u16` 元素（共 512 字节），将低字节打包到第一个 128-lane `u16` 向量，将高字节
  打包到第二个向量。tile 坐标以 `u16` 元素为单位。
- `DIST_DINTLV_B16` 的实际读取地址须按 32 字节对齐。
- `DIST_UNPACK4_B8` 要求 1 字节元素，实际读取地址须按 32 字节对齐。
- 对于单字节源元素，`DIST_BRC_B8`、`DIST_DS_B8` 和 `DIST_UNPACK_B8` 支持 `i1`（Bool）、
  `i8`、`u8`、`f8E4M3FN`、`f8E5M2`、`hif8`、`f8e8m0`、`f4e2m1x2`、`f4e1m2x2` 和 `i4x2`。
  `DIST_DS_B16` 支持 `f16`、`bf16`、`i16` 和 `u16`。
  `DIST_UNPACK_B32` 支持 `f32`、`i32` 和 `u32`。这些模式保持源元素类型，返回完整的
  256 字节向量寄存器。
  `DIST_BRC_B8` 要求源地址按 1 字节对齐，其余四种模式要求按 32 字节对齐。
  `DIST_UNPACK_B8` / `DIST_UNPACK_B32` 读取 128 字节，下采样读取 512 字节。
  调用方须保证完整的源读取范围有效，此范围独立于 tile shape。
- `BlockLoadParams` 对齐 AscendC ``DATA_BLOCK_COPY``（b8/b16/b32；
  b8 含 i8/u8，Bool 按 b8）；`block_stride` 与 `repeat_stride` 须在
  [0, 65535] 范围内。
- `DIST_US` / `DIST_DS`：UB 元素类型可为任意 b8/b16/b32/b64 标量。
  元素类型仅用于 UB 寻址；掩码位布局与元素宽度无关。
  静态 tile shape 乘积属于 `{32,64,128,256}` 时作为 `!tla.mask<N>` 的 `N`；
  否则 `N=256`。
- 掩码载入字节偏移对齐（UB 字节地址 `base + offset×sizeof(T)`）：
  `DIST_NORM` → `VL/8`；`DIST_US` → `VL/16`；`DIST_DS` → `min(32, VL/4)`。
  VL=256 时为 32B / 16B / 32B。
- 单向量对齐 `POST_MODE_UPDATE` 支持 `DIST_NORM`、广播、上采样、下采样、展开和
  DataBlock 广播分布，返回 `(vector, next_tile)`。`DIST_NORM` 也支持打包的 `Int4x2`
  和 b64 类型。MaskReg UPDATE 返回 `(mask, next_tile)`。
  在 `tla.vec.func` 内须用 `tla.range` 赋回 `next_tile`（`while` 尚不支持嵌在
  `vec.func` 内）。窗口须已是原点窗（`coord=0`）；用 `tile_view`（或等价方式）
  切出所需 tile，UPDATE 不会自动折非零坐标。
  `NormalLoadParams` 和使用 `DIST_NORM` 的 `UnalignLoadParams` 在省略步长时均按
  `tile_extent`（`origin_shape`）推进。对齐加载的显式步长控制地址推进，加载宽度由搬运模式决定。
  非对齐加载的有效步长在 `[0, VL]` 内，同时决定有效 lane 数。
  对满足优化条件的 `tla.range` 循环，`tla-unalign-ureg` 将 Pre/Post 提到循环外。
  循环内包含动态 `if` 时，每轮仍执行两条指令。
- 对齐 `DIST_DINTLV_B8`、`DIST_DINTLV_B16`、`DIST_DINTLV_B32` UPDATE
  返回 `((even, odd), next_tile)`。每次从 `coord=0` 的一维连续 UB 窗口读取
  512 字节。起始地址和步长折算成的字节数均须按 32 字节对齐。
  编译器诊断静态可判定的不对齐，运行时地址和步长由调用方保证对齐。
  `post_update_stride` 以元素为单位，默认取 tile 的 `origin_shape`。
  UPDATE 下，B32 也接受单寄存器 i64、u64 和 f64 向量，按 32 位字解交织。
- 非对齐 UB 地址使用相同的 DINTLV 分布，参数为
  `UnalignLoadParams` 和 `POST_MODE_UPDATE`，返回 `((even, odd), next_tile)`。
  编译器生成两条共用一个 `ureg` 的非对齐搬入指令。
  步长默认取 `origin_shape`，有效范围为 `[0, 2 * VL]` 个元素。短步长搬运只保证
  源有效前缀对应的奇偶 lane。源 UB 须保留两个满宽寄存器所需的空间。
  编译器能证明满步长循环安全时会携带对齐状态，其余情况在访问处初始化状态。

调用示例：

```python
with tla.vec.func(mode="simd"):
    x_reg = x_ub.load()
    x_unalign = x_ub.load(tla.params.UnalignLoadParams())
    x_blk = x_ub.load(tla.params.NormalLoadParams(
        load_dist=tla.params.LoadDist.DIST_BLK))
    x_gather = x_ub.load(tla.params.BlockLoadParams(block_stride=4))
    preg = mask_ub.load(
        tla.params.MaskLoadParams(load_dist=tla.params.MaskLoadDist.DIST_DS)
    )
    y = tla.where(preg, x_reg, min_reg)
    # fp8_ub：64 个 Float8E4M3FN 元素，实际起始地址按 32 字节对齐。
    fp8_reg = fp8_ub.load(tla.params.NormalLoadParams(
        load_dist=tla.params.LoadDist.DIST_UNPACK4_B8))
    fp32_reg = fp8_reg.to(tla.Float32, tla.params.CastParams())
```

---

## `tla.Tensor.store`

**源码：** [`catlass.tla.tensor._Tensor.store`](../../../../catlass/tla/tensor.py)

功能说明：

将 vector 或 mask SSA 写回本 UB tensor tile（`tile.store`）。

函数原型：

```python
tla.Tensor.store(value: VectorSSA | MaskSSA | tuple[VectorSSA, VectorSSA], params: StoreParams | None = None, *, mask: MaskSSA | None = None) -> _Tensor | None
```

参数说明：

- `value`（`VectorSSA | MaskSSA | tuple[VectorSSA, VectorSSA]`）：必填。
  写入 `VectorSSA[dtype, 2]` 时，须使用同类型的连续 UB tile。对齐形式使用显式 64-lane `MaskSSA`。
  `DIST_INTLV_B8`、`DIST_INTLV_B16` 和 `DIST_INTLV_B32` 要求传入两个类型相同的满 VL 向量 `(even, odd)`。
- `params`（`StoreParams | None`）：写回模式。可选，默认 `None`。
    - `None` / `NormalStoreParams` / `UnalignStoreParams` /
      `BlockStoreParams` → vector 写回。
    - `MaskStoreParams` → 对齐掩码写回。
    - `UnalignMaskStoreParams` → 非对齐掩码位图写回。
    - `NormalStoreParams`：
        - `store_dist`（`str`）：`tla.params.StoreDist` token。默认 `DIST_NORM`。

          | 取值 | 含义 |
          | --- | --- |
          | `DIST_NORM` | 按元素类型选择位宽并连续写回 |
          | `DIST_NORM_B8` | 显式 8bit 硬件写回位宽 |
          | `DIST_NORM_B16` | 显式 16bit 硬件写回位宽 |
          | `DIST_NORM_B32` | 显式 32bit 硬件写回位宽 |
          | `DIST_PACK_B16` | AscendC 同类型 PK_B16（b16→b16，或先验 cast 后的 b8→b8） |
          | `DIST_PACK_B32` | AscendC 同类型 PK_B32（b32→b32，或先验 cast 后的 b16→b16） |
          | `DIST_PACK_B64` | 写入 i64、u64 或 f64 lane 的低 32 位 |
          | `DIST_PACK4_B32` | 按 mask，将寄存器字节位置 0、4、…、252 写到 UB 字节位置 0、1、…、63 |
          | `DIST_INTLV_B8` | 按字节交织两个向量 |
          | `DIST_INTLV_B16` | 按 16 位字交织两个向量 |
          | `DIST_INTLV_B32` | 按 32 位字交织两个向量，包括 i64/u64/f64 向量 |
          | `DIST_FIRST_ELEMENT_B8` | 仅写 lane 0（1 字节） |
          | `DIST_FIRST_ELEMENT_B16` | 仅写 lane 0（2 字节） |
          | `DIST_FIRST_ELEMENT_B32` | 仅写 lane 0（4 字节） |

        - `post_mode`（`str`）：`POST_MODE_NORMAL`（默认）或 `POST_MODE_UPDATE`。
        - `post_update_stride`（`Any`）是 `post_mode=POST_MODE_UPDATE` 时的元素步长。
          默认 `None` 表示按 `tile_extent`（`origin_shape`）推进。显式传入 `0` 时保持当前地址。
    - `UnalignStoreParams`：
        - `store_dist`（`str`）默认为 `DIST_NORM`，选择单寄存器搬出。
          `DIST_INTLV_B8`、`DIST_INTLV_B16` 和 `DIST_INTLV_B32` 选择双路搬出，
          要求使用 `POST_MODE_UPDATE`。
        - `post_mode`（`str`）：`POST_MODE_NORMAL`（默认）、`POST_MODE_UPDATE` 或
          `POST_MODE_UPDATE_NBYTES`。
        - `post_update_stride`（`Any`）默认为 `None`。使用 `POST_MODE_UPDATE` 时，
          省略该参数则使用 `origin_shape`。显式传入 `0` 时写入零个元素，地址保持在当前位置。
          有效步长以元素为单位，单路范围为 `[0, VL]`，双路范围为 `[0, 2 * VL]`。
          `VL` 是一个 256 字节寄存器可容纳的元素数。
          使用 `POST_MODE_UPDATE_NBYTES` 时，省略该参数或传入 `0`。
    - `BlockStoreParams`：
        - `block_stride`（`int`）：块头间隔，单位 32B DataBlock。默认 `0`。
        - `post_mode`（`str`）：`POST_MODE_NORMAL`（默认）或 `POST_MODE_UPDATE`。
        - `repeat_stride`（`Any`）：仅在 `POST_MODE_UPDATE` 时用作推进步长
          （32B 块单位）。默认 `0`。
    - `MaskStoreParams`：
        - `store_dist`（`str`）：默认 `tla.params.MaskStoreDist.DIST_NORM`，写回掩码寄存器。
          `tla.params.MaskStoreDist.DIST_PACK` 保留偶数位置的位，写入 16 字节。
        - `post_mode`（`str`）：`POST_MODE_NORMAL` 或 `POST_MODE_UPDATE`。
        - `post_update_stride`（`Any`）：MaskReg UPDATE 的非负步长，单位为字节。
          默认值为 `0`，写回掩码后返回同一地址的 tile。
    - `dst.store(mask, tla.params.UnalignMaskStoreParams())` 将 `mask` 中每个 lane 的值用一位表示，
      打包写入 `dst` 指向的一维连续 UB 窗口（`coord=0`）。
      b16 写入 16 字节，要求 `dst` 起始地址按 16 字节对齐。
      b32 写入 8 字节，要求 `dst` 起始地址按 8 字节对齐。
      返回的 tile 从原 `dst` 的起始地址向后推进写入的字节数，可直接用于下一次写回。
      其指针类型沿用 `dst`，包括对齐声明。调用方须保证实际地址满足使用该 tile 的各项操作的对齐要求。
- `mask`（`MaskSSA | None`）：vector 写回的可选 mask；`UnalignStoreParams`、`MaskStoreParams`、`UnalignMaskStoreParams`，以及 `StoreDist.DIST_FIRST_ELEMENT_B8` / `DIST_FIRST_ELEMENT_B16` / `DIST_FIRST_ELEMENT_B32` 与 `DIST_INTLV_B8` / `DIST_INTLV_B16` / `DIST_INTLV_B32` 均不接受此参数。默认 `None`。mask 按**源**向量 lane 计数，并按目标**元素**计量：`DIST_PACK4_B32` 每个目标元素对应 **4** 个源 lane（1/2/4 字节元素类型）；同类型 `DIST_PACK_B16` / `DIST_PACK_B32` / `DIST_PACK_B64` 每个目标元素对应 **2** 个源 lane（因此显式 VL32 mask 写入 16 个打包元素，而非 32 个）。省略 mask 时按 `目标有效 lane ×` 该因子推导（再按寄存器容量截断）；显式 mask 不再裁到目标长度。被 mask 屏蔽的目标元素保持原值。

约束说明：

- 双 VL `Int64` 或 `UInt64` 源可用 `UnalignStoreParams` 的 `DIST_NORM` 模式写入同类型的连续 UB tile。`POST_MODE_NORMAL` 按目标 tile 的有效长度写回前缀，长度范围为 `[1, 64]` 个元素。`POST_MODE_UPDATE` 的步长范围为 `[0, 64]` 个元素，调用返回下一个 tile。显式传入 `0` 时写回零个元素，地址保持不变。
- 对齐双 VL 写回需要 64-lane 掩码和连续的 64 元素目标 tile，目标与源的 64 位整数类型须一致。`DIST_NORM` 搭配 `POST_MODE_UPDATE` 时，前 32 个 lane 从目标地址开始写入，后 32 个 lane 从元素偏移 `min(stride, 32)` 开始写入。两组启用的 lane 写入同一位置时，第二组可以覆盖第一组的结果。返回的 tile 按完整的有效步长推进。`DIST_PACK_B64` 搭配 `POST_MODE_NORMAL` 时，将第 0–31 和 32–63 个 lane 中有效元素的低 32 位分两组写入，起始字节偏移分别为 0 和 256。
- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.vec.func(mode="simd")` 内调用；目标 tile 须位于 UB。

- 显式 `DIST_NORM_B8` / `DIST_NORM_B16` / `DIST_NORM_B32` 要求源向量与 UB tile 的元素类型一致。对于 8、16、32 位元素，写回位宽可等于或小于元素位宽。指令按所选写回位宽读取原始 mask 位，也适用于显式传入的 `mask=`。例如 B16 读取第 0、2、4 等位。使用较窄分布时，按元素位宽生成的默认 mask 只原位写回各有效元素的低位。对 `UInt32`，默认 mask 使用第 0、4、8 等位，因此 B16 写回每个有效 `UInt32` 元素的低 16 位。仅置位元素位宽有效位的显式 mask 效果相同。从 UB 读出的 mask 若设置了其他位，也可能启用元素内的其他写回位置。对于 64 位元素，`DIST_NORM_B32` 写回每个有效元素的两个 32 位字。
- `DIST_PACK4_B32` 在两种 post 模式下均要求源和目标的元素类型相同，支持 1、2 或 4 字节元素。将较宽寄存器的原始字节写回 UB 时，可先用 `bitcast` 将寄存器重解释为与目标相同的字节类型，例如 `UInt8`。该模式向按 32 字节对齐的地址最多写入 64 字节。从 `f32` 转换为 `f8E4M3FN`、`f8E5M2` 或 `hif8` 时，使用 `RegSlot.ZERO` 将结果放入寄存器字节位置 0、4、…、252，再写回。
- `DIST_PACK_B16`、`DIST_PACK_B32` 和 `DIST_PACK_B64` 要求源和目标元素类型匹配。B16 支持 1 字节或 2 字节元素，B32 支持 2 字节或 4 字节元素，B64 支持 8 字节元素。每个目标元素可容纳两个有效源 lane。
- `DIST_INTLV_B8` / `DIST_INTLV_B16` / `DIST_INTLV_B32` 要求 `value` 为同类型满 VL 双向量二元组，且与目标元素类型匹配。在 NORMAL 模式下，`DIST_INTLV_B8` 也接受 `u16`，`DIST_INTLV_B16` 也接受 `u32`。这些模式拒绝 `mask`。
- `DIST_FIRST_ELEMENT_B8` / `DIST_FIRST_ELEMENT_B16` / `DIST_FIRST_ELEMENT_B32`
  要求被写值与目标 tile 的元素宽度匹配后缀（b8 → 1 字节，b16 → 2 字节，b32 → 4 字节）；传入 `mask` 会报错。
- `UnalignStoreParams` 在 NORMAL 模式下按目标的 `origin_shape` 写回有效元素。调用方须保证有效长度在 `[0, VL]` 个元素内，且目标空间可容纳本次写入。在 UPDATE 模式下，有效步长同时决定写回元素数和地址推进量。

```python
with tla.vec.func(mode="simd"):
    y_ub.store(y_reg)
    y_ub.store(y_reg, tla.params.UnalignStoreParams())
    y_ub.store(y_reg, tla.params.NormalStoreParams(
        store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B16))
```

下方示例中，`fp32_ub` 包含 64 个 `Float32` 元素。
`fp8_ub` 包含 64 个 `Float8E4M3FN` 元素，起始地址按 32 字节对齐。
`USE_API` 使转换采用 `SatMode.SAT`。

```python
with tla.vector():
    tla.arch.set_ctrl(
        tla.params.CTRLValue(
            saturation_strategy=tla.params.OverrideStrategy.USE_API
        )
    )
    with tla.vec.func(mode="simd"):
        fp8_reg = fp32_ub.load().to(
            tla.Float8E4M3FN,
            tla.params.CastParams(
                round_mode=tla.params.RoundMode.CAST_RINT,
                sat_mode=tla.params.SatMode.SAT,
                reg_slot=tla.params.RegSlot.ZERO,
            ),
        )
        fp8_ub.store(
            fp8_reg,
            tla.params.NormalStoreParams(
                store_dist=tla.params.StoreDist.DIST_PACK4_B32
            ),
        )
```

- 单向量对齐 `POST_MODE_UPDATE` 支持 NORM、PACK 和 FIRST_ELEMENT 分布，类型约束见上文。
  返回下一个窗口。在
  `tla.vec.func` 内须用 `tla.range` 赋回。与 UPDATE `load` 相同：调用前须为
  原点窗（`coord=0`）。`NormalStoreParams` 在省略步长时按 `tile_extent`（`origin_shape`）推进。
  使用 `DIST_NORM` 时，显式步长控制地址推进，掩码控制写回范围。
  `UnalignStoreParams` 使用 `DIST_NORM` 时，省略步长则使用 `tile_extent`。
  有效步长须在 `[0, VL]`。编译器可将 Pre/Post 提到循环外。
- 对齐 `DIST_INTLV_B8`、`DIST_INTLV_B16`、`DIST_INTLV_B32` UPDATE
  写回 512 字节并返回下一个窗口。编译器发出对齐交织搬出指令后推进地址。
  UB 窗口和步长要求与双路 UPDATE load 一致。
  UPDATE 下，B32 也接受单寄存器 i64、u64 和 f64 向量，按 32 位字交织。
- 非对齐 UB 地址使用相同的 INTLV 分布，参数为
  `UnalignStoreParams` 和 `POST_MODE_UPDATE`。编译器生成两条共用一个 `ureg`
  的非对齐搬出指令。有效步长在 `[0, 2 * VL]` 个元素
  范围内，同时确定写入长度和地址推进量。Store 写回交织结果的前缀。
  编译器沿用非对齐 UPDATE 的循环对齐状态复用规则。

对于 b16 元素，双操作数 UPDATE load 和 store 可以在循环中推进源窗口和目标窗口。

```python
from catlass.params import LoadDist, NormalLoadParams, NormalStoreParams, PostMode, StoreDist

load = NormalLoadParams(
    load_dist=LoadDist.DIST_DINTLV_B16, post_mode=PostMode.POST_MODE_UPDATE
)
store = NormalStoreParams(
    store_dist=StoreDist.DIST_INTLV_B16, post_mode=PostMode.POST_MODE_UPDATE
)
with tla.vec.func(mode="simd"):
    for _ in tla.range(trips):
        pair, src = src.load(load)
        dst = dst.store(pair, store)
```

**`POST_MODE_UPDATE_NBYTES` 模式**

该模式按 `squeeze` 记录的字节数追加数据。
每次追加时，调用者先在同一 SIMD 区域调用 `squeeze(..., record_nbytes=True)`，
由硬件计算并记录字节数。在计数被覆盖前，使用
`UnalignStoreParams(post_mode=POST_MODE_UPDATE_NBYTES)` 调用 `store`。
`store` 从源向量开头取记录的字节数，写入地址为传入窗口的基址加当前写入偏移。
写入后推进偏移，并返回传入的窗口。

**使用限制**

- 目标须为 `coord=0` 的一维连续 UB 窗口，元素类型须与源向量一致。支持
  `Float16`、`Float32`、`Int8`、`UInt8`、`Int16`、`UInt16`、`Int32` 和 `UInt32`。
  省略 `post_update_stride` 或传入编译期常量 `0`。省略 `store` 的 `mask`。
- 同一 SIMD 区域内的追加共享写入偏移和待写尾部。尾部写回使用最后一次以
  `POST_MODE_UPDATE_NBYTES` 模式执行 `store` 时的目标窗口基址。
- 为追加和尾部写回预留足够空间。从首次追加到退出 SIMD 区域并完成同步，其他读写须避开压缩输出范围。
- 从初始化到尾部写回，外部调用须保留写入偏移和待写尾部。`squeeze` 记录的字节数须保留到对应的
  `store` 使用时。

**`POST_MODE_UPDATE_NBYTES` 模式使用示例**

下面的循环把 `src_ub[0:3]` 中的 `[7, 9, 12]` 和 `src_ub[128:130]` 中的 `[20, 24]`
依次追加到 `dst_ub`。示例中 `dst_ub` 的起始地址按 32 字节对齐。

1. **初始化**。进入 SIMD 区域时，编译器安排硬件把写入偏移置为 0，并清空暂存尾部数据的空间。
2. **压缩并追加**。第一轮，`squeeze(..., record_nbytes=True)` 压紧 3 个 Int16 元素，
   硬件记录 6 字节。调用 `store` 后，硬件暂存这 6 字节，并将写入偏移推进到 6 字节。
   第二轮，硬件为保留的 2 个元素记录 4 字节，`store` 把这 4 字节接在前 6 字节后面。
   两轮合计 10 字节，凑不满一个 32 字节块，因此都留在硬件中，成为待写回的尾部。
   接口用法见 [`tla.squeeze` 说明](simd/compress.md#tlasqueeze)。
3. **写回尾部**。循环结束后，编译器安排硬件把暂存的 10 字节写入 `dst_ub[0:5]`。
   退出 SIMD 区域并完成同步后，`dst_ub` 的前 5 个元素为 `[7, 9, 12, 20, 24]`。

调用示例：

```python
# src_ub 和 dst_ub 是两块独立的一维连续 Int16 UB 窗口，coord 均为 0。
# src_ub 有 256 个元素，dst_ub 有 128 个元素。
with tla.vec.func(mode="simd"):
    # 每次追加都使用硬件记录的字节数。
    update = tla.params.UnalignStoreParams(
        post_mode=tla.params.PostMode.POST_MODE_UPDATE_NBYTES,
    )
    block = tla.make_shape(128)
    for i in tla.range(2):
        # 第一轮选取源下标 0～127，第二轮选取 128～255。
        src_tile = tla.tile_view(src_ub, block, tla.make_coord(i))
        # 第一轮保留当前窗口的前 3 个元素，第二轮保留前 2 个元素。
        keep, _ = tla.update_mask(3 - i, dtype=tla.Int16)
        # 压紧保留的元素。Int16 每个元素占 2 字节，硬件依次记录 6 字节和 4 字节。
        packed = tla.squeeze(src_tile.load(), keep, record_nbytes=True)
        # 每轮都传入 dst_ub，由硬件推进写入偏移。
        dst_ub.store(packed, update)
```

---

## `tla.Tensor.fill`

**源码：** [`catlass.tla.tensor._Tensor.fill`](../../../../catlass/tla/tensor.py)

功能说明：

用数值常量填充当前 L1 tile。

函数原型：

```python
tla.Tensor.fill(value: int | float) -> None
```

参数说明：

- `value`（`int | float`）：trace 期标量，按目标类型编码。整数目标要求取值范围内的
  `int`；f16/bf16/f32 目标接受 `int` 或 `float`，有限值转换时溢出会报错。
  FP4/FP8 要求目标格式能精确表示的有限值；超出有限值范围或无法精确表示时编译报错，不进行舍入。
  E8M0 要求能精确表示的正二次幂，范围为 ``[2**-127, 2**127]``；
  零、负数和非二次幂会报错。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用，并嵌套在 `tla.cube()` 内。
- 目的地须为 L1 tensor。操作数类型使用 ``zN`` 或 ``nZ``；
  E8M0 scale 使用 ``zZMxScale`` 或 ``nNMxScale``。
- 填充范围为 ``[coord, coord + origin_shape)``。操作数 C0 轴两端按 32 字节单元
  向上对齐。MX scale 的 M/N 轴按 16 对齐，scale-group 轴按 2 对齐；
  每个 ``16*2`` 分形占用 32 字节。起点处不完整的单元保持不动；
  最后一个单元可能包含逻辑范围外的物理 Padding，分配容量必须覆盖该 Padding。
  空区域不执行写入。
- 支持的元素类型：``i16/u16/f16/bf16/i32/u32/f32``、打包的 fp4/fp8 操作数
  （``f4e2m1``/``f4e1m2``/``f8e4m3fn``/``f8e5m2``）以及 ``f8e8m0``。
  不支持 8 位整数目的地。

调用示例：

```python
# 对 L1 A tile 的 K 轴 Padding 尾段填零：先取 tile，再填充。
pad = tla.get_tile(t_l1a, tla.make_coord(0, k_valid),
                   tla.make_shape(m, k_l0 - k_valid))
pad.fill(0)
# 数值 1 的存储编码由目标 dtype 决定。
t_l1a.fill(1.0)
t_l1sa.fill(1.0)  # E8M0 scale 的数值 1，编码为 0x7f。
```

## `tla.Tensor.__getitem__`

**源码：** [`catlass.tla.tensor._Tensor.__getitem__`](../../../../catlass/tla/tensor.py)

功能说明：

按坐标加载单个 tensor 元素为标量（`tensor[i]` / `tensor[i, j]`）。

函数原型：

```python
tla.Tensor.__getitem__(crd: Any) -> Any
```

参数说明：

- `crd`（`int | Int32 | tuple`）：元素坐标；每个逻辑维一个下标。必填。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- tensor 须位于 `gm`、`ub` 或 `rmem`；`ub` tensor 须在 `tla.vector()` 内访问。
- 布局须为 `RowMajor`、`ColumnMajor` 或 `VectorLayout`。
- 逻辑秩须为 1 或 2，且下标个数与秩一致。
- 除 `Bool` 外不支持亚字节元素类型。
- 拒绝 `None` / `_` 坐标；取 `gm` 或 `ub` 子 tensor 请用 `tile_view`。当前 `rmem` 张量不支持 `tile_view`。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=256):
    tid, _, _ = tla.arch.thread_idx()
    value = gm_in[tid]
```

---

## `tla.Tensor.__setitem__`

**源码：** [`catlass.tla.tensor._Tensor.__setitem__`](../../../../catlass/tla/tensor.py)

功能说明：

将标量写入单个 tensor 元素（`tensor[i] = value`）。

函数原型：

```python
tla.Tensor.__setitem__(crd: Any, data: Any) -> None
```

参数说明：

- `crd`（`int | Int32 | Int64 | tuple`）：元素坐标；每个逻辑维一个下标。必填。
- `data`（`Numeric | int | float | mlir.ir.Value`）：写入值；Python 字面量
  会转到 tensor 元素类型。必填。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- tensor 须位于 `gm`、`ub` 或 `rmem`；`ub` tensor 须在 `tla.vector()` 内访问。
- 布局须为 `RowMajor`、`ColumnMajor` 或 `VectorLayout`。
- 逻辑秩须为 1 或 2，且下标个数与秩一致。
- 对于 GM 标量写回，调用方须保证有符号下标运算的结果在其整数类型的可表示范围内。溢出时的行为未规定。需要更大范围时，在运算前将操作数转换为 `tla.Int64`。
- 除 `Bool` 外不支持亚字节元素类型。
- `Numeric` 类型须与 tensor 元素类型完全一致，无隐式提升；先用 `.to(...)` 转换。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=256):
    tid, _, _ = tla.arch.thread_idx()
    gm_out[tid] = gm_a[tid] + gm_b[tid]
```
