# Block Dispatch Policies说明

`DispatchPolicy` 是 `BlockMmad` 的模板参数，定义见 [dispatch_policy.hpp](../../../../include/catlass/gemm/dispatch_policy.hpp)。下表列出各策略在 Kernel 层的调用参数个数和调用示例。

| DispatchPolicy | 参数个数 | Kernel 调用示例 |
| --- | --- | --- |
| [`MmadAtlasA2Pingpong`](#mmadatlasa2pingpong) | 7 | [`BasicMatmul`](../../../../include/catlass/gemm/kernel/basic_matmul.hpp) |
| [`MmadAtlasA2Preload`](#mmadatlasa2preload) | 12 | [`OptimizedMatmul`](../../../../include/catlass/gemm/kernel/optimized_matmul.hpp) |
| [`MmadAtlasA2PreloadAsync`](#mmadatlasa2preloadasync) | 7 或 8 | [`GroupedMatmulSliceM`](../../../../include/catlass/gemm/kernel/grouped_matmul_slice_m.hpp) |
| [`MmadAtlasA2PreloadAsyncWithCallback`](#mmadatlasa2preloadasyncwithcallback) | 9 | [`QuantMatmulMultiStageWorkspace`](../../../../include/catlass/gemm/kernel/quant_matmul_multistage_workspace.hpp) |
| [`MmadAtlasA2Small`](#mmadatlasa2small) | 7 | [`SmallMatmul`](../../../../include/catlass/gemm/kernel/small_matmul.hpp) |
| [`MmadAtlasA2Streamk`](#mmadatlasa2streamk) | 15 | [`StreamkMatmul`](../../../../include/catlass/gemm/kernel/streamk_matmul.hpp) |

`gmA`、`gmB`、`gmC`（部分接口命名为 `gmBlockA`、`gmBlockB`、`gmBlockC`）分别指向当前块的 A、B 输入分块和 C 输出分块在 GM 中的起始地址。Kernel 根据块坐标和矩阵布局计算各分块的偏移量。`layoutA`、`layoutB`、`layoutC` 分别描述矩阵 A、B、C 的布局，`actualShape` 给出当前块在 M、N、K 三个维度上的实际大小。

## MmadAtlasA2Pingpong

功能：在A2架构上，在L1和L0A/B设置Pingpong Buffer的缓冲区机制。

参数说明：

- `STAGES`：多Buffer场景的Buffer片数。
- `ENABLE_UNIT_FLAG`：用于表示是否启用unitflag优化，启用Mmad运算与L0C结果拷贝到全局内存的细粒度并行。

示例代码：

```cpp
struct MmadAtlasA2Pingpong {
    static constexpr uint32_t STAGES = 2;
    static constexpr bool ENABLE_UNIT_FLAG = true;
};
```

当前使用该DispatchPolicy的examples有`00_basic_matmul`、`01_batched_matmul`、`03_matmul_add`、`04_padding_matmul`、`09_split_matmul`。

### Kernel 调用接口

接口定义见 [block_mmad_pingpong.hpp](../../../../include/catlass/gemm/block/block_mmad_pingpong.hpp)。

```c++
void operator()(
    AscendC::GlobalTensor<ElementA> const& gmA, LayoutA const& layoutA, AscendC::GlobalTensor<ElementB> const& gmB,
    LayoutB const& layoutB, AscendC::GlobalTensor<ElementC> const& gmC, LayoutC const& layoutC,
    GemmCoord const& actualShape);
```

`gmA`、`gmB` 和 `gmC` 分别指向 A、B 输入分块和 C 输出分块在 GM 中的起始地址。`layoutA`、`layoutB` 和 `layoutC` 分别描述矩阵 A、B 和 C 的布局。`actualShape` 给出当前块在 M、N、K 三个维度上的实际大小。

## MmadAtlasA2Preload

功能：在A2架构上采用L1和L0A/B Buffer的Pingpong机制，同时支持shufflek策略与block间的预加载。

参数说明：

- `STAGES`：多Buffer场景的Buffer片数。
- `ENABLE_UNIT_FLAG`：用于表示是否启用unitflag优化，启用Mmad运算与L0C结果拷贝到全局内存的细粒度并行。
- `ENABLE_SHUFFLE_K`：用于表示是否启用shufflek策略。

示例代码：

```cpp
struct MmadAtlasA2Preload {
    static constexpr uint32_t STAGES = 2;
    static constexpr bool ENABLE_UNIT_FLAG = true;
    static constexpr bool ENABLE_SHUFFLE_K = true;
};
```

当前使用该DispatchPolicy的examples有`06_optimized_matmul`。

### Kernel 调用接口

接口定义见 [block_mmad_preload.hpp](../../../../include/catlass/gemm/block/block_mmad_preload.hpp)。

```c++
void operator()(
    AscendC::GlobalTensor<ElementA> const& gmBlockA, LayoutA const& layoutA,
    AscendC::GlobalTensor<ElementB> const& gmBlockB, LayoutB const& layoutB,
    AscendC::GlobalTensor<ElementC> const& gmBlockC, LayoutC const& layoutC,
    AscendC::GlobalTensor<ElementA> const& gmNextBlockA, AscendC::GlobalTensor<ElementB> const& gmNextBlockB,
    GemmCoord const& actualShape, GemmCoord const& actualShapeNext, bool isFirstBlock, bool hasNextBlock);
```

`isFirstBlock` 表示当前块是否为当前核处理的第一块，`hasNextBlock` 表示当前核是否还有下一块需要处理。若有，`BlockMmad` 使用 `gmNextBlockA`、`gmNextBlockB` 和 `actualShapeNext` 预载下一块的数据。前两个参数分别指向下一块所需的 A、B 分块在 GM 中的起始地址，`actualShapeNext` 给出下一块的实际形状。

在 `OptimizedMatmul` 中，当前核处理完当前块后，循环索引增加 `AscendC::GetBlockNum()`。当 `loopIdx + AscendC::GetBlockNum()` 小于 `coreLoops` 时，Kernel 将 `hasNextBlock` 设为 `true`，并计算下一块的地址和形状。

## MmadAtlasA2PreloadAsync

功能：在A2架构上采用L1 Buffer和L0A/L0B/L0C Buffer上的nBuffer，同时支持shufflek策略、block间的预加载以及group间的预加载。

参数说明：

- `PRELOAD_STAGES`：用于表示经过PRELOAD_STAGES次GM到L1的数据读取后，启动L1到L0的数据搬运和Mmad计算，取值要求小于L1_STAGES。
- `L1_STAGES`：用于表示L1开缓冲片数量，需要满足L1TileShape的(M\*K\*矩阵A元素数据类型字节数+K\*N\*矩阵B元素数据类型字节数)<=L1大小。
- `L0A_STAGES`：用于表示L0A开的Buffer数量，需要满足L0TileShape的M\*K\*矩阵A元素数据类型字节数<=L0A大小。
- `L0B_STAGES`：用于表示L0B开的Buffer数量，需要满足L0TileShape的K\*N\*矩阵B元素数据类型字节数<=L0B大小。
- `L0C_STAGES`：用于表示L0C开的Buffer数量，需要满足L0TileShape的M\*N\*Mmad计算数据类型字节数<=L0C大小。
- `ENABLE_UNIT_FLAG`：用于表示是否启用unitflag优化，启用Mmad运算与L0C结果拷贝到全局内存的细粒度并行。
- `ENABLE_SHUFFLE_K`：用于表示是否启用shufflek策略。

示例代码：

```cpp
struct MmadAtlasA2PreloadAsync {
    static constexpr uint32_t PRELOAD_STAGES = 1;
    static constexpr uint32_t L1_STAGES = 2;
    static constexpr uint32_t L0A_STAGES = 2;
    static constexpr uint32_t L0B_STAGES = 2;
    static constexpr uint32_t L0C_STAGES = 1;
    static constexpr bool ENABLE_UNIT_FLAG = false;
    static constexpr bool ENABLE_SHUFFLE_K = true;
};
```

当前使用该DispatchPolicy的examples有`02_grouped_matmul_slice_m`、`05_grouped_matmul_slice_k`、`11_grouped_matmul_slice_k_per_token_dequant`。

### Kernel 调用接口

接口定义见 [block_mmad_preload_async.hpp](../../../../include/catlass/gemm/block/block_mmad_preload_async.hpp)。

```c++
void operator()(
    AscendC::GlobalTensor<ElementA> const& gmBlockA, LayoutA const& layoutA,
    AscendC::GlobalTensor<ElementB> const& gmBlockB, LayoutB const& layoutB,
    AscendC::GlobalTensor<ElementC> const& gmBlockC, LayoutC const& layoutC, GemmCoord const& actualShape,
    Callback&& callback = Callback{});
```

`callback` 是可选回调。若传入回调，`BlockMmad` 在发出当前块的 Fixpipe 写回指令后调用它。`GroupedMatmulSliceM` 使用默认回调。

调度循环结束后，Kernel 调用 `blockMmad.SynchronizeBlock()` 进行收尾计算，对已预加载的剩余 Tile 执行 L1 到 L0 搬运和 MMAD，并在对应 Block 的最后一个 K Tile 处理完后发出结果写回指令。

```c++
// 在所有分组的调度循环结束后执行。
if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
    blockMmad.SynchronizeBlock();
}
```

## MmadAtlasA2PreloadAsyncWithCallback

功能：在A2架构上采用L1 Buffer和L0A/L0B/L0C Buffer上的nBuffer，同时支持shufflek策略、block间的预加载以及group间的预加载。同时支持用户将AIC和AIV之间的同步命令以callback的形式传入Block层，由Block层决定调用的时机。

参数说明：

- `PRELOAD_STAGES`：用于表示经过PRELOAD_STAGES次GM到L1的数据读取后，启动L1到L0的数据搬运和Mmad计算，取值要求小于L1_STAGES。
- `L1_STAGES`：用于表示L1开的Buffer数量，需要满足L1TileShape的(M\*K\*矩阵A元素数据类型字节数+K\*N\*矩阵B元素数据类型字节数)<=L1大小。
- `L0A_STAGES`：用于表示L0A开的Buffer数量，需要满足L0TileShape的M\*K\*矩阵A元素数据类型字节数<=L0A大小。
- `L0B_STAGES`：用于表示L0B开的Buffer数量，需要满足L0TileShape的K\*N\*矩阵B元素数据类型字节数<=L0B大小。
- `L0C_STAGES`：用于表示L0C开的Buffer数量，需要满足L0TileShape的M\*N\*Mmad计算数据类型字节数<=L0C大小。
- `ENABLE_UNIT_FLAG`：用于表示是否启用unitflag优化，启用Mmad运算与L0C结果拷贝到全局内存的细粒度并行。
- `ENABLE_SHUFFLE_K`：用于表示是否启用shufflek策略。

示例代码：

```cpp
struct MmadAtlasA2PreloadAsyncWithCallback {
    static constexpr uint32_t PRELOAD_STAGES = 1;
    static constexpr uint32_t L1_STAGES = 2;
    static constexpr uint32_t L0A_STAGES = 2;
    static constexpr uint32_t L0B_STAGES = 2;
    static constexpr uint32_t L0C_STAGES = 1;
    static constexpr bool ENABLE_UNIT_FLAG = false;
    static constexpr bool ENABLE_SHUFFLE_K = true;
};
```

当前使用该DispatchPolicy的examples有`10_grouped_matmul_slice_m_per_token_dequant`、`12_quant_matmul`。

### Kernel 调用接口

接口定义见 [block_mmad_preload_async_with_callback.hpp](../../../../include/catlass/gemm/block/block_mmad_preload_async_with_callback.hpp)。

```c++
void operator()(
    AscendC::GlobalTensor<ElementA> const& gmBlockA, LayoutA const& layoutA,
    AscendC::GlobalTensor<ElementB> const& gmBlockB, LayoutB const& layoutB,
    AscendC::GlobalTensor<ElementC> const& gmBlockC, LayoutC const& layoutC, GemmCoord const& actualShape,
    Callback const& callbackBeforeFixpipe, Callback const& callbackAfterFixpipe);
```

`BlockMmad` 在发出 Fixpipe 写回指令前调用 `callbackBeforeFixpipe`，发出后调用 `callbackAfterFixpipe`。在 `QuantMatmulMultiStageWorkspace` 中，复用工作空间缓冲区前，AIC 通过第一个回调等待 AIV 释放该缓冲区。第二个回调设置完成标志，通知 AIV 处理结果。

块调度循环结束后，Kernel 调用 `blockMmad.SynchronizeBlock()` 进行收尾计算。收尾过程处理已预加载的剩余 Tile，并在发出相应 Block 的结果写回指令前后执行回调。

```c++
// 在块调度循环结束后执行。
if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
    blockMmad.SynchronizeBlock();
}
```

## MmadAtlasA2Small

功能：面向小形状矩阵乘，减少单波调度时的标量计算开销。

参数说明：

- `STAGES`：L1 中 A、B 以及 L0A、L0B 各自的缓冲区片数，由第一个模板参数指定。
- `ENABLE_UNIT_FLAG`：控制是否启用 Unit Flag，以细粒度同步 MMAD 计算和 Fixpipe 写回。
- `ENABLE_SHUFFLE_K`：策略保留的 ShuffleK 开关。当前 Small 实现未使用该开关。

示例代码：

```cpp
struct MmadAtlasA2Small {
    static constexpr uint32_t STAGES = 2;
    static constexpr bool ENABLE_UNIT_FLAG = true;
    static constexpr bool ENABLE_SHUFFLE_K = false;
};
```

当前使用该DispatchPolicy的examples有`31_small_matmul`。

### Kernel 调用接口

接口定义见 [block_mmad_small.hpp](../../../../include/catlass/gemm/block/block_mmad_small.hpp)。

```c++
void operator()(
    AscendC::GlobalTensor<ElementA> const& gmA, LayoutA const& layoutA, AscendC::GlobalTensor<ElementB> const& gmB,
    LayoutB const& layoutB, AscendC::GlobalTensor<ElementC> const& gmC, LayoutC const& layoutC,
    GemmCoord const& actualShape);
```

`gmA`、`gmB` 和 `gmC` 分别指向 A、B 输入分块和 C 输出分块在 GM 中的起始地址。`layoutA`、`layoutB` 和 `layoutC` 分别描述矩阵 A、B 和 C 的布局。`actualShape` 给出当前块在 M、N、K 三个维度上的实际大小。

## MmadAtlasA2Streamk

功能：支持将沿 K 维拆分的工作分配给不同 AI Core，分段结果写入工作空间供 Kernel 归约。

参数说明：

- `STAGES`：L1 中 A、B 以及 L0A、L0B 各自的缓冲区片数，策略固定为 `2`。
- `ENABLE_UNIT_FLAG`：控制是否启用 Unit Flag，以细粒度同步 MMAD 计算和 Fixpipe 写回。
- `ENABLE_SHUFFLE_K`：控制是否按核调整 K 方向 Tile 的遍历起点。

示例代码：

```cpp
struct MmadAtlasA2Streamk {
    static constexpr uint32_t STAGES = 2;
    static constexpr bool ENABLE_UNIT_FLAG = true;
    static constexpr bool ENABLE_SHUFFLE_K = true;
};
```

当前使用该DispatchPolicy的examples有`37_streamk_matmul`。

### Kernel 调用接口

接口定义见 [block_mmad_streamk.hpp](../../../../include/catlass/gemm/block/block_mmad_streamk.hpp)。

```c++
void operator()(
    AscendC::GlobalTensor<ElementA> const& gmBlockA, LayoutA const& layoutA,
    AscendC::GlobalTensor<ElementB> const& gmBlockB, LayoutB const& layoutB,
    AscendC::GlobalTensor<ElementC> const& gmBlockC, LayoutC const& layoutC,
    AscendC::GlobalTensor<float> const& gmW, LayoutC const& layoutW,
    AscendC::GlobalTensor<ElementA> const& gmNextBlockA, AscendC::GlobalTensor<ElementB> const& gmNextBlockB,
    GemmCoord const& actualShape, GemmCoord const& actualShapeNext, bool isFirstBlock, bool hasNextBlock,
    bool isSkBlock);
```

`isSkBlock` 表示当前块是否为 Stream-K 块。对于 Stream-K 块，`actualShape` 的 K 维大小为分配给当前块的 K 段长度。AIC 将该段的 FP32 部分和写入工作空间，AIV 再归约得到结果 C。`gmW` 指向当前块的部分和在工作空间中的起始地址，`layoutW` 描述其布局。对于普通块，AIC 直接将结果写入 C。

`isFirstBlock` 为 `true` 时，`BlockMmad` 从当前块的 A、B 分块加载数据。`hasNextBlock` 为 `true` 时，`BlockMmad` 预载下一块的数据。`gmNextBlockA` 和 `gmNextBlockB` 分别指向下一块所需的 A、B 分块在 GM 中的起始地址，`actualShapeNext` 给出下一块的实际形状。
