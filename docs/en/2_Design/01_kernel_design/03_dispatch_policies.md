# Block Dispatch Policies

`DispatchPolicy` is a template parameter of `BlockMmad`. See [dispatch_policy.hpp](../../../../include/catlass/gemm/dispatch_policy.hpp) for the definitions. The table lists the argument count and example Kernel callers for each policy.

| DispatchPolicy | Argument count | Example Kernel callers |
| --- | --- | --- |
| [`MmadAtlasA2Pingpong`](#mmadatlasa2pingpong) | 7 | [`BasicMatmul`](../../../../include/catlass/gemm/kernel/basic_matmul.hpp) |
| [`MmadAtlasA2Preload`](#mmadatlasa2preload) | 12 | [`OptimizedMatmul`](../../../../include/catlass/gemm/kernel/optimized_matmul.hpp) |
| [`MmadAtlasA2PreloadAsync`](#mmadatlasa2preloadasync) | 7 or 8 | [`GroupedMatmulSliceM`](../../../../include/catlass/gemm/kernel/grouped_matmul_slice_m.hpp) |
| [`MmadAtlasA2PreloadAsyncWithCallback`](#mmadatlasa2preloadasyncwithcallback) | 9 | [`QuantMatmulMultiStageWorkspace`](../../../../include/catlass/gemm/kernel/quant_matmul_multistage_workspace.hpp) |
| [`MmadAtlasA2Small`](#mmadatlasa2small) | 7 | [`SmallMatmul`](../../../../include/catlass/gemm/kernel/small_matmul.hpp) |
| [`MmadAtlasA2Streamk`](#mmadatlasa2streamk) | 15 | [`StreamkMatmul`](../../../../include/catlass/gemm/kernel/streamk_matmul.hpp) |

`gmA`, `gmB`, and `gmC` (named `gmBlockA`, `gmBlockB`, and `gmBlockC` in some interfaces) point to the GM start addresses of the current input tiles of A and B and the output tile of C, respectively. The Kernel computes each tile's offset from its block coordinates and matrix layout. `layoutA`, `layoutB`, and `layoutC` describe the layouts of matrices A, B, and C, respectively. `actualShape` gives the actual M, N, and K dimensions of the current block.

## MmadAtlasA2Pingpong

Function: Sets the ping-pong buffer for L1 and L0A/B in the A2 architecture.

Parameters:

- `STAGES`: number of buffers in a multi-buffer scenario.
- `ENABLE_UNIT_FLAG`: indicates whether to enable `unitflag` optimization and fine-grained parallelism between MMAD computation and the data transfers of L0C results back to GM.

Sample code:

```c++
struct MmadAtlasA2Pingpong {
    static constexpr uint32_t STAGES = 2;
    static constexpr bool ENABLE_UNIT_FLAG = true;
};
```

Currently, the examples that use this DispatchPolicy are `00_basic_matmul`, `01_batched_matmul`, `03_matmul_add`, `04_padding_matmul`, and `09_splitk_matmul`.

### Kernel call interface

See [block_mmad_pingpong.hpp](../../../../include/catlass/gemm/block/block_mmad_pingpong.hpp) for the interface definition.

```c++
void operator()(
    AscendC::GlobalTensor<ElementA> const& gmA, LayoutA const& layoutA, AscendC::GlobalTensor<ElementB> const& gmB,
    LayoutB const& layoutB, AscendC::GlobalTensor<ElementC> const& gmC, LayoutC const& layoutC,
    GemmCoord const& actualShape);
```

`gmA` and `gmB` point to the GM start addresses of the input tiles of A and B, respectively. `gmC` points to the GM start address of the output tile of C. `layoutA`, `layoutB`, and `layoutC` describe the layouts of matrices A, B, and C, respectively. `actualShape` gives the actual M, N, and K dimensions of the current block.

## MmadAtlasA2Preload

Function: Uses the ping-pong buffer for L1 and L0A/B in the A2 architecture, and supports the ShuffleK policy and block preloading.

Parameters:

- `STAGES`: number of buffers in a multi-buffer scenario.
- `ENABLE_UNIT_FLAG`: indicates whether to enable `unitflag` optimization and fine-grained parallelism between MMAD computation and the data transfers of L0C results back to GM.
- `ENABLE_SHUFFLE_K`: indicates whether to enable the ShuffleK policy.

Sample code:

```c++
struct MmadAtlasA2Preload {
    static constexpr uint32_t STAGES = 2;
    static constexpr bool ENABLE_UNIT_FLAG = true;
    static constexpr bool ENABLE_SHUFFLE_K = true;
};
```

Currently, the example that uses this DispatchPolicy is `06_optimized_matmul`.

### Kernel call interface

See [block_mmad_preload.hpp](../../../../include/catlass/gemm/block/block_mmad_preload.hpp) for the interface definition.

```c++
void operator()(
    AscendC::GlobalTensor<ElementA> const& gmBlockA, LayoutA const& layoutA,
    AscendC::GlobalTensor<ElementB> const& gmBlockB, LayoutB const& layoutB,
    AscendC::GlobalTensor<ElementC> const& gmBlockC, LayoutC const& layoutC,
    AscendC::GlobalTensor<ElementA> const& gmNextBlockA, AscendC::GlobalTensor<ElementB> const& gmNextBlockB,
    GemmCoord const& actualShape, GemmCoord const& actualShapeNext, bool isFirstBlock, bool hasNextBlock);
```

`isFirstBlock` indicates whether the current block is the first one processed by this core. `hasNextBlock` indicates whether the core has another block to process. If so, `BlockMmad` uses `gmNextBlockA`, `gmNextBlockB`, and `actualShapeNext` to preload data for that block. The first two arguments point to the GM start addresses of its A and B tiles, respectively. `actualShapeNext` gives its actual shape.

In `OptimizedMatmul`, each core advances its loop index by `AscendC::GetBlockNum()` after processing a block. If `loopIdx + AscendC::GetBlockNum()` is less than `coreLoops`, the Kernel sets `hasNextBlock` to `true` and computes the addresses and shape of the next block.

## MmadAtlasA2PreloadAsync

Function: Uses the nBuffer for L1 Buffer and L0A/L0B/L0C Buffer in the A2 architecture, and supports the ShuffleK policy, inter-block preloading, and inter-group preloading.

Parameters:

- `PRELOAD_STAGES`: specifies the number of GM-to-L1 data reads before L1-to-L0 data movement and Mmad computation start. The value must be less than that of `L1_STAGES`.
- `L1_STAGES`: specifies the number of buffers enabled for L1. The following condition must be met: L1TileShape's (M\*K\*Number of bytes of the element data type of matrix A + K\*N\*Number of bytes of the element data type of matrix B) <= L1 size
- `L0A_STAGES`: specifies the number of buffers enabled for L0A. The following condition must be met: L0TileShape's (M\*K\*Number of bytes of the element data type of matrix A) <= L0A size
- `L0B_STAGES`: specifies the number of buffers enabled for L0B. The following condition must be met: (K\*N\*Number of bytes of the element data type of matrix B) <= L0B size
- `L0C_STAGES`: specifies the number of buffers enabled for L0C. The following condition must be met: (M\*N\*Number of bytes of the Mmad calculation data type) <= L0C size
- `ENABLE_UNIT_FLAG`: indicates whether to enable `unitflag` optimization and fine-grained parallelism between MMAD computation and the data transfers of L0C results back to GM.
- `ENABLE_SHUFFLE_K`: indicates whether to enable the ShuffleK policy.

Sample code:

```c++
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

Currently, the examples that use this DispatchPolicy are `02_grouped_matmul_slice_m`, `05_grouped_matmul_slice_k`, and `11_grouped_matmul_slice_k_per_token_dequant`.

### Kernel call interface

See [block_mmad_preload_async.hpp](../../../../include/catlass/gemm/block/block_mmad_preload_async.hpp) for the interface definition.

```c++
void operator()(
    AscendC::GlobalTensor<ElementA> const& gmBlockA, LayoutA const& layoutA,
    AscendC::GlobalTensor<ElementB> const& gmBlockB, LayoutB const& layoutB,
    AscendC::GlobalTensor<ElementC> const& gmBlockC, LayoutC const& layoutC, GemmCoord const& actualShape,
    Callback&& callback = Callback{});
```

`callback` is optional. If supplied, `BlockMmad` calls it after issuing the Fixpipe writeback for the current block. `GroupedMatmulSliceM` uses the default callback.

After the scheduling loop, the Kernel calls `blockMmad.SynchronizeBlock()` to finish processing the preloaded tiles. The call moves the remaining tiles from L1 to L0, performs MMAD, and issues the result writeback after processing the last K tile of each corresponding Block.

```c++
// After the scheduling loops for all groups.
if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
    blockMmad.SynchronizeBlock();
}
```

## MmadAtlasA2PreloadAsyncWithCallback

Function: Uses the nBuffer for L1 Buffer and L0A/L0B/L0C Buffer in the A2 architecture, and supports the ShuffleK policy, inter-block preloading, and inter-group preloading. In addition, users can transfer the synchronization commands between AIC and AIV via callbacks to the block layer, and the block layer determines the call timing.

Parameters:

- `PRELOAD_STAGES`: specifies the number of GM-to-L1 data reads before L1-to-L0 data movement and Mmad computation start. The value must be less than that of `L1_STAGES`.
- `L1_STAGES`: specifies the number of buffers enabled for L1. The following condition must be met: (M\*K\*Number of bytes of the element data type of matrix A + K\*N\*Number of bytes of the element data type of matrix B) <= L1 size
- `L0A_STAGES`: specifies the number of buffers enabled for L0A. The following condition must be met: (M\*K\*Number of bytes of the element data type of matrix A) <= L0A size
- `L0B_STAGES`: specifies the number of buffers enabled for L0B. The following condition must be met: (K\*N\*Number of bytes of the element data type of matrix B) <= L0B size
- `L0C_STAGES`: specifies the number of buffers enabled for L0C. The following condition must be met: (M\*N\*Number of bytes of the Mmad calculation data type) <= L0C size
- `ENABLE_UNIT_FLAG`: indicates whether to enable `unitflag` optimization and fine-grained parallelism between MMAD computation and the data transfers of L0C results back to GM.
- `ENABLE_SHUFFLE_K`: indicates whether to enable the ShuffleK policy.

Sample code:

```c++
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

Currently, the examples that use this DispatchPolicy are `10_grouped_matmul_slice_m_per_token_dequant` and `12_quant_matmul`.

### Kernel call interface

See [block_mmad_preload_async_with_callback.hpp](../../../../include/catlass/gemm/block/block_mmad_preload_async_with_callback.hpp) for the interface definition.

```c++
void operator()(
    AscendC::GlobalTensor<ElementA> const& gmBlockA, LayoutA const& layoutA,
    AscendC::GlobalTensor<ElementB> const& gmBlockB, LayoutB const& layoutB,
    AscendC::GlobalTensor<ElementC> const& gmBlockC, LayoutC const& layoutC, GemmCoord const& actualShape,
    Callback const& callbackBeforeFixpipe, Callback const& callbackAfterFixpipe);
```

`BlockMmad` calls `callbackBeforeFixpipe` before issuing the Fixpipe writeback and `callbackAfterFixpipe` after issuing it. In `QuantMatmulMultiStageWorkspace`, the AIC uses the first callback to wait for the AIV to release a workspace buffer before reusing it. The second callback sets the completion flag to notify the AIV that it can process the result.

After the Block scheduling loop, the Kernel calls `blockMmad.SynchronizeBlock()` to finish processing the preloaded tiles. The callbacks run before and after the writeback instructions for the corresponding Blocks are issued.

```c++
// After the Block scheduling loop.
if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
    blockMmad.SynchronizeBlock();
}
```

## MmadAtlasA2Small

Function: This policy reduces scalar computation overhead for small matrix multiplications that fit in one wave.

Parameter description:

- `STAGES`: The number of buffers for each of A and B in L1, L0A, and L0B, set by the first template argument.
- `ENABLE_UNIT_FLAG`: Controls whether Unit Flag is enabled for fine-grained synchronization between MMAD and Fixpipe writeback.
- `ENABLE_SHUFFLE_K`: The ShuffleK switch exposed by the policy. The current Small implementation leaves this switch unused.

Example code:

```cpp
struct MmadAtlasA2Small {
    static constexpr uint32_t STAGES = 2;
    static constexpr bool ENABLE_UNIT_FLAG = true;
    static constexpr bool ENABLE_SHUFFLE_K = false;
};
```

Currently, the example that uses this DispatchPolicy is `31_small_matmul`.

### Kernel call interface

See [block_mmad_small.hpp](../../../../include/catlass/gemm/block/block_mmad_small.hpp) for the interface definition.

```c++
void operator()(
    AscendC::GlobalTensor<ElementA> const& gmA, LayoutA const& layoutA, AscendC::GlobalTensor<ElementB> const& gmB,
    LayoutB const& layoutB, AscendC::GlobalTensor<ElementC> const& gmC, LayoutC const& layoutC,
    GemmCoord const& actualShape);
```

`gmA` and `gmB` point to the GM start addresses of the input tiles of A and B, respectively. `gmC` points to the GM start address of the output tile of C. `layoutA`, `layoutB`, and `layoutC` describe the layouts of matrices A, B, and C, respectively. `actualShape` gives the actual M, N, and K dimensions of the current block.

## MmadAtlasA2Streamk

Function: This policy distributes work split along K across AI Cores and writes partial results to a workspace for the Kernel to reduce.

Parameter description:

- `STAGES`: The number of buffers for each of A and B in L1, L0A, and L0B. The policy fixes this value at `2`.
- `ENABLE_UNIT_FLAG`: Controls whether Unit Flag is enabled for fine-grained synchronization between MMAD and Fixpipe writeback.
- `ENABLE_SHUFFLE_K`: Controls whether the starting K tile varies by core.

Example code:

```cpp
struct MmadAtlasA2Streamk {
    static constexpr uint32_t STAGES = 2;
    static constexpr bool ENABLE_UNIT_FLAG = true;
    static constexpr bool ENABLE_SHUFFLE_K = true;
};
```

Currently, the example that uses this DispatchPolicy is `37_streamk_matmul`.

### Kernel call interface

See [block_mmad_streamk.hpp](../../../../include/catlass/gemm/block/block_mmad_streamk.hpp) for the interface definition.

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

`isSkBlock` indicates whether the current block is a Stream-K block. For a Stream-K block, the K dimension of `actualShape` is the length of the K segment assigned to the block. The AIC writes the FP32 partial sums for that segment to the workspace, and the AIV reduces the partial sums to produce C. `gmW` points to the start address of the current block's partial sums in the workspace, and `layoutW` describes their layout. For a normal block, the AIC writes the result directly to C.

When `isFirstBlock` is `true`, `BlockMmad` loads data from the current A and B tiles. When `hasNextBlock` is `true`, `BlockMmad` preloads data for the next block. `gmNextBlockA` and `gmNextBlockB` point to the GM start addresses of the next block's A and B tiles, respectively. `actualShapeNext` gives that block's actual shape.
