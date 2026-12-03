# MultipleBlocksSimt Example Readme

## Description

- Function: performs a one-dimensional vector addition in SIMT mode, partitioning the data across two levels at once, blocks and threads.
- Formula:

  $$
    C_{i} = A_{i} + B_{i}
  $$

  where $A$, $B$, and $C$ are one-dimensional vectors in the shape of `(n,)`.

- The point of this example is not the arithmetic but the two levels of parallelism:

  | Level | Interface | Where it is queried |
  | --- | --- | --- |
  | Across blocks | `tla.arch.block_idx()` / `tla.arch.block_num()` | *Outside* the SIMT region, captured into it as launch arguments |
  | Within a block | `tla.arch.thread_idx()` / `tla.arch.thread_block_dim()` | *Inside* the SIMT region |

  The thread geometry is the three-dimensional `(64, 4, 2)`, that is 512 threads per block, so that the y and z components are exercised as well. The kernel first linearizes the three-dimensional thread index into `tid`, then walks the array with `gid = block_idx * tdim + tid` and `stride = block_num * tdim`, so that all threads of the whole launch cover the array exactly once instead of every block redundantly computing all of it.

- Supported products: Ascend 950PR&950DT series products

## Parameters

| Parameter | Attribute | Shape | dtype | Description |
| --- | --- | --- | --- | --- |
| `gm_a` | Input | `(n,)` | `f32` | Left addend, a rank-1 contiguous tensor |
| `gm_b` | Input | `(n,)` | `f32` | Right addend, a rank-1 contiguous tensor |
| `gm_c` | Output | `(n,)` | `f32` | Addition result, a rank-1 contiguous tensor |
| `THREADS` | Launch parameter | `(tx, ty, tz)` | int triple | Thread-block geometry; the product is the number of threads per block. The example defaults to `(64, 4, 2)`, i.e. 512 threads, passed through `thread_block_dim` of `tla.vec.func` |
| `block_num` | Launch parameter | scalar | int | Number of thread blocks given at launch, i.e. the `--block-dim` argument (defaults to the device AIV core count) |

> [Note]
> `n` is the element-count constant `N_ELE` inside the example (default 65536); `tx`/`ty`/`tz` follow the thread-geometry notation used in Usage Scope. `N_ELE` and `THREADS` are constants in the example; changing them requires a re-run so that the kernel is recompiled.
>
> When a rank-1 tensor is bound through `from_dlpack`, `layout_tag` is fixed to `RowMajor` (a rank-1 tensor has no row/column order; the tag is only a required form of the binding interface).

## Usage Scope

This example is the minimal demonstration of SIMT partitioning across blocks. It contains no optimizations such as tiling or double buffering.

Usage constraints:

- Element type: `f32` (fp32 addition is bit-identical between the Host and the device, so it can be compared exactly).
- The input is rank-1 `(n,)` with `1 ≤ n ≤ 65536`.
- Launch parameters are bounded by the official limits: the total number of thread blocks in the grid, `block_num`, must not exceed 65535; the number of threads in one block, `tx·ty·tz`, must not exceed 2048.
- Within those limits, any thread geometry `(tx, ty, tz)` and any block count are supported, including the case where `n` is smaller than the total thread count (most threads idle for one round).
- A total thread count `tx·ty·tz` that is a multiple of 32 is recommended. This is an official performance guideline, not a correctness constraint; non-multiple geometries have been verified to work.
- The official documentation gives the relation between thread count and registers available per thread (for example, 16 registers per thread at 1025–2048 threads). Kernels with high register pressure at large thread counts should assess overflow risk.

The output buffer is filled with the sentinel value `-999.0` before the launch, and the number of elements still holding the sentinel afterwards is reported separately as `untouched`. A wrong stride shows up as a non-zero `untouched`, which is a partitioning failure rather than an arithmetic one, so it is reported apart from the precision check.

## Usage Example

### Command Line Parameters

```bash
multiple_blocks_simt.py [--device deviceId] [--block-dim blockDim] [--atol atol] [--cache-dir cacheDir] [--force-recompile] [--no-cache]
```

The command line parameters are described as follows:

| Parameter | Default Value | Description |
| --- | --- | --- |
| `deviceId` | `0` | ID of the device on which the program runs |
| `blockDim` | `-1` | Number of AIV cores used; `-1` takes the device's `vector_core_num` |
| `atol` | `1e-4` | Absolute tolerance of the precision comparison |
| `cacheDir` | none | Compilation cache directory, equivalent to setting `CATLASS_DSL_CACHE_DIR`; the default cache location is used when it is not given |
| `--force-recompile` | off | Forces recompilation, equivalent to setting `CATLASS_DSL_FORCE_RECOMPILE=1` |
| `--no-cache` | off | Disables the compilation cache, equivalent to setting `CATLASS_DSL_CACHE=0` |

### Example

1. Go to the project root directory and set up the runtime environment for the sample code. For details, see [Quick Start](../../../../../../python/tla_dsl/docs/en/quick_start.md).

2. Run the operator sample program from the project root directory.

    ```bash
    python examples/python/tla_dsl/dsl_tutorials/vector_simt_ops/multiple_blocks_simt/multiple_blocks_simt.py --device 0
    ```

3. If the following result is displayed, the sample is successfully executed and the precision verification passes:

    ```text
    untouched=0/65536
    passed=True cache_key=...
    ```
