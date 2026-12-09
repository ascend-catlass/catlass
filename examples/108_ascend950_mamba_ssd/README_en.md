# Mamba2SSD Example Readme

[中文](README.md)

## Functionality

This example implements chunked SSD for Mamba2. It supports FP16 and BF16, grouped B/C coefficients, D residuals, Z gating, nonzero initial states, and intermediate and final state outputs. Each batch/head pair is a task, and one AI Core processes all its chunks in sequence. The AIC performs four matrix multiplications, while two AIVs perform vector operations and state updates.

For one head, the state recurrence and readout are:

$$
H_t = \exp(A_h\Delta_t)H_{t-1} + \Delta_t x_t b_t^{\mathsf T},\qquad
y_t^{\mathrm{ssm}} = H_t c_t.
$$

When D residuals are enabled, add $d\odot x_t$. When Z gating is enabled, multiply the result by $\operatorname{SiLU}(z_t)$.

Supported products: Ascend 950PR&950DT series.

## Parameters

`Bsz` is the batch size, corresponding to dimension `B` in the code. `EH` is the expanded head count, `G` is the number of B/C coefficient groups, and `NC` is the chunk count. `L` is the chunk length, `D` is the channel count per head, and `N` is the state dimension. The `EH/G` heads in each group share B/C coefficients. Tensors are contiguous in the dimension order shown below.

| Parameter | Attribute | shape | dtype | Description |
| --- | --- | --- | --- | --- |
| `x` | Input | `[Bsz,EH,D,NC,L]` | `fp16` / `bf16` | Sequence input |
| `B` | Input | `[Bsz,G,N,NC,L]` | `fp16` / `bf16` | State write coefficients |
| `C` | Input | `[Bsz,G,N,NC,L]` | `fp16` / `bf16` | State readout coefficients |
| `delta` | Input | `[Bsz,EH,NC,L]` | `fp16` / `bf16` | Discretization step per token |
| `cumsumDelta` | Input | `[Bsz,EH,NC,L]` | `fp32` | Inclusive `cumsum(A * delta)` within each chunk |
| `D` | Input | `[EH,1]` or `[EH,D]` | `fp16` / `bf16` | Residual coefficients per head or per channel, enabled by `--has-d 1` |
| `Z` | Input | `[Bsz,EH,D,NC,L]` | `fp16` / `bf16` | SiLU gating input, enabled by `--has-z 1` |
| `initialState` | Input | `[Bsz,EH,D,N]` | `fp16` / `bf16` | Nonzero initial state when `--has-initial-state 1`; defaults to zero |
| `y` | Output | `[Bsz,EH,D,NC,L]` | `fp16` / `bf16` | Sequence output |
| `intermediateStates` | Output | `[Bsz,EH,NC,D,N]` | `fp16` / `bf16` | Updated state after each chunk, enabled by `--store-intermediate-state 1` |
| `fState` | Output | `[Bsz,EH,D,N]` | `fp16` / `bf16` | Updated state after the last chunk |

## Supported configuration

The caller multiplies A by delta and computes the prefix sum within each chunk to produce `cumsumDelta`. All state dimensions within a head share the same decay coefficient.

| Parameter | Requirement |
| --- | --- |
| Architecture | Ascend 950, `CATLASS_ARCH=3510` |
| Inputs, outputs, and external states | `cumsumDelta` uses FP32; all others use the same FP16 or BF16 type |
| Accumulation and internal states | FP32 |
| Compile-time L/D/N | Defaults to 128/64/128; each dimension must be a multiple of 32 and satisfy the on-chip capacity constraints in the source |
| Runtime shape | B, EH, G, and NC must be positive; EH must be divisible by G |
| Sequence length | `NC * L`; only complete chunks are supported; NC is a positive integer |
| D | Disabled, broadcast per head, or specified per channel |
| Z | Optional SiLU gating |

When `NC * L > 65535`, GM-to-L1 ND2NZ transfers use the row-wise path. Tensor layouts, equations, and synchronization are described in the [Chinese design notes](ssd_design.md).

## Code organization

```text
108_ascend950_mamba_ssd
├── CMakeLists.txt         # Example build configuration
├── mamba_ssd.cpp          # Argument parsing, input generation, ACL resources, and result export
├── mamba_ssd_launch.hpp   # Data type and feature dispatch, Kernel assembly and launch
├── README.md             # Chinese usage guide
├── README_en.md          # English usage guide
└── ssd_design.md          # Algorithm, tensor layouts, and pipeline design
```

## Usage

### Command-line arguments

The general command for the example executable is:

```bash
108_ascend950_mamba_ssd B EH G NC [options]
```

| Parameter | Default | Description |
| --- | --- | --- |
| `B` | None, required | Batch count, corresponding to `batch` |
| `EH` | None, required | Expanded head count, corresponding to `expandedHeads` |
| `G` | None, required | B/C coefficient group count, corresponding to `groupCount` |
| `NC` | None, required | Chunk count, corresponding to `chunkCount` |
| `--dtype` | `bf16` | Low-precision tensor type: `fp16` or `bf16` |
| `--device` | `0` | Device ID visible to the current process |
| `--seed` | `0` | Random input seed |
| `--repeat` | `1` | Number of executions on the same stream, with output consistency checks |
| `--iterations` | `0` | Number of Event timing launches; `0` disables timing |
| `--warmup` | `3` | Number of warmup launches before Event timing |
| `--verify` | `1` | Verifies outputs by default; set to `0` for performance-only runs |
| `--has-d` | `0` | `1` enables D residuals |
| `--d-has-hdim` | `0` | When D is enabled, `0` broadcasts per head and `1` specifies values per channel |
| `--has-z` | `0` | `1` enables Z gating |
| `--has-initial-state` | `0` | `1` generates a nonzero initial state; `0` uses a zero initial state |
| `--store-intermediate-state` | `0` | `1` outputs the updated state of each chunk |
| `--dump-dir` | None | Exports inputs and results to the specified existing directory |
| `--help` | None | Prints argument descriptions |

### Execution example

Run from the repository root on Linux with the Ascend 950 CANN environment configured. Python and NumPy are required:

1. Build the example.

    ```bash
    bash scripts/build.sh -DCATLASS_ARCH=3510 108_ascend950_mamba_ssd
    ```

2. Run the example with precision verification enabled by default.

    ```bash
    ./output/bin/108_ascend950_mamba_ssd \
        1 8 2 32 --device 0 --dtype bf16 \
        --has-d 1 --d-has-hdim 1 --has-z 1
    ```

3. Check the precision verification output.

    ```text
    [verify] RESULT: PASS
    ```

This entry checks Y, the final state, and enabled intermediate states against a CPU FP64 token recurrence and a reference with matching intermediate precision, using the dual-reference thresholds in [check_precision](../../tests/mamba_ssd_reference.py). A precision failure prints `[verify] RESULT: FAIL` and returns a nonzero exit code. Verification runs after device execution and timing.

The executable calls the reference script in the build-time source directory using `python3` from `PATH`. By default, verification data is stored in a temporary directory and removed after verification; `--dump-dir` preserves the exported files. `--repeat` checks output consistency across repeated executions. `SSD completed` indicates that device execution has finished, followed by the precision verification result.

## Additional notes

### Library components

| File | Purpose |
| --- | --- |
| `include/catlass/gemm/kernel/mamba_ssd.hpp` | Schedules tasks, allocates on-chip storage, and synchronizes components |
| [Gemm Block](../../include/catlass/gemm/block/) | Implements four Mmad operations and state preprocessing |
| [Epilogue Block](../../include/catlass/epilogue/block/) | Implements Intra, state readout, state updates, and output processing |
| [Gemm policies](../../include/catlass/gemm/dispatch_policy.hpp), [Epilogue policies](../../include/catlass/epilogue/dispatch_policy.hpp) | Defines component dispatch policies and shared storage capacities |

Matrix multiplication and basic data transfers reuse CATLASS Tile components. Vector operations reside in the corresponding Blocks. W, BTilde, and low-precision states are written to padded NZ layouts in UB, then transferred to compact L1 layouts.

### Compile-time parameters

The compile-time macros `MAMBA_SSD_L`, `MAMBA_SSD_D`, and `MAMBA_SSD_N` set L/D/N. Rebuild after changing the shape, for example:

```bash
bash scripts/build.sh -DCATLASS_ARCH=3510 \
    '-DCMAKE_ASC_FLAGS=-DMAMBA_SSD_L=96 -DMAMBA_SSD_D=32 -DMAMBA_SSD_N=96' \
    108_ascend950_mamba_ssd
```

### Input generation

The host uses `--seed` to create an independent `std::mt19937` stream for each tensor, generates uniformly distributed inputs, and computes an FP32 prefix sum within each chunk from the actual low-precision delta values. The Kernel receives `cumsumDelta` directly, defined as the inclusive `cumsum(A * delta)`. `Catlass::Gemm::Kernel::Mamba2SsdParams` holds GM addresses and runtime dimensions. The caller allocates memory and synchronizes the stream.

### Tests

Run the example regression from the repository root with Python, pytest, and NumPy installed:

```bash
DEVICE_ID=0 python3 -m pytest tests/test_example.py -k 108_ascend950_mamba_ssd -v
```

The 12 computation cases cover FP16/BF16, the main feature flags, grouped coefficients, multiple batches, core reuse, and NC 511/512/513. Each case runs three times to check output consistency. CPU FP64 token recurrence and a matching-precision chunked reference validate Y, the final state, and enabled intermediate states. Two additional cases check file cleanup and output precision when reusing a dump directory. See [mamba_ssd_reference.py](../../tests/mamba_ssd_reference.py) for the numerical reference. These tests run only on Ascend 950.
