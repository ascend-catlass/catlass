# HstuBackward Example Readme

## Functional Description

- Operator function: computes backward gradients for HSTU attention, outputting `qGrad`, `kGrad`, `vGrad`, and optional `dRab`. Supports `fp16` / `bf16`, packed TND variable-length sequences, optional relative attention bias (RAB), and both unmasked and bottom-right causal masks.
- Computation formula:

  $$
    \begin{aligned}
    X &= \alpha \cdot (Q K^{T} + \text{RAB}) \\
    A &= \text{silu\_scale} \cdot \text{MASK} \odot \text{SiLU}(X) \\
    GV &= \text{grad} \cdot V^{T} \\
    dP &= \alpha \cdot \text{silu\_scale} \cdot \text{MASK} \odot \text{SiLU}'(X) \odot GV \\
    qGrad &= dP \cdot K \\
    kGrad &= dP^{T} \cdot Q \\
    vGrad &= A^{T} \cdot \text{grad} \\
    dRab &= dP
    \end{aligned}
  $$

  For each batch and head, $Q$, $K$, and $V$ have shapes `(Lq, Dqk)`, `(Lk, Dqk)`, and `(Lk, Dv)` respectively (concatenated globally in packed TND layout); $\text{grad}$ is the upstream output gradient of shape `(Lq, Dv)`; $\text{RAB}$ is the optional relative attention bias of shape `(maxLq, maxLk)` (omitted together with `dRab` when disabled); $\text{MASK}$ is the mask matrix of shape `(Lq, Lk)` (all ones when unmasked, or `k <= q + Lk - Lq` for bottom-right causal masking); $\alpha$ and $\text{silu\_scale}$ are scalar scale factors; and $qGrad$, $kGrad$, $vGrad$, and optional $dRab$ match the shapes of $Q$, $K$, $V$, and $\text{RAB}$.

- Supported products: Ascend 950PR & 950DT series

## Parameter Description

| Parameter | Direction | shape | dtype | Description |
| --- | --- | --- | --- | --- |
| `Q` | Input | `[totalQ, H, Dqk]` | `fp16 / bf16` | Query input tensor in packed TND layout |
| `K` | Input | `[totalK, H, Dqk]` | `fp16 / bf16` | Key input tensor in packed TND layout, same dtype as `Q` |
| `V` | Input | `[totalK, H, Dv]` | `fp16 / bf16` | Value input tensor in packed TND layout, same dtype as `Q` |
| `grad` | Input | `[totalQ, H, Dv]` | `fp16 / bf16` | Upstream output gradient in packed TND layout, same dtype as `Q` |
| `RAB` | Input | `[B, H, maxLq, maxLk]` | `fp16 / bf16` | Optional relative attention bias (enabled with `--rab 1`), same dtype as `Q` |
| `seqOffsetsQ` | Input | `[B + 1]` | `int32` | Packed token prefix-sum offsets for Query sequences |
| `seqOffsetsK` | Input | `[B + 1]` | `int32` | Packed token prefix-sum offsets for Key/Value sequences |
| `qGrad` | Output | `[totalQ, H, Dqk]` | `fp16 / bf16` | Query gradient output in packed TND layout, same dtype as `Q` |
| `kGrad` | Output | `[totalK, H, Dqk]` | `fp16 / bf16` | Key gradient output in packed TND layout, same dtype as `Q` |
| `vGrad` | Output | `[totalK, H, Dv]` | `fp16 / bf16` | Value gradient output in packed TND layout, same dtype as `Q` |
| `dRab` | Output | `[B, H, maxLq, maxLk]` | `fp16 / bf16` | Optional relative attention bias gradient (output with `--rab 1`), same dtype as `Q` |

## Supported Scope

- `B`, `H`, and each sample's actual sequence lengths `Lq` and `Lk` must be positive.
- Both `seqOffsetsQ` and `seqOffsetsK` start at `0` and accumulate per-sample actual token lengths for Q and K respectively.
- `maxLq` and `maxLk` must cover the actual sequence lengths of all samples.
- Bottom-right causal masking retains positions satisfying `k <= q + Lk - Lq` using each sample's actual sequence lengths.
- Compile-time head dimensions are configured with `-DHSTU_BACKWARD_HEAD_DIM_QK=<value>` and `-DHSTU_BACKWARD_HEAD_DIM_V=<value>` (both default to `64`). They may differ and must each be a 16-aligned multiple of 16 in the range `[16, 256]`.

## Code Organization

```text
104_ascend950_hstu_backward
├── CMakeLists.txt             # Example build configuration
├── README.md                  # Chinese example README
├── README_en.md               # English example README
├── ascend950_hstu_backward.md # Operator architecture and dataflow design doc
├── hstu_backward.cpp          # Main example program for input setup, resource management, and gradient checking
└── hstu_backward_tiling.h     # Compile-time head-dim tiling, workspace planning, and kernel dispatch header
```

## Usage Example

### Command-Line Arguments

```bash
104_ascend950_hstu_backward [--device <id>] [--dtype <fp16|bf16>] [--causal <0|1>] [--rab <0|1>]
```

| Argument | Default | Description |
| --- | --- | --- |
| `--device` | `0` | Target NPU device ID |
| `--dtype` | `fp16` | Data type, supports `fp16` and `bf16` |
| `--causal` | `0` | Mask mode: `0` for unmasked, `1` for bottom-right causal mask |
| `--rab` | `1` | Enable relative attention bias (RAB) and `dRab` output: `0` for off, `1` for on |

### Execution Steps

1. Source the CANN environment and build the example from the repository root (`-DCATLASS_ARCH=3510` is required for Ascend 950; pass `-DHSTU_BACKWARD_HEAD_DIM_QK=<value> -DHSTU_BACKWARD_HEAD_DIM_V=<value>` to override head dimensions).

    ```bash
    source /path/to/cann/set_env.sh
    bash scripts/build.sh -DCATLASS_ARCH=3510 104_ascend950_hstu_backward
    ```

2. Run the example from the repository root (adjust `--device` as needed; the host selects the prebuilt entry by dtype and mask mode).

    ```bash
    # FP16 default mode (device=0, dtype=fp16, causal=0, rab=1)
    ./output/bin/104_ascend950_hstu_backward

    # BF16 + causal mask + RAB mode
    ./output/bin/104_ascend950_hstu_backward --device 0 --dtype bf16 --causal 1 --rab 1
    ```

3. The example builds a single-head input (Q length 5, K length 3, with `1` in the first element of each row and `0` elsewhere; RAB bias is `1` when enabled), launches the kernel, and checks all gradients against CPU reference values. On success it prints:

    ```text
    Gradient check passed
    ```

## Additional Notes

- **Kernel & design document**: `include/catlass/gemm/kernel/hstu_backward.hpp` orchestrates device-side computation and gradient accumulation. See [ascend950_hstu_backward.md](ascend950_hstu_backward.md) for layer responsibilities and dataflow.
- **Head-dimension rebuild notes**: Rebuild both this example and any 104 prebuilt library after changing head dimensions. PyTorch optest reads the two head dimensions from the loaded library, and ATK case dimensions must match that library. The four PyTorch call paths are covered by `tests/optest/tests/test_104_ascend950_hstu_backward.py`.

### PyTorch optest Verification

Five optest cases compare device outputs elementwise against an FP32 CPU reference rounded to the output dtype. FP16 uses `rtol=0.002, atol=0.0002`, and BF16 uses `rtol=0.012, atol=0.001`. Padded and causally excluded `dRab` elements must be strictly zero.

On Ascend 950PR with CANN 9.1.0-beta.1, all five cases ran with both `Dqk/Dv=64/64` and `256/128`. Each case used eight seeds (the original seed plus multiples of 100 from 0 to 700), for a total of 80 runs. The table lists the maximum absolute error for each gradient. For elements with an absolute reference value of at least 0.01, the largest relative error was 1.004% for FP16 (dQ) and 3.371% for BF16 (dK).

| Output dtype | dQ | dK | dV | dRab |
| --- | ---: | ---: | ---: | ---: |
| FP16 | 4.88e-4 | 4.88e-4 | 9.77e-4 | 2.44e-4 |
| BF16 | 1.95e-3 | 3.91e-3 | 1.95e-3 | 4.88e-4 |

If stream synchronization fails in optest, the 104 entry throws a C++ exception containing the ACL error code. The workspace pool retains that call's `deviceTiling` and `dqAccum` until the test process exits, because the device may still access them. Repeated retries in the same process retain additional device memory. End the affected test process and start a fresh one before retrying.
