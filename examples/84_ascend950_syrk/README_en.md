# Syrk Example Readme

## Description

- Function: performs a batched symmetric rank-k update. The regular variant multiplies the input matrix by its transpose and accumulates a residual; the basic batched variant uses two independent operands; the polynomial variant adds scaling, residual, and diagonal terms.
- Formula:

  $$
  \begin{aligned}
  D_\mathrm{regular} &= \alpha X X^T + \beta Y \\
  D_\mathrm{basic} &= \operatorname{sym}_{\mathrm{lower}}(X X_t^T) \\
  D_\mathrm{poly} &= \operatorname{sym}_{\mathrm{lower}}(\alpha X X_t^T + \beta R) + \delta I
  \end{aligned}
  $$

  The logical shape of inputs $X$ and $X_t$ is `(batch,m,k)`, and the shape of $Y$, $R$, and output $D$ is `(batch,m,m)`. `sym_lower` mirrors the lower-triangular result to the upper triangle.

- Supported products: Ascend 950PR&950DT series.

## Example Parameters

| Parameter | Attribute | Shape | Dtype | Description |
| --- | --- | --- | --- | --- |
| `X` | Input | `(batch,m,k)` | `bf16` | Left matrix; layout supports `RowMajor` |
| `Xt` | Input | `(batch,m,k)` | `bf16` | Independent right operand for the basic batched and polynomial variants; acts as a column-major right matrix in the multiplication |
| `Y` | Input | `(batch,m,m)` | `bf16` | Symmetric input for the regular variant; layout supports `RowMajor` |
| `R` | Input | `(batch,m,m)` | `bf16` | Symmetric residual for the polynomial variant; layout supports `RowMajor` |
| `D` | Output | `(batch,m,m)` | `bf16` / `fp32` | Symmetric result; layout supports `RowMajor`. The basic batched variant outputs fp32, while the other two output bf16 |

## Usage Scope

This example schedules tiles by the lower triangle on top of basic matrix multiplication, then writes the result to the symmetric positions.

Supported range:

- The basic batched and polynomial variants require `32 <= m <= 8192`, `0 < k <= 65536`, and both `batch*m*k` and `batch*m*m` less than or equal to 67108864.
- `--splitk` for these two variants accepts `1`, `2`, `4`, `8`, `16`, or `32`. When greater than 1, M must be a multiple of 32; for short K, the actual number of slices may be reduced.

Recommended range:

- `k <= 2048`.

## Code Organization

```text
84_ascend950_syrk
├── README.md
├── syrk_tla.cpp  # Regular batched SYRK
├── batched_basic_syrk.cpp  # Basic batched variant with independent operands
├── syrk_polynomial.cpp  # Polynomial variant
├── syrk_example.h  # Variant parameters, data, and result validation
├── syrk_splitk.h  # Split-K scheduling
└── CMakeLists.txt
```

## Usage Example

### Command-line Arguments

```bash
# Regular variant
84_ascend950_syrk m k [device_id]
84_ascend950_syrk m k batch alpha beta [device_id]
```

```bash
# Basic batched variant
84_ascend950_batched_basic_syrk m k batch [device_id] [--splitk N]
```

```bash
# Polynomial variant
84_ascend950_syrk_polynomial m k batch alpha beta diagonal [device_id] [--splitk N]
```

| Parameter | Default | Description |
| --- | --- | --- |
| `m` | None | Number of input matrix rows and output edge length |
| `k` | None | Reduction dimension |
| `batch` | 1 for the short form of the regular variant | Batch size |
| `alpha` | 1.0 for the short form of the regular variant | Matrix multiplication scaling factor |
| `beta` | 1.0 for the short form of the regular variant | Residual scaling factor |
| `diagonal` | None | Diagonal increment for the polynomial variant |
| `device_id` | 0 | NPU device ID |
| `--splitk` | 1 | Number of K slices for the basic batched and polynomial variants |

### Execution Example

1. Build the three executable variants from the project root.

    ```bash
    bash scripts/build.sh 84_ascend950_syrk -DCATLASS_ARCH=3510
    bash scripts/build.sh 84_ascend950_batched_basic_syrk -DCATLASS_ARCH=3510
    bash scripts/build.sh 84_ascend950_syrk_polynomial -DCATLASS_ARCH=3510
    ```

2. Switch to `output/bin` and run. The program generates inputs and reference results itself.

    ```bash
    cd output/bin
    # Regular variant
    ./84_ascend950_syrk 1024 1024 1 1.0 1.0 0
    # Basic batched variant
    ./84_ascend950_batched_basic_syrk 300 513 2 0
    # Polynomial variant
    ./84_ascend950_syrk_polynomial 160 513 2 0.75 -0.25 1.25 0
    ```

3. When accuracy passes, the output contains:

    ```text
    Compare success
    ```

## Notes

The regular variant computes the lower triangle in tiles on the AIC and writes FP32 intermediate results and the transpose into a per-core double-buffered workspace. The AIV reads the intermediate results through `BlockEpilogueSyrkAxpby` and completes matrix scaling and residual accumulation. For the build process, see [CATLASS Quick Start](../../docs/en/1_Practice/01_quick_start.md#build-and-execution).
