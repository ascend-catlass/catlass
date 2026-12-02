# MxMatmul Example Readme

## Description

- Function: performs MX (microscaling) matrix multiplication, in which every 32 elements along the k axis share one E8M0 power-of-two scaling factor.
- Formula:

  $$
    \begin{aligned}
    C &= A \times B \\
    C_{i,j} &= \Sigma_{k} (A_{i,k} s^{A}_{i,\lfloor k/32 \rfloor})(B_{k,j} s^{B}_{\lfloor k/32 \rfloor,j})
    \end{aligned}
  $$

  where $A$ and $B$ are input matrices in the shape of `(m, k)` and `(k, n)`, respectively. $C$ is the output matrix in the shape of `(m, n)`. $s^{A}$ and $s^{B}$ are the E8M0 block scale matrices in the shape of `(m, ceil(k/32))` and `(ceil(k/32), n)`, respectively.
- Supported products: Ascend 950PR&950DT series products

## Parameters

| Parameter | Attribute | Shape            | dtype                           | Description                                                                                                                                                                         |
|-----------|-----------|------------------|---------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `A`       | Input     | `(m,k)`          | `f8e4m3fn/f8e5m2/f4e2m1/f4e1m2` | Left matrix. Supports `RowMajor`, `ColumnMajor`, and `zN`. FP4 input supports `RowMajor` or `zN`. |
| `scale_A` | Input     | `(m,ceil(k/32))` | `f8e8m0`                        | Block scales of the left matrix, one per 32 elements along the k axis; shares the layout of the left matrix                                                                         |
| `B`       | Input     | `(k,n)`          | `f8e4m3fn/f8e5m2/f4e2m1/f4e1m2` | Right matrix. Supports `ColumnMajor`, `RowMajor`, and `nZ`. FP4 input supports `ColumnMajor` or `nZ`. |
| `scale_B` | Input     | `(ceil(k/32),n)` | `f8e8m0`                        | Block scales of the right matrix, one per 32 elements along the k axis; shares the layout of the right matrix                                                                       |
| `C`       | Output    | `(m,n)`          | `f32`                           | Matrix multiplication result; only the `RowMajor` layout is supported                                                                                                               |

## Usage Scope

Both input matrices must have the same element width. The inputs may use different encodings within the same width. FP8 can be paired with FP8, and FP4 with FP4. W4A8 uses FP8 activations and FP4 weights and widens the weights to FP8 before computation.

Recommended range:

- `m ≥ 256, n ≥ 256, k ≥ 256`
- Use a multiple of 32 for `K` to avoid a partial logical scale group. FP4 packs two values per byte along `K`. An odd `K` uses a zero in the last byte's spare half and retains the original logical `K`.
- Keep `M`, `N`, and `K` at or below 122880 and total GM allocation at or below 10 GiB to limit accumulated error and avoid timeouts. Estimate the storage for A, B, and the FP32 output C as `M*K + K*N + 4*M*N` bytes for FP8 and `(M + N) * ceil(K / 2) + 4*M*N` bytes for FP4. Total GM allocation also includes scale buffers and any layout padding.

## Files

```plain
./mx_mmad
├── mx_matmul.py
├── mx_matmul_bias.py
├── w4a8_mx_matmul.py
├── gen_data.py
├── README.md
└── README_en.md
```

| File | Overview |
|------|------|
| [**`mx_matmul.py`**](mx_matmul.py) | MX matrix multiplication. |
| [**`mx_matmul_bias.py`**](mx_matmul_bias.py) | MX matrix multiplication with bias. |
| [**`w4a8_mx_matmul.py`**](w4a8_mx_matmul.py) | MXFP8 activations with MXFP4 weights. Vector cores widen the weights to FP8 before Cube computation. |
| [**`gen_data.py`**](gen_data.py) | Shared input and reference data generation. |

## Usage Example

### Command Line Parameters

```bash
mx_matmul.py [--m m] [--n n] [--k k] [--layout-a layoutA] [--layout-b layoutB] [--case case] [--device deviceId] [--block-num blockNum]
```

The command line parameters are described as follows:

| Parameter  | Default Value       | Description                                                                           |
|------------|---------------------|---------------------------------------------------------------------------------------|
| `m`        | `256`               | Size of the m axis of matrix A                                                        |
| `n`        | `512`               | Size of the n axis of matrix B                                                        |
| `k`        | `1024`              | Size of the k axis of matrices A and B                                                |
| `layoutA`  | `row`               | Layout of matrix A, `row`, `col`, or `zN`                                                    |
| `layoutB`  | `col`               | Layout of matrix B, `row`, `col`, or `nZ`                                                    |
| `case`     | `f8e4m3fn,f8e4m3fn` | Data types of matrices A and B; repeat the option to run several cases in one process |
| `deviceId` | `0`                 | ID of the device on which the program runs                                            |
| `blockNum` | `-1`                | Number of AIC cores used; `-1` auto-detects full occupancy                            |

### Example

1. Go to the project root directory and set up the runtime environment for the sample code. For details, see [Quick Start](../../../../../../../python/tla_dsl/docs/en/quick_start.md).

2. Run the operator sample program from the project root directory.

    ```bash
    python examples/python/tla_dsl/tla/kernel/matmul/mx_mmad/mx_matmul.py --m 512 --n 512 --k 512 --device 0
    ```

3. If the following result is displayed, the sample is successfully executed and the precision verification passes:

    ```text
    SUMMARY passed=1/1
    ```
