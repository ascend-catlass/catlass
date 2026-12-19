# GemvAiv Example Readme

## Description

- Function: performs matrix-vector multiplication.
- Formula:

  $$
    z = \alpha(A \times x) + \beta y
  $$

  where $A$ is an input matrix in the shape of `(m,n)`, $x$ and $y$ are input vectors in the shapes of `(n,)` and `(m,)` respectively, $z$ is an output vector in the shape of `(m,)`, and $\alpha$ and $\beta$ are scalars.

- Supported products: Atlas A2 series products and Atlas A3 series products

## Parameters

| Parameter | Attribute | Shape   | dtype  | Description                                        |
| --------- | --------- | ------- | ------ | -------------------------------------------------- |
| `A`       | Input     | `(m,n)` | `fp32` | Input matrix; the layout supports `RowMajor`      |
| `x`       | Input     | `(n,)`  | `fp32` | Input vector                                       |
| `y`       | Input     | `(m,)`  | `fp32` | Accumulation vector                                |
| `alpha`   | Input     | `(1,)`  | `fp32` | Scaling coefficient of the product                 |
| `beta`    | Input     | `(1,)`  | `fp32` | Accumulation coefficient                          |
| `z`       | Output    | `(m,)`  | `fp32` | Computation result                                 |

## Usage Scope

This example is an fp32 matrix-vector multiplication implementation on the AIV core, with a UB Tile size of `32*512`.

Recommended range:

- `m >= 32, n >= 512`

## Usage Example

### Command Line Parameters

```bash
17_gemv_aiv [m] [n] [deviceId]
```

The command line parameters are described as follows:

| Parameter  | Default Value | Description                                |
| ---------- | ------------- | ------------------------------------------ |
| `m`        | None          | Size of the m axis of matrix A             |
| `n`        | None          | Size of the n axis of vector x             |
| `deviceId` | `0`           | ID of the device on which the program runs |

### Example

1. Go to the project root directory and compile the sample code to generate the corresponding operator executable file.

    ```bash
    bash scripts/build.sh 17_gemv_aiv
    ```

2. Go to the compilation directory `output/bin` of the executable file and run the operator sample program.

    ```bash
    cd output/bin
    ./17_gemv_aiv 256 512 0
    ```

3. If the following result is displayed, the sample is successfully executed and the precision verification passes:

    ```text
    Compare success.
    ```

## Supplementary Information

- For the complete process of building the sample after obtaining the code, see [CATLASS Quick Start](../../docs/en/1_Practice/01_quick_start.md#build-and-execution).
- When either `m` or `n` is less than or equal to 0, the program outputs `Invalid argument: require <parameter name> > 0, got "<original input>"` and exits with a non-zero exit code; the operator is not launched.
