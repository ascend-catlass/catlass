# Trmm Example Readme

## Description

This example demonstrates TRMM (triangular matrix multiply) implemented with CATLASS GEMM kernel components:

- `side = 0`: `C = alpha * op(A) * B`, where `A` is the triangular matrix.
- `side = 1`: `C = alpha * A * op(B)`, where `B` is the triangular matrix.
- `uplo = 0` means lower triangular; `uplo = 1` means upper triangular.
- `trans = 0` means the triangular matrix is not transposed; `trans = 1` means it is transposed.

The example uses `float32` for inputs and outputs, with `diag = 0` (non-unit diagonal).

## Build

```bash
bash scripts/build.sh 76_trmm
```

## Run

Command format:

```bash
./output/bin/76_trmm m n side uplo trans diag alpha [device_id]
```

Examples:

```bash
./output/bin/76_trmm 256 512 0 0 0 0 1.0
./output/bin/76_trmm 512 256 1 1 1 0 1.0
```

The program constructs the triangular and dense matrices on the host, runs the NPU kernel, and compares the result against a CPU reference.
