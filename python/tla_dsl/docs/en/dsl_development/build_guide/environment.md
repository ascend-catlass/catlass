---
nav_order: 10
---

# Environment Preparation

This document describes the build environment requirements and environment check methods for CATLASS Python.

## Quickly Preparing the Build Environment

You can choose either of the following quick preparation methods:

- [Conda Installation](conda.md): create a development environment with the repository `environment.yml`
  - You must install CANN manually and [build AscendNPU-IR](ascend_npu_ir.md)
- [Docker Installation](docker.md): build a development image with Docker
  - Includes the complete development dependencies

The following sections list all required dependency software; choose an installation method based on your actual environment.

## Build Environment Requirements

CATLASS Python supports only Ascend 950PR&950DT series products.

| Component | Version or requirement |
| --- | --- |
| CANN | `>=9.2.0` |
| Python | `>=3.10,<3.14` |
| CMake | `>=3.28,<4.0` |
| Ninja | `>=1.12` |
| clang/lld | `>=10` (`19.1.7` recommended) |
| AscendNPU-IR | `stable@693abf31f3d88d13d30d9578fcf6513b90c0ee33` |
| cann-shmem | `1.9.0.post20261224` |
| numpy | `>=1.24,<3` |
| pybind11 | `2.13.6` |

- To run host-only test cases, you also need to install `pytest`.
- To run lit tests, you also need `lit` and a `FileCheck` that matches the LLVM toolchain. With Conda, `environment.yml` installs `lit`. `FileCheck` comes with the LLVM used to build AscendNPU-IR.
- To run end-to-end test cases, you also need to install `torch` and the matching `torch_npu`; see [PyTorch Ascend Installation and Deployment](https://www.hiascend.com/developer/software/ai-frameworks/pytorch/download).

## Environment Check

Basic environment check:

Run these checks from the CATLASS repository root.

```bash
python --version
clang --version
clang++ --version
ld.lld --version
cmake --version
ninja --version
test -n "${ASCEND_HOME_PATH}"
test -f "python/tla_dsl/3rdparty/AscendNPU-IR/build/install/lib/cmake/mlir/MLIRConfig.cmake" || \
  test -f "${CATLASS_DSL_PREBUILT_ASCENDNPU_IR}/build/install/lib/cmake/mlir/MLIRConfig.cmake"
python -c "import numpy"
```

Version checks print version information. The environment is ready when each check exits with code `0`.

Running end-to-end examples additionally requires:

```bash
npu-smi info
python -c "import torch; import torch_npu"
```

If NPU information is printed with no Python-related errors, the dependencies are ready.
