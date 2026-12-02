---
nav_order: 20
---

# Building a Development Environment with Conda

Using Conda to build a development environment does not include the following:

- CANN Toolkit
- AscendNPU-IR
- torch/torch_npu

## Creating the Environment

```bash
# Replace /path/to/catlass with the actual path of the CATLASS repository you cloned
cd /path/to/catlass/python/tla_dsl
conda env create -f environment.yml
conda activate ascend-catlass-dsl
```

`environment.yml` already installs Python, CMake, Ninja, Clang, lld, lit, and the project development dependencies, so `requirements.txt` does not need to be installed separately.

Confirm the tool versions:

```bash
python --version
cmake --version
ninja --version
clang --version
clang++ --version
lit --version
```

## Loading CANN

```bash
source /path/to/cann/set_env.sh
test -n "${ASCEND_HOME_PATH}"
```

## Building AscendNPU-IR

Generate the required artifacts as described in [Building AscendNPU-IR](ascend_npu_ir.md), and set:

```bash
export CATLASS_DSL_PREBUILT_ASCENDNPU_IR="/path/to/catlass/python/tla_dsl/3rdparty/AscendNPU-IR"
```

## Installing torch/torch_npu

PyTorch no longer publishes packages through the official conda channel, so installing it manually with pip is recommended. See [PyTorch Ascend Installation and Deployment](https://www.hiascend.com/developer/software/ai-frameworks/pytorch/download), and select and install the TorchNPU version that matches your CANN version.
