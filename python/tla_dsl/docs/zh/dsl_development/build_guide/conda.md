---
nav_order: 20
---

# 使用 Conda 构建开发环境

使用 Conda 构建开发环境，不包括以下内容：

- CANN Toolkit
- AscendNPU-IR
- torch/torch_npu

## 创建环境

```bash
# /path/to/catlass 需替换为你 clone 的 CATLASS 仓库实际路径
cd /path/to/catlass/python/tla_dsl
conda env create -f environment.yml
conda activate ascend-catlass-dsl
```

`environment.yml` 已安装 Python、CMake、Ninja、Clang、lld、lit 和项目开发依赖，不需要再安装 `requirements.txt`。

确认工具版本：

```bash
python --version
cmake --version
ninja --version
clang --version
clang++ --version
lit --version
```

## 加载 CANN

```bash
source /path/to/cann/set_env.sh
test -n "${ASCEND_HOME_PATH}"
```

## 构建 AscendNPU-IR

按照 [AscendNPU-IR 构建](ascend_npu_ir.md)生成所需产物，并设置：

```bash
export CATLASS_DSL_PREBUILT_ASCENDNPU_IR="/path/to/catlass/python/tla_dsl/3rdparty/AscendNPU-IR"
```

## 安装 torch/torch_npu

由于 PyTorch 官方已不再通过 conda 官方渠道发布软件包，建议改用 pip 手动安装。可参考 [PyTorch Ascend 安装部署](https://www.hiascend.com/developer/software/ai-frameworks/pytorch/download)，选择并安装所需的、与当前 CANN 版本兼容的 TorchNPU 版本。
