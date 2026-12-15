---
nav_order: 30
---

# 框架开发指南

本目录面向需要从源码配置构建环境、自行构建并深入开发 CATLASS Python 的开发者。

## 环境准备与构建

子目录总览：[环境准备与构建](build_guide/index.md)

| 文档 | 范围 |
|------|------|
| [环境准备](build_guide/environment.md) | 环境要求总表、依赖软件与环境检查。 |
| [Conda 安装](build_guide/conda.md) | 使用仓库 `environment.yml` 创建开发环境（不含 CANN 与 AscendNPU-IR）。 |
| [Docker 安装](build_guide/docker.md) | 使用仓库 `Dockerfile` 构建开发镜像，包含全部开发依赖。 |
| [构建 AscendNPU-IR](build_guide/ascend_npu_ir.md) | 手动构建 Python 所依赖的 AscendNPU-IR。 |
| [构建 CATLASS Python](build_guide/build.md) | `./build.sh` 构建（Development / Release 模式）、产物检查。 |
| [运行测试用例](build_guide/testing.md) | pytest、lit test 与端到端验证。 |

## 特性开发

面向框架与工具链扩展，非算子编写。

子目录总览：[特性开发](feature_development/index.md)

| 文档 | 范围 |
|------|------|
| [bc 后端集成](feature_development/bc_backend_integration.md) | 以 `tla.copy` 为例，介绍通过 bc 复用 C++ 库接入整个 Python 后端的机制。 |
| [AutoSync 设计](feature_development/auto_sync_design.md) | 介绍 `auto_sync="v0"` 的能力边界、编译链路、资源分析、mutex 插入和扩展约束。 |
| [结构化参数设计](feature_development/structured_arguments.md) | 参数树、设备侧重建、Dynamic-GM ABI 和编译产物绑定。 |

## 进阶

子目录总览：[进阶](advanced/index.md)

| 文档 | 范围 |
|------|------|
| [手动 CMake 构建](advanced/manual_cmake_build.md) | 直接配置 `csrc/mlir`，调试 CMake 选项或单独运行编译器回归测试。 |
