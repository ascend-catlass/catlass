---
nav_order: 0
---

# CATLASS Python 文档

## 文档索引

| 文档 | 范围 |
|------|------|
| [快速开始](quick_start.md) | 安装 CATLASS Python 与运行首个算子 |
| [Kernel 开发指南](kernel_development/index.md) | 编写与调测 kernel：[核心概念](kernel_development/core_concepts/index.md)、[调试与优化](kernel_development/evaluation/index.md) |
| [框架开发指南](dsl_development/index.md) | 源码构建与能力扩展：[环境准备与构建](dsl_development/build_guide/index.md)、[特性开发](dsl_development/feature_development/index.md)、[进阶](dsl_development/advanced/index.md) |
| [API 文档](api/index.md) | 查阅接口：[API 速查](api/quick_reference.md)、[语言参考](api/language/index.md)、[程序生命周期参考](api/runtime/index.md)；维护文档见 [API 文档生成](api/generate_api_docs.md) |

开发顺序见 [阅读路径](#阅读路径)。

英文语言参考与程序生命周期参考由脚本从英文 docstring 生成；中文对应页为手工维护，英文变更后请同步更新。

---

## 阅读路径

| 路径 | 适用对象 |
|------|----------|
| [A. 算子开发](#a-算子开发) | 使用 CATLASS Python 编写与调测算子 |
| [B. 框架扩展](#b-框架扩展) | 从源码构建、扩展或贡献 CATLASS Python |

### A. 算子开发

#### A1. 安装与验证

| 文档 | 说明 |
|------|------|
| [快速开始](quick_start.md) | 安装 CATLASS Python，并运行文内最小 matmul |
| [basic_mmad 样例](../../../../examples/python/tla_dsl/tla/kernel/matmul/basic_mmad/README.md) | 跑通仓库最小端到端 matmul，复核环境与工具链 |

pip 不可用、需跟随未发布主线，或修改 `python/tla_dsl` 后验证时，先完成 [B1. 环境与构建](#b1-环境与构建)。

#### A2. Kernel 核心概念

| 文档 | 说明 |
|------|------|
| [语法约束](kernel_development/core_concepts/syntax_guide.md) | 改写 kernel 前，确认哪些 Python 写法可映射为 NPU 指令 |
| [控制流](kernel_development/core_concepts/control_flow.md) | 编写编译期与运行时分支、循环，以及 `@tla.jit` 辅助函数 |
| [Layout](kernel_development/core_concepts/layout.md) | 确定 shape / stride 在编译期固定，还是在 launch 时填入 |
| [Tensor 接入](kernel_development/core_concepts/tensor_binding.md) | 将框架张量转换为可供编译与启动的 `tla.Tensor` |
| [编译与启动](kernel_development/core_concepts/compile_and_launch.md) | 在 Host 侧完成编译、复用缓存并重复启动 |
| [同步使用指南](kernel_development/core_concepts/sync.md) | 在流水间显式同步；漏写会导致卡死或偶发错结果 |
| [作用域与控制流](api/language/scopes.md) | 在 cube / vector / `vec.func` 区域中组织计算 |
| [结构化 Kernel 参数](kernel_development/core_concepts/structured_arguments.md) | 传入 tuple / dataclass 等复合参数时阅读（按需） |
| [环境变量](kernel_development/core_concepts/env_vars.md) | 调整缓存、日志等编译与运行行为时阅读（按需） |
| [Kernel 入口 SoC 状态初始化](kernel_development/core_concepts/soc_state_init.md) | 需了解入口自动改写了哪些硬件状态时阅读（按需） |

#### A3. API 与样例对照

| 文档 | 说明 |
|------|------|
| [API 速查](api/quick_reference.md) | 写代码时按任务与执行上下文快速选型 |
| [语言参考](api/language/index.md) | 查阅 kernel 内接口的完整语义与约束 |
| [Kernel 入口与语言边界](api/runtime/kernel_entry.md) | 查阅 Host 侧 kernel / jit / extern 入口与 dataclass 打包契约 |
| [编译与启动](api/runtime/compile_launch.md) | 查阅 Host 侧编译、启动与 IR dump 接口契约 |
| [Host Tensor 接入](api/runtime/host_tensor.md) | 查阅 Host Tensor 创建、缓冲绑定与动态 layout 标记契约 |
| [tla/kernel 算子样例](../../../../examples/python/tla_dsl/tla/kernel/README.md) | 按算子类型对照完整实现 |
| [dsl_tutorials 教学示例](../../../../examples/python/tla_dsl/dsl_tutorials/README.md) | 按语言特性或指令类别对照用法 |

#### A4. 功能调试与性能分析

| 文档 | 说明 |
|------|------|
| [调试打印](kernel_development/evaluation/print.md) | 功能异常时，优先在 kernel 内打印定位 |
| [性能分析工具](kernel_development/evaluation/performance_tools.md) | 量化单算子时延或整网性能时阅读（按需） |

### B. 框架扩展

#### B1. 环境与构建

| 文档 | 说明 |
|------|------|
| [环境准备](dsl_development/build_guide/environment.md) | 源码构建前核对软硬件依赖是否满足要求 |
| [Conda 安装](dsl_development/build_guide/conda.md) | 用仓库环境文件搭建本地开发环境（与 Docker 二选一） |
| [Docker 安装](dsl_development/build_guide/docker.md) | 获取包含全部开发依赖的镜像（与 Conda 二选一） |
| [构建 AscendNPU-IR](dsl_development/build_guide/ascend_npu_ir.md) | 自行构建 AscendNPU-IR（按需） |
| [构建 CATLASS Python](dsl_development/build_guide/build.md) | 编译 CATLASS Python 并检查产物 |
| [运行测试用例](dsl_development/build_guide/testing.md) | 用 pytest、lit 与端到端测试确认构建可用 |

#### B2. 特性与工具链扩展

| 文档 | 说明 |
|------|------|
| [bc 后端集成](dsl_development/feature_development/bc_backend_integration.md) | 了解或扩展 LLVM bitcode（bc）后端接入时阅读 |
| [AutoSync 设计](dsl_development/feature_development/auto_sync_design.md) | 设计或扩展自动同步能力时阅读 |
| [结构化参数设计](dsl_development/feature_development/structured_arguments.md) | 改参数树、设备侧重建、Dynamic-GM ABI 或编译产物绑定时阅读 |
| [手动 CMake 构建](dsl_development/advanced/manual_cmake_build.md) | 单独调试 mlir CMake 或编译器回归时阅读（按需） |
| [API 文档生成](api/generate_api_docs.md) | 英文 docstring 变更后需重生成参考文档时阅读（按需） |
