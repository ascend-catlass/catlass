---
nav_order: 20
---

# Kernel 开发指南

Kernel 侧开发与调试实践，包括功能 / 性能调测工具的使用。

## 核心概念

子目录总览：[核心概念](core_concepts/index.md)

| 文档 | 范围 |
|------|------|
| [语法约束](core_concepts/syntax_guide.md) | `@tla.kernel` 内允许的 Python 写法与限制。 |
| [控制流](core_concepts/control_flow.md) | Python staging 与运行时控制流的边界。 |
| [同步使用指南](core_concepts/sync.md) | 何时需要同步、flag / cross_flag / mutex / barrier 的选择与常见错误。 |
| [Layout](core_concepts/layout.md) | 静态 / 动态 layout 的含义与 kernel 侧编程。 |
| [RegTensor](core_concepts/reg_tensor.md) | 向量寄存器与复数 1 VL、2 VL 数据布局。 |
| [Tensor 接入](core_concepts/tensor_binding.md) | Host 侧 `from_dlpack` / `make_fake_tensor`。 |
| [编译与启动](core_concepts/compile_and_launch.md) | 编译样本、缓存、重复启动与 stream。 |
| [结构化 Kernel 参数](core_concepts/structured_arguments.md) | tuple/list、结构化对象、静态字段与自定义 adapter 的传参方式。 |
| [环境变量](core_concepts/env_vars.md) | `CATLASS_DSL_*` 及相关环境变量。 |
| [Kernel 入口 SoC 状态初始化](core_concepts/soc_state_init.md) | 入口自动初始化的状态清单、效果与出口恢复。 |

另见 API 目录：[程序生命周期参考](../api/runtime/index.md)（Host 侧 `@tla.kernel`、`tla.compile` / 启动、Host tensor）。

## 调试与优化

子目录总览：[调试与优化](evaluation/index.md)

| 文档 | 范围 |
|------|------|
| [调试打印](evaluation/print.md) | kernel 内 `tla.print` 调试标量、格式化字符串与 Tensor。 |
| [性能分析工具](evaluation/performance_tools.md) | msProf 单算子性能分析与 Profiling 整网性能分析。 |
