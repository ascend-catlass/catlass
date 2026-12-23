---
nav_order: 20
---

# Kernel Development Guide

Kernel-side development and debugging practices, including the use of functional / performance debugging tools.

## Core Concepts

Directory overview: [Core Concepts](core_concepts/index.md)

| Document | Scope |
|----------|-------|
| [Syntax Constraints](core_concepts/syntax_guide.md) | Python constructs and restrictions allowed inside `@tla.kernel`. |
| [Control Flow](core_concepts/control_flow.md) | The boundary between Python staging and runtime control flow. |
| [Synchronization Guide](core_concepts/sync.md) | When synchronization is required, choosing between flag / cross_flag / mutex / barrier, and common errors. |
| [Layout](core_concepts/layout.md) | The meaning of static / dynamic layout and kernel-side programming. |
| [RegTensor](core_concepts/reg_tensor.md) | Vector registers and complex data layout in 1 VL and 2 VL. |
| [Python Tensor Integration](core_concepts/tensor_binding.md) | Host-side `from_dlpack` / `make_fake_tensor`. |
| [Compile and Launch](core_concepts/compile_and_launch.md) | Compile samples, caching, repeated launch, and stream. |
| [Structured Kernel Arguments](core_concepts/structured_arguments.md) | How to pass tuple/list, structured objects, static fields, and custom adapters. |
| [Python Environment Variables](core_concepts/env_vars.md) | `CATLASS_DSL_*` and related environment variables. |
| [Kernel-Entry SoC State Initialization](core_concepts/soc_state_init.md) | Automatic entry-state checklist, effects, and exit restore. |

See also in the API directory: [Program Lifecycle Reference](../api/runtime/index.md) (Host-side `@tla.kernel`, `tla.compile` / launch, Host tensor).

## Debugging and Optimization

Directory overview: [Debugging and Optimization](evaluation/index.md)

| Document | Scope |
|----------|-------|
| [Print Debugging](evaluation/print.md) | `tla.print` inside a kernel to debug scalars, format strings, and tensors. |
| [Performance Analysis Tools](evaluation/performance_tools.md) | msProf single-operator performance analysis and Profiling whole-network performance analysis. |
