---
nav_order: 0
---

# CATLASS Python Documentation

## Documentation index

| Document | Scope |
|----------|-------|
| [Quick Start](quick_start.md) | Install CATLASS Python and run the first operator |
| [Kernel Development Guide](kernel_development/index.md) | Write and debug kernels: [Core Concepts](kernel_development/core_concepts/index.md), [Debugging and Optimization](kernel_development/evaluation/index.md) |
| [Framework Development Guide](dsl_development/index.md) | Source build and capability extension: [Environment Preparation and Build](dsl_development/build_guide/index.md), [Feature Development](dsl_development/feature_development/index.md), [Advanced](dsl_development/advanced/index.md) |
| [API documentation](api/index.md) | Look up APIs: [API Quick Reference](api/quick_reference.md), [Language Reference](api/language/index.md), [Program Lifecycle Reference](api/runtime/index.md); documentation maintenance: [API Documentation Generation](api/generate_api_docs.md) |

For a development reading order, see [Reading path](#reading-path).

The English Language / Program Lifecycle reference is generated from English docstrings; the Chinese pages are maintained manually and should be updated when the English source changes.

---

## Reading path

| Path | Audience |
|------|----------|
| [A. Operator development](#a-operator-development) | Write and debug operators with CATLASS Python |
| [B. Framework extension](#b-framework-extension) | Build from source, extend, or contribute to CATLASS Python |

### A. Operator development

#### A1. Install and verify

| Document | Notes |
|----------|-------|
| [Quick Start](quick_start.md) | Install CATLASS Python and run the minimal in-page matmul |
| [basic_mmad sample](../../../../examples/python/tla_dsl/tla/kernel/matmul/basic_mmad/README.md) | Run the minimal end-to-end matmul in the repository to verify the environment and toolchain |

If pip is unavailable, you need to follow an unpublished mainline, or you must validate changes under `python/tla_dsl`, complete [B1. Environment and build](#b1-environment-and-build) first.

#### A2. Kernel core concepts

| Document | Notes |
|----------|-------|
| [Syntax Constraints](kernel_development/core_concepts/syntax_guide.md) | Before editing a kernel, confirm which Python constructs can map to NPU instructions |
| [Control Flow](kernel_development/core_concepts/control_flow.md) | Write compile-time and runtime branches / loops, and `@tla.jit` helpers |
| [Layout](kernel_development/core_concepts/layout.md) | Decide whether shape / stride is fixed at compile time or filled at launch |
| [Tensor Binding](kernel_development/core_concepts/tensor_binding.md) | Convert framework tensors into `tla.Tensor` values for compile and launch |
| [Compilation and Launch](kernel_development/core_concepts/compile_and_launch.md) | Compile on the host, reuse the cache, and relaunch |
| [Synchronization Guide](kernel_development/core_concepts/sync.md) | Synchronize pipes explicitly; missing sync can hang or corrupt results |
| [Scopes and Control Flow](api/language/scopes.md) | Organize compute inside cube / vector / `vec.func` regions |
| [Structured Kernel Arguments](kernel_development/core_concepts/structured_arguments.md) | Read when passing tuple / dataclass composite arguments (as needed) |
| [Environment Variables](kernel_development/core_concepts/env_vars.md) | Read when adjusting cache, logging, or other compile/runtime behavior (as needed) |
| [Kernel-Entry SoC State Initialization](kernel_development/core_concepts/soc_state_init.md) | Read when you need to know which hardware state the entry rewrites automatically (as needed) |

#### A3. APIs and samples

| Document | Notes |
|----------|-------|
| [API Quick Reference](api/quick_reference.md) | Quickly choose APIs by task and execution context while coding |
| [Language Reference](api/language/index.md) | Look up full semantics and constraints for in-kernel APIs |
| [Kernel Entry and Language Boundary](api/runtime/kernel_entry.md) | Look up host-side kernel / jit / extern entry and dataclass packing contracts |
| [Compile and Launch](api/runtime/compile_launch.md) | Look up host-side compile, launch, and IR-dump API contracts |
| [Host Tensor Binding](api/runtime/host_tensor.md) | Look up host-side tensor creation, buffer binding, and dynamic-layout marking contracts |
| [tla/kernel operator samples](../../../../examples/python/tla_dsl/tla/kernel/README.md) | Compare complete implementations by operator type |
| [dsl_tutorials](../../../../examples/python/tla_dsl/dsl_tutorials/README.md) | Compare usage by language feature or instruction category |

#### A4. Functional debug and performance analysis

| Document | Notes |
|----------|-------|
| [Print Debugging](kernel_development/evaluation/print.md) | Prefer in-kernel printing when diagnosing functional issues |
| [Performance Analysis Tools](kernel_development/evaluation/performance_tools.md) | Read when measuring single-operator latency or whole-network performance (as needed) |

### B. Framework extension

#### B1. Environment and build

| Document | Notes |
|----------|-------|
| [Environment Preparation](dsl_development/build_guide/environment.md) | Verify that software and hardware dependencies meet the requirements before a source build |
| [Conda Installation](dsl_development/build_guide/conda.md) | Create a local development environment from the repository env file (choose Conda or Docker) |
| [Docker Installation](dsl_development/build_guide/docker.md) | Obtain an image that includes all development dependencies (choose Conda or Docker) |
| [Building AscendNPU-IR](dsl_development/build_guide/ascend_npu_ir.md) | Build AscendNPU-IR yourself (as needed) |
| [Building CATLASS Python](dsl_development/build_guide/build.md) | Build CATLASS Python and check the artifacts |
| [Running Test Cases](dsl_development/build_guide/testing.md) | Confirm the build with pytest, lit, and end-to-end tests |

#### B2. Feature and toolchain extension

| Document | Notes |
|----------|-------|
| [bc Backend Integration](dsl_development/feature_development/bc_backend_integration.md) | Read when learning or extending LLVM bitcode (bc) backend integration |
| [AutoSync Design](dsl_development/feature_development/auto_sync_design.md) | Read when designing or extending automatic synchronization |
| [Structured Arguments Design](dsl_development/feature_development/structured_arguments.md) | Read when changing the argument tree, device-side reconstruction, Dynamic-GM ABI, or compile-artifact binding |
| [Manual CMake Build](dsl_development/advanced/manual_cmake_build.md) | Read when debugging mlir CMake or compiler regressions in isolation (as needed) |
| [API Documentation Generation](api/generate_api_docs.md) | Read when regenerating reference docs after English docstring changes (as needed) |
