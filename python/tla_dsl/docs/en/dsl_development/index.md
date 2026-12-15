---
nav_order: 30
---

# Framework Development Guide

This directory is for developers who need to configure a build environment from source, build CATLASS Python themselves, and work on it in depth.

## Environment Preparation and Build

Directory overview: [Environment Preparation and Build](build_guide/index.md)

| Document | Scope |
|----------|-------|
| [Environment Preparation](build_guide/environment.md) | Overall environment requirements, dependency software, and environment checks. |
| [Conda Installation](build_guide/conda.md) | Create a development environment with the repository `environment.yml` (does not include CANN or AscendNPU-IR). |
| [Docker Installation](build_guide/docker.md) | Build a development image with the repository `Dockerfile`, including all development dependencies. |
| [Building AscendNPU-IR](build_guide/ascend_npu_ir.md) | Manually build the AscendNPU-IR that CATLASS Python depends on. |
| [Building CATLASS Python](build_guide/build.md) | `./build.sh` build (Development / Release mode) and artifact checks. |
| [Running Test Cases](build_guide/testing.md) | pytest, lit test, and end-to-end verification. |

## Feature Development

For framework and toolchain extension, not for writing operators.

Directory overview: [Feature Development](feature_development/index.md)

| Document | Scope |
|----------|-------|
| [bc Backend Integration](feature_development/bc_backend_integration.md) | Using `tla.copy` as an example, explains the mechanism for integrating the whole CATLASS Python backend through bc reuse of the C++ library. |
| [AutoSync Design](feature_development/auto_sync_design.md) | Describes the capability boundaries, compilation pipeline, resource analysis, mutex insertion, and extension constraints of `auto_sync="v0"`. |
| [Structured Arguments Design](feature_development/structured_arguments.md) | Argument tree, device-side reconstruction, Dynamic-GM ABI, and compile artifact binding. |

## Advanced

Directory overview: [Advanced](advanced/index.md)

| Document | Scope |
|----------|-------|
| [Manual CMake Build](advanced/manual_cmake_build.md) | Configure `csrc/mlir` directly to debug CMake options or run compiler regression tests separately. |
