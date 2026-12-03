---
nav_order: 50
---

# Environment Variables

This document describes the environment variables that can be set when running and compiling CATLASS Python.

## Boolean Environment Variables

Values for Boolean environment variables are case-insensitive.

- Enabled: `1`, `true`, `yes`, `on`.
- Disabled: `0`, `false`, `no`, `off`.

`$repo_root` denotes the CATLASS repository root.

## Compiling and Running

### `CATLASS_DSL_CACHE`

Controls whether the compilation cache is enabled. When enabled, compilation results can be reused under the same configuration.

- Optional
- Default: `1`
- Values:
  - `1`: Enable the compilation cache.
  - `0`: Disable the compilation cache and recompile each time.

### `CATLASS_DSL_CACHE_DIR`

Specifies the compilation cache directory. When caching is disabled, this directory is not used to retain compilation artifacts.

- Optional
- If`XDG_CACHE_HOME` is nonempty, default directory is `$XDG_CACHE_HOME/catlass`
- If`XDG_CACHE_HOME` is empty, default directory is `$HOME/.cache/catlass`

### `CATLASS_DSL_FORCE_RECOMPILE`

Controls whether to ignore the existing compilation cache and force recompilation.

- Optional
- Default: `0`
- Values:
  - `0`: Use the compilation cache as usual.
  - `1`: Force recompilation.

### `CATLASS_DSL_PRINT_IR`

Controls whether to print the intermediate representation (IR) during compilation to diagnose compilation issues.

- Optional
- Default: `0`
- Values:
  - `0`: Disable IR printing.
  - `1`: Enable IR printing.

### `CATLASS_DSL_KEEP`

Selects the compilation artifacts to also export to `CATLASS_DSL_DUMP_DIR` after a successful compilation.

- Optional
- Default: empty (no extra compilation artifacts are exported).
- Values:
  - `tla-ir`: Frontend TLA IR (`<kernel>.tlair.mlir`).
  - `tla-passes`: IR for each pass in the TLA pipeline (`<kernel>.tla-passes.mlir`). This option automatically enables `CATLASS_DSL_PRINT_IR`.
  - `hivmc-input`: MLIR passed to `hivmc-a5` (`<kernel>.mlir`).
  - `kernel`: Device-side compilation artifact (`.o`).
  - `all`: Export all of the above artifacts.

Separate multiple values with commas, as in `tla-ir,kernel`.

### `CATLASS_DSL_DUMP_DIR`

Specifies the export directory for artifacts selected by `CATLASS_DSL_KEEP`.

- Optional
- Default: the current working directory.

CATLASS resolves this directory only when `CATLASS_DSL_KEEP` selects artifacts and creates it if it does not exist.

### `CATLASS_DSL_NPU_DEVICE`

Specifies the NPU device number to use at runtime.

- Optional
- Default: `0`
- Values: A non-negative integer such as `0` or `1`.

When `torch` and `torch_npu` are loaded and the current PyTorch NPU device is available, CATLASS uses that device and ignores this variable.

### `CATLASS_NPU_ARCH`

Specifies the NPU architecture for CATLASS Python.

- Optional
- Default: `3510`

`_NPU_ARCH_TO_TARGET` supports only the architecture identifier `3510`.

## Diagnostics

### `CATLASS_DSL_VERBOSE_ERRORS`

Controls whether to output detailed frontend error diagnostics.

- Optional
- Default: `0`
- Values:
  - `0`: Disable detailed error diagnostics.
  - `1`: Enable detailed error diagnostics.

## Build Environment

### `CATLASS_DSL_PREBUILT_ASCENDNPU_IR`

Specifies the source root of a built AscendNPU-IR tree. `build.sh` uses this directory and its `build/install` subdirectory as fallback candidates for the source and installation directories, respectively.

- Optional
- The default source and installation directories are resolved separately in the following order:
  - Source directory: first the value supplied in `CATLASS_DSL_ASCENDNPU_IR_ROOT`, then `$repo_root/python/tla_dsl/3rdparty/AscendNPU-IR`.
  - Installation directory: first the value supplied in `CATLASS_DSL_ASCENDNPU_IR_INSTALL_DIR`, then `$repo_root/python/tla_dsl/3rdparty/AscendNPU-IR/build/install`.

The script skips missing values and paths that fail validation. The build exits with an error if either directory cannot be resolved.

### `CATLASS_INCLUDE_DIR`

Specifies the CATLASS header directory to use for the build. `setup.py` passes the specified path to CMake.

- Optional
- Default: `$repo_root/include/`

### `CATLASS_DSL_ASCENDNPU_IR_ROOT`

Specifies the AscendNPU-IR source root used to build CATLASS Python.

- Optional
- The default directory is selected in the following order:
  - `$repo_root/python/tla_dsl/3rdparty/AscendNPU-IR`.
  - `$CATLASS_DSL_PREBUILT_ASCENDNPU_IR`.

`build.sh` checks the candidates in order and selects the first directory containing the `third-party/llvm-project/mlir` subdirectory. If no candidate meets this condition, the script exits with an error.

### `CATLASS_DSL_ASCENDNPU_IR_INSTALL_DIR`

Specifies the directory containing the built and installed AscendNPU-IR artifacts used to build CATLASS Python.

- Optional
- The default directory is selected in the following order:
  - `$repo_root/python/tla_dsl/3rdparty/AscendNPU-IR/build/install`.
  - `$CATLASS_DSL_PREBUILT_ASCENDNPU_IR/build/install`.

`build.sh` checks the candidates in order and selects the first directory containing both files listed below. If no candidate meets this condition, the script exits with an error.

- `lib/cmake/mlir/MLIRConfig.cmake`
- `lib/cmake/llvm/LLVMConfig.cmake`

## Other Common Environment Variables

### `ASCEND_HOME_PATH`

Specifies the CANN toolkit installation path.

- Required when building CATLASS Python or compiling BC
- Optional when used only to locate `hivmc-a5`
- CATLASS locates `hivmc-a5` in the following order:
  - Search the directories in the current process's `PATH` in order and use the first executable named `hivmc-a5`.
  - Use `$ASCEND_HOME_PATH/bin/hivmc-a5`.
