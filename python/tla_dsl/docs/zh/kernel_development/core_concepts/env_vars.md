---
nav_order: 50
---

# 环境变量

本文说明运行与编译 CATLASS Python 时可设置的环境变量。

## 布尔类型环境变量

布尔类型环境变量的取值不区分大小写：

- 开启：`1`、`true`、`yes`、`on`。
- 关闭：`0`、`false`、`no`、`off`。

下文用 `$repo_root` 表示 CATLASS 仓库根目录。

## 编译与运行

### `CATLASS_DSL_CACHE`

控制是否启用编译缓存。启用后，相同配置下可复用已有编译结果。

- 可选
- 默认值：`1`
- 取值：
  - `1`：启用编译缓存。
  - `0`：禁用编译缓存，每次重新编译。

### `CATLASS_DSL_CACHE_DIR`

指定编译缓存目录。禁用编译缓存时，该目录不用于长期保存编译产物。

- 可选
- 当`XDG_CACHE_HOME` 非空时，默认值为`$XDG_CACHE_HOME/catlass`
- 当`XDG_CACHE_HOME` 为空时，默认值为`$HOME/.cache/catlass`

### `CATLASS_DSL_FORCE_RECOMPILE`

控制是否忽略已有编译缓存，强制重新编译。

- 可选
- 默认值：`0`
- 取值：
  - `0`：正常使用编译缓存。
  - `1`：强制重新编译。

### `CATLASS_DSL_PRINT_IR`

控制是否打印编译过程中的中间表示（IR），用于诊断编译问题。

- 可选
- 默认值：`0`
- 取值：
  - `0`：不打印 IR。
  - `1`：打印 IR。

### `CATLASS_DSL_KEEP`

指定编译成功后需要额外导出至 `CATLASS_DSL_DUMP_DIR` 的编译产物。

- 可选
- 默认值：空，即不额外导出编译产物
- 取值：
  - `tla-ir`：前端 TLA IR（`<kernel>.tlair.mlir`）。
  - `tla-passes`：TLA 流水线中各 Pass 的 IR（`<kernel>.tla-passes.mlir`）。该选项自动开启 `CATLASS_DSL_PRINT_IR`。
  - `hivmc-input`：输入 hivmc-a5 的 MLIR（`<kernel>.mlir`）。
  - `kernel`：设备侧编译产物（`.o`）。
  - `all`：导出上述全部产物。

支持同时指定多项，以英文逗号分隔，例如 `tla-ir,kernel`。

### `CATLASS_DSL_DUMP_DIR`

指定 `CATLASS_DSL_KEEP` 所选编译产物的导出目录。

- 可选
- 默认值为当前工作目录。

仅在 `CATLASS_DSL_KEEP` 选中了编译产物时解析此目录。若目录不存在，则自动创建。

### `CATLASS_DSL_NPU_DEVICE`

指定运行时使用的 NPU 设备号。

- 可选
- 默认值：`0`
- 取值：非负整数，如 `0`、`1`。

若已加载可用的 `torch` 和 `torch_npu`，则优先使用 torch 当前设备，该变量不生效。

### `CATLASS_NPU_ARCH`

指定 CATLASS Python 使用的 NPU 架构。

- 可选
- 默认值：`3510`

说明：`_NPU_ARCH_TO_TARGET` 仅支持架构标识 `3510`。

## 诊断

### `CATLASS_DSL_VERBOSE_ERRORS`

控制是否输出详细的前端错误诊断信息。

- 可选
- 默认值：`0`
- 取值：
  - `0`：关闭详细错误诊断。
  - `1`：开启详细错误诊断。

## 构建环境

### `CATLASS_DSL_PREBUILT_ASCENDNPU_IR`

指定已构建的 AscendNPU-IR 源码根目录。`build.sh` 将该目录和其下的 `build/install` 分别用作源码目录和安装目录的备选路径。

- 可选
- 默认值按下列顺序自动选取：
  - 源码目录：先检查 `CATLASS_DSL_ASCENDNPU_IR_ROOT` 的传入值，再检查 `$repo_root/python/tla_dsl/3rdparty/AscendNPU-IR`。
  - 安装目录：先检查 `CATLASS_DSL_ASCENDNPU_IR_INSTALL_DIR` 的传入值，再检查 `$repo_root/python/tla_dsl/3rdparty/AscendNPU-IR/build/install`。

脚本跳过未传入或校验失败的路径。任一目录找不到有效路径时，构建报错退出。

### `CATLASS_INCLUDE_DIR`

指定构建时使用的 CATLASS 头文件目录。`setup.py` 将指定路径传递给 CMake。

- 可选
- 默认值：`$repo_root/include/`

### `CATLASS_DSL_ASCENDNPU_IR_ROOT`

指定构建 CATLASS Python 时使用的 AscendNPU-IR 源码根目录。

- 可选
- 默认值按下列顺序自动选取：
  - `$repo_root/python/tla_dsl/3rdparty/AscendNPU-IR`。
  - `$CATLASS_DSL_PREBUILT_ASCENDNPU_IR`。

`build.sh` 逐项检查候选目录，选取首个包含 `third-party/llvm-project/mlir` 子目录的目录。若所有候选均不满足条件，脚本报错退出。

### `CATLASS_DSL_ASCENDNPU_IR_INSTALL_DIR`

指定构建 CATLASS Python 时使用的 AscendNPU-IR 编译安装后的产物目录。

- 可选
- 默认值按下列顺序自动选取：
  - `$repo_root/python/tla_dsl/3rdparty/AscendNPU-IR/build/install`。
  - `$CATLASS_DSL_PREBUILT_ASCENDNPU_IR/build/install`。

`build.sh` 逐项检查候选目录，选取首个同时包含以下两个文件的目录。若所有候选均不满足条件，脚本报错退出。
- `lib/cmake/mlir/MLIRConfig.cmake`
- `lib/cmake/llvm/LLVMConfig.cmake`

## 其他常用环境变量

### `ASCEND_HOME_PATH`

指定 CANN toolkit 安装路径。

- 必选（构建 CATLASS Python 或编译 BC 时）
- 可选（仅用于定位 `hivmc-a5` 时）
- 定位 hivmc-a5 时，默认值按下列顺序自动选取：
  - 当前进程的 `PATH` 中各目录下的 `hivmc-a5`，按目录顺序采用第一个可执行文件。
  - `$ASCEND_HOME_PATH/bin/hivmc-a5`。
