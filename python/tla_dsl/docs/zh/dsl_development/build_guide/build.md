---
nav_order: 50
---

# 构建 CATLASS Python

除特别说明外，命令均在 `/path/to/catlass/python/tla_dsl` 执行，其中 `/path/to/catlass` 需替换为你 clone 的 CATLASS 仓库根目录。

## Development 模式构建（开发态）

```bash
cd /path/to/catlass/python/tla_dsl
./build.sh
# 强制清理并重新构建
./build.sh --clean
```

`build.sh` 默认执行 Development 模式构建，主要步骤为：

1. 检查 `ASCEND_HOME_PATH` 和 AscendNPU-IR 构建产物。
2. 在 `csrc/mlir/build` 中构建编译器和 Python 扩展。
3. 以 editable 模式安装 `ascend-catlass`，且不重复安装依赖。

- `--clean` 会在构建前清除 `build/`、`csrc/mlir/build/`、`dist/`、`*.egg-info`、`.pytest_cache/` 和 `catlass/_mlir`。

构建成功后可检查关键产物：

```bash
test -x csrc/mlir/build/tools/tla-compile/TlaCompile
test -n "$(find csrc/mlir/build/python/catlass -name '_tla_type_bridge_native*.so' -print -quit)"
python -c "from catlass import tla"
```

以上命令退出码为 `0`，表示编译器和 Python 扩展可用。冷缓存时，`python -c "from catlass import tla"` 可能向 stderr 输出 BC 模板编译日志。BC 预编译失败时，该导入仍可能以退出码 `0` 结束，并在 stderr 打印 `BC prebuild skipped`。

确认 BC 缓存是否就绪，执行：

```bash
python -m catlass.bc_compile
```

该命令退出码为 `0`，表示 BC 缓存可用。

## Release 模式

```bash
./build.sh --release
ls dist/*.whl
```

Release 模式在 `dist/` 生成 wheel。
