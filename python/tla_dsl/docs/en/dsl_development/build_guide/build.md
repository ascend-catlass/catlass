---
nav_order: 50
---

# Building CATLASS Python

Unless otherwise noted, all commands are run in `/path/to/catlass/python/tla_dsl`, where `/path/to/catlass` is the root directory of the CATLASS repository you cloned.

## Development Mode Build (Development State)

```bash
cd /path/to/catlass/python/tla_dsl
./build.sh
# Force a clean and rebuild
./build.sh --clean
```

`build.sh` performs a Development mode build by default. The main steps are:

1. Check `ASCEND_HOME_PATH` and the AscendNPU-IR build artifacts.
2. Build the compiler and Python extension in `csrc/mlir/build`.
3. Install `ascend-catlass` in editable mode without reinstalling dependencies.

- `--clean` removes `build/`, `csrc/mlir/build/`, `dist/`, `*.egg-info`, `.pytest_cache/`, and `catlass/_mlir` before building.

After a successful build, check the key artifacts:

```bash
test -x csrc/mlir/build/tools/tla-compile/TlaCompile
test -n "$(find csrc/mlir/build/python/catlass -name '_tla_type_bridge_native*.so' -print -quit)"
python -c "from catlass import tla"
```

If the commands above exit with code `0`, the compiler and the Python extension are available. On a cold cache, `python -c "from catlass import tla"` may print BC template compilation logs to stderr. If BC prebuild fails, that import can still exit with code `0` and print `BC prebuild skipped` to stderr.

To confirm that the BC cache is ready, run:

```bash
python -m catlass.bc_compile
```

If that command exits with code `0`, the BC cache is available.

## Release Mode

```bash
./build.sh --release
ls dist/*.whl
```

Release mode generates a wheel in `dist/`.
