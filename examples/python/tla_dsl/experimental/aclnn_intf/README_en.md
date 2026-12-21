# Integrating CATLASS Python with ACLNN

This example replaces device binary generation in an msopgen project with CATLASS Python compilation while retaining CANN Host registration, ACLNN API generation, binary indexing, and operator packaging. The build invokes `tla.compile`; a C++ program calls the generated ACLNN API at runtime.

[中文](README.md)

## Supported configuration

This example has been verified on Ascend 950PR with CANN 9.2.0, using architecture identifier `3510`. The operator is named `CatlassPythonBasicMatmul` and supports contiguous row-major ND matrices with `A[M,K] * B[K,N] -> C[M,N]`. Inputs and output are FP16 with FP32 accumulation. The Host writes M, N, and K into Tiling for every call; changing shapes does not require recompilation. M, N, and K must be positive integers, and each dimension must not exceed 2147483647.

The kernel body references `tla/kernel/basic_mmad/basic_matmul.py`; only the entry takes ACLNN's Int64 addresses and reads M, N, and K from tiling. The operator uses one TilingKey and no user workspace.

Transposes, batched matrix multiplication, empty matrices, dynamic GM tensor entry arguments, MIX kernels, hidden debug arguments, and Debug builds are outside this adapter's scope.

## Code organization

This is a complete, directly buildable msopgen project. Its CMake integration ships with the project and does not rely on any directory installed by the CATLASS Python package:

| File | Responsibility |
| --- | --- |
| [catlass_python_basic_matmul.json](catlass_python_basic_matmul.json) | msopgen operator prototype. |
| [CMakeLists.txt](CMakeLists.txt) | Includes the project-local `CatlassAclnn` and declares the operator. |
| [op_kernel/catlass_python_basic_matmul.py](op_kernel/catlass_python_basic_matmul.py) | CATLASS Python MatMul taking Int64 addresses at the entry. |
| [op_host/catlass_python_basic_matmul.cpp](op_host/catlass_python_basic_matmul.cpp) | Host registration, input/output shape validation, output inference, runtime M/N/K, and core count selection. |
| [runner/run_catlass_python_basic_matmul.cpp](runner/run_catlass_python_basic_matmul.cpp) | C++ ACLNN two-stage invocation, multi-shape CPU reference comparison, output guards, and invalid-shape checks. |

CMake integration components carried by the project:

| Path | Responsibility |
| --- | --- |
| `cmake/CatlassAclnn.cmake` | Provides `catlass_aclnn_enable()`, replacing the device generation target while preserving CANN target names, dependencies, and global registration. |
| `cmake/compile_kernel.py` | Auxiliary script invoked by the module: calls `tla.compile`, checks the ABI, and generates the device ELF and CANN kernel JSON. It is not a module of the `catlass` package. |

[op_kernel/catlass_python_basic_matmul.cpp](op_kernel/catlass_python_basic_matmul.cpp) is a placeholder for CANN's source-file mapping. Its `#error` prevents accidental use of the Ascend C device compilation path; the Python file contains the device implementation.

## Integrating your own operator project

In an msopgen project, device binary generation runs through the Ascend C compiler by default. To use CATLASS Python, copy `CatlassAclnn.cmake` and `compile_kernel.py` from this project's `cmake/` into your own project, then add the following to the top-level `CMakeLists.txt` after `find_package(ASC REQUIRED)`:

```cmake
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(CatlassAclnn)
catlass_aclnn_enable(
    OP_TYPE      CatlassPythonBasicMatmul
    KERNEL       ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/catlass_python_basic_matmul.py
    FUNCTION     catlass_python_basic_matmul_1
    TILING_BYTES 12
    SAMPLES      address address address address address
)
```

Arguments:

| Argument | Meaning |
| --- | --- |
| `OP_TYPE` | Operator name, matching the Host registration. |
| `KERNEL` | Path to the kernel source file. |
| `FUNCTION` | Entry kernel function name. |
| `TILING_BYTES` | Size in bytes of the Host Tiling structure. |
| `SAMPLES` | Entry argument samples, described below. |
| `TILING_KEY` | Optional TilingKey, default `1`. |
| `NPU_ARCH` | Optional architecture identifier, default `3510`. |

`SAMPLES` describes the order and type of the entry arguments:

- `address`: one 8-byte address argument, rebuilt into a pointer with `make_ptr` inside the kernel, matching the tensor addresses ACLNN passes.
- `tensor:<dtype>:<shape>:<stride>`: one typed GM tensor sample, with `x`-separated shape and stride, for example `tensor:Float16:32x32:32x1`.

The operator project still provides its own kernel, Host registration, and Tiling. `ENABLE_BINARY_PACKAGE` must be `True` and `ENABLE_SOURCE_PACKAGE` must be `False`, because there is no Ascend C source to publish for the device code.

## Build, install, and run

The build requires CMake 3.19 or later, a C++ compiler, the CANN toolkit, and an importable CATLASS Python package. Device compilation uses the in-process hivmc entry and still needs CANN's `bisheng`; see the [quick start guide](../../../../../python/tla_dsl/docs/en/quick_start.md) for CATLASS Python installation.

Run the following commands from the CATLASS repository root. Adjust the CANN path in the first command to the installation location. The build's `python3` must be able to import CATLASS Python.

```bash
source /usr/local/Ascend/cann/set_env.sh
example=examples/python/tla_dsl/experimental/aclnn_intf
bash "$example/build.sh"
install_root="$PWD/$example/build_out/local_opp"
bash "$example/build_out/custom_opp_ubuntu_$(uname -m).run" --install-path="$install_root" --quiet
source "$install_root/vendors/catlass_python/bin/set_env.bash"
cmake -S "$example/runner" -B "$example/runner/build_out" \
    -DCUSTOM_OPP_PATH="$install_root/vendors/catlass_python"
cmake --build "$example/runner/build_out" --parallel 4
"$example/runner/build_out/run_catlass_python_basic_matmul" 0
"$example/runner/build_out/run_catlass_python_basic_matmul" 0 48 80 49
"$example/runner/build_out/run_catlass_python_basic_matmul" 0 --reject-shape
```

The arguments to `run_catlass_python_basic_matmul` are `Device ID [M N K | --reject-shape]`. Without M, N, and K, it tests eight shapes: `(32,32,32)`, `(16,16,16)`, `(1,1,1)`, `(64,96,128)`, `(17,19,23)`, `(33,65,47)`, `(37,11,67)`, and `(257,193,129)`, with three different sets of random inputs per shape. M, N, and K can also be specified directly. Each output element must satisfy `abs(actual - expected) <= 0.002 + 0.002 * abs(expected)`, where the reference is CPU FP32 matrix multiplication converted to FP16. This threshold is defined in the caller for this example's numerical validation.

The default positive suite prints 24 lines containing `Compare success` and checks that the 512-byte guards before and after the output buffer remain intact. `--reject-shape` checks mismatched K dimensions, a rank-3 input, and an incorrect output shape. It should print three lines containing `Rejected` with exit code 0. If an invalid shape is unexpectedly accepted, the validation program exits with a nonzero code.

The build script reuses `build_out`; CATLASS's content cache handles device compilation. The operator package is installed in an isolated `local_opp` directory. Load both the CANN environment and the package's `set_env.bash` before running.

## Binary and argument contract

The CATLASS entrypoint is `catlass_python_basic_matmul_1`, corresponding to Host TilingKey `1`. The compilation driver checks five 8-byte signed integer arguments ordered as `a, b, c, workspace, tiling`, at byte offsets 0, 8, 16, 24, and 32, totaling 40 bytes, matching the address layout ACLNN passes. The workspace address is present but unused. The tiling address points to three consecutive Int32 fields containing M, N, and K.

All five kernel parameters are declared as `tla.Int64` and receive the addresses passed by ACLNN. Inside the kernel, `tla.make_ptr` rebuilds GM pointers and `tla.make_tensor` constructs matrix views, so shape and stride are not launch arguments. The compilation driver uses `tla.Int64(0)` samples and does not require device memory.

Int64 addresses are used instead of `tla.Pointer` entry parameters because CATLASS Python currently has no compile-time type sample for `tla.make_ptr`: a Host `make_ptr` result cannot be passed to `tla.compile`, and a raw-pointer entry is not recognized by native ABI collection. Int64 has the same 8-byte width as a pointer, so the argument layout and device behavior are equivalent, and no CATLASS Python package change is required. Runtime M, N, and K are read through the tiling address; varying the internal view dimensions does not add entry arguments.

CANN's `opParaSize` has a different meaning from the argument-buffer size above. Following the ordinary Tiling path in CANN 9.2.0, this example uses `sizeof(CatlassPythonBasicMatmulTilingData) + 8`, or 20 bytes. Host `static_assert` checks fix the structure size at 12 bytes and verify the field offsets. Changes to the Tiling structure must also update the compilation driver.

The driver exports the device ELF as `CatlassPythonBasicMatmul_<hash>.o`, generates its companion JSON, and invokes the installed CANN OPC post-compilation class to produce `supportInfo` and matching keys. CATLASS's compilation-cache manifest is not used as CANN JSON. CANN then fills in missing simplified keys, generates binary lookup indexes, and collects the operator package.

## Build adapter boundary

The adapter redefines CANN's internal `simple_kernel_compile` function after `find_package(ASC)`. This is not a stable CANN compiler plugin interface. The adapter follows the argument, target, and indexing conventions of CANN 9.2.0 and requires revalidation when upgrading CANN.

`ENABLE_BINARY_PACKAGE=True` and `ENABLE_SOURCE_PACKAGE=False` publish device binaries. The C++ caller uses `aclnnCatlassPythonBasicMatmulGetWorkspaceSize` and `aclnnCatlassPythonBasicMatmul` without invoking CATLASS Python compilation or launch interfaces.

## References

- [Build and deployment flow](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/latest/programug/Ascendcopdevg/docs/en/guide/programming_guide/advanced_programming/aclnn_operator_development/compilation_and_deployment/basic_process.md).
- [msobjdump](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/latest/programug/Ascendcopdevg/docs/en/guide/programming_guide/appendix/msobjdump_tool.md).
