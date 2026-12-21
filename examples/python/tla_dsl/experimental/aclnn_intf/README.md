# CATLASS Python 接入 ACLNN

本示例将 msopgen 工程的设备二进制生成步骤替换为 CATLASS Python 编译，保留 CANN 的 Host 注册、ACLNN 接口生成、二进制索引和算子包构建流程。构建时调用 `tla.compile`，运行时由 C++ 程序调用生成的 ACLNN 接口。

[English](README_en.md)

## 支持范围

本示例已在 Ascend 950PR、CANN 9.2.0 上验证，使用架构编号 `3510`。算子名为 `CatlassPythonBasicMatmul`，支持连续行主序、ND 格式的二维矩阵乘 `A[M,K] * B[K,N] -> C[M,N]`；输入输出均为 FP16，使用 FP32 累加。M、N、K 由 Host 在每次调用时写入 Tiling，无需按形状重新编译。M、N、K 均为正整数，每个维度不超过 2147483647。

kernel 主体引用 `tla/kernel/basic_mmad/basic_matmul.py`，仅将入口替换为 ACLNN 的 Int64 地址并从 tiling 读取 M、N、K。整个算子使用一个 TilingKey，无用户 workspace。

转置、批量矩阵乘、空矩阵、动态 GM tensor 入口、MIX kernel、隐藏调试参数和 Debug 构建未接入此适配层。

## 代码组织

本工程是可直接构建的完整 msopgen 工程，CMake 集成组件随工程提供，不依赖已安装的 CATLASS Python 包目录：

| 文件 | 职责 |
| --- | --- |
| [catlass_python_basic_matmul.json](catlass_python_basic_matmul.json) | msopgen 算子原型。 |
| [CMakeLists.txt](CMakeLists.txt) | 引入工程内的 `CatlassAclnn` 并声明算子。 |
| [op_kernel/catlass_python_basic_matmul.py](op_kernel/catlass_python_basic_matmul.py) | 以 Int64 地址为入口的 CATLASS Python MatMul。 |
| [op_host/catlass_python_basic_matmul.cpp](op_host/catlass_python_basic_matmul.cpp) | Host 注册、输入输出形状校验、输出推导、运行时 M/N/K 和核数设置。 |
| [runner/run_catlass_python_basic_matmul.cpp](runner/run_catlass_python_basic_matmul.cpp) | C++ ACLNN 两阶段调用、多形状 CPU 参考比对、输出保护区和非法形状验证。 |

工程自带的 CMake 集成组件：

| 路径 | 职责 |
| --- | --- |
| `cmake/CatlassAclnn.cmake` | 提供 `catlass_aclnn_enable()`，替换设备生成目标并保留 CANN 的目标名称、依赖和全局登记。 |
| `cmake/compile_kernel.py` | 与 CMake 模块同目录的辅助脚本，由模块调用：执行 `tla.compile`，检查 ABI，生成设备 ELF 和 CANN kernel JSON。它不是 `catlass` Python 包的模块。 |

[op_kernel/catlass_python_basic_matmul.cpp](op_kernel/catlass_python_basic_matmul.cpp) 仅为 CANN 源文件映射占位。文件中的 `#error` 用于阻止误入 Ascend C 设备编译路径；实际设备实现位于 Python 文件。

## 接入自己的算子工程

在 msopgen 生成的工程中，设备二进制生成默认由 Ascend C 编译器完成。接入 CATLASS Python 时，将本工程 `cmake/` 下的 `CatlassAclnn.cmake` 与 `compile_kernel.py` 复制到自己的工程，再在顶层 `CMakeLists.txt` 的 `find_package(ASC REQUIRED)` 之后加入：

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

参数含义：

| 参数 | 说明 |
| --- | --- |
| `OP_TYPE` | 算子名，需与 Host 注册一致。 |
| `KERNEL` | kernel 源文件路径。 |
| `FUNCTION` | 入口 kernel 函数名。 |
| `TILING_BYTES` | Host Tiling 结构体大小（字节）。 |
| `SAMPLES` | 入口参数样例，见下。 |
| `TILING_KEY` | 可选，TilingKey，默认 `1`。 |
| `NPU_ARCH` | 可选，架构编号，默认 `3510`。 |

`SAMPLES` 描述入口参数的顺序与类型：

- `address`：一个 8 字节地址参数，kernel 内用 `make_ptr` 还原为指针，对应 ACLNN 传入的 tensor 地址。
- `tensor:<dtype>:<shape>:<stride>`：一个类型化 GM tensor 样例，形状与步长用 `x` 分隔，例如 `tensor:Float16:32x32:32x1`。

算子工程仍需自行提供 kernel、Host 注册与 Tiling。`ENABLE_BINARY_PACKAGE` 必须为 `True`，`ENABLE_SOURCE_PACKAGE` 必须为 `False`，因为设备代码不再有可发布的 Ascend C 源码。

## 构建、部署和运行

构建环境需要 CMake 3.19 或更高版本、C++ 编译器、CANN toolkit，以及可导入的 CATLASS Python 包。设备编译由进程内 hivmc 入口完成，仍需 CANN 中的 `bisheng`；CATLASS Python 安装方式见[快速开始](../../../../../python/tla_dsl/docs/zh/quick_start.md)。

以下命令均从 CATLASS 仓库根目录执行。第一条命令的 CANN 路径按安装位置替换；构建时使用的 `python3` 必须能导入 CATLASS Python。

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

`run_catlass_python_basic_matmul` 的参数为 `Device ID [M N K | --reject-shape]`。省略 M、N、K 时，执行 `(32,32,32)`、`(16,16,16)`、`(1,1,1)`、`(64,96,128)`、`(17,19,23)`、`(33,65,47)`、`(37,11,67)`、`(257,193,129)` 八组形状，每组使用三组不同的随机输入；也可直接指定 M、N、K。每个输出元素按 `abs(actual - expected) <= 0.002 + 0.002 * abs(expected)` 判断，参考值为 CPU FP32 矩阵乘结果转为 FP16。阈值用于本示例的数值验证，定义见调用程序。

默认正例输出包含 24 行 `Compare success`，同时检查输出缓冲区前后各 512 字节的保护区未被改写。`--reject-shape` 验证 K 不匹配、输入 rank 为 3 和输出形状错误的三种情况，预期输出包含三行 `Rejected`，退出码为 0。若非法形状被意外接受，验证程序以非零退出码结束。

构建脚本复用 `build_out`，设备编译由 CATLASS 内容缓存处理。算子包安装到独立的 `local_opp` 目录；CANN 环境和该包的 `set_env.bash` 都需要在运行前加载。

## 二进制与参数契约

CATLASS 编译入口为 `catlass_python_basic_matmul_1`，对应 Host 的 TilingKey `1`。编译驱动检查五个入口参数均为 8 字节有符号整数，按 `a, b, c, workspace, tiling` 排列，偏移为 0、8、16、24、32 字节，总计 40 字节，与 ACLNN 传入的地址布局一致。workspace 的地址保留但不使用；tiling 指向依次存储 M、N、K 的三个 Int32 字段。

五个 kernel 形参均声明为 `tla.Int64`，接收 ACLNN 传入的地址；kernel 内部用 `tla.make_ptr` 还原为 GM 指针，再用 `tla.make_tensor` 构造矩阵视图，shape 和 stride 不作为启动参数传入。编译驱动以 `tla.Int64(0)` 作为编译样例，不依赖设备内存。

采用 Int64 地址而不是 `tla.Pointer` 入口，是因为当前 CATLASS Python 未提供 `tla.make_ptr` 的编译期类型样例：Host 侧 `make_ptr` 结果无法作为 `tla.compile` 的参数样例，裸指针入口也无法被原生 ABI 采集识别。Int64 与指针同为 8 字节，参数布局和设备行为等效，且无需修改 CATLASS Python 包。运行时 M、N、K 通过 tiling 地址读取，内部视图的维度变化不会增加入口参数。

CANN 的 `opParaSize` 与上述参数区大小具有不同含义。本示例按 CANN 9.2.0 普通 Tiling 路径使用 `sizeof(CatlassPythonBasicMatmulTilingData) + 8`，即 20 字节；Host 中的 `static_assert` 固定结构体大小为 12 字节，并检查字段偏移。修改 Tiling 结构体时必须同步修改编译驱动。

编译驱动将设备 ELF 导出为 `CatlassPythonBasicMatmul_<hash>.o`，生成同名 JSON，并调用当前 CANN 安装中的 OPC 后处理类生成 `supportInfo` 和匹配 key。CATLASS 自身的编译缓存 manifest 不作为 CANN JSON 使用。下游继续由 CANN 补充缺失的 simplified key、生成二进制查询索引并收集算子包。

## 构建适配边界

适配层在 `find_package(ASC)` 后重定义 CANN 内部函数 `simple_kernel_compile`。这不是 CANN 的稳定编译器插件接口；适配代码按 CANN 9.2.0 的参数、目标和索引约定实现，升级 CANN 时需要重新验证。

`ENABLE_BINARY_PACKAGE=True`、`ENABLE_SOURCE_PACKAGE=False` 保证发布设备二进制。C++ 调用程序通过 `aclnnCatlassPythonBasicMatmulGetWorkspaceSize` 和 `aclnnCatlassPythonBasicMatmul` 运行，不调用 CATLASS Python 的编译或启动接口。

## 参考资料

- [编译与部署基本流程](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/programug/Ascendcopdevg/docs/zh/guide/programming_guide/advanced_programming/aclnn_operator_development/compilation_and_deployment/basic_process.md)。
- [msobjdump 工具](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/programug/Ascendcopdevg/docs/zh/guide/programming_guide/appendix/msobjdump_tool.md)。
