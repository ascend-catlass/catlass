---
nav_order: 30
---

# 调用 bc 接入整个 Python 后端 —— 以 tla.copy 为例

---

## 背景

### 常规的 lowering 路径

在一个纯 MLIR 编译器里，`tla.copy` 的标准 lowering 路径是在 conversion pass 里用 RewritePattern 把它**直接展开**成 HIVM DMA op：

```
tla.copy  (高层搬运 op)
   │
   │  conversion pass 的 RewritePattern 直接展开
   ▼
HIVM DMA op   (hivm.hir.load / nd2nz)
   │
   │  HIVM -> Standard -> LLVM
   ▼
LLVM IR (DMA intrinsic)
   │
   ▼
kernel.o
```

**搬运的"怎么做"完全由 MLIR C++ lowering pattern 决定**--每多支持一种 `(源 layout, 目标 layout, 元素类型)` 组合，就要在 pass 里多写一段构造逻辑。

### C++ 版本已实现这些搬运特化

CATLASS C++ 库（仓库根目录 `include/catlass`）本就是为高性能 matmul 类算子打造的，数据搬运是其核心能力之一。以 GM->L1 为例，[copy_gm_to_l1.hpp](../../../../../../include/catlass/gemm/tile/ascend950/copy_gm_to_l1.hpp) 里的 `TileCopyTla` 是一个按 `(Arch, 源 Tensor, 目标 Tensor)` 多维偏特化的模板：

```cpp
// 偏特化 #1：RowMajor 输入 -> zN 输出，走 Nd2Nz
template <class ElementSrc, class ElementDst, class LayoutSrc, class LayoutDst, ...>
struct TileCopyTla<
    Arch::Ascend950,
    tla::Tensor<GlobalTensor<ElementSrc>, LayoutSrc, CoordSrc, TPosition::GM>,
    tla::Tensor<LocalTensor<ElementDst>,  LayoutDst, CoordDst, TPosition::A1>,
    std::enable_if_t<isRowMajor<LayoutSrc> && iszN<ElementDst, LayoutDst>>> {
    void operator()(dstTensor, srcTensor, ...) {
        AscendC::Nd2NzParams intriParams;
        intriParams.nValue = ...;
        intriParams.dstNzC0Stride = dstOuterStrideCol / ELE_NUM_PER_C0;  // C0 对齐换算
        ...
        AscendC::DataCopy(dst, src, intriParams);   // Nd2Nz 变体
    }
};
// 偏特化 #2：zN -> zN，调用 DataCopy(repeatParams)
// 偏特化 #3：ColumnMajor -> nZ
// 偏特化 #4/#5：float4_e2m1x2 / float4_e1m2x2 窄精度打包
// 偏特化 #6+：混合元素类型 ……
```

光这一个文件就有 **8+ 个偏特化**，分别处理 RowMajor->zN、zN->zN、ColumnMajor->nZ、float4 窄精度打包、混合元素类型等组合，每个特化都精确构造 `Nd2NzParams` / `DataCopyParams`，处理 C0 大小、对齐、stride 换算。此外还有一批同类模板：

- [copy_l0c_to_gm.hpp](../../../../../../include/catlass/gemm/tile/ascend950/copy_l0c_to_gm.hpp)（`CopyL0CToGmTla`，走 `AscendC::Fixpipe`，支持 f32->f16/bf16 量化、`unit_flag` 特性）
- [copy_l0c_to_ub.hpp](../../../../../../include/catlass/gemm/tile/ascend950/copy_l0c_to_ub.hpp)（`CopyL0CToUBTla`，带 split_m / split_n）
- [copy_l1_to_l0a.hpp](../../../../../../include/catlass/gemm/tile/ascend950/copy_l1_to_l0a.hpp) / [copy_l1_to_l0b.hpp](../../../../../../include/catlass/gemm/tile/ascend950/copy_l1_to_l0b.hpp)（L1 -> L0A/L0B）
- vector 侧 [copy_gm_to_ub_tla.hpp](../../../../../../include/catlass/epilogue/tile/copy_gm_to_ub_tla.hpp) / [copy_ub_to_gm_tla.hpp](../../../../../../include/catlass/epilogue/tile/copy_ub_to_gm_tla.hpp) / [copy_ub_to_l1_tla.hpp](../../../../../../include/catlass/epilogue/tile/copy_ub_to_l1_tla.hpp)

这些模板是 C++ 库调优的成果，编码了大量硬件细节（C0 stride、Nd2Nz vs DataCopy 的选择、Fixpipe 的量化/ReLU/unit_flag）。**若 Python 在 MLIR pass 里重新实现一遍，既是巨大的重复劳动，又容易和 C++ 库的实现产生分歧--同一个搬运算子存在两套逻辑，长期维护成本极高。**

### 复用思路：契约在 MLIR，实现在 C++ 模板，bc 是桥梁

stub 是在编译 kernel 时链接的 C++ 设备端函数。MLIR lowering 将 `tla.copy` 转换为对相应 stub 的调用。

| 层 | 职责 | 所在位置 |
|----|------|---------|
| MLIR lowering | 确定调用目标及参数 | [TlaCubeRegionPass.cpp](../../../../csrc/mlir/lib/Passes/TlaCubeRegionPass.cpp) 等 pass |
| C++ stub | 解析参数并调用相应的 `TileCopyTla` 模板 | [csrc/mlir/bc/Cube/dma.cpp](../../../../csrc/mlir/bc/Cube/dma.cpp) 等 |
| C++ 模板 | 构造搬运参数并调用 Ascend C 接口 | [include/catlass/gemm/tile/ascend950/](../../../../../../include/catlass/gemm/tile/ascend950/) |
| bc | 提供已编译的 stub 定义 | `meta_op.*.c310.bc` |
| 进程内 hivmc | 在 kernel 编译阶段链接 bc | `--link-aicore-bitcode` |

MLIR lowering 根据搬运路由、布局及元素类型选择调用目标（如 `copy_gm_RowMajor_to_l1_zN_float`），并按调用约定组织参数。C++ 模板负责选择搬运指令并计算 C0 步长。stub 带有 `always_inline` 标记，供链接后内联。

---

## 全景图：bc 在编译链路中的位置

```
Python kernel fn
   │  (tla_ast_decorators.py AST walk + core_api.py)
   ▼
tla MLIR dialect IR        ── tla.copy / tla.mmad / tla.vec.* …
   │  TlaCompile pass pipeline (PassRegistry.cpp::buildTlaPipeline)
   ▼
Lowered MLIR + func.call @copy_<route>_<dtype>
   │  进程内 hivmc 链接 bc（等价 --link-aicore-bitcode=<聚合 bitcode 路径>）
   │  转换设备代码并链接 _mlir_ciface_copy_<route>_<dtype>
   ▼
kernel.o
```

在 TlaCompile 中，GM→L1 的 `tla.copy` 转换为调用 `copy_gm_RowMajor_to_l1_zN_float` 等 stub 的 `func.call`。[`Cube/dma.cpp`](../../../../csrc/mlir/bc/Cube/dma.cpp) 中的 stub 由 `ccec` 编译为 LLVM bitcode，再由进程内 hivmc 链接进 kernel。

---

## 什么是 bc

`.bc` 是 LLVM bitcode 文件。`ccec` 将 C++ 设备端函数编译为 bitcode，`llvm-link` 再将多个 bitcode 文件合并成 `meta_op.*.c310.bc`，供进程内 hivmc 链接。搬运 stub 调用[前文介绍的 C++ 模板特化](#c-版本已实现这些搬运特化)，`ccec` 将 Ascend C 接口内联为设备 intrinsic。

---

## 以 `tla.copy` 为线索贯穿全流程

### 用户侧：写一行 `tla.copy`

以 [tla/kernel/matmul/basic_mmad/basic_matmul.py](../../../../../../examples/python/tla_dsl/tla/kernel/matmul/basic_mmad/basic_matmul.py) 为例，一个 cube kernel 里典型的三段 copy：

```python
with tla.cube():
    # GM -> L1：把全局显存的 tile 搬到 L1 buffer
    tla.copy(l1_a, gm_a_by_l1)
    # L1 -> L0A：把 L1 tile 喂给乘法器 A 输入
    tla.copy(l0_a, l1_a_by_l0)
    # L0C -> GM：把累加器结果写回全局显存
    tla.copy(gm_c_by_core, l0_c, tla.params.CopyL0C2DstParams(unit_flag=0b11))
```

`tla.copy` 的 Python 构造函数在 [core_api.py](../../../../catlass/core_api.py)（`copy` 函数）。关键设计：

- 源和目的 tensor 的地址空间决定搬运方向和所在 region。前端还检查布局、元素类型和参数是否支持该组合。下表按 region 列出支持的地址空间对。

  | 路由 | 归属 region | 类型 |
  |------|------------|------|
  | GM->L1, L1->L0A, L1->L0B, L0C->GM, L0C->L1, L0C->UB, L1->UB, L1->biasbuf | `tla.cube` | cube 数据通路 |
  | GM->UB, UB->GM, UB->L1, UB->UB | `tla.vector` | vector 数据通路 |

  在 Ascend 950 的 `core_ratio=tla.arch.C1V1` 模式下，L0C→UB 和 L1→UB 通路不可用。

- **可选 `params`**。L0C 写回的 Fixpipe 参数使用 `!tla.copy_l0c2dst_params`。支持填充的 GM→UB 和 GM→L1（`VectorLayout`→`VectorLayout`）路由可使用 `!tla.copy_pad_params`。IR 通过 `atomic_mode` 属性记录原子操作，通过 `src_cache_policy` 或 `dst_cache_policy` 属性记录 GM 端的缓存策略。参数定义见 [params.py](../../../../catlass/params.py)。

### 前端 emit 的 tla IR

上面 `tla.copy(l1_a, gm_a_by_l1)`（GM->L1）生成的 IR 形如：

```
"tla.copy"(%dst_l1_zN, %src_gm_RowMajor) : (!tla.tensor<..., !tla.ptr<f32, l1, ...>>,
                                            !tla.tensor<..., !tla.ptr<f32, gm, 4>>) -> ()
```

op 定义在 [TlaMemoryOps.td](../../../../csrc/mlir/include/Dialect/Tla/IR/TlaMemoryOps.td)（`Tla_CopyOp`）。

### Lowering：`tla.copy` -> `func.call` stub

这是 bc 接入的关键一步。`tla.copy` 在两个 pass 里被消除（cube 路由 / vector 路由各一个，逻辑对称）：

- **cube 端**：[TlaCubeRegionPass.cpp](../../../../csrc/mlir/lib/Passes/TlaCubeRegionPass.cpp) 的 `LowerTlaCopyPattern`
- **vector 端**：[TlaVectorRegionCommon.cpp](../../../../csrc/mlir/lib/Passes/TlaVectorRegionCommon.cpp) 的 `LowerCopyPattern`

它们做的事：

1. 从 `tla.tensor_desc`（由更早的 `tla-lower-tensor-desc` 物化）取 src/dst 的 `TensorDescriptor`。
2. 调用 [`getCopyRouteCallee`](../../../../csrc/mlir/lib/Passes/TlaTensorToMemref.cpp)，根据两端的地址空间、布局、元素类型及相关选项确定 stub 名，例如 `copy_gm_RowMajor_to_l1_zN_float`。
3. `buildCopyPayloadForRoute` 统一为源和目的各生成 12 个 `i64`，依次是 4 个 shape、4 个 stride、2 个 coord 和 2 个 origin shape。二维 `RowMajor` 和 `ColumnMajor` 布局的后两个 shape 和 stride 插槽填 1。在 GM RowMajor→L1 zN 示例中，GM 缓存策略紧随这 24 个字段。其他路由还可能传入额外参数。例如，L0C→GM 先传入 `unit_flag` 和适用的量化参数，再传入 GM 缓存策略。
4. 生成 `func.call @copy_<route>_<dtype>(srcMemref, dstMemref, ...payload)`，原 `tla.copy` 删除。

可对 [GM→L1 zN 的 lit 样例](../../../../tests/lit/tensor/make-tensor-copy-gm-l1-zn.mlir) 执行 `TlaCompile <input.mlir> --emit=mlir -o -` 查看转换后的 MLIR。下方省略了具体操作数。

```
func.func private @copy_gm_RowMajor_to_l1_zN_float
  {hivm.func_core_type = #hivm.func_core_type<AIC>, ...}
...
call @copy_gm_RowMajor_to_l1_zN_float(...)
```

### C++ stub 实现

以 [`Cube/dma.cpp`](../../../../csrc/mlir/bc/Cube/dma.cpp) 的 GM RowMajor→L1 zN 路由为例，源码用宏注册 stub：

```cpp
REGISTER_GM_TO_L1(RowMajor, zN, float)
```

- 宏定义符号 `_mlir_ciface_copy_gm_RowMajor_to_l1_zN_float`。签名先接收源和目的 memref 描述符指针，随后接收 `DESC_ABI_PARAMS(src)`、`DESC_ABI_PARAMS(dst)` 和 `gmCachePolicy`。
- `TENSOR_DESC_12` 将每组字段还原为统一的 `TensorDesc`。字段顺序与 lowering 生成的 payload 一致。
- `copyGMToL1` 根据源和目的的 layout tag 构造 tensor，再调用 `TileCopyTla` 特化。L0C→GM 使用 `CopyL0CToGmTla`，由其调用 `AscendC::Fixpipe`。
- `ccec` 将 stub 和展开后的设备 intrinsic 写入 LLVM bitcode。

### 链接：进程内 hivmc 与 `--link-aicore-bitcode`

最后一步在 Python 完成。[execution.py](../../../../catlass/execution.py) 调用编译桥（[compiler_bridge.py](../../../../catlass/compiler_bridge.py)）的 `compile_module_to_kernel`，把 lowering 后的 `ModuleOp` 与待链接的 bc 路径一并交给桥；桥内部通过 `_mlir.so` 里静态包含的进程内 hivmc 入口 `bishengir::runHIVMCCompile` 完成编译，产出 `kernel.o`。不再查找或拉起外部 hivmc 可执行文件：

```python
compile_module_to_kernel(
    module,                     # lowering 后的内存 ModuleOp
    output_path=kernel_binary_path,
    target="Ascend950PR_9589",
    bitcode_paths=[...],        # ◀── bc 在此接入
    disable_ffts=True,
    append_bisheng_options=...,  # 透传给外部 bisheng
)
```

- 传入的 bc 路径按 `--link-aicore-bitcode=` 的等价语义处理（一个或多个 `.bc`，逗号分隔）。进程内 hivmc 把 stub 的 bitcode 链接（link）进当前 kernel 的 LLVM module，再下译成 `kernel.o`，链接后 stub 体会被内联进调用点--最终 `kernel.o` 里看不到 stub 调用，只剩展开后的 DMA intrinsic。

#### 进程内 vs 进程外

| 维度 | 进程外（旧） | 进程内（现） |
|------|------------|------------|
| 编译位置 | 独立进程 | 当前 Python 进程内（`_mlir.so`） |
| 调用入口 | `subprocess` 拉起外部 hivmc 可执行文件 | `compile_module_to_kernel` -> `bishengir::runHIVMCCompile` |
| 需外部可执行文件 | 外部 hivmc 可执行文件 | 无（编译入口已静态链入桥） |
| bisheng 依赖 | 需要 | 需要（A5 后端仍调用外部 `bisheng`） |
| 诊断来源 | 正则解析外部 hivmc 的 stdout/stderr | MLIR DiagnosticEngine 原生诊断 |

---

## bc 的构建流程（`ccec` 与 `llvm-link`）

[`csrc/mlir/bc/CMakeLists.txt`](../../../../csrc/mlir/bc/CMakeLists.txt) 安装 stub 源码及头文件。[`catlass/bc_compile.py`](../../../../catlass/bc_compile.py) 按需构建和缓存 bitcode。加载 CANN 环境后也可手动重建：

```bash
python -m catlass.bc_compile --force
```

1. `compile_stub` 调用 `${ASCEND_HOME_PATH}/bin/ccec`。每次编译均传入 `-O2 -x cce`、`--cce-auto-sync=off`、`--cce-aicore-only`、`--cce-generic-addrspace=off`、`-DCATLASS_ARCH=3510`、`-DTILING_KEY_VAR`、`-Wno-ignored-attributes`、`-std=c++17` 和 `-emit-llvm -c`。该函数解析 CANN、CATLASS 和 stub 的头文件路径。AIC 使用 `dav-c310-cube`，AIV 使用 `dav-c310-vec`，两侧均传入 `--cce-enable-print`。仅 `addc_subc.cpp`、`vf_print.cpp`、`simt_print.cpp` 和 `simt_rem.cpp` 额外传入 `-Xclang -disable-llvm-passes`。对于 `simt_rem.cpp`，该选项将 `fmodf` 的 LLVM 优化推迟到内联至 SIMT 入口函数之后，避免重复优化引入额外的选择和分支指令。`simt_fma.cpp` 沿用默认优化流程。`print_tensor.cpp` 使用 `-DASCENDC_DUMP` 和 `-DONE_CORE_DUMP_SIZE=1048576`。
2. AIC 使用 `Cube/*.cpp`，AIV 使用 `Vector/*.cpp`，两侧分别编译 `Scalar/*.cpp`。每个 core 的组件可在聚合变体之间复用。
3. `llvm-link` 为 AIC、AIV 各生成四个聚合文件。编译器按整个 kernel 是否使用打印或调试通道，以及目标核是否使用 I-cache 预取来选文件。混合核分别选择 AIC 和 AIV 的文件。

   | kernel 使用打印或调试通道 | 目标核使用 I-cache 预取 | 聚合文件 |
   |---------------------------|------------------------|----------|
   | 否 | 否 | `meta_op.<core>.c310.bc` |
   | 是 | 否 | `meta_op.<core>.print.c310.bc` |
   | 否 | 是 | `meta_op.<core>.icache.c310.bc` |
   | 是 | 是 | `meta_op.<core>.print.icache.c310.bc` |

   `<core>` 为 `aic` 或 `aiv`。用于读取 I-cache 状态的 `icache_status.cpp` 编译产物包含在四种聚合文件中。

默认缓存位置为 `~/.cache/catlass/bc/<cache_key>/`，CLI 输出中的 `cache` 一行会显示实际路径。

---

## 如何扩展：新增一条 copy 路由

理解了 bc 接入机制，加一条新路由（比如一个新的 layout 组合）就是"三处对齐"：

1. **路由表**：在 [TlaTensorToMemref.cpp](../../../../csrc/mlir/lib/Passes/TlaTensorToMemref.cpp) 的 `getCopyRouteCallee`加一条匹配，返回新 stub 名 `copy_<src>_<slayout>_to_<dst>_<dlayout>_<elemSuffix>`。
2. **stub 实现**：在 [csrc/mlir/bc/Cube/dma.cpp](../../../../csrc/mlir/bc/Cube/dma.cpp)（或 Vector/dma.cpp）加 `void _mlir_ciface_copy_<...>(...)`，委托给对应的 `Catlass::Gemm::Tile::*Tla` 模板；若模板不存在则先在 [include/catlass/gemm/tile/ascend950/](../../../../../../include/catlass/gemm/tile/ascend950/) 下实现--**这正是 C++ 库复用价值所在：多数情况模板已存在，只需加一层 stub 包装。**
3. **重建 bc**：在已安装 CATLASS Python 的环境中执行 `python -m catlass.bc_compile --force`，让缓存中的 `meta_op.*.c310.bc` 包含新 stub（产物路径见命令输出的 `cache : …`）。

若新增布局或元素类型组合，需同步更新 [core_api.py](../../../../catlass/core_api.py) 中对应的前端校验。若新增地址空间对，还要检查前端的 region 路由表和 [`CopyOp::verify`](../../../../csrc/mlir/lib/Dialect/Tla/IR/TlaOps.cpp) 的 region 约束。

`getCopyRouteCallee` 返回 MLIR 的 `func.call` 目标符号。C++ stub 的函数名由该符号加上 `_mlir_ciface_` 前缀构成。lowering 生成的声明用 `llvm.emit_c_interface` 指定 C 接口，并标记 `hacc.always_inline`。

---

## 关键文件索引

| 环节 | 文件 | 关键位置 |
|------|------|---------|
| op 定义 | [TlaMemoryOps.td](../../../../csrc/mlir/include/Dialect/Tla/IR/TlaMemoryOps.td) | `Tla_CopyOp` |
| 前端构造 | [core_api.py](../../../../catlass/core_api.py) | `copy`、`_SUPPORTED_CUBE_COPY_ROUTES`、`_SUPPORTED_VECTOR_COPY_ROUTES` |
| 参数定义 | [params.py](../../../../catlass/params.py) | `CopyL0C2DstParams`, `CopyPadParams` |
| 地址空间 | [address_space.py](../../../../catlass/address_space.py) | `AddressSpace` |
| C++ verifier | [TlaOps.cpp](../../../../csrc/mlir/lib/Dialect/Tla/IR/TlaOps.cpp) | `CopyOp::verify` |
| pass pipeline | [PassRegistry.cpp](../../../../csrc/mlir/lib/Passes/PassRegistry.cpp) | `buildTlaPipeline` |
| cube copy lowering | [TlaCubeRegionPass.cpp](../../../../csrc/mlir/lib/Passes/TlaCubeRegionPass.cpp) | `LowerTlaCopyPattern` |
| vector copy lowering | [TlaVectorRegionCommon.cpp](../../../../csrc/mlir/lib/Passes/TlaVectorRegionCommon.cpp) | `LowerCopyPattern` |
| 路由选择/payload | [TlaTensorToMemref.cpp](../../../../csrc/mlir/lib/Passes/TlaTensorToMemref.cpp) | `getCopyRouteCallee` |
| C++ 搬运模板 | [include/catlass/gemm/tile/ascend950/](../../../../../../include/catlass/gemm/tile/ascend950/) | `copy_gm_to_l1.hpp`、`copy_l0c_to_gm.hpp` 等 |
| stub 实现（cube） | [csrc/mlir/bc/Cube/dma.cpp](../../../../csrc/mlir/bc/Cube/dma.cpp) | `REGISTER_GM_TO_L1`、`copyGMToL1` |
| stub 实现（vector） | [csrc/mlir/bc/Vector/dma.cpp](../../../../csrc/mlir/bc/Vector/dma.cpp) | - |
| bc stub 安装 | [csrc/mlir/bc/CMakeLists.txt](../../../../csrc/mlir/bc/CMakeLists.txt) | install stub / 头文件到 wheel 前缀 |
| bc 编译入口 | [bc_compile.py](../../../../catlass/bc_compile.py) | `python -m catlass.bc_compile [--force]` |
| bc 链接（进程内 hivmc） | [execution.py](../../../../catlass/execution.py)、[compiler_bridge.py](../../../../catlass/compiler_bridge.py) | `compile_module_to_kernel` -> `bishengir::runHIVMCCompile`；`_resolve_hivm_template_bitcode` |
| IR 形态样例 | [tests/lit/copy/copy-l0c-to-gm-atomic-f32.mlir](../../../../tests/lit/copy/copy-l0c-to-gm-atomic-f32.mlir)、[tests/lit/tensor/make-tensor-copy-gm-l1-zn.mlir](../../../../tests/lit/tensor/make-tensor-copy-gm-l1-zn.mlir) | `copy-l0c-to-gm-atomic-f32.mlir`、`make-tensor-copy-gm-l1-zn.mlir` |

---

## 附：一图总结 `tla.copy` 的 bc 接入全链路

```
tla.copy(l1_a, gm_a)                           ← 用户 Python
        │ core_api.copy() emit
        ▼
"tla.copy"(%l1, %gm) : <l1 zN>, <gm RowMajor>   ← tla dialect IR
        │ tla-cube-region pass (LowerTlaCopyPattern)
        │   getCopyRouteCallee() -> "copy_gm_RowMajor_to_l1_zN_float"
        │   buildCopyPayloadForRoute() -> 2 * 12 i64; appendGmCachePolicyOperand() -> i64
        ▼
func.call @copy_gm_RowMajor_to_l1_zN_float(src, dst, …payload)   ← 转换后的 MLIR
        │ 进程内 hivmc 链接 <meta_op.aic.c310.bc 的路径>
        │ 链接 Cube/dma.cpp 编译得到的 _mlir_ciface_copy_gm_RowMajor_to_l1_zN_float
        ▼
kernel.o
```
