---
nav_order: 30
---

# Calling bc to Integrate the Entire Python Backend — Taking tla.copy as an Example

---

## Background

### The conventional lowering path

In a pure MLIR compiler, the standard lowering path for `tla.copy` is to use a RewritePattern in a conversion pass to **expand it directly** into HIVM DMA ops:

```
tla.copy  (high-level move op)
   │
   │  expanded directly by the conversion pass's RewritePattern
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

**"How to move" is entirely decided by the MLIR C++ lowering pattern** — each additional `(source layout, destination layout, element type)` combination requires writing another piece of construction logic in the pass.

### The C++ version already implements these move specializations

The CATLASS C++ library (repository root `include/catlass`) was built for high-performance matmul-like operators, and data movement is one of its core capabilities. Taking GM->L1 as an example, `TileCopyTla` in [copy_gm_to_l1.hpp](../../../../../../include/catlass/gemm/tile/ascend950/copy_gm_to_l1.hpp) is a template partially specialized over multiple dimensions `(Arch, source Tensor, destination Tensor)`:

```cpp
// Partial specialization #1: RowMajor input -> zN output, via Nd2Nz
template <class ElementSrc, class ElementDst, class LayoutSrc, class LayoutDst, ...>
struct TileCopyTla<
    Arch::Ascend950,
    tla::Tensor<GlobalTensor<ElementSrc>, LayoutSrc, CoordSrc, TPosition::GM>,
    tla::Tensor<LocalTensor<ElementDst>,  LayoutDst, CoordDst, TPosition::A1>,
    std::enable_if_t<isRowMajor<LayoutSrc> && iszN<ElementDst, LayoutDst>>> {
    void operator()(dstTensor, srcTensor, ...) {
        AscendC::Nd2NzParams intriParams;
        intriParams.nValue = ...;
        intriParams.dstNzC0Stride = dstOuterStrideCol / ELE_NUM_PER_C0;  // C0 alignment conversion
        ...
        AscendC::DataCopy(dst, src, intriParams);   // Nd2Nz variant
    }
};
// Partial specialization #2: zN -> zN, calls DataCopy(repeatParams)
// Partial specialization #3: ColumnMajor -> nZ
// Partial specialization #4/#5: float4_e2m1x2 / float4_e1m2x2 narrow-precision packing
// Partial specialization #6+: mixed element types ……
```

This one file alone has **8+ partial specializations**, handling RowMajor->zN, zN->zN, ColumnMajor->nZ, float4 narrow-precision packing, mixed element types, and other combinations, each precisely constructing `Nd2NzParams` / `DataCopyParams` and handling the C0 size, alignment, and stride conversions. There is also a set of similar templates:

- [copy_l0c_to_gm.hpp](../../../../../../include/catlass/gemm/tile/ascend950/copy_l0c_to_gm.hpp) (`CopyL0CToGmTla`, via `AscendC::Fixpipe`, supporting f32->f16/bf16 quantization and the `unit_flag` feature)
- [copy_l0c_to_ub.hpp](../../../../../../include/catlass/gemm/tile/ascend950/copy_l0c_to_ub.hpp) (`CopyL0CToUBTla`, with split_m / split_n)
- [copy_l1_to_l0a.hpp](../../../../../../include/catlass/gemm/tile/ascend950/copy_l1_to_l0a.hpp) / [copy_l1_to_l0b.hpp](../../../../../../include/catlass/gemm/tile/ascend950/copy_l1_to_l0b.hpp) (L1 -> L0A/L0B)
- vector-side [copy_gm_to_ub_tla.hpp](../../../../../../include/catlass/epilogue/tile/copy_gm_to_ub_tla.hpp) / [copy_ub_to_gm_tla.hpp](../../../../../../include/catlass/epilogue/tile/copy_ub_to_gm_tla.hpp) / [copy_ub_to_l1_tla.hpp](../../../../../../include/catlass/epilogue/tile/copy_ub_to_l1_tla.hpp)

These templates are the fruit of C++ library tuning and encode a large amount of hardware detail (C0 stride, the choice between Nd2Nz and DataCopy, Fixpipe's quantization/ReLU/unit_flag). **If CATLASS Python reimplemented them in MLIR passes, it would be enormous duplicated effort and prone to diverging from the C++ library implementation — the same move operator would have two sets of logic, with extremely high long-term maintenance cost.**

### The reuse idea: the contract lives in MLIR, the implementation in C++ templates, and bc is the bridge

A stub is a C++ device function linked during kernel compilation. MLIR lowering converts `tla.copy` into a call to the corresponding stub.

| Layer | Responsibility | Location |
|----|------|---------|
| MLIR lowering | Determines the call target and arguments | passes such as [TlaCubeRegionPass.cpp](../../../../csrc/mlir/lib/Passes/TlaCubeRegionPass.cpp) |
| C++ stub | Interprets the arguments and calls the corresponding `TileCopyTla` template | [csrc/mlir/bc/Cube/dma.cpp](../../../../csrc/mlir/bc/Cube/dma.cpp) and similar |
| C++ template | Constructs the copy parameters and calls Ascend C APIs | [include/catlass/gemm/tile/ascend950/](../../../../../../include/catlass/gemm/tile/ascend950/) |
| bc | Provides the compiled stub definitions | `meta_op.*.c310.bc` |
| in-process hivmc | Links bitcode during kernel compilation | `--link-aicore-bitcode` |

MLIR lowering uses the copy route, layouts, and element types to select a call target such as `copy_gm_RowMajor_to_l1_zN_float` and prepares its arguments according to the calling convention. The C++ template selects the copy instruction and computes the C0 stride. The stub is marked `always_inline` for inlining after linking.

---

## The Big Picture: Where bc Sits in the Compilation Chain

```
Python kernel fn
   │  (tla_ast_decorators.py AST walk + core_api.py)
   ▼
tla MLIR dialect IR        ── tla.copy / tla.mmad / tla.vec.* …
   │  TlaCompile pass pipeline (PassRegistry.cpp::buildTlaPipeline)
   ▼
Lowered MLIR + func.call @copy_<route>_<dtype>
   │  in-process hivmc links the bc (equivalent to --link-aicore-bitcode=<aggregate bitcode paths>)
   │  generates device code and links _mlir_ciface_copy_<route>_<dtype>
   ▼
kernel.o
```

In TlaCompile, a GM-to-L1 `tla.copy` lowers to a `func.call` to a stub such as `copy_gm_RowMajor_to_l1_zN_float`. `ccec` compiles the stub from [`Cube/dma.cpp`](../../../../csrc/mlir/bc/Cube/dma.cpp) to LLVM bitcode, and the in-process hivmc links it into the kernel.

---

## What bc Is

A `.bc` file contains LLVM bitcode. `ccec` compiles C++ device functions into bitcode, and `llvm-link` merges the resulting files into `meta_op.*.c310.bc` for the in-process hivmc to link. Copy stubs call the [C++ template specializations](#the-c-version-already-implements-these-move-specializations), and `ccec` expands their Ascend C calls into device intrinsics.

---

## Following `tla.copy` Through the Whole Flow

### User side: writing one line of `tla.copy`

Taking [tla/kernel/matmul/basic_mmad/basic_matmul.py](../../../../../../examples/python/tla_dsl/tla/kernel/matmul/basic_mmad/basic_matmul.py) as an example, here are the three typical copies in a cube kernel:

```python
with tla.cube():
    # GM -> L1: move a tile from global memory into an L1 buffer
    tla.copy(l1_a, gm_a_by_l1)
    # L1 -> L0A: feed the L1 tile into the A input of the multiplier
    tla.copy(l0_a, l1_a_by_l0)
    # L0C -> GM: write the accumulator result back to global memory
    tla.copy(gm_c_by_core, l0_c, tla.params.CopyL0C2DstParams(unit_flag=0b11))
```

The Python constructor of `tla.copy` is in [core_api.py](../../../../catlass/core_api.py) (`copy`). Key design points:

- The source and destination address spaces determine the copy direction and enclosing region. The frontend also validates the layouts, element types, and parameters for that combination. The table lists the supported address-space pairs by region.

  | Route | Owning region | Type |
  |------|------------|------|
  | GM->L1, L1->L0A, L1->L0B, L0C->GM, L0C->L1, L0C->UB, L1->UB, L1->biasbuf | `tla.cube` | cube data path |
  | GM->UB, UB->GM, UB->L1, UB->UB | `tla.vector` | vector data path |

  The L0C-to-UB and L1-to-UB routes are unavailable on Ascend 950 with `core_ratio=tla.arch.C1V1`.

- **Optional `params`**. L0C Fixpipe routes use `!tla.copy_l0c2dst_params`. GM-to-UB and GM-to-L1 (`VectorLayout` to `VectorLayout`) routes that support padding can use `!tla.copy_pad_params`. The IR uses `atomic_mode` for atomic operations and `src_cache_policy` or `dst_cache_policy` for the GM endpoint. See [params.py](../../../../catlass/params.py).

### The tla IR emitted by the frontend

The IR generated by the `tla.copy(l1_a, gm_a_by_l1)` above (GM->L1) looks like:

```
"tla.copy"(%dst_l1_zN, %src_gm_RowMajor) : (!tla.tensor<..., !tla.ptr<f32, l1, ...>>,
                                            !tla.tensor<..., !tla.ptr<f32, gm, 4>>) -> ()
```

The op is defined in [TlaMemoryOps.td](../../../../csrc/mlir/include/Dialect/Tla/IR/TlaMemoryOps.td) (`Tla_CopyOp`).

### Lowering: `tla.copy` -> `func.call` stub

This is the key step of bc integration. `tla.copy` is eliminated in two passes (one for the cube route and one for the vector route, with symmetric logic):

- **cube side**: `LowerTlaCopyPattern` in [TlaCubeRegionPass.cpp](../../../../csrc/mlir/lib/Passes/TlaCubeRegionPass.cpp)
- **vector side**: `LowerCopyPattern` in [TlaVectorRegionCommon.cpp](../../../../csrc/mlir/lib/Passes/TlaVectorRegionCommon.cpp)

What they do:

1. Take the src/dst `TensorDescriptor` from `tla.tensor_desc` (materialized by the earlier `tla-lower-tensor-desc`).
2. Call [`getCopyRouteCallee`](../../../../csrc/mlir/lib/Passes/TlaTensorToMemref.cpp) to select a stub such as `copy_gm_RowMajor_to_l1_zN_float` using both endpoints’ address spaces, layouts, and element types, plus the relevant options.
3. `buildCopyPayloadForRoute` emits 12 `i64` fields each for source and destination: four shape values, four strides, two coordinates, and two origin extents. Two-dimensional `RowMajor` and `ColumnMajor` layouts use 1 for the last two shape entries and the last two stride entries. In the GM RowMajor-to-L1 zN example, the GM cache policy follows these 24 fields. Other routes may pass additional operands. For example, L0C-to-GM passes `unit_flag` and any applicable quantization parameters before the GM cache policy.
4. Generate `func.call @copy_<route>_<dtype>(srcMemref, dstMemref, ...payload)` and delete the original `tla.copy`.

Run `TlaCompile <input.mlir> --emit=mlir -o -` on the [GM-to-L1 zN lit example](../../../../tests/lit/tensor/make-tensor-copy-gm-l1-zn.mlir) to view the lowered MLIR. The excerpt omits operands.

```
func.func private @copy_gm_RowMajor_to_l1_zN_float
  {hivm.func_core_type = #hivm.func_core_type<AIC>, ...}
...
call @copy_gm_RowMajor_to_l1_zN_float(...)
```

### C++ stub implementation

For the GM RowMajor-to-L1 zN route, [`Cube/dma.cpp`](../../../../csrc/mlir/bc/Cube/dma.cpp) registers the stub with a macro:

```cpp
REGISTER_GM_TO_L1(RowMajor, zN, float)
```

- The macro defines `_mlir_ciface_copy_gm_RowMajor_to_l1_zN_float`. Its signature takes pointers to the source and destination memref descriptors, followed by `DESC_ABI_PARAMS(src)`, `DESC_ABI_PARAMS(dst)`, and `gmCachePolicy`.
- `TENSOR_DESC_12` reassembles each payload as a `TensorDesc` in the order used by lowering.
- `copyGMToL1` builds tensors from the source and destination layout tags and calls the `TileCopyTla` specialization. The L0C-to-GM writeback goes through `CopyL0CToGmTla` to `AscendC::Fixpipe`.
- `ccec` emits LLVM bitcode for the stub, including the expanded device intrinsics.

### Linking with the in-process hivmc and `--link-aicore-bitcode`

The last step happens in Python. [execution.py](../../../../catlass/execution.py) calls `compile_module_to_kernel` on the compiler bridge ([compiler_bridge.py](../../../../catlass/compiler_bridge.py)), handing the lowered `ModuleOp` together with the bc paths to be linked to the bridge; inside the bridge, the in-process hivmc entry `bishengir::runHIVMCCompile` statically contained in `_mlir.so` performs the compilation and produces `kernel.o`. No external hivmc executable is looked up or spawned:

```python
compile_module_to_kernel(
    module,                     # the in-memory ModuleOp after lowering
    output_path=kernel_binary_path,
    target="Ascend950PR_9589",
    bitcode_paths=[...],        # ◀── bc is integrated here
    disable_ffts=True,
    append_bisheng_options=...,  # forwarded to the external bisheng
)
```

- The passed bc paths are handled with `--link-aicore-bitcode=`-equivalent semantics (one or more `.bc`, comma-separated). The in-process hivmc links the stub bitcode into the current kernel's LLVM module and then lowers it into `kernel.o`; after linking, the stub body is inlined into the call site — the final `kernel.o` has no stub calls left, only the expanded DMA intrinsics.

#### In-process vs external process

| Aspect | External (before) | In-process (now) |
|------|------------|------------|
| Compilation location | Separate process | Inside the current Python process (`_mlir.so`) |
| Invoke entry | `subprocess` spawns the external hivmc executable | `compile_module_to_kernel` -> `bishengir::runHIVMCCompile` |
| Required executable | The external hivmc executable | None (the entry point is statically linked into the bridge) |
| bisheng dependency | Required | Required (the A5 backend still invokes the external `bisheng`) |
| Diagnostics source | Regex-parsed external hivmc stdout/stderr | Native MLIR DiagnosticEngine diagnostics |

---

## The bc Build Flow (`ccec` and `llvm-link`)

[`csrc/mlir/bc/CMakeLists.txt`](../../../../csrc/mlir/bc/CMakeLists.txt) installs the stub sources and headers. [`catlass/bc_compile.py`](../../../../catlass/bc_compile.py) builds and caches bitcode on demand. To rebuild it manually, load the CANN environment and run:

```bash
python -m catlass.bc_compile --force
```

1. `compile_stub` invokes `${ASCEND_HOME_PATH}/bin/ccec`. Each invocation passes `-O2 -x cce`, `--cce-auto-sync=off`, `--cce-aicore-only`, `--cce-generic-addrspace=off`, `-DCATLASS_ARCH=3510`, `-DTILING_KEY_VAR`, `-Wno-ignored-attributes`, `-std=c++17`, and `-emit-llvm -c`. The function resolves the CANN, CATLASS, and stub header paths. AIC uses `dav-c310-cube`, and AIV uses `dav-c310-vec`. Both pass `--cce-enable-print`. Only `addc_subc.cpp`, `vf_print.cpp`, `simt_print.cpp`, and `simt_rem.cpp` add `-Xclang -disable-llvm-passes`. For `simt_rem.cpp`, this option defers LLVM optimization of `fmodf` until after inlining into the SIMT entry function. This avoids extra select and branch instructions from running the optimization pipeline twice. `simt_fma.cpp` uses the default optimization pipeline. The `print_tensor.cpp` stub uses `-DASCENDC_DUMP` and `-DONE_CORE_DUMP_SIZE=1048576`.
2. AIC uses `Cube/*.cpp`, AIV uses `Vector/*.cpp`, and each core compiles `Scalar/*.cpp`. Aggregate variants reuse the same per-core components.
3. `llvm-link` produces four aggregate files each for AIC and AIV. The compiler selects a file based on whether the kernel uses printing or the debug tunnel and whether the target core uses I-cache prefetch. For a mixed kernel, it selects one file for each core type.

   | Kernel uses printing or the debug tunnel | Target core uses I-cache prefetch | Aggregate file |
   |------------------------------------------|-----------------------------------|----------------|
   | No | No | `meta_op.<core>.c310.bc` |
   | Yes | No | `meta_op.<core>.print.c310.bc` |
   | No | Yes | `meta_op.<core>.icache.c310.bc` |
   | Yes | Yes | `meta_op.<core>.print.icache.c310.bc` |

   `<core>` is `aic` or `aiv`. All four files include the bitcode compiled from `icache_status.cpp`, which reads I-cache status.

The default cache directory is `~/.cache/catlass/bc/<cache_key>/`. The CLI prints the actual path on the `cache` line.

---

## How to Extend: Adding a New copy Route

Having understood the bc integration mechanism, adding a new route (for example a new layout combination) is a "three-way alignment":

1. **Route table**: add a match in `getCopyRouteCallee` of [TlaTensorToMemref.cpp](../../../../csrc/mlir/lib/Passes/TlaTensorToMemref.cpp) that returns the new stub name `copy_<src>_<slayout>_to_<dst>_<dlayout>_<elemSuffix>`.
2. **Stub implementation**: add `void _mlir_ciface_copy_<...>(...)` in [csrc/mlir/bc/Cube/dma.cpp](../../../../csrc/mlir/bc/Cube/dma.cpp) (or Vector/dma.cpp) that delegates to the corresponding `Catlass::Gemm::Tile::*Tla` template; if the template does not exist, first implement it under [include/catlass/gemm/tile/ascend950/](../../../../../../include/catlass/gemm/tile/ascend950/) — **this is exactly where the reuse value of the C++ library lies: in most cases the template already exists and only a layer of stub wrapping is needed.**
3. **Rebuild bc**: in an environment with CATLASS Python installed, run `python -m catlass.bc_compile --force` so the cached `meta_op.*.c310.bc` includes the new stub (artifact path is the CLI `cache : …` line).

For a new layout or element-type combination, update the corresponding frontend validation in [core_api.py](../../../../catlass/core_api.py). For a new address-space pair, also check the frontend region route table and the region checks in [`CopyOp::verify`](../../../../csrc/mlir/lib/Dialect/Tla/IR/TlaOps.cpp).

`getCopyRouteCallee` returns the target symbol for the MLIR `func.call`. The C++ stub uses that symbol with the `_mlir_ciface_` prefix. Lowering marks the declaration with `llvm.emit_c_interface` for the C interface and `hacc.always_inline` for inlining.

---

## Key File Index

| Stage | File | Key location |
|------|------|---------|
| op definition | [TlaMemoryOps.td](../../../../csrc/mlir/include/Dialect/Tla/IR/TlaMemoryOps.td) | `Tla_CopyOp` |
| frontend construction | [core_api.py](../../../../catlass/core_api.py) | `copy`, `_SUPPORTED_CUBE_COPY_ROUTES`, `_SUPPORTED_VECTOR_COPY_ROUTES` |
| parameter definition | [params.py](../../../../catlass/params.py) | `CopyL0C2DstParams`, `CopyPadParams` |
| address space | [address_space.py](../../../../catlass/address_space.py) | `AddressSpace` |
| C++ verifier | [TlaOps.cpp](../../../../csrc/mlir/lib/Dialect/Tla/IR/TlaOps.cpp) | `CopyOp::verify` |
| pass pipeline | [PassRegistry.cpp](../../../../csrc/mlir/lib/Passes/PassRegistry.cpp) | `buildTlaPipeline` |
| cube copy lowering | [TlaCubeRegionPass.cpp](../../../../csrc/mlir/lib/Passes/TlaCubeRegionPass.cpp) | `LowerTlaCopyPattern` |
| vector copy lowering | [TlaVectorRegionCommon.cpp](../../../../csrc/mlir/lib/Passes/TlaVectorRegionCommon.cpp) | `LowerCopyPattern` |
| route selection/payload | [TlaTensorToMemref.cpp](../../../../csrc/mlir/lib/Passes/TlaTensorToMemref.cpp) | `getCopyRouteCallee` |
| C++ move templates | [include/catlass/gemm/tile/ascend950/](../../../../../../include/catlass/gemm/tile/ascend950/) | `copy_gm_to_l1.hpp`, `copy_l0c_to_gm.hpp`, etc. |
| stub implementation (cube) | [csrc/mlir/bc/Cube/dma.cpp](../../../../csrc/mlir/bc/Cube/dma.cpp) | `REGISTER_GM_TO_L1`, `copyGMToL1` |
| stub implementation (vector) | [csrc/mlir/bc/Vector/dma.cpp](../../../../csrc/mlir/bc/Vector/dma.cpp) | - |
| bc stub install | [csrc/mlir/bc/CMakeLists.txt](../../../../csrc/mlir/bc/CMakeLists.txt) | install stubs / headers into the wheel prefix |
| bc compile entry | [bc_compile.py](../../../../catlass/bc_compile.py) | `python -m catlass.bc_compile [--force]` |
| bc linking (in-process hivmc) | [execution.py](../../../../catlass/execution.py), [compiler_bridge.py](../../../../catlass/compiler_bridge.py) | `compile_module_to_kernel` -> `bishengir::runHIVMCCompile`; `_resolve_hivm_template_bitcode` |
| IR form samples | [tests/lit/copy/copy-l0c-to-gm-atomic-f32.mlir](../../../../tests/lit/copy/copy-l0c-to-gm-atomic-f32.mlir), [tests/lit/tensor/make-tensor-copy-gm-l1-zn.mlir](../../../../tests/lit/tensor/make-tensor-copy-gm-l1-zn.mlir) | `copy-l0c-to-gm-atomic-f32.mlir`, `make-tensor-copy-gm-l1-zn.mlir` |

---

## Appendix: One Diagram Summarizing the Full bc Integration Chain of `tla.copy`

```
tla.copy(l1_a, gm_a)                           ← user Python
        │ core_api.copy() emit
        ▼
"tla.copy"(%l1, %gm) : <l1 zN>, <gm RowMajor>   ← tla dialect IR
        │ tla-cube-region pass (LowerTlaCopyPattern)
        │   getCopyRouteCallee() -> "copy_gm_RowMajor_to_l1_zN_float"
        │   buildCopyPayloadForRoute() -> 2 * 12 i64; appendGmCachePolicyOperand() -> i64
        ▼
func.call @copy_gm_RowMajor_to_l1_zN_float(src, dst, …payload)   ← lowered MLIR
        │ in-process hivmc links <path to meta_op.aic.c310.bc>
        │ links _mlir_ciface_copy_gm_RowMajor_to_l1_zN_float built from Cube/dma.cpp
        ▼
kernel.o
```
