---
nav_order: 5
---

# CATLASS Python API Quick Reference

This task-based index covers common APIs for explicit hardware programming with CATLASS Python. It is not a complete API listing. See the [Program Lifecycle Reference](runtime/index.md) and [Language Reference](language/index.md) for full signatures and constraints.

Context labels: **Host** means a Python script outside `@tla.kernel`; **kernel** means inside a `@tla.kernel` function; **Cube** and **Vector** identify `tla.cube()` and `tla.vector()` regions; **SIMD** and **SIMT** identify the corresponding `tla.vec.func` modes.

## 1. Getting Started

| Entry | Purpose | Context or key constraint |
| --- | --- | --- |
| [Quick Start](../quick_start.md#catlass-python-quick-start) | Install the package and run the first kernel. | Host; check the product, CANN, and Python requirements. |
| [Syntax Constraints](../kernel_development/core_concepts/syntax_guide.md#dynamic-and-static-values-branches-and-loops) | Distinguish compile-time values and expansion from runtime values and control flow. | Kernel and `@tla.jit` helper code supports only the documented Python syntax. |
| [Layout](../kernel_development/core_concepts/layout.md#overview) | Understand static and dynamic layouts, logical extents, and physical storage. | Host layout metadata participates in compilation; Kernel code reads the resulting layout. |
| [Compile and Launch](../kernel_development/core_concepts/compile_and_launch.md#basic-flow) | Follow the compile-then-launch flow. | Host; compile with type samples and launch with tensors bound to real NPU buffers. |

## 2. Host Lifecycle

| API | Purpose | Context or key constraint |
| --- | --- | --- |
| [`@tla.kernel`](runtime/kernel_entry.md#tlakernel) | Declare a kernel entry and obtain a `TlaJitFunction`. | Host decorator; the body is not executed on the Host, and direct invocation is disabled. Compile before launch. |
| [`@tla.jit`](runtime/kernel_entry.md#tlajit) | Declare a device helper inlined during kernel lowering. | Declared on the Host; no standalone `compile` or `dump_mlir`, and no recursive helper calls. |
| [`@tla.extern`](runtime/kernel_entry.md#tlaextern) | Declare an Ascend C ABI entry implemented by inline source. | Host declaration; calls belong in one Cube or Vector region, including SIMD VFs. SIMT VFs are unsupported. |
| [`tla.compile`](runtime/compile_launch.md#tlacompile) | Compile a kernel from type samples and return a `JitCompiledFunction`. | Host; samples need not be bound NPU buffers. Launch options such as `block_num` and `stream` belong to the compiled call. |
| [`tla.JitCompiledFunction.__call__`](runtime/compile_launch.md#tlajitcompiledfunction__call__) | Launch a compiled kernel and reuse its executor and binary. | Host; tensor arguments must be bound NPU buffers. `make_fake_tensor` results cannot be launched. |
| [`tla.from_dlpack`](runtime/host_tensor.md#tlafrom_dlpack) | Bind a DLPack tensor as a TLA Host tensor without copying device data. | `layout_tag` is required for all inputs, including 4D packed NZ views. NPU buffers support launch. CPU buffers provide compile-only metadata. |
| [`tla.make_tensor`](runtime/host_tensor.md#tlamake_tensor) | Dual-mode Host bind via `tla.make_ptr` + `tla.make_layout`. | Host path skips DLPack; Kernel path still emits IR. |
| [`tla.make_fake_tensor`](runtime/host_tensor.md#tlamake_fake_tensor) | Create a metadata-only compile sample. | Host; no device buffer and no launch. Shape-related inputs are Python integer trees, not Kernel layout values. |

## 3. Tensor, Layout, and Pointer

| API | Purpose | Context or key constraint |
| --- | --- | --- |
| [`tla.make_shape`](language/layout_tensor.md#tlamake_shape) | Build a logical or nested physical shape. | Kernel / Host same type; nested physical shapes for `zN` / `nZ` / … |
| [`tla.make_coord`](language/layout_tensor.md#tlamake_coord) | Build a coordinate tree. | Kernel / Host same type; consumer APIs decide tile vs element meaning. |
| [`tla.make_stride`](language/layout_tensor.md#tlamake_stride) | Build a stride tree. | Kernel / Host same type; nesting and values must match shape and layout tag. |
| [`tla.make_layout`](language/layout_tensor.md#tlamake_layout) | Compose shape, stride, logical origin, and layout tag. | Kernel / Host same type; Host via `make_shape` / `make_stride`. |
| [`tla.make_layout_with_tag`](language/layout_tensor.md#tlamake_layout_with_tag) | Remap a flat logical shape for a 2D matrix or a 3D batch of matrices using an element type and layout tag. | Kernel. Use with `make_tensor` for on-chip storage or a GM buffer containing prepacked `zN` or `nZ` data. |
| [`tla.tile_view`](language/layout_tensor.md#tlatile_view) | Create a tile view without copying the source buffer. | Kernel; coordinates use tile granularity. |
| [`tla.get_tile`](language/layout_tensor.md#tlaget_tile) | Extract a 2D or 3D sub-tile that shares the source buffer. | Kernel. Pass flat element offsets and a flat shape. Cropping trims the extent but does not clamp out-of-range offsets. |
| [`tla.make_tensor`](language/layout_tensor.md#tlamake_tensor) | Combine a pointer, layout, and optional coordinate into a tensor. | Kernel; pointer dtype and address space must match. Runnable kernels require backing storage. |
| [`tla.make_tensor_like`](language/layout_tensor.md#tlamake_tensor_like) | Reuse reference-tile metadata on another pointer, optionally changing the layout tag. | Kernel; destination pointers must be on-chip. |
| [`tla.make_ptr`](language/layout_tensor.md#tlamake_ptr) | Construct a typed pointer from an address. | Kernel / Host same type; Host accepts a Python int address. |
| [`tla.recast_ptr`](language/layout_tensor.md#tlarecast_ptr) | Reinterpret a pointer's element type. | Kernel; address and swizzle remain unchanged. |

## 4. Data Movement and Matrix Compute

| API | Purpose | Context or key constraint |
| --- | --- | --- |
| [`tla.copy`](language/data_movement/index.md#tlacopy) | Copy tiles between supported global and on-chip memory routes. | Kernel / Cube or Vector; route, layout, dtype, alignment, and origin-shape rules apply. Not available inside SIMT. |
| [`tla.Tensor.load`](language/data_movement/index.md#tlatensorload) | Load a UB tile into vector or mask SSA. | Kernel / Vector / SIMD; inside `tla.vec.func`, with a UB source tile. |
| [`tla.Tensor.store`](language/data_movement/index.md#tlatensorstore) | Store vector or mask SSA into a UB tile. | Kernel / Vector / SIMD; inside `tla.vec.func`, with a UB destination tile. |
| [`tla.Tensor.fill`](language/data_movement/l1_fill.md) | Fill an L1 tile with a numeric constant. | Kernel / Cube; 16/32-bit operands and FP4/FP8 use `zN`/`nZ`; E8M0 uses `zZMxScale`/`nNMxScale` and requires an exact positive power of two. |
| [`tla.Tensor.__getitem__`](language/data_movement/scalar_get.md) | Read one element as a scalar. | Kernel; GM, UB, or rmem, `RowMajor`, `ColumnMajor` or `VectorLayout`. The logical rank of GM and UB is 1 or 2, and the number of rmem indices matches the logical dimensions. UB access requires Vector; SIMT uses per-thread element access. |
| [`tla.Tensor.__setitem__`](language/data_movement/scalar_set.md) | Write one scalar element. | Kernel; same tensor restrictions as element reads. A `Numeric` value must match the tensor element type exactly. |
| [`tla.mmad`](language/matrix.md#tlammad) | Multiply and accumulate matrix tiles. | Kernel / Cube; accumulator and operands must be matching L0 tiles with supported dtype combinations. |
| [`tla.mmad_mx`](language/matrix.md#tlammad_mx) | Multiply and accumulate microscaling matrix tiles. | Kernel / Cube; matching L0 tiles, fp32 accumulator, and both operands loaded by `tla.copy(..., scale=...)`. |

## 5. SIMD and SIMT Vector Compute

Both modes run in `tla.vec.func` nested inside `tla.vector()`:

- **SIMD** operates on whole vector registers and masks. Stage data in UB and use `Tensor.load` / `Tensor.store`; this mode fits regular, dense vector work.
- **SIMT** expresses the program of one thread through scalar arithmetic and element access. It uses `thread_block_dim`, permits scalar runtime captures and tensor pointers read through `t.ptr` / `t.ptr_with_coord`, and does not allow register-vector operations, mask operations, `Tensor.load` / `Tensor.store`, or `tla.copy` inside the region.

| API | Purpose | Context or key constraint |
| --- | --- | --- |
| [`tla.vec.func`](language/scopes.md#tlavecfunc) | Select `simd` or `simt` vector execution. | Kernel / Vector; SIMT requires `thread_block_dim`, with at most 2048 threads per block. SIMD rejects this argument. |
| [`tla.Tensor.ptr`](language/simt.md#pointer-access), [`tla.Tensor.ptr_with_coord`](language/simt.md#pointer-access) | Read a tensor's raw storage base or its view-start address. | Kernel / Vector; `ptr_with_coord` requires a linear layout and logical rank 1 or 2, and both support element offset arithmetic. |
| [`tla.create_mask`](language/simd/mask.md#tlacreate_mask), [`tla.update_mask`](language/simd/mask.md#tlaupdate_mask) | Create fixed-pattern or tail masks. | Kernel / Vector / SIMD; register-vector masks are not available in SIMT. |
| [`tla.arch.inplace_mul_add`](language/simd/arithmetic.md#tlaarchinplace_mul_add) | Fused `dst * multiplier + addend`. | SIMD registers; inactive result lanes are zero. |
| [`tla.add`](language/simd/arithmetic.md#tlaadd), [`tla.sub`](language/simd/arithmetic.md#tlasub), [`tla.mul`](language/simd/arithmetic.md#tlamul), [`tla.div`](language/simd/arithmetic.md#tladiv) | Perform element-wise arithmetic. | Kernel / Vector; SIMD uses `VectorSSA`, while SIMT uses per-thread `Numeric` scalars. Execution masks apply to vector forms. |
| [`tla.arch.axpy`](language/simd/arithmetic.md#tlaarchaxpy), [`tla.arch.sub_abs`](language/simd/arithmetic.md#tlaarchsub_abs), [`tla.arch.muls_cast`](language/simd/arithmetic.md#tlaarchmuls_cast) | Compute a scaled sum, an absolute difference, or a multiply followed by FP16 conversion. | Kernel / Vector / SIMD. |
| [`tla.arch.mul_inplace_add`](language/simd/arithmetic.md#tlaarchmul_inplace_add) | Compute `accumulator + lhs * rhs`. | SIMD registers. Inactive result lanes are zero. |
| [`tla.max`](language/simd/arithmetic.md#tlamax), [`tla.min`](language/simd/arithmetic.md#tlamin) | Compute element-wise maxima or minima. | Kernel / Vector; SIMD vector and SIMT scalar forms have their own dtype rules. |
| [`tla.math.log2`](language/simd/arithmetic.md#tlamathlog2) (alias [`tla.log2`](language/simd/arithmetic.md#tlamathlog2)), [`tla.math.log10`](language/simd/arithmetic.md#tlamathlog10) (alias [`tla.log10`](language/simd/arithmetic.md#tlamathlog10)) | Compute base-2 and base-10 logarithms. | SIMD accepts f16/f32 vectors with optional `mask` and `mode`. SIMT accepts f16/bf16/f32 scalars with no mask and the default mode. |
| [`tla.exp`](language/simd/arithmetic.md#tlaexp), [`tla.log`](language/simd/arithmetic.md#tlalog), [`tla.sqrt`](language/simd/arithmetic.md#tlasqrt), [`tla.math.floor`](language/simd/arithmetic.md#tlamathfloor) (same function: [`tla.floor`](language/simd/arithmetic.md#tlamathfloor)), [`tla.math.trunc`](language/simd/arithmetic.md#tlamathtrunc) (same function: [`tla.trunc`](language/simd/arithmetic.md#tlamathtrunc)), [`tla.math.roundeven`](language/simd/arithmetic.md#tlamathroundeven) (same function: [`tla.roundeven`](language/simd/arithmetic.md#tlamathroundeven)), [`tla.math.round`](language/simd/arithmetic.md#tlamathround) (same function: [`tla.round`](language/simd/arithmetic.md#tlamathround)), [`tla.abs`](language/simd/arithmetic.md#tlaabs) | Apply unary math operations. | Kernel / Vector; SIMD uses vectors and SIMT uses scalars. Scalar `exp`, `log`, `floor`, `trunc`, `roundeven`, and `round` are only supported inside `tla.vec.func(mode="simt")`; `tla.math.floor` and `tla.floor` are the same function object, `tla.math.trunc` and `tla.trunc` are the same function object, `tla.math.roundeven` and `tla.roundeven` are the same function object, and `tla.math.round` and `tla.round` are the same function object. Both the vector and SIMT scalar forms accept f16/f32/bf16. `tla.log` takes `mode=tla.params.LogAlgo.*` to select Flush-To-Zero (default) or subnormal handling. |
| [`tla.math.ceil`](language/simd/arithmetic.md#tlamathceil), [`tla.ceil`](language/simd/arithmetic.md#tlamathceil) | Round toward positive infinity and preserve the input dtype. `tla.ceil` is a compatibility alias. | SIMD vectors or SIMT scalars of type f16, bf16, or f32. Only SIMD accepts an execution mask. Unselected lanes are zero. |
| [`tla.math.log1p`](language/simt.md#tlamathlog1p) (same function: [`tla.log1p`](language/simt.md#tlamathlog1p)) | Compute `log(1 + x)` for a per-thread scalar. | Kernel / Vector / SIMT; f32 scalar only; no `VectorSSA` or `mask`. |
| [`tla.math.rsqrt`](language/simt.md#tlamathrsqrt) (same function: [`tla.rsqrt`](language/simt.md#tlamathrsqrt)) | Compute the reciprocal square root of a per-thread scalar. | Kernel / Vector. Accepts f16, bf16, and f32 scalars in a SIMT region. |
| [`tla.math.sin`](language/simd/arithmetic.md#tlamathsin) (alias [`tla.sin`](language/simd/arithmetic.md#tlamathsin)), [`tla.math.cos`](language/simd/arithmetic.md#tlamathcos) (alias [`tla.cos`](language/simd/arithmetic.md#tlamathcos)), [`tla.math.tan`](language/simd/arithmetic.md#tlamathtan) (alias [`tla.tan`](language/simd/arithmetic.md#tlamathtan)) | Compute per-thread sine, cosine, or tangent. | SIMT scalar only. `sin` and `cos` accept `Float16`, `BFloat16`, and `Float32`; `tan` accepts `Float32` only. |
| [`tla.math.erfc`](language/simt.md#tlamatherfc) (alias [`tla.erfc`](language/simt.md#tlamatherfc)), [`tla.math.erfinv`](language/simt.md#tlamatherfinv) (alias [`tla.erfinv`](language/simt.md#tlamatherfinv)), [`tla.math.expm1`](language/simt.md#tlamathexpm1) (alias [`tla.expm1`](language/simt.md#tlamathexpm1)) | Compute the per-thread complementary error function, inverse error function, or `e**x - 1`, respectively. | SIMT scalar only. Each takes and returns `Float32`. |
| [`tla.math.signbit`](language/simt.md#tlamathsignbit) (alias [`tla.signbit`](language/simt.md#tlamathsignbit)) | Test the sign bit of a per-thread f32 scalar. | SIMT scalar only. Takes `Float32`, returns an `Int32` value of `0` or `1`. |
| [`tla.math.asin`](language/simd/arithmetic.md#tlamathasin) (alias [`tla.asin`](language/simd/arithmetic.md#tlamathasin)), [`tla.math.acos`](language/simd/arithmetic.md#tlamathacos) (alias [`tla.acos`](language/simd/arithmetic.md#tlamathacos)), [`tla.math.atan`](language/simd/arithmetic.md#tlamathatan) (alias [`tla.atan`](language/simd/arithmetic.md#tlamathatan)) | Compute per-thread arcsine, arccosine, or arctangent. | SIMT scalar only. Accepts `Float32` only. |
| [`tla.math.sinh`](language/simd/arithmetic.md#tlamathsinh) (alias [`tla.sinh`](language/simd/arithmetic.md#tlamathsinh)), [`tla.math.cosh`](language/simd/arithmetic.md#tlamathcosh) (alias [`tla.cosh`](language/simd/arithmetic.md#tlamathcosh)), [`tla.math.tanh`](language/simd/arithmetic.md#tlamathtanh) (alias [`tla.tanh`](language/simd/arithmetic.md#tlamathtanh)) | Compute per-thread hyperbolic sine, cosine, or tangent. | SIMT scalar only; all accept `Float32` only. |
| [`tla.arch.sub_exp`](language/simd/arithmetic.md#tlaarchsub_exp) | Compute `exp(fp32(lhs) - fp32(rhs))` element-wise with the native ExpSub instruction. | Kernel / Vector / SIMD; accepts matching FP16 or FP32 vectors and returns FP32. |
| [`tla.cmp`](language/simd/compare_select.md#tlacmp) | Compare vector elements and produce a `MaskSSA`. | Kernel / Vector / SIMD; SIMT uses scalar comparison operators that produce `Bool`. |
| [`tla.math.isnan`](language/simt.md#tlamathisnan), [`tla.math.isinf`](language/simt.md#tlamathisinf), [`tla.math.isfinite`](language/simt.md#tlamathisfinite) | Test for NaN, infinity or a finite value. Each function returns a per-thread `Bool`. | Kernel / Vector / SIMT only. `isnan` and `isinf` accept f16, bf16 and f32. `isfinite` accepts only f32. Omit `mask` or pass `None`. The aliases are `tla.isnan`, `tla.isinf` and `tla.isfinite`. |
| [`tla.where`](language/simd/compare_select.md#tlawhere) | Select between two values under a condition. | Kernel / Vector; SIMD uses `MaskSSA`, while SIMT uses a per-thread `Bool`. |
| [`tla.full`](language/simd/fill.md#tlafull), [`tla.arange`](language/simd/fill.md#tlaarange) | Create a constant vector or a lane-index sequence. | Kernel / Vector / SIMD; these register-vector constructors are rejected in SIMT. |
| [`tla.scatter`](language/simd/discrete_aggregate.md#tlascatter) | Scatter register values into UB using element indices. | Kernel / Vector / SIMD; matching source/destination dtype, native unsigned indices, and a 32-byte-aligned destination base. b8 uses even source slots. |
| [`tla.VectorSSA.reduce`](language/simd/discrete_aggregate.md#tlavectorssareduce) | Reduce a vector under a mask to a one-lane fragment. | Kernel / Vector / SIMD; a mask is required. Use `full` to broadcast the fragment. |
| [`tla.VectorSSA.to`](language/simd/type_conversion.md#tlavectorssato) | Convert register-vector element types. | Kernel / Vector / SIMD; supported source and destination types are listed in the full entry. |
| [`tla.Numeric.to`](language/values_types.md#tlanumericto) | Convert a scalar element type. | Kernel; in SIMT this emits the per-thread conversion. There is no per-thread equivalent of register-vector `tla.cast`. |
| [`tla.ceil_div`](language/values_types.md#tlaceil_div) | Divide nonnegative integers and round up. | Host for constants or kernel scalar code. A zero divisor returns zero. |

## 6. Synchronization, Resources, and Debugging

### Synchronization

If you are unsure when synchronization is required, or whether to use a flag or a mutex,
start from the [Synchronization Guide](../kernel_development/core_concepts/sync.md).

| API | Purpose | Context or key constraint |
| --- | --- | --- |
| [`tla.flag`](language/sync.md#tlaflag), [`tla.set_flag`](language/sync.md#tlaset_flag), [`tla.wait_flag`](language/sync.md#tlawait_flag) | Synchronize producer and consumer pipes within a core. | Kernel / Cube or Vector; pair set and wait operations on the flag. |
| [`tla.cross_flag`](language/sync.md#tlacross_flag), [`tla.cross_core_set_flag`](language/sync.md#tlacross_core_set_flag), [`tla.cross_core_wait_flag`](language/sync.md#tlacross_core_wait_flag) | Synchronize across cores. | Kernel / Cube or Vector; set and wait specify their pipes. Mode 4 requires compile-time `aiv_id` 0 or 1 (C1V1: 0 only); modes 0/1/2 require omitting `aiv_id`. |
| [`tla.pipe_barrier`](language/sync.md#tlapipe_barrier) | Insert a barrier on a hardware pipe. | Kernel / Cube or Vector; not available inside SIMT. |
| [`tla.nop`](language/sync.md#tlanop) | Insert a compile-time number of scalar NOPs between 2 all-pipe barriers. | Kernel / Cube or Vector; not inside `tla.vec.func`; `count` must be a compile-time Python `int`; non-positive counts emit nothing. |
| [`tla.sync_all_aiv`](language/sync.md#tlasync_all_aiv) | Synchronize all AIV cores. | Kernel / Vector; inside `tla.vector()`; pipes limited to MTE2 / MTE3 / ALL. |
| [`tla.sync_all`](language/sync.md#tlasync_all) | Synchronize the AIC and all AIV cores of a MIX kernel. | Kernel / Cube or Vector; MIX kernels with `core_ratio` only; write one call on each of the cube and vector sides and pair them. |
| [`tla.mutex`](language/sync.md#tlamutex), [`tla.mutex_guard`](language/sync.md#tlamutex_guard), [`tla.mutex_lock`](language/sync.md#tlamutex_lock), [`tla.mutex_unlock`](language/sync.md#tlamutex_unlock) | Protect a named resource with explicit locking or a scoped guard. | Kernel / Cube or Vector for lock operations; a guard block must emit `copy` or `mmad` and must not explicitly lock or unlock. |
| [`tla.local_mem_bar`](language/sync.md#tlalocal_mem_bar) | Order accesses between local-memory types. | Kernel / Vector / SIMD; inside `tla.vec.func`, with a supported `MemType` pair. Not available in SIMT. |
| [`tla.data_sync_barrier`](language/sync.md#tladata_sync_barrier) | Wait for earlier memory accesses of a storage domain (GM / UB) to complete. | Kernel / Cube or Vector; not inside `tla.vec.func`; `UB` rejected in `tla.cube()`; covers GM and UB only, not L1/L0 buffers. Cross-core visibility applies to GM accesses that bypass the D-cache, such as `tla.arch.store_bypass_dcache` and `tla.arch.load_bypass_dcache`. |
| [`tla.arch.sync_threads`](language/system.md#tlaarchsync_threads) | Synchronize threads in one SIMT block. | Kernel / Vector / SIMT; every thread must reach the barrier. It is not a cross-core or pipe barrier. |

### Resources and Debugging

| API | Purpose | Context or key constraint |
| --- | --- | --- |
| [`tla.allocate`](language/resources.md#tlaallocate) | Allocate on-chip scratch and return a typed pointer. | Kernel; static shape and on-chip address space only. For SIMT scratch accessed through `tensor[i]`, allocate it and build the view outside the SIMT region. |
| [`tla.arch.block_idx`](language/system.md#tlaarchblock_idx), [`tla.arch.block_num`](language/system.md#tlaarchblock_num) | Read the launch block index or block count. | Kernel; these describe AI Core blocks, not SIMT threads. |
| [`tla.arch.sub_block_num`](language/system.md#tlaarchsub_block_num) | Read the configured core count per logical AI Core for the executing core type. | Kernel scalar code. Returns `tla.Int64`. |
| [`tla.arch.thread_idx`](language/system.md#tlaarchthread_idx), [`tla.arch.thread_block_dim`](language/system.md#tlaarchthread_block_dim) | Read SIMT thread coordinates or thread-block extents. | Kernel / Vector / SIMT only. |
| [`tla.arch.get_capacity_in_bytes`](language/system.md#tlaarchget_capacity_in_bytes) | Query an on-chip memory capacity for the compile target. | Host or kernel; evaluated as a compile-time constant. On-chip address spaces only; compiler reservations still apply to usable UB. |
| [`tla.arch.get_vec_len_in_bytes`](language/system.md#tlaarchget_vec_len_in_bytes) | Return the vector register length in bytes. | Ascend 950 (3510). Returns a Python `int` on the host or during kernel tracing. |
| [`tla.arch.get_datablock_size_in_bytes`](language/system.md#tlaarchget_datablock_size_in_bytes) | Return the size of one DataBlock in bytes. | Ascend 950 (3510). Returns a Python `int` on the host or during kernel tracing. |
| [`tla.arch.get_dyn_ub`](language/system.md#tlaarchget_dyn_ub) | Obtain the dynamic UB pointer whose size is supplied at launch. | Kernel; at most one region per kernel. Pass launch `ub=` for the required bytes; kernel-side extents are not bounds-checked. |
| [`tla.arch.clear_ar`](language/system.md#tlaarchclear_ar), [`tla.arch.get_ar`](language/system.md#tlaarchget_ar) | Clear AR or read the byte count recorded by vector compression. | Kernel / Vector, AIV only. Write the clear inside `tla.vec.func(mode="simd")` or directly in `tla.vector()`; the read goes outside `tla.vec.func`, after the producing sequence completes. |
| [`tla.TlaJitFunction.dump_mlir`](runtime/compile_launch.md#tlatlajitfunctiondump_mlir) | Return frontend TLA IR without building or launching a binary. | Host; type samples follow the same rules as compilation. |
| [`tla.print`](language/debug.md#tlaprint) | Print scalars, formatted strings, or Tensor/register prefixes. | Kernel / Cube or Vector, including `vec.func`. SIMD: scalars/registers/UB; SIMT: scalars/GM/UB. See the API entry for dtype, length, and synchronization rules. |
| [`tla.trap`](language/debug.md#tlatrap) | Terminate the AI Core with a trap exception so the kernel launch fails. | Kernel / the kernel body itself, Cube, or Vector scalar code; not supported inside `vec.func`. Unconditional and does not return; outputs are undefined and the stream/context is unrecoverable, so exit the process. |

## 7. `tla_dist` distributed communication

`tla_dist` is the distributed communication entry point for CATLASS Python. This section groups the APIs into five topics. See [Atomic and Signal Operations](language/distribution/amo.md), [Collective Synchronization](language/distribution/collective.md), [PE Queries and Completion Waits](language/distribution/direct.md), [Symmetric-Memory Views](language/distribution/mem.md), and [One-Sided Remote Memory Access](language/distribution/rma.md) for complete signatures, constraints, and examples.

### Atomic and Signal Operations

| API | Purpose | Context or key constraints |
| --- | --- | --- |
| [`tla_dist.signal_op`](language/distribution/amo.md#tla_dist.signal_op) | Apply SET or ADD to one signal word on a selected PE. | Kernel / Vector; the signal word is in symmetric GM, and ADD is limited by hardware atomic support and dtype constraints. |
| [`tla_dist.signal_wait`](language/distribution/amo.md#tla_dist.signal_wait) | Read a local signal word and block until the comparison is true, returning the observed value. | Kernel / Vector; the wait object is a local GM signal word. |
| [`tla_dist.wait_op`](language/distribution/amo.md#tla_dist.wait_op) | Read a local signal word and block until the explicit comparison is true. | Kernel / Vector; call only in the scalar region of `tla.vector()`. |
| [`tla_dist.wait`](language/distribution/amo.md#tla_dist.wait) | Wait until a local signal word differs from the specified value. | Kernel / Vector; call only in the scalar region of `tla.vector()`. |
| [`tla_dist.params.SignalParams`](language/distribution/amo.md#signalparams) | Describe the UB workspace and event ID used by signal operations. | Keep these resources non-overlapping across calls on one AIV. |

### Collective Synchronization

| API | Purpose | Context or key constraints |
| --- | --- | --- |
| [`tla_dist.sync`](language/distribution/collective.md#tla_dist.sync), [`tla_dist.sync_all`](language/distribution/collective.md#tla_dist.sync_all) | Wait for arrival within a team or across all PEs. | Kernel / Vector; arrival synchronization does not drain outstanding transfers. |
| [`tla_dist.barrier`](language/distribution/collective.md#tla_dist.barrier), [`tla_dist.barrier_all`](language/distribution/collective.md#tla_dist.barrier_all) | Drain the selected transport, then wait for arrival within a team or across all PEs. | Kernel / Vector; `auto` or `rdma` requires a UB workspace and event ID, while MTE uses `sync`. |
| [`tla_dist.params.SyncParams`](language/distribution/collective.md#syncparams) | Select the collective transport, UB workspace, and event ID. | `mte` may omit resources; `auto` and `rdma` require explicit resources. |

### PE Queries and Completion Waits

| API | Purpose | Context or key constraints |
| --- | --- | --- |
| [`tla_dist.my_pe`](language/distribution/direct.md#tla_dist.my_pe), [`tla_dist.n_pes`](language/distribution/direct.md#tla_dist.n_pes), [`tla_dist.team_my_pe`](language/distribution/direct.md#tla_dist.team_my_pe), [`tla_dist.team_n_pes`](language/distribution/direct.md#tla_dist.team_n_pes) | Query the PE rank and size in WORLD or a team. | Kernel / Vector or a `tla.vec.func(mode="simt")` region; returns a device-side integer. |
| [`tla_dist.has_credit`](language/distribution/direct.md#tla_dist.has_credit) | Query whether a UDMA queue has at least the requested WQE blocks available. | Kernel / Vector or a `tla.vec.func(mode="simt")` region; only applies to UDMA parameters. |
| [`tla_dist.quiet`](language/distribution/direct.md#tla_dist.quiet), [`tla_dist.quiet_warp`](language/distribution/direct.md#tla_dist.quiet_warp), [`tla_dist.quiet_block`](language/distribution/direct.md#tla_dist.quiet_block) | Wait until submitted remote transfers reach the relevant completion point. | Kernel / Vector or SIMT; parameters and call scope must match the communication API. |

### Symmetric-Memory Views

| API | Purpose | Context or key constraints |
| --- | --- | --- |
| [`tla_dist.get_peer_tensor`](language/distribution/mem.md#tla_dist.get_peer_tensor) | Obtain a borrowed symmetric-GM view on a selected PE. | Kernel / Vector; address translation only, with no copy or synchronization, and the view cannot be passed to another API that takes `pe`. |

### One-Sided Remote Memory Access

| API | Purpose | Context or key constraints |
| --- | --- | --- |
| [`tla_dist.p`](language/distribution/rma.md#tla_dist.p), [`tla_dist.g`](language/distribution/rma.md#tla_dist.g) | Write or read one scalar in remote symmetric memory. | Kernel / Vector or a `tla.vec.func(mode="simt")` region; addresses must belong to SHMEM symmetric memory. |
| [`tla_dist.put`](language/distribution/rma.md#tla_dist.put), [`tla_dist.get`](language/distribution/rma.md#tla_dist.get) | Submit blocking tile transfers. | Kernel / Vector or SIMT; parameters select MTE, UDMA, or RDMA in scalar scope. |
| [`tla_dist.put_nbi`](language/distribution/rma.md#tla_dist.put_nbi), [`tla_dist.get_nbi`](language/distribution/rma.md#tla_dist.get_nbi) | Submit non-blocking tile transfers. | Kernel / Vector or SIMT; UDMA/RDMA requires `quiet` before queue or data reuse. |
| [`tla_dist.put_warp`](language/distribution/rma.md#tla_dist.put_warp), [`tla_dist.get_warp`](language/distribution/rma.md#tla_dist.get_warp), [`tla_dist.put_block`](language/distribution/rma.md#tla_dist.put_block), [`tla_dist.get_block`](language/distribution/rma.md#tla_dist.get_block) | Execute blocking MTE transfers in SIMT warp or block scope. | Kernel / Vector / SIMT; participating threads must execute consistently. |
| [`tla_dist.put_nbi_warp`](language/distribution/rma.md#tla_dist.put_nbi_warp), [`tla_dist.get_nbi_warp`](language/distribution/rma.md#tla_dist.get_nbi_warp), [`tla_dist.put_nbi_block`](language/distribution/rma.md#tla_dist.put_nbi_block), [`tla_dist.get_nbi_block`](language/distribution/rma.md#tla_dist.get_nbi_block) | Submit non-blocking MTE or UDMA transfers in SIMT warp or block scope. | Kernel / Vector / SIMT; participating threads must execute consistently, and UDMA pairs with `quiet_warp` or `quiet_block`. |
| [`tla_dist.params.MTERemoteCopyParams`](language/distribution/rma.md#mteremotecopyparams), [`tla_dist.params.UDMARemoteCopyParams`](language/distribution/rma.md#udmaremotecopyparams), [`tla_dist.params.RDMARemoteCopyParams`](language/distribution/rma.md#rdmaremotecopyparams) | Describe transport workspaces, event IDs, QPs, and submission policy. | Parameters must match the API, call scope, and transport type. |
