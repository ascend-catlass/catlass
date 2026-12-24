// RUN: %tla_compile %s --emit=mlir --mlir-print-ir-after=tla-lower-ptr -o /dev/null 2>&1 | %filecheck %s --check-prefix=PTR
// RUN: %tla_compile %s --emit=mlir -o - | %filecheck %s --check-prefix=FINAL

// Scalar GM atomic_max / atomic_min keep TLA ops through tla-lower-ptr
// (!tla.ptr -> i64 byte address) and lower in tla-lower-scalar-ops to
// ALWAYS_INLINE AIC_OR_AIV bitcode helpers. Not Pure: repeated calls survive CSE.

// FINAL-DAG: func.func private @_mlir_ciface_tla_atomic_max_s32(i64, i32) -> i32 attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIC_OR_AIV>}
// FINAL-DAG: func.func private @_mlir_ciface_tla_atomic_max_u32(i64, i32) -> i32 attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIC_OR_AIV>}
// FINAL-DAG: func.func private @_mlir_ciface_tla_atomic_max_f32(i64, f32) -> f32 attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIC_OR_AIV>}
// FINAL-DAG: func.func private @_mlir_ciface_tla_atomic_max_s64(i64, i64) -> i64 attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIC_OR_AIV>}
// FINAL-DAG: func.func private @_mlir_ciface_tla_atomic_max_u64(i64, i64) -> i64 attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIC_OR_AIV>}
// FINAL-DAG: func.func private @_mlir_ciface_tla_atomic_min_s32(i64, i32) -> i32 attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIC_OR_AIV>}
// FINAL-DAG: func.func private @_mlir_ciface_tla_atomic_min_u32(i64, i32) -> i32 attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIC_OR_AIV>}
// FINAL-DAG: func.func private @_mlir_ciface_tla_atomic_min_f32(i64, f32) -> f32 attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIC_OR_AIV>}
// FINAL-DAG: func.func private @_mlir_ciface_tla_atomic_min_s64(i64, i64) -> i64 attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIC_OR_AIV>}
// FINAL-DAG: func.func private @_mlir_ciface_tla_atomic_min_u64(i64, i64) -> i64 attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIC_OR_AIV>}

// PTR-LABEL: func.func @extreme_i32_cse
// PTR: tla.arch.atomic_max {{.*}} : i64, i32 -> i32
// PTR: tla.arch.atomic_max {{.*}} : i64, i32 -> i32
// PTR: tla.arch.atomic_min {{.*}} : i64, i32 -> i32
// FINAL-LABEL: func.func @extreme_i32_cse
// FINAL-COUNT-2: call @_mlir_ciface_tla_atomic_max_s32(
// FINAL: call @_mlir_ciface_tla_atomic_min_s32(
// FINAL-NOT: tla.arch.atomic_

// PTR-LABEL: func.func @extreme_u32_loop
// PTR: scf.for {{.*}} iter_args({{.*}}) -> (i64)
// PTR: tla.arch.atomic_max {{.*}} : i64, ui32 -> ui32
// PTR: tla.arch.atomic_min {{.*}} : i64, ui32 -> ui32
// FINAL-LABEL: func.func @extreme_u32_loop
// FINAL: call @_mlir_ciface_tla_atomic_max_u32({{.*}}) : (i64, i32) -> i32
// FINAL: call @_mlir_ciface_tla_atomic_min_u32({{.*}}) : (i64, i32) -> i32

// PTR-LABEL: func.func @extreme_f32
// FINAL-LABEL: func.func @extreme_f32
// FINAL: call @_mlir_ciface_tla_atomic_max_f32({{.*}}) : (i64, f32) -> f32
// FINAL: call @_mlir_ciface_tla_atomic_min_f32({{.*}}) : (i64, f32) -> f32

// PTR-LABEL: func.func @extreme_i64_offset
// PTR: arith.constant 8 : i64
// PTR: arith.muli
// PTR: arith.addi
// PTR: tla.arch.atomic_max {{.*}} : i64, i64 -> i64
// FINAL-LABEL: func.func @extreme_i64_offset
// FINAL: call @_mlir_ciface_tla_atomic_max_s64({{.*}}) : (i64, i64) -> i64
// FINAL: call @_mlir_ciface_tla_atomic_min_s64({{.*}}) : (i64, i64) -> i64

// PTR-LABEL: func.func @extreme_u64
// FINAL-LABEL: func.func @extreme_u64
// FINAL: call @_mlir_ciface_tla_atomic_max_u64({{.*}}) : (i64, i64) -> i64
// FINAL: call @_mlir_ciface_tla_atomic_min_u64({{.*}}) : (i64, i64) -> i64

// FINAL-LABEL: func.func @max_s32_cube
// FINAL-SAME: hivm.func_core_type = #hivm.func_core_type<AIC>
// FINAL: call @_mlir_ciface_tla_atomic_max_s32({{.*}}) : (i64, i32) -> i32

!gm_i32 = !tla.tensor<!tla.layout<!tla.shape<8>, !tla.stride<1>, !tla.shape<8>, RowMajor>, !tla.coord<0>, !tla.ptr<i32, gm, 4>>
!gm_u32 = !tla.tensor<!tla.layout<!tla.shape<8>, !tla.stride<1>, !tla.shape<8>, RowMajor>, !tla.coord<0>, !tla.ptr<ui32, gm, 4>>
!gm_f32 = !tla.tensor<!tla.layout<!tla.shape<8>, !tla.stride<1>, !tla.shape<8>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, gm, 4>>
!gm_i64 = !tla.tensor<!tla.layout<!tla.shape<8>, !tla.stride<1>, !tla.shape<8>, RowMajor>, !tla.coord<0>, !tla.ptr<i64, gm, 8>>
!gm_u64 = !tla.tensor<!tla.layout<!tla.shape<8>, !tla.stride<1>, !tla.shape<8>, RowMajor>, !tla.coord<0>, !tla.ptr<ui64, gm, 8>>

module {
  func.func @extreme_i32_cse(%m: memref<8xi32, #hivm.address_space<gm>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c8 = arith.constant 8 : index
    %d = tla.tensor_desc %m shape [%c1, %c8, %c1, %c1] stride [%c8, %c1, %c1, %c1] origin_shape [%c1, %c8] coord [%c0, %c0] : memref<8xi32, #hivm.address_space<gm>> -> !gm_i32
    "tla.vector"() ({
      %p = tla.tensor_ptr %d : !gm_i32 -> !tla.ptr<i32, gm, 4>
      %v = arith.constant 1 : i32
      %a = tla.arch.atomic_max %p, %v : !tla.ptr<i32, gm, 4>, i32 -> i32
      %b = tla.arch.atomic_max %p, %v : !tla.ptr<i32, gm, 4>, i32 -> i32
      %c = tla.arch.atomic_min %p, %v : !tla.ptr<i32, gm, 4>, i32 -> i32
      tla.scalar_store %d[%c0], %a : !gm_i32, i32
      tla.scalar_store %d[%c1], %b : !gm_i32, i32
      tla.scalar_store %d[%c2], %c : !gm_i32, i32
    }) : () -> ()
    return
  }

  func.func @extreme_u32_loop(%m: memref<8xui32, #hivm.address_space<gm>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %d = tla.tensor_desc %m shape [%c1, %c8, %c1, %c1] stride [%c8, %c1, %c1, %c1] origin_shape [%c1, %c8] coord [%c0, %c0] : memref<8xui32, #hivm.address_space<gm>> -> !gm_u32
    "tla.vector"() ({
      %p0 = tla.tensor_ptr %d : !gm_u32 -> !tla.ptr<ui32, gm, 4>
      %vs = arith.constant 1 : i32
      %v = builtin.unrealized_conversion_cast %vs : i32 to ui32
      scf.for %i = %c0 to %c4 step %c1 iter_args(%p = %p0) -> (!tla.ptr<ui32, gm, 4>) {
        %a = tla.arch.atomic_max %p, %v : !tla.ptr<ui32, gm, 4>, ui32 -> ui32
        %b = tla.arch.atomic_min %p, %v : !tla.ptr<ui32, gm, 4>, ui32 -> ui32
        tla.scalar_store %d[%c0], %a : !gm_u32, ui32
        tla.scalar_store %d[%c1], %b : !gm_u32, ui32
        %next = tla.ptr_add %p, %c1 : !tla.ptr<ui32, gm, 4>, index -> !tla.ptr<ui32, gm, 4>
        scf.yield %next : !tla.ptr<ui32, gm, 4>
      }
    }) : () -> ()
    return
  }

  func.func @extreme_f32(%m: memref<8xf32, #hivm.address_space<gm>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %d = tla.tensor_desc %m shape [%c1, %c8, %c1, %c1] stride [%c8, %c1, %c1, %c1] origin_shape [%c1, %c8] coord [%c0, %c0] : memref<8xf32, #hivm.address_space<gm>> -> !gm_f32
    "tla.vector"() ({
      %p = tla.tensor_ptr %d : !gm_f32 -> !tla.ptr<f32, gm, 4>
      %v = arith.constant 1.000000e+00 : f32
      %a = tla.arch.atomic_max %p, %v : !tla.ptr<f32, gm, 4>, f32 -> f32
      %b = tla.arch.atomic_min %p, %v : !tla.ptr<f32, gm, 4>, f32 -> f32
      tla.scalar_store %d[%c0], %a : !gm_f32, f32
      tla.scalar_store %d[%c1], %b : !gm_f32, f32
    }) : () -> ()
    return
  }

  func.func @extreme_i64_offset(%m: memref<8xi64, #hivm.address_space<gm>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c8 = arith.constant 8 : index
    %d = tla.tensor_desc %m shape [%c1, %c8, %c1, %c1] stride [%c8, %c1, %c1, %c1] origin_shape [%c1, %c8] coord [%c0, %c0] : memref<8xi64, #hivm.address_space<gm>> -> !gm_i64
    "tla.vector"() ({
      %p = tla.tensor_ptr %d : !gm_i64 -> !tla.ptr<i64, gm, 8>
      %p2 = tla.ptr_add %p, %c2 : !tla.ptr<i64, gm, 8>, index -> !tla.ptr<i64, gm, 8>
      %v = arith.constant 1 : i64
      %a = tla.arch.atomic_max %p2, %v : !tla.ptr<i64, gm, 8>, i64 -> i64
      %b = tla.arch.atomic_min %p2, %v : !tla.ptr<i64, gm, 8>, i64 -> i64
      tla.scalar_store %d[%c0], %a : !gm_i64, i64
      tla.scalar_store %d[%c1], %b : !gm_i64, i64
    }) : () -> ()
    return
  }

  func.func @extreme_u64(%m: memref<8xui64, #hivm.address_space<gm>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %d = tla.tensor_desc %m shape [%c1, %c8, %c1, %c1] stride [%c8, %c1, %c1, %c1] origin_shape [%c1, %c8] coord [%c0, %c0] : memref<8xui64, #hivm.address_space<gm>> -> !gm_u64
    "tla.vector"() ({
      %p = tla.tensor_ptr %d : !gm_u64 -> !tla.ptr<ui64, gm, 8>
      %vs = arith.constant 1 : i64
      %v = builtin.unrealized_conversion_cast %vs : i64 to ui64
      %a = tla.arch.atomic_max %p, %v : !tla.ptr<ui64, gm, 8>, ui64 -> ui64
      %b = tla.arch.atomic_min %p, %v : !tla.ptr<ui64, gm, 8>, ui64 -> ui64
      tla.scalar_store %d[%c0], %a : !gm_u64, ui64
      tla.scalar_store %d[%c1], %b : !gm_u64, ui64
    }) : () -> ()
    return
  }

  "tla.func"() ({
  ^bb0(%d: !gm_i32):
    "tla.cube"() ({
      %p = tla.tensor_ptr %d : !gm_i32 -> !tla.ptr<i32, gm, 4>
      %v = arith.constant 1 : i32
      %old = tla.arch.atomic_max %p, %v : !tla.ptr<i32, gm, 4>, i32 -> i32
      %c0 = arith.constant 0 : index
      tla.scalar_store %d[%c0], %old : !gm_i32, i32
    }) : () -> ()
    "tla.return"() : () -> ()
  }) {function_type = (!gm_i32) -> (), sym_name = "max_s32_cube"} : () -> ()
}
