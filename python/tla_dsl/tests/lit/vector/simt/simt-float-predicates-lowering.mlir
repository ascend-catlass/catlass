// RUN: %tla_compile %s --mlir-print-ir-after=tla-vector-region-simt -o %t 2>&1 | %filecheck %s \
// RUN:   --implicit-check-not=tla.simt_isnan --implicit-check-not=tla.simt_isinf \
// RUN:   --implicit-check-not=tla.simt_isfinite --implicit-check-not=llvm.intr.is.fpclass \
// RUN:   --implicit-check-not=llvm.fpext --implicit-check-not=llvm.fptrunc \
// RUN:   --implicit-check-not=simt_isfinite_f16 --implicit-check-not=simt_isfinite_bf16

// Each predicate takes the original scalar and returns an i1 for the per-thread select.
!half = !tla.tensor<!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<f16, gm, 2>>
!bfloat = !tla.tensor<!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<bf16, gm, 2>>
!float = !tla.tensor<!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, gm, 4>>

module {
  func.func @float_predicates(%h: memref<1xf16, #hivm.address_space<gm>>,
                              %b: memref<1xbf16, #hivm.address_space<gm>>,
                              %f: memref<1xf32, #hivm.address_space<gm>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %half = tla.tensor_desc %h shape [%c1, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c1, %c1] coord [%c0, %c0] : memref<1xf16, #hivm.address_space<gm>> -> !half
    %bfloat = tla.tensor_desc %b shape [%c1, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c1, %c1] coord [%c0, %c0] : memref<1xbf16, #hivm.address_space<gm>> -> !bfloat
    %float = tla.tensor_desc %f shape [%c1, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c1, %c1] coord [%c0, %c0] : memref<1xf32, #hivm.address_space<gm>> -> !float
    "tla.vec.func"() ({
      %a = tla.simt_load %half[%c0] : <!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<f16, gm, 2>> -> f16
      %x = tla.simt_load %bfloat[%c0] : <!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<bf16, gm, 2>> -> bf16
      %y = tla.simt_load %float[%c0] : <!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, gm, 4>> -> f32
      %nanH = tla.simt_isnan %a : f16
      %infH = tla.simt_isinf %a : f16
      %nanB = tla.simt_isnan %x : bf16
      %infB = tla.simt_isinf %x : bf16
      %nan32 = tla.simt_isnan %y : f32
      %inf32 = tla.simt_isinf %y : f32
      %finite32 = tla.simt_isfinite %y : f32
      %nan16 = arith.ori %nanH, %nanB : i1
      %hasNan = arith.ori %nan16, %nan32 : i1
      %inf16 = arith.ori %infH, %infB : i1
      %hasInf = arith.ori %inf16, %inf32 : i1
      %hasBoth = arith.andi %hasNan, %hasInf : i1
      %keep = arith.andi %hasBoth, %finite32 : i1
      %zero = arith.constant 0.0 : f32
      %result = tla.simt_where %keep, %y, %zero : f32
      tla.simt_store %float[%c0], %result : <!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, gm, 4>>, f32
    }) {mode = "simt", thread_block_dim = array<i64: 1, 1, 1>} : () -> ()
    return
  }
}

// CHECK-DAG: func.func private @_mlir_ciface_tla_simt_isnan_f16(f16) -> i1 {{.*}}#hivm_regbaseintrins.simt_callable
// CHECK-DAG: func.func private @_mlir_ciface_tla_simt_isinf_f16(f16) -> i1 {{.*}}#hivm_regbaseintrins.simt_callable
// CHECK-DAG: func.func private @_mlir_ciface_tla_simt_isnan_bf16(bf16) -> i1 {{.*}}#hivm_regbaseintrins.simt_callable
// CHECK-DAG: func.func private @_mlir_ciface_tla_simt_isinf_bf16(bf16) -> i1 {{.*}}#hivm_regbaseintrins.simt_callable
// CHECK-DAG: func.func private @_mlir_ciface_tla_simt_isnan_f32(f32) -> i1 {{.*}}#hivm_regbaseintrins.simt_callable
// CHECK-DAG: func.func private @_mlir_ciface_tla_simt_isinf_f32(f32) -> i1 {{.*}}#hivm_regbaseintrins.simt_callable
// CHECK-DAG: func.func private @_mlir_ciface_tla_simt_isfinite_f32(f32) -> i1 {{.*}}#hivm_regbaseintrins.simt_callable

// CHECK-LABEL: func.func @float_predicates_vf_simt(
// CHECK: %[[F16:.*]] = memref.load {{.*}} : memref<1xf16, 1>
// CHECK: %[[BF16:.*]] = memref.load {{.*}} : memref<1xbf16, 1>
// CHECK: %[[F32:.*]] = memref.load {{.*}} : memref<1xf32, 1>
// CHECK: call @_mlir_ciface_tla_simt_isnan_f16(%[[F16]]) : (f16) -> i1
// CHECK: call @_mlir_ciface_tla_simt_isinf_f16(%[[F16]]) : (f16) -> i1
// CHECK: call @_mlir_ciface_tla_simt_isnan_bf16(%[[BF16]]) : (bf16) -> i1
// CHECK: call @_mlir_ciface_tla_simt_isinf_bf16(%[[BF16]]) : (bf16) -> i1
// CHECK: call @_mlir_ciface_tla_simt_isnan_f32(%[[F32]]) : (f32) -> i1
// CHECK: call @_mlir_ciface_tla_simt_isinf_f32(%[[F32]]) : (f32) -> i1
// CHECK: call @_mlir_ciface_tla_simt_isfinite_f32(%[[F32]]) : (f32) -> i1
// CHECK: arith.select
// CHECK: memref.store
