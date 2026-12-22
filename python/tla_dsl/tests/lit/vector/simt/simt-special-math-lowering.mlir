// RUN: %tla_compile %s --mlir-print-ir-after=tla-vector-region-simt -o %t 2>&1 | %filecheck %s --implicit-check-not=tla.simt_erfc --implicit-check-not=tla.simt_erfinv --implicit-check-not=tla.simt_expm1 --implicit-check-not="error:"

!scalar = !tla.tensor<!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, gm, 4>>

module {
  func.func @simt_special_math(%mem: memref<1xf32, #hivm.address_space<gm>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %tensor = tla.tensor_desc %mem shape [%c1, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c1, %c1] coord [%c0, %c0] : memref<1xf32, #hivm.address_space<gm>> -> !scalar
    "tla.vec.func"() ({
      %i = arith.constant 0 : index
      %x = tla.simt_load %tensor[%i] : !scalar -> f32
      %a = tla.simt_erfc %x : f32
      %b = tla.simt_erfinv %a : f32
      %c = tla.simt_expm1 %b : f32
      tla.simt_store %tensor[%i], %c : !scalar, f32
    }) {mode = "simt", thread_block_dim = array<i64: 1, 1, 1>} : () -> ()
    return
  }
}

// CHECK-DAG: func.func private @_mlir_ciface_tla_simt_erfc_f32(f32) -> f32 {{.*}}#hivm_regbaseintrins.simt_callable
// CHECK-DAG: func.func private @_mlir_ciface_tla_simt_erfinv_f32(f32) -> f32 {{.*}}#hivm_regbaseintrins.simt_callable
// CHECK-DAG: func.func private @_mlir_ciface_tla_simt_expm1_f32(f32) -> f32 {{.*}}#hivm_regbaseintrins.simt_callable
// CHECK-LABEL: func.func @simt_special_math_vf_simt
// CHECK: %[[X:.*]] = memref.load
// CHECK: %[[A:.*]] = call @_mlir_ciface_tla_simt_erfc_f32(%[[X]]) : (f32) -> f32
// CHECK: %[[B:.*]] = call @_mlir_ciface_tla_simt_erfinv_f32(%[[A]]) : (f32) -> f32
// CHECK: %[[C:.*]] = call @_mlir_ciface_tla_simt_expm1_f32(%[[B]]) : (f32) -> f32
// CHECK: memref.store %[[C]]
