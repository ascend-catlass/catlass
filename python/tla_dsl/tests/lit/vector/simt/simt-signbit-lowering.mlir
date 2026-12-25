// RUN: %tla_compile %s --mlir-print-ir-after=tla-vector-region-simt -o %t 2>&1 | %filecheck %s --implicit-check-not=tla.simt_signbit --implicit-check-not="error:"

!scalar = !tla.tensor<!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, gm, 4>>
!result = !tla.tensor<!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<i32, gm, 4>>

module {
  func.func @simt_signbit(
      %src_memref: memref<1xf32, #hivm.address_space<gm>>,
      %dst_memref: memref<1xi32, #hivm.address_space<gm>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %src = tla.tensor_desc %src_memref shape [%c1, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c1, %c1] coord [%c0, %c0] : memref<1xf32, #hivm.address_space<gm>> -> !scalar
    %dst = tla.tensor_desc %dst_memref shape [%c1, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c1, %c1] coord [%c0, %c0] : memref<1xi32, #hivm.address_space<gm>> -> !result
    "tla.vec.func"() ({
      %i = arith.constant 0 : index
      %x = tla.simt_load %src[%i] : !scalar -> f32
      %s = tla.simt_signbit %x : f32 -> i32
      tla.simt_store %dst[%i], %s : !result, i32
    }) {mode = "simt", thread_block_dim = array<i64: 1, 1, 1>} : () -> ()
    return
  }
}

// CHECK-DAG: func.func private @_mlir_ciface_tla_simt_signbit_f32(f32) -> i32 {{.*}}#hivm_regbaseintrins.simt_callable
// CHECK-LABEL: func.func @simt_signbit_vf_simt
// CHECK: %[[X:.*]] = memref.load
// CHECK: %[[S:.*]] = call @_mlir_ciface_tla_simt_signbit_f32(%[[X]]) : (f32) -> i32
// CHECK: memref.store %[[S]]
