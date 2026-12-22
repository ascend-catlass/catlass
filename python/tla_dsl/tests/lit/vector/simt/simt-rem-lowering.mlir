// RUN: %tla_compile %s --mlir-print-ir-after=tla-vector-region-simt -o %t 2>&1 | %filecheck %s --implicit-check-not=tla.simt_rem

!gm = !tla.tensor<!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, gm, 4>>

module {
  func.func @rem_kernel(%src_memref: memref<1xf32, #hivm.address_space<gm>>,
                           %dst_memref: memref<1xf32, #hivm.address_space<gm>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %src = tla.tensor_desc %src_memref shape [%c1, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c1, %c1] coord [%c0, %c0] : memref<1xf32, #hivm.address_space<gm>> -> !gm
    %dst = tla.tensor_desc %dst_memref shape [%c1, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c1, %c1] coord [%c0, %c0] : memref<1xf32, #hivm.address_space<gm>> -> !gm
    "tla.vec.func"() ({
      %i = arith.constant 0 : index
      %x = tla.simt_load %src[%i] : !gm -> f32
      %y = arith.constant 2.0 : f32
      %r = tla.simt_rem %x, %y : f32
      tla.simt_store %dst[%i], %r : !gm, f32
    }) {mode = "simt", thread_block_dim = array<i64: 1, 1, 1>} : () -> ()
    return
  }
}

// CHECK: func.func private @_mlir_ciface_tla_simt_rem_f32(f32, f32) -> f32 {{.*}}#hivm_regbaseintrins.simt_callable
// CHECK: call @_mlir_ciface_tla_simt_rem_f32(
