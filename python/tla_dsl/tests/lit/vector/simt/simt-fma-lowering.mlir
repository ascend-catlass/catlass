// RUN: sed 's/ELEM/f32/g;s/ALIGN/4/g' %s > %t.f32.mlir
// RUN: sed 's/ELEM/f16/g;s/ALIGN/2/g' %s > %t.f16.mlir
// RUN: sed 's/ELEM/bf16/g;s/ALIGN/2/g' %s > %t.bf16.mlir
// RUN: %tla_compile %t.f32.mlir --mlir-print-ir-after=tla-vector-region-simt -o %t.f32.out 2>&1 | %filecheck %s -DT=f32 --implicit-check-not=tla.simt_fma
// RUN: %tla_compile %t.f16.mlir --mlir-print-ir-after=tla-vector-region-simt -o %t.f16.out 2>&1 | %filecheck %s -DT=f16 --implicit-check-not=tla.simt_fma
// RUN: %tla_compile %t.bf16.mlir --mlir-print-ir-after=tla-vector-region-simt -o %t.bf16.out 2>&1 | %filecheck %s -DT=bf16 --implicit-check-not=tla.simt_fma


!gm = !tla.tensor<!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<ELEM, gm, ALIGN>>

module {
  func.func @fma_kernel(%src_memref: memref<1xELEM, #hivm.address_space<gm>>,
                           %dst_memref: memref<1xELEM, #hivm.address_space<gm>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %src = tla.tensor_desc %src_memref shape [%c1, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c1, %c1] coord [%c0, %c0] : memref<1xELEM, #hivm.address_space<gm>> -> !gm
    %dst = tla.tensor_desc %dst_memref shape [%c1, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c1, %c1] coord [%c0, %c0] : memref<1xELEM, #hivm.address_space<gm>> -> !gm
    "tla.vec.func"() ({
      %i = arith.constant 0 : index
      %x = tla.simt_load %src[%i] : !gm -> ELEM
      %y = arith.constant 2.0 : ELEM
      %z = arith.constant -1.0 : ELEM
      %r = tla.simt_fma %x, %y, %z : ELEM
      tla.simt_store %dst[%i], %r : !gm, ELEM
    }) {mode = "simt", thread_block_dim = array<i64: 1, 1, 1>} : () -> ()
    return
  }
}

// CHECK: func.func private @_mlir_ciface_tla_simt_fma_[[T]]([[T]], [[T]], [[T]]) -> [[T]] {{.*}}#hivm_regbaseintrins.simt_callable
// CHECK: call @_mlir_ciface_tla_simt_fma_[[T]](
