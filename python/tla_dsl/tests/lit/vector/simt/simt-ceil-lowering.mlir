// RUN: %tla_compile %s --mlir-print-ir-after=tla-vector-region-simt -o %t 2>&1 | %filecheck %s -DCEIL=ceilf --implicit-check-not=tla.simt_ceil
// RUN: sed 's/f32/f16/g' %s > %t.f16.mlir && %tla_compile %t.f16.mlir --mlir-print-ir-after=tla-vector-region-simt -o %t 2>&1 | %filecheck %s -DCEIL=ceilh --implicit-check-not=tla.simt_ceil
// RUN: sed 's/f32/bf16/g' %s > %t.bf16.mlir && %tla_compile %t.bf16.mlir --mlir-print-ir-after=tla-vector-region-simt -o %t 2>&1 | %filecheck %s -DCEIL=ceily --implicit-check-not=tla.simt_ceil

!gm = !tla.tensor<!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, gm, 4>>

module {
  func.func @ceil_kernel(%src_memref: memref<1xf32, #hivm.address_space<gm>>,
                         %dst_memref: memref<1xf32, #hivm.address_space<gm>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %src = tla.tensor_desc %src_memref shape [%c1, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c1, %c1] coord [%c0, %c0] : memref<1xf32, #hivm.address_space<gm>> -> !gm
    %dst = tla.tensor_desc %dst_memref shape [%c1, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c1, %c1] coord [%c0, %c0] : memref<1xf32, #hivm.address_space<gm>> -> !gm
    "tla.vec.func"() ({
      %i = arith.constant 0 : index
      %input = tla.simt_load %src[%i] : !gm -> f32
      %result = tla.simt_ceil %input : f32
      tla.simt_store %dst[%i], %result : !gm, f32
    }) {mode = "simt", thread_block_dim = array<i64: 1, 1, 1>} : () -> ()
    return
  }
}

// CHECK: hivm_regbaseintrins.intrins.launch_func @ceil_kernel_vf_simt
// CHECK: func.func @ceil_kernel_vf_simt
// CHECK-SAME: hivm_regbaseintrins.cconv = #hivm_regbaseintrins.simt_entry<1>
// CHECK: %[[X:.*]] = memref.load
// CHECK: %[[RESULT:.*]] = hivm_regbaseintrins.[[CEIL]] %[[X]]
// CHECK: memref.store %[[RESULT]],
