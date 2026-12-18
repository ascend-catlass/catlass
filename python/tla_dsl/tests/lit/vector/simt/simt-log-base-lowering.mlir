// RUN: %tla_compile %s --mlir-print-ir-after=tla-vector-region-simt -o %t 2>&1 | %filecheck %s

!fscalar = !tla.tensor<!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, gm, 4>>

module {
  func.func @simt_log_bases(
      %src_memref: memref<1xf32, #hivm.address_space<gm>>,
      %dst_memref: memref<1xf32, #hivm.address_space<gm>>) {
    %src_c0 = arith.constant 0 : index
    %src_c1 = arith.constant 1 : index
    %src = tla.tensor_desc %src_memref shape [%src_c1, %src_c1, %src_c1, %src_c1] stride [%src_c1, %src_c1, %src_c1, %src_c1] origin_shape [%src_c1, %src_c1] coord [%src_c0, %src_c0] : memref<1xf32, #hivm.address_space<gm>> -> !fscalar
    %dst_c0 = arith.constant 0 : index
    %dst_c1 = arith.constant 1 : index
    %dst = tla.tensor_desc %dst_memref shape [%dst_c1, %dst_c1, %dst_c1, %dst_c1] stride [%dst_c1, %dst_c1, %dst_c1, %dst_c1] origin_shape [%dst_c1, %dst_c1] coord [%dst_c0, %dst_c0] : memref<1xf32, #hivm.address_space<gm>> -> !fscalar
    "tla.vec.func"() ({
      %i = arith.constant 0 : index
      %x = tla.simt_load %src[%i] : <!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, gm, 4>> -> f32
      %h = tla.simt_cast "truncf" %x : f32 to f16
      %a = tla.simt_log2 %h : f16
      %b = tla.simt_log10 %a : f16
      %c = tla.simt_cast "extf" %b : f16 to f32
      %bf = tla.simt_cast "truncf" %c : f32 to bf16
      %bf2 = tla.simt_log2 %bf : bf16
      %bf10 = tla.simt_log10 %bf2 : bf16
      %wide = tla.simt_cast "extf" %bf10 : bf16 to f32
      %d = tla.simt_log2 %wide : f32
      %e = tla.simt_log10 %d : f32
      tla.simt_store %dst[%i], %e : <!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, gm, 4>>, f32
    }) {mode = "simt", thread_block_dim = array<i64: 1, 1, 1>} : () -> ()
    return
  }
}

// The region becomes its own function with the SIMT calling convention, invoked
// through launch_func with one raw pointer per captured buffer.

// CHECK-DAG: func.func private @_mlir_ciface_tla_simt_log2_f16(f16) -> f16
// CHECK-DAG: func.func private @_mlir_ciface_tla_simt_log10_f16(f16) -> f16
// CHECK-DAG: func.func private @_mlir_ciface_tla_simt_log2_bf16(bf16) -> bf16
// CHECK-DAG: func.func private @_mlir_ciface_tla_simt_log10_bf16(bf16) -> bf16
// CHECK-DAG: func.func private @_mlir_ciface_tla_simt_log2_f32(f32) -> f32
// CHECK-DAG: func.func private @_mlir_ciface_tla_simt_log10_f32(f32) -> f32
// CHECK: call @_mlir_ciface_tla_simt_log2_f16
// CHECK: call @_mlir_ciface_tla_simt_log10_f16
// CHECK: call @_mlir_ciface_tla_simt_log2_bf16
// CHECK: call @_mlir_ciface_tla_simt_log10_bf16
// CHECK: call @_mlir_ciface_tla_simt_log2_f32
// CHECK: call @_mlir_ciface_tla_simt_log10_f32
