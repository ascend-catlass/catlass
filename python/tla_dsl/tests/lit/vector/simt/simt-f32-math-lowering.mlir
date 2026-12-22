// RUN: %tla_compile %s --mlir-print-ir-after=tla-vector-region-simt -o %t 2>&1 | %filecheck %s --implicit-check-not=tla.simt_log1p --implicit-check-not="error:"
// RUN: sed 's/log1p/rsqrt/g' %s > %t.rsqrt.mlir
// RUN: %tla_compile %t.rsqrt.mlir --mlir-print-ir-after=tla-vector-region-simt -o %t 2>&1 | %filecheck %s --check-prefix=RSQRT -DDTYPE=f32 --implicit-check-not=tla.simt_rsqrt --implicit-check-not="error:"
// RUN: sed 's/f32/f16/g' %t.rsqrt.mlir > %t.rsqrt.f16.mlir
// RUN: %tla_compile %t.rsqrt.f16.mlir --mlir-print-ir-after=tla-vector-region-simt -o %t 2>&1 | %filecheck %s --check-prefix=RSQRT -DDTYPE=f16 --implicit-check-not=tla.simt_rsqrt --implicit-check-not="error:"
// RUN: sed 's/f32/bf16/g' %t.rsqrt.mlir > %t.rsqrt.bf16.mlir
// RUN: %tla_compile %t.rsqrt.bf16.mlir --mlir-print-ir-after=tla-vector-region-simt -o %t 2>&1 | %filecheck %s --check-prefix=RSQRT -DDTYPE=bf16 --implicit-check-not=tla.simt_rsqrt --implicit-check-not="error:"

!fscalar = !tla.tensor<!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, gm, 4>>

module {
  func.func @simt_log1p_twice(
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
      %d = tla.simt_log1p %x : f32
      %e = tla.simt_log1p %d : f32
      tla.simt_store %dst[%i], %e : <!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, gm, 4>>, f32
    }) {mode = "simt", thread_block_dim = array<i64: 1, 1, 1>} : () -> ()
    return
  }
}

// CHECK: func.func private @_mlir_ciface_tla_simt_log1p_f32(f32) -> f32
// CHECK-SAME: hacc.always_inline
// CHECK-SAME: hivm.func_core_type = #hivm.func_core_type<AIV>
// CHECK-SAME: hivm_regbaseintrins.cconv = #hivm_regbaseintrins.simt_callable
// CHECK-NOT: func.func private @_mlir_ciface_tla_simt_log1p_f32
// CHECK: %[[FIRST:.*]] = call @_mlir_ciface_tla_simt_log1p_f32(%{{.*}}) : (f32) -> f32
// CHECK-NOT: func.func private @_mlir_ciface_tla_simt_log1p_f32
// CHECK: call @_mlir_ciface_tla_simt_log1p_f32(%[[FIRST]]) : (f32) -> f32
// CHECK-NOT: func.func private @_mlir_ciface_tla_simt_log1p_f32

// RSQRT: func.func private @_mlir_ciface_tla_simt_rsqrt_[[DTYPE]]([[DTYPE]]) -> [[DTYPE]]
// RSQRT-SAME: hacc.always_inline
// RSQRT-SAME: hivm.func_core_type = #hivm.func_core_type<AIV>
// RSQRT-SAME: hivm_regbaseintrins.cconv = #hivm_regbaseintrins.simt_callable
// RSQRT-NOT: func.func private @_mlir_ciface_tla_simt_rsqrt_[[DTYPE]]
// RSQRT: %[[FIRST:.*]] = call @_mlir_ciface_tla_simt_rsqrt_[[DTYPE]](%{{.*}}) : ([[DTYPE]]) -> [[DTYPE]]
// RSQRT-NOT: func.func private @_mlir_ciface_tla_simt_rsqrt_[[DTYPE]]
// RSQRT: call @_mlir_ciface_tla_simt_rsqrt_[[DTYPE]](%[[FIRST]]) : ([[DTYPE]]) -> [[DTYPE]]
// RSQRT-NOT: func.func private @_mlir_ciface_tla_simt_rsqrt_[[DTYPE]]
