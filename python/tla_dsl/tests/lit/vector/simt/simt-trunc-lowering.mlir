// RUN: %tla_compile %s --mlir-print-ir-after=tla-vector-region-simt -o %t 2>&1 | %filecheck %s

// tla.simt_trunc lowers to x > 0 ? floor(x) : ceil(x), selecting the native
// f32/f16/bf16 regbase intrinsics and keeping the operand width.

!fscalar = !tla.tensor<!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, gm, 4>>
!hscalar = !tla.tensor<!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<f16, gm, 2>>
!bscalar = !tla.tensor<!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<bf16, gm, 4>>

module {
  func.func @simt_trunc_f32(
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
      %r = tla.simt_trunc %x : f32
      tla.simt_store %dst[%i], %r : <!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, gm, 4>>, f32
    }) {mode = "simt", thread_block_dim = array<i64: 1, 1, 1>} : () -> ()
    return
  }

  func.func @simt_trunc_f16(
      %src_memref: memref<1xf16, #hivm.address_space<gm>>,
      %dst_memref: memref<1xf16, #hivm.address_space<gm>>) {
    %src_c0 = arith.constant 0 : index
    %src_c1 = arith.constant 1 : index
    %src = tla.tensor_desc %src_memref shape [%src_c1, %src_c1, %src_c1, %src_c1] stride [%src_c1, %src_c1, %src_c1, %src_c1] origin_shape [%src_c1, %src_c1] coord [%src_c0, %src_c0] : memref<1xf16, #hivm.address_space<gm>> -> !hscalar
    %dst_c0 = arith.constant 0 : index
    %dst_c1 = arith.constant 1 : index
    %dst = tla.tensor_desc %dst_memref shape [%dst_c1, %dst_c1, %dst_c1, %dst_c1] stride [%dst_c1, %dst_c1, %dst_c1, %dst_c1] origin_shape [%dst_c1, %dst_c1] coord [%dst_c0, %dst_c0] : memref<1xf16, #hivm.address_space<gm>> -> !hscalar
    "tla.vec.func"() ({
      %i = arith.constant 0 : index
      %x = tla.simt_load %src[%i] : <!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<f16, gm, 2>> -> f16
      %r = tla.simt_trunc %x : f16
      tla.simt_store %dst[%i], %r : <!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<f16, gm, 2>>, f16
    }) {mode = "simt", thread_block_dim = array<i64: 1, 1, 1>} : () -> ()
    return
  }

  func.func @simt_trunc_bf16(
      %src_memref: memref<1xbf16, #hivm.address_space<gm>>,
      %dst_memref: memref<1xbf16, #hivm.address_space<gm>>) {
    %src_c0 = arith.constant 0 : index
    %src_c1 = arith.constant 1 : index
    %src = tla.tensor_desc %src_memref shape [%src_c1, %src_c1, %src_c1, %src_c1] stride [%src_c1, %src_c1, %src_c1, %src_c1] origin_shape [%src_c1, %src_c1] coord [%src_c0, %src_c0] : memref<1xbf16, #hivm.address_space<gm>> -> !bscalar
    %dst_c0 = arith.constant 0 : index
    %dst_c1 = arith.constant 1 : index
    %dst = tla.tensor_desc %dst_memref shape [%dst_c1, %dst_c1, %dst_c1, %dst_c1] stride [%dst_c1, %dst_c1, %dst_c1, %dst_c1] origin_shape [%dst_c1, %dst_c1] coord [%dst_c0, %dst_c0] : memref<1xbf16, #hivm.address_space<gm>> -> !bscalar
    "tla.vec.func"() ({
      %i = arith.constant 0 : index
      %x = tla.simt_load %src[%i] : <!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<bf16, gm, 4>> -> bf16
      %r = tla.simt_trunc %x : bf16
      tla.simt_store %dst[%i], %r : <!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<bf16, gm, 4>>, bf16
    }) {mode = "simt", thread_block_dim = array<i64: 1, 1, 1>} : () -> ()
    return
  }
}

// f32: floorf/ceilf selected by cmp ogt.
// CHECK-LABEL: func.func @simt_trunc_f32_vf_simt
// CHECK: memref.load
// CHECK: hivm_regbaseintrins.floorf
// CHECK: hivm_regbaseintrins.ceilf
// CHECK: arith.cmpf ogt
// CHECK: arith.select
// CHECK: memref.store

// f16: floorh/ceilh keeps the native width.
// CHECK-LABEL: func.func @simt_trunc_f16_vf_simt
// CHECK: memref.load
// CHECK: hivm_regbaseintrins.floorh
// CHECK: hivm_regbaseintrins.ceilh
// CHECK: arith.cmpf ogt
// CHECK: arith.select
// CHECK: memref.store

// bf16: floory/ceily keeps the native width.
// CHECK-LABEL: func.func @simt_trunc_bf16_vf_simt
// CHECK: memref.load
// CHECK: hivm_regbaseintrins.floory
// CHECK: hivm_regbaseintrins.ceily
// CHECK: arith.cmpf ogt
// CHECK: arith.select
// CHECK: memref.store

// Nothing SIMT-specific or libm-backed may survive the pass.
// CHECK-NOT: tla.simt_trunc
// CHECK-NOT: math.trunc
// CHECK-NOT: tla.vec.func
// CHECK-NOT: truncf
