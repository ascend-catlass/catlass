// RUN: %tla_compile %s --mlir-print-ir-after=tla-vector-region-simt -o %t 2>&1 | %filecheck %s --implicit-check-not=tla.simt_ --implicit-check-not=tla.vec.func

// Every per-thread scalar arithmetic op in one SIMT region. tla-vector-region-simt
// outlines the region into a vector function and rewrites each tla.simt_* op to
// the arith op for its element type, so none of them may survive the pass.

!fscalar = !tla.tensor<!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, gm, 4>>
!hscalar = !tla.tensor<!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<f16, gm, 2>>
!bscalar = !tla.tensor<!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<bf16, gm, 4>>

module {
  func.func @simt_scalar_ops(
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
      %sum = tla.simt_add %x, %x : f32
      %dif = tla.simt_sub %sum, %x : f32
      %prd = tla.simt_mul %dif, %x : f32
      %quo = tla.simt_div %prd, %x : f32
      %pow = tla.simt_pow %quo, %x : f32
      %mx  = tla.simt_max %pow, %x : f32
      %mn  = tla.simt_min %mx, %x : f32
      %cmp = tla.simt_cmp "gt" %mn, %x : f32
      %sel = tla.simt_where %cmp, %mn, %x : f32
      %narrow = tla.simt_cast "truncf" %sel : f32 to f16
      %wide = tla.simt_cast "extf" %narrow : f16 to f32
      %sqr = tla.simt_sqrt %wide : f32
      %ex  = tla.simt_exp %sqr : f32
      %lg  = tla.simt_log %ex : f32
      %ab  = tla.simt_abs %lg : f32
      %fl  = tla.simt_floor %ab : f32
      %rt  = tla.simt_roundeven %fl : f32
      %rd  = tla.simt_round %rt : f32
      tla.simt_store %dst[%i], %rd : <!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, gm, 4>>, f32
    }) {mode = "simt", thread_block_dim = array<i64: 1, 1, 1>} : () -> ()
    return
  }

  // bf16 selects the floory intrinsic; it keeps its native width rather than
  // promoting through f32.
  func.func @simt_floor_bf16(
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
      %r = tla.simt_floor %x : bf16
      tla.simt_store %dst[%i], %r : <!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<bf16, gm, 4>>, bf16
    }) {mode = "simt", thread_block_dim = array<i64: 1, 1, 1>} : () -> ()
    return
  }

  // bf16 selects the rinty intrinsic; it keeps its native width rather than
  // promoting through f32.
  func.func @simt_roundeven_bf16(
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
      %r = tla.simt_roundeven %x : bf16
      tla.simt_store %dst[%i], %r : <!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<bf16, gm, 4>>, bf16
    }) {mode = "simt", thread_block_dim = array<i64: 1, 1, 1>} : () -> ()
    return
  }

  // round lowers directly to the LLVM intrinsic; f16 and bf16 keep their
  // native widths.
  func.func @simt_round_f16_bf16(
      %src_f16_memref: memref<1xf16, #hivm.address_space<gm>>,
      %dst_f16_memref: memref<1xf16, #hivm.address_space<gm>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %src = tla.tensor_desc %src_f16_memref shape [%c1, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c1, %c1] coord [%c0, %c0] : memref<1xf16, #hivm.address_space<gm>> -> !hscalar
    %dst = tla.tensor_desc %dst_f16_memref shape [%c1, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c1, %c1] coord [%c0, %c0] : memref<1xf16, #hivm.address_space<gm>> -> !hscalar
    "tla.vec.func"() ({
      %i = arith.constant 0 : index
      %x = tla.simt_load %src[%i] : <!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<f16, gm, 2>> -> f16
      %r = tla.simt_round %x : f16
      tla.simt_store %dst[%i], %r : <!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<f16, gm, 2>>, f16
    }) {mode = "simt", thread_block_dim = array<i64: 1, 1, 1>} : () -> ()
    return
  }

  func.func @simt_round_bf16(
      %src_memref: memref<1xbf16, #hivm.address_space<gm>>,
      %dst_memref: memref<1xbf16, #hivm.address_space<gm>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %src = tla.tensor_desc %src_memref shape [%c1, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c1, %c1] coord [%c0, %c0] : memref<1xbf16, #hivm.address_space<gm>> -> !bscalar
    %dst = tla.tensor_desc %dst_memref shape [%c1, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c1, %c1] coord [%c0, %c0] : memref<1xbf16, #hivm.address_space<gm>> -> !bscalar
    "tla.vec.func"() ({
      %i = arith.constant 0 : index
      %x = tla.simt_load %src[%i] : <!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<bf16, gm, 4>> -> bf16
      %r = tla.simt_round %x : bf16
      tla.simt_store %dst[%i], %r : <!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<bf16, gm, 4>>, bf16
    }) {mode = "simt", thread_block_dim = array<i64: 1, 1, 1>} : () -> ()
    return
  }
}

// The region becomes its own function with the SIMT calling convention, invoked
// through launch_func with one raw pointer per captured buffer.
// CHECK: hivm_regbaseintrins.intrins.launch_func @simt_scalar_ops_vf_simt
// CHECK-SAME: !llvm.ptr<1>, !llvm.ptr<1>
// CHECK: func.func @simt_scalar_ops_vf_simt
// CHECK-SAME: memref<1xf32, 1>
// CHECK-SAME: hivm_regbaseintrins.cconv = #hivm_regbaseintrins.simt_entry<1>

// Element access becomes plain memref traffic on the outlined parameters, and
// each arithmetic op becomes its float arith counterpart, in program order.
// CHECK: memref.load
// CHECK: arith.addf
// CHECK: arith.subf
// CHECK: arith.mulf
// CHECK: arith.divf
// CHECK: math.powf
// CHECK: llvm.intr.maxnum
// CHECK: llvm.intr.minnum
// CHECK: arith.cmpf ogt
// CHECK: arith.select
// CHECK: llvm.fptrunc
// CHECK: llvm.fpext
// CHECK: math.sqrt
// CHECK: math.exp
// CHECK: llvm.intr.log
// CHECK: math.absf
// CHECK: hivm_regbaseintrins.floorf
// CHECK: hivm_regbaseintrins.rintf
// CHECK: llvm.call_intrinsic "llvm.hivm.round.f"
// CHECK: memref.store

// The bf16 floor case keeps its native width and selects floory.
// CHECK-LABEL: func.func @simt_floor_bf16_vf_simt
// CHECK: memref.load
// CHECK: hivm_regbaseintrins.floory

// The bf16 roundeven case keeps its native width and selects rinty.
// CHECK-LABEL: func.func @simt_roundeven_bf16_vf_simt
// CHECK: memref.load
// CHECK: hivm_regbaseintrins.rinty
// CHECK: memref.store

// f16 keeps its native width and calls llvm.hivm.round.h.
// CHECK-LABEL: func.func @simt_round_f16_bf16_vf_simt
// CHECK: memref.load
// CHECK: llvm.call_intrinsic "llvm.hivm.round.h"
// CHECK: memref.store

// bf16 keeps its native width and calls llvm.hivm.round.y.
// CHECK-LABEL: func.func @simt_round_bf16_vf_simt
// CHECK: memref.load
// CHECK: llvm.call_intrinsic "llvm.hivm.round.y"
// CHECK: memref.store

// Nothing SIMT-specific may be left behind for the later passes; the RUN line
// excludes every remaining tla.simt_* op and tla.vec.func globally.
