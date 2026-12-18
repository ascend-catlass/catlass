// RUN: sed 's/SIGN_ATTR/{isUnsigned}/g;s/INT_TYPE/i32/g;s/ALIGN/4/g' %s > %t.u32.mlir
// RUN: sed 's/SIGN_ATTR//g;s/INT_TYPE/i32/g;s/ALIGN/4/g' %s > %t.s32.mlir
// RUN: sed 's/SIGN_ATTR/{isUnsigned}/g;s/INT_TYPE/i64/g;s/ALIGN/8/g' %s > %t.u64.mlir
// RUN: sed 's/SIGN_ATTR//g;s/INT_TYPE/i64/g;s/ALIGN/8/g' %s > %t.s64.mlir
// RUN: %tla_compile %t.s32.mlir --mlir-print-ir-after=tla-vector-region-simt -o %t.s32.out 2>&1 | %filecheck %s -DABI=s32 -DT=i32 --implicit-check-not=tla.simt_mul_hi --implicit-check-not=llvm.hivm.
// RUN: %tla_compile %t.u32.mlir --mlir-print-ir-after=tla-vector-region-simt -o %t.u32.out 2>&1 | %filecheck %s -DABI=u32 -DT=i32 --implicit-check-not=tla.simt_mul_hi --implicit-check-not=llvm.hivm.
// RUN: %tla_compile %t.s64.mlir --mlir-print-ir-after=tla-vector-region-simt -o %t.s64.out 2>&1 | %filecheck %s -DABI=s64 -DT=i64 --implicit-check-not=tla.simt_mul_hi --implicit-check-not=llvm.hivm.
// RUN: %tla_compile %t.u64.mlir --mlir-print-ir-after=tla-vector-region-simt -o %t.u64.out 2>&1 | %filecheck %s -DABI=u64 -DT=i64 --implicit-check-not=tla.simt_mul_hi --implicit-check-not=llvm.hivm.


!gm = !tla.tensor<!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<INT_TYPE, gm, ALIGN>>

module {
  func.func @mul_hi_kernel(%src_memref: memref<1xINT_TYPE, #hivm.address_space<gm>>,
                           %dst_memref: memref<1xINT_TYPE, #hivm.address_space<gm>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %src = tla.tensor_desc %src_memref shape [%c1, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c1, %c1] coord [%c0, %c0] : memref<1xINT_TYPE, #hivm.address_space<gm>> -> !gm
    %dst = tla.tensor_desc %dst_memref shape [%c1, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c1, %c1] coord [%c0, %c0] : memref<1xINT_TYPE, #hivm.address_space<gm>> -> !gm
    "tla.vec.func"() ({
      %i = arith.constant 0 : index
      %x = tla.simt_load %src[%i] : !gm -> INT_TYPE
      %magic = arith.constant -1 : INT_TYPE
      %hi = tla.simt_mul_hi %x, %magic SIGN_ATTR : INT_TYPE
      tla.simt_store %dst[%i], %hi : !gm, INT_TYPE
    }) {mode = "simt", thread_block_dim = array<i64: 1, 1, 1>} : () -> ()
    return
  }
}

// CHECK: func.func private @_mlir_ciface_tla_simt_mul_hi_[[ABI]]([[T]], [[T]]) -> [[T]]
// CHECK-SAME: hivm_regbaseintrins.cconv = #hivm_regbaseintrins.simt_callable
// CHECK: hivm_regbaseintrins.intrins.launch_func @mul_hi_kernel_vf_simt
// CHECK: func.func @mul_hi_kernel_vf_simt
// CHECK-SAME: hivm_regbaseintrins.cconv = #hivm_regbaseintrins.simt_entry<1>
// CHECK: %[[X:.*]] = memref.load
// CHECK: %[[HI:.*]] = call @_mlir_ciface_tla_simt_mul_hi_[[ABI]](%[[X]], {{.*}}) : ([[T]], [[T]]) -> [[T]]
// CHECK: memref.store %[[HI]],
