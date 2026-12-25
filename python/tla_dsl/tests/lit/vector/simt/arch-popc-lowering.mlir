// RUN: %tla_compile %s --mlir-print-ir-after=tla-vector-region-simt -o %t 2>&1 | %filecheck %s --implicit-check-not=tla.arch.popc --implicit-check-not="error:"

!u32 = !tla.tensor<!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<ui32, gm, 4>>
!u64 = !tla.tensor<!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<ui64, gm, 8>>
!i32 = !tla.tensor<!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<i32, gm, 4>>

module {
  func.func @arch_popc(
      %u32_memref: memref<1xui32, #hivm.address_space<gm>>,
      %u64_memref: memref<1xui64, #hivm.address_space<gm>>,
      %dst_memref: memref<1xi32, #hivm.address_space<gm>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %u32_tensor = tla.tensor_desc %u32_memref shape [%c1, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c1, %c1] coord [%c0, %c0] : memref<1xui32, #hivm.address_space<gm>> -> !u32
    %u64_tensor = tla.tensor_desc %u64_memref shape [%c1, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c1, %c1] coord [%c0, %c0] : memref<1xui64, #hivm.address_space<gm>> -> !u64
    %dst_tensor = tla.tensor_desc %dst_memref shape [%c1, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c1, %c1] coord [%c0, %c0] : memref<1xi32, #hivm.address_space<gm>> -> !i32
    "tla.vec.func"() ({
      %i = arith.constant 0 : index
      %a = tla.simt_load %u32_tensor[%i] : !u32 -> ui32
      %a_bits = builtin.unrealized_conversion_cast %a : ui32 to i32
      %n32 = tla.arch.popc %a_bits : i32 -> i32
      tla.simt_store %dst_tensor[%i], %n32 : !i32, i32
      %b = tla.simt_load %u64_tensor[%i] : !u64 -> ui64
      %b_bits = builtin.unrealized_conversion_cast %b : ui64 to i64
      %n64 = tla.arch.popc %b_bits : i64 -> i32
      tla.simt_store %dst_tensor[%i], %n64 : !i32, i32
    }) {mode = "simt", thread_block_dim = array<i64: 1, 1, 1>} : () -> ()
    return
  }
}

// CHECK-DAG: func.func private @_mlir_ciface_tla_simt_popc_u32(i32) -> i32 {{.*}}#hivm_regbaseintrins.simt_callable
// CHECK-DAG: func.func private @_mlir_ciface_tla_simt_popc_u64(i64) -> i32 {{.*}}#hivm_regbaseintrins.simt_callable
// CHECK-LABEL: func.func @arch_popc_vf_simt
// CHECK: %[[A:.*]] = memref.load
// CHECK: %[[A_BITS:.*]] = builtin.unrealized_conversion_cast %[[A]] : ui32 to i32
// CHECK: %[[N32:.*]] = call @_mlir_ciface_tla_simt_popc_u32(%[[A_BITS]]) : (i32) -> i32
// CHECK: memref.store %[[N32]]
// CHECK: %[[B:.*]] = memref.load
// CHECK: %[[B_BITS:.*]] = builtin.unrealized_conversion_cast %[[B]] : ui64 to i64
// CHECK: %[[N64:.*]] = call @_mlir_ciface_tla_simt_popc_u64(%[[B_BITS]]) : (i64) -> i32
// CHECK: memref.store %[[N64]]
