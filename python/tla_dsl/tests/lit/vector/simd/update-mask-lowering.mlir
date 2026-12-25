// RUN: %tla_compile %s --mlir-print-ir-after=tla-vector-region-simd -o %t 2>&1 | %filecheck %s

!vec = !tla.tensor<!tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, ub, 4>>

module {
  func.func @update_mask_remain(
      %src: memref<64xf32, #hivm.address_space<ub>>,
      %dst: memref<64xf32, #hivm.address_space<ub>>,
      %count: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    %src_t = tla.tensor_desc %src shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xf32, #hivm.address_space<ub>> -> !vec
    %dst_t = tla.tensor_desc %dst shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xf32, #hivm.address_space<ub>> -> !vec
    "tla.vector"() ({
      "tla.vec.func"() ({
        %loop = scf.for %i = %c0 to %c1 step %c1 iter_args(%remaining = %count) -> (index) {
          %value = tla.load %src_t : !vec -> !tla.vector<64xf32>
          %tail, %next = tla.update_mask %remaining, f32 : !tla.mask<64>, index
          tla.store %dst_t, %value mask %tail : !vec, !tla.vector<64xf32> mask !tla.mask<64>
          scf.yield %next : index
        }
      }) {mode = "simd"} : () -> ()
    }) : () -> ()
    return
  }
}

// CHECK-LABEL: func.func @update_mask_remain
// CHECK-LABEL: func.func private @vector_region_
// CHECK: %[[PLT:.*]] = "hivm_regbaseintrins.intr.hivm.plt.b32.v300"
// CHECK: %[[REMAINING:.*]] = llvm.extractvalue %[[PLT]][1]
// CHECK: arith.index_castui %[[REMAINING]] : i32 to index
// CHECK-NOT: arith.subi
