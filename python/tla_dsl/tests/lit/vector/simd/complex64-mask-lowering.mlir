// RUN: %tla_compile %s --mlir-print-ir-after=tla-vector-region-simd -o %t 2>&1 | %filecheck %s

!tile = !tla.tensor<!tla.layout<!tla.shape<32>, !tla.stride<1>, !tla.shape<32>, RowMajor>, !tla.coord<0>, !tla.ptr<i64, ub, 32>>

func.func @complex64_masks(%ub: memref<32xi64, #hivm.address_space<ub>>, %count: index) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %size = arith.constant 32 : index
  %tile = tla.tensor_desc %ub shape [%one, %size, %one, %one] stride [%size, %one, %one, %one] origin_shape [%one, %size] coord [%zero, %zero] : memref<32xi64, #hivm.address_space<ub>> -> !tile
  "tla.vector"() ({
    "tla.vec.func"() ({
      %data = tla.load %tile : !tile -> !tla.vector<32xi64>
      %half = "tla.create_mask"() {pattern = "H", dtype = complex<f32>} : () -> !tla.mask<32>
      tla.store %tile, %data mask %half : !tile, !tla.vector<32xi64> mask !tla.mask<32>
      %quarter = "tla.create_mask"() {pattern = "Q", dtype = complex<f32>} : () -> !tla.mask<32>
      tla.store %tile, %data mask %quarter : !tile, !tla.vector<32xi64> mask !tla.mask<32>
      %tail, %remain = tla.update_mask %count, complex<f32> : !tla.mask<32>, index
      tla.store %tile, %data mask %tail : !tile, !tla.vector<32xi64> mask !tla.mask<32>
    }) {mode = "simd"} : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func.func private @vector_region_0
// CHECK: %[[HALF:.*]] = ave.hir.pge <VL16>
// CHECK: %[[HM:.*]] = "hivm_regbaseintrins.intr.hivm.punpack"(%[[HALF]],
// CHECK: "hivm_regbaseintrins.intr.hivm.ppack.z"(%[[HM]],
// CHECK: %[[QUARTER:.*]] = ave.hir.pge <VL8>
// CHECK: %[[QM:.*]] = "hivm_regbaseintrins.intr.hivm.punpack"(%[[QUARTER]],
// CHECK: "hivm_regbaseintrins.intr.hivm.ppack.z"(%[[QM]],
// CHECK: %[[TAIL:.*]], {{.*}} = ave.hir.plt
// CHECK: %[[TM:.*]] = "hivm_regbaseintrins.intr.hivm.punpack"(%[[TAIL]],
// CHECK: "hivm_regbaseintrins.intr.hivm.ppack.z"(%[[TM]],
