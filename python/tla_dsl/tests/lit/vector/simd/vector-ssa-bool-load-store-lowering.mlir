// Bool VectorSSA NORM load/store: AVE uses an i8 view at the effective UB address.
// RUN: %tla_compile %s --mlir-print-ir-after=tla-vector-region-simd -o %t 2>&1 | %filecheck %s

!tile = !tla.tensor<!tla.layout<!tla.shape<256>, !tla.stride<1>, !tla.shape<512>, RowMajor>, !tla.coord<?>, !tla.ptr<i1, ub, 1>>

module {
  func.func @bool_load_store(
      %src_memref: memref<256xi1, #hivm.address_space<ub>>,
      %dst_memref: memref<256xi1, #hivm.address_space<ub>>,
      %offset: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c256 = arith.constant 256 : index
    %c512 = arith.constant 512 : index
    "tla.vector"() ({
      "tla.vec.func"() ({
        %src = tla.tensor_desc %src_memref shape [%c1, %c256, %c1, %c1] stride [%c512, %c1, %c1, %c1] origin_shape [%c1, %c512] coord [%c0, %offset] : memref<256xi1, #hivm.address_space<ub>> -> !tile
        %dst = tla.tensor_desc %dst_memref shape [%c1, %c256, %c1, %c1] stride [%c512, %c1, %c1, %c1] origin_shape [%c1, %c512] coord [%c0, %offset] : memref<256xi1, #hivm.address_space<ub>> -> !tile
        %v = tla.load %src : !tile -> !tla.vector<256xi1>
        %m = "tla.create_mask"() {pattern = "ALL", dtype = i1} : () -> !tla.mask<256>
        tla.store %dst, %v mask %m : !tile, !tla.vector<256xi1> mask !tla.mask<256>
      }) {mode = "simd"} : () -> ()
    }) : () -> ()
    return
  }
}

// CHECK-LABEL: func.func private @vector_region_
// Bool load: use the effective UB address with a zero-offset view.
// CHECK: {{%[^,]+}}, %[[SRC_OFFSET:[^,]+]], {{.*}} = memref.extract_strided_metadata
// CHECK: %[[SRC_BASE:[^ ]+]] = memref.extract_aligned_pointer_as_index
// CHECK: %[[SRC_ADDR:[^ ]+]] = arith.addi %[[SRC_BASE]], %[[SRC_OFFSET]] : index
// CHECK: %[[SRC_I64:[^ ]+]] = arith.index_cast %[[SRC_ADDR]] : index to i64
// CHECK: hivm.hir.pointer_cast(%[[SRC_I64]]) : memref<256xi8, #hivm.address_space<ub>>
// CHECK: ave.hir.vload <NORM>
// CHECK-SAME: memref<256xi8, strided<[1], offset: ?>, #hivm.address_space<ub>> into vector<256xi8>
// create_mask(dtype=i1) → full predicate (pge ALL).
// CHECK: ave.hir.pge <ALL> : vector<256xi1>
// Bool store: same-shape i8 UB view; NORM_B8 spill of the i8 carrier.
// CHECK: {{%[^,]+}}, %[[DST_OFFSET:[^,]+]], {{.*}} = memref.extract_strided_metadata
// CHECK: %[[DST_BASE:[^ ]+]] = memref.extract_aligned_pointer_as_index
// CHECK: %[[DST_ADDR:[^ ]+]] = arith.addi %[[DST_BASE]], %[[DST_OFFSET]] : index
// CHECK: %[[DST_I64:[^ ]+]] = arith.index_cast %[[DST_ADDR]] : index to i64
// CHECK: hivm.hir.pointer_cast(%[[DST_I64]]) : memref<256xi8, #hivm.address_space<ub>>
// CHECK: ave.hir.masked_store <NORM_B8>
// CHECK-SAME: memref<256xi8, strided<[1], offset: ?>, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi8>
