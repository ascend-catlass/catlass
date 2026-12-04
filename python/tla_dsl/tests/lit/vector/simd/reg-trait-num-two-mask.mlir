// RUN: split-file %s %t
// RUN: not %tla_compile %t/reject-64xi64.mlir -o %t.out 2>&1 | %filecheck %s --check-prefix=BAD64
// RUN: not %tla_compile %t/reject-40xi64.mlir -o %t.out 2>&1 | %filecheck %s --check-prefix=BAD40
// RUN: not %tla_compile %t/reject-f32-mask128.mlir -o %t.out 2>&1 | %filecheck %s --check-prefix=BADF32
// RUN: %tla_compile %t/vl2-load-add-store.mlir --mlir-print-ir-after=tla-vector-region-simd -o %t.vl2 2>&1 | %filecheck %s --check-prefix=AVE
// RUN: %filecheck %s --check-prefix=VL2 < %t.vl2

// BAD64: valid lane count
// BAD40: valid lane count
// BADF32: predicate lanes, expected 64

//--- reject-64xi64.mlir
module {
  func.func @reject_rank1_64xi64(%arg0: !tla.vector<64xi64>) {
    return
  }
}

//--- reject-40xi64.mlir
module {
  func.func @reject_rank1_40xi64(%arg0: !tla.vector<40xi64>) {
    return
  }
}

//--- reject-f32-mask128.mlir
module {
  func.func @reject_oversized_mask_for_f32() {
    "tla.vec.func"() ({
      %m = "tla.create_mask"() {pattern = "ALL", dtype = f32} : () -> !tla.mask<128>
      "tla.yield"() : () -> ()
    }) {mode = "simd"} : () -> ()
    return
  }
}

//--- vl2-load-add-store.mlir
// VL2 load → add → store: IR uses !tla.vector_x2<i64> + !tla.mask<64>.
!ivec = !tla.tensor<!tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, RowMajor>, !tla.coord<0>, !tla.ptr<i64, ub, 8>>

module {
  func.func @vl2_load_add_store(
      %src_a: memref<64xi64, #hivm.address_space<ub>>,
      %src_b: memref<64xi64, #hivm.address_space<ub>>,
      %dst: memref<64xi64, #hivm.address_space<ub>>,
      %true_shape: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    %a = tla.tensor_desc %src_a shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xi64, #hivm.address_space<ub>> -> !ivec
    %b = tla.tensor_desc %src_b shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xi64, #hivm.address_space<ub>> -> !ivec
    %c = tla.tensor_desc %dst shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xi64, #hivm.address_space<ub>> -> !ivec
    "tla.vector"() ({
      "tla.vec.func"() ({
        %shape = "tla.make_shape"() : () -> !tla.shape<64>
        %coord = "tla.make_coord"() : () -> !tla.coord<0>
        %tile_a = "tla.tile_view"(%a, %shape, %coord) : (!ivec, !tla.shape<64>, !tla.coord<0>) -> !ivec
        %tile_b = "tla.tile_view"(%b, %shape, %coord) : (!ivec, !tla.shape<64>, !tla.coord<0>) -> !ivec
        %tile_c = "tla.tile_view"(%c, %shape, %coord) : (!ivec, !tla.shape<64>, !tla.coord<0>) -> !ivec
        %ra = tla.load_x2 %tile_a : !ivec -> !tla.vector_x2<i64>
        %rb = tla.load_x2 %tile_b : !ivec -> !tla.vector_x2<i64>
        %mask, %next = tla.update_mask %true_shape, i64 : !tla.mask<64>, index
        %sum = tla.add_x2 %ra, %rb mask %mask : !tla.vector_x2<i64>, !tla.vector_x2<i64> mask !tla.mask<64> -> !tla.vector_x2<i64>
        tla.store_x2 %tile_c, %sum mask %mask : !ivec, !tla.vector_x2<i64> mask !tla.mask<64>
      }) {mode = "simd"} : () -> ()
    }) : () -> ()
    return
  }
}

// AVE: IR Dump After TlaVectorRegionSimd
// AVE: ave.hir.vload <NORM>
// AVE-SAME: into vector<64xi64>
// AVE: ave.hir.vadd {{.*}} : vector<64xi64>
// AVE: ave.hir.masked_store <NORM_B64>

// VL2-LABEL: func.func @vl2_load_add_store
// VL2: vector_2xvl_s64
// VL2-DAG: vload_NORM_int64_t_rank1
// VL2-DAG: _mlir_ciface_vadd_int64_t
// VL2-DAG: masked_store_NORM_B64_int64_t_rank1
