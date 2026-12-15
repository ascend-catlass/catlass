// RUN: %tla_compile %s -o %t.out
// RUN: %filecheck %s --input-file=%t.out

// CHECK: call @_mlir_ciface_vdintlv_int64_t

// VL2 load → add → store: IR uses !tla.vector_x2<i64> + !tla.mask<64>.
!ivec = !tla.tensor<!tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, RowMajor>, !tla.coord<0>, !tla.ptr<i64, ub, 8>>

module {
  func.func @vl2_deinterleave(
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
        %result:2 = tla.deinterleave %ra, %rb : !tla.vector_x2<i64>, !tla.vector_x2<i64> -> !tla.vector_x2<i64>, !tla.vector_x2<i64>
        tla.store_x2 %tile_a, %result#0 mask %mask : !ivec, !tla.vector_x2<i64> mask !tla.mask<64>
        tla.store_x2 %tile_c, %result#1 mask %mask : !ivec, !tla.vector_x2<i64> mask !tla.mask<64>
      }) {mode = "simd"} : () -> ()
    }) : () -> ()
    return
  }
}
