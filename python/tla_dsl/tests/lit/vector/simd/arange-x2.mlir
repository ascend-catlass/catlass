// RUN: %tla_compile %s -o %t.out
// RUN: %filecheck %s --input-file=%t.out

// CHECK: call @_mlir_ciface_vci_int64_t

// Generate a double-VL i64 sequence and store it with a 64-lane mask.
!ivec = !tla.tensor<!tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, RowMajor>, !tla.coord<0>, !tla.ptr<i64, ub, 8>>

module {
  func.func @vl2_arange(
      %dst: memref<64xi64, #hivm.address_space<ub>>,
      %true_shape: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    %dst_tensor = tla.tensor_desc %dst shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xi64, #hivm.address_space<ub>> -> !ivec
    "tla.vector"() ({
      "tla.vec.func"() ({
        %shape = "tla.make_shape"() : () -> !tla.shape<64>
        %coord = "tla.make_coord"() : () -> !tla.coord<0>
        %dst_tile = "tla.tile_view"(%dst_tensor, %shape, %coord) : (!ivec, !tla.shape<64>, !tla.coord<0>) -> !ivec
        %mask, %next = tla.update_mask %true_shape, i64 : !tla.mask<64>, index
        %base = arith.constant 4294967296 : i64
        %sequence = tla.arange %base {order = "decrease"} : i64 -> !tla.vector_x2<i64>
        tla.store_x2 %dst_tile, %sequence mask %mask : !ivec, !tla.vector_x2<i64> mask !tla.mask<64>
      }) {mode = "simd"} : () -> ()
    }) : () -> ()
    return
  }
}
