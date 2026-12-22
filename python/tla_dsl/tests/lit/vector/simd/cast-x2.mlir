// RUN: %tla_compile %s -o %t.out
// RUN: %filecheck %s --input-file=%t.out

// CHECK-DAG: call @_mlir_ciface_cast_i32_to_i64_reg_x2
// CHECK-DAG: call @_mlir_ciface_cast_int64_t_to_float

!ti32 = !tla.tensor<!tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, RowMajor>, !tla.coord<0>, !tla.ptr<i32, ub, 4>>
!tf32 = !tla.tensor<!tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, ub, 4>>
!ivec = !tla.tensor<!tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, RowMajor>, !tla.coord<0>, !tla.ptr<i64, ub, 8>>

module {
  func.func @cast_x2(
      %src_a: memref<64xi32, #hivm.address_space<ub>>,
      %src_b: memref<64xi64, #hivm.address_space<ub>>,
      %dst: memref<64xf32, #hivm.address_space<ub>>,
      %true_shape: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    %a = tla.tensor_desc %src_a shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xi32, #hivm.address_space<ub>> -> !ti32
    %b = tla.tensor_desc %src_b shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xi64, #hivm.address_space<ub>> -> !ivec
    %c = tla.tensor_desc %dst shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xf32, #hivm.address_space<ub>> -> !tf32
    "tla.vector"() ({
      "tla.vec.func"() ({
        %shape = "tla.make_shape"() : () -> !tla.shape<64>
        %coord = "tla.make_coord"() : () -> !tla.coord<0>
        %tile_a = "tla.tile_view"(%a, %shape, %coord) : (!ti32, !tla.shape<64>, !tla.coord<0>) -> !ti32
        %tile_b = "tla.tile_view"(%b, %shape, %coord) : (!ivec, !tla.shape<64>, !tla.coord<0>) -> !ivec
        %tile_c = "tla.tile_view"(%c, %shape, %coord) : (!tf32, !tla.shape<64>, !tla.coord<0>) -> !tf32
        %mask, %next = tla.update_mask %true_shape, i64 : !tla.mask<64>, index
        %p = tla.load %tile_a : !ti32 -> !tla.vector<64xi32>
        %v = tla.cast %p, [0, 0, 4] mask %mask : !tla.vector<64xi32> mask !tla.mask<64> -> !tla.vector_x2<i64>
        %f = tla.cast %v, [0, 0, 4] mask %mask : !tla.vector_x2<i64> mask !tla.mask<64> -> !tla.vector<64xf32>
        tla.store %tile_c, %f : !tf32, !tla.vector<64xf32>
      }) {mode = "simd"} : () -> ()
    }) : () -> ()
    return
  }
}
