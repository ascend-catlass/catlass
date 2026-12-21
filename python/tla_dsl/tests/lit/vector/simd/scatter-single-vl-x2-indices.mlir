// RUN: %tla_compile %s -o - | %filecheck %s

// CHECK-LABEL: func.func private @vector_region_
// CHECK: %[[WORDS:[^ ]+]] = llvm.getelementptr {{.*}}[0, 0, 0]
// CHECK: %[[LOW:[^ ]+]] = llvm.load %[[WORDS]] : !llvm.ptr -> vector<64xi32>
// CHECK: %[[INDEX:[^ ]+]] = builtin.unrealized_conversion_cast %[[LOW]] : vector<64xi32> to vector<64xui32>
// CHECK: call @scatter_int64_t_u32({{.*}}, %[[INDEX]], {{.*}})

!src = !tla.tensor<!tla.layout<!tla.shape<32>, !tla.stride<1>, !tla.shape<32>, RowMajor>, !tla.coord<0>, !tla.ptr<i64, ub, 8>>
!indices = !tla.tensor<!tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, RowMajor>, !tla.coord<0>, !tla.ptr<ui64, ub, 8>>
!dst = !tla.tensor<!tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, RowMajor>, !tla.coord<0>, !tla.ptr<i64, ub, 8>>

module {
  func.func @scatter_mixed(
      %src: memref<32xi64, #hivm.address_space<ub>>,
      %indices: memref<64xui64, #hivm.address_space<ub>>,
      %dst: memref<64xi64, #hivm.address_space<ub>>,
      %valid: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c32 = arith.constant 32 : index
    %c64 = arith.constant 64 : index
    %src_tile = tla.tensor_desc %src shape [%c1, %c32, %c1, %c1] stride [%c32, %c1, %c1, %c1] origin_shape [%c1, %c32] coord [%c0, %c0] : memref<32xi64, #hivm.address_space<ub>> -> !src
    %idx_tile = tla.tensor_desc %indices shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xui64, #hivm.address_space<ub>> -> !indices
    %dst_tile = tla.tensor_desc %dst shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xi64, #hivm.address_space<ub>> -> !dst
    "tla.vec.func"() ({
      %values = tla.load %src_tile : !src -> !tla.vector<32xi64>
      %offsets = tla.load_x2 %idx_tile : !indices -> !tla.vector_x2<ui64>
      %mask, %next = tla.update_mask %valid, i64 : !tla.mask<32>, index
      tla.scatter %dst_tile, %values, %offsets mask %mask : !dst, !tla.vector<32xi64>, !tla.vector_x2<ui64> mask !tla.mask<32>
    }) {mode = "simd"} : () -> ()
    return
  }
}
