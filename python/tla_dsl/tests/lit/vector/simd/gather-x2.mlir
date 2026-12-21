// RUN: %tla_compile %s -o - | %filecheck %s

// The Gather output slot is allocated in the helper entry and reused by the loop.
// CHECK-LABEL: func.func private @vector_region_
// CHECK: %[[RESULT:[0-9]+]] = llvm.alloca {{.*}} !llvm.struct<"vector_2xvl_s64",
// CHECK: cf.br ^[[HEADER:bb[0-9]+]]
// CHECK: ^[[HEADER]](
// CHECK: cf.cond_br {{.*}}, ^[[BODY:bb[0-9]+]],
// CHECK: ^[[BODY]]:
// CHECK: call @_mlir_ciface_gather_x2_u32(%[[RESULT]],
// CHECK: cf.br ^[[HEADER]]

// CHECK-LABEL: func.func private @vector_region_
// CHECK: %[[TILE_PTR:[^ ]+]] = llvm.getelementptr {{.*}}[64] : (!llvm.ptr<6>) -> !llvm.ptr<6>, i64
// CHECK: %[[LOW_PTR:[^ ]+]] = llvm.getelementptr {{.*}}[0, 0, 0]
// CHECK: %[[LOW:[^ ]+]] = llvm.load %[[LOW_PTR]] : !llvm.ptr -> vector<64xi32>
// CHECK: call @_mlir_ciface_gather_x2_u32({{[^,]+}}, %[[TILE_PTR]], %[[LOW]],

!source = !tla.tensor<!tla.layout<!tla.shape<128>, !tla.stride<1>, !tla.shape<128>, RowMajor>, !tla.coord<0>, !tla.ptr<i64, ub, 8>>
!indices = !tla.tensor<!tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, RowMajor>, !tla.coord<0>, !tla.ptr<ui32, ub, 4>>
!destination = !tla.tensor<!tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, RowMajor>, !tla.coord<0>, !tla.ptr<i64, ub, 8>>

!wide_tile = !tla.tensor<!tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, RowMajor>, !tla.coord<0>, !tla.ptr<ui64, ub, 8>>
!src_ptr = !tla.ptr<ui64, ub, 32>
!src_parent = !tla.tensor<!tla.layout<!tla.shape<128>, !tla.stride<1>, !tla.shape<128>, RowMajor>, !tla.coord<0>, !src_ptr>
!src_tile = !tla.tensor<!tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, RowMajor>, !tla.coord<64>, !src_ptr>

module {
  func.func @gather_in_loop(
      %src: memref<128xi64, #hivm.address_space<ub>>,
      %idx: memref<64xui32, #hivm.address_space<ub>>,
      %dst: memref<64xi64, #hivm.address_space<ub>>,
      %rounds: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    %c128 = arith.constant 128 : index
    %src_tile = tla.tensor_desc %src shape [%c1, %c128, %c1, %c1] stride [%c128, %c1, %c1, %c1] origin_shape [%c1, %c128] coord [%c0, %c0] : memref<128xi64, #hivm.address_space<ub>> -> !source
    %idx_tile = tla.tensor_desc %idx shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xui32, #hivm.address_space<ub>> -> !indices
    %dst_tile = tla.tensor_desc %dst shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xi64, #hivm.address_space<ub>> -> !destination
    "tla.vec.func"() ({
      %offsets = tla.load %idx_tile : !indices -> !tla.vector<64xui32>
      %mask = "tla.create_mask"() {dtype = i64, pattern = "ALL"} : () -> !tla.mask<64>
      scf.for %i = %c0 to %rounds step %c1 {
        %values = tla.gather %src_tile, %offsets mask %mask : !source, !tla.vector<64xui32> mask !tla.mask<64> -> !tla.vector_x2<i64>
        tla.store_x2 %dst_tile, %values mask %mask : !destination, !tla.vector_x2<i64> mask !tla.mask<64>
      }
    }) {mode = "simd"} : () -> ()
    return
  }

  func.func @gather_dynamic_subview(
      %address: i64,
      %indices: memref<64xui64, #hivm.address_space<ub>>,
      %dst: memref<64xui64, #hivm.address_space<ub>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    %c128 = arith.constant 128 : index
    %idx_desc = tla.tensor_desc %indices shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xui64, #hivm.address_space<ub>> -> !wide_tile
    %dst_desc = tla.tensor_desc %dst shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xui64, #hivm.address_space<ub>> -> !wide_tile
    "tla.vector"() ({
      "tla.vec.func"() ({
        %byte_offset = arith.constant 32 : i64
        %live_addr = arith.addi %address, %byte_offset : i64
        %ptr = tla.inttoptr %live_addr : i64 -> !src_ptr
        %parent = tla.tensor_desc %ptr shape [%c1, %c128, %c1, %c1] stride [%c128, %c1, %c1, %c1] origin_shape [%c1, %c128] coord [%c0, %c0] : !src_ptr -> !src_parent
        %shape = "tla.make_shape"() : () -> !tla.shape<64>
        %coord = "tla.make_coord"() : () -> !tla.coord<64>
        %tile = "tla.tile_view"(%parent, %shape, %coord) : (!src_parent, !tla.shape<64>, !tla.coord<64>) -> !src_tile
        %offsets = tla.load_x2 %idx_desc : !wide_tile -> !tla.vector_x2<ui64>
        %values = tla.gather %tile, %offsets : !src_tile, !tla.vector_x2<ui64> -> !tla.vector_x2<ui64>
        %mask = "tla.create_mask"() {dtype = ui64, pattern = "ALL"} : () -> !tla.mask<64>
        tla.store_x2 %dst_desc, %values mask %mask : !wide_tile, !tla.vector_x2<ui64> mask !tla.mask<64>
      }) {mode = "simd"} : () -> ()
    }) : () -> ()
    return
  }
}
