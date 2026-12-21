// RUN: %tla_compile %s -o %t.out
// RUN: %filecheck %s --input-file=%t.out

// CHECK: call @_mlir_ciface_scatter_x2_u32
// CHECK: %[[LOW_PTR:[^ ]+]] = llvm.getelementptr {{.*}}[0, 0, 0]
// CHECK: %[[LOW:[^ ]+]] = llvm.load %[[LOW_PTR]] : !llvm.ptr -> vector<64xi32>
// CHECK: call @_mlir_ciface_scatter_x2_u32({{[^,]+}}, {{[^,]+}}, %[[LOW]],
// CHECK: %[[TILE_PTR:[^ ]+]] = llvm.getelementptr {{.*}}[64] : (!llvm.ptr<6>) -> !llvm.ptr<6>, i64
// CHECK: call @_mlir_ciface_scatter_x2_u32(%[[TILE_PTR]],

!i64 = !tla.tensor<!tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, RowMajor>, !tla.coord<0>, !tla.ptr<i64, ub, 8>>
!ui64 = !tla.tensor<!tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, RowMajor>, !tla.coord<0>, !tla.ptr<ui64, ub, 8>>
!ui32 = !tla.tensor<!tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, RowMajor>, !tla.coord<0>, !tla.ptr<ui32, ub, 4>>
!dst_ptr = !tla.ptr<i64, ub, 32>
!dst_parent = !tla.tensor<!tla.layout<!tla.shape<128>, !tla.stride<1>, !tla.shape<128>, RowMajor>, !tla.coord<0>, !dst_ptr>
!dst_tile = !tla.tensor<!tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, RowMajor>, !tla.coord<64>, !dst_ptr>
module {
  func.func @scatter_i64_ui32(
      %src_a: memref<64xi64, #hivm.address_space<ub>>,
      %indices: memref<64xui32, #hivm.address_space<ub>>,
      %dst: memref<64xi64, #hivm.address_space<ub>>,
      %true_shape: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    %a = tla.tensor_desc %src_a shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xi64, #hivm.address_space<ub>> -> !i64
    %b = tla.tensor_desc %indices shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xui32, #hivm.address_space<ub>> -> !ui32
    %c = tla.tensor_desc %dst shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xi64, #hivm.address_space<ub>> -> !i64
    "tla.vector"() ({
      "tla.vec.func"() ({
        %shape = "tla.make_shape"() : () -> !tla.shape<64>
        %coord = "tla.make_coord"() : () -> !tla.coord<0>
        %tile_a = "tla.tile_view"(%a, %shape, %coord) : (!i64, !tla.shape<64>, !tla.coord<0>) -> !i64
        %tile_b = "tla.tile_view"(%b, %shape, %coord) : (!ui32, !tla.shape<64>, !tla.coord<0>) -> !ui32
        %tile_c = "tla.tile_view"(%c, %shape, %coord) : (!i64, !tla.shape<64>, !tla.coord<0>) -> !i64
        %ra = tla.load_x2 %tile_a : !i64 -> !tla.vector_x2<i64>
        %rb = tla.load %tile_b : !ui32 -> !tla.vector<64xui32>
        %mask, %next = tla.update_mask %true_shape, i64 : !tla.mask<64>, index
        tla.scatter %tile_c, %ra, %rb mask %mask : !i64, !tla.vector_x2<i64>, !tla.vector<64xui32> mask !tla.mask<64>
      }) {mode = "simd"} : () -> ()
    }) : () -> ()
    return
  }
  func.func @scatter_i64_ui64(
      %src_a: memref<64xi64, #hivm.address_space<ub>>,
      %indices: memref<64xui64, #hivm.address_space<ub>>,
      %dst: memref<64xi64, #hivm.address_space<ub>>,
      %true_shape: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    %a = tla.tensor_desc %src_a shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xi64, #hivm.address_space<ub>> -> !i64
    %b = tla.tensor_desc %indices shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xui64, #hivm.address_space<ub>> -> !ui64
    %c = tla.tensor_desc %dst shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xi64, #hivm.address_space<ub>> -> !i64
    "tla.vector"() ({
      "tla.vec.func"() ({
        %shape = "tla.make_shape"() : () -> !tla.shape<64>
        %coord = "tla.make_coord"() : () -> !tla.coord<0>
        %tile_a = "tla.tile_view"(%a, %shape, %coord) : (!i64, !tla.shape<64>, !tla.coord<0>) -> !i64
        %tile_b = "tla.tile_view"(%b, %shape, %coord) : (!ui64, !tla.shape<64>, !tla.coord<0>) -> !ui64
        %tile_c = "tla.tile_view"(%c, %shape, %coord) : (!i64, !tla.shape<64>, !tla.coord<0>) -> !i64
        %ra = tla.load_x2 %tile_a : !i64 -> !tla.vector_x2<i64>
        %rb = tla.load_x2 %tile_b : !ui64 -> !tla.vector_x2<ui64>
        %mask, %next = tla.update_mask %true_shape, i64 : !tla.mask<64>, index
        tla.scatter %tile_c, %ra, %rb mask %mask : !i64, !tla.vector_x2<i64>, !tla.vector_x2<ui64> mask !tla.mask<64>
      }) {mode = "simd"} : () -> ()
    }) : () -> ()
    return
  }
  func.func @scatter_ui64_ui32(
      %src_a: memref<64xui64, #hivm.address_space<ub>>,
      %indices: memref<64xui32, #hivm.address_space<ub>>,
      %dst: memref<64xui64, #hivm.address_space<ub>>,
      %true_shape: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    %a = tla.tensor_desc %src_a shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xui64, #hivm.address_space<ub>> -> !ui64
    %b = tla.tensor_desc %indices shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xui32, #hivm.address_space<ub>> -> !ui32
    %c = tla.tensor_desc %dst shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xui64, #hivm.address_space<ub>> -> !ui64
    "tla.vector"() ({
      "tla.vec.func"() ({
        %shape = "tla.make_shape"() : () -> !tla.shape<64>
        %coord = "tla.make_coord"() : () -> !tla.coord<0>
        %tile_a = "tla.tile_view"(%a, %shape, %coord) : (!ui64, !tla.shape<64>, !tla.coord<0>) -> !ui64
        %tile_b = "tla.tile_view"(%b, %shape, %coord) : (!ui32, !tla.shape<64>, !tla.coord<0>) -> !ui32
        %tile_c = "tla.tile_view"(%c, %shape, %coord) : (!ui64, !tla.shape<64>, !tla.coord<0>) -> !ui64
        %ra = tla.load_x2 %tile_a : !ui64 -> !tla.vector_x2<ui64>
        %rb = tla.load %tile_b : !ui32 -> !tla.vector<64xui32>
        %mask, %next = tla.update_mask %true_shape, ui64 : !tla.mask<64>, index
        tla.scatter %tile_c, %ra, %rb mask %mask : !ui64, !tla.vector_x2<ui64>, !tla.vector<64xui32> mask !tla.mask<64>
      }) {mode = "simd"} : () -> ()
    }) : () -> ()
    return
  }
  func.func @scatter_ui64_ui64(
      %src_a: memref<64xui64, #hivm.address_space<ub>>,
      %indices: memref<64xui64, #hivm.address_space<ub>>,
      %dst: memref<64xui64, #hivm.address_space<ub>>,
      %true_shape: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    %a = tla.tensor_desc %src_a shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xui64, #hivm.address_space<ub>> -> !ui64
    %b = tla.tensor_desc %indices shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xui64, #hivm.address_space<ub>> -> !ui64
    %c = tla.tensor_desc %dst shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xui64, #hivm.address_space<ub>> -> !ui64
    "tla.vector"() ({
      "tla.vec.func"() ({
        %shape = "tla.make_shape"() : () -> !tla.shape<64>
        %coord = "tla.make_coord"() : () -> !tla.coord<0>
        %tile_a = "tla.tile_view"(%a, %shape, %coord) : (!ui64, !tla.shape<64>, !tla.coord<0>) -> !ui64
        %tile_b = "tla.tile_view"(%b, %shape, %coord) : (!ui64, !tla.shape<64>, !tla.coord<0>) -> !ui64
        %tile_c = "tla.tile_view"(%c, %shape, %coord) : (!ui64, !tla.shape<64>, !tla.coord<0>) -> !ui64
        %ra = tla.load_x2 %tile_a : !ui64 -> !tla.vector_x2<ui64>
        %rb = tla.load_x2 %tile_b : !ui64 -> !tla.vector_x2<ui64>
        %mask, %next = tla.update_mask %true_shape, ui64 : !tla.mask<64>, index
        tla.scatter %tile_c, %ra, %rb mask %mask : !ui64, !tla.vector_x2<ui64>, !tla.vector_x2<ui64> mask !tla.mask<64>
      }) {mode = "simd"} : () -> ()
    }) : () -> ()
    return
  }

  func.func @scatter_dynamic_subview(
      %src: memref<64xi64, #hivm.address_space<ub>>,
      %indices: memref<64xui32, #hivm.address_space<ub>>,
      %address: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    %c128 = arith.constant 128 : index
    %src_desc = tla.tensor_desc %src shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xi64, #hivm.address_space<ub>> -> !i64
    %idx_desc = tla.tensor_desc %indices shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xui32, #hivm.address_space<ub>> -> !ui32
    "tla.vector"() ({
      "tla.vec.func"() ({
        %byte_offset = arith.constant 32 : i64
        %live_addr = arith.addi %address, %byte_offset : i64
        %ptr = tla.inttoptr %live_addr : i64 -> !dst_ptr
        %parent = tla.tensor_desc %ptr shape [%c1, %c128, %c1, %c1] stride [%c128, %c1, %c1, %c1] origin_shape [%c1, %c128] coord [%c0, %c0] : !dst_ptr -> !dst_parent
        %shape = "tla.make_shape"() : () -> !tla.shape<64>
        %coord = "tla.make_coord"() : () -> !tla.coord<64>
        %tile = "tla.tile_view"(%parent, %shape, %coord) : (!dst_parent, !tla.shape<64>, !tla.coord<64>) -> !dst_tile
        %values = tla.load_x2 %src_desc : !i64 -> !tla.vector_x2<i64>
        %offsets = tla.load %idx_desc : !ui32 -> !tla.vector<64xui32>
        tla.scatter %tile, %values, %offsets : !dst_tile, !tla.vector_x2<i64>, !tla.vector<64xui32>
      }) {mode = "simd"} : () -> ()
    }) : () -> ()
    return
  }
}
