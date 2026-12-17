// RUN: %tla_compile %s -o - | %filecheck %s

!ptr = !tla.ptr<i64, ub, 32>
!layout = !tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, RowMajor>
!origin = !tla.tensor<!layout, !tla.coord<0>, !ptr>
!load_window = !tla.tensor<!layout, !tla.coord<2>, !ptr>
!store_window = !tla.tensor<!layout, !tla.coord<3>, !ptr>
!packed_window = !tla.tensor<!layout, !tla.coord<8>, !ptr>

module {
  func.func @pointer_backed_windows(
      %src: i64, %dst: i64, %result: memref<64xi64, #hivm.address_space<ub>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c8 = arith.constant 8 : index
    %c64 = arith.constant 64 : index
    %src_offset = arith.constant 8 : i64
    %dst_offset = arith.constant 32 : i64
    %out = tla.tensor_desc %result shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xi64, #hivm.address_space<ub>> -> !origin
    "tla.vec.func"() ({
      %src_base = arith.addi %src, %src_offset : i64
      %dst_base = arith.addi %dst, %dst_offset : i64
      %src_ptr = tla.inttoptr %src_base : i64 -> !ptr
      %dst_ptr = tla.inttoptr %dst_base : i64 -> !ptr
      %load = tla.tensor_desc %src_ptr shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c2] : !ptr -> !load_window
      %store = tla.tensor_desc %dst_ptr shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c3] : !ptr -> !store_window
      %packed = tla.tensor_desc %dst_ptr shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c8] : !ptr -> !packed_window
      %value = tla.load %load {unaligned_ub_access} : !load_window -> !tla.vector_x2<i64>
      tla.store %store, %value {unaligned_ub_access} : !store_window, !tla.vector_x2<i64>
      %mask = "tla.create_mask"() {dtype = i64, pattern = "ALL"} : () -> !tla.mask<64>
      tla.store_x2 %packed, %value mask %mask {packed} : !packed_window, !tla.vector_x2<i64> mask !tla.mask<64>
      tla.store_x2 %out, %value mask %mask : !origin, !tla.vector_x2<i64> mask !tla.mask<64>
    }) {mode = "simd"} : () -> ()
    return
  }
}

// CHECK-LABEL: func.func private @vector_region_
// CHECK: %[[LOAD_ADDR:.*]] = llvm.getelementptr {{.*}}[2] : (!llvm.ptr<6>) -> !llvm.ptr<6>, i64
// CHECK: call @_mlir_ciface_load_unalign_normal_x2({{[^,]+}}, %[[LOAD_ADDR]])
// CHECK: %[[STORE_ADDR:.*]] = llvm.getelementptr {{.*}}[3] : (!llvm.ptr<6>) -> !llvm.ptr<6>, i64
// CHECK: call @_mlir_ciface_store_unalign_normal_x2(%[[STORE_ADDR]],
// CHECK: %[[PACK_ADDR:.*]] = llvm.getelementptr {{.*}}[8] : (!llvm.ptr<6>) -> !llvm.ptr<6>, i64
// CHECK: call @_mlir_ciface_store_x2_pack_b64(%[[PACK_ADDR]],
