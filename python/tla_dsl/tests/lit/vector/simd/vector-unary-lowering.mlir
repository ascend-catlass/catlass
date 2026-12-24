// RUN: %tla_compile %s --mlir-print-ir-after=tla-vector-region-simd -o %t 2>&1 | %filecheck %s --implicit-check-not=tla.exp --implicit-check-not=tla.log --implicit-check-not=tla.sqrt --implicit-check-not=tla.cast --implicit-check-not=tla.abs --implicit-check-not=tla.neg

!fvec = !tla.tensor<!tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, ub, 4>>
!ivec = !tla.tensor<!tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, RowMajor>, !tla.coord<0>, !tla.ptr<i32, ub, 4>>
!bvec = !tla.tensor<!tla.layout<!tla.shape<128>, !tla.stride<1>, !tla.shape<128>, RowMajor>, !tla.coord<0>, !tla.ptr<bf16, ub, 4>>

module {
  func.func @vector_unary_f32(
      %src_memref: memref<64xf32, #hivm.address_space<ub>>,
      %dst_memref: memref<64xf32, #hivm.address_space<ub>>) {
    %src_c0 = arith.constant 0 : index
    %src_c1 = arith.constant 1 : index
    %src_c64 = arith.constant 64 : index
    %src = tla.tensor_desc %src_memref shape [%src_c1, %src_c64, %src_c1, %src_c1] stride [%src_c64, %src_c1, %src_c1, %src_c1] origin_shape [%src_c1, %src_c64] coord [%src_c0, %src_c0] : memref<64xf32, #hivm.address_space<ub>> -> !fvec
    %dst_c0 = arith.constant 0 : index
    %dst_c1 = arith.constant 1 : index
    %dst_c64 = arith.constant 64 : index
    %dst = tla.tensor_desc %dst_memref shape [%dst_c1, %dst_c64, %dst_c1, %dst_c1] stride [%dst_c64, %dst_c1, %dst_c1, %dst_c1] origin_shape [%dst_c1, %dst_c64] coord [%dst_c0, %dst_c0] : memref<64xf32, #hivm.address_space<ub>> -> !fvec
    "tla.vec.func"() ({
      %shape = "tla.make_shape"() : () -> !tla.shape<64>
      %coord = "tla.make_coord"() : () -> !tla.coord<0>
      %src_tile = "tla.tile_view"(%src, %shape, %coord) : (!fvec, !tla.shape<64>, !tla.coord<0>) -> !fvec
      %dst_tile = "tla.tile_view"(%dst, %shape, %coord) : (!fvec, !tla.shape<64>, !tla.coord<0>) -> !fvec
      %mask = "tla.create_mask"() {dtype = f32, pattern = "M4"} : () -> !tla.mask<64>
      %v0 = tla.load %src_tile : !fvec -> !tla.vector<64xf32>
      %v1 = tla.exp %v0 : !tla.vector<64xf32> -> !tla.vector<64xf32>
      %v2 = tla.log %v1 : !tla.vector<64xf32> -> !tla.vector<64xf32>
      %v3 = tla.sqrt %v2 : !tla.vector<64xf32> -> !tla.vector<64xf32>
      %v3f = tla.cast %v3, [0, 0, 1] mask %mask : !tla.vector<64xf32> mask !tla.mask<64> -> !tla.vector<64xf32>
      %v3r = tla.cast %v3f, [0, 0, 5] mask %mask : !tla.vector<64xf32> mask !tla.mask<64> -> !tla.vector<64xf32>
      %v4 = tla.neg %v3r : !tla.vector<64xf32> -> !tla.vector<64xf32>
      %v5 = tla.abs %v4 mask %mask : !tla.vector<64xf32> mask !tla.mask<64> -> !tla.vector<64xf32>
      tla.store %dst_tile, %v5 : !fvec, !tla.vector<64xf32>
    }) : () -> ()
    return
  }

  func.func @vector_unary_i32(
      %src_memref: memref<64xi32, #hivm.address_space<ub>>,
      %dst_memref: memref<64xi32, #hivm.address_space<ub>>) {
    %src_c0 = arith.constant 0 : index
    %src_c1 = arith.constant 1 : index
    %src_c64 = arith.constant 64 : index
    %src = tla.tensor_desc %src_memref shape [%src_c1, %src_c64, %src_c1, %src_c1] stride [%src_c64, %src_c1, %src_c1, %src_c1] origin_shape [%src_c1, %src_c64] coord [%src_c0, %src_c0] : memref<64xi32, #hivm.address_space<ub>> -> !ivec
    %dst_c0 = arith.constant 0 : index
    %dst_c1 = arith.constant 1 : index
    %dst_c64 = arith.constant 64 : index
    %dst = tla.tensor_desc %dst_memref shape [%dst_c1, %dst_c64, %dst_c1, %dst_c1] stride [%dst_c64, %dst_c1, %dst_c1, %dst_c1] origin_shape [%dst_c1, %dst_c64] coord [%dst_c0, %dst_c0] : memref<64xi32, #hivm.address_space<ub>> -> !ivec
    "tla.vec.func"() ({
      %shape = "tla.make_shape"() : () -> !tla.shape<64>
      %coord = "tla.make_coord"() : () -> !tla.coord<0>
      %src_tile = "tla.tile_view"(%src, %shape, %coord) : (!ivec, !tla.shape<64>, !tla.coord<0>) -> !ivec
      %dst_tile = "tla.tile_view"(%dst, %shape, %coord) : (!ivec, !tla.shape<64>, !tla.coord<0>) -> !ivec
      %v0 = tla.load %src_tile : !ivec -> !tla.vector<64xi32>
      %v1 = tla.abs %v0 : !tla.vector<64xi32> -> !tla.vector<64xi32>
      %v2 = tla.neg %v1 : !tla.vector<64xi32> -> !tla.vector<64xi32>
      tla.store %dst_tile, %v2 : !ivec, !tla.vector<64xi32>
    }) : () -> ()
    return
  }

  // bf16 uses the same AVE vtrc form through same-type rounding casts
  // (CAST_FLOOR = 1, CAST_ROUNDEVEN = 5).
  func.func @vector_floor_roundeven_bf16(
      %src_memref: memref<128xbf16, #hivm.address_space<ub>>,
      %dst_memref: memref<128xbf16, #hivm.address_space<ub>>) {
    %src_c0 = arith.constant 0 : index
    %src_c1 = arith.constant 1 : index
    %src_c128 = arith.constant 128 : index
    %src = tla.tensor_desc %src_memref shape [%src_c1, %src_c128, %src_c1, %src_c1] stride [%src_c128, %src_c1, %src_c1, %src_c1] origin_shape [%src_c1, %src_c128] coord [%src_c0, %src_c0] : memref<128xbf16, #hivm.address_space<ub>> -> !bvec
    %dst_c0 = arith.constant 0 : index
    %dst_c1 = arith.constant 1 : index
    %dst_c128 = arith.constant 128 : index
    %dst = tla.tensor_desc %dst_memref shape [%dst_c1, %dst_c128, %dst_c1, %dst_c1] stride [%dst_c128, %dst_c1, %dst_c1, %dst_c1] origin_shape [%dst_c1, %dst_c128] coord [%dst_c0, %dst_c0] : memref<128xbf16, #hivm.address_space<ub>> -> !bvec
    "tla.vec.func"() ({
      %shape = "tla.make_shape"() : () -> !tla.shape<128>
      %coord = "tla.make_coord"() : () -> !tla.coord<0>
      %src_tile = "tla.tile_view"(%src, %shape, %coord) : (!bvec, !tla.shape<128>, !tla.coord<0>) -> !bvec
      %dst_tile = "tla.tile_view"(%dst, %shape, %coord) : (!bvec, !tla.shape<128>, !tla.coord<0>) -> !bvec
      %v0 = tla.load %src_tile : !bvec -> !tla.vector<128xbf16>
      %v1 = tla.cast %v0, [0, 0, 1] : !tla.vector<128xbf16> -> !tla.vector<128xbf16>
      %v2 = tla.cast %v1, [0, 0, 5] : !tla.vector<128xbf16> -> !tla.vector<128xbf16>
      tla.store %dst_tile, %v2 : !bvec, !tla.vector<128xbf16>
    }) : () -> ()
    return
  }
}

// CHECK-LABEL: func.func private @vector_region_
// CHECK: %[[MASK:.*]] = ave.hir.pge <M4>
// CHECK: ave.hir.vexp
// CHECK: ave.hir.vln
// CHECK: ave.hir.vsqrt
// CHECK: ave.hir.vtrc %{{.*}}, <floor>, %[[MASK]]
// CHECK: ave.hir.vtrc %{{.*}}, <rint>, %[[MASK]]
// CHECK: ave.hir.vneg
// CHECK: ave.hir.vabs
// CHECK-LABEL: func.func private @vector_region_
// CHECK: ave.hir.vabs
// CHECK: ave.hir.vneg
// CHECK-LABEL: func.func private @vector_region_
// CHECK: ave.hir.vtrc {{.*}}, <floor>
// CHECK: ave.hir.vtrc {{.*}}, <rint>
