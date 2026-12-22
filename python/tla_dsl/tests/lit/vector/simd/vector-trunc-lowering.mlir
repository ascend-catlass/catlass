// RUN: %tla_compile %s --mlir-print-ir-after=tla-vector-region-simd -o %t 2>&1 | %filecheck %s

!fvec = !tla.tensor<!tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, ub, 4>>
!hvec = !tla.tensor<!tla.layout<!tla.shape<128>, !tla.stride<1>, !tla.shape<128>, RowMajor>, !tla.coord<0>, !tla.ptr<f16, ub, 2>>
!bvec = !tla.tensor<!tla.layout<!tla.shape<128>, !tla.stride<1>, !tla.shape<128>, RowMajor>, !tla.coord<0>, !tla.ptr<bf16, ub, 4>>

module {
  // f32 with a mask: the trunc frontend emits a same-type cast with
  // CAST_TRUNC (3), which lowers to ave.hir.vtrc <trunc>.
  func.func @vector_trunc_f32(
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
      %v1 = tla.cast %v0, [0, 0, 3] mask %mask : !tla.vector<64xf32> mask !tla.mask<64> -> !tla.vector<64xf32>
      tla.store %dst_tile, %v1 : !fvec, !tla.vector<64xf32>
    }) : () -> ()
    return
  }

  func.func @vector_trunc_f16(
      %src_memref: memref<128xf16, #hivm.address_space<ub>>,
      %dst_memref: memref<128xf16, #hivm.address_space<ub>>) {
    %src_c0 = arith.constant 0 : index
    %src_c1 = arith.constant 1 : index
    %src_c128 = arith.constant 128 : index
    %src = tla.tensor_desc %src_memref shape [%src_c1, %src_c128, %src_c1, %src_c1] stride [%src_c128, %src_c1, %src_c1, %src_c1] origin_shape [%src_c1, %src_c128] coord [%src_c0, %src_c0] : memref<128xf16, #hivm.address_space<ub>> -> !hvec
    %dst_c0 = arith.constant 0 : index
    %dst_c1 = arith.constant 1 : index
    %dst_c128 = arith.constant 128 : index
    %dst = tla.tensor_desc %dst_memref shape [%dst_c1, %dst_c128, %dst_c1, %dst_c1] stride [%dst_c128, %dst_c1, %dst_c1, %dst_c1] origin_shape [%dst_c1, %dst_c128] coord [%dst_c0, %dst_c0] : memref<128xf16, #hivm.address_space<ub>> -> !hvec
    "tla.vec.func"() ({
      %shape = "tla.make_shape"() : () -> !tla.shape<128>
      %coord = "tla.make_coord"() : () -> !tla.coord<0>
      %src_tile = "tla.tile_view"(%src, %shape, %coord) : (!hvec, !tla.shape<128>, !tla.coord<0>) -> !hvec
      %dst_tile = "tla.tile_view"(%dst, %shape, %coord) : (!hvec, !tla.shape<128>, !tla.coord<0>) -> !hvec
      %v0 = tla.load %src_tile : !hvec -> !tla.vector<128xf16>
      %v1 = tla.cast %v0, [0, 0, 3] : !tla.vector<128xf16> -> !tla.vector<128xf16>
      tla.store %dst_tile, %v1 : !hvec, !tla.vector<128xf16>
    }) : () -> ()
    return
  }

  func.func @vector_trunc_bf16(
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
      %v1 = tla.cast %v0, [0, 0, 3] : !tla.vector<128xbf16> -> !tla.vector<128xbf16>
      tla.store %dst_tile, %v1 : !bvec, !tla.vector<128xbf16>
    }) : () -> ()
    return
  }
}

// CHECK-LABEL: func.func private @vector_region_
// CHECK: %[[MASK:.*]] = ave.hir.pge <M4>
// CHECK: ave.hir.vtrc %{{.*}}, <trunc>, %[[MASK]] : vector<64xf32>, vector<256xi1>, vector<64xf32>
// CHECK-LABEL: func.func private @vector_region_
// CHECK: ave.hir.vtrc {{.*}}, <trunc>{{.*}} : vector<128xf16>, vector<256xi1>, vector<128xf16>
// CHECK-LABEL: func.func private @vector_region_
// CHECK: ave.hir.vtrc {{.*}}, <trunc>{{.*}} : vector<128xbf16>, vector<256xi1>, vector<128xbf16>
// CHECK-NOT: tla.cast
// CHECK-NOT: tla.trunc
// CHECK-NOT: tla.floor
