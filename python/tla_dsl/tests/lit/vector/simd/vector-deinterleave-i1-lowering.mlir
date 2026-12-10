// RUN: %tla_compile %s --mlir-print-ir-after=tla-vector-region-simd -o %t 2>&1 | %filecheck %s

// Bool (i1) rides the b8 carrier: the register rearrange is the i8 one.
!bvec = !tla.tensor<!tla.layout<!tla.shape<256>, !tla.stride<1>, !tla.shape<256>, RowMajor>, !tla.coord<0>, !tla.ptr<i1, ub, 1>>

module {
  func.func @vector_deinterleave_bool(
      %src0_memref: memref<256xi1, #hivm.address_space<ub>>,
      %src1_memref: memref<256xi1, #hivm.address_space<ub>>,
      %dst0_memref: memref<256xi1, #hivm.address_space<ub>>,
      %dst1_memref: memref<256xi1, #hivm.address_space<ub>>) {
    %src0_c0 = arith.constant 0 : index
    %src0_c1 = arith.constant 1 : index
    %src0_c256 = arith.constant 256 : index
    %src0 = tla.tensor_desc %src0_memref shape [%src0_c1, %src0_c256, %src0_c1, %src0_c1] stride [%src0_c256, %src0_c1, %src0_c1, %src0_c1] origin_shape [%src0_c1, %src0_c256] coord [%src0_c0, %src0_c0] : memref<256xi1, #hivm.address_space<ub>> -> !bvec
    %src1_c0 = arith.constant 0 : index
    %src1_c1 = arith.constant 1 : index
    %src1_c256 = arith.constant 256 : index
    %src1 = tla.tensor_desc %src1_memref shape [%src1_c1, %src1_c256, %src1_c1, %src1_c1] stride [%src1_c256, %src1_c1, %src1_c1, %src1_c1] origin_shape [%src1_c1, %src1_c256] coord [%src1_c0, %src1_c0] : memref<256xi1, #hivm.address_space<ub>> -> !bvec
    %dst0_c0 = arith.constant 0 : index
    %dst0_c1 = arith.constant 1 : index
    %dst0_c256 = arith.constant 256 : index
    %dst0 = tla.tensor_desc %dst0_memref shape [%dst0_c1, %dst0_c256, %dst0_c1, %dst0_c1] stride [%dst0_c256, %dst0_c1, %dst0_c1, %dst0_c1] origin_shape [%dst0_c1, %dst0_c256] coord [%dst0_c0, %dst0_c0] : memref<256xi1, #hivm.address_space<ub>> -> !bvec
    %dst1_c0 = arith.constant 0 : index
    %dst1_c1 = arith.constant 1 : index
    %dst1_c256 = arith.constant 256 : index
    %dst1 = tla.tensor_desc %dst1_memref shape [%dst1_c1, %dst1_c256, %dst1_c1, %dst1_c1] stride [%dst1_c256, %dst1_c1, %dst1_c1, %dst1_c1] origin_shape [%dst1_c1, %dst1_c256] coord [%dst1_c0, %dst1_c0] : memref<256xi1, #hivm.address_space<ub>> -> !bvec
    "tla.vec.func"() ({
      %shape = "tla.make_shape"() : () -> !tla.shape<256>
      %coord = "tla.make_coord"() : () -> !tla.coord<0>
      %src0_tile = "tla.tile_view"(%src0, %shape, %coord) : (!bvec, !tla.shape<256>, !tla.coord<0>) -> !bvec
      %src1_tile = "tla.tile_view"(%src1, %shape, %coord) : (!bvec, !tla.shape<256>, !tla.coord<0>) -> !bvec
      %dst0_tile = "tla.tile_view"(%dst0, %shape, %coord) : (!bvec, !tla.shape<256>, !tla.coord<0>) -> !bvec
      %dst1_tile = "tla.tile_view"(%dst1, %shape, %coord) : (!bvec, !tla.shape<256>, !tla.coord<0>) -> !bvec
      %v0 = tla.load %src0_tile : !bvec -> !tla.vector<256xi1>
      %v1 = tla.load %src1_tile : !bvec -> !tla.vector<256xi1>
      %r0, %r1 = tla.deinterleave %v0, %v1 : !tla.vector<256xi1>, !tla.vector<256xi1> -> !tla.vector<256xi1>, !tla.vector<256xi1>
      tla.store %dst0_tile, %r0 : !bvec, !tla.vector<256xi1>
      tla.store %dst1_tile, %r1 : !bvec, !tla.vector<256xi1>
    }) : () -> ()
    return
  }
}

// CHECK-LABEL: func.func private @vector_region_
// CHECK: %[[V0:.*]] = ave.hir.vload <NORM> %{{.*}} : memref<256xi8, strided<[1], offset: ?>, #hivm.address_space<ub>> into vector<256xi8>
// CHECK: %[[V1:.*]] = ave.hir.vload <NORM> %{{.*}} : memref<256xi8, strided<[1], offset: ?>, #hivm.address_space<ub>> into vector<256xi8>
// The rearrange takes the b8 carriers as loaded: no cast sits in between.
// CHECK-NEXT: %[[R0:.*]], %[[R1:.*]] = ave.hir.vdintlv %[[V0]], %[[V1]] : vector<256xi8>, vector<256xi8>
// CHECK: ave.hir.masked_store <NORM_B8> %{{.*}}, %{{.*}}, %[[R0]] : memref<256xi8, strided<[1], offset: ?>, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi8>
// CHECK: ave.hir.masked_store <NORM_B8> %{{.*}}, %{{.*}}, %[[R1]] : memref<256xi8, strided<[1], offset: ?>, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi8>
// CHECK-NOT: tla.deinterleave
