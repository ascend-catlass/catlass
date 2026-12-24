// RUN: %tla_compile %s --mlir-print-ir-after=tla-vector-region-simd -o %t 2>&1 | %filecheck %s

// tla.full with a full-width register source: lane 0 is broadcast and the
// other lanes are ignored, through the same AVE vector_broadcast (low = true)
// that a one-lane fragment takes. Bool rides the i8 carrier; the 64-bit types
// keep the linked bitcode helper.

!f32vec = !tla.tensor<!tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, ub, 4>>
!bvec = !tla.tensor<!tla.layout<!tla.shape<256>, !tla.stride<1>, !tla.shape<256>, RowMajor>, !tla.coord<0>, !tla.ptr<i1, ub, 1>>
!i64vec = !tla.tensor<!tla.layout<!tla.shape<32>, !tla.stride<1>, !tla.shape<32>, RowMajor>, !tla.coord<0>, !tla.ptr<i64, ub, 8>>
!u64vec = !tla.tensor<!tla.layout<!tla.shape<32>, !tla.stride<1>, !tla.shape<32>, RowMajor>, !tla.coord<0>, !tla.ptr<ui64, ub, 8>>

module {
  func.func @full_register_f32(
      %src_memref: memref<64xf32, #hivm.address_space<ub>>,
      %dst_memref: memref<64xf32, #hivm.address_space<ub>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    %s = tla.tensor_desc %src_memref shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xf32, #hivm.address_space<ub>> -> !f32vec
    %d = tla.tensor_desc %dst_memref shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xf32, #hivm.address_space<ub>> -> !f32vec
    "tla.vec.func"() ({
      %shape = "tla.make_shape"() : () -> !tla.shape<64>
      %coord = "tla.make_coord"() : () -> !tla.coord<0>
      %st = "tla.tile_view"(%s, %shape, %coord) : (!f32vec, !tla.shape<64>, !tla.coord<0>) -> !f32vec
      %dt = "tla.tile_view"(%d, %shape, %coord) : (!f32vec, !tla.shape<64>, !tla.coord<0>) -> !f32vec
      %v = tla.load %st : !f32vec -> !tla.vector<64xf32>
      %full = tla.full %v : !tla.vector<64xf32> -> !tla.vector<64xf32>
      tla.store %dt, %full : !f32vec, !tla.vector<64xf32>
    }) : () -> ()
    return
  }

  func.func @full_register_f32_masked(
      %src_memref: memref<64xf32, #hivm.address_space<ub>>,
      %dst_memref: memref<64xf32, #hivm.address_space<ub>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    %s = tla.tensor_desc %src_memref shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xf32, #hivm.address_space<ub>> -> !f32vec
    %d = tla.tensor_desc %dst_memref shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xf32, #hivm.address_space<ub>> -> !f32vec
    "tla.vec.func"() ({
      %shape = "tla.make_shape"() : () -> !tla.shape<64>
      %coord = "tla.make_coord"() : () -> !tla.coord<0>
      %st = "tla.tile_view"(%s, %shape, %coord) : (!f32vec, !tla.shape<64>, !tla.coord<0>) -> !f32vec
      %dt = "tla.tile_view"(%d, %shape, %coord) : (!f32vec, !tla.shape<64>, !tla.coord<0>) -> !f32vec
      %mask = "tla.create_mask"() {pattern = "H", dtype = f32} : () -> !tla.mask<64>
      %v = tla.load %st : !f32vec -> !tla.vector<64xf32>
      %full = tla.full %v mask %mask : !tla.vector<64xf32> mask !tla.mask<64> -> !tla.vector<64xf32>
      tla.store %dt, %full : !f32vec, !tla.vector<64xf32>
    }) : () -> ()
    return
  }

  func.func @full_register_bool(
      %src_memref: memref<256xi1, #hivm.address_space<ub>>,
      %dst_memref: memref<256xi1, #hivm.address_space<ub>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c256 = arith.constant 256 : index
    %s = tla.tensor_desc %src_memref shape [%c1, %c256, %c1, %c1] stride [%c256, %c1, %c1, %c1] origin_shape [%c1, %c256] coord [%c0, %c0] : memref<256xi1, #hivm.address_space<ub>> -> !bvec
    %d = tla.tensor_desc %dst_memref shape [%c1, %c256, %c1, %c1] stride [%c256, %c1, %c1, %c1] origin_shape [%c1, %c256] coord [%c0, %c0] : memref<256xi1, #hivm.address_space<ub>> -> !bvec
    "tla.vec.func"() ({
      %shape = "tla.make_shape"() : () -> !tla.shape<256>
      %coord = "tla.make_coord"() : () -> !tla.coord<0>
      %st = "tla.tile_view"(%s, %shape, %coord) : (!bvec, !tla.shape<256>, !tla.coord<0>) -> !bvec
      %dt = "tla.tile_view"(%d, %shape, %coord) : (!bvec, !tla.shape<256>, !tla.coord<0>) -> !bvec
      %v = tla.load %st : !bvec -> !tla.vector<256xi1>
      %full = tla.full %v : !tla.vector<256xi1> -> !tla.vector<256xi1>
      tla.store %dt, %full : !bvec, !tla.vector<256xi1>
    }) : () -> ()
    return
  }

  func.func @full_register_i64(
      %src_memref: memref<32xi64, #hivm.address_space<ub>>,
      %dst_memref: memref<32xi64, #hivm.address_space<ub>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c32 = arith.constant 32 : index
    %s = tla.tensor_desc %src_memref shape [%c1, %c32, %c1, %c1] stride [%c32, %c1, %c1, %c1] origin_shape [%c1, %c32] coord [%c0, %c0] : memref<32xi64, #hivm.address_space<ub>> -> !i64vec
    %d = tla.tensor_desc %dst_memref shape [%c1, %c32, %c1, %c1] stride [%c32, %c1, %c1, %c1] origin_shape [%c1, %c32] coord [%c0, %c0] : memref<32xi64, #hivm.address_space<ub>> -> !i64vec
    "tla.vec.func"() ({
      %shape = "tla.make_shape"() : () -> !tla.shape<32>
      %coord = "tla.make_coord"() : () -> !tla.coord<0>
      %st = "tla.tile_view"(%s, %shape, %coord) : (!i64vec, !tla.shape<32>, !tla.coord<0>) -> !i64vec
      %dt = "tla.tile_view"(%d, %shape, %coord) : (!i64vec, !tla.shape<32>, !tla.coord<0>) -> !i64vec
      %v = tla.load %st : !i64vec -> !tla.vector<32xi64>
      %full = tla.full %v : !tla.vector<32xi64> -> !tla.vector<32xi64>
      tla.store %dt, %full : !i64vec, !tla.vector<32xi64>
    }) : () -> ()
    return
  }

  func.func @full_register_u64(
      %src_memref: memref<32xui64, #hivm.address_space<ub>>,
      %dst_memref: memref<32xui64, #hivm.address_space<ub>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c32 = arith.constant 32 : index
    %s = tla.tensor_desc %src_memref shape [%c1, %c32, %c1, %c1] stride [%c32, %c1, %c1, %c1] origin_shape [%c1, %c32] coord [%c0, %c0] : memref<32xui64, #hivm.address_space<ub>> -> !u64vec
    %d = tla.tensor_desc %dst_memref shape [%c1, %c32, %c1, %c1] stride [%c32, %c1, %c1, %c1] origin_shape [%c1, %c32] coord [%c0, %c0] : memref<32xui64, #hivm.address_space<ub>> -> !u64vec
    "tla.vec.func"() ({
      %shape = "tla.make_shape"() : () -> !tla.shape<32>
      %coord = "tla.make_coord"() : () -> !tla.coord<0>
      %st = "tla.tile_view"(%s, %shape, %coord) : (!u64vec, !tla.shape<32>, !tla.coord<0>) -> !u64vec
      %dt = "tla.tile_view"(%d, %shape, %coord) : (!u64vec, !tla.shape<32>, !tla.coord<0>) -> !u64vec
      %v = tla.load %st : !u64vec -> !tla.vector<32xui64>
      %full = tla.full %v : !tla.vector<32xui64> -> !tla.vector<32xui64>
      tla.store %dt, %full : !u64vec, !tla.vector<32xui64>
    }) : () -> ()
    return
  }
}

// The loaded register feeds the broadcast directly (low = true selects lane 0);
// no cast or shuffle sits between the load and the splat.
// CHECK-LABEL: func.func private @vector_region_0
// CHECK: %[[SRC:.*]] = ave.hir.vload <NORM> %{{.*}} : memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<ub>> into vector<64xf32>
// CHECK-NEXT: %[[DST:.*]] = ave.hir.vector_broadcast %[[SRC]], %{{.*}}, true : vector<64xf32>, vector<256xi1> -> vector<64xf32>
// CHECK: ave.hir.masked_store <NORM_B32> %{{.*}}, %{{.*}}, %[[DST]] : memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>, vector<256xi1>, vector<64xf32>
// CHECK-NOT: tla.full

// An explicit predicate is forwarded to the broadcast.
// CHECK-LABEL: func.func private @vector_region_1
// CHECK: %[[MASK:.*]] = ave.hir.pge <H> {{.*}} : vector<256xi1>
// CHECK: %[[SRC:.*]] = ave.hir.vload <NORM> %{{.*}} : memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<ub>> into vector<64xf32>
// CHECK-NEXT: %[[DST:.*]] = ave.hir.vector_broadcast %[[SRC]], %[[MASK]], true : vector<64xf32>, vector<256xi1> -> vector<64xf32>
// CHECK: ave.hir.masked_store <NORM_B32> %{{.*}}, %{{.*}}, %[[DST]] : memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>, vector<256xi1>, vector<64xf32>
// CHECK-NOT: tla.full

// Bool rides the i8 carrier.
// CHECK-LABEL: func.func private @vector_region_2
// CHECK: %[[SRC:.*]] = ave.hir.vload <NORM> %{{.*}} : memref<256xi8, strided<[1], offset: ?>, #hivm.address_space<ub>> into vector<256xi8>
// CHECK-NEXT: %[[DST:.*]] = ave.hir.vector_broadcast %[[SRC]], %{{.*}}, true : vector<256xi8>, vector<256xi1> -> vector<256xi8>
// CHECK: ave.hir.masked_store <NORM_B8> %{{.*}}, %{{.*}}, %[[DST]] : memref<256xi8, strided<[1], offset: ?>, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi8>
// CHECK-NOT: tla.full

// The 64-bit types take the linked bitcode helper; an omitted mask is packed
// into the b64 predicate first.
// CHECK-LABEL: func.func private @vector_region_3
// CHECK: %[[SRC:.*]] = vector.bitcast %{{.*}} : vector<64xi32> to vector<32xi64>
// CHECK: %[[PRED:.*]] = "hivm_regbaseintrins.intr.hivm.punpack"(%{{.*}}, %{{.*}}) : (vector<256xi1>, i32) -> vector<256xi1>
// CHECK: %[[DST:.*]] = call @dup_vec_int64_t(%[[SRC]], %[[PRED]]) : (vector<32xi64>, vector<256xi1>) -> vector<32xi64>
// CHECK-NEXT: vector.bitcast %[[DST]] : vector<32xi64> to vector<64xi32>
// CHECK-NOT: ave.hir.vector_broadcast
// CHECK-NOT: tla.full

// CHECK-LABEL: func.func private @vector_region_4
// CHECK: %[[SRC:.*]] = vector.bitcast %{{.*}} : vector<64xi32> to vector<32xi64>
// CHECK: %[[PRED:.*]] = "hivm_regbaseintrins.intr.hivm.punpack"(%{{.*}}, %{{.*}}) : (vector<256xi1>, i32) -> vector<256xi1>
// CHECK: %[[DST:.*]] = call @dup_vec_uint64_t(%[[SRC]], %[[PRED]]) : (vector<32xi64>, vector<256xi1>) -> vector<32xi64>
// CHECK-NEXT: vector.bitcast %[[DST]] : vector<32xi64> to vector<64xi32>
// CHECK-NOT: ave.hir.vector_broadcast
// CHECK-NOT: tla.full
