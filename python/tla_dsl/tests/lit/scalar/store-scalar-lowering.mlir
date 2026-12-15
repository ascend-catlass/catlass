// RUN: %tla_compile %s -o - --mlir-print-ir-after=tla-lower-scalar-access 2>&1 | %filecheck %s

// CHECK-LABEL: func.func @scalar_store_lowering
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast
// CHECK: memref.store %{{.*}}, %[[VIEW]][%arg1]
// CHECK-NOT: tla.scalar_store

// The scalar view must include the tensor descriptor's non-zero tile offset.
// CHECK-LABEL: func.func @scalar_store_nonzero_tile_coord
// CHECK: %[[META_BASE:[^,]+]], %[[META_OFFSET:[^,]+]], %[[META_SIZES:[^,]+]], %[[META_STRIDES:[^ ]+]] = memref.extract_strided_metadata %arg0
// CHECK: %[[OFFSET_C16:.*]] = arith.constant 16 : index
// CHECK: %[[STORAGE_OFFSET:.*]] = arith.addi %[[META_OFFSET]], %[[OFFSET_C16]] : index
// CHECK: %[[OFFSET_VIEW:.*]] = memref.reinterpret_cast %[[META_BASE]] to offset: [%[[STORAGE_OFFSET]]]
// CHECK: memref.store %{{.*}}, %[[OFFSET_VIEW]][%arg1]
// CHECK-NOT: tla.scalar_store

// CHECK-LABEL: func.func @scalar_load_nonzero_tile_coord
// CHECK: %[[LOAD_BASE:[^,]+]], %[[LOAD_META_OFFSET:[^,]+]], %[[LOAD_META_SIZES:[^,]+]], %[[LOAD_META_STRIDES:[^ ]+]] = memref.extract_strided_metadata %arg0
// CHECK: %[[LOAD_OFFSET_C16:.*]] = arith.constant 16 : index
// CHECK: %[[LOAD_OFFSET:.*]] = arith.addi %[[LOAD_META_OFFSET]], %[[LOAD_OFFSET_C16]] : index
// CHECK: %[[LOAD_VIEW:.*]] = memref.reinterpret_cast %[[LOAD_BASE]] to offset: [%[[LOAD_OFFSET]]]
// CHECK: memref.load %[[LOAD_VIEW]][%arg2]
// CHECK-NOT: tla.scalar_load

// CHECK-LABEL: func.func @scalar_rank2_load_store
// CHECK: %[[RANK2_LOAD_VIEW:.*]] = memref.reinterpret_cast
// CHECK: %[[RANK2_VALUE:.*]] = memref.load %[[RANK2_LOAD_VIEW]][%{{.*}}, %{{.*}}]
// CHECK: %[[RANK2_STORE_VIEW:.*]] = memref.reinterpret_cast
// CHECK: memref.store %[[RANK2_VALUE]], %[[RANK2_STORE_VIEW]][%{{.*}}, %{{.*}}]
// CHECK-NOT: tla.scalar_load
// CHECK-NOT: tla.scalar_store

// CHECK-LABEL: func.func @scalar_store_aligned_gm
// CHECK: %[[GM_VIEW:.*]] = memref.reinterpret_cast
// CHECK: %[[GM_SUM:.*]] = arith.addi %arg5, %arg6 overflow<nsw> : i32
// CHECK: %[[GM_INDEX:.*]] = arith.index_cast %[[GM_SUM]] : i32 to index
// CHECK: memref.assume_alignment %[[GM_VIEW]], 8
// CHECK-NEXT: memref.store %arg4, %[[GM_VIEW]][%[[GM_INDEX]], %arg2]
// CHECK-NOT: scf.if

// CHECK-LABEL: func.func @scalar_store_weakly_aligned_gm
// CHECK: %[[WEAK_VIEW:.*]] = memref.reinterpret_cast
// CHECK-NOT: memref.assume_alignment
// CHECK: memref.store %{{.*}}, %[[WEAK_VIEW]]

// CHECK-LABEL: func.func @scalar_store_in_simd_helper
// CHECK: %[[SIMD_VIEW:.*]] = memref.reinterpret_cast
// CHECK: memref.assume_alignment %[[SIMD_VIEW]], 8
// CHECK-NEXT: memref.store %{{.*}}, %[[SIMD_VIEW]]

// CHECK-LABEL: func.func @scalar_store_shared_i32_index
// CHECK: %[[SHARED_SUM:.*]] = arith.addi %arg1, %arg2 : i32
// CHECK: %[[STORE_VIEW:.*]] = memref.reinterpret_cast
// CHECK: %[[STORE_SUM:.*]] = arith.addi %arg1, %arg2 overflow<nsw> : i32
// CHECK: %[[STORE_INDEX:.*]] = arith.index_cast %[[STORE_SUM]] : i32 to index
// CHECK: memref.store %[[SHARED_SUM]], %[[STORE_VIEW]][%[[STORE_INDEX]]]

// The i32 pointer add advances by bytes before the i64 view is formed.
// CHECK-LABEL: func.func @scalar_store_recast_gm
// CHECK: %[[ODD_VIEW:.*]] = memref.reinterpret_cast
// CHECK-NOT: memref.assume_alignment
// CHECK: memref.store %arg3, %[[ODD_VIEW]][%arg2]
// CHECK: %[[EVEN_VIEW:.*]] = memref.reinterpret_cast
// CHECK: memref.assume_alignment %[[EVEN_VIEW]], 8
// CHECK-NEXT: memref.store %arg3, %[[EVEN_VIEW]][%arg2]

// A dynamic offset can preserve alignment when it has proven zero low bits.
// CHECK: %[[UNKNOWN_VIEW:.*]] = memref.reinterpret_cast
// CHECK-NOT: memref.assume_alignment
// CHECK: memref.store %arg3, %[[UNKNOWN_VIEW]][%arg2]
// CHECK: %[[DYNAMIC_EVEN_VIEW:.*]] = memref.reinterpret_cast
// CHECK: memref.assume_alignment %[[DYNAMIC_EVEN_VIEW]], 8
// CHECK-NEXT: memref.store %arg3, %[[DYNAMIC_EVEN_VIEW]][%arg2]

!vec64 = !tla.tensor<!tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, ub, 4>>
!tile8 = !tla.tensor<!tla.layout<!tla.shape<8>, !tla.stride<1>, !tla.shape<64>, RowMajor>, !tla.coord<16>, !tla.ptr<f32, ub, 4>>
!matrix = !tla.tensor<!tla.layout<!tla.shape<2,4>, !tla.stride<4,1>, !tla.shape<2,4>, RowMajor>, !tla.coord<0,0>, !tla.ptr<f32, ub, 4>>
!gm_aligned = !tla.tensor<!tla.layout<!tla.shape<32, 2>, !tla.stride<?, 2>, !tla.shape<32, 4>, RowMajor>, !tla.coord<?, 1>, !tla.ptr<i64, gm, 32>>
!gm_weak = !tla.tensor<!tla.layout<!tla.shape<8>, !tla.stride<1>, !tla.shape<8>, RowMajor>, !tla.coord<0>, !tla.ptr<i64, gm, 4>>
!gm_i64 = !tla.tensor<!tla.layout<!tla.shape<8>, !tla.stride<1>, !tla.shape<8>, RowMajor>, !tla.coord<0>, !tla.ptr<i64, gm, 8>>
!gm_i32 = !tla.tensor<!tla.layout<!tla.shape<8>, !tla.stride<1>, !tla.shape<8>, RowMajor>, !tla.coord<0>, !tla.ptr<i32, gm, 4>>
!words_ptr = !tla.ptr<i32, gm, 32>
!words = !tla.tensor<!tla.layout<!tla.shape<32>, !tla.stride<1>, !tla.shape<32>, RowMajor>, !tla.coord<0>, !words_ptr>
!payload_ptr = !tla.ptr<i64, gm, 32>
!payload_layout = !tla.layout<!tla.shape<8>, !tla.stride<1>, !tla.shape<8>, RowMajor>
!payload = !tla.tensor<!payload_layout, !tla.coord<0>, !payload_ptr>

module {
  func.func @scalar_store_lowering(
      %dst_memref: memref<64xf32, #hivm.address_space<ub>>,
      %index: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    %dst = tla.tensor_desc %dst_memref shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0]
      : memref<64xf32, #hivm.address_space<ub>> -> !vec64
    %value = arith.constant 4.500000e+00 : f32
    "tla.vector"() ({
      tla.scalar_store %dst[%index], %value : !vec64, f32
    }) : () -> ()
    return
  }

  func.func @scalar_store_nonzero_tile_coord(
      %dst_memref: memref<64xf32, #hivm.address_space<ub>>,
      %index: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c64 = arith.constant 64 : index
    %tile = tla.tensor_desc %dst_memref shape [%c1, %c8, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c16]
      : memref<64xf32, #hivm.address_space<ub>> -> !tile8
    %value = arith.constant 4.500000e+00 : f32
    "tla.vector"() ({
      tla.scalar_store %tile[%index], %value : !tile8, f32
    }) : () -> ()
    return
  }

  func.func @scalar_load_nonzero_tile_coord(
      %src_memref: memref<64xf32, #hivm.address_space<ub>>,
      %out_memref: memref<1xf32, #hivm.address_space<ub>>,
      %index: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c64 = arith.constant 64 : index
    %tile = tla.tensor_desc %src_memref shape [%c1, %c8, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c16]
      : memref<64xf32, #hivm.address_space<ub>> -> !tile8
    "tla.vector"() ({
      %value = tla.scalar_load %tile[%index] : !tile8 -> f32
      memref.store %value, %out_memref[%c0]
        : memref<1xf32, #hivm.address_space<ub>>
    }) : () -> ()
    return
  }

  func.func @scalar_rank2_load_store(
      %tensor_memref: memref<2x4xf32, #hivm.address_space<ub>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %tensor = tla.tensor_desc %tensor_memref shape [%c2, %c4, %c1, %c1] stride [%c4, %c1, %c1, %c1] origin_shape [%c2, %c4] coord [%c0, %c0]
      : memref<2x4xf32, #hivm.address_space<ub>> -> !matrix
    "tla.vector"() ({
      %value = tla.scalar_load %tensor[%c1, %c2] : !matrix -> f32
      tla.scalar_store %tensor[%c1, %c2], %value : !matrix, f32
    }) : () -> ()
    return
  }

  func.func @scalar_store_aligned_gm(%out: memref<128xi64, #hivm.address_space<gm>>,
                                    %row: index, %col: index, %stride: index, %value: i64,
                                    %base: i32, %i: i32) {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %c32 = arith.constant 32 : index
    %tensor = tla.tensor_desc %out shape [%c32, %c2, %c1, %c1] stride [%stride, %c2, %c1, %c1]
      origin_shape [%c32, %c4] coord [%row, %c1] : memref<128xi64, #hivm.address_space<gm>> -> !gm_aligned
    "tla.vector"() ({
      %sum = arith.addi %base, %i : i32
      %index = arith.index_cast %sum : i32 to index
      tla.scalar_store %tensor[%index, %col], %value : !gm_aligned, i64
    }) : () -> ()
    return
  }

  func.func @scalar_store_weakly_aligned_gm(%out: memref<8xi64, #hivm.address_space<gm>>,
                                            %index: index, %value: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %tensor = tla.tensor_desc %out shape [%c1, %c8, %c1, %c1] stride [%c8, %c1, %c1, %c1]
      origin_shape [%c1, %c8] coord [%c0, %c0] : memref<8xi64, #hivm.address_space<gm>> -> !gm_weak
    "tla.vector"() ({
      tla.scalar_store %tensor[%index], %value : !gm_weak, i64
    }) : () -> ()
    return
  }

  func.func @scalar_store_in_simd_helper(%out: memref<8xi64, #hivm.address_space<gm>>, %value: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %tensor = tla.tensor_desc %out shape [%c1, %c8, %c1, %c1] stride [%c8, %c1, %c1, %c1]
      origin_shape [%c1, %c8] coord [%c0, %c0] : memref<8xi64, #hivm.address_space<gm>> -> !gm_i64
    "tla.vector"() ({
      "tla.vec.func"() ({
        tla.scalar_store %tensor[%c0], %value : !gm_i64, i64
      }) {mode = "simd"} : () -> ()
    }) : () -> ()
    return
  }

  func.func @scalar_store_shared_i32_index(%out: memref<8xi32, #hivm.address_space<gm>>,
                                         %base: i32, %i: i32) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %tensor = tla.tensor_desc %out shape [%c1, %c8, %c1, %c1] stride [%c8, %c1, %c1, %c1]
      origin_shape [%c1, %c8] coord [%c0, %c0] : memref<8xi32, #hivm.address_space<gm>> -> !gm_i32
    "tla.vector"() ({
      %sum = arith.addi %base, %i : i32
      %index = arith.index_cast %sum : i32 to index
      tla.scalar_store %tensor[%index], %sum : !gm_i32, i32
    }) : () -> ()
    return
  }

  tla.func @scalar_store_recast_gm(%words: !words, %offset: i32, %index: index, %value: i64) {
    %base = tla.tensor_ptr %words : !words -> !words_ptr
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c2_i32 = arith.constant 2 : i32
    %even_offset = arith.muli %offset, %c2_i32 : i32
    %unknown_index = arith.index_cast %offset : i32 to index
    %even_index = arith.index_cast %even_offset : i32 to index
    %odd_base = tla.ptr_add %base, %c1 : !words_ptr, index -> !words_ptr
    %even_base = tla.ptr_add %base, %c2 : !words_ptr, index -> !words_ptr
    %unknown_base = tla.ptr_add %base, %unknown_index : !words_ptr, index -> !words_ptr
    %dynamic_even_base = tla.ptr_add %base, %even_index : !words_ptr, index -> !words_ptr
    %odd_ptr = tla.recast_ptr %odd_base : !words_ptr -> !payload_ptr
    %even_ptr = tla.recast_ptr %even_base : !words_ptr -> !payload_ptr
    %unknown_ptr = tla.recast_ptr %unknown_base : !words_ptr -> !payload_ptr
    %dynamic_even_ptr = tla.recast_ptr %dynamic_even_base : !words_ptr -> !payload_ptr
    %shape = tla.make_shape -> !tla.shape<8>
    %stride = tla.make_stride -> !tla.stride<1>
    %layout = tla.make_layout %shape, %stride : !tla.shape<8>, !tla.stride<1> -> !payload_layout
    %coord = tla.make_coord -> !tla.coord<0>
    %odd = tla.make_tensor %odd_ptr, %layout, %coord : !payload_ptr, !payload_layout, !tla.coord<0> -> !payload
    %even = tla.make_tensor %even_ptr, %layout, %coord : !payload_ptr, !payload_layout, !tla.coord<0> -> !payload
    %unknown = tla.make_tensor %unknown_ptr, %layout, %coord : !payload_ptr, !payload_layout, !tla.coord<0> -> !payload
    %dynamic_even = tla.make_tensor %dynamic_even_ptr, %layout, %coord : !payload_ptr, !payload_layout, !tla.coord<0> -> !payload
    "tla.vector"() ({
      tla.scalar_store %odd[%index], %value : !payload, i64
      tla.scalar_store %even[%index], %value : !payload, i64
      tla.scalar_store %unknown[%index], %value : !payload, i64
      tla.scalar_store %dynamic_even[%index], %value : !payload, i64
    }) : () -> ()
    tla.return
  }
}
