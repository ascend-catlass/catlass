// RUN: %tla_compile %s --mlir-print-ir-after=tla-vector-region-simd -o %t 2>&1 | %filecheck %s

!gm = !tla.tensor<!tla.layout<!tla.shape<8192>, !tla.stride<1>, !tla.shape<8192>, RowMajor>, !tla.coord<0>, !tla.ptr<i16, gm, 1>>
!ptr = !tla.ptr<i16, ub, 32>
!root = !tla.tensor<!tla.layout<!tla.shape<8192>, !tla.stride<1>, !tla.shape<8192>, RowMajor>, !tla.coord<0>, !ptr>
!tile = !tla.tensor<!tla.layout<!tla.shape<256>, !tla.stride<1>, !tla.shape<256>, RowMajor>, !tla.coord<?>, !ptr>

module {
  "tla.func"() <{function_type = (!gm, i32, i64, i64) -> (), sym_name = "store_intlv_byte_offset"}> ({
  ^bb0(%buffer: !gm, %rows: i32, %pitch: i64, %start: i64):
    %ub = "tla.alloc_ptr"() <{size_bytes = 16384 : i64}> : () -> !ptr
    %base = "tla.make_tensor_like"(%ub, %buffer) <{layoutTag = #tla.layout_tag<RowMajor>}> : (!ptr, !gm) -> !root
    "tla.vector"() ({
      "tla.vec.func"() ({
        %c3 = arith.constant 3 : i16
        %c7 = arith.constant 7 : i16
        %even = tla.full %c3 : i16 -> !tla.vector<128xi16>
        %odd = tla.full %c7 : i16 -> !tla.vector<128xi16>
        %shape = "tla.make_shape"() : () -> !tla.shape<256>
        %c0 = arith.constant 0 : i32
        %c1 = arith.constant 1 : i32
        scf.for %i = %c0 to %rows step %c1 : i32 {
          %row = arith.extsi %i : i32 to i64
          %scaled = arith.muli %row, %pitch : i64
          %offset = arith.addi %scaled, %start : i64
          %index = arith.index_cast %offset : i64 to index
          %coord = "tla.make_coord"(%index) : (index) -> !tla.coord<?>
          %dst = "tla.tile_view"(%base, %shape, %coord) : (!root, !tla.shape<256>, !tla.coord<?>) -> !tile
          tla.store %dst, %even, %odd {store_dist = #tla.store_dist<intlv_b16>} : !tile, !tla.vector<128xi16>, !tla.vector<128xi16>
        }
      }) {mode = "simd"} : () -> ()
    }) : () -> ()
    tla.return
  }) : () -> ()
}

// CHECK-LABEL: func.func private @vector_region_
// CHECK: scf.for {{.*}} : i32 {
// CHECK-NOT: llvm.getelementptr
// CHECK: %[[BASE:.*]] = llvm.inttoptr {{.*}} to !llvm.ptr<6>
// CHECK: %[[OFFSET:.*]] = arith.index_cast %offset : index to i32
// CHECK: %[[WIDTH:.*]] = arith.constant 2 : i32
// CHECK: %[[BYTES:.*]] = arith.muli %[[OFFSET]], %[[WIDTH]] : i32
// CHECK-NOT: llvm.getelementptr
// CHECK: "hivm_regbaseintrins.intr.hivm.vstsx2.v128b16"({{[^,]+}}, {{[^,]+}}, %[[BASE]], %[[BYTES]],
