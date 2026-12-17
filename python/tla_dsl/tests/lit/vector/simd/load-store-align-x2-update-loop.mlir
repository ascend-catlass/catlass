// RUN: %tla_compile %s -o - | %filecheck %s

!ptr = !tla.ptr<i64, ub, 32>
!tile = !tla.tensor<!tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, RowMajor>, !tla.coord<0>, !ptr>

module {
  func.func @aligned_update_loop(%trips: index, %stride: i32) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    %input = tla.alloc_ptr {size_bytes = 1536} -> !ptr
    %output = tla.alloc_ptr {size_bytes = 1536} -> !ptr
    %src = tla.tensor_desc %input shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : !ptr -> !tile
    %dst = tla.tensor_desc %output shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : !ptr -> !tile
    "tla.vec.func"() ({
      %mask = "tla.create_mask"() {dtype = i64, pattern = "ALL"} : () -> !tla.mask<64>
      %windows:2 = scf.for %i = %c0 to %trips step %c1 iter_args(%in = %src, %out = %dst) -> (!tile, !tile) {
        %value, %sp = tla.load_update %in post_update_stride %stride : !tile post_update_stride i32 -> !tla.vector_x2<i64>, !ptr
        %dp = tla.store_update %out, %value post_update_stride %c64 mask %mask : !tile, !tla.vector_x2<i64> post_update_stride index mask !tla.mask<64> -> !ptr
        %next_in = tla.make_tensor_like %sp like %src layoutTag(<RowMajor>) : !ptr, !tile -> !tile
        %next_out = tla.make_tensor_like %dp like %dst layoutTag(<RowMajor>) : !ptr, !tile -> !tile
        scf.yield %next_in, %next_out : !tile, !tile
      }
    }) {mode = "simd"} : () -> ()
    return
  }
}

// CHECK-LABEL: func.func private @vector_region_
// CHECK: cf.cond_br
// CHECK: call @vload_NORM_int64_t_rank1
// CHECK: %[[STRIDE:[0-9]+]] = llvm.sext {{.*}} : i32 to i64
// CHECK-NEXT: %[[SRC:[0-9]+]] = llvm.getelementptr {{.*}}[%[[STRIDE]]]
// CHECK-NEXT: %[[NEXT_SRC:[0-9]+]] = llvm.ptrtoint %[[SRC]]
// CHECK: %[[DST:[0-9]+]] = call @_mlir_ciface_store_align_update_x2
// CHECK-NEXT: %[[NEXT_DST:[0-9]+]] = llvm.ptrtoint %[[DST]]
// CHECK: cf.br {{.*}}%[[NEXT_SRC]],{{.*}}%[[NEXT_DST]],
