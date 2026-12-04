// RUN: %tla_compile %s --mlir-print-ir-after=tla-unalign-ureg -o %t 2>&1 | %filecheck %s

!ptr = !tla.ptr<i64, ub, 256>
!l32 = !tla.layout<!tla.shape<32>, !tla.stride<1>, !tla.shape<32>, RowMajor>
!l64 = !tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, RowMajor>
!one = !tla.tensor<!l32, !tla.coord<0>, !ptr>
!two = !tla.tensor<!l64, !tla.coord<0>, !ptr>
!v1 = !tla.vector<32xi64>
!v2 = !tla.vector_x2<i64>
!mask = !tla.mask<64>

module {
  tla.func @x2_ureg_conflicts() {
    %one = arith.constant 1 : index
    %step = arith.constant 32 : i32
    %base = tla.alloc_ptr{size_bytes = 1024} -> !ptr
    %scratch = tla.alloc_ptr{size_bytes = 512} -> !ptr
    %offset = tla.ptr_add %base, %one : !ptr, index -> !ptr
    %shape32 = tla.make_shape -> !tla.shape<32>
    %shape64 = tla.make_shape -> !tla.shape<64>
    %stride = tla.make_stride -> !tla.stride<1>
    %coord = tla.make_coord -> !tla.coord<0>
    %layout32 = tla.make_layout %shape32, %stride origin %shape32 : !tla.shape<32>, !tla.stride<1> origin !tla.shape<32> -> !l32
    %layout64 = tla.make_layout %shape64, %stride origin %shape64 : !tla.shape<64>, !tla.stride<1> origin !tla.shape<64> -> !l64
    %window = tla.make_tensor %offset, %layout32, %coord : !ptr, !l32, !tla.coord<0> -> !one
    %aligned = tla.make_tensor %base, %layout64, %coord : !ptr, !l64, !tla.coord<0> -> !two
    %sink = tla.make_tensor %scratch, %layout64, %coord : !ptr, !l64, !tla.coord<0> -> !two
    %sink32 = tla.make_tensor %scratch, %layout32, %coord : !ptr, !l32, !tla.coord<0> -> !one
    "tla.vector"() ({
      "tla.vec.func"() ({
        %value = tla.load %sink32 : !one -> !v1
        %mask = "tla.create_mask"() {pattern = "ALL", dtype = i64} : () -> !mask
        %next, %ureg = tla.store_unalign_update %window, %value post_update_stride %step : !one, !v1 post_update_stride i32 -> !ptr, !tla.ureg
        %continuation = tla.make_tensor %next, %layout32, %coord : !ptr, !l32, !tla.coord<0> -> !one
        tla.local_mem_bar 1
        %read = tla.load_x2 %aligned : !two -> !v2
        tla.store_x2 %sink, %read mask %mask : !two, !v2 mask !mask
        %end, %tail = tla.store_unalign_update %continuation, %value post_update_stride %step : !one, !v1 post_update_stride i32 -> !ptr, !tla.ureg
        %final = tla.make_tensor %end, %layout32, %coord : !ptr, !l32, !tla.coord<0> -> !one
      }) {mode = "simd"} : () -> ()

      "tla.vec.func"() ({
        %mask = "tla.create_mask"() {pattern = "ALL", dtype = i64} : () -> !mask
        %replacement = tla.load_x2 %sink : !two -> !v2
        %first, %next, %head = tla.load_unalign_update %window post_update_stride %step : !one post_update_stride i32 -> !v1, !ptr, !tla.ureg
        %continuation = tla.make_tensor %next, %layout32, %coord : !ptr, !l32, !tla.coord<0> -> !one
        tla.store %sink32, %first : !one, !v1
        tla.store_x2 %aligned, %replacement mask %mask : !two, !v2 mask !mask
        tla.local_mem_bar 1
        %second, %end, %ureg = tla.load_unalign_update %continuation post_update_stride %step : !one post_update_stride i32 -> !v1, !ptr, !tla.ureg
        %final = tla.make_tensor %end, %layout32, %coord : !ptr, !l32, !tla.coord<0> -> !one
        tla.store %sink32, %second : !one, !v1
      }) {mode = "simd"} : () -> ()
    }) : () -> ()
    tla.return
  }
}

// CHECK: IR Dump After {{.*}}TlaUnalignUreg
// CHECK: tla.store_unalign_update
// CHECK: tla.store_unalign_post
// CHECK: tla.local_mem_bar
// CHECK: tla.load_x2
// CHECK: tla.store_unalign_update
// CHECK: tla.store_unalign_post

// CHECK: tla.load_unalign_pre
// CHECK: tla.load_unalign_update
// CHECK: tla.store_x2
// CHECK: tla.local_mem_bar
// CHECK: tla.load_unalign_pre
// CHECK: tla.load_unalign_update
