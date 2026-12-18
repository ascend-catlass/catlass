// RUN: %tla_compile %s --mlir-print-ir-after=tla-vector-region-simd -o %t 2>&1 | %filecheck %s

!layout = !tla.layout<!tla.shape<128>, !tla.stride<1>, !tla.shape<128>, RowMajor>
!tile = !tla.tensor<!layout, !tla.coord<0>, !tla.ptr<f16, ub, 32>>

module {
  tla.func @gather_blocks() {
    %ptr = tla.alloc_ptr{size_bytes = 256} -> !tla.ptr<f16, ub, 32>
    %out = tla.alloc_ptr{size_bytes = 256} -> !tla.ptr<f16, ub, 32>
    "tla.vector"() ({
      %shape = tla.make_shape -> !tla.shape<128>
      %stride = tla.make_stride -> !tla.stride<1>
      %layout = tla.make_layout %shape, %stride : !tla.shape<128>, !tla.stride<1> -> !layout
      %coord = tla.make_coord -> !tla.coord<0>
      %src = tla.make_tensor %ptr, %layout, %coord : !tla.ptr<f16, ub, 32>, !layout, !tla.coord<0> -> !tile
      %dst = tla.make_tensor %out, %layout, %coord : !tla.ptr<f16, ub, 32>, !layout, !tla.coord<0> -> !tile
      "tla.vec.func"() ({
        %zero = arith.constant 0 : i32
        %values = tla.full %zero : i32 -> !tla.vector<64xi32>
        %offsets = tla.bitcast %values : !tla.vector<64xi32> -> !tla.vector<64xui32>
        %mask = tla.create_mask {dtype = ui32, pattern = "VL4"} : !tla.mask<64>
        %first = tla.gather %src, %offsets mask %mask {block} : !tile, !tla.vector<64xui32> mask !tla.mask<64> -> !tla.vector<128xf16>
        tla.store %dst, %first : <!layout, !tla.coord<0>, !tla.ptr<f16, ub, 32>>, !tla.vector<128xf16>
        %all = tla.gather %dst, %offsets {block} : !tile, !tla.vector<64xui32> -> !tla.vector<128xf16>
        tla.store %src, %all : <!layout, !tla.coord<0>, !tla.ptr<f16, ub, 32>>, !tla.vector<128xf16>
      }) {mode = "simd"} : () -> ()
    }) : () -> ()
    tla.return
  }
}

// CHECK-COUNT-2: call @gather_block_half({{.*}}) : (memref<{{.*}}xf16, {{.*}}>, vector<64xi32>, vector<256xi1>) -> vector<128xf16>
