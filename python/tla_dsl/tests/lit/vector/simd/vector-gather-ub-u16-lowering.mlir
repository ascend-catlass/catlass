// RUN: %tla_compile %s --mlir-print-ir-after=tla-vector-region-simd -o %t 2>&1 | %filecheck %s

!layout = !tla.layout<!tla.shape<128>, !tla.stride<1>, !tla.shape<128>, RowMajor>
!byte_tile = !tla.tensor<!layout, !tla.coord<0>, !tla.ptr<ui8, ub, 32>>
!halfword_tile = !tla.tensor<!layout, !tla.coord<0>, !tla.ptr<ui16, ub, 32>>

module {
  tla.func @gather_u16_offsets() {
    %bytes = tla.alloc_ptr{size_bytes = 128} -> !tla.ptr<ui8, ub, 32>
    %halfwords = tla.alloc_ptr{size_bytes = 256} -> !tla.ptr<ui16, ub, 32>
    "tla.vector"() ({
      %shape = tla.make_shape -> !tla.shape<128>
      %stride = tla.make_stride -> !tla.stride<1>
      %layout = tla.make_layout %shape, %stride : !tla.shape<128>, !tla.stride<1> -> !layout
      %coord = tla.make_coord -> !tla.coord<0>
      %src8 = tla.make_tensor %bytes, %layout, %coord : !tla.ptr<ui8, ub, 32>, !layout, !tla.coord<0> -> !byte_tile
      %src16 = tla.make_tensor %halfwords, %layout, %coord : !tla.ptr<ui16, ub, 32>, !layout, !tla.coord<0> -> !halfword_tile
      "tla.vec.func"() ({
        %zero = arith.constant 0 : i16
        %lanes = tla.arange %zero {order = "increase"} : i16 -> !tla.vector<128xi16>
        %offsets = tla.bitcast %lanes : !tla.vector<128xi16> -> !tla.vector<128xui16>
        %mask = tla.create_mask {dtype = ui16, pattern = "ALL"} : !tla.mask<128>
        %a = tla.gather %src8, %offsets mask %mask : !byte_tile, !tla.vector<128xui16> mask !tla.mask<128> -> !tla.vector<128xui16>
        %b = tla.gather %src16, %offsets : !halfword_tile, !tla.vector<128xui16> -> !tla.vector<128xui16>
        tla.store %src16, %a mask %mask : <!layout, !tla.coord<0>, !tla.ptr<ui16, ub, 32>>, !tla.vector<128xui16> mask !tla.mask<128>
        tla.store %src16, %b mask %mask : <!layout, !tla.coord<0>, !tla.ptr<ui16, ub, 32>>, !tla.vector<128xui16> mask !tla.mask<128>
      }) {mode = "simd"} : () -> ()
    }) : () -> ()
    tla.return
  }
}

// CHECK: ave.hir.vgather {{.*}} : memref<{{.*}}ui8, {{.*}}vector<128xi16>, vector<256xi1> into vector<128xi16>
// CHECK: ave.hir.vgather {{.*}} : memref<{{.*}}ui16, {{.*}}vector<128xi16>, vector<256xi1> into vector<128xi16>
