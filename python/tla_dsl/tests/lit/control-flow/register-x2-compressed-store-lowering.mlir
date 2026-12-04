// RUN: split-file %s %t
// RUN: cat %t/setup %t/carry %t/compress %t/carry-finish %t/finish > %t/combined.mlir
// RUN: cat %t/setup %t/carry %t/carry-finish %t/finish > %t/ordinary.mlir
// RUN: cat %t/setup %t/invariant %t/compress %t/invariant-finish %t/finish > %t/invariant.mlir
// RUN: %tla_compile %t/combined.mlir -o - | %filecheck %s --implicit-check-not="vector<64xi64>"
// RUN: %tla_compile %t/ordinary.mlir -o %t/ordinary.out
// RUN: %tla_compile %t/invariant.mlir -o %t/invariant.out

// CHECK-LABEL: func.func private @vector_region_
// CHECK: cf.cond_br
// CHECK: cf.br ^[[LOOP:bb[0-9]+]]({{.*}} : index, vector<64xi32>, vector<64xi32>, vector<32xi8>)
// CHECK: ^[[LOOP]](
// CHECK: call @_mlir_ciface_vadd_int64_t
// CHECK: [[STATE:%[0-9]+]] = call @squeeze_store_int16_t
// CHECK: cf.cond_br {{.*}}, ^[[LOOP]]({{.*}}, [[STATE]] : index, vector<64xi32>, vector<64xi32>, vector<32xi8>)
// CHECK: cf.br ^[[EXIT:bb[0-9]+]]({{.*}}, [[STATE]] : vector<64xi32>, vector<64xi32>, vector<32xi8>)
// CHECK: cf.br ^[[EXIT]]({{.*}} : vector<64xi32>, vector<64xi32>, vector<32xi8>)
// CHECK: call @squeeze_store_post_uint8_t
// CHECK: call @masked_store_NORM_B64_int64_t_rank1

//--- setup
!wide_tile = !tla.tensor<!tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, RowMajor>, !tla.coord<0>, !tla.ptr<i64, ub, 8>>
!pack_tile = !tla.tensor<!tla.layout<!tla.shape<128>, !tla.stride<1>, !tla.shape<128>, RowMajor>, !tla.coord<0>, !tla.ptr<i16, ub, 2>>
!pair = !tla.vector_x2<i64>
!vec = !tla.vector<128xi16>

module {
  func.func @double_vl_and_compression(
      %wide: memref<64xi64, #hivm.address_space<ub>>,
      %dst: memref<128xi16, #hivm.address_space<ub>>, %rounds: index) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    %c128 = arith.constant 128 : index
    %wide_tile = tla.tensor_desc %wide shape [%one, %c64, %one, %one] stride [%c64, %one, %one, %one] origin_shape [%one, %c64] coord [%zero, %zero] : memref<64xi64, #hivm.address_space<ub>> -> !wide_tile
    %dst_tile = tla.tensor_desc %dst shape [%one, %c128, %one, %one] stride [%c128, %one, %one, %one] origin_shape [%one, %c128] coord [%zero, %zero] : memref<128xi16, #hivm.address_space<ub>> -> !pack_tile
    "tla.vec.func"() ({
      %initial = tla.load_x2 %wide_tile : !wide_tile -> !pair
      %all = "tla.create_mask"() {pattern = "ALL", dtype = i64} : () -> !tla.mask<64>

//--- carry
      %result = scf.for %i = %zero to %rounds step %one iter_args(%carried = %initial) -> (!pair) {
        %sum = tla.add_x2 %carried, %carried mask %all : !pair, !pair mask !tla.mask<64> -> !pair

//--- invariant
      scf.for %i = %zero to %rounds step %one {

//--- compress
        %value = arith.constant 11 : i16
        %data = tla.full %value : i16 -> !vec
        %keep = "tla.create_mask"() {pattern = "VL8", dtype = i16} : () -> !tla.mask<128>
        %packed = tla.squeeze %data, %keep {store_reg = true} : !vec, !tla.mask<128> -> !vec
        %next, %state = tla.store_unalign_update %dst_tile, %packed post_update_stride %zero {compressed = true} : !pack_tile, !vec post_update_stride index -> !tla.ptr<i16, ub, 2>, !tla.ureg

//--- carry-finish
        scf.yield %sum : !pair
      }
      tla.store_x2 %wide_tile, %result mask %all : !wide_tile, !pair mask !tla.mask<64>

//--- invariant-finish
      }
      tla.store_x2 %wide_tile, %initial mask %all : !wide_tile, !pair mask !tla.mask<64>

//--- finish
    }) {mode = "simd"} : () -> ()
    return
  }
}
