// RUN: %tla_compile %s -o - --mlir-print-ir-after=tla-vector-region-simd 2>&1 | %filecheck %s --implicit-check-not=tla.round --implicit-check-not=tla.cast

// The SIMD round form reuses the same-type float cast with CAST_ROUND
// (round_mode = 0) for f32, f16 and bf16. Each case lowers to the AVE vtrc
// instruction with the <round> spelling; there is no dedicated tla.round op.

!s_f32 = !tla.tensor<!tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, ub, 4>>
!d_f32 = !tla.tensor<!tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, ub, 4>>
!s_f16 = !tla.tensor<!tla.layout<!tla.shape<128>, !tla.stride<1>, !tla.shape<128>, RowMajor>, !tla.coord<0>, !tla.ptr<f16, ub, 2>>
!d_f16 = !tla.tensor<!tla.layout<!tla.shape<128>, !tla.stride<1>, !tla.shape<128>, RowMajor>, !tla.coord<0>, !tla.ptr<f16, ub, 2>>
!s_bf16 = !tla.tensor<!tla.layout<!tla.shape<128>, !tla.stride<1>, !tla.shape<128>, RowMajor>, !tla.coord<0>, !tla.ptr<bf16, ub, 2>>
!d_bf16 = !tla.tensor<!tla.layout<!tla.shape<128>, !tla.stride<1>, !tla.shape<128>, RowMajor>, !tla.coord<0>, !tla.ptr<bf16, ub, 2>>

module {
// f32 -> f32, CAST_ROUND with an execution mask.
// CHECK-LABEL: func.func @round_f32_masked
// CHECK: %[[MASK:.*]] = ave.hir.pge <M4>
// CHECK: ave.hir.vtrc %{{.*}}, <round>, %[[MASK]] : vector<64xf32>, vector<256xi1>, vector<64xf32>
  func.func @round_f32_masked(
      %sm: memref<64xf32, #hivm.address_space<ub>>,
      %dm: memref<64xf32, #hivm.address_space<ub>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cs = arith.constant 64 : index
    %s = tla.tensor_desc %sm shape [%c1, %cs, %c1, %c1] stride [%cs, %c1, %c1, %c1] origin_shape [%c1, %cs] coord [%c0, %c0] : memref<64xf32, #hivm.address_space<ub>> -> !s_f32
    %d = tla.tensor_desc %dm shape [%c1, %cs, %c1, %c1] stride [%cs, %c1, %c1, %c1] origin_shape [%c1, %cs] coord [%c0, %c0] : memref<64xf32, #hivm.address_space<ub>> -> !d_f32
    "tla.vector"() ({
      "tla.vec.func"() ({
        %ss = "tla.make_shape"() : () -> !tla.shape<64>
        %co = "tla.make_coord"() : () -> !tla.coord<0>
        %st = "tla.tile_view"(%s, %ss, %co) : (!s_f32, !tla.shape<64>, !tla.coord<0>) -> !s_f32
        %dt = "tla.tile_view"(%d, %ss, %co) : (!d_f32, !tla.shape<64>, !tla.coord<0>) -> !d_f32
        %mask = "tla.create_mask"() {dtype = f32, pattern = "M4"} : () -> !tla.mask<64>
        %r = "tla.load"(%st) : (!s_f32) -> !tla.vector<64xf32>
        // trait = [reg_slot, sat_mode, round_mode] = [zero, unknown, cast_round]
        %o = "tla.cast"(%r, %mask) <{trait = array<i32: 0, 0, 0>}> : (!tla.vector<64xf32>, !tla.mask<64>) -> !tla.vector<64xf32>
        "tla.store"(%dt, %o) <{operandSegmentSizes = array<i32: 1, 1, 0, 0, 0>}> : (!d_f32, !tla.vector<64xf32>) -> ()
      }) {mode = "simd"} : () -> ()
    }) : () -> ()
    return
  }

// f16 -> f16, CAST_ROUND.
// CHECK-LABEL: func.func @round_f16
// CHECK: ave.hir.vtrc %{{.*}}, <round>, %{{.*}} : vector<128xf16>, vector<256xi1>, vector<128xf16>
  func.func @round_f16(
      %sm: memref<128xf16, #hivm.address_space<ub>>,
      %dm: memref<128xf16, #hivm.address_space<ub>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cs = arith.constant 128 : index
    %s = tla.tensor_desc %sm shape [%c1, %cs, %c1, %c1] stride [%cs, %c1, %c1, %c1] origin_shape [%c1, %cs] coord [%c0, %c0] : memref<128xf16, #hivm.address_space<ub>> -> !s_f16
    %d = tla.tensor_desc %dm shape [%c1, %cs, %c1, %c1] stride [%cs, %c1, %c1, %c1] origin_shape [%c1, %cs] coord [%c0, %c0] : memref<128xf16, #hivm.address_space<ub>> -> !d_f16
    "tla.vector"() ({
      "tla.vec.func"() ({
        %ss = "tla.make_shape"() : () -> !tla.shape<128>
        %co = "tla.make_coord"() : () -> !tla.coord<0>
        %st = "tla.tile_view"(%s, %ss, %co) : (!s_f16, !tla.shape<128>, !tla.coord<0>) -> !s_f16
        %dt = "tla.tile_view"(%d, %ss, %co) : (!d_f16, !tla.shape<128>, !tla.coord<0>) -> !d_f16
        %r = "tla.load"(%st) : (!s_f16) -> !tla.vector<128xf16>
        // trait = [reg_slot, sat_mode, round_mode] = [zero, unknown, cast_round]
        %o = "tla.cast"(%r) <{trait = array<i32: 0, 0, 0>}> : (!tla.vector<128xf16>) -> !tla.vector<128xf16>
        "tla.store"(%dt, %o) <{operandSegmentSizes = array<i32: 1, 1, 0, 0, 0>}> : (!d_f16, !tla.vector<128xf16>) -> ()
      }) {mode = "simd"} : () -> ()
    }) : () -> ()
    return
  }

// bf16 -> bf16, CAST_ROUND.
// CHECK-LABEL: func.func @round_bf16
// CHECK: ave.hir.vtrc %{{.*}}, <round>, %{{.*}} : vector<128xbf16>, vector<256xi1>, vector<128xbf16>
  func.func @round_bf16(
      %sm: memref<128xbf16, #hivm.address_space<ub>>,
      %dm: memref<128xbf16, #hivm.address_space<ub>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cs = arith.constant 128 : index
    %s = tla.tensor_desc %sm shape [%c1, %cs, %c1, %c1] stride [%cs, %c1, %c1, %c1] origin_shape [%c1, %cs] coord [%c0, %c0] : memref<128xbf16, #hivm.address_space<ub>> -> !s_bf16
    %d = tla.tensor_desc %dm shape [%c1, %cs, %c1, %c1] stride [%cs, %c1, %c1, %c1] origin_shape [%c1, %cs] coord [%c0, %c0] : memref<128xbf16, #hivm.address_space<ub>> -> !d_bf16
    "tla.vector"() ({
      "tla.vec.func"() ({
        %ss = "tla.make_shape"() : () -> !tla.shape<128>
        %co = "tla.make_coord"() : () -> !tla.coord<0>
        %st = "tla.tile_view"(%s, %ss, %co) : (!s_bf16, !tla.shape<128>, !tla.coord<0>) -> !s_bf16
        %dt = "tla.tile_view"(%d, %ss, %co) : (!d_bf16, !tla.shape<128>, !tla.coord<0>) -> !d_bf16
        %r = "tla.load"(%st) : (!s_bf16) -> !tla.vector<128xbf16>
        // trait = [reg_slot, sat_mode, round_mode] = [zero, unknown, cast_round]
        %o = "tla.cast"(%r) <{trait = array<i32: 0, 0, 0>}> : (!tla.vector<128xbf16>) -> !tla.vector<128xbf16>
        "tla.store"(%dt, %o) <{operandSegmentSizes = array<i32: 1, 1, 0, 0, 0>}> : (!d_bf16, !tla.vector<128xbf16>) -> ()
      }) {mode = "simd"} : () -> ()
    }) : () -> ()
    return
  }
}
