// RUN: %tla_compile %s -o - | %filecheck %s --implicit-check-not=_mlir_ciface_tla_data_sync_barrier \
// RUN:   --implicit-check-not='llvm.inline_asm has_side_effects "", "~{memory}"'

!narrow_ptr = !tla.ptr<bf16, ssbuf, 32>
!wide_ptr = !tla.ptr<i64, ssbuf, 32>
!layout = !tla.layout<!tla.shape<2>, !tla.stride<1>, !tla.shape<2>, VectorLayout>
!narrow_slot = !tla.tensor<!layout, !tla.coord<0>, !narrow_ptr>
!wide_slot = !tla.tensor<!layout, !tla.coord<0>, !wide_ptr>

module {
  tla.func @handoff(%slot: i32) attributes {tla.core_ratio = array<i64: 1, 2>} {
    %np = tla.alloc_ptr {size_bytes = 64} -> !narrow_ptr
    %wp = tla.alloc_ptr {size_bytes = 64} -> !wide_ptr
    %shape = tla.make_shape -> !tla.shape<2>
    %stride = tla.make_stride -> !tla.stride<1>
    %layout = tla.make_layout %shape, %stride : !tla.shape<2>, !tla.stride<1> -> !layout
    %coord = tla.make_coord -> !tla.coord<0>
    %narrow = tla.make_tensor %np, %layout, %coord : !narrow_ptr, !layout, !tla.coord<0> -> !narrow_slot
    %wide = tla.make_tensor %wp, %layout, %coord : !wide_ptr, !layout, !tla.coord<0> -> !wide_slot
    %ready = tla.cross_flag "ready" -> !tla.cross_flag<4>
    %ack = tla.cross_flag "ack" -> !tla.cross_flag<4>
    %index = arith.index_cast %slot : i32 to index
    %narrow_value = arith.constant 1.5 : bf16
    %wide_value = arith.constant 4294967297 : i64
    "tla.cube"() ({
      tla.cross_core_wait_flag %ready {aiv_id = 0 : i64, pipe = #tla.pipe<scalar>} : !tla.cross_flag<4>
      %n = tla.scalar_load %narrow[%index] : !narrow_slot -> bf16
      tla.scalar_store %narrow[%index], %n : !narrow_slot, bf16
      %w = tla.scalar_load %wide[%index] : !wide_slot -> i64
      tla.scalar_store %wide[%index], %w : !wide_slot, i64
      tla.cross_core_set_flag %ack {aiv_id = 0 : i64, pipe = #tla.pipe<scalar>} : !tla.cross_flag<4>
    }) : () -> ()
    "tla.vector"() ({
      tla.scalar_store %narrow[%index], %narrow_value : !narrow_slot, bf16
      tla.scalar_store %wide[%index], %wide_value : !wide_slot, i64
      tla.cross_core_set_flag %ready {aiv_id = 0 : i64, pipe = #tla.pipe<scalar>} : !tla.cross_flag<4>
      tla.cross_core_wait_flag %ack {aiv_id = 0 : i64, pipe = #tla.pipe<scalar>} : !tla.cross_flag<4>
      %reply = tla.scalar_load %wide[%index] : !wide_slot -> i64
    }) : () -> ()
    tla.return
  }
}

// CHECK-LABEL: func.func @handoff_mix_aic
// CHECK-DAG: %[[AIC_STRIDE:.*]] = llvm.mlir.constant(32 : i64)
// CHECK-DAG: %[[AIC_BASE:.*]] = llvm.mlir.constant(64 : i64)
// CHECK: %[[AIC_INDEX:.*]] = llvm.sext %arg0 : i32 to i64
// CHECK: WAIT.INTRA.BLOCK
// CHECK: %[[AIC_OFFSET:.*]] = llvm.mul %[[AIC_INDEX]], %[[AIC_STRIDE]] : i64
// CHECK: %[[AIC_NARROW:.*]] = llvm.inttoptr %[[AIC_OFFSET]] : i64 to !llvm.ptr<11>
// CHECK: llvm.load volatile %[[AIC_NARROW]] {{.*}} : !llvm.ptr<11> -> i32
// CHECK: llvm.store volatile {{.*}}, %[[AIC_NARROW]] {{.*}} : i32, !llvm.ptr<11>
// CHECK: %[[AIC_WIDE_OFFSET:.*]] = llvm.add %[[AIC_OFFSET]], %[[AIC_BASE]] : i64
// CHECK: %[[AIC_WIDE:.*]] = llvm.inttoptr %[[AIC_WIDE_OFFSET]] : i64 to !llvm.ptr<11>
// CHECK: llvm.load volatile %[[AIC_WIDE]] {{.*}} : !llvm.ptr<11> -> i64
// CHECK: llvm.store volatile {{.*}}, %[[AIC_WIDE]] {{.*}} : i64, !llvm.ptr<11>
// CHECK: SET.INTRA.BLOCK
// CHECK-LABEL: func.func @handoff_mix_aiv
// CHECK-DAG: %[[AIV_STRIDE:.*]] = llvm.mlir.constant(32 : i64)
// CHECK-DAG: %[[AIV_BASE:.*]] = llvm.mlir.constant(64 : i64)
// CHECK: %[[AIV_INDEX:.*]] = llvm.sext %arg0 : i32 to i64
// CHECK: %[[AIV_OFFSET:.*]] = llvm.mul %[[AIV_INDEX]], %[[AIV_STRIDE]] : i64
// CHECK: %[[AIV_NARROW:.*]] = llvm.inttoptr %[[AIV_OFFSET]] : i64 to !llvm.ptr<11>
// CHECK: llvm.store volatile {{.*}}, %[[AIV_NARROW]] {{.*}} : i32, !llvm.ptr<11>
// CHECK: %[[AIV_WIDE_OFFSET:.*]] = llvm.add %[[AIV_OFFSET]], %[[AIV_BASE]] : i64
// CHECK: %[[AIV_WIDE:.*]] = llvm.inttoptr %[[AIV_WIDE_OFFSET]] : i64 to !llvm.ptr<11>
// CHECK: llvm.store volatile {{.*}}, %[[AIV_WIDE]] {{.*}} : i64, !llvm.ptr<11>
// CHECK: SET.INTRA.BLOCK
// CHECK: WAIT.INTRA.BLOCK
// CHECK: llvm.load volatile %[[AIV_WIDE]] {{.*}} : !llvm.ptr<11> -> i64
