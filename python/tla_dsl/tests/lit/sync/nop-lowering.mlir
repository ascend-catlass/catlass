// RUN: %tla_compile %s -o - | %filecheck %s --implicit-check-not=tla.nop

module {
  tla.func @nop_vector() {
    "tla.vector"() ({
      tla.nop 4
    }) : () -> ()
    tla.return
  }

  tla.func @nop_cube() {
    "tla.cube"() ({
      tla.nop 2
    }) : () -> ()
    tla.return
  }

  tla.func @nop_mixed() {
    "tla.cube"() ({
      tla.nop 1
    }) : () -> ()
    "tla.vector"() ({
      tla.nop 2
    }) : () -> ()
    tla.return
  }

  tla.func @nop_non_positive() {
    "tla.vector"() ({
      tla.nop 0
      tla.nop -2
    }) : () -> ()
    tla.return
  }
}

// CHECK: func.func private @_mlir_ciface_tla_nop()
// CHECK-SAME: hacc.always_inline
// CHECK-SAME: hivm.func_core_type = #hivm.func_core_type<AIC_OR_AIV>
// CHECK-LABEL: func.func @nop_vector
// CHECK: hivm.hir.pipe_barrier[<PIPE_ALL>]
// CHECK-NEXT: call @_mlir_ciface_tla_nop() : () -> ()
// CHECK-NEXT: call @_mlir_ciface_tla_nop() : () -> ()
// CHECK-NEXT: call @_mlir_ciface_tla_nop() : () -> ()
// CHECK-NEXT: call @_mlir_ciface_tla_nop() : () -> ()
// CHECK: hivm.hir.pipe_barrier[<PIPE_ALL>]
// CHECK-LABEL: func.func @nop_cube
// CHECK: hivm.hir.pipe_barrier[<PIPE_ALL>]
// CHECK-NEXT: call @_mlir_ciface_tla_nop() : () -> ()
// CHECK-NEXT: call @_mlir_ciface_tla_nop() : () -> ()
// CHECK: hivm.hir.pipe_barrier[<PIPE_ALL>]
// CHECK-LABEL: func.func @nop_mixed_mix_aic
// CHECK: hivm.hir.pipe_barrier[<PIPE_ALL>]
// CHECK-NEXT: call @_mlir_ciface_tla_nop() : () -> ()
// CHECK: hivm.hir.pipe_barrier[<PIPE_ALL>]
// CHECK-LABEL: func.func @nop_mixed_mix_aiv
// CHECK: hivm.hir.pipe_barrier[<PIPE_ALL>]
// CHECK-NEXT: call @_mlir_ciface_tla_nop() : () -> ()
// CHECK-NEXT: call @_mlir_ciface_tla_nop() : () -> ()
// CHECK: hivm.hir.pipe_barrier[<PIPE_ALL>]
// CHECK-LABEL: func.func @nop_non_positive
// CHECK: call @_mlir_ciface_tla_init_soc_state_aiv() : () -> ()
// CHECK-NOT: hivm.hir.pipe_barrier
// CHECK: hivm.hir.set_ctrl false at ctrl[51]
// CHECK-NEXT: hivm.hir.set_ctrl false at ctrl[46]
// CHECK-NEXT: hivm.hir.set_ctrl false at ctrl[47]
// CHECK-NEXT: hivm.hir.pipe_barrier[<PIPE_ALL>]
// CHECK-NEXT: return
// CHECK-NOT: call @_mlir_ciface_tla_nop
