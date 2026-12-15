// RUN: %tla_compile %s -o - | %filecheck %s

// RUN: sed 's|^      // EXTRA-FFTS-USE$|      tla.cross_core_wait_flag %unused0 {pipe = #tla.pipe<scalar>} : !tla.cross_flag<0>|' %s > %t.mlir
// RUN: not %tla_compile %t.mlir -o %t 2>&1 | %filecheck %s --check-prefix=EXHAUSTED

// Forwarded INTRA flags and unused FFTS declarations fit alongside a full FFTS pool.
module {
  tla.func @forwarded_flag_pools() {
    "tla.cube"() ({
      %condition = arith.constant true
      %a = tla.cross_flag "intra_a" -> !tla.cross_flag<2>
      %b = tla.cross_flag "intra_b" -> !tla.cross_flag<2>
      %selected = scf.if %condition -> (!tla.cross_flag<2>) {
        scf.yield %a : !tla.cross_flag<2>
      } else {
        scf.yield %b : !tla.cross_flag<2>
      }
      tla.cross_core_set_flag %selected {pipe = #tla.pipe<fix>} : !tla.cross_flag<2>
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %loop_f = tla.cross_flag "intra_for" -> !tla.cross_flag<2>
      %for_result = scf.for %i = %c0 to %c4 step %c1 iter_args(%carried = %loop_f) -> (!tla.cross_flag<2>) {
        tla.cross_core_set_flag %carried {pipe = #tla.pipe<fix>} : !tla.cross_flag<2>
        scf.yield %carried : !tla.cross_flag<2>
      }
      %next = tla.cross_flag "intra_while_backedge" -> !tla.cross_flag<2>
      %while_result = scf.while (%before = %for_result) : (!tla.cross_flag<2>) -> !tla.cross_flag<2> {
        %stop = arith.constant false
        scf.condition(%stop) %before : !tla.cross_flag<2>
      } do {
      ^bb0(%after: !tla.cross_flag<2>):
        tla.cross_core_set_flag %after {pipe = #tla.pipe<fix>} : !tla.cross_flag<2>
        scf.yield %next : !tla.cross_flag<2>
      }
      tla.cross_core_set_flag %while_result {pipe = #tla.pipe<fix>} : !tla.cross_flag<2>
      %unused0 = tla.cross_flag "unused_mode0" -> !tla.cross_flag<0>
      %unused1 = tla.cross_flag "unused_mode1" -> !tla.cross_flag<1>
      %unused_result = scf.for %i = %c0 to %c4 step %c1 iter_args(%carried = %unused1) -> (!tla.cross_flag<1>) {
        scf.yield %carried : !tla.cross_flag<1>
      }
      // EXTRA-FFTS-USE
      %f0 = tla.cross_flag "ffts_00" -> !tla.cross_flag<0>
      %f1 = tla.cross_flag "ffts_01" -> !tla.cross_flag<0>
      %f2 = tla.cross_flag "ffts_02" -> !tla.cross_flag<0>
      %f3 = tla.cross_flag "ffts_03" -> !tla.cross_flag<0>
      %f4 = tla.cross_flag "ffts_04" -> !tla.cross_flag<0>
      %f5 = tla.cross_flag "ffts_05" -> !tla.cross_flag<0>
      %f6 = tla.cross_flag "ffts_06" -> !tla.cross_flag<0>
      %f7 = tla.cross_flag "ffts_07" -> !tla.cross_flag<0>
      %f8 = tla.cross_flag "ffts_08" -> !tla.cross_flag<0>
      %f9 = tla.cross_flag "ffts_09" -> !tla.cross_flag<0>
      %f10 = tla.cross_flag "ffts_10" -> !tla.cross_flag<0>
      %f11 = tla.cross_flag "ffts_11" -> !tla.cross_flag<0>
      %f12 = tla.cross_flag "ffts_12" -> !tla.cross_flag<0>
      %f13 = tla.cross_flag "ffts_13" -> !tla.cross_flag<0>
      %f14 = tla.cross_flag "ffts_14" -> !tla.cross_flag<0>
      %f15 = tla.cross_flag "ffts_15" -> !tla.cross_flag<0>
      tla.cross_core_wait_flag %f0 {pipe = #tla.pipe<scalar>} : !tla.cross_flag<0>
      tla.cross_core_wait_flag %f1 {pipe = #tla.pipe<scalar>} : !tla.cross_flag<0>
      tla.cross_core_wait_flag %f2 {pipe = #tla.pipe<scalar>} : !tla.cross_flag<0>
      tla.cross_core_wait_flag %f3 {pipe = #tla.pipe<scalar>} : !tla.cross_flag<0>
      tla.cross_core_wait_flag %f4 {pipe = #tla.pipe<scalar>} : !tla.cross_flag<0>
      tla.cross_core_wait_flag %f5 {pipe = #tla.pipe<scalar>} : !tla.cross_flag<0>
      tla.cross_core_wait_flag %f6 {pipe = #tla.pipe<scalar>} : !tla.cross_flag<0>
      tla.cross_core_wait_flag %f7 {pipe = #tla.pipe<scalar>} : !tla.cross_flag<0>
      tla.cross_core_wait_flag %f8 {pipe = #tla.pipe<scalar>} : !tla.cross_flag<0>
      tla.cross_core_wait_flag %f9 {pipe = #tla.pipe<scalar>} : !tla.cross_flag<0>
      tla.cross_core_wait_flag %f10 {pipe = #tla.pipe<scalar>} : !tla.cross_flag<0>
      tla.cross_core_wait_flag %f11 {pipe = #tla.pipe<scalar>} : !tla.cross_flag<0>
      tla.cross_core_wait_flag %f12 {pipe = #tla.pipe<scalar>} : !tla.cross_flag<0>
      tla.cross_core_wait_flag %f13 {pipe = #tla.pipe<scalar>} : !tla.cross_flag<0>
      tla.cross_core_wait_flag %f14 {pipe = #tla.pipe<scalar>} : !tla.cross_flag<0>
      tla.cross_core_wait_flag %f15 {pipe = #tla.pipe<scalar>} : !tla.cross_flag<0>
    }) : () -> ()
    "tla.vector"() ({
    }) : () -> ()
    tla.return
  }
}

// CHECK-LABEL: func.func @forwarded_flag_pools_mix_aic
// CHECK: %[[BACKEDGE:[0-9]+]] = llvm.mlir.constant(3 : i64) : i64
// CHECK-COUNT-6: "hivm.intr.hivm.SET.INTRA.BLOCK.mode"
// CHECK: cf.br ^{{bb[0-9]+}}(%[[BACKEDGE]] : i64)
// CHECK-COUNT-2: "hivm.intr.hivm.SET.INTRA.BLOCK.mode"
// CHECK-COUNT-15: "hivm.intr.hivm.WAIT.FLAG.DEV.PIPE.IMM"
// CHECK: "hivm.intr.hivm.WAIT.FLAG.DEV.PIPE.IMM"() <{flag_id = 15 : i64, pipe = 0 : i64}>

// EXHAUSTED: error: cross flag id exhausted{{.*}}while allocating 'unused_mode0': no common free ID in required pools [FFTS]
