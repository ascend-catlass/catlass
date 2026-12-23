// RUN: %tla_compile %s -o %t && %filecheck %s < %t

// Each hint belongs on its own backedge, including after splitting the inner if.
module {
  func.func @nested(%limit: i32) {
    "tla.vector"() ({
      "tla.vec.func"() ({
        %zero = arith.constant 0 : i32
        %one = arith.constant 1 : i32
        %eight = arith.constant 8 : i32
        scf.for %i = %zero to %limit step %one : i32 {
          %sum = scf.for %j = %zero to %eight step %one iter_args(%x = %i) -> (i32) : i32 {
            %cond = arith.cmpi slt, %x, %limit : i32
            scf.if %cond {
              tla.arch.sync_threads
            }
            %next = arith.addi %x, %j : i32
            scf.yield %next : i32
          } {tla.unroll_count = 4 : i32}
        } {tla.unroll_count = 1 : i32}
        scf.for %k = %zero to %eight step %one : i32 {
          tla.arch.sync_threads
        } {tla.unroll_full}
      }) {mode = "simt", thread_block_dim = array<i64: 128, 1, 1>} : () -> ()
    }) : () -> ()
    return
  }
}

// CHECK-DAG: #[[COUNT:loop_unroll[0-9]*]] = #llvm.loop_unroll<count = 4 : i32>
// CHECK-DAG: #[[OFF:loop_unroll[0-9]*]] = #llvm.loop_unroll<disable = true>
// CHECK-DAG: #[[FULL:loop_unroll[0-9]*]] = #llvm.loop_unroll<full = true>
// CHECK-DAG: #[[INNER:loop_annotation[0-9]*]] = #llvm.loop_annotation<unroll = #[[COUNT]]>
// CHECK-DAG: #[[OUTER:loop_annotation[0-9]*]] = #llvm.loop_annotation<unroll = #[[OFF]]>
// CHECK-DAG: #[[LAST:loop_annotation[0-9]*]] = #llvm.loop_annotation<unroll = #[[FULL]]>
// CHECK: func.func @nested_vf_simt(
// CHECK: cf.br ^[[OH:bb[0-9]+]](
// CHECK: ^[[OH]](%[[I:[0-9]+]]: i32)
// CHECK: cf.br ^[[IH:bb[0-9]+]](
// CHECK: ^[[IH]](%[[J:[0-9]+]]: i32, %{{.*}}: i32)
// CHECK-NOT: loop_annotation
// CHECK: %[[NJ:.*]] = arith.addi %[[J]], {{.*}} overflow<nsw> : i32
// CHECK-NEXT: cf.br ^[[IH]](%[[NJ]], {{.*}}) {loop_annotation = #[[INNER]]}
// CHECK: %[[NI:.*]] = arith.addi %[[I]], {{.*}} overflow<nsw> : i32
// CHECK-NEXT: cf.br ^[[OH]](%[[NI]] : i32) {loop_annotation = #[[OUTER]]}
// CHECK: cf.br ^[[LH:bb[0-9]+]](
// CHECK: cf.br ^[[LH]]({{.*}}) {loop_annotation = #[[LAST]]}
