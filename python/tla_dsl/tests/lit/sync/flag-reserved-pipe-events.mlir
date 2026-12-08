// RUN: %tla_compile %s -o - | %filecheck %s --implicit-check-not=tla.reserved_pipe_events

module attributes {tla.reserved_pipe_events = [[#tla.pipe<mte2>, #tla.pipe<mte3>, 0 : i32]]} {
  tla.func @reserved_pipe_events() {
    "tla.vector"() ({
      %forward = tla.flag "forward" {src_pipe = #tla.pipe<mte2>, dst_pipe = #tla.pipe<mte3>} -> !tla.flag
      %reverse = tla.flag "reverse" {src_pipe = #tla.pipe<mte3>, dst_pipe = #tla.pipe<mte2>} -> !tla.flag
      tla.set_flag %forward : !tla.flag
      tla.wait_flag %forward : !tla.flag
      tla.set_flag %reverse : !tla.flag
      tla.wait_flag %reverse : !tla.flag
    }) : () -> ()
    tla.return
  }
}

// CHECK-LABEL: func.func @reserved_pipe_events
// CHECK: hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID1>]
// CHECK-NEXT: hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID1>]
// CHECK-NEXT: hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
// CHECK-NEXT: hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
