// RUN: %tla_compile %s -o - | %filecheck %s
// RUN: %tla_compile %s --mlir-print-ir-before=tla-lower-flag-barrier-to-hivm -o /dev/null 2>&1 | %filecheck %s --check-prefix=BEFORE --implicit-check-not='tla.flag "unused'

// The before-pass dump checks that upstream DCE has already removed all eight
// unused declarations. The final IR checks that the live flag receives ID 0.
module {
  tla.func @unused_explicit_ids() {
    "tla.vector"() ({
      %unused0 = tla.flag "unused0" {src_pipe = #tla.pipe<mte2>, dst_pipe = #tla.pipe<mte3>, id = 0 : i64} -> !tla.flag
      %unused1 = tla.flag "unused1" {src_pipe = #tla.pipe<mte2>, dst_pipe = #tla.pipe<mte3>, id = 1 : i64} -> !tla.flag
      %unused2 = tla.flag "unused2" {src_pipe = #tla.pipe<mte2>, dst_pipe = #tla.pipe<mte3>, id = 2 : i64} -> !tla.flag
      %unused3 = tla.flag "unused3" {src_pipe = #tla.pipe<mte2>, dst_pipe = #tla.pipe<mte3>, id = 3 : i64} -> !tla.flag
      %unused4 = tla.flag "unused4" {src_pipe = #tla.pipe<mte2>, dst_pipe = #tla.pipe<mte3>, id = 4 : i64} -> !tla.flag
      %unused5 = tla.flag "unused5" {src_pipe = #tla.pipe<mte2>, dst_pipe = #tla.pipe<mte3>, id = 5 : i64} -> !tla.flag
      %unused6 = tla.flag "unused6" {src_pipe = #tla.pipe<mte2>, dst_pipe = #tla.pipe<mte3>, id = 6 : i64} -> !tla.flag
      %unused7 = tla.flag "unused7" {src_pipe = #tla.pipe<mte2>, dst_pipe = #tla.pipe<mte3>, id = 7 : i64} -> !tla.flag
      %live = tla.flag "live" {src_pipe = #tla.pipe<mte2>, dst_pipe = #tla.pipe<mte3>} -> !tla.flag
      tla.set_flag %live : !tla.flag
      tla.wait_flag %live : !tla.flag
    }) : () -> ()
    tla.return
  }
}

// BEFORE: tla.flag "live"
// CHECK-LABEL: func.func @unused_explicit_ids
// CHECK: hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID0>]
// CHECK-NEXT: hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID0>]
