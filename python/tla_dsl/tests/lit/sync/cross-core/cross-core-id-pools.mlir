// RUN: %tla_compile %s -o - | %filecheck %s

// Nine flags in each direction exceed the old 16-name limit. Both
// directions use IDs 0 through 8, and mode 0 uses its own ID 0.
module {
  tla.func @cross_flag_pools() {
    %to_cube_0 = tla.cross_flag "to_cube_0" -> !tla.cross_flag<2>
    %to_cube_1 = tla.cross_flag "to_cube_1" -> !tla.cross_flag<2>
    %to_cube_2 = tla.cross_flag "to_cube_2" -> !tla.cross_flag<2>
    %to_cube_3 = tla.cross_flag "to_cube_3" -> !tla.cross_flag<2>
    %to_cube_4 = tla.cross_flag "to_cube_4" -> !tla.cross_flag<2>
    %to_cube_5 = tla.cross_flag "to_cube_5" -> !tla.cross_flag<2>
    %to_cube_6 = tla.cross_flag "to_cube_6" -> !tla.cross_flag<2>
    %to_cube_7 = tla.cross_flag "to_cube_7" -> !tla.cross_flag<2>
    %to_cube_8 = tla.cross_flag "to_cube_8" -> !tla.cross_flag<2>
    %to_vector_0 = tla.cross_flag "to_vector_0" -> !tla.cross_flag<2>
    %to_vector_1 = tla.cross_flag "to_vector_1" -> !tla.cross_flag<2>
    %to_vector_2 = tla.cross_flag "to_vector_2" -> !tla.cross_flag<2>
    %to_vector_3 = tla.cross_flag "to_vector_3" -> !tla.cross_flag<2>
    %to_vector_4 = tla.cross_flag "to_vector_4" -> !tla.cross_flag<2>
    %to_vector_5 = tla.cross_flag "to_vector_5" -> !tla.cross_flag<2>
    %to_vector_6 = tla.cross_flag "to_vector_6" -> !tla.cross_flag<2>
    %to_vector_7 = tla.cross_flag "to_vector_7" -> !tla.cross_flag<2>
    %to_vector_8 = tla.cross_flag "to_vector_8" -> !tla.cross_flag<2>
    "tla.cube"() ({
      %barrier = tla.cross_flag "barrier" -> !tla.cross_flag<0>
      tla.cross_core_set_flag %barrier {pipe = #tla.pipe<fix>} : !tla.cross_flag<0>
      tla.cross_core_wait_flag %barrier {pipe = #tla.pipe<mte1>} : !tla.cross_flag<0>
      tla.cross_core_set_flag %to_vector_0 {pipe = #tla.pipe<fix>} : !tla.cross_flag<2>
      tla.cross_core_wait_flag %to_cube_0 {pipe = #tla.pipe<mte1>} : !tla.cross_flag<2>
      tla.cross_core_set_flag %to_vector_1 {pipe = #tla.pipe<fix>} : !tla.cross_flag<2>
      tla.cross_core_wait_flag %to_cube_1 {pipe = #tla.pipe<mte1>} : !tla.cross_flag<2>
      tla.cross_core_set_flag %to_vector_2 {pipe = #tla.pipe<fix>} : !tla.cross_flag<2>
      tla.cross_core_wait_flag %to_cube_2 {pipe = #tla.pipe<mte1>} : !tla.cross_flag<2>
      tla.cross_core_set_flag %to_vector_3 {pipe = #tla.pipe<fix>} : !tla.cross_flag<2>
      tla.cross_core_wait_flag %to_cube_3 {pipe = #tla.pipe<mte1>} : !tla.cross_flag<2>
      tla.cross_core_set_flag %to_vector_4 {pipe = #tla.pipe<fix>} : !tla.cross_flag<2>
      tla.cross_core_wait_flag %to_cube_4 {pipe = #tla.pipe<mte1>} : !tla.cross_flag<2>
      tla.cross_core_set_flag %to_vector_5 {pipe = #tla.pipe<fix>} : !tla.cross_flag<2>
      tla.cross_core_wait_flag %to_cube_5 {pipe = #tla.pipe<mte1>} : !tla.cross_flag<2>
      tla.cross_core_set_flag %to_vector_6 {pipe = #tla.pipe<fix>} : !tla.cross_flag<2>
      tla.cross_core_wait_flag %to_cube_6 {pipe = #tla.pipe<mte1>} : !tla.cross_flag<2>
      tla.cross_core_set_flag %to_vector_7 {pipe = #tla.pipe<fix>} : !tla.cross_flag<2>
      tla.cross_core_wait_flag %to_cube_7 {pipe = #tla.pipe<mte1>} : !tla.cross_flag<2>
      tla.cross_core_set_flag %to_vector_8 {pipe = #tla.pipe<fix>} : !tla.cross_flag<2>
      tla.cross_core_wait_flag %to_cube_8 {pipe = #tla.pipe<mte1>} : !tla.cross_flag<2>
    }) : () -> ()
    "tla.vector"() ({
      tla.cross_core_set_flag %to_cube_0 {pipe = #tla.pipe<mte3>} : !tla.cross_flag<2>
      tla.cross_core_wait_flag %to_vector_0 {pipe = #tla.pipe<vector>} : !tla.cross_flag<2>
      tla.cross_core_set_flag %to_cube_1 {pipe = #tla.pipe<mte3>} : !tla.cross_flag<2>
      tla.cross_core_wait_flag %to_vector_1 {pipe = #tla.pipe<vector>} : !tla.cross_flag<2>
      tla.cross_core_set_flag %to_cube_2 {pipe = #tla.pipe<mte3>} : !tla.cross_flag<2>
      tla.cross_core_wait_flag %to_vector_2 {pipe = #tla.pipe<vector>} : !tla.cross_flag<2>
      tla.cross_core_set_flag %to_cube_3 {pipe = #tla.pipe<mte3>} : !tla.cross_flag<2>
      tla.cross_core_wait_flag %to_vector_3 {pipe = #tla.pipe<vector>} : !tla.cross_flag<2>
      tla.cross_core_set_flag %to_cube_4 {pipe = #tla.pipe<mte3>} : !tla.cross_flag<2>
      tla.cross_core_wait_flag %to_vector_4 {pipe = #tla.pipe<vector>} : !tla.cross_flag<2>
      tla.cross_core_set_flag %to_cube_5 {pipe = #tla.pipe<mte3>} : !tla.cross_flag<2>
      tla.cross_core_wait_flag %to_vector_5 {pipe = #tla.pipe<vector>} : !tla.cross_flag<2>
      tla.cross_core_set_flag %to_cube_6 {pipe = #tla.pipe<mte3>} : !tla.cross_flag<2>
      tla.cross_core_wait_flag %to_vector_6 {pipe = #tla.pipe<vector>} : !tla.cross_flag<2>
      tla.cross_core_set_flag %to_cube_7 {pipe = #tla.pipe<mte3>} : !tla.cross_flag<2>
      tla.cross_core_wait_flag %to_vector_7 {pipe = #tla.pipe<vector>} : !tla.cross_flag<2>
      tla.cross_core_set_flag %to_cube_8 {pipe = #tla.pipe<mte3>} : !tla.cross_flag<2>
      tla.cross_core_wait_flag %to_vector_8 {pipe = #tla.pipe<vector>} : !tla.cross_flag<2>
    }) : () -> ()
    tla.return
  }
}

// CHECK-LABEL: func.func @cross_flag_pools_mix_aic
// CHECK: "hivm.intr.hivm.WAIT.FLAG.DEV.PIPE.IMM"() <{flag_id = 0 : i64, pipe = 3 : i64}>
// CHECK: "hivm.intr.hivm.SET.INTRA.BLOCKI.mode"() <{pipe = 10 : i64, sync_id = 0 : i64}>
// CHECK: "hivm.intr.hivm.SET.INTRA.BLOCKI.mode"() <{pipe = 10 : i64, sync_id = 16 : i64}>
// CHECK: "hivm.intr.hivm.WAIT.INTRA.BLOCKI.mode"() <{pipe = 3 : i64, sync_id = 0 : i64}>
// CHECK: "hivm.intr.hivm.WAIT.INTRA.BLOCKI.mode"() <{pipe = 3 : i64, sync_id = 16 : i64}>
// CHECK: "hivm.intr.hivm.SET.INTRA.BLOCKI.mode"() <{pipe = 10 : i64, sync_id = 8 : i64}>
// CHECK: "hivm.intr.hivm.SET.INTRA.BLOCKI.mode"() <{pipe = 10 : i64, sync_id = 24 : i64}>
// CHECK: "hivm.intr.hivm.WAIT.INTRA.BLOCKI.mode"() <{pipe = 3 : i64, sync_id = 8 : i64}>
// CHECK: "hivm.intr.hivm.WAIT.INTRA.BLOCKI.mode"() <{pipe = 3 : i64, sync_id = 24 : i64}>
// CHECK-LABEL: func.func @cross_flag_pools_mix_aiv
// CHECK: "hivm.intr.hivm.SET.INTRA.BLOCKI.mode"() <{pipe = 5 : i64, sync_id = 0 : i64}>
// CHECK: "hivm.intr.hivm.WAIT.INTRA.BLOCKI.mode"() <{pipe = 1 : i64, sync_id = 0 : i64}>
// CHECK: "hivm.intr.hivm.SET.INTRA.BLOCKI.mode"() <{pipe = 5 : i64, sync_id = 8 : i64}>
// CHECK: "hivm.intr.hivm.WAIT.INTRA.BLOCKI.mode"() <{pipe = 1 : i64, sync_id = 8 : i64}>
