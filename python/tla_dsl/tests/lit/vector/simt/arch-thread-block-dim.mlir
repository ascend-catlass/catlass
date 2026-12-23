// RUN: %tla_compile %s --mlir-print-ir-after=tla-vector-region-simt -o %t 2> %t.ir
// RUN: %filecheck %s --input-file=%t.ir --implicit-check-not=tla.arch.thread_block_dim

module {
  func.func private @observe(i32, i32, i32)
  func.func @known() {
    "tla.vector"() ({
      "tla.vec.func"() ({
        %tx, %ty, %tz = tla.arch.thread_idx -> i32, i32, i32
        %zero = arith.constant 0 : i32
        %first = arith.cmpi eq, %tx, %zero : i32
        scf.if %first {
          %x, %y, %z = tla.arch.thread_block_dim -> i32, i32, i32
          func.call @observe(%x, %y, %z) : (i32, i32, i32) -> ()
        }
      }) {mode = "simt", thread_block_dim = array<i64: 8, 4, 3>} : () -> ()
    }) : () -> ()
    return
  }
  // No enclosing launch is available for this query.
  func.func @lowered() {
    %x, %y, %z = tla.arch.thread_block_dim -> i32, i32, i32
    func.call @observe(%x, %y, %z) : (i32, i32, i32) -> ()
    return
  }
}

// CHECK-LABEL: func.func @lowered()
// CHECK: %[[X:.*]] = hivm_regbaseintrins.block_dim_x
// CHECK: %[[Y:.*]] = hivm_regbaseintrins.block_dim_y
// CHECK: %[[Z:.*]] = hivm_regbaseintrins.block_dim_z
// CHECK: call @observe(%[[X]], %[[Y]], %[[Z]])
// CHECK-LABEL: func.func @known_vf_simt()
// CHECK-SAME: simt_entry<96>
// CHECK-NOT: hivm_regbaseintrins.block_dim_
// CHECK-DAG: hivm_regbaseintrins.thread_id_x
// CHECK-DAG: %[[BX:.*]] = arith.constant 8 : i32
// CHECK-DAG: %[[BY:.*]] = arith.constant 4 : i32
// CHECK-DAG: %[[BZ:.*]] = arith.constant 3 : i32
// CHECK: call @observe(%[[BX]], %[[BY]], %[[BZ]])
// CHECK: return
