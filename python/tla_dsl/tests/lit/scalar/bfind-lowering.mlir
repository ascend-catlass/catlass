// RUN: %tla_compile %s -o - --mlir-print-ir-after=tla-lower-scalar-ops 2>&1 | %filecheck %s

module {
  func.func @signed32(%x: i32) -> i32 attributes {hivm.func_core_type = #hivm.func_core_type<AIC>} {
    %r = tla.scalar_bfind %x {is_unsigned = false} : i32 -> i32
    return %r : i32
  }
  func.func @unsigned32(%x: i32) -> i32 attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %r = tla.scalar_bfind %x {is_unsigned = true} : i32 -> i32
    return %r : i32
  }
  func.func @signed64(%x: i64) -> i32 attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %r = tla.scalar_bfind %x {is_unsigned = false} : i64 -> i32
    return %r : i32
  }
  func.func @unsigned64(%x: i64) -> i32 attributes {hivm.func_core_type = #hivm.func_core_type<AIC>} {
    %r = tla.scalar_bfind %x {is_unsigned = true} : i64 -> i32
    return %r : i32
  }
}

// CHECK-LABEL: func.func @signed32
// CHECK: %[[SX:.*]] = arith.extsi %arg0 : i32 to i64
// CHECK: %[[SC:.*]] = call @_mlir_ciface_sflbits(%[[SX]]) : (i64) -> i64
// CHECK: %[[TOP:.*]] = arith.constant 62 : i64
// CHECK: %[[POS:.*]] = arith.subi %[[TOP]], %[[SC]] : i64
// CHECK: %[[MISS:.*]] = arith.constant -1 : i64
// CHECK: %[[EMPTY:.*]] = arith.cmpi eq, %[[SC]], %[[MISS]] : i64
// CHECK: %[[SEL:.*]] = arith.select %[[EMPTY]], %[[MISS]], %[[POS]] : i64
// CHECK: arith.trunci %[[SEL]] : i64 to i32
// CHECK-LABEL: func.func @unsigned32
// CHECK: %[[ZX:.*]] = arith.extui %arg0 : i32 to i64
// CHECK: %[[UC:.*]] = call @_mlir_ciface_clz(%[[ZX]]) : (i64) -> i64
// CHECK: %[[MSB:.*]] = arith.constant 63 : i64
// CHECK: %[[INDEX:.*]] = arith.subi %[[MSB]], %[[UC]] : i64
// CHECK: arith.trunci %[[INDEX]] : i64 to i32
// CHECK-LABEL: func.func @signed64
// CHECK: call @_mlir_ciface_sflbits(%arg0) : (i64) -> i64
// CHECK-LABEL: func.func @unsigned64
// CHECK: call @_mlir_ciface_clz(%arg0) : (i64) -> i64
