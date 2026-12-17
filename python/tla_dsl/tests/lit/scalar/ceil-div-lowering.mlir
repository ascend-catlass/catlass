// RUN: %tla_compile %s -o - --mlir-print-ir-after=tla-lower-scalar-ops 2>&1 | %filecheck %s

module {
  func.func @div37(%x: i32) -> i32 {
    %c37 = arith.constant 37 : i32
    %q = arith.divui %x, %c37 {tla.ceil_div_fast_div} : i32
    return %q : i32
  }

  func.func @div64(%x: i32) -> i32 {
    %c64 = arith.constant 64 : i32
    %q = arith.divui %x, %c64 {tla.ceil_div_fast_div} : i32
    return %q : i32
  }

  func.func @unmarked37(%x: i32) -> i32 {
    %c37 = arith.constant 37 : i32
    %q = arith.divui %x, %c37 : i32
    return %q : i32
  }
}

// Only the marked odd constant 37 gets the wide reciprocal sequence.
// CHECK-LABEL: func.func @div37(
// CHECK-SAME: %[[ARG:.*]]: i32)
// CHECK-NOT: arith.divui
// CHECK: %[[WIDE:.*]] = arith.extui %[[ARG]] : i32 to i64
// CHECK-NEXT: %[[MAGIC:.*]] = arith.constant 3134165325 : i64
// CHECK-NEXT: %[[MUL:.*]] = arith.muli %[[WIDE]], %[[MAGIC]] : i64
// CHECK-NEXT: %[[C32:.*]] = arith.constant 32 : i64
// CHECK-NEXT: %[[HIGH:.*]] = arith.shrui %[[MUL]], %[[C32]] : i64
// CHECK-NEXT: %[[CORR:.*]] = arith.addi %[[WIDE]], %[[HIGH]] : i64
// CHECK-NEXT: %[[C6:.*]] = arith.constant 6 : i64
// CHECK-NEXT: %[[Q:.*]] = arith.shrui %[[CORR]], %[[C6]] : i64
// CHECK-NEXT: %[[RES:.*]] = arith.trunci %[[Q]] : i64 to i32
// CHECK-NEXT: return %[[RES]] : i32
// CHECK-NOT: arith.divui

// Even divisors and unmarked divisions keep the backend lowering. The marked
// even divisor must at least lose the marker.
// CHECK-LABEL: func.func @div64(
// CHECK-SAME: %[[ARG64:.*]]: i32)
// CHECK-NOT: arith.extui
// CHECK: %[[C64:.*]] = arith.constant 64 : i32
// CHECK-NEXT: %[[Q64:.*]] = arith.divui %[[ARG64]], %[[C64]] : i32
// CHECK-NOT: tla.ceil_div_fast_div
// CHECK-NEXT: return %[[Q64]] : i32

// CHECK-LABEL: func.func @unmarked37(
// CHECK-SAME: %[[UARG:.*]]: i32)
// CHECK-NOT: arith.extui
// CHECK: %[[C37:.*]] = arith.constant 37 : i32
// CHECK-NEXT: %[[UQ:.*]] = arith.divui %[[UARG]], %[[C37]] : i32
// CHECK-NOT: tla.ceil_div_fast_div
// CHECK-NEXT: return %[[UQ]] : i32
