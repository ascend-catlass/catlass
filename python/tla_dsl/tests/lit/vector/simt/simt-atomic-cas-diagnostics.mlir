// One error case per invocation: the verifier checks ops in parallel and may
// stop emitting diagnostics after the first failure, so one invocation is not
// guaranteed to report every bad op. Each block is extracted into its own
// file and compiled separately, which keeps each CHECK deterministic.
//
// The pointer comes from an integer address so each block is just the op under
// test: these cases are rejected by the op verifier, before any pass reads
// the pointer chain.

// The op is only valid inside a SIMT vec.func.
// RUN: sed -n '/^\/\/ BEGIN_NON_SIMT$/,/^\/\/ END_NON_SIMT$/p' %s | sed '1d;$d;s|^// ||' > %t.NON_SIMT.mlir && not %tla_compile %t.NON_SIMT.mlir -o %t 2>&1 | %filecheck %s --check-prefix=NON_SIMT
// NON_SIMT: error:
// NON_SIMT-SAME: must be nested inside a tla.vec.func with mode='simt'
// BEGIN_NON_SIMT
// module {
//   func.func @scalar_region(%addr: i64) {
//     "tla.vector"() ({
//       %c = arith.constant 0 : i32
//       %v = arith.constant 1 : i32
//       %p = tla.inttoptr %addr : i64 -> !tla.ptr<i32, gm, 4>
//       tla.simt_atomic_cas %p, %c, %v : !tla.ptr<i32, gm, 4>, i32, i32 -> i32
//     }) : () -> ()
//     return
//   }
// }
// END_NON_SIMT

// f16/bf16 have no scalar CAS form.
// RUN: sed -n '/^\/\/ BEGIN_F16$/,/^\/\/ END_F16$/p' %s | sed '1d;$d;s|^// ||' > %t.F16.mlir && not %tla_compile %t.F16.mlir -o %t 2>&1 | %filecheck %s --check-prefix=ELEMENT
// RUN: sed -n '/^\/\/ BEGIN_BF16$/,/^\/\/ END_BF16$/p' %s | sed '1d;$d;s|^// ||' > %t.BF16.mlir && not %tla_compile %t.BF16.mlir -o %t 2>&1 | %filecheck %s --check-prefix=ELEMENT
// ELEMENT: error:
// ELEMENT-SAME: unsupported atomic cas element type '{{f16|bf16}}'
// BEGIN_F16
// module {
//   func.func @unsupported_f16(%addr: i64) {
//     "tla.vec.func"() ({
//       %c = arith.constant 0.000000e+00 : f16
//       %v = arith.constant 1.000000e+00 : f16
//       %p = tla.inttoptr %addr : i64 -> !tla.ptr<f16, gm, 2>
//       tla.simt_atomic_cas %p, %c, %v : !tla.ptr<f16, gm, 2>, f16, f16 -> f16
//     }) {mode = "simt", thread_block_dim = array<i64: 64, 1, 1>} : () -> ()
//     return
//   }
// }
// END_F16
// BEGIN_BF16
// module {
//   func.func @unsupported_bf16(%addr: i64) {
//     "tla.vec.func"() ({
//       %c = arith.constant 0.000000e+00 : bf16
//       %v = arith.constant 1.000000e+00 : bf16
//       %p = tla.inttoptr %addr : i64 -> !tla.ptr<bf16, gm, 2>
//       tla.simt_atomic_cas %p, %c, %v : !tla.ptr<bf16, gm, 2>, bf16, bf16 -> bf16
//     }) {mode = "simt", thread_block_dim = array<i64: 64, 1, 1>} : () -> ()
//     return
//   }
// }
// END_BF16

// 64-bit forms exist only for GM.
// RUN: sed -n '/^\/\/ BEGIN_UB64$/,/^\/\/ END_UB64$/p' %s | sed '1d;$d;s|^// ||' > %t.UB64.mlir && not %tla_compile %t.UB64.mlir -o %t 2>&1 | %filecheck %s --check-prefix=UB64
// UB64: error:
// UB64-SAME: 64-bit atomic cas is only supported on gm pointers
// BEGIN_UB64
// module {
//   func.func @i64_on_ub(%addr: i64) {
//     "tla.vec.func"() ({
//       %c = arith.constant 0 : i64
//       %v = arith.constant 1 : i64
//       %p = tla.inttoptr %addr : i64 -> !tla.ptr<i64, ub, 8>
//       tla.simt_atomic_cas %p, %c, %v : !tla.ptr<i64, ub, 8>, i64, i64 -> i64
//     }) {mode = "simt", thread_block_dim = array<i64: 64, 1, 1>} : () -> ()
//     return
//   }
// }
// END_UB64

// compare/value/result must all be the pointee type.
// RUN: sed -n '/^\/\/ BEGIN_COMPARE$/,/^\/\/ END_COMPARE$/p' %s | sed '1d;$d;s|^// ||' > %t.COMPARE.mlir && not %tla_compile %t.COMPARE.mlir -o %t 2>&1 | %filecheck %s --check-prefix=COMPARE
// COMPARE: error:
// COMPARE-SAME: compare type 'f32' must match the pointer's pointee type 'i32'
// BEGIN_COMPARE
// module {
//   func.func @compare_type_mismatch(%addr: i64) {
//     "tla.vec.func"() ({
//       %c = arith.constant 0.000000e+00 : f32
//       %v = arith.constant 1 : i32
//       %p = tla.inttoptr %addr : i64 -> !tla.ptr<i32, gm, 4>
//       tla.simt_atomic_cas %p, %c, %v : !tla.ptr<i32, gm, 4>, f32, i32 -> i32
//     }) {mode = "simt", thread_block_dim = array<i64: 64, 1, 1>} : () -> ()
//     return
//   }
// }
// END_COMPARE

// RUN: sed -n '/^\/\/ BEGIN_VALUE$/,/^\/\/ END_VALUE$/p' %s | sed '1d;$d;s|^// ||' > %t.VALUE.mlir && not %tla_compile %t.VALUE.mlir -o %t 2>&1 | %filecheck %s --check-prefix=VALUE
// VALUE: error:
// VALUE-SAME: value type 'f32' must match the pointer's pointee type 'i32'
// BEGIN_VALUE
// module {
//   func.func @value_type_mismatch(%addr: i64) {
//     "tla.vec.func"() ({
//       %c = arith.constant 0 : i32
//       %v = arith.constant 1.000000e+00 : f32
//       %p = tla.inttoptr %addr : i64 -> !tla.ptr<i32, gm, 4>
//       tla.simt_atomic_cas %p, %c, %v : !tla.ptr<i32, gm, 4>, i32, f32 -> i32
//     }) {mode = "simt", thread_block_dim = array<i64: 64, 1, 1>} : () -> ()
//     return
//   }
// }
// END_VALUE

// RUN: sed -n '/^\/\/ BEGIN_RESULT$/,/^\/\/ END_RESULT$/p' %s | sed '1d;$d;s|^// ||' > %t.RESULT.mlir && not %tla_compile %t.RESULT.mlir -o %t 2>&1 | %filecheck %s --check-prefix=RESULT
// RESULT: error:
// RESULT-SAME: result type 'f32' must match the pointer's pointee type 'i32'
// BEGIN_RESULT
// module {
//   func.func @result_type_mismatch(%addr: i64) {
//     "tla.vec.func"() ({
//       %c = arith.constant 0 : i32
//       %v = arith.constant 1 : i32
//       %p = tla.inttoptr %addr : i64 -> !tla.ptr<i32, gm, 4>
//       tla.simt_atomic_cas %p, %c, %v : !tla.ptr<i32, gm, 4>, i32, i32 -> f32
//     }) {mode = "simt", thread_block_dim = array<i64: 64, 1, 1>} : () -> ()
//     return
//   }
// }
// END_RESULT

// A pointer value cannot cross the region boundary: it must be built inside.
// RUN: sed -n '/^\/\/ BEGIN_POINTER$/,/^\/\/ END_POINTER$/p' %s | sed '1d;$d;s|^// ||' > %t.POINTER.mlir && not %tla_compile %t.POINTER.mlir -o %t 2>&1 | %filecheck %s --check-prefix=POINTER
// POINTER: error:
// POINTER-SAME: ptr must be built inside the SIMT region
// BEGIN_POINTER
// module {
//   func.func @captured_pointer(%p: !tla.ptr<i32, gm, 4>) {
//     "tla.vec.func"() ({
//       %c = arith.constant 0 : i32
//       %v = arith.constant 1 : i32
//       tla.simt_atomic_cas %p, %c, %v : !tla.ptr<i32, gm, 4>, i32, i32 -> i32
//     }) {mode = "simt", thread_block_dim = array<i64: 64, 1, 1>} : () -> ()
//     return
//   }
// }
// END_POINTER
