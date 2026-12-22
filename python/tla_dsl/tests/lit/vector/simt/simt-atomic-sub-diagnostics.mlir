// One error case per invocation: the verifier checks ops in parallel and may
// stop emitting diagnostics after the first failure, so one invocation is not
// guaranteed to report every bad op. Each block is extracted into its own
// file and compiled separately, which keeps each CHECK deterministic.

// RUN: sed -n '/^\/\/ BEGIN_ELEMENT$/,/^\/\/ END_ELEMENT$/p' %s | sed '1d;$d;s|^// ||' > %t.ELEMENT.mlir && not %tla_compile %t.ELEMENT.mlir -o %t 2>&1 | %filecheck %s --check-prefix=ELEMENT
// ELEMENT: error:
// ELEMENT-SAME: unsupported atomic sub element type 'f64'
// BEGIN_ELEMENT
// module {
//   func.func @unsupported_element_type(%addr: i64) {
//     "tla.vec.func"() ({
//       %v = arith.constant 1.000000e+00 : f64
//       %p = tla.inttoptr %addr : i64 -> !tla.ptr<f64, gm, 8>
//       tla.simt_atomic_sub %p, %v : !tla.ptr<f64, gm, 8>, f64 -> f64
//     }) {mode = "simt", thread_block_dim = array<i64: 64, 1, 1>} : () -> ()
//     return
//   }
// }
// END_ELEMENT

// RUN: sed -n '/^\/\/ BEGIN_PACKED$/,/^\/\/ END_PACKED$/p' %s | sed '1d;$d;s|^// ||' > %t.PACKED.mlir && not %tla_compile %t.PACKED.mlir -o %t 2>&1 | %filecheck %s --check-prefix=PACKED
// PACKED: error:
// PACKED-SAME: op operand #1 must be TLA scalar SSA value type, but got '!tla.f4e1m2x2'
// BEGIN_PACKED
// module {
//   func.func @packed_x2(%addr: i64) {
//     "tla.vec.func"() ({
//       %v = builtin.unrealized_conversion_cast %addr : i64 to !tla.f4e1m2x2
//       %p = tla.inttoptr %addr : i64 -> !tla.ptr<!tla.f4e1m2x2, gm, 1>
//       tla.simt_atomic_sub %p, %v : !tla.ptr<!tla.f4e1m2x2, gm, 1>, !tla.f4e1m2x2 -> !tla.f4e1m2x2
//     }) {mode = "simt", thread_block_dim = array<i64: 64, 1, 1>} : () -> ()
//     return
//   }
// }
// END_PACKED

// RUN: sed -n '/^\/\/ BEGIN_UB64$/,/^\/\/ END_UB64$/p' %s | sed '1d;$d;s|^// ||' > %t.UB64.mlir && not %tla_compile %t.UB64.mlir -o %t 2>&1 | %filecheck %s --check-prefix=UB64
// UB64: error:
// UB64-SAME: 64-bit atomic sub is only supported on gm pointers
// BEGIN_UB64
// module {
//   func.func @i64_on_ub(%addr: i64) {
//     "tla.vec.func"() ({
//       %v = arith.constant 1 : i64
//       %p = tla.inttoptr %addr : i64 -> !tla.ptr<i64, ub, 8>
//       tla.simt_atomic_sub %p, %v : !tla.ptr<i64, ub, 8>, i64 -> i64
//     }) {mode = "simt", thread_block_dim = array<i64: 64, 1, 1>} : () -> ()
//     return
//   }
// }
// END_UB64

// RUN: sed -n '/^\/\/ BEGIN_VALUE$/,/^\/\/ END_VALUE$/p' %s | sed '1d;$d;s|^// ||' > %t.VALUE.mlir && not %tla_compile %t.VALUE.mlir -o %t 2>&1 | %filecheck %s --check-prefix=VALUE
// VALUE: error:
// VALUE-SAME: value type 'f32' must match the pointer's pointee type 'i32'
// BEGIN_VALUE
// module {
//   func.func @value_type_mismatch(%addr: i64) {
//     "tla.vec.func"() ({
//       %v = arith.constant 1.000000e+00 : f32
//       %p = tla.inttoptr %addr : i64 -> !tla.ptr<i32, gm, 4>
//       tla.simt_atomic_sub %p, %v : !tla.ptr<i32, gm, 4>, f32 -> f32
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
//       %v = arith.constant 1 : i32
//       %p = tla.inttoptr %addr : i64 -> !tla.ptr<i32, gm, 4>
//       tla.simt_atomic_sub %p, %v : !tla.ptr<i32, gm, 4>, i32 -> f32
//     }) {mode = "simt", thread_block_dim = array<i64: 64, 1, 1>} : () -> ()
//     return
//   }
// }
// END_RESULT

// RUN: sed -n '/^\/\/ BEGIN_OUTSIDE$/,/^\/\/ END_OUTSIDE$/p' %s | sed '1d;$d;s|^// ||' > %t.OUTSIDE.mlir && not %tla_compile %t.OUTSIDE.mlir -o %t 2>&1 | %filecheck %s --check-prefix=OUTSIDE
// OUTSIDE: error:
// OUTSIDE-SAME: 'tla.simt_atomic_sub' op must be nested inside a tla.vec.func with mode='simt'
// BEGIN_OUTSIDE
// module {
//   func.func @outside_simt_region(%addr: i64) {
//     %v = arith.constant 1 : i32
//     %p = tla.inttoptr %addr : i64 -> !tla.ptr<i32, gm, 4>
//     tla.simt_atomic_sub %p, %v : !tla.ptr<i32, gm, 4>, i32 -> i32
//     return
//   }
// }
// END_OUTSIDE

// RUN: sed -n '/^\/\/ BEGIN_PTR_OUTSIDE$/,/^\/\/ END_PTR_OUTSIDE$/p' %s | sed '1d;$d;s|^// ||' > %t.PTR_OUTSIDE.mlir && %tla_compile %t.PTR_OUTSIDE.mlir -o %t 2>&1 | %filecheck %s --check-prefix=PTR_OUTSIDE
// PTR_OUTSIDE: error:
// PTR_OUTSIDE-SAME: a SIMT tla.vec.func can only capture scalar runtime values, but this region reads one of type '!tla.ptr<i32, gm, 4>' computed outside it
// BEGIN_PTR_OUTSIDE
// module {
//   func.func @pointer_provenance(%a: i64, %b: i64, %cond: i1) {
//     "tla.vector"() ({
//       "tla.vec.func"() ({
//         %v = arith.constant 1 : i32
//         %p1 = tla.inttoptr %a : i64 -> !tla.ptr<i32, gm, 4>
//         %p2 = tla.inttoptr %b : i64 -> !tla.ptr<i32, gm, 4>
//         %sel = arith.select %cond, %p1, %p2 : !tla.ptr<i32, gm, 4>
//         tla.simt_atomic_sub %sel, %v : !tla.ptr<i32, gm, 4>, i32 -> i32
//       }) {mode = "simt", thread_block_dim = array<i64: 64, 1, 1>} : () -> ()
//     }) : () -> ()
//     return
//   }
// }
// END_PTR_OUTSIDE

// RUN: sed -n '/^\/\/ BEGIN_PTR_CHAIN_OUTSIDE$/,/^\/\/ END_PTR_CHAIN_OUTSIDE$/p' %s | sed '1d;$d;s|^// ||' > %t.PTR_CHAIN_OUTSIDE.mlir && not %tla_compile %t.PTR_CHAIN_OUTSIDE.mlir -o %t 2>&1 | %filecheck %s --check-prefix=PTR_CHAIN_OUTSIDE
// PTR_CHAIN_OUTSIDE: error:
// PTR_CHAIN_OUTSIDE-SAME: 'tla.simt_atomic_sub' op ptr must be built inside the SIMT region; a pointer value cannot be captured from outside it
// BEGIN_PTR_CHAIN_OUTSIDE
// !gm_i32 = !tla.tensor<!tla.layout<!tla.shape<16>, !tla.stride<1>, !tla.shape<16>, RowMajor>, !tla.coord<0>, !tla.ptr<i32, gm, 4>>
// module {
//   func.func @pointer_chain_built_outside(%gm_memref: memref<16xi32, #hivm.address_space<gm>>) {
//     %c0 = arith.constant 0 : index
//     %c1 = arith.constant 1 : index
//     %c16 = arith.constant 16 : index
//     %gm = tla.tensor_desc %gm_memref shape [%c16, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c16, %c1] coord [%c0, %c0] : memref<16xi32, #hivm.address_space<gm>> -> !gm_i32
//     "tla.vector"() ({
//       %p = tla.tensor_ptr %gm : !gm_i32 -> !tla.ptr<i32, gm, 4>
//       %q = tla.ptr_add %p, %c1 : !tla.ptr<i32, gm, 4>, index -> !tla.ptr<i32, gm, 4>
//       "tla.vec.func"() ({
//         %one = arith.constant 1 : i32
//         %old = tla.simt_atomic_sub %q, %one : !tla.ptr<i32, gm, 4>, i32 -> i32
//       }) {mode = "simt", thread_block_dim = array<i64: 32, 1, 1>} : () -> ()
//     }) : () -> ()
//     return
//   }
// }
// END_PTR_CHAIN_OUTSIDE

// RUN: sed -n '/^\/\/ BEGIN_PTR_ADD_OUTSIDE$/,/^\/\/ END_PTR_ADD_OUTSIDE$/p' %s | sed '1d;$d;s|^// ||' > %t.PTR_ADD_OUTSIDE.mlir && not %tla_compile %t.PTR_ADD_OUTSIDE.mlir -o %t 2>&1 | %filecheck %s --check-prefix=PTR_ADD_OUTSIDE
// PTR_ADD_OUTSIDE: error:
// PTR_ADD_OUTSIDE-SAME: 'tla.simt_atomic_sub' op ptr must be built inside the SIMT region; a pointer value cannot be captured from outside it
// BEGIN_PTR_ADD_OUTSIDE
// !gm_i32 = !tla.tensor<!tla.layout<!tla.shape<16>, !tla.stride<1>, !tla.shape<16>, RowMajor>, !tla.coord<0>, !tla.ptr<i32, gm, 4>>
// module {
//   func.func @offset_outside_pointer_inside(%gm_memref: memref<16xi32, #hivm.address_space<gm>>) {
//     %c0 = arith.constant 0 : index
//     %c1 = arith.constant 1 : index
//     %c16 = arith.constant 16 : index
//     %gm = tla.tensor_desc %gm_memref shape [%c16, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c16, %c1] coord [%c0, %c0] : memref<16xi32, #hivm.address_space<gm>> -> !gm_i32
//     "tla.vector"() ({
//       %p = tla.tensor_ptr %gm : !gm_i32 -> !tla.ptr<i32, gm, 4>
//       %q = tla.ptr_add %p, %c1 : !tla.ptr<i32, gm, 4>, index -> !tla.ptr<i32, gm, 4>
//       "tla.vec.func"() ({
//         %one = arith.constant 1 : i32
//         %r = tla.ptr_add %q, %c0 : !tla.ptr<i32, gm, 4>, index -> !tla.ptr<i32, gm, 4>
//         %old = tla.simt_atomic_sub %r, %one : !tla.ptr<i32, gm, 4>, i32 -> i32
//       }) {mode = "simt", thread_block_dim = array<i64: 32, 1, 1>} : () -> ()
//     }) : () -> ()
//     return
//   }
// }
// END_PTR_ADD_OUTSIDE

// RUN: sed -n '/^\/\/ BEGIN_RECAST_OUTSIDE$/,/^\/\/ END_RECAST_OUTSIDE$/p' %s | sed '1d;$d;s|^// ||' > %t.RECAST_OUTSIDE.mlir && not %tla_compile %t.RECAST_OUTSIDE.mlir -o %t 2>&1 | %filecheck %s --check-prefix=RECAST_OUTSIDE
// RECAST_OUTSIDE: error:
// RECAST_OUTSIDE-SAME: 'tla.simt_atomic_sub' op ptr must be built inside the SIMT region; a pointer value cannot be captured from outside it
// BEGIN_RECAST_OUTSIDE
// !gm_i32 = !tla.tensor<!tla.layout<!tla.shape<16>, !tla.stride<1>, !tla.shape<16>, RowMajor>, !tla.coord<0>, !tla.ptr<i32, gm, 4>>
// module {
//   func.func @recast_outside_pointer_inside(%gm_memref: memref<16xi32, #hivm.address_space<gm>>) {
//     %c0 = arith.constant 0 : index
//     %c1 = arith.constant 1 : index
//     %c16 = arith.constant 16 : index
//     %gm = tla.tensor_desc %gm_memref shape [%c16, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c16, %c1] coord [%c0, %c0] : memref<16xi32, #hivm.address_space<gm>> -> !gm_i32
//     "tla.vector"() ({
//       %p = tla.tensor_ptr %gm : !gm_i32 -> !tla.ptr<i32, gm, 4>
//       "tla.vec.func"() ({
//         %one = arith.constant 1.000000e+00 : f32
//         %r = tla.recast_ptr %p : !tla.ptr<i32, gm, 4> -> !tla.ptr<f32, gm, 4>
//         %old = tla.simt_atomic_sub %r, %one : !tla.ptr<f32, gm, 4>, f32 -> f32
//       }) {mode = "simt", thread_block_dim = array<i64: 32, 1, 1>} : () -> ()
//     }) : () -> ()
//     return
//   }
// }
// END_RECAST_OUTSIDE
