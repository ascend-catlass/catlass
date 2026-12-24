// RUN: %tla_compile %s --emit=mlir --mlir-print-ir-after=tla-lower-ptr -o /dev/null 2>&1 | %filecheck %s --check-prefix=PTR
// RUN: %tla_compile %s --emit=mlir -o - | %filecheck %s --check-prefix=FINAL

// Scalar GM atomic_cas keeps its TLA op through tla-lower-ptr (!tla.ptr -> i64
// byte address) and lowers in tla-lower-scalar-ops to ALWAYS_INLINE AIC_OR_AIV
// bitcode helpers. Not Pure: repeated updates survive CSE.

// FINAL-DAG: func.func private @_mlir_ciface_tla_atomic_cas_u32(i64, i32, i32) -> i32 attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIC_OR_AIV>}
// FINAL-DAG: func.func private @_mlir_ciface_tla_atomic_cas_u64(i64, i64, i64) -> i64 attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIC_OR_AIV>}

// PTR-LABEL: func.func @cas_u32_cse
// PTR: tla.arch.atomic_cas {{.*}} : i64, ui32, ui32 -> ui32
// FINAL-LABEL: func.func @cas_u32_cse
// FINAL-COUNT-2: call @_mlir_ciface_tla_atomic_cas_u32({{.*}}) : (i64, i32, i32) -> i32
// FINAL-NOT: tla.arch.atomic_cas

// PTR-LABEL: func.func @cas_u64_offset_recast
// PTR: arith.constant 8 : i64
// PTR: arith.muli
// PTR: arith.addi
// PTR: tla.arch.atomic_cas {{.*}} : i64, ui64, ui64 -> ui64
// PTR-NOT: tla.ptr_add
// PTR-NOT: tla.recast_ptr
// FINAL-LABEL: func.func @cas_u64_offset_recast
// FINAL: call @_mlir_ciface_tla_atomic_cas_u64({{.*}}) : (i64, i64, i64) -> i64

// PTR-LABEL: func.func @cas_u32_loop
// PTR: scf.for {{.*}} iter_args({{.*}}) -> (i64)
// PTR: tla.arch.atomic_cas {{.*}} : i64, ui32, ui32 -> ui32
// FINAL-LABEL: func.func @cas_u32_loop
// FINAL: call @_mlir_ciface_tla_atomic_cas_u32({{.*}}) : (i64, i32, i32) -> i32

// FINAL-LABEL: func.func @cas_u32_cube
// FINAL-SAME: hivm.func_core_type = #hivm.func_core_type<AIC>
// FINAL: call @_mlir_ciface_tla_atomic_cas_u32({{.*}}) : (i64, i32, i32) -> i32

!gm_u32 = !tla.tensor<!tla.layout<!tla.shape<8>, !tla.stride<1>, !tla.shape<8>, RowMajor>, !tla.coord<0>, !tla.ptr<ui32, gm, 4>>
!gm_u32_a8 = !tla.tensor<!tla.layout<!tla.shape<8>, !tla.stride<1>, !tla.shape<8>, RowMajor>, !tla.coord<0>, !tla.ptr<ui32, gm, 8>>
!gm_u64 = !tla.tensor<!tla.layout<!tla.shape<8>, !tla.stride<1>, !tla.shape<8>, RowMajor>, !tla.coord<0>, !tla.ptr<ui64, gm, 8>>

module {
  func.func @cas_u32_cse(%m: memref<8xui32, #hivm.address_space<gm>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %d = tla.tensor_desc %m shape [%c1, %c8, %c1, %c1] stride [%c8, %c1, %c1, %c1] origin_shape [%c1, %c8] coord [%c0, %c0] : memref<8xui32, #hivm.address_space<gm>> -> !gm_u32
    "tla.vector"() ({
      %p = tla.tensor_ptr %d : !gm_u32 -> !tla.ptr<ui32, gm, 4>
      %zero_s = arith.constant 0 : i32
      %one_s = arith.constant 1 : i32
      %zero = builtin.unrealized_conversion_cast %zero_s : i32 to ui32
      %one = builtin.unrealized_conversion_cast %one_s : i32 to ui32
      %a = tla.arch.atomic_cas %p, %zero, %one : !tla.ptr<ui32, gm, 4>, ui32, ui32 -> ui32
      %b = tla.arch.atomic_cas %p, %zero, %one : !tla.ptr<ui32, gm, 4>, ui32, ui32 -> ui32
      tla.scalar_store %d[%c0], %a : !gm_u32, ui32
      tla.scalar_store %d[%c1], %b : !gm_u32, ui32
    }) : () -> ()
    return
  }

  func.func @cas_u64_offset_recast(
      %src_m: memref<8xui32, #hivm.address_space<gm>>,
      %out_m: memref<8xui64, #hivm.address_space<gm>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c8 = arith.constant 8 : index
    %src = tla.tensor_desc %src_m shape [%c1, %c8, %c1, %c1] stride [%c8, %c1, %c1, %c1] origin_shape [%c1, %c8] coord [%c0, %c0] : memref<8xui32, #hivm.address_space<gm>> -> !gm_u32_a8
    %out = tla.tensor_desc %out_m shape [%c1, %c8, %c1, %c1] stride [%c8, %c1, %c1, %c1] origin_shape [%c1, %c8] coord [%c0, %c0] : memref<8xui64, #hivm.address_space<gm>> -> !gm_u64
    "tla.vector"() ({
      %p32 = tla.tensor_ptr %src : !gm_u32_a8 -> !tla.ptr<ui32, gm, 8>
      %p64 = tla.recast_ptr %p32 : !tla.ptr<ui32, gm, 8> -> !tla.ptr<ui64, gm, 8>
      %p2 = tla.ptr_add %p64, %c2 : !tla.ptr<ui64, gm, 8>, index -> !tla.ptr<ui64, gm, 8>
      %zero_s = arith.constant 0 : i64
      %one_s = arith.constant 1 : i64
      %zero = builtin.unrealized_conversion_cast %zero_s : i64 to ui64
      %one = builtin.unrealized_conversion_cast %one_s : i64 to ui64
      %old = tla.arch.atomic_cas %p2, %zero, %one : !tla.ptr<ui64, gm, 8>, ui64, ui64 -> ui64
      tla.scalar_store %out[%c0], %old : !gm_u64, ui64
    }) : () -> ()
    return
  }

  func.func @cas_u32_loop(%m: memref<8xui32, #hivm.address_space<gm>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %d = tla.tensor_desc %m shape [%c1, %c8, %c1, %c1] stride [%c8, %c1, %c1, %c1] origin_shape [%c1, %c8] coord [%c0, %c0] : memref<8xui32, #hivm.address_space<gm>> -> !gm_u32
    "tla.vector"() ({
      %p0 = tla.tensor_ptr %d : !gm_u32 -> !tla.ptr<ui32, gm, 4>
      %zero_s = arith.constant 0 : i32
      %one_s = arith.constant 1 : i32
      %zero = builtin.unrealized_conversion_cast %zero_s : i32 to ui32
      %one = builtin.unrealized_conversion_cast %one_s : i32 to ui32
      scf.for %i = %c0 to %c4 step %c1 iter_args(%p = %p0) -> (!tla.ptr<ui32, gm, 4>) {
        %old = tla.arch.atomic_cas %p, %zero, %one : !tla.ptr<ui32, gm, 4>, ui32, ui32 -> ui32
        tla.scalar_store %d[%c0], %old : !gm_u32, ui32
        %next = tla.ptr_add %p, %c1 : !tla.ptr<ui32, gm, 4>, index -> !tla.ptr<ui32, gm, 4>
        scf.yield %next : !tla.ptr<ui32, gm, 4>
      }
    }) : () -> ()
    return
  }

  "tla.func"() ({
  ^bb0(%d: !gm_u32):
    "tla.cube"() ({
      %p = tla.tensor_ptr %d : !gm_u32 -> !tla.ptr<ui32, gm, 4>
      %zero_s = arith.constant 0 : i32
      %one_s = arith.constant 1 : i32
      %zero = builtin.unrealized_conversion_cast %zero_s : i32 to ui32
      %one = builtin.unrealized_conversion_cast %one_s : i32 to ui32
      %old = tla.arch.atomic_cas %p, %zero, %one : !tla.ptr<ui32, gm, 4>, ui32, ui32 -> ui32
      %c0 = arith.constant 0 : index
      tla.scalar_store %d[%c0], %old : !gm_u32, ui32
    }) : () -> ()
    "tla.return"() : () -> ()
  }) {function_type = (!gm_u32) -> (), sym_name = "cas_u32_cube"} : () -> ()
}
