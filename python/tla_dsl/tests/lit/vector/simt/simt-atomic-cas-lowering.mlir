// RUN: %tla_compile %s --mlir-print-ir-after=tla-vector-region-simt -o %t 2>&1 | %filecheck %s

// A per-thread atomic compare-and-swap lowers to
// llvm.hivm.atom.CAS.<G|S>.<type> at the address the caller computed. The
// pointer carries the element type and address space: gm picks G (1), ub picks
// S (6), and the pointee picks the type suffix (s32/u32/s64/u64/fp32).
// Unsigned integers carry their bits in the signless storage type the LLVM
// dialect uses, with bridges on the compare/value operands and the result.
//
// A !tla.ptr cannot cross the launch boundary, so the chain is rebuilt inside the
// outlined function from its root: a captured tensor (tensor_ptr) or a captured
// integer address (inttoptr), plus one byte offset per ptr_add between the root
// and the atomic.

!gm_i32 = !tla.tensor<!tla.layout<!tla.shape<16>, !tla.stride<1>, !tla.shape<16>, RowMajor>, !tla.coord<0>, !tla.ptr<i32, gm, 4>>
!gm_ui32 = !tla.tensor<!tla.layout<!tla.shape<16>, !tla.stride<1>, !tla.shape<16>, RowMajor>, !tla.coord<0>, !tla.ptr<ui32, gm, 4>>
!gm_i64 = !tla.tensor<!tla.layout<!tla.shape<16>, !tla.stride<1>, !tla.shape<16>, RowMajor>, !tla.coord<0>, !tla.ptr<i64, gm, 8>>
!gm_ui64 = !tla.tensor<!tla.layout<!tla.shape<16>, !tla.stride<1>, !tla.shape<16>, RowMajor>, !tla.coord<0>, !tla.ptr<ui64, gm, 8>>
!gm_f32 = !tla.tensor<!tla.layout<!tla.shape<16>, !tla.stride<1>, !tla.shape<16>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, gm, 4>>
!ub_f32 = !tla.tensor<!tla.layout<!tla.shape<16>, !tla.stride<1>, !tla.shape<16>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, ub, 4>>
!ub_i32 = !tla.tensor<!tla.layout<!tla.shape<16>, !tla.stride<1>, !tla.shape<16>, RowMajor>, !tla.coord<0>, !tla.ptr<i32, ub, 4>>

module {
  func.func @simt_atomic_cas(%gm_i32_memref: memref<16xi32, #hivm.address_space<gm>>,
                             %gm_ui32_memref: memref<16xui32, #hivm.address_space<gm>>,
                             %gm_i64_memref: memref<16xi64, #hivm.address_space<gm>>,
                             %gm_ui64_memref: memref<16xui64, #hivm.address_space<gm>>,
                             %gm_f32_memref: memref<16xf32, #hivm.address_space<gm>>,
                             %ub_f32_memref: memref<16xf32, #hivm.address_space<ub>>,
                             %ub_i32_memref: memref<16xi32, #hivm.address_space<ub>>,
                             %raw_addr: i64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %gm_i32 = tla.tensor_desc %gm_i32_memref shape [%c16, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c16, %c1] coord [%c0, %c0] : memref<16xi32, #hivm.address_space<gm>> -> !gm_i32
    %gm_ui32 = tla.tensor_desc %gm_ui32_memref shape [%c16, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c16, %c1] coord [%c0, %c0] : memref<16xui32, #hivm.address_space<gm>> -> !gm_ui32
    %gm_i64 = tla.tensor_desc %gm_i64_memref shape [%c16, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c16, %c1] coord [%c0, %c0] : memref<16xi64, #hivm.address_space<gm>> -> !gm_i64
    %gm_ui64 = tla.tensor_desc %gm_ui64_memref shape [%c16, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c16, %c1] coord [%c0, %c0] : memref<16xui64, #hivm.address_space<gm>> -> !gm_ui64
    %gm_f32 = tla.tensor_desc %gm_f32_memref shape [%c16, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c16, %c1] coord [%c0, %c0] : memref<16xf32, #hivm.address_space<gm>> -> !gm_f32
    %ub_f32 = tla.tensor_desc %ub_f32_memref shape [%c16, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c16, %c1] coord [%c0, %c0] : memref<16xf32, #hivm.address_space<ub>> -> !ub_f32
    %ub_i32 = tla.tensor_desc %ub_i32_memref shape [%c16, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c16, %c1] coord [%c0, %c0] : memref<16xi32, #hivm.address_space<ub>> -> !ub_i32
    "tla.vector"() ({
      "tla.vec.func"() ({
        %i = arith.constant 3 : index
        %p_i32 = tla.tensor_ptr %gm_i32 : !gm_i32 -> !tla.ptr<i32, gm, 4>
        %q_i32 = tla.ptr_add %p_i32, %i : !tla.ptr<i32, gm, 4>, index -> !tla.ptr<i32, gm, 4>
        %zero_i32 = arith.constant 0 : i32
        %one_i32 = arith.constant 1 : i32
        %old_i32 = tla.simt_atomic_cas %q_i32, %zero_i32, %one_i32 : !tla.ptr<i32, gm, 4>, i32, i32 -> i32
        %q_i32_2 = tla.ptr_add %p_i32, %i : !tla.ptr<i32, gm, 4>, index -> !tla.ptr<i32, gm, 4>
        tla.simt_atomic_cas %q_i32_2, %old_i32, %one_i32 : !tla.ptr<i32, gm, 4>, i32, i32 -> i32
        %p_ui32 = tla.tensor_ptr %gm_ui32 : !gm_ui32 -> !tla.ptr<ui32, gm, 4>
        %q_ui32 = tla.ptr_add %p_ui32, %i : !tla.ptr<ui32, gm, 4>, index -> !tla.ptr<ui32, gm, 4>
        %zero_ui32_bits = arith.constant 0 : i32
        %zero_ui32 = builtin.unrealized_conversion_cast %zero_ui32_bits : i32 to ui32
        %one_ui32_bits = arith.constant 1 : i32
        %one_ui32 = builtin.unrealized_conversion_cast %one_ui32_bits : i32 to ui32
        %old_ui32 = tla.simt_atomic_cas %q_ui32, %zero_ui32, %one_ui32 : !tla.ptr<ui32, gm, 4>, ui32, ui32 -> ui32
        tla.simt_store %gm_ui32[%c0], %old_ui32 : <!tla.layout<!tla.shape<16>, !tla.stride<1>, !tla.shape<16>, RowMajor>, !tla.coord<0>, !tla.ptr<ui32, gm, 4>>, ui32
        %p_i64 = tla.tensor_ptr %gm_i64 : !gm_i64 -> !tla.ptr<i64, gm, 8>
        %zero_i64 = arith.constant 0 : i64
        %one_i64 = arith.constant 1 : i64
        tla.simt_atomic_cas %p_i64, %zero_i64, %one_i64 : !tla.ptr<i64, gm, 8>, i64, i64 -> i64
        %p_ui64 = tla.tensor_ptr %gm_ui64 : !gm_ui64 -> !tla.ptr<ui64, gm, 8>
        %zero_ui64_bits = arith.constant 0 : i64
        %zero_ui64 = builtin.unrealized_conversion_cast %zero_ui64_bits : i64 to ui64
        %one_ui64_bits = arith.constant 1 : i64
        %one_ui64 = builtin.unrealized_conversion_cast %one_ui64_bits : i64 to ui64
        %old_ui64 = tla.simt_atomic_cas %p_ui64, %zero_ui64, %one_ui64 : !tla.ptr<ui64, gm, 8>, ui64, ui64 -> ui64
        tla.simt_store %gm_ui64[%c0], %old_ui64 : <!tla.layout<!tla.shape<16>, !tla.stride<1>, !tla.shape<16>, RowMajor>, !tla.coord<0>, !tla.ptr<ui64, gm, 8>>, ui64
        %p_f32 = tla.tensor_ptr %gm_f32 : !gm_f32 -> !tla.ptr<f32, gm, 4>
        %q_f32 = tla.ptr_add %p_f32, %i : !tla.ptr<f32, gm, 4>, index -> !tla.ptr<f32, gm, 4>
        %one_f32 = arith.constant 1.000000e+00 : f32
        %two_f32 = arith.constant 2.000000e+00 : f32
        tla.simt_atomic_cas %q_f32, %one_f32, %two_f32 : !tla.ptr<f32, gm, 4>, f32, f32 -> f32
        %p_ub_f32 = tla.tensor_ptr %ub_f32 : !ub_f32 -> !tla.ptr<f32, ub, 4>
        tla.simt_atomic_cas %p_ub_f32, %one_f32, %two_f32 : !tla.ptr<f32, ub, 4>, f32, f32 -> f32
        %p_ub_i32 = tla.tensor_ptr %ub_i32 : !ub_i32 -> !tla.ptr<i32, ub, 4>
        tla.simt_atomic_cas %p_ub_i32, %zero_i32, %one_i32 : !tla.ptr<i32, ub, 4>, i32, i32 -> i32
        // A pointer that does not come from a tensor keeps its integer root.
        %raw = tla.inttoptr %raw_addr : i64 -> !tla.ptr<i32, gm, 4>
        %raw_i = tla.ptr_add %raw, %i : !tla.ptr<i32, gm, 4>, index -> !tla.ptr<i32, gm, 4>
        tla.simt_atomic_cas %raw_i, %zero_i32, %one_i32 : !tla.ptr<i32, gm, 4>, i32, i32 -> i32
      }) {mode = "simt", thread_block_dim = array<i64: 64, 1, 1>} : () -> ()
    }) : () -> ()
    return
  }
}

// gm i32: G.s32 on the gm pointer. The second cas consumes the old value as an
// operand. The tensor's address arrives as a memref parameter and the element
// offset becomes a byte GEP.
// CHECK: memref.extract_aligned_pointer_as_index %{{.*}} : memref<16xi32, 1>
// CHECK: llvm.hivm.atom.CAS.G.s32
// CHECK-SAME: !llvm.ptr<1>
// CHECK: llvm.hivm.atom.CAS.G.s32

// ui32: G.u32 with the operands and result bridged between ui32 and i32.
// CHECK: builtin.unrealized_conversion_cast %{{.*}} : ui32 to i32
// CHECK: llvm.hivm.atom.CAS.G.u32
// CHECK: builtin.unrealized_conversion_cast %{{.*}} : i32 to ui32

// i64/u64: only the gm forms exist, with their own signed/unsigned suffixes.
// CHECK: llvm.hivm.atom.CAS.G.s64
// CHECK: builtin.unrealized_conversion_cast %{{.*}} : ui64 to i64
// CHECK: llvm.hivm.atom.CAS.G.u64
// CHECK: builtin.unrealized_conversion_cast %{{.*}} : i64 to ui64

// fp32 in gm: G.fp32.
// CHECK: llvm.hivm.atom.CAS.G.fp32

// ub picks the S address space (6) for both fp32 and i32.
// CHECK: llvm.hivm.atom.CAS.S.fp32
// CHECK-SAME: !llvm.ptr<6>
// CHECK: llvm.hivm.atom.CAS.S.s32
// CHECK-SAME: !llvm.ptr<6>

// A raw integer address is not captured as a tensor: the outlined function
// receives the i64 and rebuilds the pointer itself.
// CHECK: llvm.inttoptr %{{.*}} : i64 to !llvm.ptr<1>
// CHECK: llvm.hivm.atom.CAS.G.s32

// CHECK-NOT: tla.simt_atomic_cas
// CHECK-NOT: tla.tensor_ptr
// CHECK-NOT: tla.ptr_add
