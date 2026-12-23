// RUN: %tla_compile %s --mlir-print-ir-after=tla-vector-region-simt -o %t 2>&1 | %filecheck %s

// Per-thread hyperbolic ops lower to f32 AIV bitcode helper calls inside the
// outlined SIMT function.

!f32_scalar = !tla.tensor<!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, gm, 4>>

module {
  func.func @simt_hyperbolic(
      %f32_mem: memref<1xf32, #hivm.address_space<gm>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %f32 = tla.tensor_desc %f32_mem shape [%c1, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c1, %c1] coord [%c0, %c0] : memref<1xf32, #hivm.address_space<gm>> -> !f32_scalar
    "tla.vec.func"() ({
      %i = arith.constant 0 : index
      %x = tla.simt_load %f32[%i] : <!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, gm, 4>> -> f32
      %sh = tla.simt_sinh %x : f32
      %ch = tla.simt_cosh %sh : f32
      %th = tla.simt_tanh %ch : f32
      tla.simt_store %f32[%i], %th : <!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, gm, 4>>, f32
    }) {mode = "simt", thread_block_dim = array<i64: 1, 1, 1>} : () -> ()
    return
  }
}

// Helpers are declared once with the SIMT calling convention.
// CHECK-DAG: func.func private @_mlir_ciface_tla_simt_sinh_f32(f32) -> f32 {{.*}}#hivm_regbaseintrins.simt_callable
// CHECK-DAG: func.func private @_mlir_ciface_tla_simt_cosh_f32(f32) -> f32 {{.*}}#hivm_regbaseintrins.simt_callable
// CHECK-DAG: func.func private @_mlir_ciface_tla_simt_tanh_f32(f32) -> f32 {{.*}}#hivm_regbaseintrins.simt_callable

// CHECK: hivm_regbaseintrins.intrins.launch_func @simt_hyperbolic_vf_simt
// CHECK-SAME: !llvm.ptr<1>
// CHECK: func.func @simt_hyperbolic_vf_simt
// CHECK-SAME: hivm_regbaseintrins.cconv = #hivm_regbaseintrins.simt_entry<1>

// CHECK: memref.load
// CHECK: call @_mlir_ciface_tla_simt_sinh_f32
// CHECK: call @_mlir_ciface_tla_simt_cosh_f32
// CHECK: call @_mlir_ciface_tla_simt_tanh_f32
// CHECK: memref.store

// CHECK-NOT: tla.simt_sinh
// CHECK-NOT: tla.simt_cosh
// CHECK-NOT: tla.simt_tanh
// CHECK-NOT: tla.vec.func
