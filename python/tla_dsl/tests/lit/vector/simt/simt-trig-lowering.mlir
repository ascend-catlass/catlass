// RUN: %tla_compile %s --mlir-print-ir-after=tla-vector-region-simt -o %t 2>&1 | %filecheck %s

// Per-thread trigonometric ops lower to AIV bitcode helper calls inside the
// outlined SIMT function. f32 and bf16 share the f32 signature (bf16 promotes
// and rounds back), while f16 sin/cos call the half ABI helpers.

!f32_scalar = !tla.tensor<!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, gm, 4>>
!f16_scalar = !tla.tensor<!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<f16, gm, 2>>
!bf16_scalar = !tla.tensor<!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<bf16, gm, 2>>

module {
  func.func @simt_trig(
      %f32_mem: memref<1xf32, #hivm.address_space<gm>>,
      %f16_mem: memref<1xf16, #hivm.address_space<gm>>,
      %bf16_mem: memref<1xbf16, #hivm.address_space<gm>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %f32 = tla.tensor_desc %f32_mem shape [%c1, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c1, %c1] coord [%c0, %c0] : memref<1xf32, #hivm.address_space<gm>> -> !f32_scalar
    %f16 = tla.tensor_desc %f16_mem shape [%c1, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c1, %c1] coord [%c0, %c0] : memref<1xf16, #hivm.address_space<gm>> -> !f16_scalar
    %bf16 = tla.tensor_desc %bf16_mem shape [%c1, %c1, %c1, %c1] stride [%c1, %c1, %c1, %c1] origin_shape [%c1, %c1] coord [%c0, %c0] : memref<1xbf16, #hivm.address_space<gm>> -> !bf16_scalar
    "tla.vec.func"() ({
      %i = arith.constant 0 : index
      %x = tla.simt_load %f32[%i] : <!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, gm, 4>> -> f32
      %sn = tla.simt_sin %x : f32
      %cs = tla.simt_cos %sn : f32
      %tn = tla.simt_tan %cs : f32
      tla.simt_store %f32[%i], %tn : <!tla.layout<!tla.shape<1>, !tla.stride<1>, !tla.shape<1>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, gm, 4>>, f32
      %x16 = tla.simt_load %f16[%i] : !f16_scalar -> f16
      %s16 = tla.simt_sin %x16 : f16
      %c16 = tla.simt_cos %s16 : f16
      tla.simt_store %f16[%i], %c16 : !f16_scalar, f16
      %xbf = tla.simt_load %bf16[%i] : !bf16_scalar -> bf16
      %sbf = tla.simt_sin %xbf : bf16
      %cbf = tla.simt_cos %sbf : bf16
      tla.simt_store %bf16[%i], %cbf : !bf16_scalar, bf16
    }) {mode = "simt", thread_block_dim = array<i64: 1, 1, 1>} : () -> ()
    return
  }
}

// Helpers are declared once with the SIMT calling convention.
// CHECK-DAG: func.func private @_mlir_ciface_tla_simt_sin_f32(f32) -> f32 {{.*}}#hivm_regbaseintrins.simt_callable
// CHECK-DAG: func.func private @_mlir_ciface_tla_simt_cos_f32(f32) -> f32 {{.*}}#hivm_regbaseintrins.simt_callable
// CHECK-DAG: func.func private @_mlir_ciface_tla_simt_tan_f32(f32) -> f32 {{.*}}#hivm_regbaseintrins.simt_callable
// CHECK-DAG: func.func private @_mlir_ciface_tla_simt_sin_f16(f16) -> f16 {{.*}}#hivm_regbaseintrins.simt_callable
// CHECK-DAG: func.func private @_mlir_ciface_tla_simt_cos_f16(f16) -> f16 {{.*}}#hivm_regbaseintrins.simt_callable

// CHECK: hivm_regbaseintrins.intrins.launch_func @simt_trig_vf_simt
// CHECK-SAME: !llvm.ptr<1>, !llvm.ptr<1>, !llvm.ptr<1>
// CHECK: func.func @simt_trig_vf_simt
// CHECK-SAME: hivm_regbaseintrins.cconv = #hivm_regbaseintrins.simt_entry<1>

// f32 calls the f32 helpers directly.
// CHECK: memref.load
// CHECK: call @_mlir_ciface_tla_simt_sin_f32
// CHECK: call @_mlir_ciface_tla_simt_cos_f32
// CHECK: call @_mlir_ciface_tla_simt_tan_f32
// CHECK: memref.store
// f16 sin/cos call the half helpers directly.
// CHECK: memref.load
// CHECK: call @_mlir_ciface_tla_simt_sin_f16
// CHECK: call @_mlir_ciface_tla_simt_cos_f16
// CHECK: memref.store
// bf16 promotes to f32, calls the f32 helpers, and rounds back.
// CHECK: memref.load
// CHECK: llvm.fpext %{{.*}} : bf16 to f32
// CHECK: call @_mlir_ciface_tla_simt_sin_f32
// CHECK: llvm.fptrunc %{{.*}} : f32 to bf16
// CHECK: llvm.fpext %{{.*}} : bf16 to f32
// CHECK: call @_mlir_ciface_tla_simt_cos_f32
// CHECK: llvm.fptrunc %{{.*}} : f32 to bf16
// CHECK: memref.store

// CHECK-NOT: tla.simt_sin
// CHECK-NOT: tla.simt_cos
// CHECK-NOT: tla.simt_tan
// CHECK-NOT: tla.vec.func
