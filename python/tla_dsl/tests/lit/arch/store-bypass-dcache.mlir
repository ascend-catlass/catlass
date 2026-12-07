// RUN: %tla_compile %s -o - | %filecheck %s --implicit-check-not=tla.arch.store_bypass_dcache

module {
  tla.func @mixed_store(%ptr: !tla.ptr<i32, gm, 4>, %offset: index, %v8: i8, %v16: i16, %v32: i32, %v64: i64) {
    tla.cube {
      %dst = tla.ptr_add %ptr, %offset : !tla.ptr<i32, gm, 4>, index -> !tla.ptr<i32, gm, 4>
      %address = tla.ptrtoint %dst : !tla.ptr<i32, gm, 4> -> i64
      tla.arch.store_bypass_dcache %address, %v32 : i32
      tla.arch.store_bypass_dcache %address, %v8 : i8
      tla.arch.store_bypass_dcache %address, %v16 : i16
      tla.arch.store_bypass_dcache %address, %v64 : i64
    }
    "tla.vector"() ({
      %address = tla.ptrtoint %ptr : !tla.ptr<i32, gm, 4> -> i64
      tla.arch.store_bypass_dcache %address, %v8 : i8
      tla.arch.store_bypass_dcache %address, %v16 : i16
      tla.arch.store_bypass_dcache %address, %v32 : i32
      tla.arch.store_bypass_dcache %address, %v32 : i32
      tla.arch.store_bypass_dcache %address, %v64 : i64
    }) : () -> ()
    tla.return
  }
}

// CHECK-DAG: func.func private @_mlir_ciface_tla_store_bypass_dcache_i8(i64, i8) attributes {{.*}}hivm.func_core_type = #hivm.func_core_type<AIC_OR_AIV>
// CHECK-DAG: func.func private @_mlir_ciface_tla_store_bypass_dcache_i16(i64, i16) attributes {{.*}}hivm.func_core_type = #hivm.func_core_type<AIC_OR_AIV>
// CHECK-DAG: func.func private @_mlir_ciface_tla_store_bypass_dcache_i32(i64, i32) attributes {{.*}}hivm.func_core_type = #hivm.func_core_type<AIC_OR_AIV>
// CHECK-DAG: func.func private @_mlir_ciface_tla_store_bypass_dcache_i64(i64, i64) attributes {{.*}}hivm.func_core_type = #hivm.func_core_type<AIC_OR_AIV>
// CHECK-LABEL: func.func @mixed_store_mix_aic(
// CHECK: %[[ADDR:.*]] = llvm.add
// CHECK: call @_mlir_ciface_tla_store_bypass_dcache_i32(%[[ADDR]], {{.*}}) : (i64, i32) -> ()
// CHECK: call @_mlir_ciface_tla_store_bypass_dcache_i8(%[[ADDR]], {{.*}}) : (i64, i8) -> ()
// CHECK: call @_mlir_ciface_tla_store_bypass_dcache_i16(%[[ADDR]], {{.*}}) : (i64, i16) -> ()
// CHECK: call @_mlir_ciface_tla_store_bypass_dcache_i64(%[[ADDR]], {{.*}}) : (i64, i64) -> ()
// CHECK-LABEL: func.func @mixed_store_mix_aiv(
// CHECK: call @_mlir_ciface_tla_store_bypass_dcache_i8({{.*}}) : (i64, i8) -> ()
// CHECK: call @_mlir_ciface_tla_store_bypass_dcache_i16({{.*}}) : (i64, i16) -> ()
// CHECK-COUNT-2: call @_mlir_ciface_tla_store_bypass_dcache_i32({{.*}}) : (i64, i32) -> ()
// CHECK: call @_mlir_ciface_tla_store_bypass_dcache_i64({{.*}}) : (i64, i64) -> ()
