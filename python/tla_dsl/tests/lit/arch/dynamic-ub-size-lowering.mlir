// RUN: split-file %s %t
// RUN: %tla_compile %t/no_dyn_region.mlir --mlir-print-ir-after=tla-lower-ptr -o /dev/null 2>&1 | %filecheck %s --check-prefix=NODYN
// RUN: %tla_compile %t/with_dyn_region.mlir --mlir-print-ir-after=tla-lower-ptr -o /dev/null 2>&1 | %filecheck %s --check-prefix=WITHDYN
// RUN: %tla_compile %t/mix_dyn_region.mlir --mlir-print-ir-after=tla-split-mixed-func -o /dev/null 2>&1 | %filecheck %s --check-prefix=MIXDYN
// RUN: %tla_compile %t/simt_and_simd.mlir -o - 2>&1 | %filecheck %s --check-prefix=REGIONS

//--- no_dyn_region.mlir
module {
  func.func @ub_no_dyn(%out: memref<8xi32, #hivm.address_space<gm>>) {
    %c0 = arith.constant 0 : index
    "tla.vector"() ({
      %sz = tla.arch.dynamic_ub_size -> i32
      memref.store %sz, %out[%c0] : memref<8xi32, #hivm.address_space<gm>>
    }) : () -> ()
    return
  }
}

// NODYN-LABEL: func.func @ub_no_dyn(%arg0: memref<8xi32, #hivm.address_space<gm>>)
// NODYN-NOT: tla.dynamic_ub_size
// NODYN-NOT: tla.arch.dynamic_ub_size
// NODYN: %[[ZERO:.*]] = arith.constant 0 : i32
// NODYN: memref.store %[[ZERO]], %arg0

//--- with_dyn_region.mlir
module {
  func.func @ub_with_dyn(%out: memref<8xi32, #hivm.address_space<gm>>, %n: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %base = tla.dynamic_ub_base -> !tla.ptr<i32, ub, 256>
    "tla.vector"() ({
      %sz0 = tla.arch.dynamic_ub_size -> i32
      memref.store %sz0, %out[%c0] : memref<8xi32, #hivm.address_space<gm>>
      scf.for %iv = %c1 to %n step %c1 {
        %sz1 = tla.arch.dynamic_ub_size -> i32
        memref.store %sz1, %out[%iv] : memref<8xi32, #hivm.address_space<gm>>
      }
    }) : () -> ()
    return
  }
}

// WITHDYN-LABEL: func.func @ub_with_dyn(%arg0: memref<8xi32, #hivm.address_space<gm>>, %arg1: index, %arg2: i64 {tla.dynamic_ub_size})
// WITHDYN: %[[SZ:.*]] = arith.trunci %arg2 : i64 to i32
// WITHDYN-NOT: tla.arch.dynamic_ub_size
// WITHDYN: memref.store %[[SZ]], %arg0
// WITHDYN: scf.for
// WITHDYN: memref.store %[[SZ]], %arg0

//--- mix_dyn_region.mlir
module {
  tla.func @ub_mix(%out_aiv: memref<4xi32, #hivm.address_space<gm>>, %out_aic: memref<4xi32, #hivm.address_space<gm>>) {
    %c0 = arith.constant 0 : index
    %base = tla.dynamic_ub_base -> !tla.ptr<i32, ub, 256>
    "tla.vector"() ({
      %sz = tla.arch.dynamic_ub_size -> i32
      memref.store %sz, %out_aiv[%c0] : memref<4xi32, #hivm.address_space<gm>>
    }) : () -> ()
    "tla.cube"() ({
      %sz = tla.arch.dynamic_ub_size -> i32
      memref.store %sz, %out_aic[%c0] : memref<4xi32, #hivm.address_space<gm>>
    }) : () -> ()
    tla.return
  }
}

// MIXDYN-LABEL: func.func @ub_mix_mix_aic(%arg0: memref<4xi32, #hivm.address_space<gm>>, %arg1: memref<4xi32, #hivm.address_space<gm>>, %arg2: i64 {tla.dynamic_ub_size})
// MIXDYN: %[[AIC_SZ:.*]] = arith.trunci %arg2 : i64 to i32
// MIXDYN: memref.store %[[AIC_SZ]], %arg1
// MIXDYN-LABEL: func.func @ub_mix_mix_aiv(%arg0: memref<4xi32, #hivm.address_space<gm>>, %arg1: memref<4xi32, #hivm.address_space<gm>>, %arg2: i64 {tla.dynamic_ub_size})
// MIXDYN: %[[AIV_SZ:.*]] = arith.trunci %arg2 : i64 to i32
// MIXDYN: memref.store %[[AIV_SZ]], %arg0

//--- simt_and_simd.mlir
module {
  tla.func @ub_regions(%out: memref<4xi32, #hivm.address_space<gm>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %base = tla.dynamic_ub_base -> !tla.ptr<i32, ub, 256>
    "tla.vector"() ({
      "tla.vec.func"() ({
        %sz = tla.arch.dynamic_ub_size -> i32
        %doubled = arith.addi %sz, %sz : i32
      }) {mode = "simt", thread_block_dim = array<i64: 32, 1, 1>} : () -> ()
      %sz_outer = tla.arch.dynamic_ub_size -> i32
      memref.store %sz_outer, %out[%c1] : memref<4xi32, #hivm.address_space<gm>>
    }) : () -> ()
    tla.return
  }
}

// REGIONS-LABEL: func.func @ub_regions(%arg0: memref<4xi32, #hivm.address_space<gm>>, %arg1: i64 {tla.dynamic_ub_size})
// REGIONS-NOT: tla.arch.dynamic_ub_size
// REGIONS: llvm.trunc %arg1 : i64 to i32
