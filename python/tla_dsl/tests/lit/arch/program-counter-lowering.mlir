// RUN: split-file %s %t
// RUN: %tla_compile %t/aiv_loop.mlir -o - 2>&1 | %filecheck %s --check-prefix=AIV
// RUN: %tla_compile %t/aic.mlir -o - 2>&1 | %filecheck %s --check-prefix=AIC
// RUN: %tla_compile %t/top_mix.mlir -o - 2>&1 | %filecheck %s --check-prefix=TOPMIX

//--- aiv_loop.mlir
module {
  func.func @pc_aiv(%out: memref<8xi64, #hivm.address_space<gm>>, %n: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    "tla.vector"() ({
      %pc0 = tla.arch.get_program_counter -> i64
      %pc1 = tla.arch.get_program_counter -> i64
      memref.store %pc0, %out[%c0] : memref<8xi64, #hivm.address_space<gm>>
      memref.store %pc1, %out[%c1] : memref<8xi64, #hivm.address_space<gm>>
      scf.for %iv = %c1 to %n step %c1 {
        %pc_iter = tla.arch.get_program_counter -> i64
        memref.store %pc_iter, %out[%iv] : memref<8xi64, #hivm.address_space<gm>>
      }
    }) : () -> ()
    return
  }
}

// AIV: func.func private @_mlir_ciface_tla_get_program_counter_aiv() -> i64 attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>}
// AIV-LABEL: func.func @pc_aiv
// AIV-COUNT-2: call @_mlir_ciface_tla_get_program_counter_aiv() : () -> i64
// AIV: cf.cond_br
// AIV: call @_mlir_ciface_tla_get_program_counter_aiv() : () -> i64
// AIV: cf.br

//--- aic.mlir
module {
  func.func @pc_aic(%out: memref<4xi64, #hivm.address_space<gm>>) {
    "tla.cube"() ({
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %pc0 = tla.arch.get_program_counter -> i64
      %pc1 = tla.arch.get_program_counter -> i64
      memref.store %pc0, %out[%c0] : memref<4xi64, #hivm.address_space<gm>>
      memref.store %pc1, %out[%c1] : memref<4xi64, #hivm.address_space<gm>>
    }) : () -> ()
    return
  }
}

// AIC: func.func private @_mlir_ciface_tla_get_program_counter_aic() -> i64 attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIC>}
// AIC-LABEL: func.func @pc_aic
// AIC-COUNT-2: call @_mlir_ciface_tla_get_program_counter_aic() : () -> i64

//--- top_mix.mlir
module {
  func.func @pc_top_mix(%out_aiv: memref<4xi64, #hivm.address_space<gm>>, %out_aic: memref<4xi64, #hivm.address_space<gm>>) {
    %pc_top = tla.arch.get_program_counter -> i64
    "tla.vector"() ({
      %c0 = arith.constant 0 : index
      memref.store %pc_top, %out_aiv[%c0] : memref<4xi64, #hivm.address_space<gm>>
    }) : () -> ()
    "tla.cube"() ({
      %c0 = arith.constant 0 : index
      memref.store %pc_top, %out_aic[%c0] : memref<4xi64, #hivm.address_space<gm>>
    }) : () -> ()
    return
  }
}

// TOPMIX-LABEL: func.func @pc_top_mix_mix_aic
// TOPMIX: call @_mlir_ciface_tla_get_program_counter_aic() : () -> i64
// TOPMIX-LABEL: func.func @pc_top_mix_mix_aiv
// TOPMIX: call @_mlir_ciface_tla_get_program_counter_aiv() : () -> i64
