// RUN: %tla_compile %s -o - | %filecheck %s -D'$SUFFIX'=float_float -D'$TYPE'=f32 -D'$SUB'=0 -D'$PITCH'=1024
// RUN: sed 's/f32/i32/g' %s | %tla_compile - -o - | %filecheck %s -D'$SUFFIX'=int32_t_int32_t -D'$TYPE'=i32 -D'$SUB'=0 -D'$PITCH'=1024
// RUN: sed 's/NO_SPLIT_VEC_0/NO_SPLIT_VEC_1/g' %s | %tla_compile - -o - | %filecheck %s -D'$SUFFIX'=float_float -D'$TYPE'=f32 -D'$SUB'=1 -D'$PITCH'=1024
// RUN: sed -e 's/shape<64,64>/shape<48,64>/g' -e 's/shape<(16,4),(16,4)>/shape<(16,3),(16,4)>/g' -e 's/(1,1024)/(1,768)/g' %s | %tla_compile - -o - | %filecheck %s -D'$SUFFIX'=float_float -D'$TYPE'=f32 -D'$SUB'=0 -D'$PITCH'=768
// RUN: sed '/^!dst_layout\|%dst_stride/s/(1,1024)/(1,512)/g' %s | not %tla_compile - -o - 2>&1 | %filecheck %s --check-prefix=BAD-PITCH
// RUN: sed 's/ptr<f32, ub/ptr<f16, ub/g' %s | not %tla_compile - -o - 2>&1 | %filecheck %s --check-prefix=BAD-DTYPE

!src_layout = !tla.layout<!tla.shape<(16,4),(16,4)>, !tla.stride<(16,256),(1,1024)>, !tla.shape<64,64>, L0Clayout>
!dst_layout = !tla.layout<!tla.shape<(16,4),(16,4)>, !tla.stride<(16,256),(1,1024)>, !tla.shape<64,64>, L0Clayout>
!src = !tla.tensor<!src_layout, !tla.coord<0,0>, !tla.ptr<f32, l0c, 1024>>
!dst = !tla.tensor<!dst_layout, !tla.coord<0,0>, !tla.ptr<f32, ub, 256>>

module attributes {tla.module_exec_units = "cube"} {
  "tla.func"() ({
    %src_buf = tla.alloc_ptr{size_bytes = 16384} -> !tla.ptr<i8, l0c, 1024>
    %src_ptr = tla.recast_ptr %src_buf : !tla.ptr<i8, l0c, 1024> -> !tla.ptr<f32, l0c, 1024>
    %dst_buf = tla.alloc_ptr{size_bytes = 8192} -> !tla.ptr<i8, ub, 256>
    %dst_ptr = tla.recast_ptr %dst_buf : !tla.ptr<i8, ub, 256> -> !tla.ptr<f32, ub, 256>
    "tla.cube"() ({
      %coord = tla.make_coord -> !tla.coord<0,0>
      %src_shape = tla.make_shape -> !tla.shape<(16,4),(16,4)>
      %src_stride = tla.make_stride -> !tla.stride<(16,256),(1,1024)>
      %src_layout = tla.make_layout %src_shape, %src_stride : !tla.shape<(16,4),(16,4)>, !tla.stride<(16,256),(1,1024)> -> !src_layout
      %src = tla.make_tensor %src_ptr, %src_layout, %coord : !tla.ptr<f32, l0c, 1024>, !src_layout, !tla.coord<0,0> -> !src
      %dst_shape = tla.make_shape -> !tla.shape<(16,4),(16,4)>
      %dst_stride = tla.make_stride -> !tla.stride<(16,256),(1,1024)>
      %dst_layout = tla.make_layout %dst_shape, %dst_stride : !tla.shape<(16,4),(16,4)>, !tla.stride<(16,256),(1,1024)> -> !dst_layout
      %dst = tla.make_tensor %dst_ptr, %dst_layout, %coord : !tla.ptr<f32, ub, 256>, !dst_layout, !tla.coord<0,0> -> !dst
      %params = "tla.CopyL0C2DstParams"() <{unit_flag = 3 : i64, relu_enable = false, quant_mode = #tla.quant_mode<NO_QUANT>, l0c2ub_mode = #tla.l0c2ub_mode<NO_SPLIT_VEC_0>}> : () -> !tla.copy_l0c2dst_params
      "tla.copy"(%dst, %src, %params) : (!dst, !src, !tla.copy_l0c2dst_params) -> ()
    }) : () -> ()
    "tla.return"() : () -> ()
  }) {tla.exec_units = "cube", function_type = () -> (), sym_name = "no_split_nz"} : () -> ()
}

// CHECK: func.func private @copy_l0c_to_ub_L0Clayout_nosplit_[[$SUFFIX]]
// CHECK-SAME: hivm.func_core_type = #hivm.func_core_type<AIC>
// CHECK-SAME: llvm.emit_c_interface
// CHECK-LABEL: func.func @no_split_nz
// CHECK-DAG: %[[PITCH:.*]] = llvm.mlir.constant([[$PITCH]] : i64) : i64
// CHECK-DAG: %[[UNIT:.*]] = llvm.mlir.constant(3 : i8) : i8
// CHECK-DAG: %[[SUB:.*]] = llvm.mlir.constant([[$SUB]] : i8) : i8
// CHECK: call @copy_l0c_to_ub_L0Clayout_nosplit_[[$SUFFIX]]({{%[^,]+}}, {{%[^,]+}}, {{(%[^,]+, ){7}()}}%[[PITCH]], {{(%[^,]+, ){11}()}}%[[PITCH]], {{(%[^,]+, ){4}()}}%[[UNIT]], %[[SUB]])
// CHECK-SAME: memref<?x[[$TYPE]], strided<[?], offset: ?>, #hivm.address_space<cc>>, memref<?x[[$TYPE]], strided<[?], offset: ?>, #hivm.address_space<ub>>
// BAD-PITCH: NZ NO_SPLIT_VEC_0 requires compact, zero-coordinate L0Clayout tiles
// BAD-DTYPE: tla.copy descriptor/layout combination is unsupported
