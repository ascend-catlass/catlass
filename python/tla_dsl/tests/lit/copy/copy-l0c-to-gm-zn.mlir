// L0C -> GM zN: the destination is a static fractal tile built over a linear GM
// kernel argument. f32 output rides the channel split (unit_flag = 0), 16-bit
// output may take relu, and both quant routes cover the 8-bit destinations.
//
// RUN: %tla_compile %s -o - | %filecheck %s
// RUN: sed 's/!tla.shape<64,64>/!tla.shape<64,60>/g' %s | not %tla_compile - -o - 2>&1 | %filecheck %s --check-prefix=BAD-N
// RUN: sed 's/unit_flag = 0 : i64/unit_flag = 3 : i64/' %s | not %tla_compile - -o - 2>&1 | %filecheck %s --check-prefix=BAD-UNIT
// RUN: sed 's/(8,128),(1,512)/(8,128),(1,1024)/g' %s | not %tla_compile - -o - 2>&1 | %filecheck %s --check-prefix=BAD-PITCH
// RUN: sed 's/!tla.ptr<i8, gm, 4>/!tla.ptr<!tla.hif8, gm, 1>/g' %s | not %tla_compile - -o - 2>&1 | %filecheck %s --check-prefix=BAD-DTYPE

!origin = !tla.shape<64,64>
!coord = !tla.coord<0,0>
!l0c_shape = !tla.shape<(16,4),(16,4)>
!l0c_stride = !tla.stride<(16,256),(1,1024)>
!l0c_layout = !tla.layout<!tla.shape<(16,4),(16,4)>, !tla.stride<(16,256),(1,1024)>, !tla.shape<64,64>, L0Clayout>
!l0c_f32 = !tla.tensor<!tla.layout<!tla.shape<(16,4),(16,4)>, !tla.stride<(16,256),(1,1024)>, !tla.shape<64,64>, L0Clayout>, !tla.coord<0,0>, !tla.ptr<f32, l0c, 1024>>
!l0c_i32 = !tla.tensor<!tla.layout<!tla.shape<(16,4),(16,4)>, !tla.stride<(16,256),(1,1024)>, !tla.shape<64,64>, L0Clayout>, !tla.coord<0,0>, !tla.ptr<i32, l0c, 1024>>
!zn_f32_shape = !tla.shape<(16,4),(8,8)>
!zn_f32_stride = !tla.stride<(8,128),(1,512)>
!zn_f32_layout = !tla.layout<!tla.shape<(16,4),(8,8)>, !tla.stride<(8,128),(1,512)>, !tla.shape<64,64>, zN>
!zn_f32 = !tla.tensor<!tla.layout<!tla.shape<(16,4),(8,8)>, !tla.stride<(8,128),(1,512)>, !tla.shape<64,64>, zN>, !tla.coord<0,0>, !tla.ptr<f32, gm, 4>>
!zn_f16_layout = !tla.layout<!tla.shape<(16,4),(16,4)>, !tla.stride<(16,256),(1,1024)>, !tla.shape<64,64>, zN>
!zn_f16 = !tla.tensor<!tla.layout<!tla.shape<(16,4),(16,4)>, !tla.stride<(16,256),(1,1024)>, !tla.shape<64,64>, zN>, !tla.coord<0,0>, !tla.ptr<f16, gm, 4>>
!zn_i8_shape = !tla.shape<(16,4),(32,2)>
!zn_i8_stride = !tla.stride<(32,512),(1,2048)>
!zn_i8_layout = !tla.layout<!tla.shape<(16,4),(32,2)>, !tla.stride<(32,512),(1,2048)>, !tla.shape<64,64>, zN>
!zn_i8 = !tla.tensor<!tla.layout<!tla.shape<(16,4),(32,2)>, !tla.stride<(32,512),(1,2048)>, !tla.shape<64,64>, zN>, !tla.coord<0,0>, !tla.ptr<i8, gm, 4>>
!zn_u8 = !tla.tensor<!tla.layout<!tla.shape<(16,4),(32,2)>, !tla.stride<(32,512),(1,2048)>, !tla.shape<64,64>, zN>, !tla.coord<0,0>, !tla.ptr<ui8, gm, 4>>
!gm_f32 = !tla.tensor<!tla.layout<!tla.shape<2048>, !tla.stride<1>, !tla.shape<2048>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, gm, 4>>
!gm_f16 = !tla.tensor<!tla.layout<!tla.shape<2048>, !tla.stride<1>, !tla.shape<2048>, RowMajor>, !tla.coord<0>, !tla.ptr<f16, gm, 4>>
!gm_i8 = !tla.tensor<!tla.layout<!tla.shape<4096>, !tla.stride<1>, !tla.shape<4096>, RowMajor>, !tla.coord<0>, !tla.ptr<i8, gm, 4>>
!gm_u8 = !tla.tensor<!tla.layout<!tla.shape<4096>, !tla.stride<1>, !tla.shape<4096>, RowMajor>, !tla.coord<0>, !tla.ptr<ui8, gm, 4>>
!quant = !tla.tensor<!tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, VectorLayout>, !tla.coord<0>, !tla.ptr<ui64, l1, 32>>

module attributes {tla.module_exec_units = "cube"} {
  "tla.func"() ({
  ^bb0(%out: !gm_f32):
    %dst_ptr = tla.tensor_ptr %out : !gm_f32 -> !tla.ptr<f32, gm, 4>
    %buf = tla.alloc_ptr{size_bytes = 16384} -> !tla.ptr<i8, l0c, 1024>
    %ptr = tla.recast_ptr %buf : !tla.ptr<i8, l0c, 1024> -> !tla.ptr<f32, l0c, 1024>
    "tla.cube"() ({
      %coord = tla.make_coord -> !coord
      %origin = tla.make_shape -> !origin
      %src_shape = tla.make_shape -> !l0c_shape
      %src_stride = tla.make_stride -> !l0c_stride
      %src_layout = tla.make_layout %src_shape, %src_stride origin %origin {layoutTag = #tla.layout_tag<L0Clayout>} : !l0c_shape, !l0c_stride origin !origin -> !l0c_layout
      %src = tla.make_tensor %ptr, %src_layout, %coord : !tla.ptr<f32, l0c, 1024>, !l0c_layout, !coord -> !l0c_f32
      %dst_shape = tla.make_shape -> !zn_f32_shape
      %dst_stride = tla.make_stride -> !zn_f32_stride
      %dst_layout = tla.make_layout %dst_shape, %dst_stride origin %origin {layoutTag = #tla.layout_tag<zN>} : !zn_f32_shape, !zn_f32_stride origin !origin -> !zn_f32_layout
      %dst = tla.make_tensor %dst_ptr, %dst_layout, %coord : !tla.ptr<f32, gm, 4>, !zn_f32_layout, !coord -> !zn_f32
      %params = "tla.CopyL0C2DstParams"() <{unit_flag = 0 : i64, relu_enable = false, quant_mode = #tla.quant_mode<NO_QUANT>, l0c2ub_mode = #tla.l0c2ub_mode<NO_SPLIT_VEC_0>}> : () -> !tla.copy_l0c2dst_params
      "tla.copy"(%dst, %src, %params) : (!zn_f32, !l0c_f32, !tla.copy_l0c2dst_params) -> ()
    }) : () -> ()
    "tla.return"() : () -> ()
  }) {tla.exec_units = "cube", function_type = (!gm_f32) -> (), sym_name = "zn_f32"} : () -> ()

  "tla.func"() ({
  ^bb0(%out: !gm_f16):
    %dst_ptr = tla.tensor_ptr %out : !gm_f16 -> !tla.ptr<f16, gm, 4>
    %buf = tla.alloc_ptr{size_bytes = 16384} -> !tla.ptr<i8, l0c, 1024>
    %ptr = tla.recast_ptr %buf : !tla.ptr<i8, l0c, 1024> -> !tla.ptr<f32, l0c, 1024>
    "tla.cube"() ({
      %coord = tla.make_coord -> !coord
      %origin = tla.make_shape -> !origin
      %src_shape = tla.make_shape -> !l0c_shape
      %src_stride = tla.make_stride -> !l0c_stride
      %src_layout = tla.make_layout %src_shape, %src_stride origin %origin {layoutTag = #tla.layout_tag<L0Clayout>} : !l0c_shape, !l0c_stride origin !origin -> !l0c_layout
      %src = tla.make_tensor %ptr, %src_layout, %coord : !tla.ptr<f32, l0c, 1024>, !l0c_layout, !coord -> !l0c_f32
      %dst_layout = tla.make_layout %src_shape, %src_stride origin %origin {layoutTag = #tla.layout_tag<zN>} : !l0c_shape, !l0c_stride origin !origin -> !zn_f16_layout
      %dst = tla.make_tensor %dst_ptr, %dst_layout, %coord : !tla.ptr<f16, gm, 4>, !zn_f16_layout, !coord -> !zn_f16
      %params = "tla.CopyL0C2DstParams"() <{unit_flag = 3 : i64, relu_enable = true, quant_mode = #tla.quant_mode<NO_QUANT>, l0c2ub_mode = #tla.l0c2ub_mode<NO_SPLIT_VEC_0>}> : () -> !tla.copy_l0c2dst_params
      "tla.copy"(%dst, %src, %params) : (!zn_f16, !l0c_f32, !tla.copy_l0c2dst_params) -> ()
    }) : () -> ()
    "tla.return"() : () -> ()
  }) {tla.exec_units = "cube", function_type = (!gm_f16) -> (), sym_name = "zn_f16_relu"} : () -> ()

  "tla.func"() ({
  ^bb0(%out: !gm_u8):
    %dst_ptr = tla.tensor_ptr %out : !gm_u8 -> !tla.ptr<ui8, gm, 4>
    %buf = tla.alloc_ptr{size_bytes = 16384} -> !tla.ptr<i8, l0c, 1024>
    %ptr = tla.recast_ptr %buf : !tla.ptr<i8, l0c, 1024> -> !tla.ptr<i32, l0c, 1024>
    %scale = arith.constant 5.000000e-01 : f32
    %off = arith.constant -3 : i32
    "tla.cube"() ({
      %coord = tla.make_coord -> !coord
      %origin = tla.make_shape -> !origin
      %src_shape = tla.make_shape -> !l0c_shape
      %src_stride = tla.make_stride -> !l0c_stride
      %src_layout = tla.make_layout %src_shape, %src_stride origin %origin {layoutTag = #tla.layout_tag<L0Clayout>} : !l0c_shape, !l0c_stride origin !origin -> !l0c_layout
      %src = tla.make_tensor %ptr, %src_layout, %coord : !tla.ptr<i32, l0c, 1024>, !l0c_layout, !coord -> !l0c_i32
      %dst_shape = tla.make_shape -> !zn_i8_shape
      %dst_stride = tla.make_stride -> !zn_i8_stride
      %dst_layout = tla.make_layout %dst_shape, %dst_stride origin %origin {layoutTag = #tla.layout_tag<zN>} : !zn_i8_shape, !zn_i8_stride origin !origin -> !zn_i8_layout
      %dst = tla.make_tensor %dst_ptr, %dst_layout, %coord : !tla.ptr<ui8, gm, 4>, !zn_i8_layout, !coord -> !zn_u8
      %params = "tla.CopyL0C2DstParams"(%scale, %off) <{unit_flag = 3 : i64, relu_enable = true, quant_mode = #tla.quant_mode<PER_TENSOR>, l0c2ub_mode = #tla.l0c2ub_mode<NO_SPLIT_VEC_0>, operandSegmentSizes = array<i32: 1, 1, 0>}> : (f32, i32) -> !tla.copy_l0c2dst_params
      "tla.copy"(%dst, %src, %params) : (!zn_u8, !l0c_i32, !tla.copy_l0c2dst_params) -> ()
    }) : () -> ()
    "tla.return"() : () -> ()
  }) {tla.exec_units = "cube", function_type = (!gm_u8) -> (), sym_name = "zn_i32_u8"} : () -> ()

  "tla.func"() ({
  ^bb0(%out: !gm_i8):
    %dst_ptr = tla.tensor_ptr %out : !gm_i8 -> !tla.ptr<i8, gm, 4>
    %buf = tla.alloc_ptr{size_bytes = 16384} -> !tla.ptr<i8, l0c, 1024>
    %ptr = tla.recast_ptr %buf : !tla.ptr<i8, l0c, 1024> -> !tla.ptr<f32, l0c, 1024>
    %scale = arith.constant 2.500000e+00 : f32
    "tla.cube"() ({
      %coord = tla.make_coord -> !coord
      %origin = tla.make_shape -> !origin
      %src_shape = tla.make_shape -> !l0c_shape
      %src_stride = tla.make_stride -> !l0c_stride
      %src_layout = tla.make_layout %src_shape, %src_stride origin %origin {layoutTag = #tla.layout_tag<L0Clayout>} : !l0c_shape, !l0c_stride origin !origin -> !l0c_layout
      %src = tla.make_tensor %ptr, %src_layout, %coord : !tla.ptr<f32, l0c, 1024>, !l0c_layout, !coord -> !l0c_f32
      %dst_shape = tla.make_shape -> !zn_i8_shape
      %dst_stride = tla.make_stride -> !zn_i8_stride
      %dst_layout = tla.make_layout %dst_shape, %dst_stride origin %origin {layoutTag = #tla.layout_tag<zN>} : !zn_i8_shape, !zn_i8_stride origin !origin -> !zn_i8_layout
      %dst = tla.make_tensor %dst_ptr, %dst_layout, %coord : !tla.ptr<i8, gm, 4>, !zn_i8_layout, !coord -> !zn_i8
      %params = "tla.CopyL0C2DstParams"(%scale) <{unit_flag = 3 : i64, relu_enable = false, quant_mode = #tla.quant_mode<PER_TENSOR>, l0c2ub_mode = #tla.l0c2ub_mode<NO_SPLIT_VEC_0>, operandSegmentSizes = array<i32: 1, 0, 0>}> : (f32) -> !tla.copy_l0c2dst_params
      "tla.copy"(%dst, %src, %params) : (!zn_i8, !l0c_f32, !tla.copy_l0c2dst_params) -> ()
    }) : () -> ()
    "tla.return"() : () -> ()
  }) {tla.exec_units = "cube", function_type = (!gm_i8) -> (), sym_name = "zn_pertensor_i8"} : () -> ()

  "tla.func"() ({
  ^bb0(%out: !gm_i8):
    %dst_ptr = tla.tensor_ptr %out : !gm_i8 -> !tla.ptr<i8, gm, 4>
    %buf = tla.alloc_ptr{size_bytes = 16384} -> !tla.ptr<i8, l0c, 1024>
    %ptr = tla.recast_ptr %buf : !tla.ptr<i8, l0c, 1024> -> !tla.ptr<f32, l0c, 1024>
    %qbuf = tla.alloc_ptr{size_bytes = 512} -> !tla.ptr<i8, l1, 32>
    %qptr = tla.recast_ptr %qbuf : !tla.ptr<i8, l1, 32> -> !tla.ptr<ui64, l1, 32>
    "tla.cube"() ({
      %coord = tla.make_coord -> !coord
      %origin = tla.make_shape -> !origin
      %src_shape = tla.make_shape -> !l0c_shape
      %src_stride = tla.make_stride -> !l0c_stride
      %src_layout = tla.make_layout %src_shape, %src_stride origin %origin {layoutTag = #tla.layout_tag<L0Clayout>} : !l0c_shape, !l0c_stride origin !origin -> !l0c_layout
      %src = tla.make_tensor %ptr, %src_layout, %coord : !tla.ptr<f32, l0c, 1024>, !l0c_layout, !coord -> !l0c_f32
      %dst_shape = tla.make_shape -> !zn_i8_shape
      %dst_stride = tla.make_stride -> !zn_i8_stride
      %dst_layout = tla.make_layout %dst_shape, %dst_stride origin %origin {layoutTag = #tla.layout_tag<zN>} : !zn_i8_shape, !zn_i8_stride origin !origin -> !zn_i8_layout
      %dst = tla.make_tensor %dst_ptr, %dst_layout, %coord : !tla.ptr<i8, gm, 4>, !zn_i8_layout, !coord -> !zn_i8
      %qshape = tla.make_shape -> !tla.shape<64>
      %qstride = tla.make_stride -> !tla.stride<1>
      %qlayout = tla.make_layout %qshape, %qstride : !tla.shape<64>, !tla.stride<1> -> !tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, VectorLayout>
      %qcoord = tla.make_coord -> !tla.coord<0>
      %quant = tla.make_tensor %qptr, %qlayout, %qcoord : !tla.ptr<ui64, l1, 32>, !tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, VectorLayout>, !tla.coord<0> -> !quant
      %params = "tla.CopyL0C2DstParams"(%quant) <{unit_flag = 3 : i64, relu_enable = false, quant_mode = #tla.quant_mode<PER_CHANNEL>, l0c2ub_mode = #tla.l0c2ub_mode<NO_SPLIT_VEC_0>, operandSegmentSizes = array<i32: 0, 0, 1>}> : (!quant) -> !tla.copy_l0c2dst_params
      "tla.copy"(%dst, %src, %params) : (!zn_i8, !l0c_f32, !tla.copy_l0c2dst_params) -> ()
    }) : () -> ()
    "tla.return"() : () -> ()
  }) {tla.exec_units = "cube", function_type = (!gm_i8) -> (), sym_name = "zn_perchannel_i8"} : () -> ()
}

// CHECK-DAG: func.func private @copy_l0c_to_gm_zN_float_float({{.*}}) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIC>
// CHECK-DAG: func.func private @copy_l0c_to_gm_zN_relu_float_half
// CHECK-DAG: func.func private @copy_l0c_to_gm_zN_pertensor_float_int8_t
// CHECK-DAG: func.func private @copy_l0c_to_gm_zN_pertensor_relu_int32_t_uint8_t
// CHECK-DAG: func.func private @copy_l0c_to_gm_zN_perchannel_float_int8_t
// CHECK-LABEL: func.func @zn_f32
// CHECK: call @copy_l0c_to_gm_zN_float_float(
// CHECK-LABEL: func.func @zn_f16_relu
// CHECK: call @copy_l0c_to_gm_zN_relu_float_half(
// CHECK-LABEL: func.func @zn_i32_u8
// CHECK: call @copy_l0c_to_gm_zN_pertensor_relu_int32_t_uint8_t(
// CHECK-LABEL: func.func @zn_pertensor_i8
// CHECK: call @copy_l0c_to_gm_zN_pertensor_float_int8_t(
// CHECK-LABEL: func.func @zn_perchannel_i8
// CHECK: call @copy_l0c_to_gm_zN_perchannel_float_int8_t(
// CHECK-NOT: "tla.copy"
// BAD-N: L0C to GM zN requires static source extents
// BAD-UNIT: L0C to GM zN f32 output uses the channel split and requires unit_flag = 0
// BAD-PITCH: L0C to GM zN requires compact, zero-coordinate source and destination tiles
// BAD-DTYPE: L0C to GM zN requires an f32, f16, bf16, i8 or u8 destination
