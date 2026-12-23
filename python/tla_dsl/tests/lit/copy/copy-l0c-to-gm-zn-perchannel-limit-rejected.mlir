// Per-channel quant on L0C -> GM zN is limited to N <= 512: the dequant path
// faults on the device above that width.
//
// RUN: not %tla_compile %s -o - 2>&1 | %filecheck %s --check-prefix=BAD-CHANNEL

!gm_i8 = !tla.tensor<!tla.layout<!tla.shape<8704>, !tla.stride<1>, !tla.shape<8704>, RowMajor>, !tla.coord<0>, !tla.ptr<i8, gm, 4>>
!src_layout = !tla.layout<!tla.shape<(16,4),(16,34)>, !tla.stride<(16,256),(1,1024)>, !tla.shape<64,544>, L0Clayout>
!src = !tla.tensor<!tla.layout<!tla.shape<(16,4),(16,34)>, !tla.stride<(16,256),(1,1024)>, !tla.shape<64,544>, L0Clayout>, !tla.coord<0,0>, !tla.ptr<f32, l0c, 1024>>
!dst_layout = !tla.layout<!tla.shape<(16,4),(32,17)>, !tla.stride<(32,512),(1,2048)>, !tla.shape<64,544>, zN>
!dst = !tla.tensor<!tla.layout<!tla.shape<(16,4),(32,17)>, !tla.stride<(32,512),(1,2048)>, !tla.shape<64,544>, zN>, !tla.coord<0,0>, !tla.ptr<i8, gm, 4>>
!quant_layout = !tla.layout<!tla.shape<544>, !tla.stride<1>, !tla.shape<544>, VectorLayout>
!quant = !tla.tensor<!tla.layout<!tla.shape<544>, !tla.stride<1>, !tla.shape<544>, VectorLayout>, !tla.coord<0>, !tla.ptr<ui64, l1, 32>>

module attributes {tla.module_exec_units = "cube"} {
  "tla.func"() ({
  ^bb0(%out: !gm_i8):
    %dst_ptr = tla.tensor_ptr %out : !gm_i8 -> !tla.ptr<i8, gm, 4>
    %buf = tla.alloc_ptr{size_bytes = 139264} -> !tla.ptr<i8, l0c, 1024>
    %ptr = tla.recast_ptr %buf : !tla.ptr<i8, l0c, 1024> -> !tla.ptr<f32, l0c, 1024>
    %qbuf = tla.alloc_ptr{size_bytes = 8192} -> !tla.ptr<i8, l1, 32>
    %qptr = tla.recast_ptr %qbuf : !tla.ptr<i8, l1, 32> -> !tla.ptr<ui64, l1, 32>
    "tla.cube"() ({
      %coord = tla.make_coord -> !tla.coord<0,0>
      %src_shape = tla.make_shape -> !tla.shape<(16,4),(16,34)>
      %src_stride = tla.make_stride -> !tla.stride<(16,256),(1,1024)>
      %src_layout = tla.make_layout %src_shape, %src_stride : !tla.shape<(16,4),(16,34)>, !tla.stride<(16,256),(1,1024)> -> !src_layout
      %src = tla.make_tensor %ptr, %src_layout, %coord : !tla.ptr<f32, l0c, 1024>, !src_layout, !tla.coord<0,0> -> !src
      %dst_shape = tla.make_shape -> !tla.shape<(16,4),(32,17)>
      %dst_stride = tla.make_stride -> !tla.stride<(32,512),(1,2048)>
      %dst_layout = tla.make_layout %dst_shape, %dst_stride {layoutTag = #tla.layout_tag<zN>} : !tla.shape<(16,4),(32,17)>, !tla.stride<(32,512),(1,2048)> -> !dst_layout
      %dst = tla.make_tensor %dst_ptr, %dst_layout, %coord : !tla.ptr<i8, gm, 4>, !dst_layout, !tla.coord<0,0> -> !dst
      %qshape = tla.make_shape -> !tla.shape<544>
      %qstride = tla.make_stride -> !tla.stride<1>
      %qlayout = tla.make_layout %qshape, %qstride : !tla.shape<544>, !tla.stride<1> -> !quant_layout
      %qcoord = tla.make_coord -> !tla.coord<0>
      %quant = tla.make_tensor %qptr, %qlayout, %qcoord : !tla.ptr<ui64, l1, 32>, !quant_layout, !tla.coord<0> -> !quant
      %params = "tla.CopyL0C2DstParams"(%quant) <{unit_flag = 3 : i64, relu_enable = false, quant_mode = #tla.quant_mode<PER_CHANNEL>, l0c2ub_mode = #tla.l0c2ub_mode<NO_SPLIT_VEC_0>, operandSegmentSizes = array<i32: 0, 0, 1>}> : (!quant) -> !tla.copy_l0c2dst_params
      "tla.copy"(%dst, %src, %params) : (!dst, !src, !tla.copy_l0c2dst_params) -> ()
    }) : () -> ()
    "tla.return"() : () -> ()
  }) {tla.exec_units = "cube", function_type = (!gm_i8) -> (), sym_name = "zn_perchannel_limit"} : () -> ()
}

// BAD-CHANNEL: L0C to GM zN per-channel quant requires N <= 512
