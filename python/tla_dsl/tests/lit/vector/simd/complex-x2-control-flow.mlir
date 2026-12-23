// RUN: %tla_compile %s -o %t
// RUN: %filecheck %s < %t

!tile = !tla.tensor<!tla.layout<!tla.shape<128>, !tla.stride<1>, !tla.shape<128>, RowMajor>, !tla.coord<0>, !tla.ptr<f32, ub, 32>>
!pair = !tla.vector_x2<complex<f32>>

func.func @complex_control_flow(%ub: memref<128xf32, #hivm.address_space<ub>>, %count: index, %n: index, %pick: i1) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %size = arith.constant 128 : index
  %tile = tla.tensor_desc %ub shape [%one, %size, %one, %one] stride [%size, %one, %one, %one] origin_shape [%one, %size] coord [%zero, %zero] : memref<128xf32, #hivm.address_space<ub>> -> !tile
  "tla.vector"() ({
    "tla.vec.func"() ({
      %x = tla.load_x2 %tile : !tile -> !pair
      %mask, %remaining = tla.update_mask %count, complex<f32> : !tla.mask<64>, index
      %selected = scf.if %pick -> !pair {
        %sum = tla.add_x2 %x, %x mask %mask : !pair, !pair mask !tla.mask<64> -> !pair
        scf.yield %sum : !pair
      } else {
        scf.yield %x : !pair
      }
      %result:2 = scf.for %i = %zero to %n step %one iter_args(%current = %selected, %left = %remaining) -> (!pair, index) {
        %tail, %next = tla.update_mask %left, complex<f32> : !tla.mask<64>, index
        %sum = tla.add_x2 %current, %x mask %tail : !pair, !pair mask !tla.mask<64> -> !pair
        scf.yield %sum, %next : !pair, index
      }
      %last_mask, %unused = tla.update_mask %result#1, complex<f32> : !tla.mask<64>, index
      tla.store_x2 %tile, %result#0 mask %last_mask : !tile, !pair mask !tla.mask<64>
    }) {mode = "simd"} : () -> ()
  }) : () -> ()
  return
}

// CHECK-LABEL: func.func private @vector_region
// CHECK: %[[PLT:.*]] = "hivm_regbaseintrins.intr.hivm.plt.b32.v300"
// CHECK: %[[REMAIN:.*]] = llvm.extractvalue %[[PLT]][1]
// CHECK: %[[COUNT:.*]] = llvm.zext %[[REMAIN]] : i32 to i64
// CHECK: cf.br ^{{.*}} : vector<64xf32>, vector<64xf32>
// CHECK: ^{{.*}}(%{{.*}}: vector<64xf32>, %{{.*}}: vector<64xf32>)
// CHECK: cf.br {{.*}}%[[COUNT]] : index, vector<64xf32>, vector<64xf32>, i64)
// CHECK: %[[LOOPPLT:.*]] = "hivm_regbaseintrins.intr.hivm.plt.b32.v300"
// CHECK: %[[NEXT:.*]] = llvm.extractvalue %[[LOOPPLT]][1]
// CHECK: %[[NEXTCOUNT:.*]] = llvm.zext %[[NEXT]] : i32 to i64
// CHECK: cf.br {{.*}}%[[NEXTCOUNT]] : index, vector<64xf32>, vector<64xf32>, i64)
// CHECK: "hivm_regbaseintrins.intr.hivm.plt.b32.v300"
