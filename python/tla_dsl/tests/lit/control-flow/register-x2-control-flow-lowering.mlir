// RUN: %tla_compile %s -o - | %filecheck %s --implicit-check-not="!llvm.ptr to vector<64xi64>" --implicit-check-not="vector<64xi64> to !llvm.ptr"

!tile = !tla.tensor<!tla.layout<!tla.shape<64>, !tla.stride<1>, !tla.shape<64>, RowMajor>, !tla.coord<0>, !tla.ptr<i64, ub, 8>>

module {
  func.func @mixed_register_results(
      %src: memref<64xi64, #hivm.address_space<ub>>,
      %dst: memref<64xi64, #hivm.address_space<ub>>,
      %plain_a: vector<64xi64>, %plain_b: vector<64xi64>, %cond: i1) -> vector<64xi64> {
    %zero = arith.constant 0 : index
    %pair_a = ave.hir.vload <NORM> %src[%zero] : memref<64xi64, #hivm.address_space<ub>> into vector<64xi64>
    %pair_b = ave.hir.vload <NORM> %dst[%zero] : memref<64xi64, #hivm.address_space<ub>> into vector<64xi64>
    %plain, %pair = scf.if %cond -> (vector<64xi64>, vector<64xi64>) {
      scf.yield %plain_a, %pair_a : vector<64xi64>, vector<64xi64>
    } else {
      scf.yield %plain_b, %pair_b : vector<64xi64>, vector<64xi64>
    }
    %mask = ave.hir.pge <ALL> {functionType = #ave.func_dist_type<pb32>} : vector<256xi1>
    ave.hir.masked_store <NORM_B64> %dst[%zero], %mask, %pair : memref<64xi64, #hivm.address_space<ub>>, vector<256xi1>, vector<64xi64>
    return %plain : vector<64xi64>
  }

  func.func @register_x2_control_flow(
      %src: memref<64xi64, #hivm.address_space<ub>>,
      %dst: memref<64xi64, #hivm.address_space<ub>>,
      %cond: i1, %loop_cond: i1, %count: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    %a = tla.tensor_desc %src shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xi64, #hivm.address_space<ub>> -> !tile
    %b = tla.tensor_desc %dst shape [%c1, %c64, %c1, %c1] stride [%c64, %c1, %c1, %c1] origin_shape [%c1, %c64] coord [%c0, %c0] : memref<64xi64, #hivm.address_space<ub>> -> !tile
    "tla.vec.func"() ({
      %shape = tla.make_shape -> !tla.shape<64>
      %coord = tla.make_coord -> !tla.coord<0>
      %src_tile = tla.tile_view %a, %shape, %coord : !tile, !tla.shape<64>, !tla.coord<0> -> !tile
      %dst_tile = tla.tile_view %b, %shape, %coord : !tile, !tla.shape<64>, !tla.coord<0> -> !tile
      %initial = tla.load_x2 %src_tile : !tile -> !tla.vector_x2<i64>
      %mask = "tla.create_mask"() {pattern = "ALL", dtype = i64} : () -> !tla.mask<64>
      %value, %limit = scf.if %cond -> (!tla.vector_x2<i64>, index) {
        %sum = tla.add_x2 %initial, %initial mask %mask : !tla.vector_x2<i64>, !tla.vector_x2<i64> mask !tla.mask<64> -> !tla.vector_x2<i64>
        %next_count = arith.addi %count, %c1 : index
        scf.yield %sum, %next_count : !tla.vector_x2<i64>, index
      } else {
        scf.yield %initial, %count : !tla.vector_x2<i64>, index
      }
      %result = scf.for %i = %c0 to %limit step %c1 iter_args(%carried = %value) -> (!tla.vector_x2<i64>) {
        %next = scf.if %loop_cond -> (!tla.vector_x2<i64>) {
          %sum = tla.add_x2 %carried, %initial mask %mask : !tla.vector_x2<i64>, !tla.vector_x2<i64> mask !tla.mask<64> -> !tla.vector_x2<i64>
          scf.yield %sum : !tla.vector_x2<i64>
        } else {
          scf.yield %carried : !tla.vector_x2<i64>
        }
        scf.yield %next : !tla.vector_x2<i64>
      }
      tla.store_x2 %dst_tile, %result mask %mask : !tile, !tla.vector_x2<i64> mask !tla.mask<64>
    }) {mode = "simd"} : () -> ()
    return
  }
}

// CHECK-LABEL: func.func @mixed_register_results
// CHECK: cf.cond_br
// CHECK: cf.br ^[[JOIN:bb[0-9]+]]({{.*}} : vector<64xi64>, vector<64xi32>, vector<64xi32>)
// CHECK: ^[[JOIN]]([[PLAIN:%[^: ]+]]: vector<64xi64>, {{.*}}: vector<64xi32>, {{.*}}: vector<64xi32>)
// CHECK: call @masked_store_NORM_B64_int64_t_rank1
// CHECK: return [[PLAIN]] : vector<64xi64>

// CHECK-LABEL: func.func private @vector_region_{{[0-9]+}}
// CHECK: cf.cond_br
// CHECK: cf.br {{.*}} : vector<64xi32>, vector<64xi32>, {{index|i64}}
// CHECK: cf.cond_br
// CHECK: cf.br {{.*}} : vector<64xi32>, vector<64xi32>
// CHECK: call @masked_store_NORM_B64_int64_t_rank1
