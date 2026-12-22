// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: %tla_compile --print-pipeline=mlir | %filecheck %s --check-prefix=COMPUTE --implicit-check-not=tla_dist
// RUN: echo 'module attributes {test.note = "tla_dist.barrier_all"} {}' | %tla_compile - --print-pipeline=mlir | %filecheck %s --check-prefix=COMPUTE --implicit-check-not=tla_dist
// COMPUTE: tla-lower-func
// RUN: %tla_compile %s --print-pipeline=mlir | %filecheck %s --check-prefix=PIPELINE
// PIPELINE: tla_dist-validate-comm-auto-sync,tla-lower-func
// PIPELINE-SAME: tla_dist-lower-shmem-ptr-and-signal-or-wait,tla-lower-ptr
// PIPELINE-SAME: tla-lower-rmem,tla-lower-tensor-desc,tla_dist-prepare-comm-flags,tla_dist-lower-comm,tla-lower-scalar-access
// PIPELINE-SAME: tla-lower-flag-barrier-to-hivm
// RUN: %tla_compile %s -o - | %filecheck %s --implicit-check-not=tla_dist.
// RUN: %tla_compile %s --emit=tla-mlir -o - | %filecheck %s --implicit-check-not=tla_dist.

!tile0 = !tla.tensor<!tla.layout<!tla.shape<8,16>, !tla.stride<16,1>, !tla.shape<8,16>, RowMajor>, !tla.coord<0,0>, !tla.ptr<f32, gm, 4>>
!tile1 = !tla.tensor<!tla.layout<!tla.shape<8,16>, !tla.stride<16,1>, !tla.shape<8,16>, RowMajor>, !tla.coord<0,0>, !tla.ptr<f32, ub, 256>>

module {
  tla.func @comm_lowering(%dst: !tile0, %src: !tile0, %pe: i32) {
    %ub_ptr = tla.alloc_ptr{size_bytes = 512} -> !tla.ptr<f32, ub, 256>
    "tla.vector"() ({
      %scratch = tla.make_tensor_like %ub_ptr like %src layoutTag(<RowMajor>) : !tla.ptr<f32, ub, 256>, !tile0 -> !tile1
      tla_dist.get_nbi %dst, %src, %pe, %pe, %scratch {event_id = 0 : i32, transport = "mte"} : !tile0, !tile0, i32, i32, !tile1
      tla_dist.get_nbi %dst, %src, %pe, %pe, %scratch {event_id = 1 : i32, transport = "mte", atomic_add} : !tile0, !tile0, i32, i32, !tile1
      tla_dist.sync_all
      tla_dist.sync_all {transport = "mte"}
      tla_dist.sync %pe
      tla_dist.sync %pe {transport = "mte"}
      tla_dist.barrier %pe
      tla_dist.barrier_all
    }) : () -> ()
    tla.return
  }

  tla.func @remote_store(%address: i64, %pe: i32, %value: i32) {
    "tla.vector"() ({
      %local = tla.inttoptr %address : i64 -> !tla.ptr<i32, gm, 4>
      %remote = tla_dist.shmem_ptr %local, %pe : !tla.ptr<i32, gm, 4> -> !tla.ptr<i32, gm, 4>
      %remote_addr = tla.ptrtoint %remote : !tla.ptr<i32, gm, 4> -> i64
      tla.arch.store_bypass_dcache %remote_addr, %value : i32
      "tla_dist.wait"(%remote, %value) : (!tla.ptr<i32, gm, 4>, i32) -> ()
    }) : () -> ()
    tla.return
  }

  tla.func @signal_exchange(%address: i64, %value: i32, %op: i32, %pe: i32, %cmp: i32, %threshold: i32) {
    "tla.vector"() ({
      %ptr = tla.inttoptr %address : i64 -> !tla.ptr<i32, gm, 4>
      "tla_dist.signal_op"(%ptr, %value, %op, %pe) : (!tla.ptr<i32, gm, 4>, i32, i32, i32) -> ()
      %observed = "tla_dist.signal_wait"(%ptr, %cmp, %threshold) : (!tla.ptr<i32, gm, 4>, i32, i32) -> i32
      "tla_dist.wait_op"(%ptr, %cmp, %observed) : (!tla.ptr<i32, gm, 4>, i32, i32) -> ()
    }) : () -> ()
    tla.return
  }
}

// The declarations prove that every communication operation selected its intended
// ACLSHMEM ABI and AIV core type.
// CHECK-DAG: func.func private @shmem_remote_get_gm_row_major_to_gm_row_major_float({{.*}}) attributes {{.*}}hivm.func_core_type = #hivm.func_core_type<AIV>
// CHECK-DAG: func.func private @tla_dist_auto_barrier_all() attributes {{.*}}hivm.func_core_type = #hivm.func_core_type<AIV>

// CHECK-LABEL: func.func @comm_lowering(
// CHECK: call @shmem_remote_get_gm_row_major_to_gm_row_major_float({{[^)]*}}%arg2, {{[^)]*}})
// CHECK-SAME: : ({{.*}}>, {{((i64, ){36})}}i32, i32) -> ()
// CHECK: hivm.hir.set_ctrl true at ctrl[6]
// CHECK: call @shmem_remote_get_gm_row_major_to_gm_row_major_float({{[^)]*}}%arg2, {{[^)]*}})
// CHECK-SAME: : ({{.*}}>, {{((i64, ){36})}}i32, i32) -> ()
// CHECK: hivm.hir.set_ctrl false at ctrl[6]
// CHECK: call @tla_dist_auto_sync_all()
// CHECK: call @tla_dist_mte_sync_all()
// CHECK: call @tla_dist_auto_sync(%arg2)
// CHECK: call @tla_dist_mte_sync(%arg2)
// CHECK: call @tla_dist_auto_barrier(%arg2)
// CHECK: call @tla_dist_auto_barrier_all()
// CHECK-NOT: tla_dist.

// CHECK-LABEL: func.func @remote_store(
// CHECK: %[[REMOTE:[a-zA-Z0-9_]+]] = call @shmem_ptr_addr({{.*}}) : (i64, i32) -> i64
// CHECK: call @_mlir_ciface_tla_store_bypass_dcache_i32(%[[REMOTE]], {{.*}}) : (i64, i32) -> ()
// CHECK: call @tla_dist_wait_int32(%[[REMOTE]], {{.*}}) : (i64, i32) -> ()

// CHECK-LABEL: func.func @signal_exchange(
// CHECK: call @tla_dist_signal_op(%arg0, %arg1, %arg2, %arg3) : (i64, i32, i32, i32) -> ()
// CHECK: %[[OBSERVED:[a-zA-Z0-9_]+]] = call @tla_dist_signal_wait(%arg0, %arg4, %arg5) : (i64, i32, i32) -> i32
// CHECK: call @tla_dist_wait_op_int32(%arg0, %arg4, %[[OBSERVED]]) : (i64, i32, i32) -> ()
