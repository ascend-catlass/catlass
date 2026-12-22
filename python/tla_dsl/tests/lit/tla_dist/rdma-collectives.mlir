// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: %tla_compile --rdma-backend=XSCALE %s -o - | %filecheck %s
// RUN: sed 's/^module {/module attributes {tla_dist.rdma_backend = "XSCALE"} {/' %s | %tla_compile --rdma-backend=NONE - -o - | %filecheck %s
// RUN: not %tla_compile %s -o - 2>&1 | %filecheck %s --check-prefix=DISABLED
// RUN: not %tla_compile --rdma-backend=INVALID %s -o - 2>&1 | %filecheck %s --check-prefix=INVALID

module {
  tla.func @rdma_collectives(%team: i32) {
    "tla.vector"() ({
      tla_dist.sync %team {transport = "rdma"}
      tla_dist.sync_all {transport = "rdma"}
      tla_dist.barrier %team {transport = "rdma"}
      tla_dist.barrier_all {transport = "rdma"}
    }) : () -> ()
    tla.return
  }
}

// CHECK-LABEL: func.func @rdma_collectives(
// CHECK-SAME: %[[TEAM:[a-zA-Z0-9_]+]]: i32)
// CHECK: call @tla_dist_rdma_sync(%[[TEAM]])
// CHECK: call @tla_dist_rdma_sync_all()
// CHECK: call @tla_dist_rdma_barrier(%[[TEAM]])
// CHECK: call @tla_dist_rdma_barrier_all()
// DISABLED: RDMA is not enabled for this module
// INVALID: expected tla_dist.rdma_backend to be NONE, XSCALE or HNS_1825
