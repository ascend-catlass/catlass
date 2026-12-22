// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: not %tla_compile %s -o - 2>&1 | %filecheck %s --check-prefix=NEGATIVE
// RUN: sed 's/tla_dist.sync /tla_dist.barrier /; s/constant -2/constant 2147483647/' %s | not %tla_compile - -o - 2>&1 | %filecheck %s --check-prefix=UPPER
// NEGATIVE: 'tla_dist.sync' op invalid RDMA team handle -2
// UPPER: 'tla_dist.barrier' op invalid RDMA team handle 2147483647

module {
  tla.func @bad_team() {
    "tla.vector"() ({
      %team = arith.constant -2 : i32
      tla_dist.sync %team {transport = "rdma"}
    }) : () -> ()
    tla.return
  }
}
