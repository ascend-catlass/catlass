// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

include "mlir/IR/DialectBase.td"

def TlaDistDialect : Dialect {
  let name = "tla_dist";
  let cppNamespace = "::tla_dist";
  let summary = "TLA communication operations";
  let description = [{
    Operations that express device-side communication and synchronization for
    TLA kernels before they are lowered to ACLSHMEM runtime calls.
  }];
}
