/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "Dialect/TlaDist/IR/TlaDistDialect.h"
#include "Dialect/TlaDist/IR/TlaDistOps.h"

namespace tla_dist {

bool containsCommunication(mlir::Operation* root)
{
    return root
        ->walk([](mlir::Operation* op) {
            return op->getName().getDialectNamespace() == TlaDistDialect::getDialectNamespace() ?
                       mlir::WalkResult::interrupt() :
                       mlir::WalkResult::advance();
        })
        .wasInterrupted();
}

TlaDistDialect::TlaDistDialect(mlir::MLIRContext* context)
    : Dialect(getDialectNamespace(), context, mlir::TypeID::get<TlaDistDialect>())
{
    initialize();
}

void TlaDistDialect::initialize()
{
#define GET_OP_LIST
    addOperations<
#include "tla_dist/Ops.cpp.inc"
        >();
#undef GET_OP_LIST
}

} // namespace tla_dist
