/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/ArrayRef.h"

#include <cstdint>

namespace tla {

inline constexpr char kVectorX2StorageName[] = "vector_2xvl_s64";

inline mlir::VectorType getVectorX2RegisterType(mlir::MLIRContext* context)
{
    return mlir::VectorType::get({64}, mlir::IntegerType::get(context, 32));
}

inline mlir::LLVM::LLVMArrayType getVectorX2RegisterArrayType(mlir::MLIRContext* context)
{
    return mlir::LLVM::LLVMArrayType::get(getVectorX2RegisterType(context), 2);
}

inline mlir::FailureOr<mlir::LLVM::LLVMStructType> getVectorX2StorageType(mlir::MLIRContext* context)
{
    auto type = mlir::LLVM::LLVMStructType::getIdentified(context, kVectorX2StorageName);
    if (mlir::failed(type.setBody({getVectorX2RegisterArrayType(context)}, /*isPacked=*/false)))
        return mlir::failure();
    return type;
}

inline mlir::Value getVectorX2WordAddress(
    mlir::OpBuilder& builder, mlir::Location loc, mlir::LLVM::LLVMStructType type, mlir::Value storage, int32_t index,
    bool inbounds)
{
    return builder.create<mlir::LLVM::GEPOp>(
        loc, storage.getType(), type, storage, llvm::ArrayRef<mlir::LLVM::GEPArg>{0, 0, index}, inbounds);
}

} // namespace tla
