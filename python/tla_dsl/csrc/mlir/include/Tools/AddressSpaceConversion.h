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

#include "Dialect/Tla/IR/TlaAttrs.h"

#include "bishengir/Dialect/HIVM/IR/HIVM.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Support/LLVM.h"

namespace tla {

inline mlir::FailureOr<int64_t> mapTlaAddressSpaceToMlirMemRefSpaceValue(AddressSpace addressSpace)
{
    switch (addressSpace) {
        case AddressSpace::generic:
            return 0;
        case AddressSpace::gm:
            return 1;
        case AddressSpace::l1:
            return 2;
        case AddressSpace::l0a:
            return 3;
        case AddressSpace::l0b:
            return 4;
        case AddressSpace::l0c:
            return 5;
        case AddressSpace::ub:
            return 6;
        case AddressSpace::biasbuf:
            return 12;
        case AddressSpace::rmem:
            return mlir::failure();
    }
    return mlir::failure();
}

/// True when memref carries GM memory space (hivm GM attr or legacy int 1).
inline bool isGmMemRef(mlir::MemRefType memrefType)
{
    mlir::Attribute memorySpace = memrefType.getMemorySpace();
    if (!memorySpace)
        return false;
    if (auto hivmSpace = mlir::dyn_cast<mlir::hivm::AddressSpaceAttr>(memorySpace))
        return hivmSpace.getAddressSpace() == mlir::hivm::AddressSpace::GM;
    if (auto intSpace = mlir::dyn_cast<mlir::IntegerAttr>(memorySpace))
        return intSpace.getInt() == 1;
    return false;
}

} // namespace tla
