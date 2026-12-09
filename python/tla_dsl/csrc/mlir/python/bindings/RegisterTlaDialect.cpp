/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

//===- RegisterTlaDialect.cpp - Register the CATLASS TLA dialect --------===//
//
// Private `catlass._mlir` package extension. BiShengIR dialects used by the
// lowering pipeline are loaded by the C++ compiler bridge and do not need
// Python-side registration.
//
//===----------------------------------------------------------------------===//

#include "mlir/Bindings/Python/PybindAdaptors.h"
#include "mlir-c/IR.h"

#include "catlass-c/Dialect/Tla.h"

PYBIND11_MODULE(_tlaRegisterDialect, m)
{
    m.doc() = "CATLASS TLA dialect registration for catlass._mlir";

    // MLIR core dialects are registered by the upstream RegisterEverything
    // extension embedded in the same aggregate CAPI.
    m.def("register_dialects", [](MlirDialectRegistry registry) {
        mlirDialectHandleInsertDialect(mlirGetDialectHandle__tla__(), registry);
    });
}
