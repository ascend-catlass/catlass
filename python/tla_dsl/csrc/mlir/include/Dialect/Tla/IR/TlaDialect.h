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

#include "mlir/IR/Dialect.h"

namespace tla {

class TlaDialect : public mlir::Dialect {
public:
    explicit TlaDialect(mlir::MLIRContext* context);
    static llvm::StringRef getDialectNamespace()
    {
        return "tla";
    }
    void initialize();
    // auto generate parseType/printType/parseAttribute/printAttribute
    // here need declare
    mlir::Type parseType(mlir::DialectAsmParser& parser) const override;
    void printType(mlir::Type type, mlir::DialectAsmPrinter& printer) const override;
    mlir::Attribute parseAttribute(mlir::DialectAsmParser& parser, mlir::Type type) const override;
    void printAttribute(mlir::Attribute attr, mlir::DialectAsmPrinter& printer) const override;
};

} // namespace tla

MLIR_DECLARE_EXPLICIT_TYPE_ID(tla::TlaDialect)
