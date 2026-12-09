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

#include "Dialect/Tla/IR/TlaDialect.h"
#include "mlir/IR/Attributes.h"
// Enums.h.inc forward-declares mlir::FieldParser with two template parameters and no default;
// that hides the real primary template from DialectImplementation.h and breaks ODS-generated
// FieldParser<T>::parse (one argument). Include the full FieldParser API first.
#include "mlir/IR/DialectImplementation.h"

#include "tla/Enums.h.inc"

#define GET_ATTRDEF_CLASSES
#include "tla/Attrs.h.inc"
