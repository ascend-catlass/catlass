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

#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Visitors.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <string>
#include <vector>

namespace tla::tools {

struct DiagnosticLocation {
    std::string filename;
    unsigned line;
    unsigned column;
};

struct DiagnosticRecord {
    std::string severity;
    std::string message;
    std::string rendered;
    std::vector<DiagnosticLocation> locations;
};

inline llvm::StringRef diagnosticSeverityText(mlir::DiagnosticSeverity severity)
{
    switch (severity) {
        case mlir::DiagnosticSeverity::Error:
            return "error";
        case mlir::DiagnosticSeverity::Warning:
            return "warning";
        case mlir::DiagnosticSeverity::Note:
            return "note";
        case mlir::DiagnosticSeverity::Remark:
            return "remark";
    }
    llvm_unreachable("unknown MLIR diagnostic severity");
}

inline std::vector<DiagnosticLocation> diagnosticLocations(mlir::Location location)
{
    std::vector<DiagnosticLocation> locations;
    auto append = [&](mlir::FileLineColLoc fileLocation) {
        DiagnosticLocation candidate{
            fileLocation.getFilename().str(), fileLocation.getLine(), fileLocation.getColumn()};
        if (std::none_of(locations.begin(), locations.end(), [&](const DiagnosticLocation& existing) {
                return existing.filename == candidate.filename && existing.line == candidate.line &&
                       existing.column == candidate.column;
            }))
            locations.push_back(std::move(candidate));
    };
    // Preserve every nested source coordinate in MLIR's deterministic
    // traversal order. This covers fused, named, call-site, and opaque
    // locations without requiring the bridge to interpret their storage.
    location->walk([&](mlir::Location nested) {
        if (auto fileLocation = mlir::dyn_cast<mlir::FileLineColLoc>(nested))
            append(fileLocation);
        return mlir::WalkResult::advance();
    });
    return locations;
}

inline DiagnosticRecord captureDiagnostic(mlir::Diagnostic& diagnostic)
{
    DiagnosticRecord result;
    result.severity = diagnosticSeverityText(diagnostic.getSeverity()).str();
    result.message = diagnostic.str();
    result.locations = diagnosticLocations(diagnostic.getLocation());
    llvm::raw_string_ostream stream(result.rendered);
    if (!mlir::isa<mlir::UnknownLoc>(diagnostic.getLocation())) {
        diagnostic.getLocation().print(stream);
        stream << ": ";
    }
    stream << result.severity << ": " << result.message;
    stream.flush();
    return result;
}

inline void captureDiagnosticRecords(mlir::Diagnostic& diagnostic, std::vector<DiagnosticRecord>& records)
{
    records.push_back(captureDiagnostic(diagnostic));
    // The diagnostic engine invokes handlers for the primary diagnostic only.
    // Preserve attached notes immediately after it, matching MLIR's output
    // order without adding a second, nested Python diagnostic schema.
    for (mlir::Diagnostic& note : diagnostic.getNotes())
        captureDiagnosticRecords(note, records);
}

} // namespace tla::tools
