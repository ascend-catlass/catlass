/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "TlaScratchAllocation.h"

#include "PassesCommon.h"

namespace tla {
namespace {

static FailureOr<uint64_t> alignUpCheckedU64(uint64_t value, uint64_t alignment)
{
    if (alignment == 0)
        return failure();
    uint64_t remainder = value % alignment;
    if (remainder == 0)
        return value;
    uint64_t addend = alignment - remainder;
    if (value > std::numeric_limits<uint64_t>::max() - addend)
        return failure();
    return value + addend;
}

} // namespace

const TlaScratchAllocation* TlaScratchAllocationPlan::lookup(mlir::Value root) const
{
    auto it = indexByRoot.find(root);
    if (it == indexByRoot.end() || it->second >= allocations.size())
        return nullptr;
    return &allocations[it->second];
}

FailureOr<TlaScratchAllocationPlan> planTlaScratchAllocations(ModuleOp module)
{
    TlaScratchAllocationPlan plan;
    llvm::StringMap<uint64_t> nextOffsetByAddrspace;
    llvm::DenseMap<Operation*, uint64_t> nextSsbufOffsetByKernel;
    SmallVector<::tla::AllocPtrOp, 8> allocs;
    module.walk([&](::tla::AllocPtrOp op) { allocs.push_back(op); });

    for (::tla::AllocPtrOp allocOp : allocs) {
        auto ptrTy = dyn_cast<::tla::PtrType>(allocOp.getResult().getType());
        int64_t signedSize = allocOp.getSizeBytesAttr().getInt();
        if (!ptrTy || signedSize <= 0 || ptrTy.getAlignment() == 0) {
            allocOp.emitError("failed to plan static scratch allocation");
            return failure();
        }

        uint64_t sizeBytes = static_cast<uint64_t>(signedSize);
        uint64_t alignment = ptrTy.getAlignment();
        auto addressSpace = ptrTy.getAddrspace();
        uint64_t& nextOffset = addressSpace == ::AddressSpace::ssbuf ?
                                   nextSsbufOffsetByKernel[allocOp->getParentOp()] :
                                   nextOffsetByAddrspace[::stringifyAddressSpace(addressSpace)];
        FailureOr<uint64_t> base = alignUpCheckedU64(nextOffset, alignment);
        FailureOr<uint64_t> alignedSize = alignUpCheckedU64(sizeBytes, alignment);
        if (failed(base) || failed(alignedSize) || *base > std::numeric_limits<uint64_t>::max() - sizeBytes ||
            *base > std::numeric_limits<uint64_t>::max() - *alignedSize) {
            allocOp.emitError("failed to assign a static scratch byte interval");
            return failure();
        }

        constexpr uint64_t ssbufCapacity = 3 * 1024;
        if (addressSpace == ::AddressSpace::ssbuf && *base + *alignedSize > ssbufCapacity) {
            allocOp.emitError() << "SSBuf allocation exceeds the " << ssbufCapacity << "-byte capacity";
            return failure();
        }

        unsigned index = plan.allocations.size();
        plan.allocations.push_back(TlaScratchAllocation{
            allocOp, allocOp.getResult(), ptrTy.getAddrspace(), alignment, *base, sizeBytes, *base + sizeBytes});
        plan.indexByRoot[allocOp.getResult()] = index;
        plan.offsetByAllocResult[allocOp.getResult()] = *base;
        nextOffset = *base + *alignedSize;
    }
    return plan;
}

} // namespace tla
