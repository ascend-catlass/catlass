// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "Dialect/TlaDist/IR/TlaDistOps.h"

#include "Dialect/Tla/IR/TlaOps.h"
#include "Passes/TlaVectorRegionCommon.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"

#define GET_OP_CLASSES
#include "tla_dist/Ops.cpp.inc"

namespace {

mlir::LogicalResult verifyScalarOrSimtRegion(mlir::Operation* op, bool simt)
{
    auto vec = op->getParentOfType<tla::VecFuncOp>();
    if (!op->getParentOfType<tla::VectorOp>())
        return op->emitOpError("must be nested inside a tla.vector region");
    if (simt ? !vec || !tla::vecregion::isSimtVecFunc(vec) : bool(vec))
        return op->emitOpError(simt ? "requires a SIMT body of tla.vector" : "requires a scalar body of tla.vector");
    return mlir::success();
}

template <typename Op>
mlir::LogicalResult verifyShmemPtr(Op op, bool simt)
{
    auto src = op.getPtr().getType();
    auto dst = op.getRemote().getType();
    if (src.getAddrspace() != ::AddressSpace::gm || dst.getAddrspace() != ::AddressSpace::gm)
        return op.emitOpError("requires GM input and result pointers");
    if (src.getPointee() != dst.getPointee())
        return op.emitOpError("result pointee type must match the input pointee type");
    if (!dst.getAlignment() || dst.getAlignment() != src.getAlignment())
        return op.emitOpError("result alignment must be positive and match the input alignment");
    return verifyScalarOrSimtRegion(op, simt);
}

bool isRmaElementType(mlir::Type type)
{
    if (auto integer = llvm::dyn_cast<mlir::IntegerType>(type)) {
        auto width = integer.getWidth();
        return width == 8 || width == 16 || width == 32 || width == 64;
    }
    return type.isF16() || type.isBF16() || type.isF32();
}

mlir::LogicalResult verifyScalarRma(mlir::Operation* op, tla::TlaTensorType tensor, mlir::Type value, bool simt)
{
    auto ptr = tensor.getPtr();
    auto pointee = ptr.getPointee();
    if (!isRmaElementType(pointee) || ptr.getAddrspace() != ::AddressSpace::gm ||
        (llvm::isa<mlir::IntegerType>(pointee) ? !value.isSignlessInteger(pointee.getIntOrFloatBitWidth()) :
                                                 value != pointee))
        return op->emitOpError("scalar RMA requires matching dtype and GM tensor");
    return verifyScalarOrSimtRegion(op, simt);
}

mlir::LogicalResult verifyLinearRmaCopy(
    mlir::Operation* op, tla::TlaTensorType remoteTensor, tla::TlaTensorType localTensor, bool simt,
    llvm::StringRef scope = "thread", mlir::Value qp = {})
{
    if (scope != "thread" && scope != "warp" && scope != "block")
        return op->emitOpError("scope must be thread, warp or block");
    auto remote = remoteTensor.getPtr();
    auto local = localTensor.getPtr();
    if (!isRmaElementType(remote.getPointee()) || remote.getPointee() != local.getPointee())
        return op->emitOpError("requires matching supported element types");
    bool ub = local.getAddrspace() == ::AddressSpace::ub;
    if (remote.getAddrspace() != ::AddressSpace::gm || (local.getAddrspace() != ::AddressSpace::gm && !(simt && ub)))
        return op->emitOpError("requires remote GM and supported local address space");
    if (qp && (scope == "thread" || ub))
        return op->emitOpError("UDMA requires grouped SIMT GM-to-GM NBI");
    return verifyScalarOrSimtRegion(op, simt);
}

template <typename Op>
mlir::LogicalResult verifyNbi(Op op)
{
    auto action = op.getActionAttr();
    if ((op.getOrderAttr() || op.getFenceAttr()) && op.getTransport() != "udma")
        return op.emitOpError("order and fence require UDMA");
    if (auto order = op.getOrderAttr()) {
        auto value = order.getInt();
        if (value != 0b000 && value != 0b101 && value != 0b110)
            return op.emitOpError("expected UDMA order NO (0), RO (5) or SO (6)");
    }
    auto resources = op.getResources();
    if (action) {
        if (op.getTransport() != "udma" || (action.getValue() != "defer" && action.getValue() != "submit"))
            return op.emitOpError("requires UDMA action 'defer' or 'submit'");
        if (resources.size() != 2 || !resources[1].template getDefiningOp<tla_dist::SubmitStateOp>())
            return op.emitOpError("requires a UB workspace and a genuine UDMA submission state");
    } else if (resources.size() > 1) {
        return op.emitOpError("unexpected submission state");
    }
    return verifyScalarOrSimtRegion(op, false);
}

mlir::LogicalResult verifySignalOrWait(mlir::Operation* op, tla::PtrType ptrType, mlir::Type valueType, bool signal)
{
    if (!op->getParentOfType<tla::VectorOp>() || op->getParentOfType<tla::VecFuncOp>())
        return op->emitOpError("requires the scalar body of a tla.vector region");
    if (ptrType.getAddrspace() != ::AddressSpace::gm)
        return op->emitOpError("requires a GM pointer");
    mlir::Type pointeeType = ptrType.getPointee();
    if (signal && !pointeeType.isSignlessInteger(32))
        return op->emitOpError("requires an Int32 signal word");
    if (pointeeType.isF32() && valueType.isF32())
        return mlir::success();
    if (auto integerType = llvm::dyn_cast<mlir::IntegerType>(pointeeType)) {
        unsigned width = integerType.getWidth();
        if ((width == 8 || width == 16 || width == 32 || width == 64) && valueType.isSignlessInteger(width))
            return mlir::success();
    }
    return op->emitOpError("requires a matching integer or Float32 comparison value");
}

} // namespace

mlir::LogicalResult tla_dist::MyPeOp::verify()
{
    return verifyScalarOrSimtRegion(getOperation(), false);
}

mlir::LogicalResult tla_dist::NPesOp::verify()
{
    return verifyScalarOrSimtRegion(getOperation(), false);
}

mlir::LogicalResult tla_dist::TeamMyPeOp::verify()
{
    return verifyScalarOrSimtRegion(getOperation(), false);
}

mlir::LogicalResult tla_dist::TeamNPesOp::verify()
{
    return verifyScalarOrSimtRegion(getOperation(), false);
}

mlir::LogicalResult tla_dist::SimtMyPeOp::verify()
{
    return verifyScalarOrSimtRegion(getOperation(), true);
}

mlir::LogicalResult tla_dist::SimtNPesOp::verify()
{
    return verifyScalarOrSimtRegion(getOperation(), true);
}

mlir::LogicalResult tla_dist::SimtTeamMyPeOp::verify()
{
    return verifyScalarOrSimtRegion(getOperation(), true);
}

mlir::LogicalResult tla_dist::SimtTeamNPesOp::verify()
{
    return verifyScalarOrSimtRegion(getOperation(), true);
}

mlir::LogicalResult tla_dist::SignalOp::verify()
{
    return verifySignalOrWait(getOperation(), getAddr().getType(), getValue().getType(), true);
}

mlir::LogicalResult tla_dist::SignalWaitOp::verify()
{
    return verifySignalOrWait(getOperation(), getAddr().getType(), getValue().getType(), true);
}

mlir::LogicalResult tla_dist::WaitOp::verify()
{
    return verifySignalOrWait(getOperation(), getAddr().getType(), getValue().getType(), false);
}

mlir::LogicalResult tla_dist::WaitUntilOp::verify()
{
    return verifySignalOrWait(getOperation(), getAddr().getType(), getValue().getType(), false);
}

mlir::LogicalResult tla_dist::ShmemPtrOp::verify()
{
    return verifyShmemPtr(*this, false);
}

mlir::LogicalResult tla_dist::POp::verify()
{
    return verifyScalarRma(*this, getDst().getType(), getValue().getType(), false);
}

mlir::LogicalResult tla_dist::GOp::verify()
{
    return verifyScalarRma(*this, getSrc().getType(), getValue().getType(), false);
}

mlir::LogicalResult tla_dist::PutOp::verify()
{
    return verifyLinearRmaCopy(*this, getDst().getType(), getSrc().getType(), false);
}

mlir::LogicalResult tla_dist::GetOp::verify()
{
    return verifyLinearRmaCopy(*this, getSrc().getType(), getDst().getType(), false);
}

mlir::LogicalResult tla_dist::SubmitStateOp::verify()
{
    if (failed(verifyScalarOrSimtRegion(*this, false)))
        return mlir::failure();
    for (auto& use : getState().getUses())
        if (!llvm::isa<GetNbiOp, PutNbiOp>(use.getOwner()) || use.getOperandNumber() != 5)
            return emitOpError("may only be used as a UDMA submission state");
    return mlir::success();
}

mlir::LogicalResult tla_dist::HasCreditOp::verify()
{
    return verifyScalarOrSimtRegion(*this, false);
}

mlir::LogicalResult tla_dist::SimtHasCreditOp::verify()
{
    return verifyScalarOrSimtRegion(*this, true);
}

mlir::LogicalResult tla_dist::GetNbiOp::verify()
{
    return verifyNbi(*this);
}

mlir::LogicalResult tla_dist::PutNbiOp::verify()
{
    return verifyNbi(*this);
}

mlir::LogicalResult tla_dist::SimtShmemPtrOp::verify()
{
    return verifyShmemPtr(*this, true);
}

mlir::LogicalResult tla_dist::SimtPOp::verify()
{
    return verifyScalarRma(*this, getDst().getType(), getValue().getType(), true);
}

mlir::LogicalResult tla_dist::SimtGOp::verify()
{
    return verifyScalarRma(*this, getSrc().getType(), getValue().getType(), true);
}

mlir::LogicalResult tla_dist::SimtPutOp::verify()
{
    return verifyLinearRmaCopy(*this, getDst().getType(), getSrc().getType(), true, getScope());
}

mlir::LogicalResult tla_dist::SimtPutNbiOp::verify()
{
    return verifyLinearRmaCopy(*this, getDst().getType(), getSrc().getType(), true, getScope(), getQp());
}

mlir::LogicalResult tla_dist::SimtGetOp::verify()
{
    return verifyLinearRmaCopy(*this, getSrc().getType(), getDst().getType(), true, getScope());
}

mlir::LogicalResult tla_dist::SimtGetNbiOp::verify()
{
    return verifyLinearRmaCopy(*this, getSrc().getType(), getDst().getType(), true, getScope(), getQp());
}

mlir::LogicalResult tla_dist::SimtQuietOp::verify()
{
    if (getScope() != "warp" && getScope() != "block")
        return emitOpError("UDMA quiet requires SIMT block or warp scope");
    return verifyScalarOrSimtRegion(*this, true);
}
