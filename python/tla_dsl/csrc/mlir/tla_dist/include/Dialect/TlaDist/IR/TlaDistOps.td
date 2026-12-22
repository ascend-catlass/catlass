// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "Dialect/TlaDist/IR/TlaDistDialect.td"

class TlaDist_Op<string mnemonic, list<Trait> traits = []>
    : Op<TlaDistDialect, mnemonic, traits>;

def TlaDist_Ptr : Type<CPred<"::llvm::isa<::tla::PtrType>($_self)">,
                       "!tla.ptr", "::tla::PtrType">;

class TlaDist_ShmemPtr<string mnemonic> : TlaDist_Op<mnemonic, [MemoryEffects<[MemRead]>]> {
  let summary = "Translate a symmetric GM pointer to its pointer on a PE";
  let arguments = (ins TlaDist_Ptr:$ptr, I32:$pe);
  let results = (outs TlaDist_Ptr:$remote);
  let assemblyFormat = [{
    $ptr `,` $pe attr-dict `:` qualified(type($ptr)) `->` qualified(type($remote))
  }];
  let hasVerifier = 1;
}

def TlaDist_ShmemPtrOp : TlaDist_ShmemPtr<"shmem_ptr">;
def TlaDist_SimtShmemPtrOp : TlaDist_ShmemPtr<"simt_shmem_ptr">;

class TlaDist_PeQuery<string name, dag args> : TlaDist_Op<name, [MemoryEffects<[MemRead]>]> {
  let arguments = args;
  let results = (outs I32:$value);
  let hasVerifier = 1;
}

def TlaDist_MyPeOp : TlaDist_PeQuery<"my_pe", (ins)>;
def TlaDist_NPesOp : TlaDist_PeQuery<"n_pes", (ins)>;
def TlaDist_TeamMyPeOp : TlaDist_PeQuery<"team_my_pe", (ins I32:$team)>;
def TlaDist_TeamNPesOp : TlaDist_PeQuery<"team_n_pes", (ins I32:$team)>;
def TlaDist_SimtMyPeOp : TlaDist_PeQuery<"simt_my_pe", (ins)>;
def TlaDist_SimtNPesOp : TlaDist_PeQuery<"simt_n_pes", (ins)>;
def TlaDist_SimtTeamMyPeOp : TlaDist_PeQuery<"simt_team_my_pe", (ins I32:$team)>;
def TlaDist_SimtTeamNPesOp : TlaDist_PeQuery<"simt_team_n_pes", (ins I32:$team)>;

def TlaDist_SubmitStateOp : TlaDist_Op<"submit_state", [MemoryEffects<[MemWrite]>]> {
  let summary = "Create one AIV-local SHMEM submission state";
  let results = (outs I64:$state);
  let assemblyFormat = "attr-dict";
  let hasVerifier = 1;
}

class TlaDist_CreditQuery<string mnemonic>
    : TlaDist_Op<mnemonic, [MemoryEffects<[MemRead]>]> {
  let summary = "Check available UDMA SQ basic blocks without reserving or polling";
  let arguments = (ins I32:$pe, I32:$qp_idx, I64:$wqe_bb_cnt);
  let results = (outs I1:$available);
  let assemblyFormat = [{
    $pe `,` $qp_idx `,` $wqe_bb_cnt attr-dict `:` type($pe) `,` type($qp_idx) `,` type($wqe_bb_cnt)
  }];
  let hasVerifier = 1;
}

def TlaDist_HasCreditOp : TlaDist_CreditQuery<"has_credit">;
def TlaDist_SimtHasCreditOp : TlaDist_CreditQuery<"simt_has_credit">;

class TlaDist_NbiOp<string mnemonic>
    : TlaDist_Op<mnemonic, [MemoryEffects<[MemRead, MemWrite]>]> {
  let hasVerifier = 1;
  let arguments = (ins AnyType:$dst, AnyType:$src, I32:$pe, I32:$qp_idx,
                       Variadic<AnyType>:$resources,
                       OptionalAttr<StrAttr>:$action,
                       OptionalAttr<I32Attr>:$order,
                       OptionalAttr<UnitAttr>:$fence,
                       OptionalAttr<ConfinedAttr<I32Attr, [IntMinValue<0>, IntMaxValue<7>]>>:$event_id,
                       StrAttr:$transport,
                       OptionalAttr<UnitAttr>:$atomic_add,
                       OptionalAttr<UnitAttr>:$compact);
  let assemblyFormat = [{
    $dst `,` $src `,` $pe `,` $qp_idx (`,` $resources^)? attr-dict
    `:` type($dst) `,` type($src) `,` type($pe) `,` type($qp_idx)
    (`,` type($resources)^)?
  }];
}

def TlaDist_GetNbiOp : TlaDist_NbiOp<"get_nbi"> {
  let summary = "Read a tile from the source PE into the local destination asynchronously";
}

def TlaDist_PutNbiOp : TlaDist_NbiOp<"put_nbi"> {
  let summary = "Write a local tile to the destination PE asynchronously";
}

def TlaDist_QuietOp
    : TlaDist_Op<"quiet", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Wait for requests submitted to one PE";
  let arguments = (ins I32:$pe, I32:$qp_idx, Optional<AnyType>:$ub_tensor,
                       OptionalAttr<ConfinedAttr<I32Attr, [IntMinValue<0>, IntMaxValue<7>]>>:$event_id,
                       StrAttr:$transport);
  let assemblyFormat = [{
    $pe `,` $qp_idx (`,` $ub_tensor^)? attr-dict `:` type($pe) `,` type($qp_idx)
    (`,` type($ub_tensor)^)?
  }];
}

class TlaDist_WorldCollective<string name>
    : TlaDist_Op<name, [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins DefaultValuedStrAttr<StrAttr, "auto">:$transport);
  let assemblyFormat = "attr-dict";
}

class TlaDist_TeamCollective<string name>
    : TlaDist_Op<name, [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins I32:$team, DefaultValuedStrAttr<StrAttr, "auto">:$transport);
  let assemblyFormat = "$team attr-dict";
}

def TlaDist_SyncOp : TlaDist_TeamCollective<"sync">;
def TlaDist_SyncAllOp : TlaDist_WorldCollective<"sync_all">;
def TlaDist_BarrierOp : TlaDist_TeamCollective<"barrier">;
def TlaDist_BarrierAllOp : TlaDist_WorldCollective<"barrier_all">;

class TlaDist_SignalOrWaitOp<string name, dag args>
    : TlaDist_Op<name, [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = args;
  let hasVerifier = 1;
}

def TlaDist_SignalOp : TlaDist_SignalOrWaitOp<"signal_op",
    (ins TlaDist_Ptr:$addr, I32:$value, I32:$op, I32:$pe)>;

def TlaDist_SignalWaitOp : TlaDist_SignalOrWaitOp<"signal_wait",
    (ins TlaDist_Ptr:$addr, I32:$cmp, I32:$value)> {
  let results = (outs I32:$observed);
}

def TlaDist_WaitOp : TlaDist_SignalOrWaitOp<"wait",
    (ins TlaDist_Ptr:$addr, AnyType:$value)>;

def TlaDist_WaitUntilOp : TlaDist_SignalOrWaitOp<"wait_op",
    (ins TlaDist_Ptr:$addr, I32:$cmp, AnyType:$value)>;

// AIV scalar and SIMT RMA have distinct ops and calling conventions.
def TlaDist_Tensor : Type<CPred<"::llvm::isa<::tla::TlaTensorType>($_self)">,
                          "!tla.tensor", "::tla::TlaTensorType">;

class TlaDist_P<string mnemonic> : TlaDist_Op<mnemonic, [MemoryEffects<[MemWrite]>]> {
  let arguments = (ins TlaDist_Tensor:$dst, AnyType:$value, I32:$pe);
  let hasVerifier = 1;
}
class TlaDist_G<string mnemonic> : TlaDist_Op<mnemonic, [MemoryEffects<[MemRead]>]> {
  let arguments = (ins TlaDist_Tensor:$src, I32:$pe);
  let results = (outs AnyType:$value);
  let hasVerifier = 1;
}
def TlaDist_POp : TlaDist_P<"p">;
def TlaDist_GOp : TlaDist_G<"g">;
def TlaDist_SimtPOp : TlaDist_P<"simt_p">;
def TlaDist_SimtGOp : TlaDist_G<"simt_g">;

class TlaDist_LinearCopy<string mnemonic, dag extra = (ins)>
    : TlaDist_Op<mnemonic, [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = !con((ins TlaDist_Tensor:$dst, TlaDist_Tensor:$src, I32:$count, I32:$pe), extra);
  let hasVerifier = 1;
}
def TlaDist_PutOp : TlaDist_LinearCopy<"put">;
def TlaDist_GetOp : TlaDist_LinearCopy<"get">;
def TlaDist_SimtPutOp : TlaDist_LinearCopy<"simt_put", (ins StrAttr:$scope)>;
def TlaDist_SimtGetOp : TlaDist_LinearCopy<"simt_get", (ins StrAttr:$scope)>;
def TlaDist_SimtPutNbiOp : TlaDist_LinearCopy<"simt_put_nbi", (ins Optional<I32>:$qp, StrAttr:$scope)>;
def TlaDist_SimtGetNbiOp : TlaDist_LinearCopy<"simt_get_nbi", (ins Optional<I32>:$qp, StrAttr:$scope)>;

def TlaDist_SimtQuietOp : TlaDist_Op<"simt_quiet", [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins I32:$pe, I32:$qp, StrAttr:$scope);
  let hasVerifier = 1;
}
