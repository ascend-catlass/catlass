/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

//===----------------------------------------------------------------------===//
// Architecture queries: the ``arch.*`` ops that report where the running code
// sits in the grid, and the SIMT thread facilities.
//
// These are not tied to one execution mode, which is why they are not in
// TlaSimdOps.td or TlaSimtOps.td. Each group below says where it applies.
//
// Included by Dialect/Tla/IR/Tla.td, the file mlir-tblgen is run on.
//===----------------------------------------------------------------------===//

// Deliberately not Pure: these controls must survive dead-code elimination.
def Tla_ProfStartOp : Tla_Op<"prof_start", []> {
  let summary = "Start best-effort device profiling at this position";
  let assemblyFormat = [{ attr-dict }];
}

def Tla_ProfEndOp : Tla_Op<"prof_end", []> {
  let summary = "End best-effort device profiling at this position";
  let assemblyFormat = [{ attr-dict }];
}

// Grid coordinates. Used by every kernel -- SIMD, SIMT, cube and mixed alike.
def Tla_GetSystemCycleOp : Tla_Op<"arch.get_system_cycle", []> {
  let summary = "Read the issuing core's raw system counter";
  let description = [{
    Return SYS_CNT as an i64 bit pattern. This Scalar-pipeline read is not
    Pure: repeated reads must not be eliminated or commoned. It does not
    synchronize other pipes or establish a shared clock between issuers.
  }];
  let results = (outs I64:$ticks);
  let assemblyFormat = [{ attr-dict `->` type($ticks) }];
  let hasVerifier = 1;
}

def Tla_BlockNumOp : Tla_Op<"arch.block_num", [Pure]> {
  let summary = "Block count";
  let description = [{
    Return the number of blocks (AI cores) in the launch as signless ``i32``.
    This is the grid extent, matching AscendC ``GetBlockNum()``; the per-block
    thread extents are ``tla.arch.thread_block_dim``.
  }];
  let results = (outs I32:$num);
  let assemblyFormat = [{
    attr-dict `->` type($num)
  }];
}

def Tla_SubBlockNumOp : Tla_Op<"arch.sub_block_num", [Pure]> {
  let summary = "Get the sub-block count for the executing core type";
  let description = [{
    Return the configured number of cores of the executing type per logical AI
    Core as signless i64. Evaluate separately in each split MIX function.
  }];
  let results = (outs I64:$num);
  let assemblyFormat = [{ attr-dict `->` type($num) }];
  let hasVerifier = 1;
}

def Tla_BlockIdxOp : Tla_Op<"arch.block_idx", [Pure]> {
  let summary = "Block index";
  let description = [{
    Return the current block index as signless ``i32``.
  }];
  let results = (outs I32:$index);
  let assemblyFormat = [{
    attr-dict `->` type($index)
  }];
}

// Which AIV sub-block of the pair this code runs on. Vector and mixed kernels;
// on a cube-only kernel there is no sub-block to name.
def Tla_SubBlockIdxOp : Tla_Op<"arch.sub_block_idx", [Pure]> {
  let summary = "Sub-block index";
  let description = [{
    Return the current sub-block index as signless ``i32``.
  }];
  let results = (outs I32:$index);
  let assemblyFormat = [{
    attr-dict `->` type($index)
  }];
}

// Thread coordinates. SIMT only: meaningful inside a ``tla.vec.func`` with
// ``mode = "simt"``.
def Tla_ArchLaneIdxOp : Tla_Op<"arch.lane_idx", [Pure]> {
  let summary = "SIMT lane index within the current warp";
  let description = [{
    Return the x-fastest linear thread index modulo 32 as signless ``i32``.
    Only available inside a ``tla.vec.func`` with ``mode = "simt"``.
  }];
  let results = (outs I32:$result);
  let hasVerifier = 1;
  let assemblyFormat = [{ attr-dict `->` type($result) }];
}

def Tla_ArchLanemaskOp : Tla_Op<"arch.lanemask", [Pure]> {
  let summary = "SIMT positional lane mask independent of thread activity";
  let arguments = (ins StrAttr:$mode);
  let results = (outs I32:$result);
  let hasVerifier = 1;
  let assemblyFormat = "$mode attr-dict `:` type($result)";
}

// Activity-dependent: unknown effects also prevent CSE across active sets.
// NoMemoryEffect alone would permit a dominating query to replace a branch query.
def Tla_ArchActivemaskOp : Tla_Op<"arch.activemask", []> {
  let summary = "Mask of lanes active at this SIMT instruction";
  let description = [{
    Return a bit for each currently active lane in the calling warp. Inactive
    lanes, including unlaunched lanes of a partial warp, contribute no bits.
    This query is convergent and must remain at its original control-flow site.
  }];
  let results = (outs I32:$result);
  let hasVerifier = 1;
  let assemblyFormat = [{ attr-dict `->` type($result) }];
}

// Activity-dependent: unknown effects prevent CSE across different active sets.
// NoMemoryEffect alone would allow a dominating ballot to replace a branch ballot.
class Tla_ArchVoteOp<string mnemonic, Type resultType> : Tla_Op<mnemonic, []> {
  let summary = "SIMT vote over predicates in the currently executing warp lanes";
  let arguments = (ins I1:$predicate);
  let results = (outs resultType:$result);
  let hasVerifier = 1;
  let assemblyFormat = "$predicate attr-dict `:` type($result)";
}

def Tla_ArchVoteBallotOp : Tla_ArchVoteOp<"arch.vote_ballot", I32>;
def Tla_ArchVoteAllOp : Tla_ArchVoteOp<"arch.vote_all", I1>;
def Tla_ArchVoteAnyOp : Tla_ArchVoteOp<"arch.vote_any", I1>;

def Tla_ThreadIdxOp : Tla_Op<"arch.thread_idx", [Pure]> {
  let summary = "SIMT thread index";
  let description = [{
    Return the current thread's ``(x, y, z)`` index inside its thread block as
    signless ``i32``. Only meaningful inside a ``tla.vec.func`` with
    ``mode = "simt"``; it lowers to the three separate
    ``hivm_regbaseintrins.thread_id_{x,y,z}`` intrinsics. Results with no uses
    are not materialized.
  }];
  let results = (outs I32:$x, I32:$y, I32:$z);
  let assemblyFormat = [{
    attr-dict `->` type($x) `,` type($y) `,` type($z)
  }];
}

def Tla_ThreadBlockDimOp : Tla_Op<"arch.thread_block_dim", [Pure]> {
  let summary = "SIMT thread-block dimensions";
  let description = [{
    Return the enclosing thread block's ``(x, y, z)`` extents as signless
    ``i32``. This is the SIMT thread geometry; the number of blocks in the
    launch is ``tla.arch.block_num``. Used components fold to constants when
    the enclosing SIMT region specifies the dimensions. Without that context,
    they lower to ``hivm_regbaseintrins.block_dim_{x,y,z}`` intrinsics.
  }];
  let results = (outs I32:$x, I32:$y, I32:$z);
  let assemblyFormat = [{
    attr-dict `->` type($x) `,` type($y) `,` type($z)
  }];
}

// Barrier across the threads of a block. SIMT only.
def Tla_SyncThreadsOp : Tla_Op<"arch.sync_threads", []> {
  let summary = "SIMT block-wide thread barrier";
  let description = [{
    Synchronize every thread of the enclosing ``tla.vec.func`` with
    ``mode = "simt"``. Required between a write and a read of shared data by
    different threads. Lowers to ``hivm_regbaseintrins.sync_threads``.
  }];
  let assemblyFormat = [{ attr-dict }];
}

// Intra-warp register exchange. SIMT only.
def Tla_ArchShuffleOp : Tla_Op<"arch.shuffle",
    [NoMemoryEffect, AllTypesMatch<["value", "result"]>]> {
  let summary = "SIMT intra-warp register exchange";
  let description = [{
    Return the ``value`` held by another thread of the same warp, without going
    through memory. ``mode`` says which lane is read: ``idx`` reads lane
    ``index`` of the group, ``up`` reads ``laneid - index``, ``down`` reads
    ``laneid + index``, and ``bfly`` reads ``laneid ^ index``.

    ``width`` splits the warp into contiguous groups of that many lanes; it must
    be a power of two in ``[2, 32]``. It does not change the set of threads that
    execute the op. Each mode bounds only the one edge its arithmetic can cross:
    ``up`` moves downward and checks the group's first lane, ``down`` moves
    upward and checks its last, and a lane whose source falls outside in the
    checked direction keeps its own value. ``bfly`` can cross either edge but is
    checked against the last lane only, so a mask of ``width`` or more reads a
    lower-numbered group rather than keeping the lane's own value. Confining a
    butterfly to one group is the caller's choice of ``index``, not a property
    this op enforces.

    ``index`` travels in a 5-bit control field, so it is carried exactly up to
    31 and wraps from 32 -- 33 would become 1 and read a neighbour. For ``up``,
    ``down`` and ``bfly`` the index is a distance or a mask, so a constant of 32
    or more is rejected; ``idx`` is exempt, since there it is a lane number and
    the masking is exactly the ``index % width`` this op documents. An index
    below 32 that sends a lane outside its group is a legal request, answered by
    leaving that lane its own value.

    ``value`` is signless because signedness is not a property of a bit pattern
    being moved: the frontend's unsigned types are shuffled as signless integers
    of the same width and carry their Python type through to the result.

    Lowers to the ``hivm_regbaseintrins.intr.hivm.shfl.{idx,up,down,bfly}.*``
    intrinsic for the value type. ``i32``, ``i64``, ``f32`` and ``f16`` have a
    native intrinsic; narrower integers and ``bf16`` are widened to ``i32`` and
    truncated back, which is exact because a shuffle moves bit patterns and does
    not interpret them.

    Deliberately not ``Pure``: the result depends on which threads reach the op,
    so hoisting it out of a branch or loop would change its meaning.
  }];
  let arguments = (ins
    AnyTypeOf<[I8, I16, I32, I64, F16, F32, BF16]>:$value,
    I32:$index,
    Tla_ShuffleModeAttr:$mode,
    DefaultValuedAttr<I32Attr, "32">:$width
  );
  let results = (outs AnyTypeOf<[I8, I16, I32, I64, F16, F32, BF16]>:$result);
  let hasVerifier = 1;
  let assemblyFormat = [{
    $mode $value `,` $index attr-dict `:` type($value)
  }];
}

// ``tla-prologue-epilogue`` calls the core-specific InitSocState bitcode helper
// at every HACC entry.

// Active-set dependent: leave effects unknown to prevent CSE across divergent
// control flow as well as speculation. NoMemoryEffect alone would allow CSE.
def Tla_ArchWarpReduceOp : Tla_Op<"arch.warp_reduce",
    [AllTypesMatch<["value", "result"]>]> {
  let summary = "SIMT reduction over the active lanes of a warp";
  let arguments = (ins Tla_ScalarValueType:$value, StrAttr:$kind, UnitAttr:$isUnsigned);
  let results = (outs Tla_ScalarValueType:$result);
  let hasVerifier = 1;
  let assemblyFormat = "$kind $value attr-dict `:` type($result)";
}

// Per-thread population count. SIMT only: counts the set bits of the 32- or
// 64-bit scalar value. The frontend's unsigned types arrive as signless
// integers of the same width; the helper ABI is __popc(unsigned int / unsigned
// long long), which returns int.
def Tla_ArchPopcOp : Tla_Op<"arch.popc", [Pure]> {
  let summary = "Per-thread population count of a 32- or 64-bit integer scalar";
  let description = [{
    Count the set bits in the 32-bit or 64-bit scalar ``value`` for one thread.
    The result is ``i32`` whatever the operand width; a 32-bit operand yields a
    count in ``[0, 32]`` and a 64-bit operand one in ``[0, 64]``. Only available
    inside a ``tla.vec.func`` with ``mode = "simt"``.

    Lowers to the ``_mlir_ciface_tla_simt_popc_u32`` / ``_u64`` bitcode helper,
    which calls the Ascend C SIMT ``__popc`` function.
  }];
  let arguments = (ins AnyTypeOf<[I32, I64]>:$value);
  let results = (outs I32:$result);
  let hasVerifier = 1;
  let assemblyFormat = "$value attr-dict `:` type($value) `->` type($result)";
}

def Tla_ArchDcachePrefetchOp : Tla_Op<"arch.dcache_prefetch", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Request one GM data-cache line on the issuing scalar core";
  let arguments = (ins Tla_PtrType:$address, I64:$byte_offset);
  let hasVerifier = 1;
  let assemblyFormat = "$address `,` $byte_offset attr-dict `:` qualified(type($address))";
}

// A bypass read is observable even when its result is unused or the same
// address is read twice. Leave its effects unknown to prevent DCE and CSE.
def Tla_ArchLoadBypassDcacheOp : Tla_Op<"arch.load_bypass_dcache", []> {
  let summary = "Read one integer from GM through the DCache bypass path";
  let arguments = (ins I64:$address);
  let results = (outs AnyInteger:$result);
  let assemblyFormat = "$address attr-dict `:` type($result)";
  let hasVerifier = 1;
}

def Tla_ArchStoreBypassDcacheOp : Tla_Op<"arch.store_bypass_dcache", [MemoryEffects<[MemWrite]>]> {
  let summary = "Write one GM integer scalar bypassing DCache";
  let arguments = (ins I64:$address, AnySignlessInteger:$value);
  let hasVerifier = 1;
  let assemblyFormat = "$address `,` $value attr-dict `:` type($value)";
}

// Cache maintenance changes the issuing scalar core's cache state.
def Tla_ArchDcciCachelineOp : Tla_Op<"arch.dcci_cacheline", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Clean and invalidate the one dcache line holding an address";
  let description = [{
    Write back the dcache line that contains ``address`` and then invalidate it,
    so a later access to that line reads global memory. The address selects one
    line; it need not be line-aligned, and nothing else in the dcache is
    touched.

    The operand is the GM byte address extracted from the DSL pointer.
    ``tla-lower-scalar-ops`` converts it to an addrspace(1) pointer and emits
    ``hivm.DCCI.DST`` with the single-line mode and ALL cache kind.

    This publishes one line; it is not a barrier and not cross-core
    synchronization. The caller still owes whatever flag/wait protocol the
    consumer needs.
  }];
  let arguments = (ins I64:$address);
  let assemblyFormat = [{ $address attr-dict }];
}

def Tla_ArchDcciUbCachelineOp : Tla_Op<"arch.dcci_ub_cacheline", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Clean and invalidate the one UB dcache line holding an address";
  let description = [{
    Write back and invalidate the UB dcache line containing the byte address.
    This UB single-cache-line operation is available only on AIV and requires
    CTRL[49] to be enabled before maintenance. It emits ``hivm.DCCI.DST.UB``.
  }];
  let arguments = (ins I64:$address);
  let hasVerifier = 1;
  let assemblyFormat = [{ $address attr-dict }];
}

def Tla_ArchDcciCachelinesOp : Tla_Op<"arch.dcci_cachelines", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Clean and invalidate every valid dcache line of one domain";
  let description = [{
    Write back and invalidate all valid dcache lines belonging to ``target`` on
    the issuing core. There is no address and no line count: the domain is the
    whole unit of work.

    ``target`` is a ``tla.dcci_target``: ``all`` covers the core's whole
    dcache, ``gm_l2`` the GM-addressed lines (native OUT), ``st_atomic``
    the lines used by scalar atomic stores. ``ub`` cleans and invalidates every
    valid cache line holding a UB address on the current AIV.
    UB is AIV-only and requires CTRL[49] to be enabled before maintenance.

    ``tla-lower-scalar-ops`` rewrites this into ``hivm.dcci`` with mode
    ``all_cache_lines`` and the matching data cache kind. There is no address to
    carry, so that op's optional memref operand stays empty and HIVM's own
    lowering materializes the address-0 placeholder the native entire-domain API
    passes.
  }];
  let arguments = (ins Tla_DcciTargetAttr:$target);
  let hasVerifier = 1;
  let assemblyFormat = [{ $target attr-dict }];
}

def Tla_ArchDciOp : Tla_Op<"arch.dci", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Invalidate the whole local dcache without writing it back";
  let description = [{
    Mark every line of the issuing core's dcache invalid, discarding dirty data
    instead of writing it back, so later accesses reload from global memory.
    Ascend 950PR / 950DT (arch 3510) has the instruction; A2 and A3 do not.

    This is not a faster publication: every dirty line is lost, including
    scalar writes this kernel never named, such as compiler spills. Use it only
    where discarding those values is the intent.

    Issue a DSB_ALL data barrier before this operation to wait for preceding
    memory accesses. Use ``tla.arch.dcci_cachelines`` to write back dirty
    lines before invalidation.
  }];
  let assemblyFormat = [{ attr-dict }];
}

//===----------------------------------------------------------------------===//
// The AIV AR register holds the byte count recorded by vector compression.
//
// Neither is Pure or speculatable. The read observes a register that vector
// instructions write, so CSE across such a sequence would report a stale count;
// the clear is wanted for its effect alone, so an effect-free spelling would let
// DCE drop it. Leaving the effects unknown is what keeps both in place.
//===----------------------------------------------------------------------===//

def Tla_ArchGetArOp : Tla_Op<"arch.get_ar", []> {
  let summary = "Read the AR special register of this AIV";
  let description = [{
    Return the AR byte count recorded by vector compression as a signless ``i64``.

    This runs on the scalar unit and must be placed outside ``tla.vec.func``,
    after the vector sequence that produces the count has completed. Completion
    is the caller's: the op reads the register, it does not wait for the vector
    pipe.

    ``tla-lower-scalar-ops`` rewrites this into a call to
    ``_mlir_ciface_tla_get_ar``, which carries the native AR read.
  }];
  let results = (outs I64:$count);
  let assemblyFormat = [{ attr-dict `->` type($count) }];
}

def Tla_ArchClearArOp : Tla_Op<"arch.clear_ar", []> {
  let summary = "Clear the AR special register of this AIV to zero";
  let description = [{
    Set AR to zero before a compression sequence records its byte count.

    Two placements, with two lowerings:

      * Inside a SIMD ``tla.vec.func``, ``tla-vector-region-simd`` emits a call
        to ``squeeze_stream_clear`` into the vector helper it outlines,
        so the clear sits in the same vector function as the stores that
        populate AR. This is the placement the native API documents.
      * Directly in ``tla.vector()``, ``tla-lower-scalar-ops`` emits a call to
        ``_mlir_ciface_tla_clear_ar``, whose helper opens a vector function of
        its own around the clear.

    A ``tla.vec.func`` whose body is nothing but this op has no tile work to
    outline and is flattened into the enclosing ``tla.vector()``, where the
    second lowering picks it up; the clear survives either way.
  }];
  let assemblyFormat = [{ attr-dict }];
}

// These operations observe or change the issuing core's instruction-cache state.
def Tla_ArchICachePrefetchOp : Tla_Op<"arch.icache_prefetch", []> {
  let arguments = (ins I64Attr:$prefetchUnits);
  let hasVerifier = 1;
  let assemblyFormat = "$prefetchUnits attr-dict";
}

def Tla_ArchGetICachePrefetchStatusOp : Tla_Op<"arch.get_icache_prefetch_status", []> {
  let results = (outs I64:$result);
  let hasVerifier = 1;
  let assemblyFormat = "attr-dict `->` type($result)";
}

// Explicit CTRL observations and updates are ordered, including across opaque calls.
def Tla_ArchGetCtrlOp : Tla_Op<"arch.get_ctrl", []> {
  let arguments = (ins I32Attr:$lo, I32Attr:$hi);
  let results = (outs I64:$value);
  let hasVerifier = 1;
  let assemblyFormat = "attr-dict";
}

def Tla_ArchSetCtrlOp : Tla_Op<"arch.set_ctrl", []> {
  let arguments = (ins I64:$bits, I64Attr:$mask);
  let hasVerifier = 1;
  let assemblyFormat = "$bits attr-dict";
}

//===----------------------------------------------------------------------===//
// Scalar PIPE_S atomics on a global-memory element address.
//
// PIPE_S has no per-lane address state: one dynamic execution updates one
// address. The pointer carries the element type and address space, exactly
// as the SIMT counterpart does, so the caller computes the element address and
// the operation performs no coordinate folding. Both ops return the value the
// instruction replaced (the fetching form).
//===----------------------------------------------------------------------===//

def Tla_ArchAtomicAddOp : Tla_Op<"arch.atomic_add", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Scalar PIPE_S atomic add on a global-memory element address";
  let description = [{
    Atomically add one scalar to the global-memory element ``ptr`` addresses on
    PIPE_S, from the scalar part of a ``tla.vector`` or ``tla.cube`` region:
    called directly in either region, never inside a ``tla.vec.func``. No
    coordinate is folded: the pointer is the element address, usually
    ``t.ptr_with_coord`` for the first element of a view, or another pointer
    built inside the region.

    The pointee fixes the element type: ``i32``, ``ui32``, ``i64``, ``ui64``
    or ``f32``, and the address space must be ``gm``. The operation returns the
    value it replaced; a returned ``ui32``/``ui64`` value can be written
    straight back to a tensor of the same type.

    The arch-op lowering pass (``tla-lower-block-idx``) rewrites the operation
    into ``llvm.inttoptr`` + ``llvm.call_intrinsic
    "llvm.hivm.atom.ADD.G.<type>"``; ``tla-lower-ptr`` only turns its
    ``!tla.ptr`` operand into an i64 byte address.
  }];
  let arguments = (ins Tla_PtrType:$ptr, Tla_ScalarValueType:$value);
  let results = (outs Tla_ScalarValueType:$result);
  let hasVerifier = 1;
  let assemblyFormat = [{
    $ptr `,` $value attr-dict `:` qualified(type($ptr)) `,` type($value) `->` type($result)
  }];
}

def Tla_ArchAtomicExchOp : Tla_Op<"arch.atomic_exch", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Scalar PIPE_S atomic exchange on a global-memory element address";
  let description = [{
    Atomically replace the global-memory element ``ptr`` addresses with
    ``value`` on PIPE_S and return the replaced value, from a ``tla.vector`` or
    ``tla.cube`` region. Address semantics match ``tla.arch.atomic_add``: the
    pointer is the element address and no coordinate is folded.

    The pointee must be ``ui32`` or ``ui64`` and in ``gm``; these are the forms
    the hardware exchange instruction provides. The arch-op lowering pass
    (``tla-lower-block-idx``) rewrites the operation into
    ``llvm.hivm.atom.EXCH.G.<u32|u64>``.
  }];
  let arguments = (ins Tla_PtrType:$ptr, Tla_ScalarValueType:$value);
  let results = (outs Tla_ScalarValueType:$result);
  let hasVerifier = 1;
  let assemblyFormat = [{
    $ptr `,` $value attr-dict `:` qualified(type($ptr)) `,` type($value) `->` type($result)
  }];
}

// Scalar GM atomic compare-and-swap on PIPE_S. Not Pure: each call is a
// read-modify-write of one global address, and CSE or LICM must not merge or
// hoist repeated updates. ``tla-lower-ptr`` rewrites the ``!tla.ptr`` operand
// to an i64 byte address; ``tla-lower-scalar-ops`` then emits an ALWAYS_INLINE
// call into ``bc/Scalar/atomic.cpp``.
def Tla_ArchAtomicCasOp : Tla_Op<"arch.atomic_cas", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Scalar compare-and-swap of one global-memory element";
  let description = [{
    Atomically read ``old = *ptr``. Write ``value`` only when ``old`` equals
    ``compare``; otherwise leave the element unchanged. Always return ``old``.

    The address is a ``gm`` ``!tla.ptr`` before ``tla-lower-ptr``, and an i64
    byte address afterwards. Only ``ui32`` (4-byte aligned) and ``ui64``
    (8-byte aligned) are supported. The op runs on the scalar unit of AIC or
    AIV and must not appear inside ``tla.vec.func``.
  }];
  let arguments = (ins AnyTypeOf<[Tla_PtrType, I64]>:$ptr,
                       Tla_ScalarValueType:$compare,
                       Tla_ScalarValueType:$value);
  let results = (outs Tla_ScalarValueType:$result);
  let hasVerifier = 1;
  let assemblyFormat = [{
    $ptr `,` $compare `,` $value attr-dict `:`
    qualified(type($ptr)) `,` type($compare) `,` type($value) `->` type($result)
  }];
}

// Scalar GM atomic max/min on PIPE_S. These are not Pure: each one is a
// read-modify-write of one global address, and CSE or LICM must not merge or
// hoist repeated updates. ``tla-lower-ptr`` rewrites the ``!tla.ptr`` operand
// to an i64 byte address; ``tla-lower-scalar-ops`` then emits an ALWAYS_INLINE
// call into ``bc/Scalar/atomic.cpp``. The value type selects the signed,
// unsigned, or floating-point implementation.
def Tla_ArchAtomicMaxOp : Tla_Op<"arch.atomic_max", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Scalar atomic maximum of one global-memory element";
  let description = [{
    Atomically replace the global element ``ptr`` addresses with the maximum of
    its current value and ``value``, using the signed, unsigned, or float
    comparison of the element type, and return the previous value.

    The address is a ``gm`` ``!tla.ptr`` before ``tla-lower-ptr``, and an i64
    byte address afterwards. The op runs on the scalar unit
    of AIC or AIV and must not appear inside ``tla.vec.func``.
  }];
  let arguments = (ins AnyTypeOf<[Tla_PtrType, I64]>:$ptr,
                       Tla_ScalarValueType:$value);
  let results = (outs Tla_ScalarValueType:$result);
  let hasVerifier = 1;
  let assemblyFormat = [{
    $ptr `,` $value attr-dict `:` qualified(type($ptr)) `,` type($value) `->` type($result)
  }];
}

def Tla_ArchAtomicMinOp : Tla_Op<"arch.atomic_min", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Scalar atomic minimum of one global-memory element";
  let description = [{
    Atomically replace the global element ``ptr`` addresses with the minimum of
    its current value and ``value``, using the signed, unsigned, or float
    comparison of the element type, and return the previous value.

    Address and placement rules match ``tla.arch.atomic_max``.
  }];
  let arguments = (ins AnyTypeOf<[Tla_PtrType, I64]>:$ptr,
                       Tla_ScalarValueType:$value);
  let results = (outs Tla_ScalarValueType:$result);
  let hasVerifier = 1;
  let assemblyFormat = [{
    $ptr `,` $value attr-dict `:` qualified(type($ptr)) `,` type($value) `->` type($result)
  }];
}

//===----------------------------------------------------------------------===//
// Runtime system resource and variable queries.
//===----------------------------------------------------------------------===//

def Tla_ArchDynamicUbSizeOp : Tla_Op<"arch.dynamic_ub_size", [Pure]> {
  let summary = "Return the launch-time dynamic Unified Buffer size in bytes";
  let description = [{
    Return the dynamic Unified Buffer size in bytes requested at kernel launch
    (``ub=``) as a signless ``i32``.

    ``tla-lower-ptr`` folds this op to ``0`` when the kernel declares no dynamic
    UB region (``tla.dynamic_ub_base``), or lowers it to a hidden ``i64`` kernel
    argument carrying the launch ``ub=`` byte count truncated to ``i32``.

    The value is constant for the lifetime of a kernel launch, so the op is
    marked ``Pure`` and repeated reads may be merged or hoisted.
  }];
  let results = (outs I32:$size);
  let hasVerifier = 1;
  let assemblyFormat = [{ attr-dict `->` type($size) }];
}

def Tla_ArchGetProgramCounterOp : Tla_Op<"arch.get_program_counter", []> {
  let summary = "Read the issuing core's scalar program counter (low 48 bits)";
  let description = [{
    Return the issuing core's current scalar program counter with the low 48
    bits preserved and upper 16 bits zeroed as a signless ``i64``.

    Keep this op non-``Pure`` to preserve PC reads during IR lowering.
    The backend may share a PC read instruction across source call sites.
  }];
  let results = (outs I64:$pc);
  let hasVerifier = 1;
  let assemblyFormat = [{ attr-dict `->` type($pc) }];
}
