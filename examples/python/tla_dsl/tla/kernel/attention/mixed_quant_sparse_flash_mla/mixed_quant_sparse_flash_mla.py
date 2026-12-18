# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Mixed-quantized sparse flash MLA for CATLASS Python."""

from __future__ import annotations
import ast
import builtins
import inspect
import linecache
from dataclasses import dataclass
from functools import lru_cache, wraps
import torch
import torch_npu
import catlass.tla as tla
from catlass.tla.runtime import from_dlpack


def _vector_layout(count, stride):
    return tla.make_layout(tla.make_shape(count), tla.make_stride(stride))


def _matrix_layout(rows, cols, row_stride, col_stride, tag=None):
    shape = tla.make_shape(rows, cols)
    stride = tla.make_stride(row_stride, col_stride)
    if tag is None:
        return tla.make_layout(shape, stride)
    return tla.make_layout(shape, stride, layoutTag=tag)


def _vector_tensor(ptr, count, stride):
    return tla.make_tensor(ptr, _vector_layout(count, stride))


def _matrix_tensor(ptr, rows, cols, row_stride, col_stride, tag=None):
    return tla.make_tensor(ptr, _matrix_layout(rows, cols, row_stride, col_stride, tag))


def _vector_view(tensor, start, count):
    return tla.tile_view(tensor, tla.make_shape(count), tla.make_coord(start))


def _matrix_view(tensor, row, col, rows, cols):
    return tla.tile_view(tensor, tla.make_shape(rows, cols), tla.make_coord(row, col))


def _matrix_tile(tensor, row, col, rows, cols):
    return tla.get_tile(tensor, tla.make_coord(row, col), tla.make_shape(rows, cols))


@tla.jit
def _locate_query(cu_q, task, g_split: tla.Constexpr[int], num_seqs: tla.Constexpr[int]):
    """Map a flattened query and head-group task to its sequence row."""
    tok = task // g_split
    seq = tla.as_numeric(0)
    rowq = tok
    for batch in static_range(1, num_seqs):
        if tok >= cu_q[batch]:
            seq = batch
            rowq = tok - cu_q[batch]
    return (tok, seq, rowq)


@tla.jit
def _query_half_slots(task_index):
    first = task_index + task_index
    slot_a = first - first // 3 * 3
    second = first + 1
    return slot_a, second - second // 3 * 3


@tla.jit
def _clamp_row_count(count, limit):
    if count < 0:
        count = tla.as_numeric(0)
    if count > limit:
        count = tla.as_numeric(limit)
    return count


@tla.jit
def _wait_both_aiv(flag, pipe):
    tla.cross_core_wait_flag(flag, pipe, aiv_id=0)
    tla.cross_core_wait_flag(flag, pipe, aiv_id=1)


@tla.jit
def _set_both_aiv(flag, pipe):
    tla.cross_core_set_flag(flag, pipe, aiv_id=0)
    tla.cross_core_set_flag(flag, pipe, aiv_id=1)


@tla.jit
def _signal_pipe(flag):
    tla.set_flag(flag)
    tla.wait_flag(flag)


def _device_variant(body, **feature):
    """Specialize a declaration with one static pipeline variant.

    The returned ``specialize`` is invoked explicitly
    (``_device_variant(...)(declaration)``) rather than used as a decorator:
    the CATLASS frontend requires the result to stay a ``TlaJitFunction``,
    which a plain wrapper function cannot provide.  The declaration's metadata
    is still copied with ``functools.wraps``, while the framework's
    ``__wrapped__`` link to the generated body is preserved for compilation.
    """

    class Select(ast.NodeTransformer):
        def _condition(self, node):
            if isinstance(node, ast.Name):
                return feature.get(node.id)
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
                inner = self._condition(node.operand)
                if inner is not None:
                    return not inner
            return None

        def visit_If(self, node):
            condition = self._condition(node.test)
            if condition is None:
                return self.generic_visit(node)
            return self._statements(node.body if condition else node.orelse)

        def visit_IfExp(self, node):
            condition = self._condition(node.test)
            if condition is None:
                return self.generic_visit(node)
            return self.visit(node.body if condition else node.orelse)

        def _statements(self, statements):
            chosen = []
            for statement in statements:
                result = self.visit(statement)
                if isinstance(result, list):
                    chosen.extend(result)
                else:
                    chosen.append(result)
            return chosen

    def specialize(declaration):
        signature = ast.parse(inspect.getsource(declaration)).body[0]
        template = ast.parse(inspect.getsource(body)).body[0]
        signature.body = Select()._statements(template.body)
        # Keep the generated source available to the CATLASS frontend.
        marker = "tla.kernel" if _is_kernel else "tla.jit"
        signature.decorator_list = [ast.parse(marker, mode="eval").body]
        rendered = ast.unparse(ast.fix_missing_locations(signature)) + "\n"
        filename = f"{__file__}::{signature.name}"
        linecache.cache[filename] = (
            len(rendered),
            None,
            rendered.splitlines(keepends=True),
            filename,
        )
        binding = {}
        exec(compile(rendered, filename, "exec"), globals(), binding)
        compiled = binding[signature.name]
        generated_fn = getattr(compiled, "__wrapped__", None)
        # Copy the declared metadata, then restore the CATLASS frontend's unwrap
        # link so compilation still resolves the generated body.
        compiled = wraps(declaration)(compiled)
        if generated_fn is not None:
            compiled.__wrapped__ = generated_fn
        return compiled

    _is_kernel = feature.pop("kernel", False)
    return specialize


def static_range(start, stop=None):
    if stop is None:
        return tuple(builtins.range(int(start)))
    return tuple(builtins.range(int(start), int(stop)))


_BLOCK_SYNC_AIC_SOURCE = r"""
#include "kernel_operator.h"

extern "C" {
[aicore] __attribute__((always_inline)) void tla_sync_all_cores_aic() {
  AscendC::SyncAll<false>();
}
}
"""
_BLOCK_SYNC_AIV_SOURCE = r"""
#include "kernel_operator.h"

extern "C" {
[aicore] __attribute__((always_inline)) void tla_sync_all_cores_aiv() {
  AscendC::SyncAll<false>();
}
}
"""


@tla.extern(source=_BLOCK_SYNC_AIC_SOURCE, name="tla_sync_all_cores_aic")
def sync_all_cores_aic() -> None: ...


@tla.extern(source=_BLOCK_SYNC_AIV_SOURCE, name="tla_sync_all_cores_aiv")
def sync_all_cores_aiv() -> None: ...


HEAD_DIM = 512
Q_ROWS = 64
KV_BLOCK = 128
D_CHUNK = 128
_DECODE_K_PREFIX = 2 * D_CHUNK
NUM_D_CHUNKS = 4
Q_HALF = 256
KV_SLOTS = 3
P_SLOTS = 2
_SWA_CACHE_WRITE_PHASES = 4
_SWA_CACHE_ROW_BUDGET = 1824
KV_UNIT = 16
IDX_RING_SLOTS = 2
IDX_RING_STRIDE = 72
MIN_F = -3.4028234663852886e38
INIT_POP_ELE = 512
# Rows borrowed from the adjacent query tile; the remaining KV_UNIT rows are staged separately.
SHARE_ROWS = KV_BLOCK - KV_UNIT
# mmad fractal height used to pad partial row counts.
FRACTAL_ROWS = 16
# int32 record stride of the folded topk array (the role field follows at +1).
TOPK_STRIDE = 8
# Upper bound for the paired DataCopyPad source stride.
PAIR_DELTA_LIMIT = 1 << 30
# Dequantized record layout: nope values start at column 128, scales at 288.
REC_VALUES_OFFSET = 128
REC_SCALE_OFFSET = 288
CMP_BLK_SMALL = 32
CMP_BLK_MEDIUM = 64
CMP_BLK_LARGE = 128
CHUNK_ROWS_PAIRED = 9
CHUNK_ROWS_LINEAR = 8
CHUNK_ROWS_WIDE = 4


def _align16(value):
    return (value + FRACTAL_ROWS - 1) // FRACTAL_ROWS * FRACTAL_ROWS


def _align64(value):
    return (value + VL - 1) // VL * VL


@dataclass
class Sync:
    s_ready: object
    s_free: object
    p_ready: object
    o_ready: object
    o_free: object
    q_vector_ready: object
    q_vector_free: object
    kv_l1_free: object
    kv_stage_ready: object
    q_l1_ready: object
    q_second_free: object
    q_second_ready: object
    q_l0a_free: object
    k_l1_ready0: object
    k_l1_ready1: object
    k_l1_ready2: object
    k_l0b_free0: object
    k_l0b_free1: object
    k_l0b_free2: object
    s_mm_ready: object
    s_mm_ready1: object
    s_fix_done: object
    s_fix_done1: object
    o_mm_ready0: object
    o_mm_ready1: object
    o_fix_done0: object
    o_fix_done1: object
    p_data_ready: object
    lse_v_mte3: object
    lse_mte3_v: object
    kv_mte2_mte3_0: object
    kv_mte2_mte3_1: object
    kv_mte3_mte2_0: object
    kv_mte3_mte2_1: object
    init_mte3_v: object
    init_v_mte3: object
    phy_m2v: object
    phy_s2v: object
    phy_v_mte3: object
    phy_m3v: object
    phy_m3s: object
    phy_vs: object
    m_dq_rec0: object
    m_dq_rec1: object
    m_dq_out0: object
    m_dq_out1: object
    idx_m2s0: object
    idx_m2s1: object
    idx_s2m0: object
    idx_s2m1: object
    bc_m3m2: object
    bc_m3v: object
    bc_m2v: object
    bc_v2m: object
    bc_v3m: object
    p_free: object
    m_l0a0: object
    m_l0a1: object
    m_l0b0: object
    m_l0b1: object
    m_o16: object
    m_p: object
    m_sink: object
    m_l0c_o0: object
    m_l0c_o1: object
    ab_ready0: object
    ab_ready1: object
    ab_free0: object
    ab_free1: object
    s2_mte2: object
    s2_rendezvous: object


@dataclass
class Bufs:
    l1_p: object
    l1_q: object
    l1_k: object
    l1_ori: object
    l0a0: object
    l0a1: object
    l0b0: object
    l0b1: object
    l0c_s: object
    l0c_o: object
    ub_s: object
    ub_p: object
    ub_otmp_full: object
    ub_o: object
    ub_o16: object
    ub_sink: object
    ub_max: object
    ub_sum: object
    ub_dm: object
    ub_kv0: object
    ub_kv1: object
    ub_init: object
    ub_pv_stats: object
    ub_init_lse: object
    ub_phy_idx: object
    ub_phy_bt: object
    ub_phy_addr: object
    ub_idx_ring: object
    ub_bc_prev: object
    ub_bc_max: object
    ub_bc_sum: object
    ub_bc_w: object
    q_rows: object
    p_stride: object
    kv_slots: object
    seg_out: object


@tla.jit
def compute_need_init(cu_q, cu_kv, num_seqs, ori_mask_mode, ori_template):
    need_init = tla.as_numeric(0)
    if ori_template == 1:
        need_init = tla.as_numeric(1)
    elif ori_mask_mode == 0:
        need_init = tla.as_numeric(1)
    else:
        for b in static_range(num_seqs):
            s1 = cu_q[b + 1] - cu_q[b]
            s2 = cu_kv[b + 1] - cu_kv[b]
            if s1 > s2:
                need_init = tla.as_numeric(1)
    return need_init


@tla.jit
def declare_sync(
    need_rendezvous: bool = False,
    need_idx_ring: bool = False,
    need_lse_war: bool = False,
    need_fused_dequant: bool = False,
    two_q_slots: bool = False,
    direct_kv: bool = False,
    vector_query: bool = False,
) -> Sync:
    def cross(name, mode=4):
        return tla.cross_flag(name, mode=mode)

    return Sync(
        s_ready=cross("smla_s_ready"),
        s_free=cross("smla_s_free"),
        p_ready=cross("smla_p_ready"),
        o_ready=cross("smla_o_ready"),
        o_free=cross("smla_o_free"),
        kv_stage_ready=cross("smla_kv_stage_ready"),
        kv_l1_free=cross("smla_kv_l1_free") if direct_kv else None,
        q_vector_ready=cross("smla_q_vector_ready") if vector_query else None,
        q_vector_free=cross("smla_q_vector_free") if vector_query else None,
        s2_rendezvous=cross("smla_s2_rendezvous", mode=0) if need_rendezvous else None,
        q_second_free=tla.flag("q_second_free", tla.pipes.MTE1, tla.pipes.MTE2, id=4) if two_q_slots else None,
        q_second_ready=tla.flag("q_second_ready", tla.pipes.MTE2, tla.pipes.MTE1, id=6) if two_q_slots else None,
        q_l1_ready=tla.flag("smla_q_l1_ready", tla.pipes.MTE2, tla.pipes.MTE1, id=0),
        q_l0a_free=tla.flag("smla_q_l0a_free", tla.pipes.MTE1, tla.pipes.MTE2, id=0),
        k_l1_ready0=tla.flag("smla_k_l1_ready0", tla.pipes.MTE2, tla.pipes.MTE1, id=1),
        k_l1_ready1=tla.flag("smla_k_l1_ready1", tla.pipes.MTE2, tla.pipes.MTE1, id=2),
        k_l1_ready2=tla.flag("smla_k_l1_ready2", tla.pipes.MTE2, tla.pipes.MTE1, id=3),
        k_l0b_free0=tla.flag("smla_k_l0b_free0", tla.pipes.MTE1, tla.pipes.MTE2, id=1),
        k_l0b_free1=tla.flag("smla_k_l0b_free1", tla.pipes.MTE1, tla.pipes.MTE2, id=2),
        k_l0b_free2=tla.flag("smla_k_l0b_free2", tla.pipes.MTE1, tla.pipes.MTE2, id=3),
        s_mm_ready=tla.flag("smla_s_mm_ready", tla.pipes.CUBE, tla.pipes.FIX, id=0),
        s_mm_ready1=tla.flag("smla_s_mm_ready1", tla.pipes.CUBE, tla.pipes.FIX, id=3),
        s_fix_done=tla.flag("smla_s_fix_done", tla.pipes.FIX, tla.pipes.CUBE, id=0),
        s_fix_done1=tla.flag("smla_s_fix_done1", tla.pipes.FIX, tla.pipes.CUBE, id=3),
        o_mm_ready0=tla.flag("smla_o_mm_ready0", tla.pipes.CUBE, tla.pipes.FIX, id=1),
        o_mm_ready1=tla.flag("smla_o_mm_ready1", tla.pipes.CUBE, tla.pipes.FIX, id=2),
        o_fix_done0=tla.flag("smla_o_fix_done0", tla.pipes.FIX, tla.pipes.CUBE, id=1),
        o_fix_done1=tla.flag("smla_o_fix_done1", tla.pipes.FIX, tla.pipes.CUBE, id=2),
        p_data_ready=tla.flag("smla_p_data_ready", tla.pipes.VECTOR, tla.pipes.MTE3, id=2),
        lse_v_mte3=tla.flag("smla_lse_v_mte3", tla.pipes.VECTOR, tla.pipes.MTE3, id=3),
        lse_mte3_v=tla.flag("smla_lse_mte3_v", tla.pipes.MTE3, tla.pipes.VECTOR, id=6) if need_lse_war else None,
        kv_mte2_mte3_0=tla.flag("smla_kv_m2m3_0", tla.pipes.MTE2, tla.pipes.MTE3, id=0),
        kv_mte2_mte3_1=tla.flag("smla_kv_m2m3_1", tla.pipes.MTE2, tla.pipes.MTE3, id=1),
        kv_mte3_mte2_0=tla.flag("smla_kv_m3m2_0", tla.pipes.MTE3, tla.pipes.MTE2, id=4),
        kv_mte3_mte2_1=tla.flag("smla_kv_m3m2_1", tla.pipes.MTE3, tla.pipes.MTE2, id=5),
        init_mte3_v=tla.flag("smla_init_mte3_v", tla.pipes.MTE3, tla.pipes.VECTOR, id=0),
        init_v_mte3=tla.flag("smla_init_v_mte3", tla.pipes.VECTOR, tla.pipes.MTE3, id=4),
        phy_m2v=tla.flag("smla_phy_m2v", tla.pipes.MTE2, tla.pipes.VECTOR, id=1),
        phy_s2v=tla.flag("smla_phy_s2v", tla.pipes.SCALAR, tla.pipes.VECTOR, id=2),
        phy_v_mte3=tla.flag("smla_phy_v_mte3", tla.pipes.VECTOR, tla.pipes.MTE3, id=5),
        phy_m3v=tla.flag("smla_phy_m3v", tla.pipes.MTE3, tla.pipes.VECTOR, id=4),
        phy_m3s=tla.flag("smla_phy_m3s", tla.pipes.MTE3, tla.pipes.SCALAR, id=0),
        phy_vs=tla.flag("smla_phy_vs", tla.pipes.VECTOR, tla.pipes.SCALAR, id=1),
        idx_m2s0=tla.flag("smla_idx_m2s0", tla.pipes.MTE2, tla.pipes.SCALAR, id=2) if need_idx_ring else None,
        idx_m2s1=tla.flag("smla_idx_m2s1", tla.pipes.MTE2, tla.pipes.SCALAR, id=3) if need_idx_ring else None,
        idx_s2m0=tla.flag("smla_idx_s2m0", tla.pipes.SCALAR, tla.pipes.MTE2, id=6) if need_idx_ring else None,
        idx_s2m1=tla.flag("smla_idx_s2m1", tla.pipes.SCALAR, tla.pipes.MTE2, id=7) if need_idx_ring else None,
        bc_m3m2=tla.flag("smla_bc_m3m2", tla.pipes.MTE3, tla.pipes.MTE2, id=6),
        bc_m3v=tla.flag("smla_bc_m3v", tla.pipes.MTE3, tla.pipes.VECTOR, id=5),
        bc_m2v=tla.flag("smla_bc_m2v", tla.pipes.MTE2, tla.pipes.VECTOR, id=3),
        bc_v2m=tla.flag("smla_bc_v2m", tla.pipes.VECTOR, tla.pipes.MTE2, id=7),
        p_free=cross("smla_p_free"),
        bc_v3m=tla.flag("smla_bc_v3m", tla.pipes.VECTOR, tla.pipes.MTE3, id=6),
        ab_ready0=tla.flag("smla_ab_ready0", tla.pipes.MTE1, tla.pipes.CUBE, id=4),
        ab_ready1=tla.flag("smla_ab_ready1", tla.pipes.MTE1, tla.pipes.CUBE, id=5),
        ab_free0=tla.flag("smla_ab_free0", tla.pipes.CUBE, tla.pipes.MTE1, id=4),
        ab_free1=tla.flag("smla_ab_free1", tla.pipes.CUBE, tla.pipes.MTE1, id=5),
        s2_mte2=cross("smla_s2_mte2", mode=0),
        m_dq_rec0=tla.mutex("smla_dq_rec0", id=9) if need_fused_dequant else None,
        m_dq_rec1=tla.mutex("smla_dq_rec1", id=10) if need_fused_dequant else None,
        m_dq_out0=tla.mutex("smla_dq_out0", id=11) if need_fused_dequant else None,
        m_dq_out1=tla.mutex("smla_dq_out1", id=12) if need_fused_dequant else None,
        m_l0a0=tla.mutex("smla_l0a0", id=0),
        m_l0a1=tla.mutex("smla_l0a1", id=1),
        m_l0b0=tla.mutex("smla_l0b0", id=2),
        m_l0b1=tla.mutex("smla_l0b1", id=3),
        m_o16=tla.mutex("smla_o16", id=4),
        m_p=tla.mutex("smla_p", id=5),
        m_sink=tla.mutex("smla_sink", id=6),
        m_l0c_o0=tla.mutex("smla_l0c_o0", id=7),
        m_l0c_o1=tla.mutex("smla_l0c_o1", id=8),
    )


@tla.jit
def init_sync(
    sync: Sync,
    pre_phy_vs: bool = False,
    pre_idx_ring: bool = False,
) -> None:
    with tla.cube():
        tla.set_flag(sync.q_l0a_free)
        tla.set_flag(sync.k_l0b_free0)
        tla.set_flag(sync.k_l0b_free1)
        tla.set_flag(sync.k_l0b_free2)
        tla.set_flag(sync.ab_free0)
        tla.set_flag(sync.ab_free1)
        tla.set_flag(sync.s_fix_done)
        tla.set_flag(sync.s_fix_done1)
        tla.set_flag(sync.o_fix_done0)
        tla.set_flag(sync.o_fix_done1)
    with tla.vector():
        tla.set_flag(sync.kv_mte3_mte2_0)
        tla.set_flag(sync.kv_mte3_mte2_1)
        if pre_phy_vs:
            tla.set_flag(sync.phy_vs)
        if pre_idx_ring:
            tla.set_flag(sync.idx_s2m0)
            tla.set_flag(sync.idx_s2m1)
        _set_both_aiv(sync.s_free, tla.pipes.VECTOR)
        _set_both_aiv(sync.o_free, tla.pipes.VECTOR)


@tla.jit
def init_sync_preload(sync: Sync) -> None:
    with tla.vector():
        _set_both_aiv(sync.s_free, tla.pipes.VECTOR)


_ATTENTION_UB_BYTES = 248 * 1024


class _UbPhase:
    """View a shared UB arena from one synchronized phase."""

    def __init__(self, storage):
        self.storage = storage
        self.offset = 0

    def take(self, count, dtype, alignment):
        start = (self.offset + alignment - 1) // alignment * alignment
        self.offset = start + int(count) * (int(dtype.width) // 8)
        if self.offset > _ATTENTION_UB_BYTES:
            raise ValueError(f"attention phase requires {self.offset} bytes of UB")
        return tla.recast_ptr(self.storage + start, dtype=dtype)


def _take_ub(arena, count, dtype, alignment):
    if arena is None:
        return tla.allocate(count, dtype, tla.AddressSpace.ub, alignment)
    return arena.take(count, dtype, alignment)


def _phase_view(storage):
    return None if storage is None else _UbPhase(storage)


@tla.jit
def alloc_buffers(
    dtype_in,
    row_cap=None,
    sink_cap=None,
    phy=0,
    phy_bt=0,
    idx_ring=False,
    rolling=False,
    kv_pad=0,
    kv_raw_pad=0,
    stat_pad=0,
    keep_q=False,
    gather32=False,
    cache_ori: tla.Constexpr[bool] = False,
    ub_arena=None,
    reuse_initial_window: tla.Constexpr[bool] = False,
    one_ub_score: tla.Constexpr[bool] = False,
    split_decode_k: tla.Constexpr[bool] = False,
    single_p_l1: tla.Constexpr[bool] = False,
    cached_ori_columns: tla.Constexpr[int] = D_CHUNK,
    alias_query: tla.Constexpr[bool] = False,
    query_columns: tla.Constexpr[int] = 0,
    key_columns: tla.Constexpr[int] = HEAD_DIM,
    q_rows: tla.Constexpr[int] = Q_ROWS,
    kv_slots: tla.Constexpr[int] = KV_SLOTS,
    seg_out: tla.Constexpr[bool] = False,
) -> Bufs:
    l1_p = tla.allocate(
        q_rows * KV_BLOCK * (1 if single_p_l1 else 2),
        dtype_in,
        tla.AddressSpace.l1,
        512,
    )
    q_columns = query_columns or (D_CHUNK if alias_query else (2 if cache_ori else 4 if rolling else 3) * Q_HALF)
    l1_q = tla.allocate(q_rows * q_columns, dtype_in, tla.AddressSpace.l1, 512)
    l1_k = tla.allocate(
        (2 if rolling else kv_slots) * key_columns * KV_BLOCK,
        dtype_in,
        tla.AddressSpace.l1,
        512,
    )
    l1_ori = tla.allocate(cached_ori_columns * KV_BLOCK, dtype_in, tla.AddressSpace.l1, 512) if cache_ori else None
    l0a_size = q_rows * D_CHUNK * (2 if keep_q else 1)
    l0a0 = tla.allocate(l0a_size, dtype_in, tla.AddressSpace.l0a, 512)
    l0a1 = tla.allocate(l0a_size, dtype_in, tla.AddressSpace.l0a, 512)
    l0b0 = tla.allocate(D_CHUNK * KV_BLOCK, dtype_in, tla.AddressSpace.l0b, 512)
    l0b1 = tla.allocate(D_CHUNK * KV_BLOCK, dtype_in, tla.AddressSpace.l0b, 512)
    l0c_s = tla.allocate(q_rows * KV_BLOCK * 2, tla.Float32, tla.AddressSpace.l0c, 1024)
    l0c_o = tla.allocate(
        q_rows * D_CHUNK * 2 if tla.const_expr(seg_out) else q_rows * HEAD_DIM,
        tla.Float32,
        tla.AddressSpace.l0c,
        1024,
    )
    half = Q_ROWS // 2 if row_cap is None else row_cap
    ub_s = _take_ub(ub_arena, half * KV_BLOCK * (1 if one_ub_score else 2), tla.Float32, 256)
    ub_p = _take_ub(ub_arena, half * KV_BLOCK, dtype_in, 256)
    output_elements = half * HEAD_DIM
    if tla.const_expr(reuse_initial_window):
        # Retain one Vector subblock's padded half of the initial KV window.
        output_elements = (KV_BLOCK // 2 + 1) * HEAD_DIM // 2
    # The fixed pass holds raw KV across the whole allocation. Replay uses
    # the front for PV and the tail for one raw-record chunk.
    raw_tail_words = _DECODE_RAW_ROWS * HEAD_DIM // 2 if split_decode_k else 0
    if tla.const_expr(seg_out):
        # Two per-segment PV panels, one per in-flight fixpipe slot.
        ub_otmp_full = _take_ub(ub_arena, 2 * half * D_CHUNK, tla.Float32, 256)
    else:
        ub_otmp_full = _take_ub(ub_arena, output_elements + raw_tail_words, tla.Float32, 256)
    ub_o = None if tla.const_expr(seg_out) else _take_ub(ub_arena, half * HEAD_DIM, tla.Float32, 256)
    # Adjacent packed buffers use odd row strides.
    pack_rows = 2 * half + 1 if split_decode_k else half
    ub_o16 = _take_ub(
        ub_arena,
        half * D_CHUNK if tla.const_expr(seg_out) else pack_rows * HEAD_DIM,
        dtype_in,
        256,
    )
    sink_len = half if sink_cap is None else sink_cap
    ub_sink = _take_ub(ub_arena, sink_len, tla.Float32, 256)
    ub_max = _take_ub(ub_arena, half * 2 + stat_pad, tla.Float32, 256)
    sum_pad = VL if cache_ori else stat_pad
    ub_sum = _take_ub(ub_arena, half * 2 + sum_pad, tla.Float32, 256)
    ub_dm = _take_ub(ub_arena, half * 2, tla.Float32, 256)
    raw_rows = 2 * KV_UNIT if gather32 else KV_UNIT + kv_raw_pad
    if tla.const_expr(seg_out):
        ub_kv0 = None
        ub_kv1 = None
    elif tla.const_expr(split_decode_k):
        ub_kv0 = tla.recast_ptr(ub_otmp_full + output_elements, dtype=dtype_in)
        ub_kv1 = ub_o16 + half * HEAD_DIM
    else:
        ub_kv0 = _take_ub(ub_arena, raw_rows * HEAD_DIM, dtype_in, 256)
        ub_kv1 = ub_o16 if gather32 else _take_ub(ub_arena, (KV_UNIT + kv_pad) * HEAD_DIM, dtype_in, 256)
    ub_init = _take_ub(ub_arena, INIT_POP_ELE, dtype_in, 256)
    ub_init_lse = _take_ub(ub_arena, INIT_POP_ELE, tla.Float32, 256)
    ub_pv_stats = _take_ub(ub_arena, 128, tla.Float32, 256) if stat_pad else None
    phy_cap = phy if phy > 0 else 1
    bt_cap = phy_bt if phy_bt > 0 else 1
    bt_cap = (bt_cap + 63) // 64 * 64
    ub_phy_idx = _take_ub(ub_arena, phy_cap, tla.Int32, 256)
    ub_phy_bt = _take_ub(ub_arena, bt_cap, tla.Int32, 256)
    ub_phy_addr = _take_ub(ub_arena, phy_cap * 2, tla.Int32, 256)
    ub_idx_ring = _take_ub(ub_arena, IDX_RING_SLOTS * IDX_RING_STRIDE, tla.Int32, 32) if idx_ring else None
    bc_cap = 1
    bc_cap8 = 1
    ub_bc_prev = _take_ub(ub_arena, bc_cap * D_CHUNK, tla.Float32, 256)
    ub_bc_max = _take_ub(ub_arena, bc_cap8, tla.Float32, 256)
    ub_bc_sum = _take_ub(ub_arena, bc_cap8, tla.Float32, 256)
    ub_bc_w = _take_ub(ub_arena, bc_cap8 * 2, tla.Float32, 256)
    return Bufs(
        l1_p=l1_p,
        l1_q=l1_q,
        l1_k=l1_k,
        l1_ori=l1_ori,
        l0a0=l0a0,
        l0a1=l0a1,
        l0b0=l0b0,
        l0b1=l0b1,
        l0c_s=l0c_s,
        l0c_o=l0c_o,
        ub_s=ub_s,
        ub_p=ub_p,
        ub_otmp_full=ub_otmp_full,
        ub_o=ub_o,
        ub_o16=ub_o16,
        ub_sink=ub_sink,
        ub_max=ub_max,
        ub_sum=ub_sum,
        ub_dm=ub_dm,
        ub_kv0=ub_kv0,
        ub_kv1=ub_kv1,
        ub_init=ub_init,
        ub_init_lse=ub_init_lse,
        ub_pv_stats=ub_pv_stats,
        ub_phy_idx=ub_phy_idx,
        ub_phy_bt=ub_phy_bt,
        ub_phy_addr=ub_phy_addr,
        ub_idx_ring=ub_idx_ring,
        ub_bc_prev=ub_bc_prev,
        ub_bc_max=ub_bc_max,
        ub_bc_sum=ub_bc_sum,
        ub_bc_w=ub_bc_w,
        q_rows=q_rows,
        p_stride=q_rows * KV_BLOCK,
        kv_slots=kv_slots,
        seg_out=seg_out,
    )


NOPE_DIM = 448
ROPE_DIM = 64
REC_BYTES = 608
GROUP_SIZE = 64
SCALE_GROUPS = NOPE_DIM // GROUP_SIZE
SCALE_STRIDE = 8


@dataclass(frozen=True)
class DequantPagesPairCfg:
    rows_per_block_a: tla.Constexpr[int] = 64
    rows_per_page_a: tla.Constexpr[int] = 128
    rows_per_block_b: tla.Constexpr[int] = 64
    rows_per_page_b: tla.Constexpr[int] = 128
    pages_a: tla.Constexpr[int] = 0
    pages_b: tla.Constexpr[int] = 0


@dataclass(frozen=True)
class _PageDequantInputs:
    data: tla.Tensor
    rope: tla.Tensor
    scales: tla.Tensor
    pages: tla.Tensor


@dataclass(frozen=True)
class _PairedDequantInputs:
    original: _PageDequantInputs
    compressed: _PageDequantInputs
    config: tla.Constexpr[DequantPagesPairCfg]


@dataclass(frozen=True)
class _FoldConfig:
    rows: int
    original_rows: int
    compressed_rows: int
    width: int
    span: int
    batch_pairs: int
    prefix_rows: int
    prefetch_indices: bool
    prime_second_batch: bool
    standalone_at_tail: bool
    paired: bool


@dataclass(frozen=True)
class _FoldInputs:
    indices: tla.Tensor
    lengths: tla.Tensor
    config: tla.Constexpr[_FoldConfig]


def _vector_work_grid(mixed: bool):
    index = tla.arch.block_idx()
    count = tla.arch.block_num()
    if mixed:
        return index * 2 + tla.arch.sub_block_idx(), count * 2
    return index, count


@dataclass(frozen=True)
class _RecordDequantConfig:
    rows_per_tile: int
    rows_per_page: int
    tiles: int


@dataclass(frozen=True)
class _RecordDequantInputs:
    records: tla.Tensor
    pages: tla.Tensor
    config: tla.Constexpr[_RecordDequantConfig]
    row_index: tla.Tensor | None = None


@dataclass(frozen=True)
class _KvPreparation:
    original: _RecordDequantInputs | None
    compressed: _RecordDequantInputs | None
    paged_pair: _PairedDequantInputs | None
    fold: _FoldInputs | None


@tla.jit
def _dequant_records_in_attention(preparation, out, storage):
    cfg = preparation.config
    cols = cfg.rows_per_tile
    pages = preparation.pages
    records = preparation.records
    source_dtype = records.ptr.dtype
    target_dtype = out.ptr.dtype
    arena = _phase_view(storage)
    data = _take_ub(arena, cols * REC_BYTES, source_dtype, 256)
    decoded = _take_ub(arena, cols * HEAD_DIM, target_dtype, 256)
    packed = _matrix_tensor(data, cols, REC_BYTES, REC_BYTES, 1)
    packed_bf16 = _matrix_tensor(
        tla.recast_ptr(data, dtype=tla.BFloat16),
        cols,
        REC_BYTES // 2,
        REC_BYTES // 2,
        1,
    )
    normalized = _matrix_tensor(decoded, cols, HEAD_DIM, HEAD_DIM, 1)
    input_ready = tla.mutex("attention_record_input", id=9)
    output_ready = tla.mutex("attention_record_output", id=11)
    with tla.vector():
        first, stride = _vector_work_grid(True)
        for tile in tla.range(first, cfg.tiles, stride):
            row = tile * cols
            if cfg.rows_per_page:
                per_page = cfg.rows_per_page // cols
                slot = tile // per_page
                page = pages[slot]
                page = page if page >= 0 else 0
                row = page * cfg.rows_per_page + (tile - slot * per_page) * cols
            input_ready.lock(pipe=tla.pipes.MTE2)
            if tla.const_expr(preparation.row_index is None):
                tla.copy(packed, _matrix_tile(records, row, 0, cols, REC_BYTES))
            else:
                for offset in tla.range(cols):
                    source = preparation.row_index[row + offset].to(tla.Int32)
                    target = _matrix_tile(packed, offset, 0, 1, REC_BYTES)
                    tla.copy(target, _matrix_tile(records, source, 0, 1, REC_BYTES))
            input_ready.unlock(pipe=tla.pipes.MTE2)
            input_ready.lock(pipe=tla.pipes.VECTOR)
            output_ready.lock(pipe=tla.pipes.VECTOR)
            _dequant_embedded_scales(packed, packed_bf16, normalized, source_dtype, cols)
            output_ready.unlock(pipe=tla.pipes.VECTOR)
            input_ready.unlock(pipe=tla.pipes.VECTOR)
            output_ready.lock(pipe=tla.pipes.MTE3)
            tla.copy(_matrix_tile(out, row, 0, cols, HEAD_DIM), normalized)
            output_ready.unlock(pipe=tla.pipes.MTE3)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _prepare_records_phase(preprocessing, ori_out, cmp_out, storage):
    if tla.const_expr(preprocessing.original is not None):
        _dequant_records_in_attention(preprocessing.original, ori_out, storage)
    if tla.const_expr(preprocessing.compressed is not None):
        _dequant_records_in_attention(preprocessing.compressed, cmp_out, storage)
    if tla.const_expr(preprocessing.paged_pair is not None):
        _prepare_paired_kv(preprocessing.paged_pair, ori_out, cmp_out, storage)


@tla.jit
def _prepare_kv_phase(preprocessing, ori_out, cmp_out, storage):
    _prepare_records_phase(preprocessing, ori_out, cmp_out, storage)
    _wait_for_preprocessed_kv()


def _cast_slot(slot):
    return tla.params.CastParams(
        reg_slot=slot,
        sat_mode=tla.params.SatMode.NOSAT,
        round_mode=tla.params.RoundMode.CAST_ROUND,
    )


def _cast_slot_exact(slot):
    """Lossless widening (fp8/int8/bf16 -> f32): 2.3.0 requires CAST_NONE + SatMode.UNKNOWN."""
    return tla.params.CastParams(reg_slot=slot, sat_mode=tla.params.SatMode.UNKNOWN)


def _emit_group(ub_s, ub_o, row, group, val, preg, output_mask, cast_pack, pack_store):
    brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
    scale = _matrix_tile(ub_s, row, group, 1, 1).load(params=brc)
    scaled = tla.mul(val, scale, mask=preg)
    _matrix_tile(ub_o, row, group * GROUP_SIZE, 1, GROUP_SIZE).store(
        scaled.to(ub_o.ptr.dtype, cast_pack, mask=preg), pack_store, mask=output_mask
    )


def _store_dequant_rope(ub_r, ub_o, row, fp32_mask, output_mask, cast, pack):
    source = _matrix_tile(ub_r, row, 0, 1, ROPE_DIM)
    target = _matrix_tile(ub_o, row, NOPE_DIM, 1, ROPE_DIM)
    if ub_o.ptr.dtype == tla.BFloat16:
        target.store(source.load())
    else:
        unpack = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
        bf16_mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.BFloat16)
        expanded = source.load(params=unpack).to(tla.Float32, _cast_slot_exact(tla.params.RegSlot.ZERO), mask=bf16_mask)
        target.store(expanded.to(ub_o.ptr.dtype, cast, mask=fp32_mask), pack, mask=output_mask)


@tla.jit
def _dequant_page_tile(
    tile,
    pages,
    page_rows,
    rows,
    inputs,
    buffers,
    locks,
    raw_records: tla.Constexpr[bool] = False,
):
    tiles_per_page = page_rows // rows
    page_slot = tile // tiles_per_page
    offset = (tile - page_slot * tiles_per_page) * rows
    page = pages[page_slot]
    if page < 0:
        page = 0
    row = page * page_rows + offset
    scale_row = page_slot * page_rows + offset
    _dv_block(*inputs, *buffers, row, scale_row, rows, *locks, raw_records=raw_records)


@tla.jit
def _dv_block(
    gm_nope,
    gm_rope,
    gm_scale,
    gm_out,
    ub_n,
    ub_r,
    ub_s,
    ub_o,
    r0,
    rs,
    rows,
    m_nope,
    m_rope,
    m_scale,
    m_out,
    raw_records: tla.Constexpr[bool] = False,
):
    c0 = 0
    m_nope.lock(pipe=tla.pipes.MTE2)
    tla.copy(ub_n, _matrix_tile(gm_nope, r0, c0, rows, REC_BYTES))
    m_nope.unlock(pipe=tla.pipes.MTE2)
    if not raw_records:
        m_rope.lock(pipe=tla.pipes.MTE2)
        tla.copy(ub_r, _matrix_tile(gm_rope, r0, c0, rows, ROPE_DIM))
        m_rope.unlock(pipe=tla.pipes.MTE2)
        m_scale.lock(pipe=tla.pipes.MTE2)
        tla.copy(ub_s, _matrix_tile(gm_scale, rs, c0, rows, SCALE_STRIDE))
        m_scale.unlock(pipe=tla.pipes.MTE2)
    m_nope.lock(pipe=tla.pipes.VECTOR)
    if not raw_records:
        m_rope.lock(pipe=tla.pipes.VECTOR)
        m_scale.lock(pipe=tla.pipes.VECTOR)
    m_out.lock(pipe=tla.pipes.VECTOR)
    if raw_records:
        _dequant_fp8_records_nd(tla.recast_ptr(ub_n.ptr, dtype=tla.UInt8), ub_o.ptr, rows)
    else:
        with tla.vec.func(mode="simd"):
            m8 = tla.create_mask(pattern=tla.mask.ALL, dtype=gm_nope.ptr.dtype)
            preg = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            output_mask = tla.create_mask(pattern=tla.mask.ALL, dtype=ub_o.ptr.dtype)
            cast0 = _cast_slot_exact(tla.params.RegSlot.ZERO)
            cast1 = _cast_slot_exact(tla.params.RegSlot.ONE)
            cast2 = _cast_slot_exact(tla.params.RegSlot.TWO)
            cast3 = _cast_slot_exact(tla.params.RegSlot.THREE)
            cast_pack = _cast_slot(tla.params.RegSlot.ZERO)
            pack_store = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
            for r in tla.range(rows):
                for part in tla.range_constexpr(2):
                    off = 128 + part * 256
                    count = 256 if part == 0 else 192
                    reg = _matrix_tile(ub_n, r, off, 1, count).load()
                    v0 = reg.to(tla.Float32, cast0, mask=m8)
                    v1 = reg.to(tla.Float32, cast1, mask=m8)
                    v2 = reg.to(tla.Float32, cast2, mask=m8)
                    v3 = reg.to(tla.Float32, cast3, mask=m8)
                    a0, a1 = tla.interleave(v0, v2)
                    b0, b1 = tla.interleave(v1, v3)
                    c00, c01 = tla.interleave(a0, b0)
                    c10, c11 = tla.interleave(a1, b1)
                    group = part * 4
                    _emit_group(
                        ub_s,
                        ub_o,
                        r,
                        group,
                        c00,
                        preg,
                        output_mask,
                        cast_pack,
                        pack_store,
                    )
                    _emit_group(
                        ub_s,
                        ub_o,
                        r,
                        group + 1,
                        c01,
                        preg,
                        output_mask,
                        cast_pack,
                        pack_store,
                    )
                    _emit_group(
                        ub_s,
                        ub_o,
                        r,
                        group + 2,
                        c10,
                        preg,
                        output_mask,
                        cast_pack,
                        pack_store,
                    )
                    if part == 0:
                        _emit_group(
                            ub_s,
                            ub_o,
                            r,
                            group + 3,
                            c11,
                            preg,
                            output_mask,
                            cast_pack,
                            pack_store,
                        )
                _store_dequant_rope(ub_r, ub_o, r, preg, output_mask, cast_pack, pack_store)
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
    m_out.unlock(pipe=tla.pipes.VECTOR)
    if not raw_records:
        m_rope.unlock(pipe=tla.pipes.VECTOR)
        m_scale.unlock(pipe=tla.pipes.VECTOR)
    m_nope.unlock(pipe=tla.pipes.VECTOR)
    m_out.lock(pipe=tla.pipes.MTE3)
    tla.copy(_matrix_tile(gm_out, r0, c0, rows, HEAD_DIM), ub_o)
    m_out.unlock(pipe=tla.pipes.MTE3)


def _dv_buffers(rows, dtype_in, dtype_out, shared=None):
    if shared is None:
        data = tla.allocate(rows * REC_BYTES, dtype_in, tla.AddressSpace.ub, 256)
        rope = tla.allocate(rows * ROPE_DIM, tla.BFloat16, tla.AddressSpace.ub, 256)
        scale = tla.allocate(rows * SCALE_STRIDE, tla.Float32, tla.AddressSpace.ub, 256)
        output = tla.allocate(rows * HEAD_DIM, dtype_out, tla.AddressSpace.ub, 256)
    else:
        work = tla.recast_ptr(shared, dtype=tla.UInt8)
        data = tla.recast_ptr(work, dtype=dtype_in)
        rope = tla.recast_ptr(work + rows * REC_BYTES, dtype=tla.BFloat16)
        scale = tla.recast_ptr(work + rows * (REC_BYTES + 2 * ROPE_DIM), dtype=tla.Float32)
        output = tla.recast_ptr(work + rows * (REC_BYTES + 2 * ROPE_DIM + 4 * SCALE_STRIDE), dtype=dtype_out)
    ub_n = _matrix_tensor(data, rows, REC_BYTES, REC_BYTES, 1)
    ub_r = _matrix_tensor(rope, rows, ROPE_DIM, ROPE_DIM, 1)
    ub_s = _matrix_tensor(scale, rows, SCALE_STRIDE, SCALE_STRIDE, 1)
    ub_o = _matrix_tensor(output, rows, HEAD_DIM, HEAD_DIM, 1)
    return (ub_n, ub_r, ub_s, ub_o)


@tla.jit
def _dequant_page_pair(
    gm_nope_a: tla.Tensor,
    gm_rope_a: tla.Tensor,
    gm_scale_a: tla.Tensor,
    gm_pages_a: tla.Tensor,
    gm_out_a: tla.Tensor,
    gm_nope_b: tla.Tensor,
    gm_rope_b: tla.Tensor,
    gm_scale_b: tla.Tensor,
    gm_pages_b: tla.Tensor,
    gm_out_b: tla.Tensor,
    _cfg: tla.Constexpr[DequantPagesPairCfg],
    shared=None,
    fold_output_ready=None,
    mixed_launch: tla.Constexpr[bool] = False,
) -> None:
    rows_a = _cfg.rows_per_block_a
    rpp_a = _cfg.rows_per_page_a
    n_sub_a = rpp_a // rows_a
    total_a = (_cfg.pages_a or gm_pages_a.origin_shape[0]) * n_sub_a
    rows_b = _cfg.rows_per_block_b
    rpp_b = _cfg.rows_per_page_b
    n_sub_b = rpp_b // rows_b
    total_b = (_cfg.pages_b or gm_pages_b.origin_shape[0]) * n_sub_b
    total = total_a + total_b
    dtype_a = gm_nope_a.ptr.dtype
    dtype_b = gm_nope_b.ptr.dtype
    m_nope = tla.mutex("dq_nope", id=9 if mixed_launch else 0)
    m_rope = tla.mutex("dq_rope", id=10 if mixed_launch else 1)
    m_scale = tla.mutex("dq_scale", id=11 if mixed_launch else 2)
    m_out = tla.mutex("dq_out", id=12 if mixed_launch else 3)
    ub_na, ub_ra, ub_sa, ub_oa = _dv_buffers(rows_a, dtype_a, gm_out_a.ptr.dtype, shared)
    ub_nb, ub_rb, ub_sb, ub_ob = _dv_buffers(rows_b, dtype_b, gm_out_b.ptr.dtype, shared)
    with tla.vector():
        first, stride = _vector_work_grid(mixed_launch)
        for t in tla.range(first, total, stride):
            if t < total_a:
                _dequant_page_tile(
                    t,
                    gm_pages_a,
                    rpp_a,
                    rows_a,
                    (gm_nope_a, gm_rope_a, gm_scale_a, gm_out_a),
                    (ub_na, ub_ra, ub_sa, ub_oa),
                    (m_nope, m_rope, m_scale, m_out),
                    raw_records=(
                        shared is not None and dtype_a == tla.Float8E4M3FN and gm_out_a.ptr.dtype == tla.BFloat16
                    ),
                )
            else:
                _dequant_page_tile(
                    t - total_a,
                    gm_pages_b,
                    rpp_b,
                    rows_b,
                    (gm_nope_b, gm_rope_b, gm_scale_b, gm_out_b),
                    (ub_nb, ub_rb, ub_sb, ub_ob),
                    (m_nope, m_rope, m_scale, m_out),
                    raw_records=(
                        shared is not None and dtype_b == tla.Float8E4M3FN and gm_out_b.ptr.dtype == tla.BFloat16
                    ),
                )
        if fold_output_ready is None:
            tla.pipe_barrier(tla.pipes.ALL)
        else:
            tla.set_flag(fold_output_ready)


@tla.jit
def _prepare_paired_kv(preprocessing, ori_out, cmp_out, storage):
    a = preprocessing.original
    b = preprocessing.compressed
    _dequant_page_pair(
        a.data,
        a.rope,
        a.scales,
        a.pages,
        ori_out,
        b.data,
        b.rope,
        b.scales,
        b.pages,
        cmp_out,
        preprocessing.config,
        shared=storage,
        mixed_launch=True,
    )


@tla.jit
def _wait_for_preprocessed_kv():
    finished = tla.cross_flag("smla_preprocess_complete", mode=4)
    with tla.vector():
        tla.pipe_barrier(tla.pipes.ALL)
        _decode_vector_barrier()
        tla.pipe_barrier(tla.pipes.ALL)
        _set_both_aiv(finished, tla.pipes.MTE3)
    # Scalar reads the prepared top-k lengths before Cube issues its first data transfer.
    with tla.cube():
        _wait_both_aiv(finished, tla.pipes.SCALAR)


_CSA_PHASE_BARRIER_SOURCE = r"""
#include "kernel_operator.h"

constexpr AscendC::SyncAllConfig csa_preprocess_handoff = {PIPE_MTE3, PIPE_ALL};

extern "C" [aicore] __attribute__((always_inline)) void csa_preprocess_barrier() {
    AscendC::SyncAll<true, csa_preprocess_handoff>();
}

extern "C" [aicore] __attribute__((always_inline)) void csa_publish_dequant() {
    AscendC::PipeBarrier<PIPE_MTE3>();
    ffts_cross_core_sync(PIPE_MTE3, AscendC::GetffstMsg(0, AscendC::SYNC_AIV_ONLY_ALL));
}

extern "C" [aicore] __attribute__((always_inline)) void csa_await_dequant() {
    wait_flag_dev(PIPE_S, AscendC::SYNC_AIV_ONLY_ALL);
}
"""


@tla.extern(source=_CSA_PHASE_BARRIER_SOURCE, name="csa_preprocess_barrier")
def _csa_preprocess_barrier() -> None: ...


@tla.extern(source=_CSA_PHASE_BARRIER_SOURCE, name="csa_publish_dequant")
def _csa_publish_dequant() -> None: ...


@tla.extern(source=_CSA_PHASE_BARRIER_SOURCE, name="csa_await_dequant")
def _csa_await_dequant() -> None: ...


@tla.jit
def _wait_for_csa_preprocessing(local_pairs: tla.Constexpr[bool] = False):
    finished = tla.cross_flag("csa_preprocess_complete", mode=4)
    with tla.vector():
        if tla.const_expr(local_pairs):
            _csa_await_dequant()
        else:
            _csa_preprocess_barrier()
        _set_both_aiv(finished, tla.pipes.MTE3)
    # Scalar reads the prepared top-k lengths before Cube issues its first data transfer.
    with tla.cube():
        _wait_both_aiv(finished, tla.pipes.SCALAR)


@tla.jit
def l1_q_tensor(ptr, dtype, rows):
    return tla.make_tensor(ptr, tla.make_layout_with_tag((rows, Q_HALF), dtype, tla.arch.zN))


@tla.jit
def l1_k_tensor(ptr, dtype):
    return tla.make_tensor(ptr, tla.make_layout_with_tag((HEAD_DIM, KV_BLOCK), dtype, tla.arch.nZ))


@tla.jit
def l1_v_seg_tensor(ptr, dtype):
    return tla.make_tensor(ptr, tla.make_layout_with_tag((KV_BLOCK, D_CHUNK), dtype, tla.arch.zN))


@tla.jit
def l1_p_tensor(ptr, dtype, rows):
    return tla.make_tensor(ptr, tla.make_layout_with_tag((rows, KV_BLOCK), dtype, tla.arch.zN))


@tla.jit
def _copy_csa_query_panel(
    dst,
    q,
    task,
    column: tla.Constexpr[int],
    rows: tla.Constexpr[int],
    use_cache: tla.Constexpr[bool],
):
    gm = _matrix_tensor(
        q.ptr + task * rows * HEAD_DIM + column,
        rows,
        D_CHUNK,
        HEAD_DIM,
        1,
        tla.arch.RowMajor,
    )
    l1 = tla.make_tensor(dst, tla.make_layout_with_tag((rows, D_CHUNK), q.ptr.dtype, tla.arch.zN))
    if use_cache:
        tla.copy(l1, gm)
    else:
        tla.copy(l1, gm, cache_policy=tla.params.CachePolicy.DISABLE)


@tla.jit
def load_q(sync, bufs, q_tensor, task, m, dtype, row_base=None, slot_a=0, slot_b=1):
    c0 = 0
    base = task * m if row_base is None else row_base
    with tla.cube():
        tla.wait_flag(sync.q_l0a_free)
        gm_q = _matrix_tensor(q_tensor.ptr + base * HEAD_DIM, m, HEAD_DIM, HEAD_DIM, 1, tla.arch.RowMajor)
        gm0 = _matrix_view(gm_q, c0, c0, m, Q_HALF)
        gm1 = _matrix_view(gm_q, c0, 1, m, Q_HALF)
        l1q0 = l1_q_tensor(_q_slot_ptr(bufs, slot_a), dtype, m)
        l1q1 = l1_q_tensor(_q_slot_ptr(bufs, slot_b), dtype, m)
        tla.copy(l1q0, gm0)
        tla.copy(l1q1, gm1)
        tla.set_flag(sync.q_l1_ready)


@tla.jit
def _k_slot_wait(sync, slot):
    if slot == 0:
        tla.wait_flag(sync.k_l0b_free0)
    if slot == 1:
        tla.wait_flag(sync.k_l0b_free1)
    if slot == 2:
        tla.wait_flag(sync.k_l0b_free2)


@tla.jit
def _k_slot_free(sync, slot):
    if slot == 0:
        tla.set_flag(sync.k_l0b_free0)
    if slot == 1:
        tla.set_flag(sync.k_l0b_free1)
    if slot == 2:
        tla.set_flag(sync.k_l0b_free2)


@tla.jit
def _k_slot_ready_wait(sync, slot):
    if slot == 0:
        tla.wait_flag(sync.k_l1_ready0)
    if slot == 1:
        tla.wait_flag(sync.k_l1_ready1)
    if slot == 2:
        tla.wait_flag(sync.k_l1_ready2)


@tla.jit
def _k_slot_ready_set(sync, slot):
    if slot == 0:
        tla.set_flag(sync.k_l1_ready0)
    if slot == 1:
        tla.set_flag(sync.k_l1_ready1)
    if slot == 2:
        tla.set_flag(sync.k_l1_ready2)


@tla.jit
def _k_slot_ptr(bufs, slot, columns: tla.Constexpr[int] = HEAD_DIM):
    return bufs.l1_k + slot * columns * KV_BLOCK


@tla.jit
def _q_slot_ptr(bufs, slot):
    return bufs.l1_q + slot * (bufs.q_rows * Q_HALF)


@tla.jit
def load_k_ptr(sync, bufs, src_ptr, n_load, slot, dtype):
    with tla.cube():
        _k_slot_wait(sync, slot)
        l1k = l1_k_tensor(_k_slot_ptr(bufs, slot), dtype)
        gm_k = _matrix_tensor(src_ptr, HEAD_DIM, n_load, 1, HEAD_DIM, tla.arch.ColumnMajor)
        tla.copy(_matrix_view(l1k, 0, 0, HEAD_DIM, n_load), gm_k)
        _k_slot_ready_set(sync, slot)


@tla.jit
def _load_k_ptr_nocredit(sync, bufs, src_ptr, n_load, slot, dtype):
    with tla.cube():
        _k_slot_wait(sync, slot)
        l1k = l1_k_tensor(_k_slot_ptr(bufs, slot), dtype)
        gm_k = _matrix_tensor(src_ptr, HEAD_DIM, n_load, 1, HEAD_DIM, tla.arch.ColumnMajor)
        tla.copy(_matrix_view(l1k, 0, 0, HEAD_DIM, n_load), gm_k)
        _k_slot_ready_set(sync, slot)


@tla.jit
def load_k(sync, bufs, kv_tensor, kv_row0, tile, n_load, slot, dtype, blk=KV_BLOCK):
    base = kv_row0 + tile * blk
    _load_k_ptr_nocredit(sync, bufs, kv_tensor.ptr + base * HEAD_DIM, n_load, slot, dtype)


@tla.jit
def load_k_pa(
    sync,
    bufs,
    kv_tensor,
    bt,
    seq,
    start_row,
    n_load,
    slot,
    dtype,
    pa_block_size,
    pa_stride,
    bt_max,
    pages_bound,
    fill_tail=0,
):
    with tla.cube():
        _k_slot_wait(sync, slot)
        l1k = l1_k_tensor(_k_slot_ptr(bufs, slot), dtype)
        done = tla.as_numeric(0)
        cur = start_row
        for _p in static_range(pages_bound):
            if done < n_load:
                page = cur // pa_block_size
                rem = cur - page * pa_block_size
                phys = bt[seq * bt_max + page]
                if phys < 0:
                    phys = tla.as_numeric(0)
                cnt = pa_block_size - rem
                if done + cnt > n_load:
                    cnt = n_load - done
                for c in static_range(NUM_D_CHUNKS):
                    gm_k = _matrix_tensor(
                        kv_tensor.ptr + phys * pa_stride + rem * HEAD_DIM + c * D_CHUNK,
                        D_CHUNK,
                        cnt,
                        1,
                        HEAD_DIM,
                        tla.arch.ColumnMajor,
                    )
                    k_tile = _matrix_tile(l1k, c * D_CHUNK, done, D_CHUNK, cnt)
                    tla.copy(k_tile, gm_k)
                done = done + cnt
                cur = cur + cnt
        if fill_tail == 1:
            if n_load < KV_BLOCK:
                if n_load > 0:
                    lphys = bt[seq * bt_max]
                    if lphys < 0:
                        lphys = tla.as_numeric(0)
                    pad = KV_BLOCK - n_load
                    for c in static_range(NUM_D_CHUNKS):
                        gm_z = _matrix_tensor(
                            kv_tensor.ptr + lphys * pa_stride + c * D_CHUNK,
                            D_CHUNK,
                            pad,
                            1,
                            HEAD_DIM,
                            tla.arch.ColumnMajor,
                        )
                        tla.copy(_matrix_tile(l1k, c * D_CHUNK, n_load, D_CHUNK, pad), gm_z)
        _k_slot_ready_set(sync, slot)


_SWA_Q_PACK_SOURCE = r"""
#include "kernel_operator.h"
using namespace AscendC::MicroAPI;

__simd_vf__ void SwizzleQuery(__ubuf__ uint16_t *dst, __ubuf__ uint16_t *src) {
    constexpr uint16_t rows = 32;
    constexpr uint16_t dim = 512;
    auto all = CreateMask<uint16_t, MaskPattern::ALL>();
    for (uint16_t row = 0; row < rows; ++row) {
        #pragma unroll
        for (uint16_t col = 0; col < dim; col += 128) {
            RegTensor<uint16_t> data;
            LoadAlign(data, src + row * dim + col);
            auto *block = dst + col * rows + row * 16;
            StoreAlign<uint16_t, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                block, data, rows, 1, all);
        }
    }
}

extern "C" [aicore] __attribute__((always_inline)) void pack_swa_query(uint64_t packed, uint64_t raw) {
    SwizzleQuery(reinterpret_cast<__ubuf__ uint16_t *>(packed), reinterpret_cast<__ubuf__ uint16_t *>(raw));
}
"""


@tla.extern(source=_SWA_Q_PACK_SOURCE, name="pack_swa_query")
def _pack_swa_query(
    packed: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    raw: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
) -> None: ...


@tla.jit
def _swa_load_query_vector(sync, bufs, q, task, slot):
    with tla.vector():
        rows = Q_ROWS // 2
        sub = tla.arch.sub_block_idx()
        dt = q.ptr.dtype
        layout = tla.make_layout_with_tag((rows, HEAD_DIM), dt, tla.arch.RowMajor)
        raw = tla.recast_ptr(bufs.ub_o, dtype=dt)
        packed = raw + rows * HEAD_DIM
        gm = tla.make_tensor(q.ptr + (task * Q_ROWS + sub * rows) * HEAD_DIM, layout)
        ub = tla.make_tensor(raw, layout)
        raw_lock = sync.m_dq_rec0
        packed_lock = sync.m_dq_out0
        raw_lock.lock(pipe=tla.pipes.MTE2)
        tla.copy(ub, gm, cache_policy=tla.params.CachePolicy.DISABLE)
        raw_lock.unlock(pipe=tla.pipes.MTE2)
        raw_lock.lock(pipe=tla.pipes.VECTOR)
        packed_lock.lock(pipe=tla.pipes.VECTOR)
        _pack_swa_query(
            tla.recast_ptr(packed, dtype=tla.UInt16),
            tla.recast_ptr(raw, dtype=tla.UInt16),
        )
        packed_lock.unlock(pipe=tla.pipes.VECTOR)
        raw_lock.unlock(pipe=tla.pipes.VECTOR)
        packed_lock.lock(pipe=tla.pipes.MTE3)
        _wait_both_aiv(sync.q_vector_free, tla.pipes.MTE3)
        l1 = _q_slot_ptr(bufs, 2 * slot) + sub * rows * 16
        _single_query_insert_nz(
            tla.recast_ptr(l1, dtype=tla.UInt16),
            tla.recast_ptr(packed, dtype=tla.UInt16),
            rows,
            Q_ROWS,
            rows,
            HEAD_DIM,
        )
        packed_lock.unlock(pipe=tla.pipes.MTE3)
        _set_both_aiv(sync.q_vector_ready, tla.pipes.MTE3)


@tla.jit
def load_rolling_q(sync, bufs, q, task, m, q_slot, bypass_cache: tla.Constexpr[bool] = False):
    with tla.cube():
        if q_slot == 0:
            tla.wait_flag(sync.q_l0a_free)
        else:
            tla.wait_flag(sync.q_second_free)
        src = tla.make_tensor(
            q.ptr + task * m * HEAD_DIM,
            tla.make_layout_with_tag((m, HEAD_DIM), q.ptr.dtype, tla.arch.RowMajor),
        )
        dst = tla.make_tensor(
            _q_slot_ptr(bufs, 2 * q_slot),
            tla.make_layout_with_tag((m, HEAD_DIM), q.ptr.dtype, tla.arch.zN),
        )
        if tla.const_expr(bypass_cache):
            tla.copy(dst, src, cache_policy=tla.params.CachePolicy.DISABLE)
        else:
            tla.copy(dst, src)
        if q_slot == 0:
            tla.set_flag(sync.q_l1_ready)
        else:
            tla.set_flag(sync.q_second_ready)


@tla.jit
def load_rolling_window(sync, bufs, kv, bt, window_end, window_size, slot, reuse, page_size, page_stride):
    dt = kv.ptr.dtype
    with tla.cube():
        _k_slot_wait(sync, slot)
        dst = l1_k_tensor(_k_slot_ptr(bufs, slot), dt)
        remaining = window_size
        if reuse:
            remaining = 2 if remaining > 2 else remaining
        logical = window_end - remaining
        if not reuse:
            if window_size < KV_BLOCK:
                first_page = bt[0]
                first_page = first_page if first_page >= 0 else 0
                gm_pad = _matrix_tensor(
                    kv.ptr + first_page * page_stride,
                    HEAD_DIM,
                    KV_BLOCK,
                    1,
                    HEAD_DIM,
                    tla.arch.ColumnMajor,
                )
                tla.copy(dst, gm_pad)
        for p in (0, 1, 2):
            if remaining > 0:
                page = logical // page_size
                in_page = logical - page * page_size
                offset = logical % KV_BLOCK
                count = page_size - in_page
                if count > KV_BLOCK - offset:
                    count = KV_BLOCK - offset
                if count > remaining:
                    count = remaining
                physical = bt[page]
                physical = physical if physical >= 0 else 0
                src = _matrix_tensor(
                    kv.ptr + physical * page_stride + in_page * HEAD_DIM,
                    HEAD_DIM,
                    count,
                    1,
                    HEAD_DIM,
                    tla.arch.ColumnMajor,
                )
                tla.copy(_matrix_tile(dst, 0, offset, HEAD_DIM, count), src)
                logical = logical + count
                remaining = remaining - count
        _k_slot_ready_set(sync, slot)


@tla.jit
def wait_kv_stage(sync):
    with tla.cube():
        _wait_both_aiv(sync.kv_stage_ready, tla.pipes.MTE2)


@tla.jit
def wait_p_ready(sync):
    with tla.cube():
        _wait_both_aiv(sync.p_ready, tla.pipes.MTE1)


@tla.jit
def _csa_prefetch_first_value(sync, bufs, slot, dtype, n_k, cached_ori, ori_free, columns: tla.Constexpr[int]):
    head = _k_slot_ptr(bufs, slot)
    if cached_ori:
        head = bufs.l1_ori
    v_full = tla.make_tensor(head, tla.make_layout_with_tag((KV_BLOCK, columns), dtype, tla.arch.zN))
    v_tile = _matrix_view(v_full, 0, 0, n_k, columns)
    v_l0 = tla.make_tensor(bufs.l0b0, tla.make_layout_with_tag((n_k, columns), dtype, tla.arch.nZ))
    tla.wait_flag(sync.ab_free0)
    tla.copy(v_l0, v_tile)
    if cached_ori:
        tla.set_flag(ori_free)


@tla.jit
def _csa_wait_score_k(sync, slot, phase0, phase1, phase0_free, phased, reuse_k):
    if phase0 is not None and phased:
        if slot == 1:
            tla.wait_flag(phase1)
        else:
            tla.wait_flag(phase0)
            tla.set_flag(phase0_free)
    elif not reuse_k:
        _k_slot_ready_wait(sync, slot)


@tla.jit
def _csa_copy_score_pieces(bufs, target, main, slot, segment, dtype, split_rows):
    if split_rows:
        # The next original tile leaves this area of its slot free.
        private = _k_slot_ptr(bufs, (slot + 1) % KV_SLOTS) + 3 * Q_ROWS * D_CHUNK
        address = private + segment * D_CHUNK * KV_UNIT
        extra = tla.make_tensor(address, tla.make_layout_with_tag((D_CHUNK, KV_UNIT), dtype, tla.arch.nZ))
        tla.copy(
            _matrix_tile(target, 0, 0, D_CHUNK, SHARE_ROWS),
            _matrix_tile(main, 0, 0, D_CHUNK, SHARE_ROWS),
        )
        tla.copy(_matrix_tile(target, 0, SHARE_ROWS, D_CHUNK, KV_UNIT), extra)
    else:
        tla.copy(target, main)


@tla.jit
def _csa_copy_value_pieces(bufs, target, main, slot, segment, dtype, split_rows, columns: tla.Constexpr[int]):
    if split_rows:
        # The next original tile leaves this area of its slot free.
        private = _k_slot_ptr(bufs, (slot + 1) % KV_SLOTS) + 3 * Q_ROWS * D_CHUNK
        address = private + segment * columns * KV_UNIT
        extra = tla.make_tensor(address, tla.make_layout_with_tag((KV_UNIT, columns), dtype, tla.arch.zN))
        tla.copy(
            _matrix_tile(target, 0, 0, SHARE_ROWS, columns),
            _matrix_tile(main, 0, 0, SHARE_ROWS, columns),
        )
        tla.copy(_matrix_tile(target, SHARE_ROWS, 0, KV_UNIT, columns), extra)
    else:
        tla.copy(target, main)


@tla.jit
def _csa_prefetch_score_k(
    sync,
    bufs,
    slot,
    width,
    dtype,
    phase0,
    phase1,
    phase0_free,
    phased,
    reuse_k,
    cached_ori,
    split_rows=False,
    private_ready=None,
):
    with tla.cube():
        _csa_wait_score_k(sync, slot, phase0, phase1, phase0_free, phased, reuse_k)
        head = _k_slot_ptr(bufs, slot)
        if cached_ori:
            head = bufs.l1_ori
        l1 = tla.make_tensor(head, tla.make_layout_with_tag((D_CHUNK, KV_BLOCK), dtype, tla.arch.nZ))
        src = _matrix_view(l1, 0, 0, D_CHUNK, width)
        dst = tla.make_tensor_like(bufs.l0b0, src)
        tla.wait_flag(sync.ab_free0)
        if private_ready is not None and split_rows:
            tla.wait_flag(private_ready)
        _csa_copy_score_pieces(bufs, dst, src, slot, 0, dtype, split_rows)


@tla.jit
def iterate_bmm1(
    sync,
    bufs,
    slot,
    m,
    is_last_tile,
    first_tile,
    dtype,
    slot_s=0,
    q_slot_a=0,
    q_slot_b=1,
    n_blk=KV_BLOCK,
    two_q_slots=False,
    direct_kv=False,
    vector_query=False,
    phase0=None,
    phase1=None,
    phase0_free=None,
    phased=False,
    keep_q=False,
    q_prefix_free=None,
    cached_ori=False,
    reuse_k=False,
    unit_sync: tla.Constexpr[bool] = False,
    pv0=None,
    keep_q_suffix: tla.Constexpr[bool] = False,
    prefetched_k: tla.Constexpr[bool] = False,
    one_ub_score: tla.Constexpr[bool] = False,
    k_prefix_ready=None,
    cached_ori_columns: tla.Constexpr[int] = D_CHUNK,
    alias_query_slot=None,
    split_rows=False,
):
    c0 = 0
    with tla.cube():
        if direct_kv:
            _wait_both_aiv(
                sync.kv_stage_ready if k_prefix_ready is None else k_prefix_ready,
                tla.pipes.MTE1,
            )
        elif not prefetched_k:
            _csa_wait_score_k(sync, slot, phase0, phase1, phase0_free, phased, reuse_k)
        if first_tile:
            if two_q_slots:
                if q_slot_a == 0:
                    tla.wait_flag(sync.q_l1_ready)
                elif vector_query:
                    _wait_both_aiv(sync.q_vector_ready, tla.pipes.MTE1)
                else:
                    tla.wait_flag(sync.q_second_ready)
            else:
                tla.wait_flag(sync.q_l1_ready)
        ub_s_dst = _matrix_tensor(
            bufs.ub_s + (0 if one_ub_score else slot_s) * (_bc_rows8(m - m // 2) * KV_BLOCK),
            m,
            n_blk,
            KV_BLOCK,
            1,
            tla.arch.RowMajor,
        )
        l0c_s = tla.make_tensor(
            bufs.l0c_s + slot_s * (m * KV_BLOCK),
            tla.make_layout_with_tag((m, n_blk), tla.Float32, tla.arch.L0Clayout),
        )
        if slot_s == 0:
            tla.wait_flag(sync.s_fix_done)
        if slot_s == 1:
            tla.wait_flag(sync.s_fix_done1)
        for c in static_range(NUM_D_CHUNKS):
            if tla.const_expr(k_prefix_ready is not None and c == _DECODE_K_PREFIX // D_CHUNK):
                _wait_both_aiv(sync.kv_stage_ready, tla.pipes.MTE1)
            if phase0 is not None and phased and (c == (2 if unit_sync else 3)):
                _k_slot_ready_wait(sync, slot)
            if tla.const_expr(alias_query_slot is not None):
                alias = _k_slot_ptr(bufs, alias_query_slot)
                offset = (c if c < 3 else 2) * Q_ROWS * D_CHUNK
                panel = bufs.l1_q if c == 2 else alias + offset
                q_chunk = tla.make_tensor(panel, tla.make_layout_with_tag((m, D_CHUNK), dtype, tla.arch.zN))
            else:
                half = c // 2
                l1q = l1_q_tensor(_q_slot_ptr(bufs, q_slot_a if half == 0 else q_slot_b), dtype, m)
                q_chunk = _matrix_view(l1q, c0, c % 2, m, D_CHUNK)
            k_base = _k_slot_ptr(bufs, slot)
            if c * D_CHUNK < cached_ori_columns and cached_ori:
                k_base = bufs.l1_ori
            head = tla.make_tensor(
                k_base + c * (D_CHUNK * KV_BLOCK),
                tla.make_layout_with_tag((D_CHUNK, KV_BLOCK), dtype, tla.arch.nZ),
            )
            k_chunk = _matrix_view(head, 0, 0, D_CHUNK, n_blk)
            slot_l0 = c % 2
            l0a_ptr = bufs.l0a0 if slot_l0 == 0 else bufs.l0a1
            l0b_ptr = bufs.l0b0 if slot_l0 == 0 else bufs.l0b1
            if keep_q and c < 2:
                # L0A operands occupy whole 16-row fractals, so a PV tile with
                # m < 16 reaches into the next 16-row slot. Keep the retained Q
                # prefix past that padded region or the PV copy overwrites it.
                l0a_ptr = l0a_ptr + (m + 15) // 16 * 16 * D_CHUNK
            l0_q = tla.make_tensor_like(l0a_ptr, q_chunk)
            l0_k = tla.make_tensor_like(l0b_ptr, k_chunk)
            if slot_l0 == 0:
                if c != 0 or not prefetched_k:
                    tla.wait_flag(sync.ab_free0)
                if not keep_q or c >= 2 or first_tile:
                    tla.copy(l0_q, q_chunk)
                if keep_q_suffix and c == 2 and is_last_tile:
                    tla.set_flag(sync.q_l0a_free)
                if c != 0 or not prefetched_k:
                    _csa_copy_score_pieces(bufs, l0_k, k_chunk, slot, c, dtype, split_rows)
                tla.set_flag(sync.ab_ready0)
            else:
                tla.wait_flag(sync.ab_free1)
                if keep_q_suffix:
                    if c == 1 and first_tile:
                        tla.copy(l0_q, q_chunk)
                        if tla.const_expr(alias_query_slot is not None):
                            tail = _k_slot_ptr(bufs, alias_query_slot) + 2 * Q_ROWS * D_CHUNK
                            q3 = tla.make_tensor(
                                tail,
                                tla.make_layout_with_tag((m, D_CHUNK), dtype, tla.arch.zN),
                            )
                            tla.copy(tla.make_tensor_like(bufs.l0a1, q3), q3)
                        else:
                            q_suffix = l1_q_tensor(_q_slot_ptr(bufs, q_slot_b), dtype, m)
                            last_q = _matrix_view(q_suffix, 0, 1, m, D_CHUNK)
                            tla.copy(tla.make_tensor_like(bufs.l0a1, last_q), last_q)
                elif not keep_q or c >= 2 or first_tile:
                    tla.copy(l0_q, q_chunk)
                if c == 1 and q_prefix_free is not None and first_tile:
                    tla.set_flag(q_prefix_free)
                if c == 3 and keep_q and (not keep_q_suffix) and is_last_tile:
                    tla.set_flag(sync.q_l0a_free)
                _csa_copy_score_pieces(bufs, l0_k, k_chunk, slot, c, dtype, split_rows)
                tla.set_flag(sync.ab_ready1)
            if slot_l0 == 0:
                tla.wait_flag(sync.ab_ready0)
            else:
                tla.wait_flag(sync.ab_ready1)
            tla.mmad(
                l0c_s,
                l0_q,
                l0_k,
                init_c=c == 0,
                unit_flag=(3 if c == 3 else 2) if unit_sync else 0,
            )
            if slot_l0 == 0:
                tla.set_flag(sync.ab_free0)
            else:
                tla.set_flag(sync.ab_free1)
        if pv0 is not None:
            pv_active, pv_slot, pv_count, pv_kind, pv_ori_free, pv_wide = pv0
            if pv_active:
                cached = pv_kind == -1
                if pv_wide and pv_kind == 1 and (pv_count <= 64):
                    width = (pv_count + 15) // 16 * 16
                    _csa_prefetch_first_value(
                        sync,
                        bufs,
                        pv_slot,
                        dtype,
                        width,
                        False,
                        pv_ori_free,
                        HEAD_DIM // 2,
                    )
                elif pv_count > 112:
                    _csa_prefetch_first_value(
                        sync,
                        bufs,
                        pv_slot,
                        dtype,
                        KV_BLOCK,
                        cached,
                        pv_ori_free,
                        D_CHUNK,
                    )
                elif pv_count <= 16:
                    _csa_prefetch_first_value(sync, bufs, pv_slot, dtype, 16, cached, pv_ori_free, D_CHUNK)
                elif pv_count <= 32:
                    _csa_prefetch_first_value(sync, bufs, pv_slot, dtype, 32, cached, pv_ori_free, D_CHUNK)
                else:
                    width = (pv_count + 15) // 16 * 16
                    _csa_prefetch_first_value(sync, bufs, pv_slot, dtype, width, cached, pv_ori_free, D_CHUNK)
        if not unit_sync:
            if slot_s == 0:
                _signal_pipe(sync.s_mm_ready)
            if slot_s == 1:
                _signal_pipe(sync.s_mm_ready1)
        _wait_both_aiv(sync.s_free, tla.pipes.FIX)
        tla.copy(
            ub_s_dst,
            l0c_s,
            tla.params.CopyL0C2DstParams(
                unit_flag=3 if unit_sync else 0,
                l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M,
            ),
        )
        if slot_s == 0:
            tla.set_flag(sync.s_fix_done)
        if slot_s == 1:
            tla.set_flag(sync.s_fix_done1)
        _set_both_aiv(sync.s_ready, tla.pipes.FIX)
        if is_last_tile and (not keep_q):
            if two_q_slots:
                if q_slot_a == 0:
                    tla.set_flag(sync.q_l0a_free)
                elif vector_query:
                    _set_both_aiv(sync.q_vector_free, tla.pipes.MTE1)
                else:
                    tla.set_flag(sync.q_second_free)
            else:
                tla.set_flag(sync.q_l0a_free)


@tla.jit
def iterate_bmm2_seg(
    sync,
    bufs,
    seg,
    slot_k,
    m,
    dtype,
    slot_p=0,
    n_k=KV_BLOCK,
    compact=False,
    preload_v=False,
    cached_ori=False,
    ori_free=None,
    split_fix: tla.Constexpr[bool] = False,
    single_p_free=None,
    columns: tla.Constexpr[int] = D_CHUNK,
    first_v_loaded=False,
    wait_single_p=True,
    signal_single_p=True,
    single_p_l1: tla.Constexpr[bool] = False,
    cached_ori_columns: tla.Constexpr[int] = D_CHUNK,
    split_rows=False,
    key_columns: tla.Constexpr[int] = HEAD_DIM,
    seg_slots: tla.Constexpr[bool] = False,
):
    c0 = 0
    with tla.cube():
        l1p = l1_p_tensor(bufs.l1_p + (0 if single_p_l1 else slot_p) * bufs.p_stride, dtype, m)
        head = _k_slot_ptr(bufs, slot_k, key_columns)
        if seg * columns < cached_ori_columns and cached_ori:
            head = bufs.l1_ori
        v_seg_full = tla.make_tensor(
            head + seg * (KV_BLOCK * columns),
            tla.make_layout_with_tag((KV_BLOCK, columns), dtype, tla.arch.zN),
        )
        p_tile = _matrix_view(l1p, c0, c0, m, n_k)
        v_seg = _matrix_view(v_seg_full, c0, c0, n_k, columns)
        slot = seg % 2
        l0a_ptr = bufs.l0a0 if slot == 0 else bufs.l0a1
        l0b_ptr = bufs.l0b0 if slot == 0 else bufs.l0b1
        l0_p = tla.make_tensor_like(bufs.l0a0 if single_p_free is not None else l0a_ptr, p_tile)
        l0_v = tla.make_tensor_like(l0b_ptr, v_seg)
        if compact or n_k != KV_BLOCK:
            l0_v = tla.make_tensor(l0b_ptr, tla.make_layout_with_tag((n_k, columns), dtype, tla.arch.nZ))
        m_f = (m + 15) // 16 * 16
        if tla.const_expr(seg_slots):
            l0c_seg = tla.make_tensor(
                bufs.l0c_o + slot * (m_f * columns),
                tla.make_layout_with_tag((m, columns), tla.Float32, tla.arch.L0Clayout),
            )
            if slot == 0:
                tla.wait_flag(sync.o_fix_done0)
            else:
                tla.wait_flag(sync.o_fix_done1)
        else:
            l0c_seg = tla.make_tensor(
                bufs.l0c_o + seg * (m_f * columns),
                tla.make_layout_with_tag((m, columns), tla.Float32, tla.arch.L0Clayout),
            )
            if seg == 0:
                tla.wait_flag(sync.o_fix_done0)
            elif seg == HEAD_DIM // (2 * columns) and split_fix:
                tla.wait_flag(sync.o_fix_done1)
        if seg < 2:
            if slot == 0:
                if not first_v_loaded:
                    tla.wait_flag(sync.ab_free0)
                if preload_v:
                    if not first_v_loaded:
                        _csa_copy_value_pieces(bufs, l0_v, v_seg, slot_k, seg, dtype, split_rows, columns)
                        if cached_ori and cached_ori_columns == columns:
                            tla.set_flag(ori_free)
                    _wait_both_aiv(sync.p_ready, tla.pipes.MTE1)
                    if single_p_free is not None and wait_single_p:
                        tla.wait_flag(single_p_free)
                    tla.copy(l0_p, p_tile)
                    if tla.const_expr(single_p_l1):
                        _set_both_aiv(sync.p_free, tla.pipes.MTE1)
                else:
                    tla.copy(l0_p, p_tile)
                    _csa_copy_value_pieces(bufs, l0_v, v_seg, slot_k, seg, dtype, split_rows, columns)
                tla.set_flag(sync.ab_ready0)
            else:
                tla.wait_flag(sync.ab_free1)
                if single_p_free is None:
                    tla.copy(l0_p, p_tile)
                _csa_copy_value_pieces(bufs, l0_v, v_seg, slot_k, seg, dtype, split_rows, columns)
                tla.set_flag(sync.ab_ready1)
        elif slot == 0:
            tla.wait_flag(sync.ab_free0)
            _csa_copy_value_pieces(bufs, l0_v, v_seg, slot_k, seg, dtype, split_rows, columns)
            tla.set_flag(sync.ab_ready0)
        else:
            tla.wait_flag(sync.ab_free1)
            _csa_copy_value_pieces(bufs, l0_v, v_seg, slot_k, seg, dtype, split_rows, columns)
            tla.set_flag(sync.ab_ready1)
        if tla.const_expr(seg > 0 and (seg + 1) * columns == cached_ori_columns):
            if cached_ori:
                tla.set_flag(ori_free)
        if slot == 0:
            tla.wait_flag(sync.ab_ready0)
        else:
            tla.wait_flag(sync.ab_ready1)
        tla.mmad(l0c_seg, l0_p, l0_v, init_c=True, unit_flag=3 if split_fix else 0)
        if slot == 0:
            tla.set_flag(sync.ab_free0)
        else:
            tla.set_flag(sync.ab_free1)
        if seg == HEAD_DIM // columns - 1 and single_p_free is not None and signal_single_p:
            tla.set_flag(single_p_free)


@tla.jit
def iterate_bmm2_fixpipe(sync, bufs, m, start_output=False):
    with tla.cube():
        ub_full = _matrix_tensor(
            bufs.ub_o if start_output else bufs.ub_otmp_full,
            m,
            HEAD_DIM,
            HEAD_DIM,
            1,
            tla.arch.RowMajor,
        )
        l0c_full = tla.make_tensor(
            bufs.l0c_o,
            tla.make_layout_with_tag((m, HEAD_DIM), tla.Float32, tla.arch.L0Clayout),
        )
        _signal_pipe(sync.o_mm_ready0)
        _wait_both_aiv(sync.o_free, tla.pipes.FIX)
        tla.copy(
            ub_full,
            l0c_full,
            tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M),
        )
        tla.set_flag(sync.o_fix_done0)
        _set_both_aiv(sync.o_ready, tla.pipes.FIX)


@tla.jit
def iterate_bmm2_fixpipe_seg(sync, bufs, seg: tla.Constexpr[int], m, free0, free1, ready0, ready1):
    """Drain one PV segment of the wide-M path into its double-buffered UB panel."""
    with tla.cube():
        rows = m - m // 2
        if tla.const_expr(seg % 2 == 0):
            ub_seg = _matrix_tensor(bufs.ub_otmp_full, m, D_CHUNK, D_CHUNK, 1, tla.arch.RowMajor)
            l0c_seg = tla.make_tensor(
                bufs.l0c_o,
                tla.make_layout_with_tag((m, D_CHUNK), tla.Float32, tla.arch.L0Clayout),
            )
            _signal_pipe(sync.o_mm_ready0)
            _wait_both_aiv(free0, tla.pipes.FIX)
            tla.copy(
                ub_seg,
                l0c_seg,
                tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M),
            )
            tla.set_flag(sync.o_fix_done0)
            _set_both_aiv(ready0, tla.pipes.FIX)
        else:
            ub_seg = _matrix_tensor(
                bufs.ub_otmp_full + rows * D_CHUNK,
                m,
                D_CHUNK,
                D_CHUNK,
                1,
                tla.arch.RowMajor,
            )
            l0c_seg = tla.make_tensor(
                bufs.l0c_o + m * D_CHUNK,
                tla.make_layout_with_tag((m, D_CHUNK), tla.Float32, tla.arch.L0Clayout),
            )
            _signal_pipe(sync.o_mm_ready1)
            _wait_both_aiv(free1, tla.pipes.FIX)
            tla.copy(
                ub_seg,
                l0c_seg,
                tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M),
            )
            tla.set_flag(sync.o_fix_done1)
            _set_both_aiv(ready1, tla.pipes.FIX)


@tla.jit
def _csa_fix_pv_half(sync, bufs, m, rows, part, fresh, free_flag, ready_flag):
    with tla.cube():
        width = HEAD_DIM // 2
        gm_layout = _matrix_layout(m, width, HEAD_DIM, 1, tla.arch.RowMajor)
        tmp_layout = _matrix_layout(m, width, width, 1, tla.arch.RowMajor)
        acc = tla.make_tensor(
            bufs.l0c_o + part * m * width,
            tla.make_layout_with_tag((m, width), tla.Float32, tla.arch.L0Clayout),
        )
        done = sync.o_fix_done0 if part == 0 else sync.o_fix_done1
        _wait_both_aiv(free_flag, tla.pipes.FIX)
        if fresh:
            result = tla.make_tensor(bufs.ub_o + part * width, gm_layout)
            tla.copy(
                result,
                acc,
                tla.params.CopyL0C2DstParams(unit_flag=3, l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M),
            )
        else:
            result = tla.make_tensor(bufs.ub_otmp_full + part * rows * width, tmp_layout)
            tla.copy(
                result,
                acc,
                tla.params.CopyL0C2DstParams(unit_flag=3, l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M),
            )
        tla.set_flag(done)
        _set_both_aiv(ready_flag, tla.pipes.FIX)


@tla.jit
def release_k(sync, slot):
    with tla.cube():
        _k_slot_free(sync, slot)


@tla.jit
def split_g_mte2_pair(sync):
    with tla.cube():
        tla.cross_core_set_flag(sync.s2_mte2, tla.pipes.MTE2)
        tla.cross_core_wait_flag(sync.s2_mte2, tla.pipes.MTE2)


@tla.jit
def pair_rendezvous(sync):
    with tla.cube():
        tla.pipe_barrier(tla.pipes.ALL)
        tla.cross_core_set_flag(sync.s2_rendezvous, tla.pipes.FIX)
        tla.cross_core_wait_flag(sync.s2_rendezvous, tla.pipes.SCALAR)


VL = 64


@tla.jit
def init_output_gm(sync, bufs, gm, base_elem, total_elem, fill_dtype, use_lse_buf=0):
    src = bufs.ub_init_lse if use_lse_buf == 1 else bufs.ub_init
    ub = _vector_tensor(src, INIT_POP_ELE, 1)
    _signal_pipe(sync.init_mte3_v)
    with tla.vec.func(mode="simd"):
        zero = tla.full(0.0, dtype=fill_dtype)
        for c in tla.range(INIT_POP_ELE // VL):
            _vector_view(ub, c, VL).store(zero, params=tla.params.UnalignStoreParams())
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
    _signal_pipe(sync.init_v_mte3)
    loop_cnt = total_elem // INIT_POP_ELE
    tail = total_elem - loop_cnt * INIT_POP_ELE
    for i in tla.range(loop_cnt):
        gm_blk = _vector_tensor(gm.ptr + base_elem + i * INIT_POP_ELE, INIT_POP_ELE, 1)
        tla.copy(gm_blk, ub)
    if tail > 0:
        gm_tail = _vector_tensor(gm.ptr + base_elem + loop_cnt * INIT_POP_ELE, tail, 1)
        tla.copy(gm_tail, _vector_view(ub, 0, tail))
    _signal_pipe(sync.init_mte3_v)


def _lse_total_len(total_output, total_lse, head_dim):
    d = int(getattr(head_dim, "value", head_dim))
    if d == 0:
        return total_lse
    return total_output // d


@tla.jit
def init_output_single_core(
    sync,
    bufs,
    attention_out,
    lse,
    total_output,
    total_lse,
    enable_lse,
    dtype_in,
    head_dim: tla.Constexpr[int] = 0,
):
    vec_core_num = tla.arch.block_num() * 2
    vec_idx = tla.arch.block_idx() * 2 + tla.arch.sub_block_idx()
    single = (total_output + vec_core_num - 1) // vec_core_num
    off = vec_idx * single
    if off < total_output:
        actual = total_output - off
        if actual > single:
            actual = single
        init_output_gm(sync, bufs, attention_out, off, actual, dtype_in, 0)
    if enable_lse == 1:
        lse_len = _lse_total_len(total_output, total_lse, head_dim)
        single_l = (lse_len + vec_core_num - 1) // vec_core_num
        off_l = vec_idx * single_l
        if off_l < lse_len:
            actual_l = lse_len - off_l
            if actual_l > single_l:
                actual_l = single_l
            init_output_gm(sync, bufs, lse, off_l, actual_l, tla.Float32, 1)


@tla.jit
def clean_output(
    sync,
    bufs,
    attention_out,
    lse,
    need_init,
    total_output,
    total_lse,
    enable_lse,
    dtype_in,
    head_dim: tla.Constexpr[int] = 0,
):
    with tla.vector():
        if need_init == 1:
            init_output_single_core(
                sync,
                bufs,
                attention_out,
                lse,
                total_output,
                total_lse,
                enable_lse,
                dtype_in,
                head_dim=head_dim,
            )


@tla.jit
def _ub_s(bufs, rows, slot=0):
    return _matrix_tensor(bufs.ub_s + slot * (_bc_rows8(rows) * KV_BLOCK), rows, KV_BLOCK, KV_BLOCK, 1)


@tla.jit
def _ub_p(bufs, rows):
    ub_rm = _matrix_tensor(bufs.ub_p, rows, KV_BLOCK, KV_BLOCK, 1)
    return tla.make_tensor_like(bufs.ub_p, ub_rm, tla.arch.zN)


@tla.jit
def _dm(bufs, rows, slot=0):
    return _vector_tensor(bufs.ub_dm + slot * _bc_rows8(rows), rows, 1)


@tla.jit
def _sum(bufs, rows, slot=0):
    return _vector_tensor(bufs.ub_sum + slot * _bc_rows8(rows), rows, 1)


@tla.jit
def _max(bufs, rows, slot=0):
    return _vector_tensor(bufs.ub_max + slot * _bc_rows8(rows), rows, 1)


@tla.jit
def _stats(ptr, rows):
    return _vector_tensor(ptr, rows, 1)


@tla.jit
def vec_init_from_sinks(
    sync,
    bufs,
    sinks,
    m,
    rows,
    sink_off=0,
    has_sinks=1,
    sink_cap=0,
    slot_sum=0,
    slot_max=0,
):
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        sink_len = sink_cap if sink_cap > 0 else rows
        ub_sink = _stats(bufs.ub_sink, sink_len)
        gm_sink_all = _vector_tensor(sinks.ptr, sink_len, 1)
        if has_sinks == 1:
            sync.m_sink.lock(pipe=tla.pipes.MTE2)
            if sink_cap == 0:
                s_off = sink_off + sub * rows
                if sub * rows >= m:
                    s_off = sink_off
                gm_sink = _vector_tensor(sinks.ptr + s_off, rows, 1)
                tla.copy(ub_sink, gm_sink)
            else:
                tla.copy(ub_sink, gm_sink_all)
            sync.m_sink.unlock(pipe=tla.pipes.MTE2)
        sync.m_sink.lock(pipe=tla.pipes.VECTOR)
        ub_max = _max(bufs, rows, slot_max)
        ub_sum = _sum(bufs, rows, slot_sum)
        with tla.vec.func(mode="simd"):
            # The DSL elides underscore-prefixed assignments, so keep the original
            # name and silence the unused-local check instead of renaming it.
            preg = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)  # noqa: F841
            one_mask, _ = tla.update_mask(1, dtype=tla.Float32)
            brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
            zero = tla.full(0.0, dtype=tla.Float32)
            one = tla.full(1.0, dtype=tla.Float32)
            minreg = tla.full(MIN_F, dtype=tla.Float32)
            for r in tla.range(rows):
                ub_max_r = _vector_view(ub_max, r, 1)
                ub_sum_r = _vector_view(ub_sum, r, 1)
                if has_sinks == 1:
                    sink_row = sink_off + sub * rows + r if sink_cap > 0 else r
                    ub_sink_r = _vector_view(ub_sink, sink_row, 1)
                    ub_max_r.store(
                        ub_sink_r.load(params=brc),
                        params=tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
                    )
                    ub_sum_r.store(
                        one,
                        params=tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
                    )
                else:
                    ub_max_r.store(
                        minreg,
                        params=tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
                    )
                    ub_sum_r.store(
                        zero,
                        params=tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
                    )
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        sync.m_sink.unlock(pipe=tla.pipes.VECTOR)


@tla.jit
def process_vec1(
    sync,
    bufs,
    scale,
    tail_n,
    m,
    rows,
    dtype_in,
    slot_s=0,
    slot_p=0,
    slot_sum_rd=0,
    slot_max_rd=0,
):
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        ub_s = _ub_s(bufs, rows, slot_s)
        ub_p = _ub_p(bufs, rows)
        ub_max = _max(bufs, rows, slot_s)
        ub_max_rd = _max(bufs, rows, slot_max_rd)
        ub_sum = _sum(bufs, rows, slot_s)
        ub_sum_rd = _sum(bufs, rows, slot_sum_rd)
        ub_dm = _dm(bufs, rows, slot_s)
        _wait_both_aiv(sync.s_ready, tla.pipes.VECTOR)
        sync.m_p.lock(pipe=tla.pipes.VECTOR)
        n0 = tail_n
        if n0 > VL:
            n0 = tla.as_numeric(VL)
        n1 = tail_n - VL
        if n1 > VL:
            n1 = tla.as_numeric(VL)
        if n1 < 0:
            n1 = tla.as_numeric(0)
        with tla.vec.func(mode="simd"):
            preg = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            preg_b16 = tla.create_mask(pattern=tla.mask.ALL, dtype=dtype_in)
            preg0, _ = tla.update_mask(n0, dtype=tla.Float32)
            preg1, _ = tla.update_mask(n1, dtype=tla.Float32)
            one_mask, _ = tla.update_mask(1, dtype=tla.Float32)
            minreg = tla.full(MIN_F, dtype=tla.Float32)
            cast_zero = tla.params.CastParams(
                reg_slot=tla.params.RegSlot.ZERO,
                sat_mode=tla.params.SatMode.SAT,
                round_mode=tla.params.RoundMode.CAST_ROUND,
            )
            cast_one = tla.params.CastParams(
                reg_slot=tla.params.RegSlot.ONE,
                sat_mode=tla.params.SatMode.SAT,
                round_mode=tla.params.RoundMode.CAST_ROUND,
            )
            brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
            if tail_n == KV_BLOCK:
                for r in tla.range(rows):
                    s0 = _matrix_view(ub_s, r, 0, 1, VL)
                    s1 = _matrix_view(ub_s, r, 1, 1, VL)
                    v0 = tla.mul(s0.load(), scale, mask=preg)
                    v1 = tla.mul(s1.load(), scale, mask=preg)
                    v0 = tla.where(preg0, v0, minreg)
                    v1 = tla.where(preg1, v1, minreg)
                    s0.store(v0, mask=preg)
                    s1.store(v1, mask=preg)
                    tmax = tla.max(v0, v1, mask=preg).reduce(tla.ReductionOp.MAX, mask=preg)
                    ub_max_r = _vector_view(ub_max, r, 1)
                    ub_dm_r = _vector_view(ub_dm, r, 1)
                    old_max = _vector_view(ub_max_rd, r, 1).load(params=brc)
                    new_max = tla.max(old_max, tmax, mask=preg)
                    ub_max_r.store(
                        new_max,
                        params=tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
                    )
                    ub_dm_r.store(
                        tla.exp(tla.sub(old_max, new_max, mask=preg), mask=preg),
                        params=tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
                    )
                tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
                preg_i = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int16)
                v = tla.arange(base=0, order="increase", dtype=tla.Int16)
                hi_sel = tla.shift_right(v, 6, mask=preg_i)
                perm_u = tla.sub(
                    tla.mul(v, 2, mask=preg_i),
                    tla.mul(hi_sel, 127, mask=preg_i),
                    mask=preg_i,
                ).bitcast(tla.UInt16)
                block_store = tla.params.BlockStoreParams(block_stride=ub_p.stride[1][1] // ub_p.shape[1][0])
                for r2 in tla.range(rows):
                    ub_max_b = _vector_view(ub_max, r2, 1)
                    ub_sum_b = _vector_view(ub_sum, r2, 1)
                    ub_dm_b = _vector_view(ub_dm, r2, 1)
                    mx = ub_max_b.load(params=brc)
                    dm = ub_dm_b.load(params=brc)
                    ps0 = _matrix_view(ub_s, r2, 0, 1, VL)
                    e0 = tla.exp(tla.sub(ps0.load(), mx, mask=preg), mask=preg)
                    rec0 = e0.reduce(tla.ReductionOp.ADD, mask=preg)
                    ps1 = _matrix_view(ub_s, r2, 1, 1, VL)
                    e1 = tla.exp(tla.sub(ps1.load(), mx, mask=preg), mask=preg)
                    rec1 = e1.reduce(tla.ReductionOp.ADD, mask=preg)
                    tsum = tla.add(rec0, rec1, mask=preg)
                    d0 = e0.to(dtype_in, cast_zero, mask=preg)
                    d1 = e1.to(dtype_in, cast_one, mask=preg)
                    merged = tla.bitwise_or(d0, d1, mask=preg_b16)
                    tight = tla.gather(merged, perm_u)
                    _matrix_view(ub_p, r2, 0, 1, KV_BLOCK).store(tight, params=block_store)
                    old_sum = _vector_view(ub_sum_rd, r2, 1).load(params=brc)
                    new_sum = tla.add(tla.mul(old_sum, dm, mask=preg), tsum, mask=preg)
                    ub_sum_b.store(
                        new_sum,
                        params=tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
                    )
                tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
            elif tail_n <= VL:
                for r in tla.range(rows):
                    s0 = _matrix_view(ub_s, r, 0, 1, VL)
                    v0 = tla.mul(s0.load(), scale, mask=preg)
                    v0 = tla.where(preg0, v0, minreg)
                    s0.store(v0, mask=preg)
                    tmax = v0.reduce(tla.ReductionOp.MAX, mask=preg)
                    ub_max_r = _vector_view(ub_max, r, 1)
                    ub_dm_r = _vector_view(ub_dm, r, 1)
                    old_max = _vector_view(ub_max_rd, r, 1).load(params=brc)
                    new_max = tla.max(old_max, tmax, mask=preg)
                    ub_max_r.store(
                        new_max,
                        params=tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
                    )
                    ub_dm_r.store(
                        tla.exp(tla.sub(old_max, new_max, mask=preg), mask=preg),
                        params=tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
                    )
                tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
                preg_i = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int16)
                v = tla.arange(base=0, order="increase", dtype=tla.Int16)
                hi_sel = tla.shift_right(v, 6, mask=preg_i)
                perm_u = tla.sub(
                    tla.mul(v, 2, mask=preg_i),
                    tla.mul(hi_sel, 127, mask=preg_i),
                    mask=preg_i,
                ).bitcast(tla.UInt16)
                block_store = tla.params.BlockStoreParams(block_stride=ub_p.stride[1][1] // ub_p.shape[1][0])
                for r2 in tla.range(rows):
                    ub_max_b = _vector_view(ub_max, r2, 1)
                    ub_sum_b = _vector_view(ub_sum, r2, 1)
                    ub_dm_b = _vector_view(ub_dm, r2, 1)
                    mx = ub_max_b.load(params=brc)
                    dm = ub_dm_b.load(params=brc)
                    ps0 = _matrix_view(ub_s, r2, 0, 1, VL)
                    e0 = tla.exp(tla.sub(ps0.load(), mx, mask=preg), mask=preg)
                    rec0 = e0.reduce(tla.ReductionOp.ADD, mask=preg)
                    d0 = e0.to(dtype_in, cast_zero, mask=preg)
                    tight = tla.gather(d0, perm_u)
                    _matrix_view(ub_p, r2, 0, 1, KV_BLOCK).store(tight, params=block_store)
                    old_sum = _vector_view(ub_sum_rd, r2, 1).load(params=brc)
                    new_sum = tla.add(tla.mul(old_sum, dm, mask=preg), rec0, mask=preg)
                    ub_sum_b.store(
                        new_sum,
                        params=tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
                    )
                tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
            else:
                for r in tla.range(rows):
                    s0 = _matrix_view(ub_s, r, 0, 1, VL)
                    s1 = _matrix_view(ub_s, r, 1, 1, VL)
                    v0 = tla.mul(s0.load(), scale, mask=preg)
                    v1 = tla.mul(s1.load(), scale, mask=preg)
                    v1 = tla.where(preg1, v1, minreg)
                    s0.store(v0, mask=preg)
                    s1.store(v1, mask=preg)
                    tmax = tla.max(v0, v1, mask=preg).reduce(tla.ReductionOp.MAX, mask=preg)
                    ub_max_r = _vector_view(ub_max, r, 1)
                    ub_dm_r = _vector_view(ub_dm, r, 1)
                    old_max = _vector_view(ub_max_rd, r, 1).load(params=brc)
                    new_max = tla.max(old_max, tmax, mask=preg)
                    ub_max_r.store(
                        new_max,
                        params=tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
                    )
                    ub_dm_r.store(
                        tla.exp(tla.sub(old_max, new_max, mask=preg), mask=preg),
                        params=tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
                    )
                tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
                preg_i = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int16)
                v = tla.arange(base=0, order="increase", dtype=tla.Int16)
                hi_sel = tla.shift_right(v, 6, mask=preg_i)
                perm_u = tla.sub(
                    tla.mul(v, 2, mask=preg_i),
                    tla.mul(hi_sel, 127, mask=preg_i),
                    mask=preg_i,
                ).bitcast(tla.UInt16)
                block_store = tla.params.BlockStoreParams(block_stride=ub_p.stride[1][1] // ub_p.shape[1][0])
                for r2 in tla.range(rows):
                    ub_max_b = _vector_view(ub_max, r2, 1)
                    ub_sum_b = _vector_view(ub_sum, r2, 1)
                    ub_dm_b = _vector_view(ub_dm, r2, 1)
                    mx = ub_max_b.load(params=brc)
                    dm = ub_dm_b.load(params=brc)
                    ps0 = _matrix_view(ub_s, r2, 0, 1, VL)
                    e0 = tla.exp(tla.sub(ps0.load(), mx, mask=preg), mask=preg)
                    rec0 = e0.reduce(tla.ReductionOp.ADD, mask=preg)
                    ps1 = _matrix_view(ub_s, r2, 1, 1, VL)
                    e1 = tla.exp(tla.sub(ps1.load(), mx, mask=preg), mask=preg)
                    rec1 = e1.reduce(tla.ReductionOp.ADD, mask=preg)
                    tsum = tla.add(rec0, rec1, mask=preg)
                    d0 = e0.to(dtype_in, cast_zero, mask=preg)
                    d1 = e1.to(dtype_in, cast_one, mask=preg)
                    merged = tla.bitwise_or(d0, d1, mask=preg_b16)
                    tight = tla.gather(merged, perm_u)
                    _matrix_view(ub_p, r2, 0, 1, KV_BLOCK).store(tight, params=block_store)
                    old_sum = _vector_view(ub_sum_rd, r2, 1).load(params=brc)
                    new_sum = tla.add(tla.mul(old_sum, dm, mask=preg), tsum, mask=preg)
                    ub_sum_b.store(
                        new_sum,
                        params=tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
                    )
                tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        _set_both_aiv(sync.s_free, tla.pipes.VECTOR)
        l1p = tla.make_tensor(
            bufs.l1_p + slot_p * bufs.p_stride,
            tla.make_layout_with_tag((m, KV_BLOCK), dtype_in, tla.arch.zN),
        )
        l1p_rows = _matrix_view(l1p, sub, 0, rows, KV_BLOCK)
        sync.m_p.unlock(pipe=tla.pipes.VECTOR)
        sync.m_p.lock(pipe=tla.pipes.MTE3)
        _signal_pipe(sync.p_data_ready)
        tla.copy(l1p_rows, ub_p)
        sync.m_p.unlock(pipe=tla.pipes.MTE3)
        _set_both_aiv(sync.p_ready, tla.pipes.MTE3)


_FOLD_CMP_SOURCE = r"""
#include "kernel_operator.h"

using namespace AscendC::MicroAPI;
using AscendC::CMPMODE;
using AscendC::SpecialPurposeReg;
static constexpr CastTrait fold_float_cast = {RegLayout::UNKNOWN, SatMode::UNKNOWN,
    MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

__simd_vf__ void FindRuns(__ubuf__ int32_t* out, __ubuf__ int32_t* source,
                          uint32_t count) {
    auto full = CreateMask<int32_t, MaskPattern::ALL>();
    auto* previous = source - 1;
    UnalignRegForLoad prev_reg;
    UnalignRegForStore out_reg;
    LoadUnAlignPre(prev_reg, previous);
    uint32_t remaining = count;
    uint32_t first = 1;
    auto head = UpdateMask<int32_t>(first);
    ClearSpr<SpecialPurposeReg::AR>();
    for (uint16_t col = 0; col < count; col += 64) {
        RegTensor<int32_t> ids, prev, positions, packed;
        LoadAlign(ids, source + col);
        LoadUnAlign(prev, prev_reg, previous, 64);
        auto active = UpdateMask<int32_t>(remaining);
        MaskReg changed;
        Compare<int32_t, CMPMODE::NE>(changed, ids, prev, active);
        if (col == 0) {
            MaskOr(changed, changed, head, full);
        }
        Arange(positions, (int32_t)col);
        GatherMask<int32_t, GatherMaskMode::STORE_REG>(packed, positions, changed);
        StoreUnAlign(out, packed, out_reg);
    }
    StoreUnAlignPost(out, out_reg);
}

__simd_vf__ void EmitRuns(__ubuf__ int32_t* ids_out, __ubuf__ float* log_out,
                          __ubuf__ int32_t* positions, __ubuf__ int32_t* source,
                          uint32_t groups) {
    auto* next = positions + 1;
    UnalignRegForLoad next_reg;
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    LocalMemBar<MemType::SCALAR_STORE, MemType::VEC_LOAD>();
    LoadUnAlignPre(next_reg, next);
    uint32_t remaining = groups;
    for (uint16_t col = 0; col < groups; col += 64) {
        RegTensor<int32_t> starts, ends, n, ids;
        RegTensor<float> weights, logs;
        auto active = UpdateMask<int32_t>(remaining);
        LoadAlign(starts, positions + col);
        LoadUnAlign(ends, next_reg, next, 64);
        Gather(ids, source, (RegTensor<uint32_t>&)starts, active);
        Sub(n, ends, starts, active);
        Cast<float, int32_t, fold_float_cast>(weights, n, active);
        Ln(logs, weights, active);
        StoreAlign(ids_out + col, ids, active);
        StoreAlign(log_out + col, logs, active);
    }
}

extern "C" {
[aicore] __attribute__((always_inline)) void fold_one_cmp_row(
    uint64_t ids_in, uint64_t pos, uint64_t ids_out, uint64_t logs,
    uint64_t length, int32_t length_in) {
    auto* source = reinterpret_cast<__ubuf__ int32_t *>(ids_in);
    auto* positions = reinterpret_cast<__ubuf__ int32_t *>(pos);
    auto* count_out = reinterpret_cast<__ubuf__ int32_t *>(length);
    if (length_in == 0) {
        count_out[0] = 0;
        return;
    }
    FindRuns(positions, source, length_in);
    const uint32_t groups = AscendC::GetSpr<SpecialPurposeReg::AR>() / sizeof(int32_t);
    const int32_t count = static_cast<int32_t>(groups);
    count_out[0] = count == length_in ? -count : count;
    positions[groups] = length_in;
    EmitRuns(reinterpret_cast<__ubuf__ int32_t *>(ids_out),
             reinterpret_cast<__ubuf__ float *>(logs), positions, source, groups);
}
}
"""


@tla.extern(source=_FOLD_CMP_SOURCE, name="fold_one_cmp_row")
def _fold_one_cmp_row(
    source: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    positions: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    ids: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    log_counts: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    count: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    length: tla.Int32,
) -> None: ...


@tla.jit
def _fold_indices_batch(
    source,
    topk_in,
    ids,
    log_counts,
    topk_out,
    input_ids,
    input_lens,
    positions,
    output_ids,
    output_log,
    output_lens,
    width,
    start,
    count,
    limit,
    released,
    input_scalar,
    input_vector,
    output_scalar,
    output_vector,
):
    row_shape = _vector_layout(count, 1)
    tile_shape = _vector_layout(count * width, 1)
    tla.wait_flag(released)
    tla.copy(
        tla.make_tensor(input_ids, tile_shape),
        tla.make_tensor(source.ptr + start * width, tile_shape),
    )
    tla.copy(
        tla.make_tensor(input_lens, row_shape),
        tla.make_tensor(topk_in.ptr + start, row_shape),
    )
    tla.set_flag(input_scalar)
    tla.set_flag(input_vector)
    tla.wait_flag(input_scalar)
    tla.wait_flag(input_vector)
    counts = tla.make_tensor(input_lens, row_shape)
    for r in tla.range(count):
        length = counts[r]
        length = limit if length > limit else length
        length = length if length > 0 else 0
        _fold_one_cmp_row(
            input_ids + r * width,
            positions + r * (width + 64),
            output_ids + r * width,
            output_log + r * width,
            output_lens + r,
            length,
        )
    tla.set_flag(output_scalar)
    tla.set_flag(output_vector)
    tla.wait_flag(output_scalar)
    tla.wait_flag(output_vector)
    tla.copy(
        tla.make_tensor(ids.ptr + start * width, tile_shape),
        tla.make_tensor(output_ids, tile_shape),
    )
    tla.copy(
        tla.make_tensor(log_counts.ptr + start * width, tile_shape),
        tla.make_tensor(output_log, tile_shape),
    )
    tla.copy(
        tla.make_tensor(topk_out.ptr + start, row_shape),
        tla.make_tensor(output_lens, row_shape),
    )
    tla.set_flag(released)


@tla.jit
def _fold_cmp_indices(
    source: tla.Tensor,
    topk_in: tla.Tensor,
    cu_cmp: tla.Tensor,
    ids: tla.Tensor,
    log_counts: tla.Tensor,
    topk_out: tla.Tensor,
    rows: tla.Constexpr[int],
    width: tla.Constexpr[int],
    chunk_rows: tla.Constexpr[int],
    ub_arena,
) -> None:
    size = chunk_rows * width
    record0 = _take_ub(ub_arena, size + 16, tla.Int32, 256) + 8
    record1 = _take_ub(ub_arena, size + 16, tla.Int32, 256) + 8
    lens0 = _take_ub(ub_arena, chunk_rows, tla.Int32, 256)
    lens1 = _take_ub(ub_arena, chunk_rows, tla.Int32, 256)
    positions = _take_ub(ub_arena, chunk_rows * (width + 64), tla.Int32, 256)
    indices0 = _take_ub(ub_arena, size, tla.Int32, 256)
    indices1 = _take_ub(ub_arena, size, tla.Int32, 256)
    weights0 = _take_ub(ub_arena, size, tla.Float32, 256)
    weights1 = _take_ub(ub_arena, size, tla.Float32, 256)
    output0 = _take_ub(ub_arena, chunk_rows, tla.Int32, 256)
    output1 = _take_ub(ub_arena, chunk_rows, tla.Int32, 256)
    released0 = tla.flag("cmp_fold_empty0", tla.pipes.MTE3, tla.pipes.SCALAR, id=0)
    released1 = tla.flag("cmp_fold_empty1", tla.pipes.MTE3, tla.pipes.SCALAR, id=1)
    input_ready = tla.flag("cmp_fold_record_ready", tla.pipes.MTE2, tla.pipes.SCALAR, id=0)
    source_ready = tla.flag("cmp_fold_source_ready", tla.pipes.MTE2, tla.pipes.VECTOR, id=0)
    lengths_ready = tla.flag("cmp_fold_lengths_ready", tla.pipes.SCALAR, tla.pipes.MTE3, id=0)
    rows_ready = tla.flag("cmp_fold_rows_ready", tla.pipes.VECTOR, tla.pipes.MTE3, id=0)
    with tla.vector():
        limit = cu_cmp[1] - cu_cmp[0]
        limit = limit if limit < width else width
        tla.set_flag(released0)
        tla.set_flag(released1)
        steps = (rows + chunk_rows - 1) // chunk_rows
        core, grid = _vector_work_grid(True)
        per_core = (steps + grid - 1) // grid
        begin = core * per_core
        finish = begin + per_core
        finish = steps if finish > steps else finish
        for chunk in tla.range(begin, finish):
            start = chunk * chunk_rows
            count = rows - start
            count = chunk_rows if count > chunk_rows else count
            if chunk % 2 == 0:
                _fold_indices_batch(
                    source,
                    topk_in,
                    ids,
                    log_counts,
                    topk_out,
                    record0,
                    lens0,
                    positions,
                    indices0,
                    weights0,
                    output0,
                    width,
                    start,
                    count,
                    limit,
                    released0,
                    input_ready,
                    source_ready,
                    lengths_ready,
                    rows_ready,
                )
            else:
                _fold_indices_batch(
                    source,
                    topk_in,
                    ids,
                    log_counts,
                    topk_out,
                    record1,
                    lens1,
                    positions,
                    indices1,
                    weights1,
                    output1,
                    width,
                    start,
                    count,
                    limit,
                    released1,
                    input_ready,
                    source_ready,
                    lengths_ready,
                    rows_ready,
                )
        tla.wait_flag(released0)
        tla.wait_flag(released1)


_CSA_PAIR_PLAN_SOURCE = (
    _FOLD_CMP_SOURCE
    + r"""
#include "kernel_operator.h"
using namespace AscendC::MicroAPI;
using AscendC::CMPMODE;
using AscendC::SpecialPurposeReg;

__simd_vf__ void ClearPairMap(__ubuf__ int32_t* map, int32_t span) {
    auto all = CreateMask<int32_t, MaskPattern::ALL>();
    RegTensor<int32_t> zero;
    Duplicate(zero, 0);
    for (uint16_t k = 0; k < span; k += 64) {
        StoreAlign(map + k, zero, all);
    }
}

__simd_vf__ void FindSortedRuns(__ubuf__ int32_t* out, __ubuf__ float* unordered,
                                __ubuf__ int32_t* source, uint32_t len) {
    auto all = CreateMask<int32_t, MaskPattern::ALL>();
    uint32_t first = 1;
    uint32_t zero_lanes = 0;
    auto head = UpdateMask<int32_t>(first);
    auto bad = UpdateMask<int32_t>(zero_lanes);
    auto* previous = source - 1;
    UnalignRegForLoad prior;
    UnalignRegForStore emitted;
    LoadUnAlignPre(prior, previous);
    uint32_t remaining = len;
    ClearSpr<SpecialPurposeReg::AR>();
    for (uint16_t k = 0; k < len; k += 64) {
        RegTensor<int32_t> ids, prev, positions, packed;
        auto live = UpdateMask<int32_t>(remaining);
        LoadAlign(ids, source + k);
        LoadUnAlign(prev, prior, previous, 64);
        MaskReg changed, backwards;
        Compare<int32_t, CMPMODE::NE>(changed, ids, prev, live);
        Compare<int32_t, CMPMODE::LT>(backwards, ids, prev, live);
        if (k == 0) {
            auto tail = all;
            MaskNot(tail, head, all);
            MaskOr(changed, changed, head, all);
            MaskAnd(backwards, backwards, tail, all);
        }
        MaskOr(bad, bad, backwards, all);
        Arange(positions, static_cast<int32_t>(k));
        GatherMask<int32_t, GatherMaskMode::STORE_REG>(packed, positions, changed);
        StoreUnAlign(out, packed, emitted);
    }
    StoreUnAlignPost(out, emitted);
    RegTensor<float> flags, any;
    Duplicate(flags, 1.0f, bad);
    ReduceMax(any, flags, all);
    StoreAlign(unordered, any, head);
    LocalMemBar<MemType::VEC_STORE, MemType::SCALAR_LOAD>();
}

template <bool First>
__simd_vf__ void EmitPartnerRuns(__ubuf__ int32_t* ids_out, __ubuf__ float* log_out,
                                 __ubuf__ int32_t* positions, __ubuf__ int32_t* source,
                                 __ubuf__ int32_t* map, __ubuf__ int32_t* shared,
                                 int32_t stamp, uint32_t groups) {
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    LocalMemBar<MemType::SCALAR_STORE, MemType::VEC_LOAD>();
    auto* next = positions + 1;
    UnalignRegForLoad next_reg;
    LoadUnAlignPre(next_reg, next);
    RegTensor<int32_t> current;
    Duplicate(current, stamp);
    UnalignRegForStore emitted;
    if constexpr (!First) ClearSpr<SpecialPurposeReg::AR>();
    uint32_t remaining = groups;
    for (uint16_t k = 0; k < groups; k += 64) {
        RegTensor<int32_t> starts, ends, n, ids, ordinal;
        RegTensor<float> weights, logs;
        auto live = UpdateMask<int32_t>(remaining);
        LoadAlign(starts, positions + k);
        LoadUnAlign(ends, next_reg, next, 64);
        Gather(ids, source, (RegTensor<uint32_t>&)starts, live);
        Sub(n, ends, starts, live);
        Cast<float, int32_t, fold_float_cast>(weights, n, live);
        Ln(logs, weights, live);
        StoreAlign(ids_out + k, ids, live);
        StoreAlign(log_out + k, logs, live);
        if constexpr (First) {
            Arange(ordinal, static_cast<int32_t>(stamp + k));
            Scatter(map, ordinal, (RegTensor<uint32_t>&)ids, live);
        } else {
            RegTensor<int32_t> found, chosen;
            MaskReg common;
            Gather(found, map, (RegTensor<uint32_t>&)ids, live);
            Compare<int32_t, CMPMODE::GE>(common, found, current, live);
            Arange(ordinal, static_cast<int32_t>(k));
            GatherMask<int32_t, GatherMaskMode::STORE_REG>(chosen, ordinal, common);
            StoreUnAlign(shared, chosen, emitted);
        }
    }
    if constexpr (!First) StoreUnAlignPost(shared, emitted);
}

template <bool First>
[aicore] __attribute__((always_inline)) bool FoldPartner(
    uint64_t raw, uint64_t positions, uint64_t out, uint64_t logs, uint64_t lengths,
    uint64_t map, uint64_t shared, int32_t stamp, int32_t len, int32_t width, int32_t keys,
    int32_t minimum_shared = 128) {
    auto* src = reinterpret_cast<__ubuf__ int32_t*>(raw);
    if (src[0] < 0 || src[len - 1] >= keys) {
        fold_one_cmp_row(raw, positions, out, logs, lengths, len);
        return false;
    }
    auto* starts = reinterpret_cast<__ubuf__ int32_t*>(positions);
    auto* unordered = reinterpret_cast<__ubuf__ float*>(starts + width + 8);
    FindSortedRuns(starts, unordered, src, len);
    const int32_t groups = AscendC::GetSpr<SpecialPurposeReg::AR>() / sizeof(int32_t);
    auto* count = reinterpret_cast<__ubuf__ int32_t*>(lengths);
    count[0] = groups == len ? -groups : groups;
    starts[groups] = len;
    auto* ids_out = reinterpret_cast<__ubuf__ int32_t*>(out);
    auto* log_out = reinterpret_cast<__ubuf__ float*>(logs);
    if (groups < 128 || unordered[0] != 0) {
        EmitRuns(ids_out, log_out, starts, src, groups);
        return false;
    }
    EmitPartnerRuns<First>(ids_out, log_out, starts, src,
                           reinterpret_cast<__ubuf__ int32_t*>(map),
                           reinterpret_cast<__ubuf__ int32_t*>(shared), stamp, groups);
    if constexpr (First) return true;
    return AscendC::GetSpr<SpecialPurposeReg::AR>() >= minimum_shared * sizeof(int32_t);
}

template <int SharedRows = 128>
__simd_vf__ void PutSharedRows(__ubuf__ int32_t* chosen, __ubuf__ int32_t* map,
                               __ubuf__ int32_t* b_ids, __ubuf__ float* a_weights,
                               __ubuf__ float* b_weights, __ubuf__ int32_t* a_out,
                               __ubuf__ int32_t* b_out, __ubuf__ float* a_log,
                               __ubuf__ float* b_log, int32_t stamp) {
    auto all = CreateMask<int32_t, MaskPattern::ALL>();
    uint32_t remaining = SharedRows;
    RegTensor<int32_t> used;
    Duplicate(used, -stamp);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    for (uint16_t k = 0; k < SharedRows; k += 64) {
        RegTensor<int32_t> keys, a_pos, b_pos;
        RegTensor<float> aw, bw;
        auto live = all;
        if constexpr (SharedRows % 64 != 0) {
            live = UpdateMask<int32_t>(remaining);
        }
        LoadAlign(b_pos, chosen + k);
        Gather(keys, b_ids, (RegTensor<uint32_t>&)b_pos, live);
        Gather(a_pos, map, (RegTensor<uint32_t>&)keys, live);
        Adds(a_pos, a_pos, -stamp, live);
        Gather(aw, a_weights, (RegTensor<uint32_t>&)a_pos, live);
        Gather(bw, b_weights, (RegTensor<uint32_t>&)b_pos, live);
        StoreAlign(a_out + k, keys, live);
        StoreAlign(b_out + k, keys, live);
        StoreAlign(a_log + k, aw, live);
        StoreAlign(b_log + k, bw, live);
        Scatter(map, used, (RegTensor<uint32_t>&)keys, live);
    }
}

template <int SharedRows = 128, bool CreateGap = false>
__simd_vf__ void PutUniqueRows(__ubuf__ int32_t* ids_out, __ubuf__ float* logs_out,
                               __ubuf__ int32_t* ids, __ubuf__ float* values,
                               __ubuf__ int32_t* map, __ubuf__ int32_t* positions,
                               int32_t len, int32_t stamp) {
    RegTensor<int32_t> used;
    Duplicate(used, -stamp);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    uint32_t remaining = len;
    UnalignRegForStore emitted;
    auto* dest = positions;
    ClearSpr<SpecialPurposeReg::AR>();
    for (uint16_t k = 0; k < len; k += 64) {
        RegTensor<int32_t> key, ordinal, index, packed;
        MaskReg keep;
        auto live = UpdateMask<int32_t>(remaining);
        LoadAlign(key, ids + k);
        Gather(ordinal, map, (RegTensor<uint32_t>&)key, live);
        Compare<int32_t, CMPMODE::NE>(keep, ordinal, used, live);
        Arange(index, static_cast<int32_t>(k));
        GatherMask<int32_t, GatherMaskMode::STORE_REG>(packed, index, keep);
        StoreUnAlign(dest, packed, emitted);
    }
    StoreUnAlignPost(dest, emitted);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    const uint32_t unique = len - SharedRows;
    remaining = unique;
    for (uint16_t k = 0; k < unique; k += 64) {
        RegTensor<uint32_t> from;
        RegTensor<int32_t> keys;
        RegTensor<float> logs;
        auto live = UpdateMask<int32_t>(remaining);
        LoadAlign(from, reinterpret_cast<__ubuf__ uint32_t*>(positions + k));
        Gather(keys, ids, from, live);
        Gather(logs, values, from, live);
        uint16_t offset = k;
        if constexpr (CreateGap) {
            if (k >= len - 128) offset += SharedRows;
        }
        StoreAlign(ids_out + offset, keys, live);
        StoreAlign(logs_out + offset, logs, live);
    }
}

[aicore] __attribute__((always_inline)) void PlanFoldedPair(
    uint64_t rows, uint64_t logs, uint64_t lens, uint64_t matching,
    uint64_t ids_temp, uint64_t weights_temp, int32_t width, uint64_t maps, int32_t stamp,
    int32_t gap, int32_t mark_gap, uint64_t position_storage) {
    auto* p = reinterpret_cast<__ubuf__ int32_t*>(lens);
    const int32_t a = p[0] < 0 ? -p[0] : p[0];
    const int32_t b = p[mark_gap] < 0 ? -p[mark_gap] : p[mark_gap];
    auto* ia = reinterpret_cast<__ubuf__ int32_t*>(rows);
    auto* ib = ia + width;
    auto* wa = reinterpret_cast<__ubuf__ float*>(logs);
    auto* wb = wa + width;
    auto* shared = reinterpret_cast<__ubuf__ int32_t*>(matching);
    auto* map = reinterpret_cast<__ubuf__ int32_t*>(maps);
    auto* out_a = reinterpret_cast<__ubuf__ int32_t*>(ids_temp);
    auto* out_b = out_a + gap;
    auto* log_a = reinterpret_cast<__ubuf__ float*>(weights_temp);
    auto* log_b = log_a + gap;
    const int32_t first_tail = (a - 128 + 127) / 128 * 128;
    PutSharedRows(shared, map, ib, wa, wb, out_a + first_tail, out_b, log_a + first_tail, log_b, stamp);
    auto* positions = reinterpret_cast<__ubuf__ int32_t*>(position_storage);
    if (a > 128) PutUniqueRows(out_a, log_a, ia, wa, map, positions, a, stamp);
    if (b > 128) PutUniqueRows(out_b + 128, log_b + 128, ib, wb, map, positions, b, stamp);
    p[0] += p[0] < 0 ? -(width + 1) : width + 1;
    p[mark_gap] += p[mark_gap] < 0 ? -(width + 1) : width + 1;
}

[aicore] __attribute__((always_inline)) void PlanPartialSharedPair(
    uint64_t rows, uint64_t logs, uint64_t lens, uint64_t matching,
    uint64_t ids_out, uint64_t weights_out, uint64_t maps, int32_t stamp,
    uint64_t scratch) {
    constexpr int32_t width = 512;
    constexpr int32_t shared = 112;
    auto* mark = reinterpret_cast<__ubuf__ int32_t*>(lens);
    auto* ids_a = reinterpret_cast<__ubuf__ int32_t*>(rows);
    auto* ids_b = ids_a + width;
    auto* log_a = reinterpret_cast<__ubuf__ float*>(logs);
    auto* log_b = log_a + width;
    auto* dst_a = reinterpret_cast<__ubuf__ int32_t*>(ids_out);
    auto* dst_b = dst_a + width;
    auto* dst_log_a = reinterpret_cast<__ubuf__ float*>(weights_out);
    auto* dst_log_b = dst_log_a + width;
    auto* map = reinterpret_cast<__ubuf__ int32_t*>(maps);
    auto* chosen = reinterpret_cast<__ubuf__ int32_t*>(matching);
    auto* positions = reinterpret_cast<__ubuf__ int32_t*>(scratch);
    constexpr int32_t last_tile = width - 128;
    PutSharedRows<shared>(chosen, map, ids_b, log_a, log_b, dst_a + last_tile, dst_b,
                          dst_log_a + last_tile, dst_log_b, stamp);
    PutUniqueRows<shared, true>(dst_a, dst_log_a, ids_a, log_a, map, positions, width, stamp);
    PutUniqueRows<shared>(dst_b + shared, dst_log_b + shared, ids_b, log_b, map, positions, width, stamp);
    mark[0] -= width + 1;
    mark[8] -= width + 1;
    mark[1] = shared;
    mark[9] = shared;
}

__simd_vf__ void CopyFoldedRow(__ubuf__ int32_t* out_ids, __ubuf__ float* out_weights,
                              __ubuf__ int32_t* ids, __ubuf__ float* weights, int32_t count) {
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    uint32_t remaining = count;
    for (uint16_t i = 0; i < count; i += 64) {
        RegTensor<int32_t> keys;
        RegTensor<float> logs;
        auto live = UpdateMask<int32_t>(remaining);
        LoadAlign(keys, ids + i);
        LoadAlign(logs, weights + i);
        StoreAlign(out_ids + i, keys, live);
        StoreAlign(out_weights + i, logs, live);
    }
}

extern "C" [aicore] __attribute__((always_inline)) void prepare_ring_index_batch(
    uint64_t raw, uint64_t lengths, uint64_t final_ids, uint64_t final_weights, uint64_t marks,
    uint64_t positions, uint64_t pair_ids, uint64_t pair_weights, uint64_t matches, uint64_t maps,
    int32_t width, int32_t count, int32_t span, int32_t keys, int32_t step, int32_t stamp_base,
    int32_t share_partial_rows) {
    auto* input_lens = reinterpret_cast<__ubuf__ int32_t*>(lengths);
    auto* output_lens = reinterpret_cast<__ubuf__ int32_t*>(marks);
    const int32_t limit = keys < width ? keys : width;
    if (step == 2 && stamp_base == 0) ClearPairMap(reinterpret_cast<__ubuf__ int32_t*>(maps), span);
    for (int32_t row = 0; row < count; row += step) {
        const int32_t in_a = input_lens[row];
        const int32_t len_a = in_a > limit ? limit : in_a > 0 ? in_a : 0;
        const int32_t start = row * width;
        auto* ca = output_lens + 8 * row;
        if (share_partial_rows) {
            ca[1] = 0;
        }
        const bool has_b = step == 2 && row + 1 < count;
        const int32_t in_b = has_b ? input_lens[row + 1] : 0;
        const int32_t len_b = in_b > limit ? limit : in_b > 0 ? in_b : 0;
        const int32_t stamp = (stamp_base + row / 2 + 1) * width;
        const uint64_t row_a = raw + start * 4;
        const uint64_t row_b = row_a + width * 4;
        bool mapped = false;
        if (len_a >= 128 && len_b >= 128) {
            mapped = FoldPartner<true>(row_a, positions, pair_ids, pair_weights, reinterpret_cast<uint64_t>(ca),
                                       maps, matches, stamp, len_a, width, keys);
        } else {
            fold_one_cmp_row(row_a, positions, pair_ids, pair_weights, reinterpret_cast<uint64_t>(ca), len_a);
        }
        if (has_b) {
            auto* cb = ca + 8;
            if (share_partial_rows) {
                cb[1] = 0;
            }
            const uint64_t ids_b = pair_ids + width * 4;
            const uint64_t log_b = pair_weights + width * 4;
            if (mapped) {
                const bool can_share_partial_rows = share_partial_rows && width == 512 && ca[0] == -512 && len_b == 512;
                const bool matched = FoldPartner<false>(row_b, positions, ids_b, log_b, reinterpret_cast<uint64_t>(cb),
                                                        maps, matches, stamp, len_b, width, keys, can_share_partial_rows ? 112 : 128);
                if (matched) {
                    if (!share_partial_rows || AscendC::GetSpr<SpecialPurposeReg::AR>() >= 128 * sizeof(int32_t)) {
                        PlanFoldedPair(pair_ids, pair_weights, reinterpret_cast<uint64_t>(ca), matches,
                                       final_ids + start * 4, final_weights + start * 4, width,
                                       maps, stamp, width, 8, positions);
                    } else if (can_share_partial_rows && cb[0] == -512) {
                        PlanPartialSharedPair(pair_ids, pair_weights, reinterpret_cast<uint64_t>(ca), matches,
                                           final_ids + start * 4, final_weights + start * 4, maps, stamp, positions);
                    }
                }
            } else {
                fold_one_cmp_row(row_b, positions, ids_b, log_b, reinterpret_cast<uint64_t>(cb), len_b);
            }
        }
        if (ca[0] <= width && ca[0] >= -width) {
            auto* ids = reinterpret_cast<__ubuf__ int32_t*>(final_ids) + start;
            auto* weights = reinterpret_cast<__ubuf__ float*>(final_weights) + start;
            auto* folded = reinterpret_cast<__ubuf__ int32_t*>(pair_ids);
            auto* logs = reinterpret_cast<__ubuf__ float*>(pair_weights);
            const int32_t len = ca[0] < 0 ? -ca[0] : ca[0];
            CopyFoldedRow(ids, weights, folded, logs, len);
            if (has_b) {
                const int32_t cb = ca[8];
                CopyFoldedRow(ids + width, weights + width, folded + width, logs + width, cb < 0 ? -cb : cb);
            }
        }
    }
}
"""
)


@tla.extern(source=_CSA_PAIR_PLAN_SOURCE, name="prepare_ring_index_batch")
def _prepare_ring_index_batch(
    raw: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    lengths: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    output: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    weights: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    marks: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    positions: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    pair_ids: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    pair_weights: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    matches: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    maps: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    width: tla.Int32,
    count: tla.Int32,
    span: tla.Int32,
    keys: tla.Int32,
    step: tla.Int32,
    stamp_base: tla.Int32,
    share_partial_rows: tla.Int32,
) -> None: ...


@tla.jit
def _prepare_ring_io(
    source,
    topk_in,
    ids,
    weights,
    topk_out,
    input_ids,
    input_lens,
    out_ids,
    out_weights,
    out_lens,
    positions,
    pair_ids,
    pair_weights,
    matches,
    maps,
    first,
    width,
    count,
    span,
    keys,
    released,
    input_s,
    input_v,
    output_s,
    output_v,
    prep_ready=None,
):
    _prefetch_ring_index_batch(
        source,
        topk_in,
        input_ids,
        input_lens,
        first,
        width,
        count,
        released,
        input_s,
        input_v,
        cold=prep_ready is not None,
    )
    if prep_ready is not None:
        tla.wait_flag(prep_ready)
    _consume_ring_index_batch(
        ids,
        weights,
        topk_out,
        input_ids,
        input_lens,
        out_ids,
        out_weights,
        out_lens,
        positions,
        pair_ids,
        pair_weights,
        matches,
        maps,
        first,
        width,
        count,
        span,
        keys,
        1,
        0,
        released,
        input_s,
        input_v,
        output_s,
        output_v,
    )


@tla.jit
def _prefetch_ring_index_batch(
    source,
    topk_in,
    input_ids,
    input_lens,
    first,
    width,
    count,
    released,
    input_s,
    input_v,
    cold: tla.Constexpr[bool] = False,
):
    index_layout = _vector_layout(count * width, 1)
    length_layout = _vector_layout(count, 1)
    if not cold:
        tla.wait_flag(released)
    tla.copy(
        tla.make_tensor(input_ids, index_layout),
        tla.make_tensor(source.ptr + first * width, index_layout),
    )
    tla.copy(
        tla.make_tensor(input_lens, length_layout),
        tla.make_tensor(topk_in.ptr + first, length_layout),
    )
    tla.set_flag(input_s)
    tla.set_flag(input_v)


@tla.jit
def _consume_ring_index_batch(
    ids,
    weights,
    topk_out,
    input_ids,
    input_lens,
    out_ids,
    out_weights,
    out_lens,
    positions,
    pair_ids,
    pair_weights,
    matches,
    maps,
    first,
    width,
    count,
    span,
    keys,
    step,
    stamp_base,
    released,
    input_s,
    input_v,
    output_s,
    output_v,
    share_partial_rows: tla.Constexpr[bool] = False,
):
    index_layout = _vector_layout(count * width, 1)
    mark_layout = _vector_layout(count * 8, 1)
    tla.wait_flag(input_s)
    tla.wait_flag(input_v)
    _prepare_ring_index_batch(
        input_ids,
        input_lens,
        out_ids,
        out_weights,
        out_lens,
        positions,
        pair_ids,
        pair_weights,
        matches,
        maps,
        width,
        count,
        span,
        keys,
        step,
        stamp_base,
        int(share_partial_rows),
    )
    tla.set_flag(output_s)
    tla.set_flag(output_v)
    tla.wait_flag(output_s)
    tla.wait_flag(output_v)
    tla.copy(
        tla.make_tensor(ids.ptr + first * width, index_layout),
        tla.make_tensor(out_ids, index_layout),
    )
    tla.copy(
        tla.make_tensor(weights.ptr + first * width, index_layout),
        tla.make_tensor(out_weights, index_layout),
    )
    tla.copy(
        tla.make_tensor(topk_out.ptr + first * 8, mark_layout),
        tla.make_tensor(out_lens, mark_layout),
    )
    tla.set_flag(released)


@tla.jit
def _fold_and_pair_ring_indices(
    source: tla.Tensor,
    topk: tla.Tensor,
    cu_cmp: tla.Tensor,
    ids: tla.Tensor,
    weights: tla.Tensor,
    counts: tla.Tensor,
    rows: tla.Constexpr[int],
    width: tla.Constexpr[int],
    span: tla.Constexpr[int],
    batch_pairs: tla.Constexpr[int],
    prefix_rows: tla.Constexpr[int],
    storage,
    prep_ready=None,
    prime_second_batch: tla.Constexpr[bool] = False,
    standalone_at_tail: tla.Constexpr[bool] = False,
    mixed_launch: tla.Constexpr[bool] = False,
    ub_arena=None,
    local_pairs: tla.Constexpr[bool] = False,
    center_pairs: tla.Constexpr[bool] = False,
    local_prefix: tla.Constexpr[bool] = False,
    local_tail: tla.Constexpr[bool] = False,
    leading_singles: tla.Constexpr[bool] = False,
    striped_prefix: tla.Constexpr[bool] = False,
    share_partial_rows: tla.Constexpr[bool] = False,
):
    size = 2 * batch_pairs * width
    start_raw = 2 * size if prep_ready is not None else 0
    raw0 = storage + start_raw + 8
    raw1 = storage + start_raw + size + 24
    lens0 = _take_ub(ub_arena, 2 * batch_pairs, tla.Int32, 256)
    lens1 = _take_ub(ub_arena, 2 * batch_pairs, tla.Int32, 256)
    start_out = 0 if prep_ready is not None else 2 * size + 64
    index0 = storage + start_out
    index1 = storage + start_out + size
    weights0 = _take_ub(ub_arena, size, tla.Float32, 256)
    weights1 = _take_ub(ub_arena, size, tla.Float32, 256)
    out0 = _take_ub(ub_arena, 16 * batch_pairs, tla.Int32, 256)
    out1 = _take_ub(ub_arena, 16 * batch_pairs, tla.Int32, 256)
    positions = _take_ub(ub_arena, width + 64, tla.Int32, 256)
    pair_ids = _take_ub(ub_arena, 2 * width + 16, tla.Int32, 256) + 8
    pair_weights = _take_ub(ub_arena, 2 * width, tla.Float32, 256)
    matches = _take_ub(ub_arena, width, tla.Int32, 256)
    maps = _take_ub(ub_arena, span, tla.Int32, 256)
    event0 = 0 if prep_ready is None else 4
    event1 = event0 + 1
    released0 = tla.flag("fold_pair_buffer0", tla.pipes.MTE3, tla.pipes.SCALAR, id=event0)
    released1 = tla.flag("fold_pair_buffer1", tla.pipes.MTE3, tla.pipes.SCALAR, id=event1)
    input_s = tla.flag("fold_pair_source", tla.pipes.MTE2, tla.pipes.SCALAR, id=event0)
    input_v = tla.flag("fold_pair_vector_source", tla.pipes.MTE2, tla.pipes.VECTOR, id=event0)
    input_s1 = tla.flag("fold_pair_source1", tla.pipes.MTE2, tla.pipes.SCALAR, id=event1)
    input_v1 = tla.flag("fold_pair_vector_source1", tla.pipes.MTE2, tla.pipes.VECTOR, id=event1)
    output_s = tla.flag("fold_pair_marks", tla.pipes.SCALAR, tla.pipes.MTE3, id=event0)
    output_v = tla.flag("fold_pair_results", tla.pipes.VECTOR, tla.pipes.MTE3, id=event0)
    with tla.vector():
        keys = cu_cmp[1] - cu_cmp[0]
        if prep_ready is None:
            tla.set_flag(released0)
        tla.set_flag(released1)
        batch_rows = 2 * batch_pairs
        core, grid = _vector_work_grid(mixed_launch)
        prefix_blocks = (prefix_rows + batch_rows - 1) // batch_rows
        used0 = tla.as_numeric(0)
        owns_prefix = False
        if tla.const_expr(local_prefix or local_tail):
            prefix_blocks = tla.as_numeric(0)
            prefix_core = tla.arch.block_idx()
            owns_prefix = tla.arch.sub_block_idx() == 0
            singleton = prefix_core
            if tla.const_expr(local_tail):
                prefix_grid = tla.arch.block_num()
                if standalone_at_tail:
                    singleton = rows - prefix_grid + prefix_core
                    owns_prefix = owns_prefix and prefix_core >= prefix_grid - prefix_rows
                elif leading_singles:
                    owns_prefix = owns_prefix and prefix_core < prefix_rows
                else:
                    singleton = (prefix_core * prefix_rows + prefix_grid // 2) // prefix_grid
                    next_singleton = ((prefix_core + 1) * prefix_rows + prefix_grid // 2) // prefix_grid
                    owns_prefix = owns_prefix and next_singleton > singleton
            if owns_prefix:
                used0 = tla.as_numeric(1)
                _prepare_ring_io(
                    source,
                    topk,
                    ids,
                    weights,
                    counts,
                    raw0,
                    lens0,
                    index0,
                    weights0,
                    out0,
                    positions,
                    pair_ids,
                    pair_weights,
                    matches,
                    maps,
                    singleton,
                    width,
                    tla.as_numeric(1),
                    span,
                    keys,
                    released0,
                    input_s,
                    input_v,
                    output_s,
                    output_v,
                    prep_ready,
                )
        if core < prefix_blocks:
            used0 = tla.as_numeric(1)
            single_first = core * batch_rows
            count = prefix_rows - single_first
            count = count if count < batch_rows else batch_rows
            first = rows - prefix_rows + single_first if standalone_at_tail else single_first
            _prepare_ring_io(
                source,
                topk,
                ids,
                weights,
                counts,
                raw0,
                lens0,
                index0,
                weights0,
                out0,
                positions,
                pair_ids,
                pair_weights,
                matches,
                maps,
                first,
                width,
                count,
                span,
                keys,
                released0,
                input_s,
                input_v,
                output_s,
                output_v,
                prep_ready,
            )
        else:
            paired_core = core - prefix_blocks
            paired_grid = grid - prefix_blocks
            num_pairs = (rows - prefix_rows + 1) // 2
            if tla.const_expr(local_pairs):
                cube = tla.arch.block_idx()
                cubes = tla.arch.block_num()
                sub = tla.arch.sub_block_idx()
                if tla.const_expr(striped_prefix):
                    # The first AIV folds the full stripe and its leading singleton.
                    # The second AIV folds the remaining pair range.
                    pairs_per_core = 32
                    first_pair = cube * pairs_per_core
                    pairs = tla.as_numeric(pairs_per_core)
                    if sub == 1:
                        full = cubes * pairs_per_core
                        tail = num_pairs - full
                        begin = cube * tail // cubes
                        first_pair = full + begin
                        pairs = (cube + 1) * tail // cubes - begin
                else:
                    bias = cubes // 2 if center_pairs else 0
                    begin = (cube * num_pairs + bias) // cubes
                    limit = ((cube + 1) * num_pairs + bias) // cubes
                    n = limit - begin
                    half = sub * n // 2
                    first_pair = begin + half
                    pairs = (sub + 1) * n // 2 - half
            else:
                base_pairs = num_pairs // paired_grid
                remainder = num_pairs % paired_grid
                first_pair = paired_core * base_pairs + (paired_core if paired_core < remainder else remainder)
                pairs = base_pairs + (1 if paired_core < remainder else 0)
            pair_offset = 0 if standalone_at_tail else prefix_rows
            pair_end = rows - prefix_rows if standalone_at_tail else rows
            first_row = pair_offset + 2 * first_pair
            end = first_row + 2 * pairs
            end = end if end < pair_end else pair_end
            groups = (pairs + batch_pairs - 1) // batch_pairs
            if groups > 0:
                used0 = tla.as_numeric(1)
                primed_count = end - first_row
                primed_count = primed_count if primed_count < batch_rows else batch_rows
                if tla.const_expr((local_prefix or local_tail) and prep_ready is not None):
                    if owns_prefix:
                        tla.wait_flag(released0)
                _prefetch_ring_index_batch(
                    source,
                    topk,
                    raw0,
                    lens0,
                    first_row,
                    width,
                    primed_count,
                    released0,
                    input_s,
                    input_v,
                    cold=prep_ready is not None,
                )
            if prep_ready is not None:
                if prime_second_batch and groups > 1:
                    second_row = first_row + batch_rows
                    second_count = end - second_row
                    second_count = second_count if second_count < batch_rows else batch_rows
                    _prefetch_ring_index_batch(
                        source,
                        topk,
                        raw1,
                        lens1,
                        second_row,
                        width,
                        second_count,
                        released1,
                        input_s1,
                        input_v1,
                    )
                if not (local_prefix or local_tail) or not owns_prefix:
                    tla.wait_flag(prep_ready)
            for p in tla.range(groups):
                first = first_row + p * batch_rows
                left = end - first
                count = left if left < batch_rows else batch_rows
                next_first = first + batch_rows
                next_left = end - next_first
                next_count = next_left if next_left < batch_rows else batch_rows
                stamp_base = p % 64 * batch_pairs
                if p % 2 == 0:
                    prime_next = (
                        p > 0 and p + 1 < groups if prime_second_batch and prep_ready is not None else p + 1 < groups
                    )
                    if prime_next:
                        _prefetch_ring_index_batch(
                            source,
                            topk,
                            raw1,
                            lens1,
                            next_first,
                            width,
                            next_count,
                            released1,
                            input_s1,
                            input_v1,
                        )
                    _consume_ring_index_batch(
                        ids,
                        weights,
                        counts,
                        raw0,
                        lens0,
                        index0,
                        weights0,
                        out0,
                        positions,
                        pair_ids,
                        pair_weights,
                        matches,
                        maps,
                        first,
                        width,
                        count,
                        span,
                        keys,
                        2,
                        stamp_base,
                        released0,
                        input_s,
                        input_v,
                        output_s,
                        output_v,
                        share_partial_rows,
                    )
                else:
                    if p + 1 < groups:
                        _prefetch_ring_index_batch(
                            source,
                            topk,
                            raw0,
                            lens0,
                            next_first,
                            width,
                            next_count,
                            released0,
                            input_s,
                            input_v,
                        )
                    _consume_ring_index_batch(
                        ids,
                        weights,
                        counts,
                        raw1,
                        lens1,
                        index1,
                        weights1,
                        out1,
                        positions,
                        pair_ids,
                        pair_weights,
                        matches,
                        maps,
                        first,
                        width,
                        count,
                        span,
                        keys,
                        2,
                        stamp_base,
                        released1,
                        input_s1,
                        input_v1,
                        output_s,
                        output_v,
                        share_partial_rows,
                    )
        if prep_ready is None:
            tla.wait_flag(released0)
        elif used0 == 1:
            tla.wait_flag(released0)
        tla.wait_flag(released1)


@tla.jit
def _dequant_and_paired_fold(
    gm_nope_a: tla.Tensor,
    gm_rope_a: tla.Tensor,
    gm_scale_a: tla.Tensor,
    gm_pages_a: tla.Tensor,
    gm_out_a: tla.Tensor,
    gm_nope_b: tla.Tensor,
    gm_rope_b: tla.Tensor,
    gm_scale_b: tla.Tensor,
    gm_pages_b: tla.Tensor,
    gm_out_b: tla.Tensor,
    source: tla.Tensor,
    topk: tla.Tensor,
    cu_cmp: tla.Tensor,
    ids: tla.Tensor,
    weights: tla.Tensor,
    counts: tla.Tensor,
    rows: tla.Constexpr[int],
    width: tla.Constexpr[int],
    span: tla.Constexpr[int],
    batch_pairs: tla.Constexpr[int],
    prefix_rows: tla.Constexpr[int],
    cfg: tla.Constexpr[DequantPagesPairCfg],
    prefetch_indices: tla.Constexpr[bool] = False,
    prime_second_batch: tla.Constexpr[bool] = False,
    standalone_at_tail: tla.Constexpr[bool] = False,
    mixed_launch: tla.Constexpr[bool] = False,
    ub_arena=None,
    local_pairs: tla.Constexpr[bool] = False,
    center_pairs: tla.Constexpr[bool] = False,
    local_prefix: tla.Constexpr[bool] = False,
    local_tail: tla.Constexpr[bool] = False,
    leading_singles: tla.Constexpr[bool] = False,
    striped_prefix: tla.Constexpr[bool] = False,
    share_partial_rows: tla.Constexpr[bool] = False,
):
    packed_rows = max(cfg.rows_per_block_a, cfg.rows_per_block_b)
    bytes_per_row = REC_BYTES + 2 * ROPE_DIM + 4 * SCALE_STRIDE + 2 * HEAD_DIM
    storage = _take_ub(
        ub_arena,
        max(8 * batch_pairs * width + 64, (packed_rows * bytes_per_row + 3) // 4),
        tla.Int32,
        256,
    )
    overlap = prefetch_indices and packed_rows * bytes_per_row <= 16 * batch_pairs * width
    prep_ready = tla.flag("dequant_for_fold", tla.pipes.MTE3, tla.pipes.SCALAR, id=7) if overlap else None
    _dequant_page_pair(
        gm_nope_a,
        gm_rope_a,
        gm_scale_a,
        gm_pages_a,
        gm_out_a,
        gm_nope_b,
        gm_rope_b,
        gm_scale_b,
        gm_pages_b,
        gm_out_b,
        cfg,
        storage,
        prep_ready,
        mixed_launch=mixed_launch,
    )
    if tla.const_expr(local_pairs):
        with tla.vector():
            _csa_publish_dequant()
    _fold_and_pair_ring_indices(
        source,
        topk,
        cu_cmp,
        ids,
        weights,
        counts,
        rows,
        width,
        span,
        batch_pairs,
        prefix_rows,
        storage,
        prep_ready,
        prime_second_batch,
        standalone_at_tail,
        mixed_launch,
        ub_arena,
        local_pairs=local_pairs,
        center_pairs=center_pairs,
        local_prefix=local_prefix,
        local_tail=local_tail,
        leading_singles=leading_singles,
        striped_prefix=striped_prefix,
        share_partial_rows=share_partial_rows,
    )


@tla.jit
def _prepare_csa_phase(
    preparation,
    ori_kv,
    cmp_kv,
    cu_cmp,
    idx,
    weights,
    topk,
    storage,
    overlap_cube: tla.Constexpr[bool],
    local_pairs: tla.Constexpr[bool],
    center_pairs: tla.Constexpr[bool],
    local_prefix: tla.Constexpr[bool],
    local_tail: tla.Constexpr[bool],
    leading_singles: tla.Constexpr[bool],
    striped_prefix: tla.Constexpr[bool],
    share_partial_rows: tla.Constexpr[bool] = False,
):
    fold = preparation.fold
    pages = preparation.paged_pair
    if tla.const_expr(fold is not None and fold.config.paired and pages is not None):
        a = pages.original
        b = pages.compressed
        cfg = fold.config
        _dequant_and_paired_fold(
            a.data,
            a.rope,
            a.scales,
            a.pages,
            ori_kv,
            b.data,
            b.rope,
            b.scales,
            b.pages,
            cmp_kv,
            fold.indices,
            fold.lengths,
            cu_cmp,
            idx,
            weights,
            topk,
            cfg.rows,
            cfg.width,
            cfg.span,
            cfg.batch_pairs,
            cfg.prefix_rows,
            pages.config,
            cfg.prefetch_indices,
            cfg.prime_second_batch,
            cfg.standalone_at_tail,
            mixed_launch=True,
            ub_arena=_phase_view(storage),
            local_pairs=local_pairs,
            center_pairs=center_pairs,
            local_prefix=local_prefix,
            local_tail=local_tail,
            leading_singles=leading_singles,
            striped_prefix=striped_prefix,
            share_partial_rows=share_partial_rows,
        )
    else:
        _prepare_records_phase(preparation, ori_kv, cmp_kv, storage)
        if tla.const_expr(fold is not None):
            cfg = fold.config
            arena = _phase_view(storage)
            if cfg.paired:
                work = arena.take(8 * cfg.batch_pairs * cfg.width + 64, tla.Int32, 256)
                _fold_and_pair_ring_indices(
                    fold.indices,
                    fold.lengths,
                    cu_cmp,
                    idx,
                    weights,
                    topk,
                    cfg.rows,
                    cfg.width,
                    cfg.span,
                    cfg.batch_pairs,
                    cfg.prefix_rows,
                    work,
                    standalone_at_tail=cfg.standalone_at_tail,
                    mixed_launch=True,
                    ub_arena=arena,
                )
            else:
                _fold_cmp_indices(
                    fold.indices,
                    fold.lengths,
                    cu_cmp,
                    idx,
                    weights,
                    topk,
                    cfg.rows,
                    cfg.width,
                    cfg.batch_pairs,
                    arena,
                )
    if not overlap_cube:
        _wait_for_csa_preprocessing(local_pairs)


_FOLD_GATHER_SOURCE = r"""
#include "kernel_operator.h"

[aicore] __attribute__((always_inline)) uint64_t fold_kv_offset(
    __ubuf__ int32_t* table, int32_t logical, uint32_t shift, uint32_t mask) {
    uint32_t pos = logical >= 0 ? (uint32_t)logical : 0;
    int32_t page = table[pos >> shift];
    uint64_t physical = page >= 0 ? (uint64_t)page : 0ULL;
    return ((physical << shift) + (pos & mask)) * 1024;
}

extern "C" {
[aicore] __attribute__((always_inline)) void fold_gather_rows(
    uint64_t dst, uint64_t pool, uint64_t index, uint64_t table, int32_t first,
    int32_t valid, int32_t rows, uint32_t page_shift) {
    auto* out = reinterpret_cast<__ubuf__ uint8_t *>(dst);
    auto* in = reinterpret_cast<__gm__ uint8_t *>(pool);
    auto* ids = reinterpret_cast<__ubuf__ int32_t *>(index);
    auto* bt = reinterpret_cast<__ubuf__ int32_t *>(table);
    constexpr uint32_t row_bytes = 1024;
    const uint32_t mask = (1U << page_shift) - 1;
    set_loop_size_outtoub(1ULL << 21 | 1ULL);
    int32_t available = valid - first;
    available = available < rows ? available : rows;
    const int32_t paired = available > 0 ? available & ~1 : 0;
    auto* pairs = reinterpret_cast<__ubuf__ uint64_t*>(ids + first);
    #pragma unroll 4
    for (int32_t i = 0; i < paired; i += 2) {
        const uint64_t keys = pairs[i / 2];
        const uint64_t a = fold_kv_offset(bt, static_cast<int32_t>(keys), page_shift, mask);
        const uint64_t b = fold_kv_offset(bt, static_cast<int32_t>(keys >> 32), page_shift, mask);
        auto* dest = out + i * row_bytes;
        if (b > a && b - a < (1ULL << 30)) {
            copy_gm_to_ubuf_align_v2(dest, in + a, 0, 2, row_bytes, 0, 0,
                                      false, 0, b - a, row_bytes);
        } else {
            copy_gm_to_ubuf_align_v2(dest, in + a, 0, 1, row_bytes, 0, 0,
                                      false, 0, row_bytes, row_bytes);
            copy_gm_to_ubuf_align_v2(dest + row_bytes, in + b, 0, 1, row_bytes, 0, 0,
                                      false, 0, row_bytes, row_bytes);
        }
    }
    if (paired < rows) {
        const int32_t tail = first + paired;
        const int32_t last_index = tail < valid ? tail : valid - 1;
        const uint64_t last = fold_kv_offset(bt, ids[last_index], page_shift, mask);
        for (int32_t i = paired; i < rows; ++i) {
            copy_gm_to_ubuf_align_v2(out + i * row_bytes, in + last, 0, 1, row_bytes, 0, 0,
                                      false, 0, row_bytes, row_bytes);
        }
    }
}
}
"""


@tla.extern(source=_FOLD_GATHER_SOURCE, name="fold_gather_rows")
def _fold_gather_rows(
    dst: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    pool: tla.Pointer[tla.UInt8, tla.AddressSpace.gm],
    ids: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    table: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    start: tla.Int32,
    valid: tla.Int32,
    rows: tla.Int32,
    page_shift: tla.Int32,
) -> None: ...


@tla.jit
def gather_folded_to_workspace(
    sync,
    bufs,
    ws,
    kv,
    ids,
    offset,
    valid,
    stored,
    slot,
    ws_base,
    shift,
    alignment: tla.Constexpr[int] = 8,
    first_ready=None,
):
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        half = ((stored + 1) // 2 + (alignment - 1)) // alignment * alignment
        start = sub * half
        count = half if sub == 0 else stored - half
        local_start = start
        local_valid = valid
        if count > 0:
            if valid > 0:
                ids_offset = offset + start
                if start < valid:
                    local_valid = valid - start
                    if local_valid > count:
                        local_valid = count
                    ids_offset = offset + start
                else:
                    local_valid = tla.as_numeric(1)
                    ids_offset = offset + valid - 1
                local_start = tla.as_numeric(0)
                ids_layout = _vector_layout(local_valid, 1)
                tla.copy(
                    tla.make_tensor(bufs.ub_phy_idx, ids_layout),
                    tla.make_tensor(ids.ptr + ids_offset, ids_layout),
                )
            else:
                ids_layout = _vector_layout(KV_BLOCK, 1)
                tla.copy(
                    tla.make_tensor(bufs.ub_phy_idx, ids_layout),
                    tla.make_tensor(ids.ptr + offset, ids_layout),
                )
            _signal_pipe(sync.idx_m2s0)
        chunk_rows = 2 * KV_UNIT
        output_lock = sync.m_o16
        first_rows = count if count < chunk_rows else chunk_rows
        if first_rows > 0:
            tla.wait_flag(sync.kv_mte3_mte2_0)
            _fold_gather_rows(
                tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8),
                tla.recast_ptr(kv.ptr, dtype=tla.UInt8),
                bufs.ub_phy_idx,
                bufs.ub_phy_bt,
                local_start,
                local_valid,
                first_rows,
                shift,
            )
            _signal_pipe(sync.kv_mte2_mte3_0)
            first_view = _vector_layout(first_rows * HEAD_DIM, 1)
            first_dst = tla.make_tensor(ws.ptr + ws_base + slot * KV_STAGE_STRIDE + start * HEAD_DIM, first_view)
            tla.copy(first_dst, tla.make_tensor(bufs.ub_kv0, first_view))
            tla.set_flag(sync.kv_mte3_mte2_0)
        if tla.const_expr(first_ready is not None):
            if valid > 64:
                _set_both_aiv(first_ready, tla.pipes.MTE3)
        last_rows = count - first_rows
        if last_rows > 0:
            start_last = start + chunk_rows
            output_lock.lock(pipe=tla.pipes.MTE2)
            _fold_gather_rows(
                tla.recast_ptr(bufs.ub_kv1, dtype=tla.UInt8),
                tla.recast_ptr(kv.ptr, dtype=tla.UInt8),
                bufs.ub_phy_idx,
                bufs.ub_phy_bt,
                local_start + chunk_rows,
                local_valid,
                last_rows,
                shift,
            )
            output_lock.unlock(pipe=tla.pipes.MTE2)
            output_lock.lock(pipe=tla.pipes.MTE3)
            last_view = _vector_layout(last_rows * HEAD_DIM, 1)
            last_dst = tla.make_tensor(
                ws.ptr + ws_base + slot * KV_STAGE_STRIDE + start_last * HEAD_DIM,
                last_view,
            )
            tla.copy(last_dst, tla.make_tensor(bufs.ub_kv1, last_view))
            output_lock.unlock(pipe=tla.pipes.MTE3)
        _set_both_aiv(sync.kv_stage_ready, tla.pipes.MTE3)


_CSA_VEC1_SOURCE = r"""
#include "kernel_operator.h"
using namespace AscendC::MicroAPI;

static constexpr CastTrait csa_probs = {RegLayout::ZERO, SatMode::SAT,
                                MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

enum class CsaWidth { Narrow, Tail, Full };

template <bool Weighted, CsaWidth Width>
__simd_vf__ void CsaSoftmaxRows(
    __ubuf__ float* scores, __ubuf__ bfloat16_t* prob,
    __ubuf__ float* max_read, __ubuf__ float* sum_read,
    __ubuf__ float* max_write, __ubuf__ float* sum_write,
    __ubuf__ float* decay_write, __ubuf__ float* weights,
    int32_t count, float scale) {
    auto full = CreateMask<float, MaskPattern::ALL>();
    auto bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
    uint32_t left = 1;
    auto one = UpdateMask<float>(left);
    uint32_t n0 = count < 64 ? count : 64;
    uint32_t n1 = count > 64 ? count - 64 : 0;
    auto mask0 = UpdateMask<float>(n0);
    auto mask1 = UpdateMask<float>(n1);
    RegTensor<float> neg_inf, scale_reg, w0, w1;
    Duplicate(neg_inf, -3.4028234663852886e38f);
    Duplicate(scale_reg, scale);
    if constexpr (Weighted) {
        LoadAlign(w0, weights);
        if constexpr (Width != CsaWidth::Narrow) {
            LoadAlign(w1, weights + 64);
        }
    }
    UnalignRegForStore max_out, sum_out, decay_out;
    for (uint16_t row = 0; row < 32; ++row) {
        RegTensor<float> prev_max, prev_sum, s0, s1, l0, l1;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(prev_max, max_read + row);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(prev_sum, sum_read + row);
        LoadAlign(s0, scores + row * 128);
        if constexpr (Weighted) {
            l0 = w0;
            MulAddDst(l0, s0, scale_reg, full);
        } else {
            Muls(l0, s0, scale, full);
        }
        if constexpr (Width == CsaWidth::Narrow) {
            Select(l0, l0, neg_inf, mask0);
        } else {
            LoadAlign(s1, scores + row * 128 + 64);
            if constexpr (Weighted) {
                l1 = w1;
                MulAddDst(l1, s1, scale_reg, full);
            } else {
                Muls(l1, s1, scale, full);
            }
            if constexpr (Width == CsaWidth::Tail) {
                Select(l1, l1, neg_inf, mask1);
            }
        }
        RegTensor<float> peak, decay, a, b, denom;
        if constexpr (Width == CsaWidth::Narrow) {
            ReduceMax(peak, l0, full);
        } else {
            Max(peak, l0, l1, full);
            ReduceMax(peak, peak, full);
        }
        Duplicate(peak, peak, full);
        Max(peak, peak, prev_max, full);
        ExpSub(decay, prev_max, peak, one);
        ExpSub(a, l0, peak, mask0);
        RegTensor<bfloat16_t> pa, pb, packed, unused;
        Cast<bfloat16_t, float, csa_probs>(pa, a, full);
        if constexpr (Width == CsaWidth::Narrow) {
            Duplicate(pb, 0);
            ReduceSum(denom, a, full);
        } else {
            ExpSub(b, l1, peak, mask1);
            Cast<bfloat16_t, float, csa_probs>(pb, b, full);
            Add(a, a, b, full);
            ReduceSum(denom, a, full);
        }
        MulAddDst(denom, prev_sum, decay, one);
        DeInterleave(packed, unused, pa, pb);
        auto* dst_row = prob + row * 16;
        StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
            dst_row, packed, 32, 1, bf16);
        StoreUnAlign(max_write, peak, max_out, 1);
        StoreUnAlign(sum_write, denom, sum_out, 1);
        StoreUnAlign(decay_write, decay, decay_out, 1);
    }
    StoreUnAlignPost(max_write, max_out, 0);
    StoreUnAlignPost(sum_write, sum_out, 0);
    StoreUnAlignPost(decay_write, decay_out, 0);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
}

template <bool Weighted>
[aicore] __attribute__((always_inline)) void CsaSelectSoftmax(
    __ubuf__ float* s, __ubuf__ bfloat16_t* p, __ubuf__ float* mr, __ubuf__ float* sr,
    __ubuf__ float* mw, __ubuf__ float* sw, __ubuf__ float* dm, __ubuf__ float* w,
    int32_t count, float scale) {
    if (count == 128) {
        CsaSoftmaxRows<Weighted, CsaWidth::Full>(s, p, mr, sr, mw, sw, dm, w, count, scale);
    } else if (count <= 64) {
        CsaSoftmaxRows<Weighted, CsaWidth::Narrow>(s, p, mr, sr, mw, sw, dm, w, count, scale);
    } else {
        CsaSoftmaxRows<Weighted, CsaWidth::Tail>(s, p, mr, sr, mw, sw, dm, w, count, scale);
    }
}

extern "C" [aicore] __attribute__((always_inline)) void csa_vec1(
    uint64_t scores, uint64_t probs, uint64_t max_read, uint64_t sum_read,
    uint64_t max_write, uint64_t sum_write, uint64_t decay, uint64_t weights,
    int32_t count, float scale, int32_t weighted) {
    auto* s = reinterpret_cast<__ubuf__ float*>(scores);
    auto* p = reinterpret_cast<__ubuf__ bfloat16_t*>(probs);
    auto* mr = reinterpret_cast<__ubuf__ float*>(max_read);
    auto* sr = reinterpret_cast<__ubuf__ float*>(sum_read);
    auto* mw = reinterpret_cast<__ubuf__ float*>(max_write);
    auto* sw = reinterpret_cast<__ubuf__ float*>(sum_write);
    auto* dm = reinterpret_cast<__ubuf__ float*>(decay);
    auto* w = reinterpret_cast<__ubuf__ float*>(weights);
    if (weighted != 0) {
        CsaSelectSoftmax<true>(s, p, mr, sr, mw, sw, dm, w, count, scale);
    } else {
        CsaSelectSoftmax<false>(s, p, mr, sr, mw, sw, dm, w, count, scale);
    }
}
"""
_CSA_FIXED_VEC1_SOURCE = r"""
#include "kernel_operator.h"
using namespace AscendC::MicroAPI;

constexpr CastTrait csa_fixed_probs = {RegLayout::ZERO, SatMode::SAT,
                                MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

// The bound check uses the unsigned magnitude bits of IEEE FP32. NaNs and
// infinities exceed the limit, so this also selects the stable replay for them.
// For |score| <= 32, subtracting 64*ln(2) keeps every live BF16 weight normal
// and keeps the sum of weights below 1 even at the maximum tile count.
constexpr float csa_fixed_anchor = 44.36141956f;

__simd_callee__ inline void TrackMagnitude(RegTensor<int32_t>& upper,
    RegTensor<float>& value, MaskReg& valid, MaskReg& full) {
    RegTensor<int32_t> bits, signless, zero;
    Duplicate(signless, 0x7fffffff);
    Duplicate(zero, 0);
    And(bits, reinterpret_cast<RegTensor<int32_t>&>(value), signless, full);
    Select(bits, bits, zero, valid);
    Max(upper, upper, bits, full);
}

__simd_callee__ inline void CommitMagnitude(__ubuf__ int32_t* flag, RegTensor<int32_t>& upper) {
    auto full = CreateMask<int32_t, MaskPattern::ALL>();
    uint32_t lanes = 1;
    auto one = UpdateMask<int32_t>(lanes);
    RegTensor<int32_t> limit, zero, bad, prev;
    Duplicate(limit, 0x42000000); // 32.0 in FP32
    Duplicate(zero, 0);
    Duplicate(bad, 1);
    ReduceMax(upper, upper, full);
    MaskReg outside;
    Compare<int32_t, AscendC::CMPMODE::GT>(outside, upper, limit, one);
    Select(bad, bad, zero, outside);
    LoadAlign(prev, flag);
    Max(prev, prev, bad, one);
    StoreAlign(flag, prev, one);
}

__simd_vf__ void CsaFixedInitialSums(__ubuf__ float* sinks, __ubuf__ float* sums,
                                    __ubuf__ float* maxima, int32_t has_sinks, __ubuf__ int32_t* guard) {
    uint32_t rows = 32;
    auto live = UpdateMask<float>(rows);
    auto full = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> anchor, values, initial;
    Duplicate(anchor, csa_fixed_anchor);
    if (has_sinks) {
        LoadAlign(values, sinks);
        RegTensor<int32_t> magnitude;
        Duplicate(magnitude, 0);
        TrackMagnitude(magnitude, values, live, full);
        CommitMagnitude(guard, magnitude);
        ExpSub(initial, values, anchor, live);
        StoreAlign(sums, initial, live);
    } else {
        Duplicate(initial, 0.0f);
        StoreAlign(sums, initial, live);
    }
    StoreAlign(maxima, anchor, live);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
}

extern "C" [aicore] __attribute__((always_inline)) void csa_fixed_init(
    uint64_t sinks, uint64_t sums, uint64_t maxima, int32_t has_sinks, uint64_t guard) {
    CsaFixedInitialSums(reinterpret_cast<__ubuf__ float*>(sinks),
                        reinterpret_cast<__ubuf__ float*>(sums),
                        reinterpret_cast<__ubuf__ float*>(maxima), has_sinks,
                        reinterpret_cast<__ubuf__ int32_t*>(guard));
}

template <bool Wide, bool Masked = false, bool Columns = false, bool First = false, bool Last = true,
          bool DescriptorMask = false>
__simd_vf__ void CsaFixedExponentRows(
    __ubuf__ float* scores, __ubuf__ bfloat16_t* prob, __ubuf__ float* sum_read,
    __ubuf__ float* sum_write, __ubuf__ float* max_write,
    int32_t count, float scale,
    __ubuf__ int32_t* guard, __ubuf__ float* weights = nullptr, __ubuf__ float* columns = nullptr) {
    auto full = CreateMask<float, MaskPattern::ALL>();
    auto bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
    uint32_t left = 1;
    auto one = UpdateMask<float>(left);
    uint32_t n0 = count < 64 ? count : 64;
    uint32_t n1 = count > 64 ? count - 64 : 0;
    auto mask0 = UpdateMask<float>(n0);
    auto mask1 = UpdateMask<float>(n1);
    RegTensor<float> anchor;
    Duplicate(anchor, csa_fixed_anchor);
    if constexpr (Masked && DescriptorMask) {
        RegTensor<uint32_t> w0, w1, invalid;
        auto* descriptors = reinterpret_cast<__ubuf__ uint32_t*>(weights);
        LoadAlign(w0, descriptors);
        LoadAlign(w1, descriptors + 64);
        Duplicate(invalid, uint32_t{0xffffffff});
        Compare<uint32_t, AscendC::CMPMODE::NE>(mask0, w0, invalid, full);
        Compare<uint32_t, AscendC::CMPMODE::NE>(mask1, w1, invalid, full);
    } else if constexpr (Masked) {
        RegTensor<float> w0, w1, zero;
        LoadAlign(w0, weights);
        LoadAlign(w1, weights + 64);
        Duplicate(zero, 0.0f);
        Compare<float, AscendC::CMPMODE::EQ>(mask0, w0, zero, full);
        Compare<float, AscendC::CMPMODE::EQ>(mask1, w1, zero, full);
    }
    UnalignRegForStore sum_out;
    RegTensor<int32_t> magnitude;
    Duplicate(magnitude, 0);
    for (uint16_t row = 0; row < 32; ++row) {
        RegTensor<float> prev, s0, s1, a, b, denom;
        if constexpr (!Columns || Last) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(prev, sum_read + row);
        }
        LoadAlign(s0, scores + row * 128);
        Muls(s0, s0, scale, full);
        TrackMagnitude(magnitude, s0, mask0, full);
        ExpSub(a, s0, anchor, mask0);
        RegTensor<bfloat16_t> pa, pb, packed, unused;
        Cast<bfloat16_t, float, csa_fixed_probs>(pa, a, full);
        if constexpr (Wide) {
            LoadAlign(s1, scores + row * 128 + 64);
            Muls(s1, s1, scale, full);
            TrackMagnitude(magnitude, s1, mask1, full);
            ExpSub(b, s1, anchor, mask1);
            Cast<bfloat16_t, float, csa_fixed_probs>(pb, b, full);
            Add(a, a, b, full);
        } else {
            Duplicate(pb, 0);
        }
        if constexpr (Columns && !First) {
            RegTensor<float> saved;
            LoadAlign(saved, columns + row * 64);
            Add(a, a, saved, full);
        }
        if constexpr (!Columns || Last) {
            ReduceSum(denom, a, full);
            Add(denom, denom, prev, one);
        } else {
            StoreAlign(columns + row * 64, a, full);
        }
        DeInterleave(packed, unused, pa, pb);
        auto* dst_row = prob + row * 16;
        StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
            dst_row, packed, 32, 1, bf16);
        if constexpr (!Columns || Last) {
            StoreUnAlign(sum_write, denom, sum_out, 1);
        }
    }
    if constexpr (!Columns || Last) {
        StoreUnAlignPost(sum_write, sum_out, 0);
        uint32_t rows = 32;
        auto live = UpdateMask<float>(rows);
        StoreAlign(max_write, anchor, live);
    }
    CommitMagnitude(guard, magnitude);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
}

extern "C" [aicore] __attribute__((always_inline)) void csa_fixed_exp(
    uint64_t scores, uint64_t probs, uint64_t sum_read, uint64_t sum_write,
    uint64_t max_write, int32_t count, float scale, uint64_t status) {
    auto* s = reinterpret_cast<__ubuf__ float*>(scores);
    auto* p = reinterpret_cast<__ubuf__ bfloat16_t*>(probs);
    auto* sr = reinterpret_cast<__ubuf__ float*>(sum_read);
    auto* sw = reinterpret_cast<__ubuf__ float*>(sum_write);
    auto* guard = reinterpret_cast<__ubuf__ int32_t*>(status);
    auto* mw = reinterpret_cast<__ubuf__ float*>(max_write);
    if (count > 64) CsaFixedExponentRows<true>(s, p, sr, sw, mw, count, scale, guard);
    else CsaFixedExponentRows<false>(s, p, sr, sw, mw, count, scale, guard);
}
"""


@tla.extern(source=_CSA_VEC1_SOURCE, name="csa_vec1")
def _csa_vec1(
    scores: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    probs: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    max_read: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    sum_read: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    max_write: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    sum_write: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    decay: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    weights: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    count: tla.Int32,
    scale: tla.Float32,
    weighted: tla.Int32,
) -> None: ...


@tla.extern(source=_CSA_FIXED_VEC1_SOURCE, name="csa_fixed_init")
def _csa_fixed_init(
    sinks: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    sums: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    maxima: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    has_sinks: tla.Int32,
    guard: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
) -> None: ...


@tla.extern(source=_CSA_FIXED_VEC1_SOURCE, name="csa_fixed_exp")
def _csa_fixed_exp(
    scores: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    probs: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    sum_read: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    sum_write: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    max_write: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    count: tla.Int32,
    scale: tla.Float32,
    guard: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
) -> None: ...


@tla.jit
def _csa_copy_prob_width(source, target, rows, sub, width: tla.Constexpr[int]):
    shape = tla.make_shape(rows, width)
    src = tla.tile_view(source, shape, tla.make_coord(0, 0))
    dst = tla.tile_view(target, shape, tla.make_coord(sub, 0))
    tla.copy(dst, src)


@tla.jit
def process_vec1_csa(
    sync,
    bufs,
    scale,
    tail_n,
    m,
    rows,
    dtype_in,
    slot_s,
    slot_p,
    slot_rd,
    weights,
    weight_offset,
    is_cmp,
    use_weights: tla.Constexpr[bool] = True,
    cached_initial: tla.Constexpr[bool] = False,
    first_tile=False,
    compact_probabilities: tla.Constexpr[bool] = False,
    one_ub_score: tla.Constexpr[bool] = False,
    single_p_l1: tla.Constexpr[bool] = False,
):
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        ub_s = _ub_s(bufs, rows, 0 if one_ub_score else slot_s)
        ub_p = _ub_p(bufs, rows)
        ub_max = _max(bufs, rows, slot_s)
        max_read = _max(bufs, rows, slot_rd).ptr
        ub_sum = _sum(bufs, rows, slot_s)
        sum_read = _sum(bufs, rows, slot_rd).ptr
        if cached_initial and first_tile:
            max_read = bufs.ub_sink
            sum_read = bufs.ub_sum + 2 * rows
        ub_dm = _dm(bufs, rows, slot_s)
        weight_ptr = tla.recast_ptr(bufs.ub_phy_addr, dtype=tla.Float32)
        weight_shape = _matrix_layout(1, KV_BLOCK, KV_BLOCK, 1)
        weight = tla.make_tensor(weight_ptr, weight_shape)
        if use_weights:
            sync.m_sink.lock(pipe=tla.pipes.MTE2)
            if is_cmp:
                tla.copy(weight, tla.make_tensor(weights.ptr + weight_offset, weight_shape))
            sync.m_sink.unlock(pipe=tla.pipes.MTE2)
            sync.m_sink.lock(pipe=tla.pipes.VECTOR)
        _wait_both_aiv(sync.s_ready, tla.pipes.VECTOR)
        sync.m_p.lock(pipe=tla.pipes.VECTOR)
        _csa_vec1(
            ub_s.ptr,
            ub_p.ptr,
            max_read,
            sum_read,
            ub_max.ptr,
            ub_sum.ptr,
            ub_dm.ptr,
            weight.ptr,
            tail_n,
            scale,
            is_cmp.to(tla.Int32) if use_weights else tla.as_numeric(0),
        )
        if use_weights:
            sync.m_sink.unlock(pipe=tla.pipes.VECTOR)
        _set_both_aiv(sync.s_free, tla.pipes.VECTOR)
        l1p = l1_p_tensor(
            bufs.l1_p + (0 if single_p_l1 else slot_p) * (Q_ROWS * KV_BLOCK),
            dtype_in,
            m,
        )
        sink = _matrix_view(l1p, sub, 0, rows, KV_BLOCK)
        sync.m_p.unlock(pipe=tla.pipes.VECTOR)
        sync.m_p.lock(pipe=tla.pipes.MTE3)
        _signal_pipe(sync.p_data_ready)
        if tla.const_expr(single_p_l1):
            _wait_both_aiv(sync.p_free, tla.pipes.MTE3)
        if compact_probabilities:
            if tail_n <= 16:
                _csa_copy_prob_width(ub_p, l1p, rows, sub, 16)
            elif tail_n <= 32:
                _csa_copy_prob_width(ub_p, l1p, rows, sub, 32)
            elif tail_n <= 64:
                _csa_copy_prob_width(ub_p, l1p, rows, sub, 64)
            else:
                tla.copy(sink, ub_p)
        else:
            tla.copy(sink, ub_p)
        sync.m_p.unlock(pipe=tla.pipes.MTE3)
        _set_both_aiv(sync.p_ready, tla.pipes.MTE3)


_CSA_PV_SOURCE = r"""
#include "kernel_operator.h"
using namespace AscendC::MicroAPI;

constexpr CastTrait csa_narrow = {RegLayout::ZERO, SatMode::SAT,
                                 MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

template <bool AddPrevious, bool WriteOutput, bool WriteLse>
__simd_vf__ void FinishCsaPv(__ubuf__ float* previous, __ubuf__ float* tile,
                            __ubuf__ bfloat16_t* output, __ubuf__ float* decay,
                            __ubuf__ float* sums, __ubuf__ float* maxima,
                            __ubuf__ float* inverse, __ubuf__ float* lse) {
    constexpr uint16_t rows = 32;
    constexpr uint16_t width = 512;
    auto full = CreateMask<float, MaskPattern::ALL>();
    auto bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
    if constexpr (WriteOutput) {
        uint32_t length = rows;
        auto active = UpdateMask<float>(length);
        RegTensor<float> divisor, one, inv;
        LoadAlign(divisor, sums);
        Duplicate(one, 1.0f);
        Div(inv, one, divisor, active);
        StoreAlign(inverse, inv, active);
        if constexpr (WriteLse) {
            RegTensor<float> maximum, logsum;
            LoadAlign(maximum, maxima);
            Ln(logsum, divisor, active);
            Add(logsum, logsum, maximum, active);
            StoreAlign(lse, logsum, active);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }
    for (uint16_t row = 0; row < rows; ++row) {
        RegTensor<float> weight, inv;
        if constexpr (AddPrevious) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(weight, decay + row);
        }
        if constexpr (WriteOutput) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(inv, inverse + row);
        }
        #pragma unroll
        for (uint16_t col = 0; col < width; col += 64) {
            RegTensor<float> result;
            uint32_t offset = (uint32_t)row * width + col;
            LoadAlign(result, tile + offset);
            if constexpr (AddPrevious) {
                RegTensor<float> old;
                LoadAlign(old, previous + offset);
                MulAddDst(result, old, weight, full);
            }
            if constexpr (WriteOutput) {
                RegTensor<bfloat16_t> out;
                Mul(result, result, inv, full);
                Cast<bfloat16_t, float, csa_narrow>(out, result, full);
                StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(output + offset, out, bf16);
            } else {
                StoreAlign(previous + offset, result, full);
            }
        }
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
}

extern "C" [aicore] __attribute__((always_inline)) void csa_finish_pv(
    uint64_t previous, uint64_t current, uint64_t output, uint64_t decay,
    uint64_t sums, uint64_t maxima, uint64_t scratch, int32_t mode) {
    auto* prev = reinterpret_cast<__ubuf__ float*>(previous);
    auto* tile = reinterpret_cast<__ubuf__ float*>(current);
    auto* out = reinterpret_cast<__ubuf__ bfloat16_t*>(output);
    auto* alpha = reinterpret_cast<__ubuf__ float*>(decay);
    auto* denominator = reinterpret_cast<__ubuf__ float*>(sums);
    auto* maximum = reinterpret_cast<__ubuf__ float*>(maxima);
    auto* inverse = reinterpret_cast<__ubuf__ float*>(scratch);
    auto* lse = inverse + 64;
    switch (mode) {
      case 0:
          FinishCsaPv<true, false, false>(prev, tile, out, alpha, denominator, maximum, inverse, lse);
          break;
      case 1:
          FinishCsaPv<true, true, false>(prev, tile, out, alpha, denominator, maximum, inverse, lse);
          break;
      case 2:
          FinishCsaPv<true, true, true>(prev, tile, out, alpha, denominator, maximum, inverse, lse);
          break;
      case 3:
          FinishCsaPv<false, true, false>(prev, tile, out, alpha, denominator, maximum, inverse, lse);
          break;
      case 4:
          FinishCsaPv<false, true, true>(prev, tile, out, alpha, denominator, maximum, inverse, lse);
          break;
    }
}

template <bool AddPrevious, bool Output>
__simd_vf__ void FinishCsaPvHalf(__ubuf__ float* previous, __ubuf__ float* tile,
                                __ubuf__ bfloat16_t* output, __ubuf__ float* decay,
                                __ubuf__ float* sums, __ubuf__ float* maxima,
                                __ubuf__ float* inv, __ubuf__ float* lse,
                                uint16_t part, bool write_lse) {
    constexpr uint16_t rows = 32;
    constexpr uint16_t width = 256;
    auto all = CreateMask<float, MaskPattern::ALL>();
    auto bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
    if constexpr (Output) {
        if (part == 0) {
            uint32_t count = rows;
            auto active = UpdateMask<float>(count);
            RegTensor<float> den, one, inverse;
            LoadAlign(den, sums);
            Duplicate(one, 1.0f);
            Div(inverse, one, den, active);
            StoreAlign(inv, inverse, active);
            if (write_lse) {
                RegTensor<float> peak, logsum;
                LoadAlign(peak, maxima);
                Ln(logsum, den, active);
                Add(logsum, logsum, peak, active);
                StoreAlign(lse, logsum, active);
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        }
    }
    for (uint16_t row = 0; row < rows; ++row) {
        RegTensor<float> weight, inverse;
        if constexpr (AddPrevious) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(weight, decay + row);
        }
        if constexpr (Output) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(inverse, inv + row);
        }
        #pragma unroll
        for (uint16_t col = 0; col < width; col += 64) {
            const uint32_t loc = row * 512 + part * width + col;
            const uint32_t temp = AddPrevious ? row * width + col : loc;
            RegTensor<float> value;
            LoadAlign(value, tile + temp);
            if constexpr (AddPrevious) {
                RegTensor<float> old;
                LoadAlign(old, previous + loc);
                MulAddDst(value, old, weight, all);
            }
            if constexpr (Output) {
                RegTensor<bfloat16_t> narrowed;
                Mul(value, value, inverse, all);
                Cast<bfloat16_t, float, csa_narrow>(narrowed, value, all);
                StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(output + loc, narrowed, bf16);
            } else {
                StoreAlign(previous + loc, value, all);
            }
        }
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
}

extern "C" [aicore] __attribute__((always_inline)) void csa_finish_pv_half(
    uint64_t previous, uint64_t current, uint64_t output, uint64_t decay, uint64_t sums,
    uint64_t maxima, uint64_t scratch, int32_t part, int32_t mode, int32_t write_lse) {
    auto* prev = reinterpret_cast<__ubuf__ float*>(previous);
    auto* tile = reinterpret_cast<__ubuf__ float*>(current);
    auto* out = reinterpret_cast<__ubuf__ bfloat16_t*>(output);
    auto* alpha = reinterpret_cast<__ubuf__ float*>(decay);
    auto* den = reinterpret_cast<__ubuf__ float*>(sums);
    auto* peak = reinterpret_cast<__ubuf__ float*>(maxima);
    auto* inv = reinterpret_cast<__ubuf__ float*>(scratch);
    if (mode == 0) {
        FinishCsaPvHalf<true, false>(prev, tile, out, alpha, den, peak, inv, inv + 64, part, false);
    } else if (mode == 1) {
        FinishCsaPvHalf<true, true>(prev, tile, out, alpha, den, peak, inv, inv + 64, part, write_lse != 0);
    } else {
        FinishCsaPvHalf<false, true>(prev, tile, out, alpha, den, peak, inv, inv + 64, part, write_lse != 0);
    }
}

"""


@tla.extern(source=_CSA_PV_SOURCE, name="csa_finish_pv")
def _csa_finish_pv(
    running: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    tile: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    output: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    decay: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    sums: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    maxima: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    scratch: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    mode: tla.Int32,
) -> None: ...


@tla.jit
def _csa_pv_rows(
    bufs,
    source,
    rows,
    slot,
    add_previous: tla.Constexpr[bool],
    write_output: tla.Constexpr[bool],
    emit_lse: tla.Constexpr[bool] = False,
):
    mode = (1 if add_previous else 3) + int(emit_lse) if write_output else 0
    _csa_finish_pv(
        bufs.ub_o,
        source,
        bufs.ub_o16,
        _dm(bufs, rows, slot).ptr,
        _sum(bufs, rows, slot).ptr,
        _max(bufs, rows, slot).ptr,
        bufs.ub_pv_stats,
        tla.as_numeric(mode),
    )


@tla.jit
def _csa_pv_update(
    sync,
    bufs,
    out,
    lse,
    task,
    m,
    rows,
    slot,
    dtype,
    first_tile,
    write_output,
    bypass_output_cache,
    emit_lse: tla.Constexpr[bool],
):
    with tla.vector():
        output_lock = sync.m_o16
        _wait_both_aiv(sync.o_ready, tla.pipes.VECTOR)
        if write_output:
            output_lock.lock(pipe=tla.pipes.VECTOR)
            if first_tile:
                _csa_pv_rows(bufs, bufs.ub_o, rows, slot, False, True, emit_lse)
            else:
                _csa_pv_rows(bufs, bufs.ub_otmp_full, rows, slot, True, True, emit_lse)
            output_lock.unlock(pipe=tla.pipes.VECTOR)
        elif not first_tile:
            _csa_pv_rows(bufs, bufs.ub_otmp_full, rows, slot, True, False)
        _set_both_aiv(sync.o_free, tla.pipes.VECTOR)
        if write_output:
            sub = tla.arch.sub_block_idx()
            row = task * m + sub * rows
            layout = tla.make_layout_with_tag((rows, HEAD_DIM), dtype, tla.arch.RowMajor)
            gm = tla.make_tensor(out.ptr + row * HEAD_DIM, layout)
            ub = tla.make_tensor(bufs.ub_o16, layout)
            output_lock.lock(pipe=tla.pipes.MTE3)
            if bypass_output_cache:
                tla.copy(gm, ub, cache_policy=tla.params.CachePolicy.DISABLE)
            else:
                tla.copy(gm, ub)
            if emit_lse:
                ld = _vector_layout(rows, 1)
                gm_lse = tla.make_tensor(lse.ptr + row, ld)
                tla.copy(gm_lse, _stats(bufs.ub_pv_stats + VL, rows))
            output_lock.unlock(pipe=tla.pipes.MTE3)


@tla.extern(source=_CSA_PV_SOURCE, name="csa_finish_pv_half")
def _csa_finish_pv_half(
    previous: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    current: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    out: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    decay: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    sum: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    peak: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    scratch: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    part: tla.Int32,
    mode: tla.Int32,
    write_lse: tla.Int32,
) -> None: ...


_CSA_PV_TERMINAL_SOURCE = _CSA_PV_SOURCE.replace(
    '    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();\n}\n\nextern "C" [aicore] __attribute__((always_inline)) void csa_finish_pv_half(',
    '    if (!Output) {\n        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();\n    }\n}\n\nextern "C" [aicore] __attribute__((always_inline)) void csa_finish_pv_half(',
)


@tla.extern(source=_CSA_PV_TERMINAL_SOURCE, name="csa_finish_pv_half")
def _csa_finish_pv_half_terminal(
    previous: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    current: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    out: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    decay: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    sum: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    peak: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    scratch: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    part: tla.Int32,
    mode: tla.Int32,
    write_lse: tla.Int32,
) -> None: ...


@tla.jit
def _csa_consume_pv_half(
    sync,
    bufs,
    out,
    lse,
    task,
    m,
    rows,
    slot,
    dtype,
    part,
    first,
    last,
    emit_lse,
    free_flag,
    ready_flag,
    stream_output: tla.Constexpr[bool] = False,
    early_lse: tla.Constexpr[bool] = False,
    terminal_output_event: tla.Constexpr[bool] = False,
    bypass_output_cache: tla.Constexpr[bool] = True,
):
    with tla.vector():
        output_lock = sync.m_o16
        _wait_both_aiv(ready_flag, tla.pipes.VECTOR)
        if last or not first:
            current = bufs.ub_o if first else bufs.ub_otmp_full + part * rows * (HEAD_DIM // 2)
            mode = 2 if first else 1 if last else 0
            acquire_output = last and part == 0 if stream_output else last
            if acquire_output:
                output_lock.lock(pipe=tla.pipes.VECTOR)
            if terminal_output_event:
                _csa_finish_pv_half_terminal(
                    bufs.ub_o,
                    current,
                    bufs.ub_o16,
                    _dm(bufs, rows, slot).ptr,
                    _sum(bufs, rows, slot).ptr,
                    _max(bufs, rows, slot).ptr,
                    bufs.ub_pv_stats,
                    part,
                    mode,
                    tla.as_numeric(int(emit_lse)),
                )
            else:
                _csa_finish_pv_half(
                    bufs.ub_o,
                    current,
                    bufs.ub_o16,
                    _dm(bufs, rows, slot).ptr,
                    _sum(bufs, rows, slot).ptr,
                    _max(bufs, rows, slot).ptr,
                    bufs.ub_pv_stats,
                    part,
                    mode,
                    tla.as_numeric(int(emit_lse)),
                )
            release_output = last and part == 1 if stream_output else last
            if release_output:
                output_lock.unlock(pipe=tla.pipes.VECTOR)
        _set_both_aiv(free_flag, tla.pipes.VECTOR)
        if stream_output and part == 0 and last:
            left_row = task * m + tla.arch.sub_block_idx() * rows
            _signal_pipe(sync.lse_v_mte3)
            if emit_lse and early_lse:
                early_lse_layout = _vector_layout(rows, 1)
                tla.copy(
                    tla.make_tensor(lse.ptr + left_row, early_lse_layout),
                    _stats(bufs.ub_pv_stats + VL, rows),
                )
            left_layout = _matrix_layout(rows, HEAD_DIM // 2, HEAD_DIM, 1)
            tla.copy(
                tla.make_tensor(out.ptr + left_row * HEAD_DIM, left_layout),
                tla.make_tensor(bufs.ub_o16, left_layout),
                cache_policy=tla.params.CachePolicy.DISABLE if bypass_output_cache else tla.params.CachePolicy.NORMAL,
            )
        if part == 1 and last:
            row = task * m + tla.arch.sub_block_idx() * rows
            if stream_output:
                output_lock.lock(pipe=tla.pipes.MTE3)
                layout = _matrix_layout(rows, HEAD_DIM // 2, HEAD_DIM, 1)
                tla.copy(
                    tla.make_tensor(out.ptr + row * HEAD_DIM + HEAD_DIM // 2, layout),
                    tla.make_tensor(bufs.ub_o16 + HEAD_DIM // 2, layout),
                    cache_policy=tla.params.CachePolicy.DISABLE
                    if bypass_output_cache
                    else tla.params.CachePolicy.NORMAL,
                )
            else:
                layout = tla.make_layout_with_tag((rows, HEAD_DIM), dtype, tla.arch.RowMajor)
                output_lock.lock(pipe=tla.pipes.MTE3)
                tla.copy(
                    tla.make_tensor(out.ptr + row * HEAD_DIM, layout),
                    tla.make_tensor(bufs.ub_o16, layout),
                    cache_policy=tla.params.CachePolicy.DISABLE
                    if bypass_output_cache
                    else tla.params.CachePolicy.NORMAL,
                )
            if emit_lse and (not early_lse):
                ld = _vector_layout(rows, 1)
                tla.copy(
                    tla.make_tensor(lse.ptr + row, ld),
                    _stats(bufs.ub_pv_stats + VL, rows),
                )
            output_lock.unlock(pipe=tla.pipes.MTE3)


@tla.jit
def process_vec2_seg(sync, bufs, seg, m, rows, dtype_in, fresh=0, slot_dm=0):
    with tla.vector():
        ub_o = _matrix_tensor(bufs.ub_o, rows, HEAD_DIM, HEAD_DIM, 1)
        ub_dm = _dm(bufs, rows, slot_dm)
        ub_otmp = _matrix_tensor(bufs.ub_otmp_full, rows, HEAD_DIM, HEAD_DIM, 1)
        if seg == 0:
            _wait_both_aiv(sync.o_ready, tla.pipes.VECTOR)
        with tla.vec.func(mode="simd"):
            preg = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
            if fresh:
                for r in tla.range(rows):
                    for c in tla.range(D_CHUNK // VL):
                        col = seg * (D_CHUNK // VL) + c
                        dst = _matrix_view(ub_o, r, col, 1, VL)
                        ot = _matrix_view(ub_otmp, r, col, 1, VL)
                        dst.store(ot.load(), mask=preg)
            else:
                for r in tla.range(rows):
                    dm = _vector_view(ub_dm, r, 1).load(params=brc)
                    for c in tla.range(D_CHUNK // VL):
                        col = seg * (D_CHUNK // VL) + c
                        dst = _matrix_view(ub_o, r, col, 1, VL)
                        ot = _matrix_view(ub_otmp, r, col, 1, VL)
                        acc = dst.load()
                        acc = tla.mul(acc, dm, mask=preg)
                        acc = tla.add(acc, ot.load(), mask=preg)
                        dst.store(acc, mask=preg)
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        if seg == 3:
            _set_both_aiv(sync.o_free, tla.pipes.VECTOR)


@tla.jit
def process_vec2_seg_wide(
    sync,
    bufs,
    seg: tla.Constexpr[int],
    m,
    rows,
    dtype_in,
    out_tensor,
    task,
    slot_sum=0,
    free0=None,
    free1=None,
    ready0=None,
    ready1=None,
):
    """Normalize, cast and store one PV segment for the wide-M SWA path."""
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        if tla.const_expr(seg % 2 == 0):
            ub_seg = _matrix_tensor(bufs.ub_otmp_full, rows, D_CHUNK, D_CHUNK, 1)
            _wait_both_aiv(ready0, tla.pipes.VECTOR)
        else:
            ub_seg = _matrix_tensor(bufs.ub_otmp_full + rows * D_CHUNK, rows, D_CHUNK, D_CHUNK, 1)
            _wait_both_aiv(ready1, tla.pipes.VECTOR)
        ub_o16 = _matrix_tensor(bufs.ub_o16, rows, D_CHUNK, D_CHUNK, 1, tla.arch.RowMajor)
        ub_sum = _sum(bufs, rows, slot_sum)
        sync.m_o16.lock(pipe=tla.pipes.VECTOR)
        with tla.vec.func(mode="simd"):
            preg = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            preg_b16 = tla.create_mask(pattern=tla.mask.ALL, dtype=dtype_in)
            brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
            cast_zero = tla.params.CastParams(
                reg_slot=tla.params.RegSlot.ZERO,
                sat_mode=tla.params.SatMode.SAT,
                round_mode=tla.params.RoundMode.CAST_ROUND,
            )
            pack_store = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
            for rf in tla.range(rows):
                denf = _vector_view(ub_sum, rf, 1).load(params=brc)
                for cf in tla.range(D_CHUNK // VL):
                    srcf = _matrix_view(ub_seg, rf, cf, 1, VL)
                    d16f = _matrix_view(ub_o16, rf, cf, 1, VL)
                    d16f.store(
                        tla.div(srcf.load(), denf, mask=preg).to(dtype_in, cast_zero, mask=preg),
                        pack_store,
                        mask=preg_b16,
                    )
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        sync.m_o16.unlock(pipe=tla.pipes.VECTOR)
        if tla.const_expr(seg % 2 == 0):
            _set_both_aiv(free0, tla.pipes.VECTOR)
        else:
            _set_both_aiv(free1, tla.pipes.VECTOR)
        sync.m_o16.lock(pipe=tla.pipes.MTE3)
        gm_o = tla.make_tensor(
            out_tensor.ptr + task * (m * HEAD_DIM) + sub * rows * HEAD_DIM + seg * D_CHUNK,
            _matrix_layout(rows, D_CHUNK, HEAD_DIM, 1, tla.arch.RowMajor),
        )
        tla.copy(gm_o, ub_o16)
        sync.m_o16.unlock(pipe=tla.pipes.MTE3)


def _bc_rows8(rows):
    return (rows + 7) // 8 * 8


@tla.jit
def bmm2_data_copy_out(
    sync,
    bufs,
    out_tensor,
    task,
    m,
    rows,
    dtype_in,
    row_base=None,
    valid_rows=None,
    odd_mode=0,
    slot_sum=0,
    fresh_from_cube=False,
):
    c0 = 0
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        if fresh_from_cube:
            _wait_both_aiv(sync.o_ready, tla.pipes.VECTOR)
        ub_o = _matrix_tensor(
            bufs.ub_otmp_full if fresh_from_cube else bufs.ub_o,
            rows,
            HEAD_DIM,
            HEAD_DIM,
            1,
        )
        ub_o16 = tla.make_tensor(
            bufs.ub_o16,
            tla.make_layout_with_tag((rows, HEAD_DIM), dtype_in, tla.arch.RowMajor),
        )
        ub_sum = _sum(bufs, rows, slot_sum)
        sync.m_o16.lock(pipe=tla.pipes.VECTOR)
        with tla.vec.func(mode="simd"):
            preg = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            preg_b16 = tla.create_mask(pattern=tla.mask.ALL, dtype=dtype_in)
            brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
            cast_zero = tla.params.CastParams(
                reg_slot=tla.params.RegSlot.ZERO,
                sat_mode=tla.params.SatMode.SAT,
                round_mode=tla.params.RoundMode.CAST_ROUND,
            )
            pack_store = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
            for rf in tla.range(rows):
                denf = _vector_view(ub_sum, rf, 1).load(params=brc)
                for cf in tla.range(HEAD_DIM // VL):
                    srcf = _matrix_view(ub_o, rf, cf, 1, VL)
                    d16f = _matrix_view(ub_o16, rf, cf, 1, VL)
                    d16f.store(
                        tla.div(srcf.load(), denf, mask=preg).to(dtype_in, cast_zero, mask=preg),
                        pack_store,
                        mask=preg_b16,
                    )
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        sync.m_o16.unlock(pipe=tla.pipes.VECTOR)
        if fresh_from_cube:
            _set_both_aiv(sync.o_free, tla.pipes.VECTOR)
        sync.m_o16.lock(pipe=tla.pipes.MTE3)
        if odd_mode == 0:
            if sub * rows < m:
                gm_o = tla.make_tensor(
                    out_tensor.ptr + task * (m * HEAD_DIM) + sub * rows * HEAD_DIM,
                    tla.make_layout_with_tag((rows, HEAD_DIM), dtype_in, tla.arch.RowMajor),
                )
                if fresh_from_cube:
                    tla.copy(gm_o, ub_o16, cache_policy=tla.params.CachePolicy.DISABLE)
                else:
                    tla.copy(gm_o, ub_o16)
        else:
            n_rows = valid_rows - sub * rows
            if n_rows > rows:
                n_rows = tla.as_numeric(rows)
            if n_rows < 0:
                n_rows = tla.as_numeric(0)
            for r in tla.range(n_rows):
                gm_r = tla.make_tensor(
                    out_tensor.ptr + (row_base + sub * rows + r) * HEAD_DIM,
                    tla.make_layout_with_tag((1, HEAD_DIM), dtype_in, tla.arch.RowMajor),
                )
                src_r = _matrix_view(ub_o16, r, c0, 1, HEAD_DIM)
                tla.copy(gm_r, src_r)
        sync.m_o16.unlock(pipe=tla.pipes.MTE3)


@tla.jit
def lse_copy_out(sync, bufs, lse_tensor, task, m, rows, slot=0, row_base=None, valid_rows=None):
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        ub_max = _max(bufs, rows, slot)
        ub_sum = _sum(bufs, rows, slot)
        ub_lse = _dm(bufs, rows, slot)
        with tla.vec.func(mode="simd"):
            preg = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            one_mask, _ = tla.update_mask(1, dtype=tla.Float32)
            brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
            for r in tla.range(rows):
                s = _vector_view(ub_sum, r, 1).load(params=brc)
                mx = _vector_view(ub_max, r, 1).load(params=brc)
                val = tla.add(tla.log(s, mask=preg), mx, mask=preg)
                _vector_view(ub_lse, r, 1).store(
                    val,
                    params=tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
                )
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        _signal_pipe(sync.lse_v_mte3)
        base = task * m if row_base is None else row_base
        if valid_rows is None and m % 2 == 0:
            gm_lse = _vector_tensor(lse_tensor.ptr + base + sub * rows, rows, 1)
            tla.copy(gm_lse, ub_lse)
        else:
            n_rows = (m if valid_rows is None else valid_rows) - sub * rows
            if n_rows > rows:
                n_rows = tla.as_numeric(rows)
            if n_rows < 0:
                n_rows = tla.as_numeric(0)
            for r in tla.range(n_rows):
                gm_r = _vector_tensor(lse_tensor.ptr + base + sub * rows + r, 1, 1)
                src_r = _vector_view(ub_lse, r, 1)
                tla.copy(gm_r, src_r)
        _signal_pipe(sync.lse_mte3_v)


_PAIR_ELEM_BYTES = 2


class TraceFidelityError(RuntimeError):
    pass


_TRACE_OWNER = None
_TRACE_PAIRED = False
_TRACE_STAGE = False
_TRACE_QUARTER = False
_TRACE_EMITS = 0


def configure_trace(g_split, share_stage, share_quarter, owner):
    global _TRACE_OWNER, _TRACE_PAIRED
    global _TRACE_STAGE, _TRACE_QUARTER, _TRACE_EMITS
    _TRACE_OWNER = None
    _TRACE_PAIRED = False
    _TRACE_STAGE = False
    _TRACE_QUARTER = False
    _TRACE_EMITS = 0
    if g_split not in (1, 2):
        raise TraceFidelityError(
            f"[{owner}] refuse to compile: g_split={g_split}; only the 1/2 pairing semantics are defined"
        )
    paired = g_split == 2
    if not paired and (share_stage or share_quarter):
        raise TraceFidelityError(
            f"[{owner}] refuse to compile: shared-slot arm requested with g_split={g_split} (share_stage={share_stage}, share_quarter={share_quarter}). Shared staging requires adjacent cores to process the same token: with g_split=1 each core's four AIV writes would be cut to 1/4 row and the slot ring would alias across cores. Sharing under g_split=1 needs its own balancing and slot ring instead of reusing this mechanism."
        )
    if share_quarter and (not share_stage):
        raise TraceFidelityError(f"[{owner}] 拒绝编译：象限切分依赖共享暂存（share_quarter=True 而 share_stage=False）")
    _TRACE_OWNER = owner
    _TRACE_PAIRED = paired
    _TRACE_STAGE = bool(share_stage) and paired
    _TRACE_QUARTER = bool(share_quarter) and paired


def require_configured(site):
    if _TRACE_OWNER is None:
        raise TraceFidelityError(f"{site} 调用方未调用 configure_trace：共用本 gather 的 kernel 必须在体首声明配对意图")


def require_share(site):
    global _TRACE_EMITS
    if not (_TRACE_PAIRED and _TRACE_STAGE):
        raise TraceFidelityError(
            f"[{_TRACE_OWNER or '未配置'}] {site}: 共享槽路径在非配对/未开臂实例中被追踪（paired={_TRACE_PAIRED}, stage={_TRACE_STAGE}）"
        )
    _TRACE_EMITS += 1


def verify_trace_closed(owner):
    if _TRACE_OWNER != owner:
        raise TraceFidelityError(f"[{owner}] 未调用 configure_trace（当前 owner={_TRACE_OWNER}）")
    if _TRACE_STAGE and _TRACE_EMITS == 0:
        raise TraceFidelityError(f"[{owner}] 共享槽臂已开启，但整次追踪一次也没发射到 gather")


_PAIR_SOURCE = r"""
#include <cstdint>
#include "kernel_operator.h"

extern "C" {

// Same shape as the OT CopyInKvSparse merge branch (blockCount=2 / dstStride=0 / runtime srcStride).
// 按**字节**视图实现：OT 侧 KV_T 是模板（csa 族 fp16、os/ocs 族 bf16），
// 两者 blockLen 都是 dSizeVInput*sizeof(KV_T) 字节；用 uint8 视图 + 字节长度
// 可让同一份 extern 覆盖两种 dtype，发出的 DataCopyPad 描述符逐字段相同。
[aicore] __attribute__((always_inline)) void tla_pair_gm_to_ub(
    uint64_t src_gm_addr, uint64_t dst_ub_addr, int64_t block_len_bytes,
    int64_t src_stride_bytes, int64_t dst_byte_off, int64_t block_count) {
  AscendC::DataCopyExtParams intri;
  // OT：主路径 blockCount=2；尾块只剩首行时 blockCount=1（off1=-1）
  intri.blockCount = static_cast<uint32_t>(block_count);
  intri.blockLen = static_cast<uint32_t>(block_len_bytes);
  intri.dstStride = 0;
  intri.srcStride = src_stride_bytes;  // dav-c310: int64_t 字段
  AscendC::DataCopyPadExtParams<uint8_t> padParams;
  padParams.isPad = true;
  padParams.leftPadding = 0;
  padParams.rightPadding = 0;   // blockLen（一行 dSizeVInput*sizeof(KV_T)）已 32B 对齐
  padParams.paddingValue = 0;
  AscendC::LocalTensor<uint8_t> dst(
      AscendC::TPosition::VECCALC,
      static_cast<uint32_t>(dst_ub_addr) + static_cast<uint32_t>(dst_byte_off),
      static_cast<uint32_t>(block_len_bytes));
  AscendC::GlobalTensor<uint8_t> src;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(src_gm_addr),
                      static_cast<uint32_t>(block_len_bytes));
  AscendC::DataCopyPad(dst, src, intri, padParams);
}

}
"""


@tla.extern(source=_PAIR_SOURCE, name="tla_pair_gm_to_ub")
def pair_gm_to_ub(
    src: tla.Pointer[tla.UInt8, tla.AddressSpace.gm],
    dst_base: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    block_len_bytes: tla.Int64,
    src_stride_bytes: tla.Int64,
    dst_byte_off: tla.Int64,
    block_count: tla.Int64,
) -> None: ...


@tla.jit
def _gather_partition(n_rows):
    sub = tla.arch.sub_block_idx()
    first = (n_rows + 1) // 2
    if _TRACE_QUARTER:
        par = tla.arch.block_idx() % 2
        h0 = (first + 1) // 2
        h1 = first - h0
        second = n_rows - first
        s0 = (second + 1) // 2
        s1 = second - s0
        my_start = tla.as_numeric(0)
        my_rows = h0
        if sub == 1:
            my_start = h0
            my_rows = h1
        if par == 1:
            my_start = first
            my_rows = s0
            if sub == 1:
                my_start = first + s0
                my_rows = s1
    else:
        my_start = tla.as_numeric(0)
        my_rows = first
        if sub == 1:
            my_start = first
            my_rows = n_rows - first
    return (my_start, my_rows)


@tla.jit
def _stage_indexed_kv_chunk(
    tile_buffer,
    buffer_free,
    tile_ready,
    rows_out,
    line0,
    idx,
    pa_block_size,
    n_rows,
    row_base,
    block_table,
    base_line,
    pa_stride,
    kv_tensor,
    ws_base,
    slot,
    slot_stride,
    token_row,
    width,
    bt_seq,
    bt_max,
    ws,
):
    ub_kv = _matrix_tensor(tile_buffer, KV_UNIT, HEAD_DIM, HEAD_DIM, 1, tla.arch.RowMajor)
    tla.wait_flag(buffer_free)
    for i in static_range(KV_UNIT):
        line = line0 + i
        if line > n_rows - 1:
            line = n_rows - 1
        if line < 0:
            line = 0
        src = idx[token_row * width + base_line + line]
        if src < 0:
            src = 0
        if pa_block_size > 0:
            blk = src // pa_block_size
            off = src - blk * pa_block_size
            phys = blk
            phys = block_table[bt_seq * bt_max + blk]
            if phys < 0:
                phys = 0
            row_off = phys * pa_stride + off * HEAD_DIM
        else:
            row_off = (row_base + src) * HEAD_DIM
        gm_row = _matrix_tensor(kv_tensor.ptr + row_off, 1, HEAD_DIM, HEAD_DIM, 1, tla.arch.RowMajor)
        tla.copy(_matrix_view(ub_kv, i, 0, 1, HEAD_DIM), gm_row)
    _signal_pipe(tile_ready)
    gm_chunk = _matrix_tensor(
        ws.ptr + ws_base + slot * slot_stride + line0 * HEAD_DIM,
        rows_out,
        HEAD_DIM,
        HEAD_DIM,
        1,
        tla.arch.RowMajor,
    )
    tla.copy(gm_chunk, _matrix_view(ub_kv, 0, 0, rows_out, HEAD_DIM))
    tla.set_flag(buffer_free)


@tla.jit
def _stage_paged_kv_chunk(
    tile_buffer,
    buffer_free,
    kv_tensor,
    idx,
    token_row,
    width,
    base_line,
    n_rows,
    line0,
    block_table,
    bt_seq,
    bt_max,
    pa_block_size,
    pa_stride,
    pair_zero,
    pair_one,
    pair_hi,
    tile_ready,
    rows_out,
    ws_base,
    slot,
    slot_stride,
    ws,
):
    ub_kv = _matrix_tensor(tile_buffer, KV_UNIT, HEAD_DIM, HEAD_DIM, 1, tla.arch.RowMajor)
    tla.wait_flag(buffer_free)
    _pa_pairwise_fill(
        ub_kv,
        tile_buffer,
        kv_tensor,
        idx,
        token_row,
        width,
        base_line,
        n_rows,
        line0,
        block_table,
        bt_seq,
        bt_max,
        pa_block_size,
        pa_stride,
        pair_zero,
        pair_one,
        pair_hi,
    )
    _signal_pipe(tile_ready)
    gm_chunk = _matrix_tensor(
        ws.ptr + ws_base + slot * slot_stride + line0 * HEAD_DIM,
        rows_out,
        HEAD_DIM,
        HEAD_DIM,
        1,
        tla.arch.RowMajor,
    )
    tla.copy(gm_chunk, _matrix_view(ub_kv, 0, 0, rows_out, HEAD_DIM))
    tla.set_flag(buffer_free)


@tla.jit
def _stage_ring_kv_chunk(
    tile_buffer,
    buffer_free,
    tile_ready,
    rows_out,
    last_row,
    ring_t,
    line0,
    ring_o,
    ws_base,
    slot,
    slot_stride,
    n_rows,
    ws,
    kv_tensor,
    row_base,
):
    ub_kv = _matrix_tensor(tile_buffer, KV_UNIT, HEAD_DIM, HEAD_DIM, 1, tla.arch.RowMajor)
    tla.wait_flag(buffer_free)
    for blk in static_range(KV_UNIT // 8):
        blk_base = 8 * blk
        addr_t = ()
        for ai in static_range(8):
            aline = line0 + blk_base + ai
            if aline > last_row:
                aline = last_row
            if aline < 0:
                aline = 0
            v = ring_t[ring_o + aline]
            if v < 0:
                v = 0
            addr_t = addr_t + ((row_base + v).to(tla.Int64) * tla.Int64(HEAD_DIM),)
        pair_lo = tla.Int64(HEAD_DIM)
        pair_hi = tla.Int64(PAIR_DELTA_LIMIT)
        pair_zero = tla.Int64(0)
        for p in static_range(4):
            row_a = blk_base + 2 * p
            off_a = addr_t[2 * p]
            off_b = addr_t[2 * p + 1]
            pair_delta = off_b - off_a
            valid_a = row_a <= n_rows - 1 - line0
            valid_b = valid_a and row_a + 1 <= n_rows - 1 - line0
            if valid_b and pair_delta >= pair_lo and (pair_delta < pair_hi):
                pair_gm_to_ub(
                    tla.recast_ptr(kv_tensor.ptr + off_a, dtype=tla.UInt8),
                    tla.recast_ptr(tile_buffer, dtype=tla.UInt8),
                    HEAD_DIM * _PAIR_ELEM_BYTES,
                    pair_delta * tla.Int64(_PAIR_ELEM_BYTES) - tla.Int64(HEAD_DIM * _PAIR_ELEM_BYTES),
                    tla.Int64(row_a * HEAD_DIM * _PAIR_ELEM_BYTES),
                    tla.Int64(2),
                )
            elif valid_b and pair_zero - pair_delta >= pair_lo and (pair_zero - pair_delta < pair_hi):
                # Descending adjacent pair: DataCopyPad's srcStride can only increase, so copying
                # the pair would write the two rows into reversed targets and lose/duplicate rows
                # when a block tail keeps only the first row; copy the two rows in target order.
                for ri in static_range(2):
                    row_off = addr_t[2 * p + ri]
                    gm_row = _matrix_tensor(
                        kv_tensor.ptr + row_off,
                        1,
                        HEAD_DIM,
                        HEAD_DIM,
                        1,
                        tla.arch.RowMajor,
                    )
                    tla.copy(_matrix_view(ub_kv, row_a + ri, 0, 1, HEAD_DIM), gm_row)
            elif valid_b:
                for ri in static_range(2):
                    row_off = addr_t[2 * p + ri]
                    gm_row = _matrix_tensor(
                        kv_tensor.ptr + row_off,
                        1,
                        HEAD_DIM,
                        HEAD_DIM,
                        1,
                        tla.arch.RowMajor,
                    )
                    tla.copy(_matrix_view(ub_kv, row_a + ri, 0, 1, HEAD_DIM), gm_row)
            elif valid_a:
                pair_gm_to_ub(
                    tla.recast_ptr(kv_tensor.ptr + off_a, dtype=tla.UInt8),
                    tla.recast_ptr(tile_buffer, dtype=tla.UInt8),
                    HEAD_DIM * _PAIR_ELEM_BYTES,
                    pair_zero,
                    tla.Int64(row_a * HEAD_DIM * _PAIR_ELEM_BYTES),
                    tla.Int64(1),
                )
    _signal_pipe(tile_ready)
    gm_chunk = _matrix_tensor(
        ws.ptr + ws_base + slot * slot_stride + line0 * HEAD_DIM,
        rows_out,
        HEAD_DIM,
        HEAD_DIM,
        1,
        tla.arch.RowMajor,
    )
    tla.copy(gm_chunk, _matrix_view(ub_kv, 0, 0, rows_out, HEAD_DIM))
    tla.set_flag(buffer_free)


@tla.jit
def gather_kv_rows(
    sync,
    bufs,
    ws,
    kv_tensor,
    idx,
    token_row,
    width,
    base_line,
    n_rows,
    row_base,
    slot,
    slot_stride,
    ws_base=0,
    block_table=None,
    bt_seq=0,
    bt_max=0,
    pa_block_size=0,
    pa_stride=0,
):
    require_configured("gather_kv_rows")
    if _TRACE_STAGE:
        require_share("gather_kv_rows")
    with tla.vector():
        my_start, my_rows = _gather_partition(n_rows)
        n_chunks = (my_rows + KV_UNIT - 1) // KV_UNIT
        for c in tla.range(n_chunks):
            line0 = my_start + c * KV_UNIT
            rows_out = my_rows - c * KV_UNIT
            if rows_out > KV_UNIT:
                rows_out = tla.as_numeric(KV_UNIT)
            if rows_out < 0:
                rows_out = tla.as_numeric(0)
            if c % 2 == 0:
                _stage_indexed_kv_chunk(
                    bufs.ub_kv0,
                    sync.kv_mte3_mte2_0,
                    sync.kv_mte2_mte3_0,
                    rows_out,
                    line0,
                    idx,
                    pa_block_size,
                    n_rows,
                    row_base,
                    block_table,
                    base_line,
                    pa_stride,
                    kv_tensor,
                    ws_base,
                    slot,
                    slot_stride,
                    token_row,
                    width,
                    bt_seq,
                    bt_max,
                    ws,
                )
            else:
                _stage_indexed_kv_chunk(
                    bufs.ub_kv1,
                    sync.kv_mte3_mte2_1,
                    sync.kv_mte2_mte3_1,
                    rows_out,
                    line0,
                    idx,
                    pa_block_size,
                    n_rows,
                    row_base,
                    block_table,
                    base_line,
                    pa_stride,
                    kv_tensor,
                    ws_base,
                    slot,
                    slot_stride,
                    token_row,
                    width,
                    bt_seq,
                    bt_max,
                    ws,
                )
        _set_both_aiv(sync.kv_stage_ready, tla.pipes.MTE3)


@tla.jit
def gather_kv_rows_pa_pairwise(
    sync,
    bufs,
    ws,
    kv_tensor,
    idx,
    token_row,
    width,
    base_line,
    n_rows,
    slot,
    slot_stride,
    ws_base=0,
    block_table=None,
    bt_seq=0,
    bt_max=0,
    pa_block_size=0,
    pa_stride=0,
):
    require_configured("gather_kv_rows_pa_pairwise")
    if _TRACE_STAGE:
        require_share("gather_kv_rows_pa_pairwise")
    with tla.vector():
        my_start, my_rows = _gather_partition(n_rows)
        n_chunks = (my_rows + KV_UNIT - 1) // KV_UNIT
        pair_zero = tla.Int64(0)
        pair_one = tla.Int64(1)
        pair_hi = tla.Int64(PAIR_DELTA_LIMIT)
        for c in tla.range(n_chunks):
            line0 = my_start + c * KV_UNIT
            rows_out = my_rows - c * KV_UNIT
            if rows_out > KV_UNIT:
                rows_out = tla.as_numeric(KV_UNIT)
            if rows_out < 0:
                rows_out = tla.as_numeric(0)
            if c % 2 == 0:
                _stage_paged_kv_chunk(
                    bufs.ub_kv0,
                    sync.kv_mte3_mte2_0,
                    kv_tensor,
                    idx,
                    token_row,
                    width,
                    base_line,
                    n_rows,
                    line0,
                    block_table,
                    bt_seq,
                    bt_max,
                    pa_block_size,
                    pa_stride,
                    pair_zero,
                    pair_one,
                    pair_hi,
                    sync.kv_mte2_mte3_0,
                    rows_out,
                    ws_base,
                    slot,
                    slot_stride,
                    ws,
                )
            else:
                _stage_paged_kv_chunk(
                    bufs.ub_kv1,
                    sync.kv_mte3_mte2_1,
                    kv_tensor,
                    idx,
                    token_row,
                    width,
                    base_line,
                    n_rows,
                    line0,
                    block_table,
                    bt_seq,
                    bt_max,
                    pa_block_size,
                    pa_stride,
                    pair_zero,
                    pair_one,
                    pair_hi,
                    sync.kv_mte2_mte3_1,
                    rows_out,
                    ws_base,
                    slot,
                    slot_stride,
                    ws,
                )
        _set_both_aiv(sync.kv_stage_ready, tla.pipes.MTE3)


@tla.jit
def _pa_pairwise_fill(
    ub_kv,
    ub_base,
    kv_tensor,
    idx,
    token_row,
    width,
    base_line,
    n_rows,
    line0,
    block_table,
    bt_seq,
    bt_max,
    pa_block_size,
    pa_stride,
    pair_zero,
    pair_one,
    pair_hi,
):
    for blk in static_range(KV_UNIT // 8):
        blk_base = 8 * blk
        addr_t = ()
        for ai in static_range(8):
            line = line0 + blk_base + ai
            if line > n_rows - 1:
                line = n_rows - 1
            src_raw = idx[token_row * width + base_line + line]
            src = src_raw
            if src < 0:
                src = 0
            blk_i = src // pa_block_size
            off_i = src - blk_i * pa_block_size
            phys = blk_i
            phys = block_table[bt_seq * bt_max + blk_i]
            if phys < 0:
                phys = 0
            off = phys * pa_stride + off_i * HEAD_DIM
            if src_raw < 0:
                off = -1
            if line0 + blk_base + ai > n_rows - 1:
                off = -1
            addr_t = addr_t + (off.to(tla.Int64),)
        for p in static_range(4):
            row_a = blk_base + 2 * p
            off0 = addr_t[2 * p]
            off1 = addr_t[2 * p + 1]
            v0 = (off0 >= pair_zero).to(tla.Int64)
            v1 = (off1 >= pair_zero).to(tla.Int64)
            if v0 + v1 > pair_zero:
                pair_delta = off1 - off0
                c_desc = (pair_delta < pair_zero).to(tla.Int64)
                pair_abs = pair_delta * (pair_one - c_desc - c_desc)
                sel = v1 * c_desc
                pair_base = off0 + sel * pair_delta
                block_count = pair_one + v1
                pair_stride = pair_abs * tla.Int64(_PAIR_ELEM_BYTES) - tla.Int64(HEAD_DIM * _PAIR_ELEM_BYTES)
                if pair_stride >= pair_zero and pair_stride < pair_hi:
                    pair_gm_to_ub(
                        tla.recast_ptr(kv_tensor.ptr + pair_base, dtype=tla.UInt8),
                        tla.recast_ptr(ub_base, dtype=tla.UInt8),
                        HEAD_DIM * _PAIR_ELEM_BYTES,
                        pair_stride,
                        tla.Int64(row_a * HEAD_DIM * _PAIR_ELEM_BYTES),
                        block_count,
                    )
                else:
                    if off0 >= pair_zero:
                        gm_row_a = _matrix_tensor(
                            kv_tensor.ptr + off0,
                            1,
                            HEAD_DIM,
                            HEAD_DIM,
                            1,
                            tla.arch.RowMajor,
                        )
                        tla.copy(_matrix_view(ub_kv, row_a, 0, 1, HEAD_DIM), gm_row_a)
                    if off1 >= pair_zero:
                        gm_row_b = _matrix_tensor(
                            kv_tensor.ptr + off1,
                            1,
                            HEAD_DIM,
                            HEAD_DIM,
                            1,
                            tla.arch.RowMajor,
                        )
                        tla.copy(_matrix_view(ub_kv, row_a + 1, 0, 1, HEAD_DIM), gm_row_b)


REC_ROWS = 8


@tla.jit
def _emit_group_rec(ub_rec_bf, ub_o, row, group, val, preg, preg_b16, cast_pack, pack_store, brc16):
    sb = _matrix_tile(ub_rec_bf, row, REC_SCALE_OFFSET + group, 1, 1).load(params=brc16)
    scale = sb.to(tla.Float32, _cast_slot_exact(tla.params.RegSlot.ZERO), mask=preg_b16)
    scaled = tla.mul(val, scale, mask=preg)
    _matrix_tile(ub_o, row, group * GROUP_SIZE, 1, GROUP_SIZE).store(
        scaled.to(ub_o.ptr.dtype, cast_pack, mask=preg), pack_store, mask=preg_b16
    )


@tla.jit
def _dequant_rec_block(ub_rec, ub_rec_bf, ub_o, rec_dtype, m_rec, m_out):
    m_out.lock(pipe=tla.pipes.VECTOR)
    _dequant_embedded_scales(ub_rec, ub_rec_bf, ub_o, rec_dtype, REC_ROWS)
    m_out.unlock(pipe=tla.pipes.VECTOR)


@tla.jit
def _dequant_embedded_scales(ub_rec, ub_rec_bf, ub_o, rec_dtype, rows):
    with tla.vec.func(mode="simd"):
        m8 = tla.create_mask(pattern=tla.mask.ALL, dtype=rec_dtype)
        preg = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        preg_b16 = tla.create_mask(pattern=tla.mask.ALL, dtype=ub_o.ptr.dtype)
        brc16 = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B16)
        cast0 = _cast_slot_exact(tla.params.RegSlot.ZERO)
        cast1 = _cast_slot_exact(tla.params.RegSlot.ONE)
        cast2 = _cast_slot_exact(tla.params.RegSlot.TWO)
        cast3 = _cast_slot_exact(tla.params.RegSlot.THREE)
        cast_pack = _cast_slot(tla.params.RegSlot.ZERO)
        pack_store = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
        for r in tla.range(rows):
            if rec_dtype == tla.Int8:
                unpack = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK4_B8)
                for group in tla.range_constexpr(SCALE_GROUPS):
                    values = _matrix_tile(ub_rec, r, REC_VALUES_OFFSET + group * GROUP_SIZE, 1, GROUP_SIZE).load(
                        params=unpack
                    )
                    i16 = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int16)
                    i32 = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int32)
                    signed16 = values.to(tla.Int16, cast0, mask=m8)
                    signed32 = signed16.to(tla.Int32, cast0, mask=i16)
                    expanded = signed32.to(tla.Float32, cast0, mask=i32)
                    _emit_group_rec(
                        ub_rec_bf,
                        ub_o,
                        r,
                        group,
                        expanded,
                        preg,
                        preg_b16,
                        cast_pack,
                        pack_store,
                        brc16,
                    )
            else:
                for part in tla.range_constexpr(2):
                    off = REC_VALUES_OFFSET + part * 2 * D_CHUNK
                    count = 256 if part == 0 else 192
                    reg = _matrix_tile(ub_rec, r, off, 1, count).load()
                    v0 = reg.to(tla.Float32, cast0, mask=m8)
                    v1 = reg.to(tla.Float32, cast1, mask=m8)
                    v2 = reg.to(tla.Float32, cast2, mask=m8)
                    v3 = reg.to(tla.Float32, cast3, mask=m8)
                    a0, a1 = tla.interleave(v0, v2)
                    b0, b1 = tla.interleave(v1, v3)
                    c00, c01 = tla.interleave(a0, b0)
                    c10, c11 = tla.interleave(a1, b1)
                    group = part * 4
                    _emit_group_rec(
                        ub_rec_bf,
                        ub_o,
                        r,
                        group,
                        c00,
                        preg,
                        preg_b16,
                        cast_pack,
                        pack_store,
                        brc16,
                    )
                    _emit_group_rec(
                        ub_rec_bf,
                        ub_o,
                        r,
                        group + 1,
                        c01,
                        preg,
                        preg_b16,
                        cast_pack,
                        pack_store,
                        brc16,
                    )
                    _emit_group_rec(
                        ub_rec_bf,
                        ub_o,
                        r,
                        group + 2,
                        c10,
                        preg,
                        preg_b16,
                        cast_pack,
                        pack_store,
                        brc16,
                    )
                    if part == 0:
                        _emit_group_rec(
                            ub_rec_bf,
                            ub_o,
                            r,
                            group + 3,
                            c11,
                            preg,
                            preg_b16,
                            cast_pack,
                            pack_store,
                            brc16,
                        )
            if ub_o.ptr.dtype == tla.BFloat16:
                rreg = _matrix_tile(ub_rec_bf, r, 0, 1, ROPE_DIM).load()
                _matrix_tile(ub_o, r, NOPE_DIM, 1, ROPE_DIM).store(rreg)
            else:
                _store_dequant_rope(ub_rec_bf, ub_o, r, preg, preg_b16, cast_pack, pack_store)


@tla.jit
def _pa_rec_fill(
    ub_rec,
    rec,
    idx,
    token_row,
    width,
    base_line,
    n_rows,
    line0,
    block_table,
    bt_seq,
    bt_max,
    pa_block_size,
    rec_stride_rows,
    is_cmp,
    start_row,
    pair_zero,
    pair_one,
    pair_hi,
):
    for blk in static_range(REC_ROWS // 8):
        blk_base = 8 * blk
        addr_t = ()
        for ai in static_range(8):
            line = line0 + blk_base + ai
            if line > n_rows - 1:
                line = n_rows - 1
            valid = 1
            if line0 + blk_base + ai > n_rows - 1:
                valid = tla.as_numeric(0)
            if is_cmp == 1:
                src_raw = idx[token_row * width + base_line + line]
                src = src_raw
                if src < 0:
                    src = 0
                blk_i = src // pa_block_size
                off_i = src - blk_i * pa_block_size
                phys = blk_i
                phys = block_table[bt_seq * bt_max + blk_i]
                if phys < 0:
                    phys = 0
                off = phys * rec_stride_rows + off_i
                if src_raw < 0:
                    off = tla.as_numeric(-1)
            else:
                pos = start_row + line
                blk_i = pos // pa_block_size
                off_i = pos - blk_i * pa_block_size
                phys = block_table[bt_seq * bt_max + blk_i]
                if phys < 0:
                    phys = 0
                off = phys * rec_stride_rows + off_i
            if valid == 0:
                off = tla.as_numeric(-1)
            addr_t = addr_t + (off.to(tla.Int64),)
        for p in static_range(4):
            row_a = blk_base + 2 * p
            off0 = addr_t[2 * p]
            off1 = addr_t[2 * p + 1]
            v0 = (off0 >= pair_zero).to(tla.Int64)
            v1 = (off1 >= pair_zero).to(tla.Int64)
            if v0 + v1 > pair_zero:
                pair_delta = off1 - off0
                c_desc = (pair_delta < pair_zero).to(tla.Int64)
                pair_abs = pair_delta * (pair_one - c_desc - c_desc)
                sel = v1 * c_desc
                pair_base = off0 + sel * pair_delta
                block_count = pair_one + v1
                pair_stride = pair_abs * tla.Int64(REC_BYTES) - tla.Int64(REC_BYTES)
                if pair_stride >= pair_zero and pair_stride < pair_hi:
                    pair_gm_to_ub(
                        tla.recast_ptr(rec.ptr + pair_base * tla.Int64(REC_BYTES), dtype=tla.UInt8),
                        tla.recast_ptr(ub_rec.ptr, dtype=tla.UInt8),
                        REC_BYTES,
                        pair_stride,
                        tla.Int64(row_a * REC_BYTES),
                        block_count,
                    )
                else:
                    if off0 >= pair_zero:
                        gm_row_a = _matrix_tensor(
                            rec.ptr + off0 * tla.Int64(REC_BYTES),
                            1,
                            REC_BYTES,
                            REC_BYTES,
                            1,
                            tla.arch.RowMajor,
                        )
                        tla.copy(_matrix_view(ub_rec, row_a, 0, 1, REC_BYTES), gm_row_a)
                    if off1 >= pair_zero:
                        gm_row_b = _matrix_tensor(
                            rec.ptr + off1 * tla.Int64(REC_BYTES),
                            1,
                            REC_BYTES,
                            REC_BYTES,
                            1,
                            tla.arch.RowMajor,
                        )
                        tla.copy(_matrix_view(ub_rec, row_a + 1, 0, 1, REC_BYTES), gm_row_b)


@tla.jit
def _rec_chunk(
    ws,
    rec,
    idx,
    token_row,
    width,
    base_line,
    n_rows,
    block_table,
    bt_seq,
    bt_max,
    pa_block_size,
    rec_stride_rows,
    is_cmp,
    start_row,
    pair_zero,
    pair_one,
    pair_hi,
    my_start,
    my_rows,
    c,
    slot,
    slot_stride,
    ws_base,
    ub_rec,
    ub_rec_bf,
    ub_out,
    m_rec_s,
    m_out_s,
):
    line0 = my_start + c * REC_ROWS
    rows_out = my_rows - c * REC_ROWS
    if rows_out > REC_ROWS:
        rows_out = tla.as_numeric(REC_ROWS)
    if rows_out < 0:
        rows_out = tla.as_numeric(0)
    m_rec_s.lock(pipe=tla.pipes.MTE2)
    _pa_rec_fill(
        ub_rec,
        rec,
        idx,
        token_row,
        width,
        base_line,
        n_rows,
        line0,
        block_table,
        bt_seq,
        bt_max,
        pa_block_size,
        rec_stride_rows,
        is_cmp,
        start_row,
        pair_zero,
        pair_one,
        pair_hi,
    )
    m_rec_s.unlock(pipe=tla.pipes.MTE2)
    m_rec_s.lock(pipe=tla.pipes.VECTOR)
    _dequant_rec_block(ub_rec, ub_rec_bf, ub_out, rec.ptr.dtype, m_rec_s, m_out_s)
    m_rec_s.unlock(pipe=tla.pipes.VECTOR)
    m_out_s.lock(pipe=tla.pipes.MTE3)
    gm_chunk = _matrix_tensor(
        ws.ptr + ws_base + slot * slot_stride + line0 * HEAD_DIM,
        rows_out,
        HEAD_DIM,
        HEAD_DIM,
        1,
        tla.arch.RowMajor,
    )
    tla.copy(gm_chunk, _matrix_view(ub_out, 0, 0, rows_out, HEAD_DIM))
    m_out_s.unlock(pipe=tla.pipes.MTE3)


@tla.jit
def gather_kv_rows_pa_dequant(
    sync,
    bufs,
    ws,
    rec,
    idx,
    token_row,
    width,
    base_line,
    n_rows,
    slot,
    slot_stride,
    ws_base,
    block_table,
    bt_seq,
    bt_max,
    pa_block_size,
    pa_stride,
    is_cmp,
    start_row,
):
    require_configured("gather_kv_rows_pa_dequant")
    if _TRACE_STAGE:
        require_share("gather_kv_rows_pa_dequant")
    rec_stride_rows = pa_stride // REC_BYTES
    rec_dtype = rec.ptr.dtype
    with tla.vector():
        my_start, my_rows = _gather_partition(n_rows)
        rec_ptr = tla.recast_ptr(bufs.ub_kv0, dtype=rec_dtype)
        ub_rec = _matrix_tensor(rec_ptr, REC_ROWS, REC_BYTES, REC_BYTES, 1, tla.arch.RowMajor)
        ub_rec_bf = _matrix_tensor(
            tla.recast_ptr(bufs.ub_kv0, dtype=tla.BFloat16),
            REC_ROWS,
            REC_BYTES // 2,
            REC_BYTES // 2,
            1,
            tla.arch.RowMajor,
        )
        ub_out = _matrix_tensor(bufs.ub_kv1, REC_ROWS, HEAD_DIM, HEAD_DIM, 1, tla.arch.RowMajor)
        ub_rec_1 = _matrix_tensor(
            rec_ptr + tla.Int64(REC_ROWS * REC_BYTES),
            REC_ROWS,
            REC_BYTES,
            REC_BYTES,
            1,
            tla.arch.RowMajor,
        )
        ub_rec_bf_1 = _matrix_tensor(
            tla.recast_ptr(bufs.ub_kv0, dtype=tla.BFloat16) + tla.Int64(REC_ROWS * (REC_BYTES // 2)),
            REC_ROWS,
            REC_BYTES // 2,
            REC_BYTES // 2,
            1,
            tla.arch.RowMajor,
        )
        ub_out_1 = _matrix_tensor(
            bufs.ub_kv1 + REC_ROWS * HEAD_DIM,
            REC_ROWS,
            HEAD_DIM,
            HEAD_DIM,
            1,
            tla.arch.RowMajor,
        )
        n_chunks = (my_rows + REC_ROWS - 1) // REC_ROWS
        n_pairs = (n_chunks + 1) // 2
        pair_zero = tla.Int64(0)
        pair_one = tla.Int64(1)
        pair_hi = tla.Int64(PAIR_DELTA_LIMIT)
        for pp in tla.range(n_pairs):
            c0 = pp + pp
            _rec_chunk(
                ws,
                rec,
                idx,
                token_row,
                width,
                base_line,
                n_rows,
                block_table,
                bt_seq,
                bt_max,
                pa_block_size,
                rec_stride_rows,
                is_cmp,
                start_row,
                pair_zero,
                pair_one,
                pair_hi,
                my_start,
                my_rows,
                c0,
                slot,
                slot_stride,
                ws_base,
                ub_rec,
                ub_rec_bf,
                ub_out,
                sync.m_dq_rec0,
                sync.m_dq_out0,
            )
            c1 = c0 + 1
            if c1 < n_chunks:
                _rec_chunk(
                    ws,
                    rec,
                    idx,
                    token_row,
                    width,
                    base_line,
                    n_rows,
                    block_table,
                    bt_seq,
                    bt_max,
                    pa_block_size,
                    rec_stride_rows,
                    is_cmp,
                    start_row,
                    pair_zero,
                    pair_one,
                    pair_hi,
                    my_start,
                    my_rows,
                    c1,
                    slot,
                    slot_stride,
                    ws_base,
                    ub_rec_1,
                    ub_rec_bf_1,
                    ub_out_1,
                    sync.m_dq_rec1,
                    sync.m_dq_out1,
                )
        _set_both_aiv(sync.kv_stage_ready, tla.pipes.MTE3)


@tla.jit
def gather_kv_rows_ring(
    sync,
    bufs,
    ws,
    kv_tensor,
    idx,
    token_row,
    idx_width,
    row_base,
    base_line,
    n_rows,
    slot,
    slot_stride,
    idx_slot,
    ws_base=0,
):
    require_configured("gather_kv_rows_ring")
    if _TRACE_STAGE:
        require_share("gather_kv_rows_ring")
    with tla.vector():
        my_start, my_rows = _gather_partition(n_rows)
        n_chunks = (my_rows + KV_UNIT - 1) // KV_UNIT
        a0_abs = token_row * idx_width + base_line + my_start
        rem = a0_abs - a0_abs // 8 * 8
        a0 = a0_abs - rem
        cover = n_chunks * KV_UNIT
        if cover > my_rows:
            cover = my_rows
        cover = (cover + 7) // 8 * 8
        room = idx_width - (base_line + my_start)
        if cover > room:
            cover = room
        need = rem + cover
        if n_chunks > 0:
            if idx_slot == 0:
                tla.wait_flag(sync.idx_s2m0)
            else:
                tla.wait_flag(sync.idx_s2m1)
            tla.copy(
                _vector_view(
                    _vector_tensor(
                        bufs.ub_idx_ring + idx_slot * IDX_RING_STRIDE,
                        IDX_RING_STRIDE,
                        1,
                    ),
                    0,
                    need,
                ),
                _vector_tensor(idx.ptr + a0, need, 1),
            )
            if idx_slot == 0:
                _signal_pipe(sync.idx_m2s0)
            else:
                _signal_pipe(sync.idx_m2s1)
        ring_t = _vector_tensor(bufs.ub_idx_ring, IDX_RING_SLOTS * IDX_RING_STRIDE, 1)
        ring_o = idx_slot * IDX_RING_STRIDE + rem - my_start
        last_row = my_start + cover - 1
        if last_row > n_rows - 1:
            last_row = n_rows - 1
        for c in tla.range(n_chunks):
            line0 = my_start + c * KV_UNIT
            rows_out = my_rows - c * KV_UNIT
            if rows_out > KV_UNIT:
                rows_out = tla.as_numeric(KV_UNIT)
            if rows_out < 0:
                rows_out = tla.as_numeric(0)
            if c % 2 == 0:
                _stage_ring_kv_chunk(
                    bufs.ub_kv0,
                    sync.kv_mte3_mte2_0,
                    sync.kv_mte2_mte3_0,
                    rows_out,
                    last_row,
                    ring_t,
                    line0,
                    ring_o,
                    ws_base,
                    slot,
                    slot_stride,
                    n_rows,
                    ws,
                    kv_tensor,
                    row_base,
                )
            else:
                _stage_ring_kv_chunk(
                    bufs.ub_kv1,
                    sync.kv_mte3_mte2_1,
                    sync.kv_mte2_mte3_1,
                    rows_out,
                    last_row,
                    ring_t,
                    line0,
                    ring_o,
                    ws_base,
                    slot,
                    slot_stride,
                    n_rows,
                    ws,
                    kv_tensor,
                    row_base,
                )
        if n_chunks > 0:
            if idx_slot == 0:
                tla.set_flag(sync.idx_s2m0)
            else:
                tla.set_flag(sync.idx_s2m1)
        _set_both_aiv(sync.kv_stage_ready, tla.pipes.MTE3)


KV_STAGE_STRIDE = KV_BLOCK * 512
WS_BLOCKS = 32
CSA_PRELOAD_NUM = 3
_DECODE_VECTOR_BARRIER_SOURCE = r"""
#include "kernel_operator.h"

constexpr AscendC::SyncAllConfig decode_exchange = {PIPE_MTE3, PIPE_MTE2};

extern "C" {
[aicore] __attribute__((always_inline)) void decode_vector_barrier() {
    AscendC::SyncAll<true, decode_exchange>();
}
}
"""


@tla.extern(source=_DECODE_VECTOR_BARRIER_SOURCE, name="decode_vector_barrier")
def _decode_vector_barrier() -> None: ...


@tla.jit
def _publish_decode_partition(sync, bufs, partial, partial_stats, pair, rows, slot, nonempty):
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        head_base = (pair * 2 + sub) * rows
        shape = _matrix_layout(rows, HEAD_DIM, HEAD_DIM, 1)
        stat_layout = _vector_layout(rows, 1)
        gm_o = tla.make_tensor(partial.ptr + head_base * HEAD_DIM, shape)
        gm_m = tla.make_tensor(partial_stats.ptr + 2 * head_base, stat_layout)
        gm_z = tla.make_tensor(partial_stats.ptr + 2 * head_base + rows, stat_layout)
        local_o = tla.make_tensor(bufs.ub_o, shape)
        local_m = _max(bufs, rows, slot)
        local_z = _sum(bufs, rows, slot)
        if not nonempty:
            with tla.vec.func(mode="simd"):
                mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                active, _ = tla.update_mask(rows, dtype=tla.Float32)
                zero = tla.full(0.0, dtype=tla.Float32)
                local_m.store(tla.full(MIN_F, dtype=tla.Float32), mask=active)
                local_z.store(zero, mask=active)
                for r in tla.range(rows):
                    for v in tla.range(HEAD_DIM // VL):
                        _matrix_view(local_o, r, v, 1, VL).store(zero, mask=mask)
        _signal_pipe(sync.lse_v_mte3)
        tla.copy(gm_o, local_o)
        tla.copy(gm_m, local_m)
        tla.copy(gm_z, local_z)


@tla.jit
def _merge_decode_partition(sync, bufs, partial, partial_stats, out, lse, pair, task, rows, slot, has_lse, dtype):
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        head_base = (pair * 2 + sub) * rows
        shape = _matrix_layout(rows, HEAD_DIM, HEAD_DIM, 1)
        stat_layout = _vector_layout(rows, 1)
        remote_o = tla.make_tensor(bufs.ub_otmp_full, shape)
        remote_m = tla.make_tensor(bufs.ub_init_lse, stat_layout)
        remote_z = tla.make_tensor(bufs.ub_init_lse + rows, stat_layout)
        both_stats = _vector_layout(2 * rows, 1)
        gm_o = tla.make_tensor(partial.ptr + head_base * HEAD_DIM, shape)
        pv_consumed = tla.flag("decode_local_pv_consumed", tla.pipes.VECTOR, tla.pipes.MTE2, id=0)
        _signal_pipe(pv_consumed)
        tla.copy(remote_o, gm_o)
        tla.copy(
            tla.make_tensor(bufs.ub_init_lse, both_stats),
            tla.make_tensor(partial_stats.ptr + 2 * head_base, both_stats),
        )
        _signal_pipe(sync.phy_m2v)
        local_o = tla.make_tensor(bufs.ub_o, shape)
        local_m = _max(bufs, rows, slot)
        local_z = _sum(bufs, rows, slot)
        answer = tla.make_tensor(bufs.ub_o16, shape)
        log_z = _dm(bufs, rows, slot)
        with tla.vec.func(mode="simd"):
            mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            mask_out = tla.create_mask(pattern=tla.mask.ALL, dtype=dtype)
            brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
            cast = _cast_slot(tla.params.RegSlot.ZERO)
            pack = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
            active, _ = tla.update_mask(rows, dtype=tla.Float32)
            m0 = local_m.load()
            m1 = remote_m.load()
            z0 = local_z.load()
            z1 = remote_z.load()
            mx = tla.max(m0, m1, mask=active)
            e0 = tla.exp(tla.sub(m0, mx, mask=active), mask=active)
            e1 = tla.exp(tla.sub(m1, mx, mask=active), mask=active)
            den = tla.add(tla.mul(z0, e0, mask=active), tla.mul(z1, e1, mask=active), mask=active)
            remote_m.store(tla.div(e0, den, mask=active), mask=active)
            remote_z.store(tla.div(e1, den, mask=active), mask=active)
            if has_lse:
                log_z.store(tla.add(tla.log(den, mask=active), mx, mask=active), mask=active)
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
            for r in tla.range(rows):
                w0 = _vector_view(remote_m, r, 1).load(params=brc)
                w1 = _vector_view(remote_z, r, 1).load(params=brc)
                for v in tla.range(HEAD_DIM // VL):
                    where = tla.make_coord(r, v)
                    a = tla.tile_view(local_o, tla.make_shape(1, VL), where).load()
                    b = tla.tile_view(remote_o, tla.make_shape(1, VL), where).load()
                    value = tla.add(tla.mul(a, w0, mask=mask), tla.mul(b, w1, mask=mask), mask=mask)
                    tla.tile_view(answer, tla.make_shape(1, VL), where).store(
                        value.to(dtype, cast, mask=mask), pack, mask=mask_out
                    )
        _signal_pipe(sync.lse_v_mte3)
        row = task * 2 * rows + sub * rows
        tla.copy(tla.make_tensor(out.ptr + row * HEAD_DIM, shape), answer)
        if has_lse:
            tla.copy(tla.make_tensor(lse.ptr + row, stat_layout), log_z)


@tla.jit
def _csa_prefetch_q_half(sync, bufs, q, task, slot, finish: tla.Constexpr[bool], q_prefix_free=None):
    with tla.cube():
        if finish:
            tla.wait_flag(sync.q_l0a_free)
        elif q_prefix_free is not None:
            tla.wait_flag(q_prefix_free)
        dtype = q.ptr.dtype
        column = Q_HALF if finish else 0
        gm = _matrix_tensor(
            q.ptr + task * Q_ROWS * HEAD_DIM + column,
            Q_ROWS,
            Q_HALF,
            HEAD_DIM,
            1,
            tla.arch.RowMajor,
        )
        target = l1_q_tensor(_q_slot_ptr(bufs, slot), dtype, Q_ROWS)
        tla.copy(target, gm, cache_policy=tla.params.CachePolicy.DISABLE)
        if finish:
            tla.set_flag(sync.q_l1_ready)


@tla.jit
def _csa_load_full_ori(sync, bufs, kv, bt, start, slot, dtype, bs, stride):
    with tla.cube():
        _k_slot_wait(sync, slot)
        dst = l1_k_tensor(_k_slot_ptr(bufs, slot), dtype)
        length = KV_BLOCK
        copied = tla.as_numeric(0)
        for _ in (0, 1):
            if copied < length:
                pos = start + copied
                page = pos // bs
                within = pos % bs
                real = bt[page]
                real = real if real >= 0 else 0
                remaining = length - copied
                count = bs - within
                count = count if count < remaining else remaining
                shape = tla.make_shape(HEAD_DIM, count)
                gm = tla.make_tensor(
                    kv.ptr + real * stride + within * HEAD_DIM,
                    tla.make_layout(
                        shape,
                        tla.make_stride(1, HEAD_DIM),
                        layoutTag=tla.arch.ColumnMajor,
                    ),
                )
                tla.copy(tla.get_tile(dst, tla.make_coord(0, copied), shape), gm)
                copied = copied + count
        _k_slot_ready_set(sync, slot)


_CSA_COPY_K_COLUMNS_SOURCE = r"""
#include "kernel_operator.h"

extern "C" [aicore] __attribute__((always_inline)) void csa_copy_k_columns(
    uint64_t dst, uint64_t src, int32_t keys, int32_t width) {
    constexpr uint64_t pitch = 128;
    constexpr uint64_t row_bytes = 512 * 2;
    set_mte2_nz_para((pitch << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_nd2nz(reinterpret_cast<__cbuf__ half *>(dst),
        reinterpret_cast<__gm__ half *>(src), 0, row_bytes, 0, keys, width, 0, false);
}
"""


@tla.extern(source=_CSA_COPY_K_COLUMNS_SOURCE, name="csa_copy_k_columns")
def _csa_copy_k_columns(
    dst: tla.Pointer[tla.Float16, tla.AddressSpace.l1],
    src: tla.Pointer[tla.Float16, tla.AddressSpace.gm],
    keys: tla.Int32,
    width: tla.Int32,
) -> None: ...


@tla.jit
def _csa_load_k_head_halves(
    sync,
    bufs,
    gm,
    count,
    slot,
    dtype,
    phase0,
    phase1,
    phase0_free,
    prefix: tla.Constexpr[int] = 384,
    split_columns: tla.Constexpr[bool] = False,
    split_prefix: tla.Constexpr[bool] = False,
):
    with tla.cube():
        _k_slot_wait(sync, slot)
        k_base = tla.recast_ptr(_k_slot_ptr(bufs, slot), dtype=tla.Float16)
        gm_base = tla.recast_ptr(gm, dtype=tla.Float16)
        parts = (
            (0, D_CHUNK),
            (D_CHUNK, D_CHUNK),
            (2 * D_CHUNK, D_CHUNK),
            (3 * D_CHUNK, D_CHUNK),
        )
        prefix_parts = (
            (0, D_CHUNK),
            (D_CHUNK, prefix - D_CHUNK),
            (prefix, HEAD_DIM - prefix),
        )
        segments = (
            prefix_parts if split_prefix else parts if split_columns else ((0, prefix), (prefix, HEAD_DIM - prefix))
        )
        for pos, width in segments:
            _csa_copy_k_columns(k_base + pos * KV_BLOCK, gm_base + pos, count, tla.as_numeric(width))
            prefix_ready = pos + width == prefix if split_columns or split_prefix else pos == 0
            if prefix_ready:
                if slot == 1:
                    tla.set_flag(phase1)
                else:
                    tla.wait_flag(phase0_free)
                    tla.set_flag(phase0)
        _k_slot_ready_set(sync, slot)


_CSA_COPY_PRIVATE_K_SOURCE = r"""
#include "kernel_operator.h"

extern "C" [aicore] __attribute__((always_inline)) void csa_copy_private_k(uint64_t dst, uint64_t src) {
    constexpr uint64_t keys = 16;
    constexpr uint64_t row_bytes = 512 * 2;
    set_mte2_nz_para((keys << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_nd2nz(reinterpret_cast<__cbuf__ half*>(dst),
        reinterpret_cast<__gm__ half*>(src), 0, row_bytes, 0, keys, 512, 0, false);
}
"""


@tla.extern(source=_CSA_COPY_PRIVATE_K_SOURCE, name="csa_copy_private_k")
def _csa_copy_private_k(
    dst: tla.Pointer[tla.Float16, tla.AddressSpace.l1],
    src: tla.Pointer[tla.Float16, tla.AddressSpace.gm],
) -> None: ...


@tla.jit
def _csa_load_pair_private_rows(sync, bufs, gm, slot, ready):
    with tla.cube():
        _k_slot_wait(sync, slot)
        _wait_both_aiv(sync.kv_stage_ready, tla.pipes.MTE2)
        dst = _k_slot_ptr(bufs, slot) + 3 * Q_ROWS * D_CHUNK
        _csa_copy_private_k(
            tla.recast_ptr(dst, dtype=tla.Float16),
            tla.recast_ptr(gm, dtype=tla.Float16),
        )
        tla.set_flag(ready)


@tla.jit
def _csa_load_staged_rows(
    sync,
    bufs,
    gm,
    count,
    slot,
    phase0,
    phase1,
    phase0_free,
    first_ready,
    alignment: tla.Constexpr[int],
):
    with tla.cube():
        _k_slot_wait(sync, slot)
        dst = tla.recast_ptr(_k_slot_ptr(bufs, slot), dtype=tla.Float16)
        src = tla.recast_ptr(gm, dtype=tla.Float16)
        prefix = HEAD_DIM // 2
        half = ((count + 1) // 2 + (alignment - 1)) // alignment * alignment
        chunk = 2 * KV_UNIT
        _wait_both_aiv(first_ready, tla.pipes.MTE2)
        for sub in tla.range_constexpr(2):
            start = sub * half
            rows = half if sub == 0 else count - half
            first = rows if rows < chunk else chunk
            if first > 0:
                _csa_copy_k_columns(
                    dst + start * 16,
                    src + start * HEAD_DIM,
                    first,
                    tla.as_numeric(prefix),
                )
        _wait_both_aiv(sync.kv_stage_ready, tla.pipes.MTE2)
        for sub in tla.range_constexpr(2):
            start = sub * half + chunk
            rows = (half if sub == 0 else count - half) - chunk
            if rows > 0:
                _csa_copy_k_columns(
                    dst + start * 16,
                    src + start * HEAD_DIM,
                    rows,
                    tla.as_numeric(prefix),
                )
        if slot == 1:
            tla.set_flag(phase1)
        else:
            tla.wait_flag(phase0_free)
            tla.set_flag(phase0)
        _csa_copy_k_columns(
            dst + prefix * KV_BLOCK,
            src + prefix,
            count,
            tla.as_numeric(HEAD_DIM - prefix),
        )
        _k_slot_ready_set(sync, slot)


@tla.jit
def _csa_copy_cyclic_ori(
    l1,
    kv,
    bt,
    begin,
    end,
    bs,
    stride,
    head_begin: tla.Constexpr[int],
    head_width: tla.Constexpr[int],
    dst_head: tla.Constexpr[int],
):
    pos = begin
    for _ in (0, 1):
        if pos < end:
            offset = pos % KV_BLOCK
            page = pos // bs
            in_page = pos % bs
            physical = bt[page]
            physical = physical if physical >= 0 else 0
            remaining = end - pos
            capacity = KV_BLOCK - offset
            count = remaining if remaining < capacity else capacity
            shape = tla.make_shape(head_width, count)
            gm_ptr = kv.ptr + physical * stride + in_page * HEAD_DIM + head_begin
            gm = tla.make_tensor(
                gm_ptr,
                tla.make_layout(shape, tla.make_stride(1, HEAD_DIM), layoutTag=tla.arch.ColumnMajor),
            )
            tla.copy(tla.get_tile(l1, tla.make_coord(dst_head, offset), shape), gm)
            pos = pos + count


@tla.jit
def _csa_load_alias_query(sync, bufs, query, task, slot, rows, borrow: tla.Constexpr[bool]):
    if tla.const_expr(borrow):
        # The prior query has copied all three aliased panels before releasing Q2.
        tla.wait_flag(sync.q_l0a_free)
    panel = Q_ROWS * D_CHUNK
    alias = _k_slot_ptr(bufs, slot)
    gm = _matrix_tensor(query.ptr + task * rows * HEAD_DIM, rows, Q_HALF, HEAD_DIM, 1, tla.arch.RowMajor)
    tla.copy(
        l1_q_tensor(alias, query.ptr.dtype, rows),
        gm,
        cache_policy=tla.params.CachePolicy.DISABLE,
    )
    _copy_csa_query_panel(alias + 2 * panel, query, task, 3 * D_CHUNK, rows, False)
    if tla.const_expr(not borrow):
        tla.wait_flag(sync.q_l0a_free)
    _copy_csa_query_panel(bufs.l1_q, query, task, Q_HALF, rows, False)
    tla.set_flag(sync.q_l1_ready)


@tla.jit
def _csa_load_original_with_borrowed_query(
    sync,
    bufs,
    kv,
    bt,
    start,
    slot,
    bs,
    stride,
    q,
    task,
    rows,
    query_slot,
):
    with tla.cube():
        _k_slot_wait(sync, slot)
        dest = l1_k_tensor(_k_slot_ptr(bufs, slot), q.ptr.dtype)
        _csa_copy_cyclic_ori(dest, kv, bt, start, start + KV_BLOCK, bs, stride, 0, HEAD_DIM, 0)
        _k_slot_ready_set(sync, slot)
        _csa_load_alias_query(sync, bufs, q, task, query_slot, rows, True)


@tla.jit
def _csa_load_cyclic_ori(
    sync,
    bufs,
    kv,
    bt,
    start,
    previous_end,
    slot,
    dtype,
    bs,
    stride,
    ori_free,
    active_head: tla.Constexpr[int] = D_CHUNK,
    query_panels=None,
    reserved_slot=False,
):
    with tla.cube():
        end = start + KV_BLOCK
        loaded = previous_end if previous_end > start else start
        dst = l1_k_tensor(_k_slot_ptr(bufs, slot), dtype)
        rolling = tla.make_tensor(
            bufs.l1_ori,
            tla.make_layout_with_tag((active_head, KV_BLOCK), dtype, tla.arch.nZ),
        )
        if not reserved_slot:
            _k_slot_wait(sync, slot)
        if tla.const_expr(query_panels is not None):
            query, task, rows, preloaded = query_panels
            if not preloaded:
                _csa_load_alias_query(sync, bufs, query, task, slot, rows, False)
        tla.wait_flag(ori_free)
        _csa_copy_cyclic_ori(rolling, kv, bt, loaded, end, bs, stride, 0, active_head, 0)
        _csa_copy_cyclic_ori(
            dst,
            kv,
            bt,
            start,
            end,
            bs,
            stride,
            active_head,
            HEAD_DIM - active_head,
            active_head,
        )
        _k_slot_ready_set(sync, slot)


@tla.jit
def _csa_blocked_query(
    step,
    task0,
    warm_steps,
    paired_prefix,
    pair_chunk,
    stripe_pairs,
    complete,
    tail_start,
):
    position = step - warm_steps
    group = position // (2 * pair_chunk)
    within = position - group * (2 * pair_chunk)
    first_pair = group * stripe_pairs + task0 * pair_chunk
    if group == complete:
        first_pair = tail_start
    task = paired_prefix + 2 * first_pair + within
    if paired_prefix and step == 0:
        task = task0
    return task


@tla.jit
def _csa_cache_initial_stats(sync, bufs, sinks, rows, has_sinks: tla.Constexpr[int]):
    _swa_cache_sinks(sync, bufs, sinks, rows, has_sinks)
    with tla.vector():
        base = _stats(bufs.ub_sum + 2 * rows, VL)
        with tla.vec.func(mode="simd"):
            start = tla.full(1.0 if has_sinks else 0.0, dtype=tla.Float32)
            base.store(start)
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


_DECODE_RANGE_READ_AIC = r"""
#include "kernel_operator.h"
extern "C" [aicore] __attribute__((always_inline)) void refresh_decode_guard_aic(uint64_t base) {
    auto* address = reinterpret_cast<__gm__ float*>(base);
    AscendC::GlobalTensor<float> cell;
    cell.SetGlobalBuffer(address, 16);
    AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(cell);
}
"""
_DECODE_RANGE_READ_AIV = _DECODE_RANGE_READ_AIC.replace("refresh_decode_guard_aic", "refresh_decode_guard_aiv")


@tla.extern(source=_DECODE_RANGE_READ_AIC, name="refresh_decode_guard_aic")
def _refresh_decode_guard_aic(
    addr: tla.Pointer[tla.Float32, tla.AddressSpace.gm],
) -> None: ...


@tla.extern(source=_DECODE_RANGE_READ_AIV, name="refresh_decode_guard_aiv")
def _refresh_decode_guard_aiv(
    addr: tla.Pointer[tla.Float32, tla.AddressSpace.gm],
) -> None: ...


@tla.jit
def _store_decode_guard(guard, shared, from_vector):
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        view = _vector_layout(8, 1)
        out = tla.recast_ptr(shared + 8 * sub, dtype=tla.Int32)
        ready = tla.flag("decode_guard_stored", tla.pipes.VECTOR, tla.pipes.MTE3, id=7)
        _signal_pipe(ready)
        tla.copy(tla.make_tensor(out, view), tla.make_tensor(guard, view))
        _set_both_aiv(from_vector, tla.pipes.MTE3)


@tla.jit
def _wait_decode_guard(shared, from_vector, to_vector):
    with tla.cube():
        _wait_both_aiv(from_vector, tla.pipes.SCALAR)
        _refresh_decode_guard_aic(shared)
        _set_both_aiv(to_vector, tla.pipes.SCALAR)
    with tla.vector():
        _wait_both_aiv(to_vector, tla.pipes.SCALAR)
        _refresh_decode_guard_aiv(shared)


@tla.jit
def _csa_init_fixed_decode(sync, bufs, sinks, rows, slot, has_sinks, guard):
    with tla.vector():
        if has_sinks:
            head = tla.arch.sub_block_idx() * rows
            layout = _vector_layout(rows, 1)
            tla.copy(
                tla.make_tensor(bufs.ub_sink, layout),
                tla.make_tensor(sinks.ptr + head, layout),
            )
            _signal_pipe(sync.phy_m2v)
        _csa_fixed_init(
            bufs.ub_sink,
            _sum(bufs, rows, slot).ptr,
            _max(bufs, rows, slot).ptr,
            has_sinks.to(tla.Int32),
            guard,
        )


@tla.jit
def _csa_decode_fixed_vec1(
    sync,
    bufs,
    scale,
    count,
    slot,
    previous_slot,
    guard,
    single_score: tla.Constexpr[bool] = False,
):
    with tla.vector():
        rows = Q_ROWS // 2
        sub = tla.arch.sub_block_idx()
        score = _ub_s(bufs, rows, 0 if single_score else slot)
        prob = _ub_p(bufs, rows)
        maximum = _max(bufs, rows, slot)
        total = _sum(bufs, rows, slot)
        previous = _sum(bufs, rows, previous_slot)
        _wait_both_aiv(sync.s_ready, tla.pipes.VECTOR)
        sync.m_p.lock(pipe=tla.pipes.VECTOR)
        _csa_fixed_exp(
            score.ptr,
            prob.ptr,
            previous.ptr,
            total.ptr,
            maximum.ptr,
            count,
            scale,
            guard,
        )
        _set_both_aiv(sync.s_free, tla.pipes.VECTOR)
        target = l1_p_tensor(bufs.l1_p + slot * Q_ROWS * KV_BLOCK, tla.BFloat16, Q_ROWS)
        target_half = _matrix_view(target, sub, 0, rows, KV_BLOCK)
        sync.m_p.unlock(pipe=tla.pipes.VECTOR)
        sync.m_p.lock(pipe=tla.pipes.MTE3)
        _signal_pipe(sync.p_data_ready)
        tla.copy(target_half, prob)
        sync.m_p.unlock(pipe=tla.pipes.MTE3)
        _set_both_aiv(sync.p_ready, tla.pipes.MTE3)


@tla.jit
def _csa_decode_fixed_pv(
    sync,
    bufs,
    seg: tla.Constexpr[int],
    k_slot,
    p_slot,
    width,
    first,
    compact: tla.Constexpr[bool] = False,
    key_columns: tla.Constexpr[int] = HEAD_DIM,
    swap_l0: tla.Constexpr[bool] = False,
):
    with tla.cube():
        dtype = tla.BFloat16
        m = Q_ROWS
        probs = l1_p_tensor(bufs.l1_p + p_slot * Q_ROWS * KV_BLOCK, dtype, m)
        p_slice = _matrix_view(probs, 0, 0, m, width)
        v_base = _k_slot_ptr(bufs, k_slot, key_columns) + seg * KV_BLOCK * D_CHUNK
        values = l1_v_seg_tensor(v_base, dtype)
        v_slice = _matrix_view(values, 0, 0, width, D_CHUNK)
        bank = (seg + int(swap_l0)) % 2
        a = bufs.l0a0 if bank == 0 else bufs.l0a1
        b = bufs.l0b0 if bank == 0 else bufs.l0b1
        free = sync.ab_free0 if bank == 0 else sync.ab_free1
        ready = sync.ab_ready0 if bank == 0 else sync.ab_ready1
        p_l0 = tla.make_tensor_like(a, p_slice)
        v_l0 = tla.make_tensor_like(b, v_slice)
        if compact:
            v_l0 = tla.make_tensor(b, tla.make_layout_with_tag((width, D_CHUNK), dtype, tla.arch.nZ))
        output = tla.make_tensor(
            bufs.l0c_o + seg * m * D_CHUNK,
            tla.make_layout_with_tag((m, D_CHUNK), tla.Float32, tla.arch.L0Clayout),
        )
        if seg == 0:
            if first:
                tla.wait_flag(sync.o_fix_done0)
        tla.wait_flag(free)
        if seg == 0:
            tla.copy(v_l0, v_slice)
            _wait_both_aiv(sync.p_ready, tla.pipes.MTE1)
            tla.copy(p_l0, p_slice)
        else:
            if seg == 1:
                tla.copy(p_l0, p_slice)
            tla.copy(v_l0, v_slice)
        _signal_pipe(ready)
        tla.mmad(output, p_l0, v_l0, init_c=first, unit_flag=0)
        tla.set_flag(free)


@tla.jit
def _csa_decode_tiled_pv(
    sync,
    bufs,
    k_slot,
    p_slot,
    key_width,
    first,
    last,
    segment: tla.Constexpr[int],
    two_panels: tla.Constexpr[bool],
):
    with tla.cube():
        dtype = tla.BFloat16
        columns = HEAD_DIM // 2
        panel = KV_BLOCK // 2
        m = Q_ROWS
        probs = l1_p_tensor(bufs.l1_p + p_slot * m * KV_BLOCK, dtype, m)
        if first:
            done = sync.o_fix_done0 if segment == 0 else sync.o_fix_done1
            tla.wait_flag(done)
        v_base = _k_slot_ptr(bufs, k_slot) + segment * KV_BLOCK * columns
        values = tla.make_tensor(v_base, tla.make_layout_with_tag((KV_BLOCK, columns), dtype, tla.arch.zN))
        output = tla.make_tensor(
            bufs.l0c_o + segment * m * columns,
            tla.make_layout_with_tag((m, columns), tla.Float32, tla.arch.L0Clayout),
        )
        for key_panel in tla.range_constexpr(2 if two_panels else 1):
            width = panel if two_panels and key_panel == 0 else key_width - key_panel * panel
            p_src = _matrix_tile(probs, 0, key_panel * panel, m, width)
            v_src = _matrix_tile(values, key_panel * panel, 0, width, columns)
            bank = key_panel if two_panels else segment
            # Both P panels fit below the resident Q prefix in L0A0.
            # The low half of L0A1 holds the last Q panel.
            a = bufs.l0a0 + bank * m * panel
            b = bufs.l0b0 if bank == 0 else bufs.l0b1
            free = sync.ab_free0 if bank == 0 else sync.ab_free1
            ready = sync.ab_ready0 if bank == 0 else sync.ab_ready1
            p_l0 = tla.make_tensor(a, tla.make_layout_with_tag((m, width), dtype, tla.arch.zN))
            v_l0 = tla.make_tensor(b, tla.make_layout_with_tag((width, columns), dtype, tla.arch.nZ))
            tla.wait_flag(free)
            tla.copy(v_l0, v_src)
            if segment == 0 and key_panel == 0:
                _wait_both_aiv(sync.p_ready, tla.pipes.MTE1)
            if segment == 0 or not two_panels:
                tla.copy(p_l0, p_src)
            _signal_pipe(ready)
            final_panel = not two_panels or key_panel == 1
            unit = 3 if final_panel and last else 2
            tla.mmad(output, p_l0, v_l0, init_c=first and key_panel == 0, unit_flag=unit)
            tla.set_flag(free)


@tla.jit
def _decode_raw_banks(bufs):
    # The fixed pass accumulates PV in L0C and writes it to ub_o.
    # Its drained input buffers can share ub_otmp_full with the online replay.
    workspace = tla.recast_ptr(bufs.ub_otmp_full, dtype=tla.UInt8)
    chunk_bytes = 32 * REC_BYTES
    return (
        workspace,
        workspace + chunk_bytes,
        workspace + 2 * chunk_bytes,
        workspace + 3 * chunk_bytes,
    )


@tla.jit
def _prefetch_decode_half(
    sync,
    bufs,
    kv,
    indices,
    table,
    page,
    offset,
    leaf,
    valid,
    sparse,
    left,
    right,
    slot_lock,
):
    half = (valid + 15) // 16 * 8
    first = tla.arch.sub_block_idx() * half
    count = valid - first
    count = count if count < half else half
    count = count if count > 0 else 0
    source = tla.recast_ptr(kv.ptr, dtype=tla.UInt8)
    slot_lock.lock(pipe=tla.pipes.MTE2)
    if sparse:
        if count > 0:
            view = _vector_layout((count + 7) // 8 * 8, 1)
            src = tla.make_tensor(indices.ptr + offset + first, view)
            tla.copy(tla.make_tensor(bufs.ub_phy_idx, view), src)
            _signal_pipe(sync.idx_m2s0)
            count0 = count if count < 32 else 32
            _gather_fp8_run_or_pairs(left, source, bufs.ub_phy_idx, table, count0, page, 32)
            if count > 32:
                _gather_fp8_run_or_pairs(right, source, bufs.ub_phy_idx + 32, table, count - 32, page, 32)
    else:
        rows0 = count if count < 32 else 32
        _single_query_load_records(left, source, table, leaf + first, rows0, page)
        if count > 32:
            _single_query_load_records(right, source, table, leaf + first + 32, count - 32, page)
    slot_lock.unlock(pipe=tla.pipes.MTE2)


@tla.jit
def _prefetch_decode_tile(
    sync,
    bufs,
    banks,
    kv,
    idx,
    idx0,
    bt,
    seq,
    table_width,
    page,
    leaf,
    valid,
    sparse,
    bank,
):
    with tla.vector():
        table = bt.ptr + seq * table_width
        if bank == 0:
            _prefetch_decode_half(
                sync,
                bufs,
                kv,
                idx,
                table,
                page,
                idx0,
                leaf,
                valid,
                sparse,
                banks[0],
                banks[1],
                sync.m_dq_rec0,
            )
        else:
            _prefetch_decode_half(
                sync,
                bufs,
                kv,
                idx,
                table,
                page,
                idx0,
                leaf,
                valid,
                sparse,
                banks[2],
                banks[3],
                sync.m_dq_rec1,
            )


@tla.jit
def _insert_prefetched_decode_tile(sync, bufs, valid, slot, record, slot_lock, prefix_ready):
    half = (valid + 15) // 16 * 8
    first = tla.arch.sub_block_idx() * half
    target = _k_slot_ptr(bufs, slot)
    count = _clamp_row_count(valid - first, half)
    head = tla.recast_ptr(bufs.ub_kv1, dtype=tla.UInt16)
    head_lock = sync.m_dq_out0
    slot_lock.lock(pipe=tla.pipes.VECTOR)
    head_lock.lock(pipe=tla.pipes.VECTOR)
    _pack_decode_k_prefix(head, record, count)
    head_lock.unlock(pipe=tla.pipes.VECTOR)
    head_lock.lock(pipe=tla.pipes.MTE3)
    _wait_both_aiv(sync.kv_l1_free, tla.pipes.MTE3)
    l1_prefix = tla.recast_ptr(target + first * 16, dtype=tla.UInt16)
    _single_query_insert_nz(l1_prefix, head, half, KV_BLOCK, 65, _DECODE_K_PREFIX)
    head_lock.unlock(pipe=tla.pipes.MTE3)
    _set_both_aiv(prefix_ready, tla.pipes.MTE3)
    for chunk in tla.range_constexpr(2):
        offset = chunk * 32
        rows = _clamp_row_count(half - offset, 32)
        if rows > 0:
            live = _clamp_row_count(count - offset, rows)
            dst = tla.recast_ptr(bufs.ub_o16 if chunk == 0 else bufs.ub_kv1, dtype=tla.UInt16)
            lock = sync.m_o16 if chunk == 0 else sync.m_dq_out0
            lock.lock(pipe=tla.pipes.VECTOR)
            _pack_decode_k_suffix(dst, record + offset * REC_BYTES, live)
            lock.unlock(pipe=tla.pipes.VECTOR)
            lock.lock(pipe=tla.pipes.MTE3)
            l1 = tla.recast_ptr(
                target + _DECODE_K_PREFIX * KV_BLOCK + (first + offset) * 16,
                dtype=tla.UInt16,
            )
            _single_query_insert_nz(l1, dst, rows, KV_BLOCK, 33, HEAD_DIM - _DECODE_K_PREFIX)
            lock.unlock(pipe=tla.pipes.MTE3)
    slot_lock.unlock(pipe=tla.pipes.VECTOR)
    _set_both_aiv(sync.kv_stage_ready, tla.pipes.MTE3)


@tla.jit
def _pack_prefetched_decode_tile(sync, bufs, banks, valid, slot, bank, ready):
    with tla.vector():
        if bank == 0:
            _insert_prefetched_decode_tile(sync, bufs, valid, slot, banks[0], sync.m_dq_rec0, ready)
        else:
            _insert_prefetched_decode_tile(sync, bufs, valid, slot, banks[2], sync.m_dq_rec1, ready)


@tla.jit
def _prefetch_next_decode_input(
    sync,
    bufs,
    banks,
    cmp_kv,
    ori_kv,
    idx,
    cmp_bt,
    ori_bt,
    cu_kv,
    ori_span,
    task,
    next_task,
    before_next,
    i,
    tiles,
    bank,
    seq,
    cmp_count,
    q_span: tla.Constexpr[int],
    idx_width: tla.Constexpr[int],
    uniform_ori: tla.Constexpr[bool],
    cmp_page: tla.Constexpr[int],
    cmp_pages: tla.Constexpr[int],
    ori_page: tla.Constexpr[int],
    ori_pages: tla.Constexpr[int],
):
    if i + 1 < tiles:
        column = i * KV_BLOCK
        count = cmp_count - column
        count = count if count < KV_BLOCK else KV_BLOCK
        _prefetch_decode_tile(
            sync,
            bufs,
            banks,
            cmp_kv,
            idx,
            task * idx_width + column,
            cmp_bt,
            seq,
            cmp_pages,
            cmp_page,
            0,
            count,
            True,
            bank,
        )
    elif before_next:
        # The batched route guarantees a full original window for each query.
        next_seq = next_task // q_span
        next_row = next_task % q_span
        ori_length = ori_span if uniform_ori else cu_kv[next_seq + 1] - cu_kv[next_seq]
        leaf = ori_length - q_span + next_row + 1 - KV_BLOCK
        _prefetch_decode_tile(
            sync,
            bufs,
            banks,
            ori_kv,
            idx,
            0,
            ori_bt,
            next_seq,
            ori_pages,
            ori_page,
            leaf,
            KV_BLOCK,
            False,
            bank,
        )


@tla.jit
def _csa_decode_schedule(
    sync,
    bufs,
    q,
    ori_kv,
    cmp_kv,
    ori_bt,
    cmp_bt,
    idx,
    topk,
    cu_q,
    cu_kv,
    cu_cmp,
    sinks,
    out,
    lse,
    stats,
    scale,
    task0,
    core_count,
    split_cores,
    q_prefix_free,
    guard,
    guard_data,
    guard_written,
    fixed: tla.Constexpr[bool],
    num_seqs: tla.Constexpr[int],
    idx_width: tla.Constexpr[int],
    ori_page: tla.Constexpr[int],
    ori_pages: tla.Constexpr[int],
    cmp_page: tla.Constexpr[int],
    cmp_pages: tla.Constexpr[int],
    has_sinks: tla.Constexpr[int],
    enable_lse: tla.Constexpr[bool],
    q_span: tla.Constexpr[int],
    uniform_ori: tla.Constexpr[bool],
    uniform_cmp: tla.Constexpr[bool],
    batched: tla.Constexpr[bool] = False,
    kv_prefix_ready=None,
    right_free=None,
    right_ready=None,
):
    m = Q_ROWS
    rows = Q_ROWS // 2
    dtype = q.ptr.dtype
    odd = task0 % 2 == 1
    split_query = core_count + task0 // 2
    takes_split = task0 < split_cores if not batched else False
    if tla.const_expr(batched):
        total = num_seqs * q_span
        steps = (total - task0 + core_count - 1) // core_count
    else:
        total = cu_q[num_seqs]
        steps = 2 if takes_split else 1
    bulk = kv_prefix_ready is not None
    input_ahead = fixed and bulk
    raw_banks = _decode_raw_banks(bufs) if input_ahead else None
    ori_span = cu_kv[1] if uniform_ori else 0
    cmp_span = cu_cmp[1] if uniform_cmp else 0
    qk_task = tla.as_numeric(0)
    qk_index = tla.as_numeric(0)
    qk_tiles = tla.as_numeric(1)
    qk_count = tla.as_numeric(0)
    pv_task = tla.as_numeric(0)
    pv_index = tla.as_numeric(0)
    pv_tiles = tla.as_numeric(1)
    pv_count = tla.as_numeric(0)
    done = tla.as_numeric(0)
    local_slot = tla.as_numeric(0)
    has_partial = tla.as_numeric(0)
    for step in tla.range(steps + 1):
        if tla.const_expr(batched):
            task = task0 + step * core_count
        else:
            task = task0 if step == 0 else split_query
        tiles = tla.as_numeric(0)
        seq = tla.as_numeric(0)
        lo = tla.as_numeric(0)
        visible = tla.as_numeric(0)
        ori_tiles = tla.as_numeric(0)
        cmp_count = tla.as_numeric(0)
        cmp_skip = tla.as_numeric(0)
        if step < steps:
            row = task
            q_length = tla.as_numeric(0)
            if q_span:
                seq = task // q_span
                row = task - seq * q_span
                q_length = tla.as_numeric(q_span)
            else:
                for b in static_range(1, num_seqs):
                    if task >= cu_q[b]:
                        seq = tla.as_numeric(b)
                        row = task - cu_q[b]
                q_length = cu_q[seq + 1] - cu_q[seq]
            ori_length = ori_span if uniform_ori else cu_kv[seq + 1] - cu_kv[seq]
            cmp_length = cmp_span if uniform_cmp else cu_cmp[seq + 1] - cu_cmp[seq]
            hi = ori_length - q_length + row + 1
            visible = hi if hi < KV_BLOCK else KV_BLOCK
            lo = hi - visible
            ori_tiles = tla.as_numeric(1)
            count = topk[task]
            count = count if count > 0 else 0
            count = count if count < idx_width else idx_width
            cmp_count = count if count < cmp_length else cmp_length
            if not batched and step == 1:
                key_budget = cmp_count - visible // 2
                left_count = (key_budget + 32) // 64 * 32
                left_count = left_count if left_count > 0 else 0
                left_count = left_count if left_count < cmp_count else cmp_count
                if odd:
                    cmp_skip = left_count
                    cmp_count = cmp_count - left_count
                    ori_tiles = tla.as_numeric(0)
                    has_partial = (cmp_count > 0).to(tla.Int32)
                else:
                    cmp_count = left_count
            tiles = ori_tiles + (cmp_count + KV_BLOCK - 1) // KV_BLOCK
        iterations = 2 if step == steps else tiles
        for i in tla.range(iterations):
            x = done + i
            current_count = tla.as_numeric(0)
            if i < tiles:
                if x == 0:
                    load_q(sync, bufs, q, task, m, dtype)
                slot = x % KV_SLOTS
                if tla.const_expr(input_ahead):
                    current_count = visible
                    if i >= ori_tiles:
                        remaining = cmp_count - (i - ori_tiles) * KV_BLOCK
                        current_count = remaining if remaining < KV_BLOCK else KV_BLOCK
                    bank = x % 2
                    if x == 0:
                        _prefetch_decode_tile(
                            sync,
                            bufs,
                            raw_banks,
                            ori_kv,
                            idx,
                            0,
                            ori_bt,
                            seq,
                            ori_pages,
                            ori_page,
                            lo,
                            visible,
                            False,
                            bank,
                        )
                    _pack_prefetched_decode_tile(
                        sync,
                        bufs,
                        raw_banks,
                        current_count,
                        slot,
                        bank,
                        kv_prefix_ready,
                    )
                    # Publish current K before the next sparse-index DMA can wait on Scalar.
                    _prefetch_next_decode_input(
                        sync,
                        bufs,
                        raw_banks,
                        cmp_kv,
                        ori_kv,
                        idx,
                        cmp_bt,
                        ori_bt,
                        cu_kv,
                        ori_span,
                        task,
                        task + core_count,
                        step + 1 < steps,
                        i,
                        tiles,
                        1 - bank,
                        seq,
                        cmp_count,
                        q_span,
                        idx_width,
                        uniform_ori,
                        cmp_page,
                        cmp_pages,
                        ori_page,
                        ori_pages,
                    )
                else:
                    if i < ori_tiles:
                        current_count = visible
                        gather_decode_kv_to_l1(
                            sync,
                            bufs,
                            ori_kv,
                            idx,
                            0,
                            ori_bt,
                            seq,
                            ori_pages,
                            ori_page,
                            lo,
                            visible,
                            slot,
                            False,
                            chunk_rows=32 if bulk else 16,
                        )
                    else:
                        column = (i - ori_tiles) * KV_BLOCK
                        current_count = cmp_count - column
                        current_count = current_count if current_count < KV_BLOCK else KV_BLOCK
                        gather_decode_kv_to_l1(
                            sync,
                            bufs,
                            cmp_kv,
                            idx,
                            task * idx_width + column + cmp_skip,
                            cmp_bt,
                            seq,
                            cmp_pages,
                            cmp_page,
                            0,
                            current_count,
                            slot,
                            True,
                            use_run_dma=batched,
                            chunk_rows=32 if bulk else 16,
                        )
            if x >= 1 and i < tiles + 1:
                score_slot = (x - 1) % P_SLOTS
                sum_slot = score_slot if qk_index == 0 else 1 - score_slot
                first = qk_index == 0
                last = qk_index + 1 == qk_tiles
                next_task = qk_task + core_count if batched else split_query
                before_next = next_task < total if batched else takes_split and qk_task < core_count
                if first:
                    split_tail = not batched and odd and qk_task >= core_count
                    if fixed:
                        owns_sink = tla.as_numeric(has_sinks) == 1 and not split_tail
                        _csa_init_fixed_decode(sync, bufs, sinks, rows, score_slot, owns_sink, guard)
                    elif split_tail and has_sinks == 1:
                        vec_init_from_sinks(
                            sync,
                            bufs,
                            sinks,
                            m,
                            rows,
                            0,
                            0,
                            slot_sum=score_slot,
                            slot_max=score_slot,
                        )
                    else:
                        vec_init_from_sinks(
                            sync,
                            bufs,
                            sinks,
                            m,
                            rows,
                            0,
                            has_sinks,
                            slot_sum=score_slot,
                            slot_max=score_slot,
                        )
                if fixed:
                    _csa_decode_fixed_vec1(sync, bufs, scale, qk_count, score_slot, sum_slot, guard, bulk)
                else:
                    process_vec1_csa(
                        sync,
                        bufs,
                        scale,
                        qk_count,
                        m,
                        rows,
                        dtype,
                        score_slot,
                        score_slot,
                        sum_slot,
                        stats,
                        0,
                        False,
                        use_weights=False,
                        one_ub_score=bulk,
                    )
                qk_width = (qk_count + 15) // 16 * 16
                iterate_bmm1(
                    sync,
                    bufs,
                    (x - 1) % KV_SLOTS,
                    m,
                    last,
                    first,
                    dtype,
                    slot_s=score_slot,
                    n_blk=qk_width,
                    direct_kv=True,
                    keep_q=True,
                    q_prefix_free=q_prefix_free,
                    one_ub_score=bulk,
                    k_prefix_ready=kv_prefix_ready if input_ahead else None,
                    keep_q_suffix=input_ahead,
                )
                if first:
                    if before_next:
                        _csa_prefetch_q_half(sync, bufs, q, next_task, 0, False, q_prefix_free)
                    else:
                        with tla.cube():
                            tla.wait_flag(q_prefix_free)
                if last and i < tiles:
                    _csa_prefetch_q_half(sync, bufs, q, task, 1, True)
            if fixed:
                if step == steps and i == 0:
                    _store_decode_guard(guard, guard_data, guard_written)
            if x >= 2:
                value_slot = (x - 2) % KV_SLOTS
                prob_slot = (x - 2) % P_SLOTS
                start = pv_index == 0
                end = pv_index + 1 == pv_tiles
                if tla.const_expr(input_ahead):
                    pv_width = (pv_count + 15) // 16 * 16
                    for half in tla.range_constexpr(2):
                        if pv_width > KV_BLOCK // 2:
                            _csa_decode_tiled_pv(
                                sync,
                                bufs,
                                value_slot,
                                prob_slot,
                                pv_width,
                                start,
                                end,
                                half,
                                True,
                            )
                        else:
                            _csa_decode_tiled_pv(
                                sync,
                                bufs,
                                value_slot,
                                prob_slot,
                                pv_width,
                                start,
                                end,
                                half,
                                False,
                            )
                        if end:
                            free = sync.o_free if half == 0 else right_free
                            ready = sync.o_ready if half == 0 else right_ready
                            _csa_fix_pv_half(sync, bufs, m, rows, half, True, free, ready)
                            _csa_consume_pv_half(
                                sync,
                                bufs,
                                out,
                                lse,
                                pv_task,
                                m,
                                rows,
                                prob_slot,
                                dtype,
                                half,
                                True,
                                True,
                                enable_lse,
                                free,
                                ready,
                                terminal_output_event=True,
                                bypass_output_cache=False,
                            )
                else:
                    for seg in (0, 1, 2, 3):
                        if fixed:
                            if pv_count <= 112:
                                pv_width = (pv_count + 15) // 16 * 16
                                _csa_decode_fixed_pv(
                                    sync,
                                    bufs,
                                    seg,
                                    value_slot,
                                    prob_slot,
                                    pv_width,
                                    start,
                                    compact=True,
                                )
                            else:
                                _csa_decode_fixed_pv(
                                    sync,
                                    bufs,
                                    seg,
                                    value_slot,
                                    prob_slot,
                                    KV_BLOCK,
                                    start,
                                )
                        elif pv_count <= 112:
                            replay_width = (pv_count + 15) // 16 * 16
                            iterate_bmm2_seg(
                                sync,
                                bufs,
                                seg,
                                value_slot,
                                m,
                                dtype,
                                slot_p=prob_slot,
                                n_k=replay_width,
                                compact=True,
                                preload_v=True,
                            )
                        else:
                            iterate_bmm2_seg(
                                sync,
                                bufs,
                                seg,
                                value_slot,
                                m,
                                dtype,
                                slot_p=prob_slot,
                                preload_v=True,
                            )
                with tla.cube():
                    _set_both_aiv(sync.kv_l1_free, tla.pipes.MTE1)
                write_output = end if batched else end and pv_task < core_count
                if fixed:
                    if end and not input_ahead:
                        iterate_bmm2_fixpipe(sync, bufs, m, start_output=True)
                        _csa_pv_update(
                            sync,
                            bufs,
                            out,
                            lse,
                            pv_task,
                            m,
                            rows,
                            prob_slot,
                            dtype,
                            True,
                            write_output,
                            False,
                            enable_lse,
                        )
                else:
                    iterate_bmm2_fixpipe(sync, bufs, m, start_output=start)
                    _csa_pv_update(
                        sync,
                        bufs,
                        out,
                        lse,
                        pv_task,
                        m,
                        rows,
                        prob_slot,
                        dtype,
                        start,
                        write_output,
                        False,
                        enable_lse,
                    )
                if not batched and end and pv_task >= core_count:
                    local_slot = prob_slot
            pv_task = qk_task
            pv_index = qk_index
            pv_tiles = qk_tiles
            pv_count = qk_count
            if i < tiles:
                qk_task = task
                qk_index = i
                qk_tiles = tiles
                qk_count = current_count
        done = done + tiles
    return (local_slot, has_partial)


@tla.kernel
def sparse_flash_mla_csa_bounded_decode_kernel(
    q: tla.Tensor,
    ori_kv: tla.Tensor,
    cmp_kv: tla.Tensor,
    ori_bt: tla.Tensor,
    cmp_bt: tla.Tensor,
    idx: tla.Tensor,
    topk: tla.Tensor,
    cu_q: tla.Tensor,
    cu_kv: tla.Tensor,
    cu_cmp: tla.Tensor,
    sinks: tla.Tensor,
    out: tla.Tensor,
    lse: tla.Tensor,
    partials: tla.Tensor,
    stats: tla.Tensor,
    scale: tla.Float32,
    num_seqs: tla.Constexpr[int],
    idx_width: tla.Constexpr[int],
    ori_page: tla.Constexpr[int],
    ori_pages: tla.Constexpr[int],
    cmp_page: tla.Constexpr[int],
    cmp_pages: tla.Constexpr[int],
    has_sinks: tla.Constexpr[int],
    enable_lse: tla.Constexpr[bool],
    q_span: tla.Constexpr[int],
    uniform_ori: tla.Constexpr[bool],
    uniform_cmp: tla.Constexpr[bool],
    batched: tla.Constexpr[bool] = False,
):
    rows = Q_ROWS // 2
    dtype = q.ptr.dtype
    configure_trace(1, False, False, "csa")
    sync = declare_sync(
        need_idx_ring=True,
        need_lse_war=enable_lse,
        need_fused_dequant=True,
        direct_kv=True,
    )
    bulk = batched and (num_seqs >= 128 or (num_seqs == 64 and q_span == 4))
    bufs = alloc_buffers(
        dtype,
        phy=KV_BLOCK // 2,
        kv_pad=2,
        sink_cap=VL,
        kv_raw_pad=_DECODE_RAW_ROWS - KV_UNIT,
        stat_pad=VL - rows,
        keep_q=True,
        one_ub_score=bulk,
        split_decode_k=bulk,
    )
    init_sync(sync, pre_phy_vs=False, pre_idx_ring=False)
    if tla.const_expr(not bulk):
        init_sync_preload(sync)
    q_prefix_free = tla.flag("csa_q_prefix_free", tla.pipes.MTE1, tla.pipes.MTE2, id=4)
    with tla.cube():
        for _ in tla.range_constexpr(KV_SLOTS):
            _set_both_aiv(sync.kv_l1_free, tla.pipes.MTE1)
    guard = tla.allocate(64, tla.Int32, tla.AddressSpace.ub, 256)
    kv_prefix_ready = tla.cross_flag("decode_kv_prefix_ready", mode=4) if bulk else None
    right_free = tla.cross_flag("decode_right_output_free", mode=4) if bulk else None
    right_ready = tla.cross_flag("decode_right_output_ready", mode=4) if bulk else None
    if tla.const_expr(bulk):
        with tla.vector():
            _set_both_aiv(right_free, tla.pipes.VECTOR)
    guard_written = tla.cross_flag("decode_range_written", mode=4)
    guard_visible = tla.cross_flag("decode_range_visible", mode=4)
    with tla.vector():
        guard_view = _vector_tensor(guard, 64, 1)
        with tla.vec.func(mode="simd"):
            guard_view.store(tla.full(0, dtype=tla.Int32))
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
    core_count = tla.arch.block_num()
    task = tla.arch.block_idx()
    splits = 0 if batched else cu_q[num_seqs] - core_count
    split_cores = 2 * splits
    guard_data = stats.ptr + splits * (2 * Q_ROWS) + task * 16
    slot, has_partial = _csa_decode_schedule(
        sync,
        bufs,
        q,
        ori_kv,
        cmp_kv,
        ori_bt,
        cmp_bt,
        idx,
        topk,
        cu_q,
        cu_kv,
        cu_cmp,
        sinks,
        out,
        lse,
        stats,
        scale,
        task,
        core_count,
        split_cores,
        q_prefix_free,
        guard,
        guard_data,
        guard_written,
        True,
        num_seqs,
        idx_width,
        ori_page,
        ori_pages,
        cmp_page,
        cmp_pages,
        has_sinks,
        enable_lse,
        q_span,
        uniform_ori,
        uniform_cmp,
        batched,
        kv_prefix_ready,
        right_free,
        right_ready,
    )
    # The provisional result uses one exponent anchor for the entire query.
    # A core with out-of-range scores replays its query range with online softmax.
    _wait_decode_guard(guard_data, guard_written, guard_visible)
    guard_gm = _vector_tensor(tla.recast_ptr(guard_data, dtype=tla.Int32), 16, 1)
    if guard_gm[0] | guard_gm[8] != 0:
        slot, has_partial = _csa_decode_schedule(
            sync,
            bufs,
            q,
            ori_kv,
            cmp_kv,
            ori_bt,
            cmp_bt,
            idx,
            topk,
            cu_q,
            cu_kv,
            cu_cmp,
            sinks,
            out,
            lse,
            stats,
            scale,
            task,
            core_count,
            split_cores,
            q_prefix_free,
            guard,
            guard_data,
            guard_written,
            False,
            num_seqs,
            idx_width,
            ori_page,
            ori_pages,
            cmp_page,
            cmp_pages,
            has_sinks,
            enable_lse,
            q_span,
            uniform_ori,
            uniform_cmp,
            batched,
            kv_prefix_ready,
            right_free,
            right_ready,
        )
    if tla.const_expr(not batched):
        pair = task // 2
        if task < split_cores and task % 2 == 1:
            _publish_decode_partition(sync, bufs, partials, stats, pair, rows, slot, has_partial == 1)
        with tla.vector():
            _decode_vector_barrier()
        if task < split_cores and task % 2 == 0:
            _merge_decode_partition(
                sync,
                bufs,
                partials,
                stats,
                out,
                lse,
                pair,
                core_count + pair,
                rows,
                slot,
                enable_lse,
                dtype,
            )


@tla.jit
def _csa_issue_folded_pv_tile(
    sync,
    bufs,
    out,
    lse,
    task,
    m,
    rows,
    dtype,
    k_slot,
    p_slot,
    width,
    compact: tla.Constexpr[bool],
    cached_ori,
    ori_free,
    first,
    last,
    enable_lse: tla.Constexpr[bool],
    free_right,
    ready_right,
    single_p_free,
    columns: tla.Constexpr[int] = D_CHUNK,
    first_v_loaded=False,
    wait_single_p=True,
    signal_single_p=True,
    early_lse: tla.Constexpr[bool] = False,
    terminal_output_event: tla.Constexpr[bool] = False,
    single_p_l1: tla.Constexpr[bool] = False,
    cached_ori_columns: tla.Constexpr[int] = D_CHUNK,
    split_rows=False,
):
    segs_per_half = HEAD_DIM // (2 * columns)
    for seg in static_range(HEAD_DIM // columns):
        iterate_bmm2_seg(
            sync,
            bufs,
            seg,
            k_slot,
            m,
            dtype,
            slot_p=p_slot,
            n_k=width,
            compact=compact,
            preload_v=True,
            cached_ori=cached_ori,
            ori_free=ori_free,
            split_fix=True,
            single_p_free=single_p_free,
            columns=columns,
            first_v_loaded=first_v_loaded,
            wait_single_p=wait_single_p,
            signal_single_p=signal_single_p,
            single_p_l1=single_p_l1,
            cached_ori_columns=cached_ori_columns,
            split_rows=split_rows,
        )
        if seg % segs_per_half == segs_per_half - 1:
            part = seg // segs_per_half
            free_flag = sync.o_free if part == 0 else free_right
            ready_flag = sync.o_ready if part == 0 else ready_right
            _csa_fix_pv_half(sync, bufs, m, rows, part, first, free_flag, ready_flag)
            _csa_consume_pv_half(
                sync,
                bufs,
                out,
                lse,
                task,
                m,
                rows,
                p_slot,
                dtype,
                part,
                first,
                last,
                enable_lse,
                free_flag,
                ready_flag,
                stream_output=single_p_free is not None,
                early_lse=early_lse,
                terminal_output_event=terminal_output_event,
            )


@tla.kernel
def sparse_flash_mla_csa_kernel(
    q: tla.Tensor,
    ori_kv: tla.Tensor,
    cmp_kv: tla.Tensor,
    ori_bt: tla.Tensor,
    cmp_bt: tla.Tensor,
    idx: tla.Tensor,
    topk: tla.Tensor,
    cu_q: tla.Tensor,
    cu_kv: tla.Tensor,
    cu_cmp: tla.Tensor,
    resid: tla.Tensor,
    sinks: tla.Tensor,
    out: tla.Tensor,
    lse: tla.Tensor,
    tiling: tla.Tensor,
    ws: tla.Tensor,
    cmp_phy: tla.Tensor,
    softmax_scale: tla.Float32,
    head_num: tla.Constexpr[int],
    head_dim: tla.Constexpr[int],
    num_seqs: tla.Constexpr[int],
    idx_width: tla.Constexpr[int],
    ori_mask_mode: tla.Constexpr[int],
    ori_win_left: tla.Constexpr[int],
    ori_win_right: tla.Constexpr[int],
    cmp_mask_mode: tla.Constexpr[int],
    cmp_ratio: tla.Constexpr[int],
    ori_pa_block_size: tla.Constexpr[int],
    ori_pa_stride: tla.Constexpr[int],
    ori_pa_max_blocks: tla.Constexpr[int],
    ori_pa_pages: tla.Constexpr[int],
    cmp_pa_block_size: tla.Constexpr[int],
    cmp_pa_stride: tla.Constexpr[int],
    cmp_pa_max_blocks: tla.Constexpr[int],
    g_split: tla.Constexpr[int],
    has_sinks: tla.Constexpr[int],
    enable_lse: tla.Constexpr[int],
    topk_value_mode: tla.Constexpr[int],
    kv_layout: tla.Constexpr[int],
    is_vec_s2phyaddr: tla.Constexpr[int],
    cmp_phy_width: tla.Constexpr[int],
    fused_dequant: tla.Constexpr[int] = 0,
    local_init: tla.Constexpr[bool] = False,
    direct_kv: tla.Constexpr[bool] = False,
    folded: tla.Constexpr[bool] = False,
    fold_page_shift: tla.Constexpr[int] = 0,
    split_decode: tla.Constexpr[bool] = False,
    paired_fold: tla.Constexpr[bool] = False,
    paired_prefix: tla.Constexpr[int] = 0,
    overlap_folded_pv: tla.Constexpr[bool] = False,
    compact_probabilities: tla.Constexpr[bool] = False,
    single_probability_bank: tla.Constexpr[bool] = False,
    contiguous_pairs: tla.Constexpr[bool] = False,
    keep_folded_q_suffix: tla.Constexpr[bool] = False,
    prefetch_folded_v: tla.Constexpr[bool] = False,
    linear_pair_rows: tla.Constexpr[int] = 0,
    linear_ori_rows: tla.Constexpr[int] = 0,
    linear_cmp_rows: tla.Constexpr[int] = 0,
    split_tail_queries: tla.Constexpr[bool] = False,
    center_pair_tail: tla.Constexpr[bool] = False,
    leading_tail_queries: tla.Constexpr[bool] = False,
    arithmetic_tail_setup: tla.Constexpr[bool] = False,
    trailing_tail_queries: tla.Constexpr[bool] = False,
    q_span: tla.Constexpr[int] = 0,
    preprocessing: _KvPreparation | None = None,
) -> None:
    dtype_in = q.ptr.dtype
    batched_decode = direct_kv and q_span * num_seqs > _FUSED_MAX_Q_ROWS
    bulk_record = batched_decode and num_seqs >= 128
    fold_config = preprocessing.fold.config if preprocessing is not None and folded else None
    known_lengths = fold_config is not None
    m = head_num // g_split
    rows = m - m // 2
    half_g = head_num // g_split if head_num % g_split == 0 else head_num // g_split + 1
    use_vec_gather = is_vec_s2phyaddr == 1 and kv_layout != 2
    idx_ring_on = use_vec_gather and kv_layout != 2
    # Under decode (g_split=2) the paired cores process the same token: the cmp tile is
    # split by four AIV quadrants into one shared ws slot, so the two 64-head tasks share one
    # KV staging copy and read GM only once.
    shared_pair = g_split == 2 and not folded and not direct_kv and use_vec_gather
    configure_trace(g_split, shared_pair, shared_pair, "csa")
    sync = declare_sync(
        need_idx_ring=idx_ring_on or direct_kv or folded,
        need_lse_war=enable_lse == 1,
        need_fused_dequant=fused_dequant & 1 == 1,
        direct_kv=direct_kv,
        need_rendezvous=shared_pair,
    )
    overlap_cube = (
        preprocessing is not None and paired_fold and (linear_pair_rows > 0 or contiguous_pairs or local_init)
    )
    local_prefix = (
        known_lengths
        and paired_fold
        and local_init
        and paired_prefix > 0
        and not contiguous_pairs
        and not linear_pair_rows
        and 64 * paired_prefix <= fold_config.rows - paired_prefix < 128 * paired_prefix
    )
    local_tail = known_lengths and paired_fold and (split_tail_queries or trailing_tail_queries)
    local_pairs = (
        known_lengths
        and preprocessing.paged_pair is not None
        and paired_fold
        and (contiguous_pairs and not paired_prefix or local_prefix or local_tail)
    )
    local_prefix = local_pairs and local_prefix
    local_tail = local_pairs and local_tail
    # Keep two separate stripes when each AIV gets at least 31 pairs.
    striped_prefix = local_prefix and fold_config.rows >= 127 * paired_prefix
    contiguous_prefix = local_prefix and not striped_prefix
    # Borrow 112 rows across adjacent queries and stage the other 16 separately.
    share_partial_rows = (
        local_pairs
        and overlap_cube
        and known_lengths
        and fold_config.width == 512
        and fold_config.compressed_rows == 2048
        and linear_pair_rows == 4096
        and linear_ori_rows == 8192
        and ori_pa_block_size == KV_BLOCK
        and g_split == 1
        and not split_tail_queries
        and not trailing_tail_queries
        and not paired_prefix
        and not local_init
        and not prefetch_folded_v
        and keep_folded_q_suffix
        and single_probability_bank
    )
    ub_storage = None
    if tla.const_expr(preprocessing is not None):
        ub_storage = tla.allocate(_ATTENTION_UB_BYTES, tla.UInt8, tla.AddressSpace.ub, 256)
        _prepare_csa_phase(
            preprocessing,
            ori_kv,
            cmp_kv,
            cu_cmp,
            idx,
            cmp_phy,
            topk,
            ub_storage,
            overlap_cube,
            local_pairs,
            center_pair_tail,
            local_prefix,
            local_tail,
            leading_tail_queries,
            striped_prefix,
            share_partial_rows,
        )
    compact_capacity = (
        folded
        and overlap_folded_pv
        and not direct_kv
        and not local_init
        and not prefetch_folded_v
        and keep_folded_q_suffix
        and single_probability_bank
        and linear_pair_rows > 0
        and linear_pair_rows % KV_BLOCK == 0
        and ori_pa_block_size == KV_BLOCK
    )
    alias_query = compact_capacity and overlap_cube and g_split == 1 and linear_ori_rows >= linear_pair_rows
    single_p_l1 = alias_query
    cached_ori_columns = 384 if alias_query else D_CHUNK
    bufs = alloc_buffers(
        dtype_in,
        phy=KV_BLOCK if folded else KV_BLOCK // 2 if direct_kv else cmp_phy_width if use_vec_gather else 0,
        phy_bt=cmp_pa_max_blocks if use_vec_gather or folded else 0,
        idx_ring=idx_ring_on,
        one_ub_score=bulk_record,
        kv_pad=17 if bulk_record else 2 if direct_kv else 0,
        kv_raw_pad=_DECODE_RAW_ROWS - KV_UNIT if direct_kv else 0,
        stat_pad=VL - rows if folded or direct_kv else 0,
        keep_q=folded or shared_pair,
        gather32=folded,
        cache_ori=folded,
        ub_arena=_phase_view(ub_storage),
        single_p_l1=single_p_l1,
        cached_ori_columns=cached_ori_columns,
        alias_query=alias_query,
    )
    init_sync(
        sync,
        pre_phy_vs=use_vec_gather and (not idx_ring_on),
        pre_idx_ring=idx_ring_on,
    )
    if tla.const_expr(not bulk_record):
        init_sync_preload(sync)
    if tla.const_expr(single_p_l1):
        with tla.cube():
            _set_both_aiv(sync.p_free, tla.pipes.MTE1)
    o_free_right = tla.cross_flag("csa_o_free_right", mode=4) if overlap_folded_pv else None
    o_ready_right = tla.cross_flag("csa_o_ready_right", mode=4) if overlap_folded_pv else None
    single_p_free = (
        tla.flag("csa_single_p_free", tla.pipes.CUBE, tla.pipes.MTE1, id=6) if single_probability_bank else None
    )
    early_lse = single_probability_bank and enable_lse == 1
    if single_probability_bank and (not linear_pair_rows):
        with tla.cube():
            tla.set_flag(single_p_free)
    if overlap_folded_pv:
        with tla.vector():
            _set_both_aiv(o_free_right, tla.pipes.VECTOR)
    q_prefix_free = (
        tla.flag("csa_q_prefix_free", tla.pipes.MTE1, tla.pipes.MTE2, id=4) if folded and not alias_query else None
    )
    ori_free = tla.flag("csa_ori_free", tla.pipes.MTE1, tla.pipes.MTE2, id=5) if folded else None
    if folded:
        with tla.cube():
            tla.set_flag(ori_free)
    phase0 = tla.flag("csa_k_first_half0", tla.pipes.MTE2, tla.pipes.MTE1, id=6) if folded else None
    phase1 = tla.flag("csa_k_first_half1", tla.pipes.MTE2, tla.pipes.MTE1, id=7) if folded else None
    phase0_free = tla.flag("csa_k_first_half_free", tla.pipes.MTE1, tla.pipes.MTE2, id=6) if folded else None
    private_ready = (
        tla.flag("csa_pair_private_ready", tla.pipes.MTE2, tla.pipes.MTE1, id=4) if share_partial_rows else None
    )
    first_gather_ready = tla.cross_flag("csa_first_gather_rows_ready", mode=4) if overlap_folded_pv else None
    if folded:
        with tla.cube():
            tla.set_flag(phase0_free)
    if folded:
        _csa_cache_initial_stats(sync, bufs, sinks, rows, has_sinks)
        with tla.vector():
            bt_view = _vector_layout(cmp_pa_max_blocks, 1)
            tla.copy(
                tla.make_tensor(bufs.ub_phy_bt, bt_view),
                tla.make_tensor(cmp_bt.ptr, bt_view),
            )
            _signal_pipe(sync.idx_m2s0)
    if direct_kv:
        with tla.cube():
            for _ in tla.range_constexpr(KV_SLOTS):
                _set_both_aiv(sync.kv_l1_free, tla.pipes.MTE1)
    if not local_init and not known_lengths:
        need_init = compute_need_init(cu_q, cu_kv, num_seqs, ori_mask_mode, 0)
        clean_output(
            sync,
            bufs,
            out,
            lse,
            need_init,
            cu_q[num_seqs] * head_num * HEAD_DIM,
            0,
            enable_lse,
            dtype_in,
            head_dim=HEAD_DIM,
        )
        if need_init == 1:
            with tla.cube():
                sync_all_cores_aic()
            with tla.vector():
                sync_all_cores_aiv()
    if tla.const_expr(known_lengths):
        total_tasks = tla.as_numeric(fold_config.rows * g_split)
    else:
        total_tasks = tla.as_numeric(linear_pair_rows) if linear_pair_rows else cu_q[num_seqs] * g_split
    task0 = tla.arch.block_idx()
    q_bn = tla.arch.block_num()
    s2_budget = tla.as_numeric(0)
    c_one = 1
    if g_split == 2:
        s2_budget = tiling[c_one]
    r0_task = tla.as_numeric(0)
    r0_j = tla.as_numeric(0)
    r0_nt = tla.as_numeric(1)
    r0_nvalid = tla.as_numeric(0)
    r0_nload = tla.as_numeric(0)
    r0_kvrow0 = tla.as_numeric(0)
    r0_iscmp = tla.as_numeric(0)
    r0_seq = tla.as_numeric(0)
    r0_start = tla.as_numeric(0)
    r1_task = tla.as_numeric(0)
    r1_j = tla.as_numeric(0)
    r1_nt = tla.as_numeric(1)
    r1_nvalid = tla.as_numeric(0)
    r1_nload = tla.as_numeric(0)
    r1_kvrow0 = tla.as_numeric(0)
    r1_iscmp = tla.as_numeric(0)
    r1_seq = tla.as_numeric(0)
    r1_start = tla.as_numeric(0)
    r2_task = tla.as_numeric(0)
    r2_j = tla.as_numeric(0)
    r2_nt = tla.as_numeric(1)
    r2_nvalid = tla.as_numeric(0)
    r2_kvrow0 = tla.as_numeric(0)
    r2_iscmp = tla.as_numeric(0)
    r2_start = tla.as_numeric(0)
    r3_task = tla.as_numeric(0)
    r3_j = tla.as_numeric(0)
    r3_nt = tla.as_numeric(1)
    r3_nvalid = tla.as_numeric(0)
    r3_iscmp = tla.as_numeric(0)
    g_done = tla.as_numeric(0)
    k_cursor = tla.as_numeric(0)
    r0_slot = tla.as_numeric(0)
    r1_slot = tla.as_numeric(0)
    r2_slot = tla.as_numeric(0)
    r3_slot = tla.as_numeric(0)
    r0_link = tla.as_numeric(0)
    r1_link = tla.as_numeric(0)
    r2_link = tla.as_numeric(0)
    r3_link = tla.as_numeric(0)
    stage_ahead = linear_pair_rows > 0 and linear_pair_rows % KV_BLOCK == 0
    # The workspace can stage one tile beyond the Cube's three L1 slots.
    stage_slots = KV_SLOTS + int(stage_ahead)
    # Shared staging: paired cores (2k/2k+1) share one ws region of 2*stage_slots slots.
    share_slots = 2 * stage_slots if shared_pair else stage_slots
    ws_base = tla.arch.block_idx() * (stage_slots * KV_STAGE_STRIDE)
    if shared_pair:
        ws_base = tla.arch.block_idx() // 2 * (share_slots * KV_STAGE_STRIDE)
    n_steps = (total_tasks - task0 + q_bn - 1) // q_bn
    if n_steps < 0:
        n_steps = tla.as_numeric(0)
    pair_chunk = 128 if contiguous_pairs or contiguous_prefix else 32 if overlap_folded_pv else 8
    stripe_pairs = pair_chunk * q_bn
    complete = tla.as_numeric(0)
    tail_start = tla.as_numeric(0)
    tail_end = tla.as_numeric(0)
    first_single = (
        task0 - (q_bn - paired_prefix)
        if trailing_tail_queries
        else (task0 if leading_tail_queries else (task0 * paired_prefix + q_bn // 2) // q_bn)
        if split_tail_queries
        else 0
    )
    warm_steps = (
        (first_single >= 0).to(tla.Int32)
        if trailing_tail_queries
        else (
            (task0 < paired_prefix).to(tla.Int32)
            if leading_tail_queries
            else ((task0 + 1) * paired_prefix + q_bn // 2) // q_bn - first_single
        )
        if split_tail_queries
        else 1
        if paired_prefix
        else 0
    )
    linear_begin = tla.as_numeric(0)
    if trailing_tail_queries:
        paired_queries = (linear_pair_rows - paired_prefix) // q_bn
        linear_begin = task0 * paired_queries
        n_steps = warm_steps + paired_queries
    elif split_tail_queries:
        paired_queries = (linear_pair_rows - paired_prefix) // q_bn
        linear_begin = paired_prefix + task0 * paired_queries
        n_steps = warm_steps + paired_queries
    elif linear_pair_rows:
        pairs = (linear_pair_rows + 1) // 2
        linear_begin = 2 * (task0 * pairs // q_bn)
        limit = 2 * ((task0 + 1) * pairs // q_bn)
        limit = limit if limit < linear_pair_rows else linear_pair_rows
        n_steps = limit - linear_begin
    elif paired_fold:
        pair_rows = total_tasks - paired_prefix
        complete = pair_rows // (2 * stripe_pairs)
        tail_pairs = (pair_rows - 2 * complete * stripe_pairs + 1) // 2
        if center_pair_tail:
            pair_bias = q_bn // 2
            tail_start = complete * stripe_pairs + (task0 * tail_pairs + pair_bias) // q_bn
            tail_end = complete * stripe_pairs + ((task0 + 1) * tail_pairs + pair_bias) // q_bn
        else:
            tail_start = complete * stripe_pairs + task0 * tail_pairs // q_bn
            tail_end = complete * stripe_pairs + (task0 + 1) * tail_pairs // q_bn
        tail_limit = 2 * tail_end if 2 * tail_end < pair_rows else pair_rows
        tail_rows = tail_limit - 2 * tail_start
        n_steps = warm_steps + 2 * complete * pair_chunk + (tail_rows if tail_rows > 0 else 0)
    cached_ori_end = tla.as_numeric(-1)
    local_slot = tla.as_numeric(0)
    second_partition_nonempty = tla.as_numeric(0)
    split_cores = 2 * (total_tasks - q_bn)
    if split_decode:
        n_steps = tla.as_numeric(1)
        if task0 < split_cores:
            n_steps = tla.as_numeric(2)
    preload_q = overlap_cube and not local_init
    if tla.const_expr(preload_q):
        first_task = linear_begin
        if n_steps > 0:
            if trailing_tail_queries or linear_pair_rows and not split_tail_queries:
                first_task = linear_begin
            elif split_tail_queries:
                first_task = first_single if warm_steps > 0 else linear_begin
            else:
                first_task = _csa_blocked_query(
                    0,
                    task0,
                    warm_steps,
                    paired_prefix,
                    pair_chunk,
                    stripe_pairs,
                    complete,
                    tail_start,
                )
            if tla.const_expr(alias_query):
                with tla.cube():
                    _csa_load_alias_query(sync, bufs, q, first_task, 0, m, False)
            else:
                load_q(sync, bufs, q, first_task, m, dtype_in)
    if tla.const_expr(overlap_cube):
        _wait_for_csa_preprocessing(local_pairs)
    qk_lag = 1 if direct_kv else CSA_PRELOAD_NUM - 1
    for step in tla.range(n_steps + 1):
        task = task0 + step * q_bn
        next_query_hint = total_tasks
        if trailing_tail_queries:
            paired_task = linear_begin + step
            paired_steps_this_core = n_steps - warm_steps
            single_query = linear_pair_rows - paired_prefix + first_single
            is_single = (step >= paired_steps_this_core).to(tla.Int32)
            task = paired_task + is_single * (single_query - paired_task)
        elif arithmetic_tail_setup:
            paired_task = linear_begin + step - warm_steps
            is_single = (step < warm_steps).to(tla.Int32)
            task = paired_task + is_single * (task0 - paired_task)
        elif split_tail_queries:
            task = linear_begin + step - warm_steps
            if step < warm_steps:
                task = first_single
            if step + 1 < n_steps:
                next_query_hint = linear_begin + step + 1 - warm_steps
        elif linear_pair_rows:
            task = linear_begin + step
            if step + 1 < n_steps:
                next_query_hint = task + 1
        elif paired_fold:
            task = _csa_blocked_query(
                step,
                task0,
                warm_steps,
                paired_prefix,
                pair_chunk,
                stripe_pairs,
                complete,
                tail_start,
            )
            if step + 1 < n_steps:
                next_query_hint = _csa_blocked_query(
                    step + 1,
                    task0,
                    warm_steps,
                    paired_prefix,
                    pair_chunk,
                    stripe_pairs,
                    complete,
                    tail_start,
                )
        if split_decode and step == 1:
            task = q_bn + task0 // 2
        n_tiles = tla.as_numeric(0)
        has_multiplicities = tla.as_numeric(0)
        pair_role = tla.as_numeric(0)
        seq = tla.as_numeric(0)
        tok = tla.as_numeric(0)
        rowq = tla.as_numeric(0)
        start_idx = tla.as_numeric(0)
        vis = tla.as_numeric(0)
        kv_len = tla.as_numeric(0)
        n_ori_tiles = tla.as_numeric(0)
        cmp_lines = tla.as_numeric(0)
        cmp_skip = tla.as_numeric(0)
        kv_row0 = tla.as_numeric(0)
        cmp_row0 = tla.as_numeric(0)
        if step < n_steps:
            if linear_pair_rows:
                tok = task
                end = tok + (linear_ori_rows - linear_pair_rows + 1)
                vis = end if end < KV_BLOCK else KV_BLOCK
                start_idx = end - vis
                n_ori_tiles = tla.as_numeric(1)
                marked = topk[tok * TOPK_STRIDE]
                has_multiplicities = (marked > 0).to(tla.Int32)
                sparse_count = marked if marked >= 0 else -marked
                if trailing_tail_queries:
                    matched = (sparse_count > idx_width).to(tla.Int32)
                    pair_role = matched * (1 + step % 2)
                    cmp_lines = sparse_count - matched * (idx_width + 1)
                elif arithmetic_tail_setup:
                    matched = (sparse_count > idx_width).to(tla.Int32)
                    cmp_lines = sparse_count - matched * (idx_width + 1)
                    pair_role = matched * (1 + (step - warm_steps) % 2)
                else:
                    if sparse_count > idx_width:
                        sparse_count = sparse_count - idx_width - 1
                        pair_step = step - warm_steps if split_tail_queries else step
                        pair_role = 1 + pair_step % 2
                    cmp_lines = sparse_count if sparse_count < linear_cmp_rows else linear_cmp_rows
                n_tiles = 1 + (cmp_lines + KV_BLOCK - 1) // KV_BLOCK
            else:
                tok = task // g_split
                rowq = tok
                if tla.const_expr(known_lengths):
                    cmp_len = tla.as_numeric(fold_config.compressed_rows)
                    q_len = tla.as_numeric(fold_config.rows)
                    disp = fold_config.original_rows - fold_config.rows
                    end_idx = rowq + (disp + 1)
                    if disp < 0:
                        end_idx = end_idx if end_idx > 0 else 0
                    vis = end_idx if end_idx < KV_BLOCK else KV_BLOCK
                    start_idx = end_idx - vis
                    n_ori_tiles = tla.as_numeric(1) if disp >= 0 else (vis > 0).to(tla.Int32)
                else:
                    if tla.const_expr(q_span > 0):
                        seq = tok // q_span
                        rowq = tok % q_span
                        q_len = tla.as_numeric(q_span)
                    else:
                        for bb in static_range(1, num_seqs):
                            if tok >= cu_q[bb]:
                                seq = bb
                                rowq = tok - cu_q[bb]
                        q_len = cu_q[seq + 1] - cu_q[seq]
                    kv_len = cu_kv[seq + 1] - cu_kv[seq]
                    cmp_len = cu_cmp[seq + 1] - cu_cmp[seq]
                    start_idx, end_idx, vis = _original_window(
                        rowq,
                        q_len,
                        kv_len,
                        ori_mask_mode,
                        ori_win_left,
                        ori_win_right,
                    )
                    n_ori_tiles = (vis + KV_BLOCK - 1) // KV_BLOCK
                sparse_count = topk[tok * TOPK_STRIDE] if paired_fold else topk[tok]
                if folded:
                    has_multiplicities = (sparse_count > 0).to(tla.Int32)
                    if sparse_count < 0:
                        sparse_count = -sparse_count
                    if paired_fold and sparse_count > idx_width:
                        sparse_count = sparse_count - idx_width - 1
                        pair_role = 1 + (step - (1 if paired_prefix else 0)) % 2
                if sparse_count > idx_width:
                    sparse_count = tla.as_numeric(idx_width)
                if sparse_count < 0:
                    sparse_count = tla.as_numeric(0)
                if tla.const_expr(known_lengths):
                    cmp_lines = cmp_len
                else:
                    next_cmp = cmp_len * cmp_ratio
                    if cmp_mask_mode != 0:
                        next_cmp = cmp_len * cmp_ratio + resid[seq] - q_len
                    cmp_end = (rowq + 1 + next_cmp) // cmp_ratio
                    cmp_lines = _clamp_row_count(cmp_end, cmp_len)
                if cmp_lines > sparse_count:
                    cmp_lines = sparse_count
                if split_decode and step == 1:
                    key_budget = cmp_lines - vis // 2
                    half_cmp = (key_budget + 32) // 64 * 32
                    half_cmp = half_cmp if half_cmp > 0 else 0
                    half_cmp = half_cmp if half_cmp < cmp_lines else cmp_lines
                    if task0 % 2 == 0:
                        cmp_lines = half_cmp
                    else:
                        cmp_skip = half_cmp
                        cmp_lines = cmp_lines - half_cmp if cmp_lines > half_cmp else 0
                        n_ori_tiles = tla.as_numeric(0)
                        second_partition_nonempty = (cmp_lines > 0).to(tla.Int32)
                n_tiles = n_ori_tiles + (cmp_lines + KV_BLOCK - 1) // KV_BLOCK
                if tla.const_expr(known_lengths):
                    kv_row0 = start_idx
                else:
                    kv_row0 = cu_kv[seq] + start_idx
                    cmp_row0 = cu_cmp[seq]
            if local_init:
                if n_tiles == 0:
                    with tla.vector():
                        head_base = task * m + tla.arch.sub_block_idx() * rows
                        init_output_gm(
                            sync,
                            bufs,
                            out,
                            head_base * HEAD_DIM,
                            rows * HEAD_DIM,
                            dtype_in,
                        )
                        if enable_lse == 1:
                            init_output_gm(
                                sync,
                                bufs,
                                lse,
                                head_base,
                                rows,
                                tla.Float32,
                                use_lse_buf=1,
                            )
        partially_shared = False
        if tla.const_expr(share_partial_rows):
            if step < n_steps and pair_role == 2:
                partially_shared = topk[tok * TOPK_STRIDE + 1] == SHARE_ROWS
        n_body = n_tiles
        if step == n_steps:
            if g_done > 0:
                n_body = n_tiles + qk_lag + 1
        for i in tla.range(n_body):
            x = g_done + i
            if i < n_tiles:
                j0 = i
                nv0 = tla.as_numeric(0)
                nl0 = tla.as_numeric(0)
                is_ori_tile = j0 < n_ori_tiles
                cmp_tile = j0 - n_ori_tiles
                ori_tile = j0
                if folded and pair_role == 2:
                    is_ori_tile = j0 > 0 and j0 <= n_ori_tiles
                    cmp_tile = 0 if j0 == 0 else j0 - n_ori_tiles
                    ori_tile = j0 - 1
                if is_ori_tile:
                    if tla.const_expr(known_lengths):
                        # The folded path has at most one visible original tile.
                        nv0 = vis
                        nl0 = vis
                    else:
                        nv0 = vis - ori_tile * KV_BLOCK
                        if nv0 > KV_BLOCK:
                            nv0 = tla.as_numeric(KV_BLOCK)
                        nl0 = vis - ori_tile * KV_BLOCK
                        nl0 = _clamp_row_count(nl0, KV_BLOCK)
                else:
                    nv0 = cmp_lines - cmp_tile * KV_BLOCK
                    if folded and pair_role == 1:
                        nv0 = tla.as_numeric(KV_BLOCK) if j0 + 1 == n_tiles else nv0 - KV_BLOCK
                    if nv0 > KV_BLOCK:
                        nv0 = tla.as_numeric(KV_BLOCK)
                    nl0 = nv0
                    if nl0 < 0:
                        nl0 = tla.as_numeric(0)
                r0_task = task
                r0_j = j0
                r0_nt = n_tiles
                r0_nvalid = nv0
                r0_nload = nl0
                if not arithmetic_tail_setup and (not trailing_tail_queries):
                    r0_kvrow0 = next_query_hint if paired_fold else kv_row0
                r0_start = start_idx
                r0_seq = seq
                r0_iscmp = tla.as_numeric(0)
                if (
                    folded
                    and is_ori_tile
                    and (alias_query or cmp_lines > 0 and (pair_role != 2 or cmp_lines > KV_BLOCK))
                ):
                    r0_iscmp = tla.as_numeric(-1)
                    if tla.const_expr(alias_query):
                        # Adjacent original tiles cannot share the resident cache before PV consumes it.
                        if x > 0 and r1_iscmp == -1:
                            r0_iscmp = tla.as_numeric(-2)
                if folded:
                    r0_link = tla.as_numeric(0)
                    if pair_role == 1 and j0 + 1 == n_tiles:
                        r0_link = tla.as_numeric(1)
                    # Link 3 borrows a tile prefix. Link 4 keeps the slot reserved
                    # for the private rows until the original tile is consumed.
                    if pair_role == 2 and j0 == 0:
                        r0_link = tla.as_numeric(3) if partially_shared else tla.as_numeric(2)
                        r0_slot = (k_cursor + KV_SLOTS - 1) % KV_SLOTS
                    else:
                        if partially_shared and is_ori_tile:
                            r0_link = tla.as_numeric(4)
                        r0_slot = k_cursor
                        k_cursor = (k_cursor + 1) % KV_SLOTS
                if not is_ori_tile:
                    r0_iscmp = tla.as_numeric(1)
                    if folded:
                        r0_start = cmp_tile * KV_BLOCK if has_multiplicities == 1 else -1
                        r0_nload = KV_BLOCK if x < KV_SLOTS else nv0
                if direct_kv:
                    if x == 0:
                        q_first = 2 * ((task - task0) // q_bn)
                        load_q(
                            sync,
                            bufs,
                            q,
                            task,
                            m,
                            dtype_in,
                            slot_a=q_first % 3,
                            slot_b=(q_first + 1) % 3,
                        )
                    slot0 = x % KV_SLOTS
                    if j0 >= n_ori_tiles:
                        idx0 = tok * idx_width + (j0 - n_ori_tiles) * KV_BLOCK + cmp_skip
                        gather_decode_kv_to_l1(
                            sync,
                            bufs,
                            cmp_kv,
                            idx,
                            idx0,
                            cmp_bt,
                            seq,
                            cmp_pa_max_blocks,
                            cmp_pa_block_size,
                            0,
                            nl0,
                            slot0,
                            True,
                            use_run_dma=batched_decode,
                            chunk_rows=32 if bulk_record else 16,
                        )
                    else:
                        gather_decode_kv_to_l1(
                            sync,
                            bufs,
                            ori_kv,
                            idx,
                            0,
                            ori_bt,
                            seq,
                            ori_pa_max_blocks,
                            ori_pa_block_size,
                            start_idx + j0 * KV_BLOCK,
                            nl0,
                            slot0,
                            False,
                            chunk_rows=32 if bulk_record else 16,
                        )
                elif not is_ori_tile:
                    base_line0 = cmp_tile * KV_BLOCK
                    slot0 = r0_slot if folded else (x - x // share_slots * share_slots if shared_pair else x % KV_SLOTS)
                    islot = x - x // 2 * 2
                    if kv_layout == 2 and fused_dequant & 1 == 1:
                        gather_kv_rows_pa_dequant(
                            sync,
                            bufs,
                            ws,
                            cmp_kv,
                            idx,
                            tok,
                            idx_width,
                            base_line0,
                            nl0,
                            slot0,
                            KV_STAGE_STRIDE,
                            ws_base,
                            cmp_bt,
                            seq,
                            cmp_pa_max_blocks,
                            cmp_pa_block_size,
                            cmp_pa_stride,
                            tla.as_numeric(1),
                            tla.as_numeric(0),
                        )
                    elif folded:
                        if r0_link != 2:
                            if not stage_ahead or i == 0:
                                gather_offset = base_line0
                                gather_valid = nv0
                                gather_count = r0_nload
                                if share_partial_rows and r0_link == 3:
                                    gather_offset = gather_offset + SHARE_ROWS
                                    gather_valid = tla.as_numeric(16)
                                    gather_count = gather_valid
                                gather_folded_to_workspace(
                                    sync,
                                    bufs,
                                    ws,
                                    cmp_kv,
                                    idx,
                                    tok * idx_width + gather_offset,
                                    gather_valid,
                                    gather_count,
                                    x % stage_slots if stage_ahead else slot0,
                                    ws_base,
                                    fold_page_shift,
                                    alignment=2 if center_pair_tail else 8,
                                    first_ready=first_gather_ready,
                                )
                    elif kv_layout == 2 and (not use_vec_gather):
                        gather_kv_rows_pa_pairwise(
                            sync,
                            bufs,
                            ws,
                            cmp_kv,
                            idx,
                            tok,
                            idx_width,
                            base_line0,
                            nl0,
                            slot0,
                            KV_STAGE_STRIDE,
                            ws_base,
                            block_table=cmp_bt,
                            bt_seq=seq,
                            bt_max=cmp_pa_max_blocks,
                            pa_block_size=cmp_pa_block_size,
                            pa_stride=cmp_pa_stride,
                        )
                    elif is_vec_s2phyaddr == 1:
                        gather_kv_rows_ring(
                            sync,
                            bufs,
                            ws,
                            cmp_kv,
                            idx,
                            tok,
                            idx_width,
                            cmp_row0,
                            base_line0,
                            nl0,
                            slot0,
                            KV_STAGE_STRIDE,
                            islot,
                            ws_base,
                        )
                    else:
                        gather_kv_rows(
                            sync,
                            bufs,
                            ws,
                            cmp_kv,
                            idx,
                            tok,
                            idx_width,
                            base_line0,
                            nl0,
                            cmp_row0,
                            slot0,
                            KV_STAGE_STRIDE,
                            ws_base,
                            block_table=cmp_bt,
                            bt_seq=seq,
                            bt_max=cmp_pa_max_blocks,
                            pa_block_size=cmp_pa_block_size,
                            pa_stride=cmp_pa_stride,
                        )
                elif fused_dequant & 2 == 2:
                    slot0 = x - x // KV_SLOTS * KV_SLOTS
                    gather_kv_rows_pa_dequant(
                        sync,
                        bufs,
                        ws,
                        ori_kv,
                        idx,
                        tok,
                        idx_width,
                        0,
                        nl0,
                        slot0,
                        KV_STAGE_STRIDE,
                        ws_base,
                        ori_bt,
                        seq,
                        ori_pa_max_blocks,
                        ori_pa_block_size,
                        ori_pa_stride,
                        tla.as_numeric(0),
                        start_idx + j0 * KV_BLOCK,
                    )
                if stage_ahead:
                    staged_tile = j0 + 1
                    if staged_tile < n_tiles:
                        have_compressed = staged_tile >= n_ori_tiles
                        if pair_role == 2:
                            have_compressed = staged_tile > n_ori_tiles
                        if have_compressed:
                            staged_cmp_tile = staged_tile - n_ori_tiles
                            staged_valid = cmp_lines - staged_cmp_tile * KV_BLOCK
                            if pair_role == 1:
                                staged_valid = (
                                    tla.as_numeric(KV_BLOCK) if staged_tile + 1 == n_tiles else staged_valid - KV_BLOCK
                                )
                            if staged_valid > KV_BLOCK:
                                staged_valid = tla.as_numeric(KV_BLOCK)
                            staged_rows = KV_BLOCK if x + 1 < KV_SLOTS else staged_valid
                            gather_folded_to_workspace(
                                sync,
                                bufs,
                                ws,
                                cmp_kv,
                                idx,
                                tok * idx_width + staged_cmp_tile * KV_BLOCK,
                                staged_valid,
                                staged_rows,
                                (x + 1) % stage_slots,
                                ws_base,
                                fold_page_shift,
                                alignment=2 if center_pair_tail else 8,
                                first_ready=first_gather_ready,
                            )
            if not direct_kv and x >= 1:
                if i < n_tiles + 1:
                    xg1 = x - 1
                    slot_k1 = r1_slot if folded else xg1 % KV_SLOTS
                    if xg1 == 0 and not preload_q:
                        qn1 = (r1_task - task0) // q_bn
                        qa1, qb1 = _query_half_slots(qn1)
                        load_q(
                            sync,
                            bufs,
                            q,
                            r1_task,
                            m,
                            dtype_in,
                            slot_a=0 if folded else qa1,
                            slot_b=1 if folded else qb1,
                        )
                    if g_split == 2:
                        if s2_budget > 0:
                            s2_budget = s2_budget - 1
                            if not shared_pair:
                                split_g_mte2_pair(sync)
                    if fused_dequant & 2 == 2:
                        wait_kv_stage(sync)
                        load_k_ptr(
                            sync,
                            bufs,
                            ws.ptr + ws_base + slot_k1 * KV_STAGE_STRIDE,
                            r1_nload,
                            slot_k1,
                            dtype_in,
                        )
                    elif r1_iscmp == 1:
                        if share_partial_rows and r1_link == 3:
                            gm_private = ws.ptr + ws_base + (xg1 % stage_slots) * KV_STAGE_STRIDE
                            private_slot = (slot_k1 + 1) % KV_SLOTS
                            _csa_load_pair_private_rows(sync, bufs, gm_private, private_slot, private_ready)
                        elif not folded or r1_link != 2:
                            stage_slot = (
                                xg1 - xg1 // stage_slots * stage_slots
                                if stage_ahead
                                else (xg1 - xg1 // share_slots * share_slots if shared_pair else slot_k1)
                            )
                            gm = ws.ptr + ws_base + stage_slot * KV_STAGE_STRIDE
                            if first_gather_ready is not None and r1_nvalid > 64:
                                _csa_load_staged_rows(
                                    sync,
                                    bufs,
                                    gm,
                                    r1_nload,
                                    slot_k1,
                                    phase0,
                                    phase1,
                                    phase0_free,
                                    first_gather_ready,
                                    2 if center_pair_tail else 8,
                                )
                            else:
                                wait_kv_stage(sync)
                                if shared_pair:
                                    # The local core's MTE3 write is complete; rendezvous with the paired core
                                    # so the peer's half of the slot is visible when the shared slot is read.
                                    split_g_mte2_pair(sync)
                                if folded and r1_nvalid > 64:
                                    _csa_load_k_head_halves(
                                        sync,
                                        bufs,
                                        gm,
                                        r1_nload,
                                        slot_k1,
                                        dtype_in,
                                        phase0,
                                        phase1,
                                        phase0_free,
                                        256 if overlap_folded_pv else 384,
                                        split_columns=center_pair_tail,
                                        split_prefix=trailing_tail_queries,
                                    )
                                else:
                                    load_k_ptr(sync, bufs, gm, r1_nload, slot_k1, dtype_in)
                    elif folded and r1_iscmp == -1:
                        _csa_load_cyclic_ori(
                            sync,
                            bufs,
                            ori_kv,
                            ori_bt,
                            r1_start,
                            cached_ori_end,
                            slot_k1,
                            dtype_in,
                            ori_pa_block_size,
                            ori_pa_stride,
                            ori_free,
                            cached_ori_columns,
                            query_panels=(q, r1_task, m, xg1 == 0) if alias_query else None,
                            reserved_slot=share_partial_rows and r1_link == 4,
                        )
                        cached_ori_end = r1_start + KV_BLOCK
                    elif alias_query and r1_iscmp == -2:
                        _csa_load_original_with_borrowed_query(
                            sync,
                            bufs,
                            ori_kv,
                            ori_bt,
                            r1_start,
                            slot_k1,
                            ori_pa_block_size,
                            ori_pa_stride,
                            q,
                            r1_task,
                            m,
                            r2_slot,
                        )
                    elif folded:
                        _csa_load_full_ori(
                            sync,
                            bufs,
                            ori_kv,
                            ori_bt,
                            r1_start,
                            slot_k1,
                            dtype_in,
                            ori_pa_block_size,
                            ori_pa_stride,
                        )
                    elif ori_pa_block_size > 0:
                        load_k_pa(
                            sync,
                            bufs,
                            ori_kv,
                            ori_bt,
                            r1_seq,
                            r1_start + r1_j * KV_BLOCK,
                            r1_nload,
                            slot_k1,
                            dtype_in,
                            ori_pa_block_size,
                            ori_pa_stride,
                            ori_pa_max_blocks,
                            ori_pa_pages,
                            fill_tail=(xg1 < KV_SLOTS).to(tla.Int32) if folded else tla.as_numeric(0),
                        )
                    else:
                        load_k(
                            sync,
                            bufs,
                            ori_kv,
                            r1_kvrow0,
                            r1_j,
                            r1_nload,
                            slot_k1,
                            dtype_in,
                        )
                elif g_split == 2:
                    if s2_budget > 0:
                        s2_budget = s2_budget - 1
                        split_g_mte2_pair(sync)
            if x >= qk_lag:
                if i < n_tiles + qk_lag:
                    xg2 = x - qk_lag
                    slot_s2 = xg2 - xg2 // P_SLOTS * P_SLOTS
                    slot_k2 = r2_slot if folded else xg2 % KV_SLOTS
                    slot_sum_rd = slot_s2
                    if r2_j > 0:
                        slot_sum_rd = 1 - slot_s2
                    q_nta2 = (r2_task >= q_bn).to(tla.Int32) if split_decode else (r2_task - task0) // q_bn
                    qa2, qb2 = _query_half_slots(q_nta2)
                    if r2_j == 0 and (not folded):
                        goff2 = (r2_task - r2_task // g_split * g_split) * m
                        if split_decode and has_sinks == 1 and (r2_task >= q_bn) and (task0 % 2 == 1):
                            vec_init_from_sinks(
                                sync,
                                bufs,
                                sinks,
                                m,
                                rows,
                                goff2,
                                0,
                                slot_sum=slot_s2,
                                slot_max=slot_s2,
                            )
                        else:
                            vec_init_from_sinks(
                                sync,
                                bufs,
                                sinks,
                                m,
                                rows,
                                goff2,
                                has_sinks,
                                slot_sum=slot_s2,
                                slot_max=slot_s2,
                            )
                    if folded:
                        process_vec1_csa(
                            sync,
                            bufs,
                            softmax_scale,
                            r2_nvalid,
                            m,
                            rows,
                            dtype_in,
                            slot_s2,
                            slot_s2,
                            slot_sum_rd,
                            cmp_phy,
                            r2_task * idx_width + (r2_start if r2_start >= 0 else tla.as_numeric(0)),
                            r2_iscmp == 1 and r2_start >= 0,
                            cached_initial=True,
                            first_tile=r2_j == 0,
                            compact_probabilities=compact_probabilities,
                            single_p_l1=single_p_l1,
                        )
                    elif direct_kv:
                        process_vec1_csa(
                            sync,
                            bufs,
                            softmax_scale,
                            r2_nvalid,
                            m,
                            rows,
                            dtype_in,
                            slot_s2,
                            slot_s2,
                            slot_sum_rd,
                            cmp_phy,
                            0,
                            False,
                            use_weights=False,
                            one_ub_score=bulk_record,
                        )
                    else:
                        process_vec1(
                            sync,
                            bufs,
                            softmax_scale,
                            r2_nvalid,
                            m,
                            rows,
                            dtype_in,
                            slot_s=slot_s2,
                            slot_p=slot_s2,
                            slot_sum_rd=slot_sum_rd,
                            slot_max_rd=slot_sum_rd,
                        )
                    phased = (
                        folded
                        and r2_iscmp == 1
                        and (r2_nvalid > 64)
                        and (r2_link < 2 if share_partial_rows else r2_link != 2)
                    )
                    alias_query_slot = None
                    if tla.const_expr(alias_query):
                        alias_query_slot = (
                            r1_slot
                            if r2_link == 2 or (share_partial_rows and r2_link == 3)
                            else r3_slot
                            if r2_iscmp == -2
                            else r2_slot
                        )
                    prefetched_k = overlap_folded_pv and not prefetch_folded_v
                    pv0 = (
                        (
                            x >= qk_lag + 1,
                            r3_slot,
                            r3_nvalid,
                            r3_iscmp,
                            ori_free,
                            single_probability_bank,
                        )
                        if prefetch_folded_v
                        else None
                    )
                    if r2_nvalid <= SHARE_ROWS:
                        width_2 = _align16(r2_nvalid)
                        iterate_bmm1(
                            sync,
                            bufs,
                            slot_k2,
                            m,
                            r2_j + 1 == r2_nt,
                            r2_j == 0,
                            dtype_in,
                            slot_s=slot_s2,
                            q_slot_a=0 if folded else qa2,
                            q_slot_b=1 if folded else qb2,
                            n_blk=width_2,
                            direct_kv=direct_kv,
                            phase0_free=phase0_free,
                            phase0=phase0,
                            phase1=phase1,
                            phased=phased,
                            keep_q=folded or shared_pair,
                            reuse_k=folded and (r2_link == 2 or (share_partial_rows and r2_link == 3)),
                            q_prefix_free=q_prefix_free,
                            cached_ori=folded and r2_iscmp == -1,
                            unit_sync=overlap_folded_pv,
                            pv0=pv0,
                            keep_q_suffix=keep_folded_q_suffix,
                            prefetched_k=prefetched_k,
                            one_ub_score=bulk_record,
                            cached_ori_columns=cached_ori_columns,
                            alias_query_slot=alias_query_slot,
                            split_rows=False,
                        )
                    else:
                        iterate_bmm1(
                            sync,
                            bufs,
                            slot_k2,
                            m,
                            r2_j + 1 == r2_nt,
                            r2_j == 0,
                            dtype_in,
                            slot_s=slot_s2,
                            q_slot_a=0 if folded else qa2,
                            q_slot_b=1 if folded else qb2,
                            direct_kv=direct_kv,
                            phase0_free=phase0_free,
                            phase0=phase0,
                            phase1=phase1,
                            phased=phased,
                            keep_q=folded or shared_pair,
                            reuse_k=folded and (r2_link == 2 or (share_partial_rows and r2_link == 3)),
                            q_prefix_free=q_prefix_free,
                            cached_ori=folded and r2_iscmp == -1,
                            unit_sync=overlap_folded_pv,
                            pv0=pv0,
                            keep_q_suffix=keep_folded_q_suffix,
                            prefetched_k=prefetched_k,
                            one_ub_score=bulk_record,
                            cached_ori_columns=cached_ori_columns,
                            alias_query_slot=alias_query_slot,
                            split_rows=share_partial_rows and r2_link == 3,
                        )
                    following_task = total_tasks
                    if trailing_tail_queries:
                        last_paired_query = linear_begin + n_steps - warm_steps - 1
                        following_single = total_tasks - paired_prefix + first_single
                        following_task = (
                            r2_task + 1
                            if r2_task < last_paired_query
                            else following_single
                            if warm_steps > 0 and r2_task == last_paired_query
                            else total_tasks
                        )
                    else:
                        following_task = (
                            (linear_begin if r2_task < paired_prefix else r2_task + 1)
                            if arithmetic_tail_setup
                            else r2_kvrow0
                            if paired_fold
                            else r2_task + q_bn
                        )
                    prefetch_limit = linear_begin + n_steps - warm_steps if arithmetic_tail_setup else total_tasks
                    if folded and not alias_query and r2_j == 0 and (following_task < prefetch_limit):
                        _csa_prefetch_q_half(sync, bufs, q, following_task, 0, False, q_prefix_free)
                    if not alias_query and r2_j + 1 == r2_nt:
                        if i < n_tiles + qk_lag - 1:
                            next_task = r1_task if split_decode else following_task
                            qn_p = q_nta2 + 1
                            if direct_kv:
                                next_task = r0_task
                                if not split_decode:
                                    qn_p = (next_task - task0) // q_bn
                            qap, qbp = _query_half_slots(qn_p)
                            if folded:
                                _csa_prefetch_q_half(sync, bufs, q, next_task, 1, True)
                            else:
                                load_q(
                                    sync,
                                    bufs,
                                    q,
                                    next_task,
                                    m,
                                    dtype_in,
                                    slot_a=qap,
                                    slot_b=qbp,
                                )
            if x >= qk_lag + 1:
                xg3 = x - (qk_lag + 1)
                slot_k3 = r3_slot if folded else xg3 % KV_SLOTS
                slot_p3 = xg3 - xg3 // P_SLOTS * P_SLOTS
                if not folded:
                    wait_p_ready(sync)
                first_pv = r3_j == 0
                finish_pv = r3_j + 1 == r3_nt and (not split_decode or r3_task < q_bn)
                if overlap_folded_pv:
                    first_v_loaded = i < n_tiles + qk_lag if prefetch_folded_v else False
                    wait_single_p = True
                    signal_single_p = True
                    if linear_pair_rows:
                        drain_pair = step == n_steps and g_done > 1
                        wait_single_p = drain_pair and i == n_body - 1
                        signal_single_p = drain_pair and i == n_body - 2

                    def issue_pv(width, compact, cached, columns=D_CHUNK, split_rows=False):
                        _csa_issue_folded_pv_tile(
                            sync,
                            bufs,
                            out,
                            lse,
                            r3_task,
                            m,
                            rows,
                            dtype_in,
                            slot_k3,
                            slot_p3,
                            width,
                            compact,
                            cached,
                            ori_free,
                            first_pv,
                            finish_pv,
                            enable_lse == 1,
                            o_free_right,
                            o_ready_right,
                            single_p_free,
                            columns=columns,
                            first_v_loaded=first_v_loaded,
                            wait_single_p=wait_single_p,
                            signal_single_p=signal_single_p,
                            early_lse=early_lse,
                            terminal_output_event=single_probability_bank,
                            single_p_l1=single_p_l1,
                            cached_ori_columns=cached_ori_columns,
                            split_rows=split_rows,
                        )

                    if single_probability_bank and r3_iscmp == 1 and r3_nvalid <= 64:
                        width = _align16(r3_nvalid)
                        issue_pv(width, True, False, HEAD_DIM // 2)
                    elif r3_nvalid > SHARE_ROWS:
                        issue_pv(
                            KV_BLOCK,
                            False,
                            r3_iscmp == -1,
                            split_rows=share_partial_rows and r3_link == 3,
                        )
                    elif r3_nvalid <= 16:
                        issue_pv(16, True, r3_iscmp == -1)
                    elif r3_nvalid <= 32:
                        issue_pv(32, True, r3_iscmp == -1)
                    else:
                        width = _align16(r3_nvalid)
                        issue_pv(width, True, r3_iscmp == -1)
                else:
                    for ordinary_pv_segment in (0, 1, 2, 3):
                        if folded and r3_nvalid <= 16:
                            iterate_bmm2_seg(
                                sync,
                                bufs,
                                ordinary_pv_segment,
                                slot_k3,
                                m,
                                dtype_in,
                                slot_p=slot_p3,
                                n_k=16,
                                compact=True,
                                preload_v=True,
                                cached_ori=r3_iscmp == -1,
                                ori_free=ori_free,
                            )
                        elif folded and r3_nvalid <= 32:
                            iterate_bmm2_seg(
                                sync,
                                bufs,
                                ordinary_pv_segment,
                                slot_k3,
                                m,
                                dtype_in,
                                slot_p=slot_p3,
                                n_k=32,
                                compact=True,
                                preload_v=True,
                                cached_ori=r3_iscmp == -1,
                                ori_free=ori_free,
                            )
                        elif (folded or direct_kv) and r3_nvalid <= SHARE_ROWS:
                            width_3 = _align16(r3_nvalid)
                            iterate_bmm2_seg(
                                sync,
                                bufs,
                                ordinary_pv_segment,
                                slot_k3,
                                m,
                                dtype_in,
                                slot_p=slot_p3,
                                n_k=width_3,
                                compact=True,
                                preload_v=folded,
                                cached_ori=folded and r3_iscmp == -1,
                                ori_free=ori_free,
                            )
                        else:
                            iterate_bmm2_seg(
                                sync,
                                bufs,
                                ordinary_pv_segment,
                                slot_k3,
                                m,
                                dtype_in,
                                slot_p=slot_p3,
                                preload_v=folded,
                                cached_ori=folded and r3_iscmp == -1,
                                ori_free=ori_free,
                            )
                if direct_kv:
                    with tla.cube():
                        _set_both_aiv(sync.kv_l1_free, tla.pipes.MTE1)
                if folded or direct_kv:
                    if folded and r3_link != 1:
                        release_k(sync, slot_k3)
                    if not overlap_folded_pv:
                        iterate_bmm2_fixpipe(sync, bufs, m, start_output=first_pv)
                        _csa_pv_update(
                            sync,
                            bufs,
                            out,
                            lse,
                            r3_task,
                            m,
                            rows,
                            slot_p3,
                            dtype_in,
                            first_pv,
                            finish_pv,
                            folded,
                            enable_lse == 1,
                        )
                else:
                    iterate_bmm2_fixpipe(sync, bufs, m)
                    fresh_v3 = r3_j == 0
                    for seg in (0, 1, 2, 3):
                        process_vec2_seg(
                            sync,
                            bufs,
                            seg,
                            m,
                            rows,
                            dtype_in,
                            fresh_v3,
                            slot_dm=slot_p3,
                        )
                    release_k(sync, slot_k3)
                if r3_j + 1 == r3_nt:
                    if split_decode and r3_task >= q_bn:
                        local_slot = slot_p3
                    else:
                        if not (folded or direct_kv):
                            bmm2_data_copy_out(
                                sync,
                                bufs,
                                out,
                                r3_task,
                                m,
                                rows,
                                dtype_in,
                                slot_sum=slot_p3,
                            )
                        if enable_lse == 1 and (not (folded or direct_kv)):
                            lse_copy_out(
                                sync,
                                bufs,
                                lse,
                                r3_task,
                                m,
                                rows,
                                slot=slot_p3,
                                row_base=r3_task // g_split * head_num
                                + (r3_task - r3_task // g_split * g_split) * half_g,
                            )
            if overlap_folded_pv and not prefetch_folded_v:
                if x >= 1 and i < n_tiles + 1:
                    early_phase = (
                        (r1_iscmp == 1) and (r1_nvalid > 64) and (r1_link < 2 if share_partial_rows else r1_link != 2)
                    )
                    if r1_nvalid > SHARE_ROWS:
                        _csa_prefetch_score_k(
                            sync,
                            bufs,
                            r1_slot,
                            KV_BLOCK,
                            dtype_in,
                            phase0,
                            phase1,
                            phase0_free,
                            early_phase,
                            r1_link == 2 or (share_partial_rows and r1_link == 3),
                            r1_iscmp == -1,
                            split_rows=share_partial_rows and r1_link == 3,
                            private_ready=private_ready,
                        )
                    else:
                        early_width = _align16(r1_nvalid)
                        _csa_prefetch_score_k(
                            sync,
                            bufs,
                            r1_slot,
                            early_width,
                            dtype_in,
                            phase0,
                            phase1,
                            phase0_free,
                            early_phase,
                            r1_link == 2 or (share_partial_rows and r1_link == 3),
                            r1_iscmp == -1,
                            split_rows=False,
                        )
            rt = r2_task
            r3_task = rt
            rt = r2_j
            r3_j = rt
            rt = r2_nt
            r3_nt = rt
            rt = r2_nvalid
            r3_nvalid = rt
            rt = r2_iscmp
            r3_iscmp = rt
            r3_slot = r2_slot
            r3_link = r2_link
            if direct_kv:
                if i < n_tiles:
                    r2_task = r0_task
                    r2_j = r0_j
                    r2_nt = r0_nt
                    r2_nvalid = r0_nvalid
            else:
                r2_task = r1_task
                r2_j = r1_j
                r2_nt = r1_nt
                r2_nvalid = r1_nvalid
                r2_kvrow0 = r1_kvrow0
                r2_start = r1_start
                r2_iscmp = r1_iscmp
                r2_slot = r1_slot
                r2_link = r1_link
                if i < n_tiles:
                    r1_task = r0_task
                    r1_j = r0_j
                    r1_nt = r0_nt
                    r1_nvalid = r0_nvalid
                    r1_nload = r0_nload
                    r1_kvrow0 = r0_kvrow0
                    r1_start = r0_start
                    r1_iscmp = r0_iscmp
                    r1_slot = r0_slot
                    r1_link = r0_link
                    r1_seq = r0_seq
        g_done = g_done + n_tiles
    if split_decode:
        pair = task0 // 2
        if task0 < split_cores and task0 % 2 == 1:
            _publish_decode_partition(
                sync,
                bufs,
                ws,
                cmp_phy,
                pair,
                rows,
                local_slot,
                second_partition_nonempty == 1,
            )
        with tla.vector():
            _decode_vector_barrier()
        if task0 < split_cores and task0 % 2 == 0:
            _merge_decode_partition(
                sync,
                bufs,
                ws,
                cmp_phy,
                out,
                lse,
                pair,
                q_bn + pair,
                rows,
                local_slot,
                enable_lse == 1,
                dtype_in,
            )
    if g_split == 2:
        for _k in tla.range(s2_budget):
            if shared_pair:
                # Shared-slot epilogue: whole-core barrier so both paired cores finish all ws traffic.
                pair_rendezvous(sync)
            else:
                split_g_mte2_pair(sync)


HCA_PRELOAD_NUM = 2


@tla.kernel
def sparse_flash_mla_hca_kernel(
    q: tla.Tensor,
    ori_kv: tla.Tensor,
    cmp_kv: tla.Tensor,
    ori_bt: tla.Tensor,
    cmp_bt: tla.Tensor,
    cu_q: tla.Tensor,
    cu_kv: tla.Tensor,
    cu_cmp: tla.Tensor,
    resid: tla.Tensor,
    sinks: tla.Tensor,
    out: tla.Tensor,
    lse: tla.Tensor,
    tiling: tla.Tensor,
    softmax_scale: tla.Float32,
    head_num: tla.Constexpr[int],
    head_dim: tla.Constexpr[int],
    num_seqs: tla.Constexpr[int],
    cmp_ratio: tla.Constexpr[int],
    cmp_mask_mode: tla.Constexpr[int],
    ori_mask_mode: tla.Constexpr[int],
    ori_win_left: tla.Constexpr[int],
    ori_win_right: tla.Constexpr[int],
    ori_pa_block_size: tla.Constexpr[int],
    ori_pa_stride: tla.Constexpr[int],
    ori_pa_max_blocks: tla.Constexpr[int],
    ori_pa_pages: tla.Constexpr[int],
    cmp_pa_block_size: tla.Constexpr[int],
    cmp_pa_stride: tla.Constexpr[int],
    cmp_pa_max_blocks: tla.Constexpr[int],
    cmp_pa_pages: tla.Constexpr[int],
    g_split: tla.Constexpr[int],
    has_sinks: tla.Constexpr[int],
    enable_lse: tla.Constexpr[int],
    cmp_blk: tla.Constexpr[int],
    preprocessing: _KvPreparation | None = None,
) -> None:
    c1 = 1
    c2 = 2
    dtype_in = q.ptr.dtype
    odd_g = g_split == 2 and head_num % g_split != 0
    half_g = (head_num + 1) // 2 if g_split == 2 else head_num
    m = half_g + half_g % 2 if odd_g else head_num // g_split
    rows = m - m // 2
    row_cap = m if odd_g else None
    odd_mode = 1 if odd_g else 0
    sink_cap = (head_num + 7) // 8 * 8 if odd_g else 0
    sync = declare_sync(need_lse_war=enable_lse == 1)
    ub_storage = None
    if tla.const_expr(preprocessing is not None):
        ub_storage = tla.allocate(_ATTENTION_UB_BYTES, tla.UInt8, tla.AddressSpace.ub, 256)
        _prepare_kv_phase(preprocessing, ori_kv, cmp_kv, ub_storage)
    bufs = alloc_buffers(
        dtype_in,
        row_cap,
        sink_cap if sink_cap > 0 else None,
        ub_arena=_phase_view(ub_storage),
        keep_q=True,
    )
    init_sync(sync)
    init_sync_preload(sync)
    need_init = compute_need_init(cu_q, cu_kv, num_seqs, ori_mask_mode, 0)
    clean_output(
        sync,
        bufs,
        out,
        lse,
        need_init,
        cu_q[num_seqs] * head_num * HEAD_DIM,
        0,
        enable_lse,
        dtype_in,
        head_dim=HEAD_DIM,
    )
    if need_init == 1:
        with tla.cube():
            sync_all_cores_aic()
        with tla.vector():
            sync_all_cores_aiv()
    total_tasks = cu_q[num_seqs] * g_split
    task0 = tla.arch.block_idx()
    q_bn = tla.arch.block_num()
    g_k = tla.as_numeric(0)
    p_task = task0
    p_nt = tla.as_numeric(1)
    p_no = tla.as_numeric(1)
    p_cend = tla.as_numeric(0)
    p_ol = tla.as_numeric(KV_BLOCK)
    p_rb = tla.as_numeric(0)
    p_vm = tla.as_numeric(0)
    p_goff = tla.as_numeric(0)
    pp_task = task0
    pp_nt = tla.as_numeric(1)
    pp_no = tla.as_numeric(1)
    pp_rb = tla.as_numeric(0)
    pp_vm = tla.as_numeric(0)
    for task in tla.range(task0, total_tasks, q_bn):
        tok, seq, rowq = _locate_query(cu_q, task, g_split, num_seqs)
        q_len = cu_q[seq + 1] - cu_q[seq]
        kv_len = cu_kv[seq + 1] - cu_kv[seq]
        cmp_len = cu_cmp[seq + 1] - cu_cmp[seq]
        causal_offset = kv_len - q_len
        next_tok = kv_len
        pre_tok = q_len
        if ori_mask_mode == 3:
            next_tok = causal_offset
            pre_tok = q_len
        elif ori_mask_mode == 4:
            if ori_win_left == -1:
                pre_tok = q_len
            else:
                pre_tok = ori_win_left - causal_offset
            if ori_win_right == -1:
                next_tok = kv_len
            else:
                next_tok = causal_offset + ori_win_right
            if pre_tok > q_len:
                pre_tok = q_len
        ori_start = rowq - pre_tok
        ori_start = _clamp_row_count(ori_start, kv_len)
        ori_end = rowq + next_tok + 1
        ori_end = _clamp_row_count(ori_end, kv_len)
        ori_lines = ori_end - ori_start
        if ori_lines < 0:
            ori_lines = tla.as_numeric(0)
        n_ori_tiles = (ori_lines + KV_BLOCK - 1) // KV_BLOCK
        next_cmp = cmp_len * cmp_ratio
        if cmp_mask_mode != 0:
            next_cmp = cmp_len * cmp_ratio + resid[seq] - q_len
        # With a causal compressed mask the reference exposes every compressed
        # row (the sample golden does the same). Flooring (pos+1+next_cmp)/ratio
        # drops the block that straddles the causal edge, which showed up as a
        # 2~4% output error on the small-head HCA cases.
        cmp_end = cmp_len if cmp_mask_mode != 0 else (rowq + 1 + next_cmp) // cmp_ratio
        cmp_end = _clamp_row_count(cmp_end, cmp_len)
        n_cmp_tiles = (cmp_end + cmp_blk - 1) // cmp_blk
        n_tiles = n_ori_tiles + n_cmp_tiles
        kv_row0 = cu_kv[seq] + ori_start
        cmp_row0 = cu_cmp[seq]
        half = task - tok * g_split
        g_off = half * half_g
        valid_m = half_g
        if half != 0:
            valid_m = head_num - half_g
        q_row_base = tok * head_num + g_off
        n_task = (task - task0) // q_bn
        q_slot_a, q_slot_b = _query_half_slots(n_task)
        nx_task = task + q_bn
        nx_done = 0
        if nx_task < total_tasks:
            nx_done = 1
        if g_k == 0:
            load_q(
                sync,
                bufs,
                q,
                task,
                m,
                dtype_in,
                row_base=q_row_base,
                slot_a=q_slot_a,
                slot_b=q_slot_b,
            )
        drain = 0
        if nx_done == 0:
            drain = HCA_PRELOAD_NUM
        for i in tla.range(n_tiles + drain):
            x = g_k + i
            if i < n_tiles:
                slot_k0 = x - x // KV_SLOTS * KV_SLOTS
                n_load0 = tla.as_numeric(0)
                if i < n_ori_tiles:
                    n_load0 = ori_lines - i * KV_BLOCK
                    n_load0 = _clamp_row_count(n_load0, KV_BLOCK)
                    if ori_pa_block_size > 0:
                        load_k_pa(
                            sync,
                            bufs,
                            ori_kv,
                            ori_bt,
                            seq,
                            ori_start + i * KV_BLOCK,
                            n_load0,
                            slot_k0,
                            dtype_in,
                            ori_pa_block_size,
                            ori_pa_stride,
                            ori_pa_max_blocks,
                            ori_pa_pages,
                        )
                    else:
                        load_k(sync, bufs, ori_kv, kv_row0, i, n_load0, slot_k0, dtype_in)
                else:
                    n_load0 = cmp_end - (i - n_ori_tiles) * cmp_blk
                    n_load0 = _clamp_row_count(n_load0, cmp_blk)
                    if cmp_pa_block_size > 0:
                        load_k_pa(
                            sync,
                            bufs,
                            cmp_kv,
                            cmp_bt,
                            seq,
                            (i - n_ori_tiles) * cmp_blk,
                            n_load0,
                            slot_k0,
                            dtype_in,
                            cmp_pa_block_size,
                            cmp_pa_stride,
                            cmp_pa_max_blocks,
                            cmp_pa_pages,
                        )
                    else:
                        load_k(
                            sync,
                            bufs,
                            cmp_kv,
                            cmp_row0,
                            i - n_ori_tiles,
                            n_load0,
                            slot_k0,
                            dtype_in,
                            blk=cmp_blk,
                        )
            if x >= c1:
                if i != n_tiles + c1:
                    j1 = i - c1
                    nt1 = n_tiles
                    no1 = n_ori_tiles
                    cend1 = cmp_end
                    ol1 = ori_lines
                    nta1 = n_task
                    goff1 = g_off
                    pft_task = nx_task
                    pft_ok = nx_done
                    if i < c1:
                        j1 = p_nt - 1
                        nt1 = p_nt
                        no1 = p_no
                        cend1 = p_cend
                        ol1 = p_ol
                        nta1 = (p_task - task0) // q_bn
                        goff1 = p_goff
                        pft_task = task
                        pft_ok = 1
                    n_valid1 = tla.as_numeric(0)
                    if j1 < no1:
                        n_valid1 = ol1 - j1 * KV_BLOCK
                        if n_valid1 > KV_BLOCK:
                            n_valid1 = tla.as_numeric(KV_BLOCK)
                    else:
                        n_valid1 = cend1 - (j1 - no1) * cmp_blk
                        if n_valid1 > cmp_blk:
                            n_valid1 = tla.as_numeric(cmp_blk)
                    q_slot_a1, q_slot_b1 = _query_half_slots(nta1)
                    xg1 = x - c1
                    slot_k1 = xg1 - xg1 // KV_SLOTS * KV_SLOTS
                    slot_s1 = xg1 - xg1 // HCA_PRELOAD_NUM * HCA_PRELOAD_NUM
                    slot_sum_rd = slot_s1
                    if j1 != 0:
                        slot_sum_rd = slot_s1 + 1
                        if slot_sum_rd > 1:
                            slot_sum_rd = slot_sum_rd - 2
                    if j1 == 0:
                        vec_init_from_sinks(
                            sync,
                            bufs,
                            sinks,
                            m,
                            rows,
                            goff1,
                            has_sinks,
                            sink_cap,
                            slot_sum=slot_s1,
                            slot_max=slot_s1,
                        )
                    process_vec1(
                        sync,
                        bufs,
                        softmax_scale,
                        n_valid1,
                        m,
                        rows,
                        dtype_in,
                        slot_s=slot_s1,
                        slot_p=slot_s1,
                        slot_sum_rd=slot_sum_rd,
                        slot_max_rd=slot_sum_rd,
                    )
                    is_first1 = j1 == 0
                    is_last1 = j1 + c1 == nt1
                    if j1 < no1:
                        iterate_bmm1(
                            sync,
                            bufs,
                            slot_k1,
                            m,
                            is_last1,
                            is_first1,
                            dtype_in,
                            slot_s=slot_s1,
                            q_slot_a=q_slot_a1,
                            q_slot_b=q_slot_b1,
                            keep_q=True,
                        )
                    else:
                        iterate_bmm1(
                            sync,
                            bufs,
                            slot_k1,
                            m,
                            is_last1,
                            is_first1,
                            dtype_in,
                            slot_s=slot_s1,
                            q_slot_a=q_slot_a1,
                            q_slot_b=q_slot_b1,
                            n_blk=cmp_blk,
                            keep_q=True,
                        )
                    if is_last1:
                        if pft_ok == 1:
                            pft_n = (pft_task - task0) // q_bn
                            pft_sa, pft_sb = _query_half_slots(pft_n)
                            pft_tok = pft_task // g_split
                            pft_half = pft_task - pft_tok * g_split
                            load_q(
                                sync,
                                bufs,
                                q,
                                pft_task,
                                m,
                                dtype_in,
                                row_base=pft_tok * head_num + pft_half * half_g,
                                slot_a=pft_sa,
                                slot_b=pft_sb,
                            )
            if x >= c2:
                j2 = i - c2
                nt2 = n_tiles
                no2 = n_ori_tiles
                task2 = task
                rb2 = q_row_base
                vm2 = valid_m
                if i < c2:
                    if i == c1:
                        j2 = p_nt - 1
                        nt2 = p_nt
                        no2 = p_no
                        task2 = p_task
                        rb2 = p_rb
                        vm2 = p_vm
                    elif p_nt >= 2:
                        j2 = p_nt - 2
                        nt2 = p_nt
                        no2 = p_no
                        task2 = p_task
                        rb2 = p_rb
                        vm2 = p_vm
                    else:
                        j2 = pp_nt - 1
                        nt2 = pp_nt
                        no2 = pp_no
                        task2 = pp_task
                        rb2 = pp_rb
                        vm2 = pp_vm
                xg2 = x - c2
                slot_k2 = xg2 - xg2 // KV_SLOTS * KV_SLOTS
                slot_p2 = xg2 - xg2 // HCA_PRELOAD_NUM * HCA_PRELOAD_NUM
                wait_p_ready(sync)
                if j2 < no2:
                    iterate_bmm2_seg(sync, bufs, 0, slot_k2, m, dtype_in, slot_p=slot_p2)
                    iterate_bmm2_seg(sync, bufs, 1, slot_k2, m, dtype_in, slot_p=slot_p2)
                    iterate_bmm2_seg(sync, bufs, 2, slot_k2, m, dtype_in, slot_p=slot_p2)
                    iterate_bmm2_seg(sync, bufs, 3, slot_k2, m, dtype_in, slot_p=slot_p2)
                else:
                    iterate_bmm2_seg(sync, bufs, 0, slot_k2, m, dtype_in, slot_p=slot_p2, n_k=cmp_blk)
                    iterate_bmm2_seg(sync, bufs, 1, slot_k2, m, dtype_in, slot_p=slot_p2, n_k=cmp_blk)
                    iterate_bmm2_seg(sync, bufs, 2, slot_k2, m, dtype_in, slot_p=slot_p2, n_k=cmp_blk)
                    iterate_bmm2_seg(sync, bufs, 3, slot_k2, m, dtype_in, slot_p=slot_p2, n_k=cmp_blk)
                iterate_bmm2_fixpipe(sync, bufs, m)
                fresh_v2 = j2 == 0
                for seg in (0, 1, 2, 3):
                    process_vec2_seg(sync, bufs, seg, m, rows, dtype_in, fresh_v2, slot_dm=slot_p2)
                release_k(sync, slot_k2)
                if j2 + c1 == nt2:
                    bmm2_data_copy_out(
                        sync,
                        bufs,
                        out,
                        task2,
                        m,
                        rows,
                        dtype_in,
                        row_base=rb2,
                        valid_rows=vm2,
                        odd_mode=odd_mode,
                        slot_sum=slot_p2,
                    )
                    if enable_lse == 1:
                        lse_copy_out(
                            sync,
                            bufs,
                            lse,
                            task2,
                            m,
                            rows,
                            slot=slot_p2,
                            row_base=rb2,
                            valid_rows=vm2 if odd_mode == 1 else None,
                        )
        pp_task = p_task
        pp_nt = p_nt
        pp_no = p_no
        pp_rb = p_rb
        pp_vm = p_vm
        p_task = task
        p_nt = n_tiles
        p_no = n_ori_tiles
        p_cend = cmp_end
        p_ol = ori_lines
        p_rb = q_row_base
        p_vm = valid_m
        p_goff = g_off
        g_k = g_k + n_tiles


SWA_PRELOAD_NUM = 2


@tla.jit
def _original_window(
    rowq,
    q_len,
    kv_len,
    mask_mode: tla.Constexpr[int],
    left: tla.Constexpr[int],
    right: tla.Constexpr[int],
):
    """Return the clipped original-KV interval and its visible row count."""
    causal_offset = kv_len - q_len
    next_tok = kv_len
    pre_tok = q_len
    if mask_mode == 3:
        next_tok = causal_offset
        pre_tok = q_len
    elif mask_mode == 4:
        if left == -1:
            pre_tok = q_len
        else:
            pre_tok = left - causal_offset
        if right == -1:
            next_tok = kv_len
        else:
            next_tok = causal_offset + right
        if pre_tok > q_len:
            pre_tok = q_len
    end_idx = rowq + next_tok + 1
    end_idx = _clamp_row_count(end_idx, kv_len)
    start_idx = rowq - pre_tok
    start_idx = _clamp_row_count(start_idx, kv_len)
    vis = end_idx - start_idx
    if vis < 0:
        vis = tla.as_numeric(0)
    return (start_idx, end_idx, vis)


@tla.jit
def _task_vis(
    cu_q,
    cu_kv,
    ct,
    g_split: tla.Constexpr[int],
    num_seqs: tla.Constexpr[int],
    ori_mask_mode: tla.Constexpr[int],
    ori_win_left: tla.Constexpr[int],
    ori_win_right: tla.Constexpr[int],
):
    tok = ct // g_split
    seq = tla.as_numeric(0)
    rowq = tok
    for bb in static_range(1, num_seqs):
        if tok >= cu_q[bb]:
            seq = bb
            rowq = tok - cu_q[bb]
    q_len = cu_q[seq + 1] - cu_q[seq]
    kv_len = cu_kv[seq + 1] - cu_kv[seq]
    _, _, vis = _original_window(rowq, q_len, kv_len, ori_mask_mode, ori_win_left, ori_win_right)
    return vis


@tla.jit
def _swa_load_quantized_window(
    sync,
    bufs,
    kv,
    bt,
    window_end,
    window_size,
    slot,
    reuse,
    page_size,
    seed_secondary=None,
):
    with tla.vector():
        group = 16
        pitch = group + 1
        remaining = KV_BLOCK
        logical = window_end - window_size
        if reuse:
            remaining = 2
            logical = window_end - remaining
        sub = tla.arch.sub_block_idx()
        half = remaining // 2
        start = logical + sub * half
        out = _k_slot_ptr(bufs, slot)
        raw = tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8)
        packed = tla.recast_ptr(bufs.ub_kv1, dtype=tla.UInt16)
        if tla.const_expr(seed_secondary is not None):
            if seed_secondary:
                packed = tla.recast_ptr(bufs.ub_otmp_full, dtype=tla.UInt16)
                pitch = half + 1
        input_lock = sync.m_dq_rec1
        packed_lock = sync.m_dq_out1
        done = tla.as_numeric(0)
        for step in tla.range((half + group - 1) // group + 1):
            if done < half:
                offset = (start + done) % KV_BLOCK
                count = half - done
                count = count if count < group else group
                count = count if count < KV_BLOCK - offset else KV_BLOCK - offset
                input_lock.lock(pipe=tla.pipes.MTE2)
                _single_query_load_records(raw, kv.ptr, bt.ptr, start + done, count, page_size)
                input_lock.unlock(pipe=tla.pipes.MTE2)
                input_lock.lock(pipe=tla.pipes.VECTOR)
                packed_lock.lock(pipe=tla.pipes.VECTOR)
                tile = packed
                if tla.const_expr(seed_secondary is not None):
                    if seed_secondary:
                        tile = packed + done * 16
                padded_rows = pitch - 1 if seed_secondary is None else count
                if bufs.l1_k.dtype == tla.Float16:
                    _pack_fp8_as_half_nz(tile, raw, count, pitch, padded_rows)
                else:
                    _single_query_dequant_nz(tile, raw, count, pitch, padded_rows)
                input_lock.unlock(pipe=tla.pipes.VECTOR)
                packed_lock.unlock(pipe=tla.pipes.VECTOR)
                packed_lock.lock(pipe=tla.pipes.MTE3)
                if step == 0:
                    _wait_both_aiv(sync.kv_l1_free, tla.pipes.MTE3)
                _single_query_insert_nz(
                    tla.recast_ptr(out + offset * 16, dtype=tla.UInt16),
                    tile,
                    count,
                    KV_BLOCK,
                    pitch,
                    HEAD_DIM,
                )
                packed_lock.unlock(pipe=tla.pipes.MTE3)
                done = done + count
        _set_both_aiv(sync.kv_stage_ready, tla.pipes.MTE3)
        if tla.const_expr(seed_secondary is not None):
            if seed_secondary:
                packed_lock.lock(pipe=tla.pipes.MTE3)
                _wait_both_aiv(sync.kv_l1_free, tla.pipes.MTE3)
                second = tla.recast_ptr(_k_slot_ptr(bufs, 1), dtype=tla.UInt16)
                # Leave the row written by the next query untouched.
                replaced = (window_end - start + KV_BLOCK) % KV_BLOCK
                copied = tla.as_numeric(0)
                for _ in tla.range_constexpr(3):
                    if copied == replaced:
                        copied = copied + 1
                    if copied < half:
                        second_offset = (start + copied) % KV_BLOCK
                        second_count = half - copied
                        if second_count > KV_BLOCK - second_offset:
                            second_count = KV_BLOCK - second_offset
                        if copied < replaced and second_count > replaced - copied:
                            second_count = replaced - copied
                        _single_query_insert_nz(
                            second + second_offset * 16,
                            packed + copied * 16,
                            second_count,
                            KV_BLOCK,
                            pitch,
                            HEAD_DIM,
                        )
                        copied = copied + second_count
                packed_lock.unlock(pipe=tla.pipes.MTE3)


@tla.jit
def _swa_refresh_two_rows(
    sync,
    bufs,
    kv,
    table,
    end,
    slot,
    seed,
    page,
    secondary: tla.Constexpr[bool] = False,
):
    with tla.vector():
        # Each subblock retains its row for the next slot.
        latest = end - 1
        owner = tla.arch.sub_block_idx() == latest % 2
        row = latest if secondary or owner else latest - 1
        raw = tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8)
        packed = tla.recast_ptr(bufs.ub_kv1, dtype=tla.UInt16)
        raw_lock = sync.m_dq_rec1
        packed_lock = sync.m_dq_out1
        one = tla.as_numeric(1)
        if owner or (seed and not secondary):
            raw_lock.lock(pipe=tla.pipes.MTE2)
            _single_query_load_records(raw, kv.ptr, table.ptr, row, one, page)
            raw_lock.unlock(pipe=tla.pipes.MTE2)
            raw_lock.lock(pipe=tla.pipes.VECTOR)
            packed_lock.lock(pipe=tla.pipes.VECTOR)
            if bufs.l1_k.dtype == tla.Float16:
                _pack_fp8_as_half_nz(packed, raw, one, one, 0)
            else:
                _single_query_dequant_nz(packed, raw, one, one, 0)
            raw_lock.unlock(pipe=tla.pipes.VECTOR)
            packed_lock.unlock(pipe=tla.pipes.VECTOR)
        if owner or not secondary:
            packed_lock.lock(pipe=tla.pipes.MTE3)
            if tla.const_expr(not secondary):
                _wait_both_aiv(sync.kv_l1_free, tla.pipes.MTE3)
            dst = _k_slot_ptr(bufs, slot) + row % KV_BLOCK * 16
            _single_query_insert_nz(
                tla.recast_ptr(dst, dtype=tla.UInt16),
                packed,
                one,
                KV_BLOCK,
                one,
                HEAD_DIM,
            )
            packed_lock.unlock(pipe=tla.pipes.MTE3)
        _set_both_aiv(sync.kv_stage_ready, tla.pipes.MTE3)


_SWA_NORMALIZED_SOURCE = r"""
#include "kernel_operator.h"
using namespace AscendC::MicroAPI;

static constexpr CastTrait swa_probs = {RegLayout::ZERO, SatMode::SAT,
                                       MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

template <bool FullWindow, bool LastHalf>
__simd_vf__ void NormalizeSwaRows(
    __ubuf__ float* scores, __ubuf__ float* sinks, __ubuf__ bfloat16_t* prob,
    __ubuf__ float* maxima, __ubuf__ float* sums, int32_t count, float scale) {
    constexpr uint16_t rows = 32;
    auto all = CreateMask<float, MaskPattern::ALL>();
    auto bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
    uint32_t one_lane = 1;
    auto one = UpdateMask<float>(one_lane);
    uint32_t n0 = count < 64 ? count : 64;
    uint32_t n1 = count > 64 ? count - 64 : 0;
    auto mask0 = UpdateMask<float>(n0);
    auto mask1 = UpdateMask<float>(n1);
    RegTensor<float> neg_inf, unity;
    Duplicate(neg_inf, -3.4028234663852886e38f);
    Duplicate(unity, 1.0f);
    UnalignRegForStore max_out, sum_out;
    for (uint16_t row = 0; row < rows; ++row) {
        RegTensor<float> sink, s0, s1, peak, finite, e0, e1, denom, inv;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(sink, sinks + row);
        LoadAlign(s0, scores + row * 128);
        Muls(s0, s0, scale, all);
        if constexpr (LastHalf) {
            LoadAlign(s1, scores + row * 128 + 64);
            Muls(s1, s1, scale, all);
            if constexpr (!FullWindow) Select(s1, s1, neg_inf, mask1);
            Max(finite, s0, s1, all);
        } else {
            Select(finite, s0, neg_inf, mask0);
        }
        ReduceMax(peak, finite, all);
        Duplicate(peak, peak, all);
        Max(peak, peak, sink, all);
        ExpSub(e0, s0, peak, mask0);
        if constexpr (LastHalf) {
            RegTensor<float> joined;
            ExpSub(e1, s1, peak, mask1);
            Add(joined, e0, e1, all);
            ReduceSum(denom, joined, all);
        } else {
            ReduceSum(denom, e0, all);
        }
        RegTensor<float> sink_prob;
        ExpSub(sink_prob, sink, peak, one);
        Add(denom, denom, sink_prob, one);
        Div(inv, unity, denom, one);
        Duplicate(inv, inv, all);
        RegTensor<bfloat16_t> p0, p1, packed, unused;
        Mul(e0, e0, inv, all);
        Cast<bfloat16_t, float, swa_probs>(p0, e0, all);
        if constexpr (LastHalf) {
            Mul(e1, e1, inv, all);
            Cast<bfloat16_t, float, swa_probs>(p1, e1, all);
        } else {
            Duplicate(p1, 0);
        }
        DeInterleave(packed, unused, p0, p1);
        auto* dst_row = prob + row * 16;
        StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
            dst_row, packed, rows, 1, bf16);
        StoreUnAlign(maxima, peak, max_out, 1);
        StoreUnAlign(sums, denom, sum_out, 1);
    }
    StoreUnAlignPost(maxima, max_out, 0);
    StoreUnAlignPost(sums, sum_out, 0);
}

extern "C" [aicore] __attribute__((always_inline)) void swa_normalize(
    uint64_t scores, uint64_t sink, uint64_t probs, uint64_t maxima, uint64_t sums,
    int32_t count, float scale) {
    auto* s = reinterpret_cast<__ubuf__ float*>(scores);
    auto* h = reinterpret_cast<__ubuf__ float*>(sink);
    auto* p = reinterpret_cast<__ubuf__ bfloat16_t*>(probs);
    auto* m = reinterpret_cast<__ubuf__ float*>(maxima);
    auto* z = reinterpret_cast<__ubuf__ float*>(sums);
    if (count == 128) {
        NormalizeSwaRows<true, true>(s, h, p, m, z, count, scale);
    } else if (count > 64) {
        NormalizeSwaRows<false, true>(s, h, p, m, z, count, scale);
    } else {
        NormalizeSwaRows<false, false>(s, h, p, m, z, count, scale);
    }
}
"""


@tla.extern(source=_SWA_NORMALIZED_SOURCE, name="swa_normalize")
def _swa_normalize(
    scores: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    sinks: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    probs: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    maxima: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    sums: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    count: tla.Int32,
    scale: tla.Float32,
) -> None: ...


_SWA_FP16_NORMALIZED_SOURCE = _SWA_NORMALIZED_SOURCE.replace("bfloat16_t", "half").replace(
    "void swa_normalize(", "void swa_normalize_half("
)


@tla.extern(source=_SWA_FP16_NORMALIZED_SOURCE, name="swa_normalize_half")
def _swa_normalize_half(
    scores: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    sinks: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    probs: tla.Pointer[tla.Float16, tla.AddressSpace.ub],
    maxima: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    sums: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    count: tla.Int32,
    scale: tla.Float32,
) -> None: ...


@tla.jit
def _swa_cache_sinks(sync, bufs, sinks, rows, has_sinks: tla.Constexpr[int]):
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        dst = _stats(bufs.ub_sink, rows)
        if has_sinks:
            src = _stats(sinks.ptr + sub * rows, rows)
            tla.copy(dst, src)
            _signal_pipe(sync.phy_m2v)
        else:
            with tla.vec.func(mode="simd"):
                live, _ = tla.update_mask(rows, dtype=tla.Float32)
                dst.store(tla.full(MIN_F, dtype=tla.Float32), mask=live)


@tla.jit
def _swa_process_normalized(sync, bufs, scale, valid, m, rows, dt, slot):
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        prob = _ub_p(bufs, rows)
        _wait_both_aiv(sync.s_ready, tla.pipes.VECTOR)
        sync.m_p.lock(pipe=tla.pipes.VECTOR)
        normalize = _swa_normalize_half if dt == tla.Float16 else _swa_normalize
        normalize(
            _ub_s(bufs, rows, slot).ptr,
            bufs.ub_sink,
            prob.ptr,
            _max(bufs, rows, slot).ptr,
            _sum(bufs, rows, slot).ptr,
            valid,
            scale,
        )
        _set_both_aiv(sync.s_free, tla.pipes.VECTOR)
        sync.m_p.unlock(pipe=tla.pipes.VECTOR)
        l1p = l1_p_tensor(bufs.l1_p + slot * Q_ROWS * KV_BLOCK, dt, m)
        dst = _matrix_view(l1p, sub, 0, rows, KV_BLOCK)
        sync.m_p.lock(pipe=tla.pipes.MTE3)
        _signal_pipe(sync.p_data_ready)
        tla.copy(dst, prob)
        sync.m_p.unlock(pipe=tla.pipes.MTE3)
        _set_both_aiv(sync.p_ready, tla.pipes.MTE3)


@tla.jit
def _swa_store_normalized_lse(sync, bufs, lse, task, m, rows, slot):
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        stats_layout = _vector_layout(VL, 1)
        mx = tla.make_tensor(bufs.ub_max + slot * rows, stats_layout)
        z = tla.make_tensor(bufs.ub_sum + slot * rows, stats_layout)
        ub_lse = tla.make_tensor(bufs.ub_dm + slot * rows, stats_layout)
        with tla.vec.func(mode="simd"):
            active, _ = tla.update_mask(rows, dtype=tla.Float32)
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
            lse_vec = tla.add(tla.log(z.load(), mask=active), mx.load(), mask=active)
            ub_lse.store(lse_vec, mask=active)
        _signal_pipe(sync.lse_v_mte3)
        target = _stats(lse.ptr + task * m + sub * rows, rows)
        tla.copy(target, _dm(bufs, rows, slot))
        _signal_pipe(sync.lse_mte3_v)


@tla.jit
def _swa_store_normalized_output(sync, bufs, out, task, m, cache_phases):
    with tla.cube():
        src = tla.make_tensor(
            bufs.l0c_o,
            tla.make_layout_with_tag((m, HEAD_DIM), tla.Float32, tla.arch.L0Clayout),
        )
        dst = tla.make_tensor(
            out.ptr + task * m * HEAD_DIM,
            tla.make_layout_with_tag((m, HEAD_DIM), out.ptr.dtype, tla.arch.RowMajor),
        )
        _signal_pipe(sync.o_mm_ready0)
        if task % _SWA_CACHE_WRITE_PHASES < cache_phases:
            tla.copy(dst, src, cache_policy=tla.params.CachePolicy.NORMAL)
        else:
            tla.copy(dst, src, cache_policy=tla.params.CachePolicy.DISABLE)
        tla.set_flag(sync.o_fix_done0)


@tla.jit
def _swa_load_tile(
    sync,
    bufs,
    kv,
    ori_bt,
    q,
    task,
    m,
    dtype_in,
    x,
    i,
    vis,
    seq,
    start_idx,
    end_idx,
    kv_row0,
    slots,
    rolling: tla.Constexpr[bool] = False,
    rolling_records: tla.Constexpr[bool] = False,
    reuse_initial_window: tla.Constexpr[bool] = False,
    any_after=0,
    ori_pa_block_size: tla.Constexpr[int] = 0,
    ori_pa_stride: tla.Constexpr[int] = 0,
    ori_pa_max_blocks: tla.Constexpr[int] = 0,
    ori_pa_pages: tla.Constexpr[int] = 0,
):
    """Fetch one KV tile (and its query panel when rolling) into its L1 slot."""
    n_load0 = vis - i * KV_BLOCK
    n_load0 = _clamp_row_count(n_load0, KV_BLOCK)
    slot_k0 = x - x // slots * slots
    if rolling:
        if slot_k0 == 0:
            load_rolling_q(sync, bufs, q, task, m, 0, bypass_cache=rolling_records)
        else:
            _swa_load_query_vector(sync, bufs, q, task, slot_k0)
        if rolling_records:
            if x >= slots:
                _swa_refresh_two_rows(
                    sync,
                    bufs,
                    kv,
                    ori_bt,
                    end_idx,
                    slot_k0,
                    x == slots,
                    ori_pa_block_size,
                )
            elif reuse_initial_window:
                if x == 1:
                    _swa_refresh_two_rows(
                        sync,
                        bufs,
                        kv,
                        ori_bt,
                        end_idx,
                        slot_k0,
                        False,
                        ori_pa_block_size,
                        secondary=True,
                    )
                else:
                    _swa_load_quantized_window(
                        sync,
                        bufs,
                        kv,
                        ori_bt,
                        end_idx,
                        n_load0,
                        slot_k0,
                        False,
                        ori_pa_block_size,
                        seed_secondary=any_after != 0,
                    )
            else:
                _swa_load_quantized_window(
                    sync,
                    bufs,
                    kv,
                    ori_bt,
                    end_idx,
                    n_load0,
                    slot_k0,
                    False,
                    ori_pa_block_size,
                )
        else:
            load_rolling_window(
                sync,
                bufs,
                kv,
                ori_bt,
                end_idx,
                n_load0,
                slot_k0,
                x >= slots,
                ori_pa_block_size,
                ori_pa_stride,
            )
    elif ori_pa_block_size > 0:
        ft = 1
        if i > 0:
            ft = tla.as_numeric(0)
        load_k_pa(
            sync,
            bufs,
            kv,
            ori_bt,
            seq,
            start_idx + i * KV_BLOCK,
            n_load0,
            slot_k0,
            dtype_in,
            ori_pa_block_size,
            ori_pa_stride,
            ori_pa_max_blocks,
            ori_pa_pages,
            fill_tail=ft,
        )
    else:
        load_k(sync, bufs, kv, kv_row0, i, n_load0, slot_k0, dtype_in)


@tla.jit
def _swa_load_tile_dim(
    sync,
    bufs,
    kv,
    ori_bt,
    seq,
    row_base,
    start_idx,
    n_load,
    slot,
    dtype_in,
    dim: tla.Constexpr[int] = 0,
    last: tla.Constexpr[bool] = False,
    ori_pa_block_size: tla.Constexpr[int] = 0,
    ori_pa_stride: tla.Constexpr[int] = 0,
    ori_pa_max_blocks: tla.Constexpr[int] = 0,
    ori_pa_pages: tla.Constexpr[int] = 0,
):
    """Load one 128-wide dim panel of a tile; the caller has already drained it.

    The wide-M path emits these right after the matching bmm2 segment, which is
    the point where that dim panel stops being read, so no KV free flag is used.
    """
    with tla.cube():
        l1k = l1_k_tensor(_k_slot_ptr(bufs, slot), dtype_in)
        if ori_pa_block_size > 0:
            done = tla.as_numeric(0)
            cur = start_idx
            for _p in static_range(ori_pa_pages):
                if done < n_load:
                    page = cur // ori_pa_block_size
                    rem = cur - page * ori_pa_block_size
                    phys = ori_bt[seq * ori_pa_max_blocks + page]
                    if phys < 0:
                        phys = tla.as_numeric(0)
                    cnt = ori_pa_block_size - rem
                    if done + cnt > n_load:
                        cnt = n_load - done
                    gm_k = _matrix_tensor(
                        kv.ptr + phys * ori_pa_stride + rem * HEAD_DIM + dim * D_CHUNK,
                        D_CHUNK,
                        cnt,
                        1,
                        HEAD_DIM,
                        tla.arch.ColumnMajor,
                    )
                    tla.copy(_matrix_tile(l1k, dim * D_CHUNK, done, D_CHUNK, cnt), gm_k)
                    done = done + cnt
                    cur = cur + cnt
        else:
            gm_k = _matrix_tensor(
                kv.ptr + row_base * HEAD_DIM + dim * D_CHUNK,
                D_CHUNK,
                n_load,
                1,
                HEAD_DIM,
                tla.arch.ColumnMajor,
            )
            tla.copy(_matrix_view(l1k, dim, 0, D_CHUNK, n_load), gm_k)
        if last:
            _k_slot_ready_set(sync, slot)


@tla.kernel
def sparse_flash_mla_swa_kernel(
    q: tla.Tensor,
    kv: tla.Tensor,
    ori_bt: tla.Tensor,
    sinks: tla.Tensor,
    cu_q: tla.Tensor,
    cu_kv: tla.Tensor,
    out: tla.Tensor,
    lse: tla.Tensor,
    tiling: tla.Tensor,
    bc_ws: tla.Tensor,
    softmax_scale: tla.Float32,
    head_num: tla.Constexpr[int],
    head_dim: tla.Constexpr[int],
    num_seqs: tla.Constexpr[int],
    ori_mask_mode: tla.Constexpr[int],
    ori_win_left: tla.Constexpr[int],
    ori_win_right: tla.Constexpr[int],
    ori_pa_block_size: tla.Constexpr[int],
    ori_pa_stride: tla.Constexpr[int],
    ori_pa_max_blocks: tla.Constexpr[int],
    ori_pa_pages: tla.Constexpr[int],
    g_split: tla.Constexpr[int],
    has_sinks: tla.Constexpr[int],
    enable_lse: tla.Constexpr[int],
    is_batch_consistency: tla.Constexpr[int],
    rolling: tla.Constexpr[bool] = False,
    rolling_records: tla.Constexpr[bool] = False,
    balance_task_ranges: tla.Constexpr[bool] = False,
    reuse_initial_window: tla.Constexpr[bool] = False,
    preprocessing: _KvPreparation | None = None,
) -> None:
    c1 = 1
    c2 = 2
    dtype_in = q.ptr.dtype
    m = head_num // g_split
    rows = m - m // 2
    # Wide-M path: one task owns every head and exactly one KV tile per query,
    # so each PV segment can drain straight to GM without an FP32 accumulator.
    wide = g_split == 1 and head_num == 128 and not rolling and not rolling_records
    half_g = head_num // g_split if head_num % g_split == 0 else head_num // g_split + 1
    sync = declare_sync(
        need_lse_war=enable_lse == 1,
        two_q_slots=rolling,
        vector_query=rolling,
        need_fused_dequant=rolling,
        direct_kv=rolling_records,
    )
    ub_storage = None
    if tla.const_expr(preprocessing is not None):
        ub_storage = tla.allocate(_ATTENTION_UB_BYTES, tla.UInt8, tla.AddressSpace.ub, 256)
        _prepare_kv_phase(preprocessing, kv, None, ub_storage)
    bufs = alloc_buffers(
        dtype_in,
        rolling=rolling,
        kv_pad=1 if rolling_records else 0,
        stat_pad=VL if rolling_records else 0,
        ub_arena=_phase_view(ub_storage),
        reuse_initial_window=reuse_initial_window,
        row_cap=rows if tla.const_expr(wide) else None,
        q_rows=m if tla.const_expr(wide) else Q_ROWS,
        kv_slots=2 if tla.const_expr(wide) else KV_SLOTS,
        seg_out=wide,
    )
    o_free_a = tla.cross_flag("smla_wa_o_free_a", mode=4) if tla.const_expr(wide) else None
    o_free_b = tla.cross_flag("smla_wa_o_free_b", mode=4) if tla.const_expr(wide) else None
    o_ready_a = tla.cross_flag("smla_wa_o_ready_a", mode=4) if tla.const_expr(wide) else None
    o_ready_b = tla.cross_flag("smla_wa_o_ready_b", mode=4) if tla.const_expr(wide) else None
    init_sync(sync)
    init_sync_preload(sync)
    if tla.const_expr(wide):
        with tla.vector():
            _set_both_aiv(o_free_a, tla.pipes.VECTOR)
            _set_both_aiv(o_free_b, tla.pipes.VECTOR)
    if rolling:
        with tla.cube():
            _set_both_aiv(sync.q_vector_free, tla.pipes.MTE1)
    if rolling_records:
        with tla.cube():
            for _ in tla.range_constexpr(2):
                _set_both_aiv(sync.kv_l1_free, tla.pipes.MTE1)
    if rolling_records:
        _swa_cache_sinks(sync, bufs, sinks, rows, has_sinks)
    need_init = compute_need_init(cu_q, cu_kv, num_seqs, ori_mask_mode, 0)
    clean_output(
        sync,
        bufs,
        out,
        lse,
        need_init,
        cu_q[num_seqs] * head_num * HEAD_DIM,
        0,
        enable_lse,
        dtype_in,
        head_dim=HEAD_DIM,
    )
    if need_init == 1:
        with tla.cube():
            sync_all_cores_aic()
        with tla.vector():
            sync_all_cores_aiv()
    total_tasks = cu_q[num_seqs] * g_split
    cache_phases = 0
    if tla.const_expr(rolling_records):
        # Budget L2 writes per launch, with a 64 KiB output per query.
        cache_phases = (_SWA_CACHE_WRITE_PHASES * _SWA_CACHE_ROW_BUDGET) // total_tasks
    task0 = tla.arch.block_idx()
    q_bn = tla.arch.block_num()
    if balance_task_ranges:
        end_task = total_tasks * (task0 + 1) // q_bn
        task0 = total_tasks * task0 // q_bn
        total_tasks = end_task
        q_bn = tla.as_numeric(1)
    elif rolling:
        tasks_per_core = (total_tasks + q_bn - 1) // q_bn
        task0 = task0 * tasks_per_core
        end_task = task0 + tasks_per_core
        if end_task < total_tasks:
            total_tasks = end_task
        q_bn = tla.as_numeric(1)
    task_range = tla.range(task0, total_tasks, q_bn)
    g_k = tla.as_numeric(0)
    p_task = task0
    p_nt = tla.as_numeric(1)
    p_vis = tla.as_numeric(KV_BLOCK)
    p_goff = tla.as_numeric(0)
    pp_task = task0
    pp_nt = tla.as_numeric(1)
    pp_vis = tla.as_numeric(KV_BLOCK)
    for task in task_range:
        tok, seq, rowq = _locate_query(cu_q, task, g_split, num_seqs)
        q_len = cu_q[seq + 1] - cu_q[seq]
        kv_len = cu_kv[seq + 1] - cu_kv[seq]
        start_idx, end_idx, vis = _original_window(rowq, q_len, kv_len, ori_mask_mode, ori_win_left, ori_win_right)
        n_tiles = (vis + KV_BLOCK - 1) // KV_BLOCK
        kv_row0 = cu_kv[seq] + start_idx
        g_off = (task - tok * g_split) * m
        any_after = 0
        nx_task = task + q_bn
        nx_done = 0
        if rolling:
            if nx_task < total_tasks:
                nx_done = 1
                any_after = 1
        elif tla.const_expr(wide):
            # The window guarantee makes every query visible, so the next task
            # in the core stride is the next contributor.
            if nx_task < total_tasks:
                nx_done = 1
                any_after = 1
        else:
            n_probe = (total_tasks - task + q_bn - 1) // q_bn
            for k in tla.range(1, n_probe):
                if nx_done == 0:
                    ct_p = task + k * q_bn
                    if ct_p < total_tasks:
                        if (
                            _task_vis(
                                cu_q,
                                cu_kv,
                                ct_p,
                                g_split,
                                num_seqs,
                                ori_mask_mode,
                                ori_win_left,
                                ori_win_right,
                            )
                            > 0
                        ):
                            nx_task = ct_p
                            nx_done = 1
                            any_after = 1
        n_task = (task - task0) // q_bn
        q_slot_a, q_slot_b = _query_half_slots(n_task)
        if not rolling and g_k == 0:
            if n_tiles > 0:
                load_q(sync, bufs, q, task, m, dtype_in, slot_a=q_slot_a, slot_b=q_slot_b)
        drain = 0
        if n_tiles > 0:
            if any_after == 0:
                drain = SWA_PRELOAD_NUM
        slots = 2 if rolling else bufs.kv_slots
        for i in tla.range(n_tiles + drain):
            x = g_k + i
            if i < n_tiles:
                if not tla.const_expr(wide):
                    _swa_load_tile(
                        sync,
                        bufs,
                        kv,
                        ori_bt,
                        q,
                        task,
                        m,
                        dtype_in,
                        x,
                        i,
                        vis,
                        seq,
                        start_idx,
                        end_idx,
                        kv_row0,
                        slots,
                        rolling,
                        rolling_records,
                        reuse_initial_window,
                        any_after,
                        ori_pa_block_size,
                        ori_pa_stride,
                        ori_pa_max_blocks,
                        ori_pa_pages,
                    )
                else:
                    if x < c2:
                        # Pipeline startup: the slot is still untouched, so all
                        # four dim panels can go out back to back.
                        for dim_i in tla.range_constexpr(4):
                            _swa_load_tile_dim(
                                sync,
                                bufs,
                                kv,
                                ori_bt,
                                seq,
                                kv_row0 + i * KV_BLOCK,
                                start_idx + i * KV_BLOCK,
                                _clamp_row_count(vis - i * KV_BLOCK, KV_BLOCK),
                                x - x // slots * slots,
                                dtype_in,
                                dim=dim_i,
                                last=dim_i == 3,
                                ori_pa_block_size=ori_pa_block_size,
                                ori_pa_stride=ori_pa_stride,
                                ori_pa_max_blocks=ori_pa_max_blocks,
                                ori_pa_pages=ori_pa_pages,
                            )
            if x >= c1:
                if i != n_tiles + c1:
                    j1 = i - c1
                    nt1 = n_tiles
                    vis1 = vis
                    goff1 = g_off
                    nta1 = n_task
                    pft_task = nx_task
                    pft_ok = nx_done
                    if i < c1:
                        j1 = p_nt - 1
                        nt1 = p_nt
                        vis1 = p_vis
                        goff1 = p_goff
                        nta1 = (p_task - task0) // q_bn
                        pft_task = task
                        pft_ok = 1
                    q_slot_a1, q_slot_b1 = _query_half_slots(nta1)
                    n_valid1 = vis1 - j1 * KV_BLOCK
                    if n_valid1 > KV_BLOCK:
                        n_valid1 = tla.as_numeric(KV_BLOCK)
                    xg1 = x - c1
                    slot_k1 = xg1 - xg1 // slots * slots
                    if rolling:
                        q_slot_a1 = slot_k1 * 2
                        q_slot_b1 = q_slot_a1 + 1
                    slot_s1 = xg1 - xg1 // SWA_PRELOAD_NUM * SWA_PRELOAD_NUM
                    slot_sum_rd = slot_s1
                    if j1 != 0:
                        slot_sum_rd = slot_s1 + 1
                        if slot_sum_rd > 1:
                            slot_sum_rd = slot_sum_rd - 2
                    is_first1 = j1 == 0
                    is_last1 = j1 + c1 == nt1
                    if not rolling_records and is_first1:
                        vec_init_from_sinks(
                            sync,
                            bufs,
                            sinks,
                            m,
                            rows,
                            goff1,
                            has_sinks,
                            slot_sum=slot_s1,
                            slot_max=slot_s1,
                        )
                    if rolling_records:
                        _swa_process_normalized(
                            sync,
                            bufs,
                            softmax_scale,
                            n_valid1,
                            m,
                            rows,
                            dtype_in,
                            slot_s1,
                        )
                    else:
                        process_vec1(
                            sync,
                            bufs,
                            softmax_scale,
                            n_valid1,
                            m,
                            rows,
                            dtype_in,
                            slot_s=slot_s1,
                            slot_p=slot_s1,
                            slot_sum_rd=slot_sum_rd,
                            slot_max_rd=slot_sum_rd,
                        )
                    iterate_bmm1(
                        sync,
                        bufs,
                        slot_k1,
                        m,
                        is_last1,
                        is_first1,
                        dtype_in,
                        slot_s=slot_s1,
                        q_slot_a=q_slot_a1,
                        q_slot_b=q_slot_b1,
                        two_q_slots=rolling,
                        vector_query=rolling,
                        direct_kv=rolling_records,
                    )
                    if not rolling and is_last1:
                        if pft_ok == 1:
                            pft_n = (pft_task - task0) // q_bn
                            pft_sa, pft_sb = _query_half_slots(pft_n)
                            load_q(
                                sync,
                                bufs,
                                q,
                                pft_task,
                                m,
                                dtype_in,
                                slot_a=pft_sa,
                                slot_b=pft_sb,
                            )
            if x >= c2:
                j2 = i - c2
                nt2 = n_tiles
                vis2 = vis
                task2 = task
                if i < c2:
                    if i == c1:
                        j2 = p_nt - 1
                        nt2 = p_nt
                        vis2 = p_vis
                        task2 = p_task
                    elif p_nt >= 2:
                        j2 = p_nt - 2
                        nt2 = p_nt
                        vis2 = p_vis
                        task2 = p_task
                    else:
                        j2 = pp_nt - 1
                        nt2 = pp_nt
                        vis2 = pp_vis
                        task2 = pp_task
                n_valid2 = vis2 - j2 * KV_BLOCK
                if n_valid2 > KV_BLOCK:
                    n_valid2 = tla.as_numeric(KV_BLOCK)
                xg2 = x - c2
                slot_k2 = xg2 - xg2 // slots * slots
                slot_p2 = xg2 - xg2 // SWA_PRELOAD_NUM * SWA_PRELOAD_NUM
                is_first_base2 = j2 == 0
                fresh_v2 = is_first_base2
                wait_p_ready(sync)
                if tla.const_expr(wide):
                    n_load_t = _clamp_row_count(vis - i * KV_BLOCK, KV_BLOCK)
                    for seg in (0, 1, 2, 3):
                        iterate_bmm2_seg(
                            sync,
                            bufs,
                            seg,
                            slot_k2,
                            m,
                            dtype_in,
                            slot_p=slot_p2,
                            seg_slots=True,
                        )
                        iterate_bmm2_fixpipe_seg(sync, bufs, seg, m, o_free_a, o_free_b, o_ready_a, o_ready_b)
                        if i < n_tiles:
                            # Segment `seg` drained this dim panel; refill it now.
                            _swa_load_tile_dim(
                                sync,
                                bufs,
                                kv,
                                ori_bt,
                                seq,
                                kv_row0 + i * KV_BLOCK,
                                start_idx + i * KV_BLOCK,
                                n_load_t,
                                slot_k2,
                                dtype_in,
                                dim=seg,
                                last=seg == 3,
                                ori_pa_block_size=ori_pa_block_size,
                                ori_pa_stride=ori_pa_stride,
                                ori_pa_max_blocks=ori_pa_max_blocks,
                                ori_pa_pages=ori_pa_pages,
                            )
                else:
                    for seg in (0, 1, 2, 3):
                        iterate_bmm2_seg(sync, bufs, seg, slot_k2, m, dtype_in, slot_p=slot_p2)
                if rolling_records:
                    with tla.cube():
                        _set_both_aiv(sync.kv_l1_free, tla.pipes.MTE1)
                if rolling_records:
                    _swa_store_normalized_output(sync, bufs, out, task2, m, cache_phases)
                elif tla.const_expr(wide):
                    for seg in (0, 1, 2, 3):
                        process_vec2_seg_wide(
                            sync,
                            bufs,
                            seg,
                            m,
                            rows,
                            dtype_in,
                            out,
                            task2,
                            slot_sum=slot_p2,
                            free0=o_free_a,
                            free1=o_free_b,
                            ready0=o_ready_a,
                            ready1=o_ready_b,
                        )
                else:
                    iterate_bmm2_fixpipe(sync, bufs, m)
                    if not rolling:
                        for seg in (0, 1, 2, 3):
                            process_vec2_seg(
                                sync,
                                bufs,
                                seg,
                                m,
                                rows,
                                dtype_in,
                                fresh_v2,
                                slot_dm=slot_p2,
                            )
                if not rolling_records and not tla.const_expr(wide):
                    release_k(sync, slot_k2)
                if j2 + c1 == nt2:
                    if not rolling_records and not tla.const_expr(wide):
                        bmm2_data_copy_out(
                            sync,
                            bufs,
                            out,
                            task2,
                            m,
                            rows,
                            dtype_in,
                            slot_sum=slot_p2,
                            fresh_from_cube=rolling,
                        )
                    if enable_lse == 1:
                        if rolling_records:
                            _swa_store_normalized_lse(sync, bufs, lse, task2, m, rows, slot_p2)
                        else:
                            lse_copy_out(
                                sync,
                                bufs,
                                lse,
                                task2,
                                m,
                                rows,
                                slot=slot_p2,
                                row_base=task2 // g_split * head_num + (task2 - task2 // g_split * g_split) * half_g,
                            )
        if n_tiles > 0:
            pp_task = p_task
            pp_nt = p_nt
            pp_vis = p_vis
            p_task = task
            p_nt = n_tiles
            p_vis = vis
            p_goff = g_off
        g_k = g_k + n_tiles


ORI_SPARSE_PRELOAD_NUM = 3


# Argument list mirrors the union of both declaration signatures so the body is
# name-checked statically; ``_device_variant`` only consumes ``template.body``.
def _original_sparse_pipeline(
    q=None,
    ori_kv=None,
    cmp_kv=None,
    ori_bt=None,
    cmp_bt=None,
    ori_idx=None,
    cmp_idx=None,
    ori_topk=None,
    cmp_topk=None,
    cu_q=None,
    cu_kv=None,
    cu_cmp=None,
    resid=None,
    sinks=None,
    out=None,
    lse=None,
    tiling=None,
    ws=None,
    ori_phy=None,
    cmp_phy=None,
    softmax_scale=None,
    head_num=None,
    head_dim=None,
    num_seqs=None,
    idx_width=None,
    ori_idx_width=None,
    cmp_idx_width=None,
    ori_mask_mode=None,
    ori_win_left=None,
    ori_win_right=None,
    cmp_mask_mode=None,
    cmp_ratio=None,
    enable_lse=None,
    ori_pa_block_size=None,
    ori_pa_stride=None,
    ori_pa_max_blocks=None,
    cmp_pa_block_size=None,
    cmp_pa_stride=None,
    cmp_pa_max_blocks=None,
    g_split=None,
    has_sinks=None,
    topk_value_mode=None,
    kv_layout=None,
    is_vec_s2phyaddr=None,
    ori_phy_width=None,
    cmp_phy_width=None,
    preprocessing=None,
    original_only=None,
):
    dtype_in = q.ptr.dtype
    m = head_num // g_split
    rows = m - m // 2
    half_g = head_num // g_split if head_num % g_split == 0 else head_num // g_split + 1
    if original_only:
        configure_trace(g_split, False, False, "os")
    else:
        _PAIRED = g_split == 2
        configure_trace(g_split, _PAIRED, _PAIRED, "ocs")
    use_vec_gather = is_vec_s2phyaddr == 1 and kv_layout != 2
    idx_ring_on = use_vec_gather and kv_layout != 2
    sync = (
        declare_sync(need_idx_ring=idx_ring_on, need_lse_war=enable_lse == 1)
        if original_only
        else declare_sync(
            need_rendezvous=_PAIRED,
            need_idx_ring=idx_ring_on,
            need_lse_war=enable_lse == 1,
        )
    )
    if not original_only:
        phy_cap = ori_phy_width if ori_phy_width >= cmp_phy_width else cmp_phy_width
        bt_cap = ori_pa_max_blocks if ori_pa_max_blocks >= cmp_pa_max_blocks else cmp_pa_max_blocks
    ub_storage = None
    if tla.const_expr(preprocessing is not None):
        ub_storage = tla.allocate(_ATTENTION_UB_BYTES, tla.UInt8, tla.AddressSpace.ub, 256)
        _prepare_kv_phase(preprocessing, ori_kv, None if original_only else cmp_kv, ub_storage)
    bufs = alloc_buffers(
        dtype_in,
        phy=(ori_phy_width if use_vec_gather else 0) if original_only else phy_cap if use_vec_gather else 0,
        phy_bt=(ori_pa_max_blocks if use_vec_gather else 0) if original_only else bt_cap if use_vec_gather else 0,
        idx_ring=idx_ring_on,
        ub_arena=_phase_view(ub_storage),
    )
    init_sync(
        sync,
        pre_phy_vs=use_vec_gather and (not idx_ring_on),
        pre_idx_ring=idx_ring_on,
    )
    init_sync_preload(sync)
    need_init = compute_need_init(cu_q, cu_kv, num_seqs, ori_mask_mode, 1)
    clean_output(
        sync,
        bufs,
        out,
        lse,
        need_init,
        cu_q[num_seqs] * head_num * 512,
        cu_q[num_seqs] * head_num,
        enable_lse,
        dtype_in,
    ) if original_only else clean_output(
        sync,
        bufs,
        out,
        lse,
        need_init,
        cu_q[num_seqs] * head_num * 512,
        0,
        enable_lse,
        dtype_in,
        head_dim=512,
    )
    if is_vec_s2phyaddr == 1:
        with tla.cube():
            sync_all_cores_aic()
        with tla.vector():
            sync_all_cores_aiv()
    elif need_init == 1:
        with tla.cube():
            sync_all_cores_aic()
        with tla.vector():
            sync_all_cores_aiv()
    total_tasks = cu_q[num_seqs] * g_split
    task0 = tla.arch.block_idx()
    q_bn = tla.arch.block_num()
    if not original_only:
        if is_vec_s2phyaddr == 1:
            with tla.cube():
                sync_all_cores_aic()
            with tla.vector():
                sync_all_cores_aiv()
    s2_budget = tla.as_numeric(0)
    c_one = 1
    if original_only:
        if g_split == 2:
            s2_budget = tiling[c_one]
    elif _PAIRED:
        s2_budget = tiling[c_one]
    r0_task = tla.as_numeric(0)
    r0_j = tla.as_numeric(0)
    r0_nt = tla.as_numeric(1)
    r0_nvalid = tla.as_numeric(0)
    r0_nload = tla.as_numeric(0)
    r1_task = tla.as_numeric(0)
    r1_j = tla.as_numeric(0)
    r1_nt = tla.as_numeric(1)
    r1_nvalid = tla.as_numeric(0)
    r1_nload = tla.as_numeric(0)
    r2_task = tla.as_numeric(0)
    r2_j = tla.as_numeric(0)
    r2_nt = tla.as_numeric(1)
    r2_nvalid = tla.as_numeric(0)
    r3_task = tla.as_numeric(0)
    r3_j = tla.as_numeric(0)
    r3_nt = tla.as_numeric(1)
    g_done = tla.as_numeric(0)
    ws_base = tla.arch.block_idx() * (KV_SLOTS * KV_STAGE_STRIDE)
    if not original_only:
        SHARE_SLOTS = KV_SLOTS * 2 if _PAIRED else KV_SLOTS
        if _PAIRED:
            ws_base = tla.arch.block_idx() // 2 * (SHARE_SLOTS * KV_STAGE_STRIDE)
    n_steps = (total_tasks - task0 + q_bn - 1) // q_bn
    if n_steps < 0:
        n_steps = tla.as_numeric(0)
    if not original_only:
        if _PAIRED:
            n_steps_g = (total_tasks + q_bn - 1) // q_bn
            if n_steps_g < 0:
                n_steps_g = tla.as_numeric(0)
            if _PAIRED:
                s2_budget = tiling[c_one] * n_steps_g
    for step in tla.range(n_steps + 1):
        task = task0 + step * q_bn
        n_tiles = tla.as_numeric(0)
        if not original_only:
            n_ori_tiles = tla.as_numeric(0)
        seq = tla.as_numeric(0)
        tok = tla.as_numeric(0)
        rowq = tla.as_numeric(0)
        kv_len = tla.as_numeric(0)
        if original_only:
            lines = tla.as_numeric(0)
        else:
            ori_lines = tla.as_numeric(0)
            cmp_lines = tla.as_numeric(0)
        kv_row0 = tla.as_numeric(0)
        if not original_only:
            cmp_row0 = tla.as_numeric(0)
        if step < n_steps:
            tok = task // g_split
            rowq = tok
            for bb in static_range(1, num_seqs):
                if tok >= cu_q[bb]:
                    seq = bb
                    rowq = tok - cu_q[bb]
            q_len = cu_q[seq + 1] - cu_q[seq]
            kv_len = cu_kv[seq + 1] - cu_kv[seq]
            if original_only:
                causal_offset = kv_len - q_len
                next_tok = kv_len
                pre_tok = q_len
                if ori_mask_mode == 3:
                    next_tok = causal_offset
                    pre_tok = q_len
                elif ori_mask_mode == 4:
                    if ori_win_left == -1:
                        pre_tok = q_len
                    else:
                        pre_tok = ori_win_left - causal_offset
                    if ori_win_right == -1:
                        next_tok = kv_len
                    else:
                        next_tok = causal_offset + ori_win_right
                    if pre_tok > q_len:
                        pre_tok = q_len
                else:
                    next_tok = kv_len
                    pre_tok = q_len
                end_idx = rowq + next_tok + 1
                end_idx = _clamp_row_count(end_idx, kv_len)
                start_idx = rowq - pre_tok
                start_idx = _clamp_row_count(start_idx, kv_len)
                range_len = end_idx - start_idx
                if range_len < 0:
                    range_len = tla.as_numeric(0)
                sparse_count = ori_topk[tok]
                if sparse_count > idx_width:
                    sparse_count = tla.as_numeric(idx_width)
                if sparse_count < 0:
                    sparse_count = tla.as_numeric(0)
                lines = range_len
                if lines > sparse_count:
                    lines = sparse_count
                if lines > kv_len:
                    lines = kv_len
                if lines < 0:
                    lines = tla.as_numeric(0)
                n_tiles = (lines + KV_BLOCK - 1) // KV_BLOCK
            else:
                cmp_len = cu_cmp[seq + 1] - cu_cmp[seq]
                start_idx, end_idx, range_len = _original_window(
                    rowq, q_len, kv_len, ori_mask_mode, ori_win_left, ori_win_right
                )
                ori_count = ori_topk[tok]
                if ori_count > ori_idx_width:
                    ori_count = tla.as_numeric(ori_idx_width)
                if ori_count < 0:
                    ori_count = tla.as_numeric(0)
                ori_lines = range_len
                if ori_lines > ori_count:
                    ori_lines = ori_count
                if ori_lines > kv_len:
                    ori_lines = kv_len
                if ori_lines < 0:
                    ori_lines = tla.as_numeric(0)
                n_ori_tiles = (ori_lines + KV_BLOCK - 1) // KV_BLOCK
                cmp_count = cmp_topk[tok]
                if cmp_count > cmp_idx_width:
                    cmp_count = tla.as_numeric(cmp_idx_width)
                if cmp_count < 0:
                    cmp_count = tla.as_numeric(0)
                next_cmp = cmp_len * cmp_ratio
                if cmp_mask_mode != 0:
                    next_cmp = cmp_len * cmp_ratio + resid[seq] - q_len
                cmp_end = (rowq + 1 + next_cmp) // cmp_ratio
                cmp_end = _clamp_row_count(cmp_end, cmp_len)
                cmp_lines = cmp_end
                if cmp_lines > cmp_count:
                    cmp_lines = cmp_count
                n_cmp_tiles = (cmp_lines + KV_BLOCK - 1) // KV_BLOCK
                n_tiles = n_ori_tiles + n_cmp_tiles
            kv_row0 = cu_kv[seq]
            if not original_only:
                cmp_row0 = cu_cmp[seq]
        n_body = n_tiles
        if step == n_steps:
            if g_done > 0:
                n_body = n_tiles + ORI_SPARSE_PRELOAD_NUM if original_only else n_tiles + ORI_CMP_PRELOAD_NUM
        for i in tla.range(n_body):
            x = g_done + i
            if i < n_tiles:
                j0 = i
                if original_only:
                    nv0 = lines - j0 * KV_BLOCK
                    if nv0 > KV_BLOCK:
                        nv0 = tla.as_numeric(KV_BLOCK)
                    nl0 = nv0
                    if nl0 < 0:
                        nl0 = tla.as_numeric(0)
                else:
                    nv0 = tla.as_numeric(0)
                    nl0 = tla.as_numeric(0)
                    slot0 = x - x // SHARE_SLOTS * SHARE_SLOTS
                    islot = x - x // 2 * 2
                    if j0 < n_ori_tiles:
                        base_line0 = j0 * KV_BLOCK
                        nv0 = ori_lines - base_line0
                        if nv0 > KV_BLOCK:
                            nv0 = tla.as_numeric(KV_BLOCK)
                        nl0 = nv0
                        if nl0 < 0:
                            nl0 = tla.as_numeric(0)
                        if kv_layout == 2 and (not use_vec_gather):
                            gather_kv_rows_pa_pairwise(
                                sync,
                                bufs,
                                ws,
                                ori_kv,
                                ori_idx,
                                tok,
                                ori_idx_width,
                                base_line0,
                                nl0,
                                slot0,
                                KV_STAGE_STRIDE,
                                ws_base,
                                block_table=ori_bt,
                                bt_seq=seq,
                                bt_max=ori_pa_max_blocks,
                                pa_block_size=ori_pa_block_size,
                                pa_stride=ori_pa_stride,
                            )
                        elif is_vec_s2phyaddr == 1:
                            gather_kv_rows_ring(
                                sync,
                                bufs,
                                ws,
                                ori_kv,
                                ori_idx,
                                tok,
                                ori_idx_width,
                                kv_row0,
                                base_line0,
                                nl0,
                                slot0,
                                KV_STAGE_STRIDE,
                                islot,
                                ws_base,
                            )
                        else:
                            gather_kv_rows(
                                sync,
                                bufs,
                                ws,
                                ori_kv,
                                ori_idx,
                                tok,
                                ori_idx_width,
                                base_line0,
                                nl0,
                                kv_row0,
                                slot0,
                                KV_STAGE_STRIDE,
                                ws_base,
                                block_table=ori_bt,
                                bt_seq=seq,
                                bt_max=ori_pa_max_blocks,
                                pa_block_size=ori_pa_block_size,
                                pa_stride=ori_pa_stride,
                            )
                    else:
                        ct0 = j0 - n_ori_tiles
                        base_line0 = ct0 * KV_BLOCK
                        nv0 = cmp_lines - base_line0
                        if nv0 > KV_BLOCK:
                            nv0 = tla.as_numeric(KV_BLOCK)
                        nl0 = nv0
                        if nl0 < 0:
                            nl0 = tla.as_numeric(0)
                        if kv_layout == 2 and (not use_vec_gather):
                            gather_kv_rows_pa_pairwise(
                                sync,
                                bufs,
                                ws,
                                cmp_kv,
                                cmp_idx,
                                tok,
                                cmp_idx_width,
                                base_line0,
                                nl0,
                                slot0,
                                KV_STAGE_STRIDE,
                                ws_base,
                                block_table=cmp_bt,
                                bt_seq=seq,
                                bt_max=cmp_pa_max_blocks,
                                pa_block_size=cmp_pa_block_size,
                                pa_stride=cmp_pa_stride,
                            )
                        elif is_vec_s2phyaddr == 1:
                            gather_kv_rows_ring(
                                sync,
                                bufs,
                                ws,
                                cmp_kv,
                                cmp_idx,
                                tok,
                                cmp_idx_width,
                                cmp_row0,
                                base_line0,
                                nl0,
                                slot0,
                                KV_STAGE_STRIDE,
                                islot,
                                ws_base,
                            )
                        else:
                            gather_kv_rows(
                                sync,
                                bufs,
                                ws,
                                cmp_kv,
                                cmp_idx,
                                tok,
                                cmp_idx_width,
                                base_line0,
                                nl0,
                                cmp_row0,
                                slot0,
                                KV_STAGE_STRIDE,
                                ws_base,
                                block_table=cmp_bt,
                                bt_seq=seq,
                                bt_max=cmp_pa_max_blocks,
                                pa_block_size=cmp_pa_block_size,
                                pa_stride=cmp_pa_stride,
                            )
                r0_task = task
                r0_j = j0
                r0_nt = n_tiles
                r0_nvalid = nv0
                r0_nload = nl0
                if original_only:
                    base_line0 = j0 * KV_BLOCK
                    slot0 = x - x // KV_SLOTS * KV_SLOTS
                    islot = x - x // 2 * 2
                    if kv_layout == 2 and (not use_vec_gather):
                        gather_kv_rows_pa_pairwise(
                            sync,
                            bufs,
                            ws,
                            ori_kv,
                            ori_idx,
                            tok,
                            idx_width,
                            base_line0,
                            nl0,
                            slot0,
                            KV_STAGE_STRIDE,
                            ws_base,
                            block_table=ori_bt,
                            bt_seq=seq,
                            bt_max=ori_pa_max_blocks,
                            pa_block_size=ori_pa_block_size,
                            pa_stride=ori_pa_stride,
                        )
                    elif is_vec_s2phyaddr == 1:
                        gather_kv_rows_ring(
                            sync,
                            bufs,
                            ws,
                            ori_kv,
                            ori_idx,
                            tok,
                            idx_width,
                            kv_row0,
                            base_line0,
                            nl0,
                            slot0,
                            KV_STAGE_STRIDE,
                            islot,
                            ws_base,
                        )
                    else:
                        gather_kv_rows(
                            sync,
                            bufs,
                            ws,
                            ori_kv,
                            ori_idx,
                            tok,
                            idx_width,
                            base_line0,
                            nl0,
                            kv_row0,
                            slot0,
                            KV_STAGE_STRIDE,
                            ws_base,
                            block_table=ori_bt,
                            bt_seq=seq,
                            bt_max=ori_pa_max_blocks,
                            pa_block_size=ori_pa_block_size,
                            pa_stride=ori_pa_stride,
                        )
            if x >= 1:
                if i < n_tiles + 1:
                    xg1 = x - 1
                    slot_k1 = xg1 - xg1 // KV_SLOTS * KV_SLOTS
                    if not original_only:
                        slot_st1 = slot_k1
                        if SHARE_SLOTS != KV_SLOTS:
                            slot_st1 = xg1 - xg1 // SHARE_SLOTS * SHARE_SLOTS
                    if xg1 == 0:
                        qn1 = (r1_task - task0) // q_bn
                        qa1, qb1 = _query_half_slots(qn1)
                        load_q(sync, bufs, q, r1_task, m, dtype_in, slot_a=qa1, slot_b=qb1)
                    if original_only:
                        if g_split == 2:
                            if s2_budget > 0:
                                s2_budget = s2_budget - 1
                                split_g_mte2_pair(sync)
                        wait_kv_stage(sync)
                    elif _PAIRED:
                        wait_kv_stage(sync)
                        if s2_budget > 0:
                            s2_budget = s2_budget - 1
                            split_g_mte2_pair(sync)
                    else:
                        wait_kv_stage(sync)
                    load_k_ptr(
                        sync,
                        bufs,
                        ws.ptr + ws_base + slot_k1 * KV_STAGE_STRIDE
                        if original_only
                        else ws.ptr + ws_base + slot_st1 * KV_STAGE_STRIDE,
                        r1_nload,
                        slot_k1,
                        dtype_in,
                    )
                elif original_only:
                    if g_split == 2:
                        if s2_budget > 0:
                            s2_budget = s2_budget - 1
                            split_g_mte2_pair(sync)
                elif _PAIRED:
                    if s2_budget > 0:
                        s2_budget = s2_budget - 1
                        split_g_mte2_pair(sync)
            if x >= 2:
                if i < n_tiles + 2:
                    xg2 = x - 2
                    slot_s2 = xg2 - xg2 // P_SLOTS * P_SLOTS
                    slot_k2 = xg2 - xg2 // KV_SLOTS * KV_SLOTS
                    slot_sum_rd = slot_s2
                    if r2_j > 0:
                        slot_sum_rd = 1 - slot_s2
                    q_nta2 = (r2_task - task0) // q_bn
                    qa2, qb2 = _query_half_slots(q_nta2)
                    if r2_j == 0:
                        goff2 = (r2_task - r2_task // g_split * g_split) * m
                        vec_init_from_sinks(
                            sync,
                            bufs,
                            sinks,
                            m,
                            rows,
                            goff2,
                            has_sinks,
                            slot_sum=slot_s2,
                            slot_max=slot_s2,
                        )
                    process_vec1(
                        sync,
                        bufs,
                        softmax_scale,
                        r2_nvalid,
                        m,
                        rows,
                        dtype_in,
                        slot_s=slot_s2,
                        slot_p=slot_s2,
                        slot_sum_rd=slot_sum_rd,
                        slot_max_rd=slot_sum_rd,
                    )
                    iterate_bmm1(
                        sync,
                        bufs,
                        slot_k2,
                        m,
                        r2_j + 1 == r2_nt,
                        r2_j == 0,
                        dtype_in,
                        slot_s=slot_s2,
                        q_slot_a=qa2,
                        q_slot_b=qb2,
                    )
                    if r2_j + 1 == r2_nt:
                        if i < n_tiles + 1:
                            qn_p = q_nta2 + 1
                            qap, qbp = _query_half_slots(qn_p)
                            load_q(
                                sync,
                                bufs,
                                q,
                                r2_task + q_bn,
                                m,
                                dtype_in,
                                slot_a=qap,
                                slot_b=qbp,
                            )
            if x >= 3:
                xg3 = x - 3
                slot_k3 = xg3 - xg3 // KV_SLOTS * KV_SLOTS
                slot_p3 = xg3 - xg3 // P_SLOTS * P_SLOTS
                wait_p_ready(sync)
                for seg in (0, 1, 2, 3):
                    iterate_bmm2_seg(sync, bufs, seg, slot_k3, m, dtype_in, slot_p=slot_p3)
                iterate_bmm2_fixpipe(sync, bufs, m)
                fresh_v3 = r3_j == 0
                for seg in (0, 1, 2, 3):
                    process_vec2_seg(sync, bufs, seg, m, rows, dtype_in, fresh_v3, slot_dm=slot_p3)
                release_k(sync, slot_k3)
                if r3_j + 1 == r3_nt:
                    bmm2_data_copy_out(sync, bufs, out, r3_task, m, rows, dtype_in, slot_sum=slot_p3)
                    if enable_lse == 1:
                        lse_copy_out(
                            sync,
                            bufs,
                            lse,
                            r3_task,
                            m,
                            rows,
                            slot=slot_p3,
                            row_base=r3_task // g_split * head_num + (r3_task - r3_task // g_split * g_split) * half_g,
                        )
            rt = r2_task
            r3_task = rt
            rt = r2_j
            r3_j = rt
            rt = r2_nt
            r3_nt = rt
            r2_task = r1_task
            r2_j = r1_j
            r2_nt = r1_nt
            r2_nvalid = r1_nvalid
            if i < n_tiles:
                r1_task = r0_task
                r1_j = r0_j
                r1_nt = r0_nt
                r1_nvalid = r0_nvalid
                r1_nload = r0_nload
        g_done = g_done + n_tiles
    if original_only:
        if g_split == 2:
            for _k in tla.range(s2_budget):
                split_g_mte2_pair(sync)
    else:
        if _PAIRED:
            for _k in tla.range(s2_budget):
                pair_rendezvous(sync)
        with tla.vector():
            _signal_pipe(sync.init_mte3_v)
        verify_trace_closed("ocs")


def sparse_flash_mla_ori_sparse_kernel(
    q: tla.Tensor,
    ori_kv: tla.Tensor,
    ori_bt: tla.Tensor,
    ori_idx: tla.Tensor,
    ori_topk: tla.Tensor,
    cu_q: tla.Tensor,
    cu_kv: tla.Tensor,
    sinks: tla.Tensor,
    out: tla.Tensor,
    lse: tla.Tensor,
    tiling: tla.Tensor,
    ws: tla.Tensor,
    ori_phy: tla.Tensor,
    softmax_scale: tla.Float32,
    head_num: tla.Constexpr[int],
    head_dim: tla.Constexpr[int],
    num_seqs: tla.Constexpr[int],
    idx_width: tla.Constexpr[int],
    ori_mask_mode: tla.Constexpr[int],
    ori_win_left: tla.Constexpr[int],
    ori_win_right: tla.Constexpr[int],
    enable_lse: tla.Constexpr[int],
    ori_pa_block_size: tla.Constexpr[int],
    ori_pa_stride: tla.Constexpr[int],
    ori_pa_max_blocks: tla.Constexpr[int],
    g_split: tla.Constexpr[int],
    has_sinks: tla.Constexpr[int],
    topk_value_mode: tla.Constexpr[int],
    kv_layout: tla.Constexpr[int],
    is_vec_s2phyaddr: tla.Constexpr[int],
    ori_phy_width: tla.Constexpr[int],
    preprocessing: _KvPreparation | None = None,
) -> None:
    pass


sparse_flash_mla_ori_sparse_kernel = _device_variant(_original_sparse_pipeline, original_only=True, kernel=True)(
    sparse_flash_mla_ori_sparse_kernel
)


ORI_CMP_PRELOAD_NUM = 3


def sparse_flash_mla_ori_cmp_sparse_kernel(
    q: tla.Tensor,
    ori_kv: tla.Tensor,
    cmp_kv: tla.Tensor,
    ori_bt: tla.Tensor,
    cmp_bt: tla.Tensor,
    ori_idx: tla.Tensor,
    ori_topk: tla.Tensor,
    cmp_idx: tla.Tensor,
    cmp_topk: tla.Tensor,
    cu_q: tla.Tensor,
    cu_kv: tla.Tensor,
    cu_cmp: tla.Tensor,
    resid: tla.Tensor,
    sinks: tla.Tensor,
    out: tla.Tensor,
    lse: tla.Tensor,
    tiling: tla.Tensor,
    ws: tla.Tensor,
    ori_phy: tla.Tensor,
    cmp_phy: tla.Tensor,
    softmax_scale: tla.Float32,
    head_num: tla.Constexpr[int],
    head_dim: tla.Constexpr[int],
    num_seqs: tla.Constexpr[int],
    ori_idx_width: tla.Constexpr[int],
    cmp_idx_width: tla.Constexpr[int],
    ori_mask_mode: tla.Constexpr[int],
    ori_win_left: tla.Constexpr[int],
    ori_win_right: tla.Constexpr[int],
    cmp_mask_mode: tla.Constexpr[int],
    cmp_ratio: tla.Constexpr[int],
    ori_pa_block_size: tla.Constexpr[int],
    ori_pa_stride: tla.Constexpr[int],
    ori_pa_max_blocks: tla.Constexpr[int],
    cmp_pa_block_size: tla.Constexpr[int],
    cmp_pa_stride: tla.Constexpr[int],
    cmp_pa_max_blocks: tla.Constexpr[int],
    g_split: tla.Constexpr[int],
    has_sinks: tla.Constexpr[int],
    enable_lse: tla.Constexpr[int],
    topk_value_mode: tla.Constexpr[int],
    kv_layout: tla.Constexpr[int],
    is_vec_s2phyaddr: tla.Constexpr[int],
    ori_phy_width: tla.Constexpr[int],
    cmp_phy_width: tla.Constexpr[int],
    preprocessing: _KvPreparation | None = None,
) -> None:
    pass


sparse_flash_mla_ori_cmp_sparse_kernel = _device_variant(_original_sparse_pipeline, original_only=False, kernel=True)(
    sparse_flash_mla_ori_cmp_sparse_kernel
)


_SINGLE_QUERY_KV_SOURCE = r"""
#include "kernel_operator.h"

using namespace AscendC::MicroAPI;

static constexpr CastTrait expand = {RegLayout::ZERO, SatMode::UNKNOWN,
                                  MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
static constexpr CastTrait narrow = {RegLayout::ZERO, SatMode::NO_SAT,
                                  MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

template <bool ScaleInFp32 = true>
__simd_callee__ inline RegTensor<bfloat16_t> DecodeGroup(
    __ubuf__ uint8_t* record, int32_t group, MaskReg f32Mask) {
    RegTensor<fp8_e4m3fn_t> fp8;
    RegTensor<float> value;
    LoadAlign<fp8_e4m3fn_t, LoadDist::DIST_UNPACK4_B8>(
        fp8, reinterpret_cast<__ubuf__ fp8_e4m3fn_t*>(record + 128 + group * 64));
    Cast<float, fp8_e4m3fn_t, expand>(value, fp8, f32Mask);
    if constexpr (ScaleInFp32) {
        RegTensor<bfloat16_t> scale16;
        RegTensor<float> scale;
        LoadAlign<bfloat16_t, LoadDist::DIST_BRC_B16>(
            scale16, reinterpret_cast<__ubuf__ bfloat16_t*>(record + 576) + group);
        Cast<float, bfloat16_t, expand>(scale, scale16, f32Mask);
        Mul(value, value, scale, f32Mask);
    }
    RegTensor<bfloat16_t> packed;
    Cast<bfloat16_t, float, narrow>(packed, value, f32Mask);
    return packed;
}

__simd_vf__ void DequantFp8RowsNd(__ubuf__ uint8_t* raw, __ubuf__ bfloat16_t* output, int32_t rows) {
    auto all = CreateMask<bfloat16_t, MaskPattern::ALL>();
    auto half = CreateMask<bfloat16_t, MaskPattern::H>();
    auto width = CreateMask<float, MaskPattern::ALL>();
    for (uint16_t row = 0; row < rows; ++row) {
        auto* record = raw + row * 608;
        auto* out = output + row * 512;
        #pragma unroll
        for (uint16_t group = 0; group < 7; ++group) {
            auto values = DecodeGroup(record, group, width);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(out + group * 64, values, all);
        }
        RegTensor<bfloat16_t> rope;
        LoadAlign(rope, reinterpret_cast<__ubuf__ bfloat16_t*>(record));
        StoreAlign(out + 448, rope, half);
    }
}

extern "C" [aicore] __attribute__((always_inline)) void dequant_fp8_records_nd(
    uint64_t records, uint64_t result, int32_t rows) {
    DequantFp8RowsNd(reinterpret_cast<__ubuf__ uint8_t*>(records),
                     reinterpret_cast<__ubuf__ bfloat16_t*>(result), rows);
}

template <bool PackedScale, int Start = 0>
__simd_callee__ inline void PackFp8Pair(
    __ubuf__ bfloat16_t* out, __ubuf__ uint8_t* record,
    uint16_t group, uint16_t row, uint16_t pitch,
    MaskReg& f32Mask, MaskReg& all, MaskReg& half) {
    auto lo = DecodeGroup<!PackedScale>(record, group, f32Mask);
    auto hi = DecodeGroup<!PackedScale>(record, group + 1, f32Mask);
    RegTensor<bfloat16_t> value, unused;
    DeInterleave(value, unused, lo, hi);
    if constexpr (PackedScale) {
        auto* scales = reinterpret_cast<__ubuf__ bfloat16_t*>(record + 576) + group;
        RegTensor<bfloat16_t> scale0, scale1, pair_scales;
        LoadAlign<bfloat16_t, LoadDist::DIST_BRC_B16>(scale0, scales);
        LoadAlign<bfloat16_t, LoadDist::DIST_BRC_B16>(scale1, scales + 1);
        Select(pair_scales, scale0, scale1, half);
        Mul(value, value, pair_scales, all);
    }
    auto* dst = out + (group * 64 - Start) * pitch + row * 16;
    StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
        dst, value, pitch, 1, all);
}

template <bool PackedScale = false, int Start = 0, int End = 512>
__simd_vf__ void PackFp8Kv(
    __ubuf__ bfloat16_t* out, __ubuf__ uint8_t* in,
    uint16_t rows, uint16_t pitch, uint16_t padded_rows) {
    auto all = CreateMask<bfloat16_t, MaskPattern::ALL>();
    auto half = CreateMask<bfloat16_t, MaskPattern::H>();
    auto f32Mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<bfloat16_t> zero;
    Duplicate(zero, 0);
    for (uint16_t r = 0; r < rows; ++r) {
        auto* record = in + r * 608;
        if constexpr (PackedScale) {
            // Two 64-lane groups share a single packed BF16 multiply.
            if constexpr (Start == 0) {
                PackFp8Pair<true, Start>(out, record, 0, r, pitch, f32Mask, all, half);
            }
            if constexpr (Start <= 128 && End > 128) {
                PackFp8Pair<true, Start>(out, record, 2, r, pitch, f32Mask, all, half);
            }
            if constexpr (Start <= 256 && End > 256) {
                PackFp8Pair<true, Start>(out, record, 4, r, pitch, f32Mask, all, half);
            }
        } else {
            for (uint16_t group = 0; group < 6; group += 2) {
                PackFp8Pair<false>(out, record, group, r, pitch, f32Mask, all, half);
            }
        }
        if constexpr (End == 512) {
            RegTensor<bfloat16_t> value, unused, rope;
            auto tail = DecodeGroup<!PackedScale>(record, 6, f32Mask);
            DeInterleave(value, unused, tail, zero);
            if constexpr (PackedScale) {
                RegTensor<bfloat16_t> scale;
                auto* source = reinterpret_cast<__ubuf__ bfloat16_t*>(record + 576) + 6;
                LoadAlign<bfloat16_t, LoadDist::DIST_BRC_B16>(scale, source);
                Mul(value, value, scale, half);
            }
            auto* dstTail = out + (384 - Start) * pitch + r * 16;
            StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                dstTail, value, pitch, 1, half);
            LoadAlign(rope, reinterpret_cast<__ubuf__ bfloat16_t *>(record));
            auto* dstRope = out + (448 - Start) * pitch + r * 16;
            StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                dstRope, rope, pitch, 1, half);
        }
    }
    for (uint16_t r = rows; r < padded_rows; ++r) {
        for (uint16_t c = 0; c < End - Start; c += 128) {
            auto* dst = out + c * pitch + r * 16;
            StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                dst, zero, pitch, 1, all);
        }
    }
}

__simd_vf__ void PackFp8Columns(
    __ubuf__ bfloat16_t* out, __ubuf__ uint8_t* in,
    uint16_t rows, uint16_t pitch, uint16_t group) {
    auto all = CreateMask<bfloat16_t, MaskPattern::ALL>();
    auto half = CreateMask<bfloat16_t, MaskPattern::H>();
    auto f32Mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<bfloat16_t> zero;
    Duplicate(zero, 0);
    if (group < 6) {
        for (uint16_t r = 0; r < rows; ++r) {
            auto* record = in + r * 608;
            auto lo = DecodeGroup(record, group, f32Mask);
            auto hi = DecodeGroup(record, group + 1, f32Mask);
            RegTensor<bfloat16_t> value, unused;
            DeInterleave(value, unused, lo, hi);
            auto* dst = out + r * 16;
            StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                dst, value, pitch, 1, all);
        }
    } else {
        for (uint16_t r = 0; r < rows; ++r) {
            auto* record = in + r * 608;
            RegTensor<bfloat16_t> value, unused, rope;
            auto tail = DecodeGroup(record, 6, f32Mask);
            DeInterleave(value, unused, tail, zero);
            auto* dstTail = out + r * 16;
            StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                dstTail, value, pitch, 1, half);
            LoadAlign(rope, reinterpret_cast<__ubuf__ bfloat16_t *>(record));
            auto* dstRope = out + 64 * pitch + r * 16;
            StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                dstRope, rope, pitch, 1, half);
        }
    }
    for (uint16_t r = rows; r < pitch - 1; ++r) {
        auto* dst = out + r * 16;
        StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
            dst, zero, pitch, 1, all);
    }
}

extern "C" {
[aicore] __attribute__((always_inline)) void pack_decode_k_prefix(uint64_t dst, uint64_t src, int32_t rows) {
    PackFp8Kv<true, 0, 256>(reinterpret_cast<__ubuf__ bfloat16_t*>(dst),
                                  reinterpret_cast<__ubuf__ uint8_t*>(src), rows, 65, 64);
}

[aicore] __attribute__((always_inline)) void pack_decode_k_suffix(uint64_t dst, uint64_t src, int32_t rows) {
    PackFp8Kv<true, 256, 512>(reinterpret_cast<__ubuf__ bfloat16_t*>(dst),
                                    reinterpret_cast<__ubuf__ uint8_t*>(src), rows, 33, 32);
}

[aicore] __attribute__((always_inline)) void single_query_insert_nz(
    uint64_t dst, uint64_t src, int32_t n, int32_t dst_rows,
    int32_t src_rows, int32_t cols) {
    copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ uint16_t *>(dst),
                     reinterpret_cast<__ubuf__ uint16_t *>(src),
                     0, cols / 16, n, src_rows - n, dst_rows - n);
}

[aicore] __attribute__((always_inline)) void pack_fp8_columns(
    uint64_t dst, uint64_t src, int32_t rows, int32_t pitch, int32_t group) {
    PackFp8Columns(reinterpret_cast<__ubuf__ bfloat16_t *>(dst),
                   reinterpret_cast<__ubuf__ uint8_t *>(src), rows, pitch, group);
}

[aicore] __attribute__((always_inline)) void single_query_dequant_nz(
    uint64_t dst, uint64_t src, int32_t rows, int32_t pitch, int32_t padded_rows) {
    PackFp8Kv(reinterpret_cast<__ubuf__ bfloat16_t *>(dst),
              reinterpret_cast<__ubuf__ uint8_t *>(src), rows, pitch, padded_rows);
}

[aicore] __attribute__((always_inline)) void decode_fp8_to_nz(
    uint64_t dst, uint64_t src, int32_t rows, int32_t pitch) {
    PackFp8Kv<true>(reinterpret_cast<__ubuf__ bfloat16_t *>(dst),
                   reinterpret_cast<__ubuf__ uint8_t *>(src), rows, pitch, pitch - 1);
}

[aicore] __attribute__((always_inline)) void single_query_load_records(
    uint64_t dst, uint64_t src, uint64_t table, int32_t start, int32_t rows,
    int32_t page_size) {
    auto* out = reinterpret_cast<__ubuf__ uint8_t *>(dst);
    auto* in = reinterpret_cast<__gm__ uint8_t *>(src);
    auto* bt = reinterpret_cast<__gm__ int32_t *>(table);
    constexpr uint32_t row_bytes = 608;
    set_loop_size_outtoub(1ULL << 21 | 1ULL);
    for (int32_t done = 0; done < rows;) {
        int32_t logical_row = start + done;
        int32_t page = logical_row / page_size;
        int32_t row = logical_row - page * page_size;
        int32_t count = rows - done;
        if (count > page_size - row) {
            count = page_size - row;
        }
        int32_t physical_page = bt[page] >= 0 ? bt[page] : 0;
        uint64_t offset = (uint64_t)physical_page * page_size + row;
        uint32_t bytes = count * row_bytes;
        copy_gm_to_ubuf_align_v2(out + done * row_bytes, in + offset * row_bytes,
                                0, 1, bytes, 0, 0, false, 0, bytes, bytes);
        done += count;
    }
}

[aicore] __attribute__((always_inline)) uint64_t record_offset(
    __ubuf__ int32_t* index, __gm__ int32_t* pages, int32_t i, int32_t page_size) {
    int32_t position = index[i];
    position = position >= 0 ? position : 0;
    int32_t page = position / page_size;
    int32_t physical = pages[page];
    physical = physical >= 0 ? physical : 0;
    return ((uint64_t)physical * page_size + position - page * page_size) * 608;
}

[aicore] __attribute__((always_inline)) void gather_fp8_records(
    uint64_t dst, uint64_t src, uint64_t indices, uint64_t table,
    int32_t rows, int32_t page_size) {
    auto* output = reinterpret_cast<__ubuf__ uint8_t *>(dst);
    auto* input = reinterpret_cast<__gm__ uint8_t *>(src);
    auto* index = reinterpret_cast<__ubuf__ int32_t *>(indices);
    auto* pages = reinterpret_cast<__gm__ int32_t *>(table);
    constexpr uint32_t bytes = 608;
    set_loop_size_outtoub(1ULL << 21 | 1ULL);
    for (int32_t i = 0; i + 1 < rows; i += 2) {
        uint64_t a = record_offset(index, pages, i, page_size);
        uint64_t b = record_offset(index, pages, i + 1, page_size);
        auto* to = output + i * bytes;
        if (b > a && b - a < (1ULL << 30)) {
            copy_gm_to_ubuf_align_v2(to, input + a, 0, 2, bytes, 0, 0, false, 0, b - a, bytes);
        } else {
            copy_gm_to_ubuf_align_v2(to, input + a, 0, 1, bytes, 0, 0, false, 0, bytes, bytes);
            copy_gm_to_ubuf_align_v2(to + bytes, input + b, 0, 1, bytes, 0, 0, false, 0, bytes, bytes);
        }
    }
    if (rows & 1) {
        int32_t i = rows - 1;
        uint64_t row = record_offset(index, pages, i, page_size);
        copy_gm_to_ubuf_align_v2(output + i * bytes, input + row, 0, 1, bytes, 0, 0, false, 0, bytes, bytes);
    }
}

[aicore] __attribute__((always_inline)) void gather_fp8_run_or_pairs(
    uint64_t dst, uint64_t src, uint64_t indices, uint64_t table,
    int32_t rows, int32_t page_size, int32_t tile_rows) {
    if (rows == tile_rows) {
        auto* index = reinterpret_cast<__ubuf__ int32_t *>(indices);
        const int32_t first = index[0];
        if (first >= 0 && static_cast<int64_t>(index[tile_rows - 1]) - first == tile_rows - 1) {
            int32_t mismatch = 0;
            #pragma unroll
            for (int32_t i = 1; i < tile_rows - 1; ++i) {
                mismatch |= index[i] ^ (first + i);
            }
            if (mismatch == 0) {
                single_query_load_records(dst, src, table, first, rows, page_size);
                return;
            }
        }
    }
    gather_fp8_records(dst, src, indices, table, rows, page_size);
}
}
"""


@tla.extern(source=_SINGLE_QUERY_KV_SOURCE, name="dequant_fp8_records_nd")
def _dequant_fp8_records_nd(
    raw: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    out: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    rows: tla.Int32,
) -> None: ...


@tla.extern(source=_SINGLE_QUERY_KV_SOURCE, name="pack_decode_k_prefix")
def _pack_decode_k_prefix(
    dst: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    record: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    count: tla.Int32,
) -> None: ...


@tla.extern(source=_SINGLE_QUERY_KV_SOURCE, name="pack_decode_k_suffix")
def _pack_decode_k_suffix(
    dst: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    record: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    count: tla.Int32,
) -> None: ...


@tla.extern(source=_SINGLE_QUERY_KV_SOURCE, name="single_query_insert_nz")
def _single_query_insert_nz(
    dst: tla.Pointer[tla.UInt16, tla.AddressSpace.l1],
    src: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    rows: tla.Int32,
    dst_pitch: tla.Int32,
    src_pitch: tla.Int32,
    cols: tla.Int32,
) -> None: ...


@tla.extern(source=_SINGLE_QUERY_KV_SOURCE, name="pack_fp8_columns")
def _pack_fp8_columns(
    output: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    input: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    rows: tla.Int32,
    pitch: tla.Int32,
    group: tla.Int32,
) -> None: ...


@tla.extern(source=_SINGLE_QUERY_KV_SOURCE, name="single_query_dequant_nz")
def _single_query_dequant_nz(
    dst: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    src: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    rows: tla.Int32,
    pitch: tla.Int32,
    padded_rows: tla.Int32,
) -> None: ...


_SWA_FP16_KV_SOURCE = (
    _SINGLE_QUERY_KV_SOURCE.split("__simd_vf__ void DequantFp8RowsNd", 1)[0]
    .replace("RegTensor<bfloat16_t> DecodeGroup", "RegTensor<half> DecodeGroup")
    .replace("RegTensor<bfloat16_t> packed;", "RegTensor<half> packed;")
    .replace("Cast<bfloat16_t, float, narrow>(packed", "Cast<half, float, narrow>(packed")
    + r"""
template <typename Output>
__simd_callee__ inline void PackFp8Pair(
    __ubuf__ Output* out, __ubuf__ uint8_t* record,
    uint16_t group, uint16_t row, uint16_t pitch, MaskReg& f32Mask, MaskReg& all) {
    auto lo = DecodeGroup(record, group, f32Mask);
    auto hi = DecodeGroup(record, group + 1, f32Mask);
    RegTensor<Output> value, unused;
    DeInterleave(value, unused, lo, hi);
    auto* dst = out + group * 64 * pitch + row * 16;
    StoreAlign<Output, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
        dst, value, pitch, 1, all);
}

template <bool UnrollGroups = false, typename Output>
__simd_vf__ void PackFp8Kv(
    __ubuf__ Output* out, __ubuf__ uint8_t* in,
    uint16_t rows, uint16_t pitch, uint16_t padded_rows) {
    auto all = CreateMask<Output, MaskPattern::ALL>();
    auto half = CreateMask<Output, MaskPattern::H>();
    auto f32Mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<Output> zero;
    Duplicate(zero, 0);
    for (uint16_t r = 0; r < rows; ++r) {
        auto* record = in + r * 608;
        if constexpr (UnrollGroups) {
            PackFp8Pair(out, record, 0, r, pitch, f32Mask, all);
            PackFp8Pair(out, record, 2, r, pitch, f32Mask, all);
            PackFp8Pair(out, record, 4, r, pitch, f32Mask, all);
        } else {
            for (uint16_t group = 0; group < 6; group += 2) {
                PackFp8Pair(out, record, group, r, pitch, f32Mask, all);
            }
        }
        RegTensor<Output> value, unused, rope;
        auto tail = DecodeGroup(record, 6, f32Mask);
        DeInterleave(value, unused, tail, zero);
        auto* dstTail = out + 384 * pitch + r * 16;
        StoreAlign<Output, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
            dstTail, value, pitch, 1, half);
        if constexpr (__is_same(Output, bfloat16_t)) {
            LoadAlign(rope, reinterpret_cast<__ubuf__ bfloat16_t*>(record));
        } else {
            RegTensor<bfloat16_t> rope_bf16;
            RegTensor<float> rope_f32;
            RegTensor<Output> rope_fp16;
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(
                rope_bf16, reinterpret_cast<__ubuf__ bfloat16_t*>(record));
            Cast<float, bfloat16_t, expand>(rope_f32, rope_bf16, f32Mask);
            Cast<Output, float, narrow>(rope_fp16, rope_f32, f32Mask);
            DeInterleave(rope, unused, rope_fp16, zero);
        }
        auto* dstRope = out + 448 * pitch + r * 16;
        StoreAlign<Output, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
            dstRope, rope, pitch, 1, half);
    }
    for (uint16_t r = rows; r < padded_rows; ++r) {
        for (uint16_t c = 0; c < 512; c += 128) {
            auto* dst = out + c * pitch + r * 16;
            StoreAlign<Output, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                dst, zero, pitch, 1, all);
        }
    }
}

extern "C" {
[aicore] __attribute__((always_inline)) void pack_fp8_as_half_nz(
    uint64_t dst, uint64_t src, int32_t rows, int32_t pitch, int32_t padded_rows) {
    PackFp8Kv<true>(reinterpret_cast<__ubuf__ half*>(dst),
                   reinterpret_cast<__ubuf__ uint8_t*>(src), rows, pitch, padded_rows);
}

}
"""
)


@tla.extern(source=_SWA_FP16_KV_SOURCE, name="pack_fp8_as_half_nz")
def _pack_fp8_as_half_nz(
    dst: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    src: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    rows: tla.Int32,
    pitch: tla.Int32,
    padded_rows: tla.Int32,
) -> None: ...


@tla.extern(source=_SINGLE_QUERY_KV_SOURCE, name="single_query_load_records")
def _single_query_load_records(
    dst: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    src: tla.Pointer[tla.UInt8, tla.AddressSpace.gm],
    page_table: tla.Pointer[tla.Int32, tla.AddressSpace.gm],
    start: tla.Int32,
    rows: tla.Int32,
    page_size: tla.Int32,
) -> None: ...


@tla.extern(source=_SINGLE_QUERY_KV_SOURCE, name="gather_fp8_records")
def _gather_fp8_records(
    dst: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    pool: tla.Pointer[tla.UInt8, tla.AddressSpace.gm],
    idx: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    table: tla.Pointer[tla.Int32, tla.AddressSpace.gm],
    rows: tla.Int32,
    page_size: tla.Int32,
) -> None: ...


@tla.extern(source=_SINGLE_QUERY_KV_SOURCE, name="gather_fp8_run_or_pairs")
def _gather_fp8_run_or_pairs(
    dst: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    pool: tla.Pointer[tla.UInt8, tla.AddressSpace.gm],
    idx: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    table: tla.Pointer[tla.Int32, tla.AddressSpace.gm],
    rows: tla.Int32,
    page_size: tla.Int32,
    tile_rows: tla.Int32,
) -> None: ...


_DECODE_CHUNK_ROWS = 16
_DECODE_CHUNK_PITCH = _DECODE_CHUNK_ROWS + 1
_DECODE_RAW_ROWS = (2 * _DECODE_CHUNK_ROWS * REC_BYTES + 2 * HEAD_DIM - 1) // (2 * HEAD_DIM)


@tla.extern(source=_SINGLE_QUERY_KV_SOURCE, name="decode_fp8_to_nz")
def _decode_fp8_to_nz(
    output: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    raw: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    rows: tla.Int32,
    pitch: tla.Int32,
) -> None: ...


@tla.jit
def _insert_decode_chunk(
    l1,
    input_ptr,
    packed_ptr,
    kv,
    indices,
    table,
    page_size,
    start,
    valid,
    offset,
    row,
    store_rows,
    sparse,
    record_lock,
    packed_lock,
    slot_free,
    first_chunk,
    dst_pitch: tla.Constexpr[int] = KV_BLOCK,
    use_run_dma: tla.Constexpr[bool] = False,
    chunk_rows: tla.Constexpr[int] = _DECODE_CHUNK_ROWS,
):
    count = valid - row
    count = count if count < store_rows else store_rows
    count = count if count > 0 else 0
    record = tla.recast_ptr(input_ptr, dtype=tla.UInt8)
    source = tla.recast_ptr(kv.ptr, dtype=tla.UInt8)
    packed = tla.recast_ptr(packed_ptr, dtype=tla.UInt16)
    record_lock.lock(pipe=tla.pipes.MTE2)
    if sparse:
        if tla.const_expr(use_run_dma):
            _gather_fp8_run_or_pairs(record, source, indices + offset, table, count, page_size, chunk_rows)
        else:
            _gather_fp8_records(record, source, indices + offset, table, count, page_size)
    else:
        _single_query_load_records(record, source, table, start + row, count, page_size)
    record_lock.unlock(pipe=tla.pipes.MTE2)
    record_lock.lock(pipe=tla.pipes.VECTOR)
    packed_lock.lock(pipe=tla.pipes.VECTOR)
    _decode_fp8_to_nz(packed, record, count, chunk_rows + 1)
    record_lock.unlock(pipe=tla.pipes.VECTOR)
    packed_lock.unlock(pipe=tla.pipes.VECTOR)
    packed_lock.lock(pipe=tla.pipes.MTE3)
    if first_chunk:
        _wait_both_aiv(slot_free, tla.pipes.MTE3)
    _single_query_insert_nz(
        tla.recast_ptr(l1 + row * 16, dtype=tla.UInt16),
        packed,
        store_rows,
        dst_pitch,
        chunk_rows + 1,
        HEAD_DIM,
    )
    packed_lock.unlock(pipe=tla.pipes.MTE3)


@tla.jit
def gather_decode_kv_to_l1(
    sync,
    bufs,
    kv,
    idx,
    idx0,
    bt,
    seq,
    bt_width,
    page_size,
    start,
    valid,
    slot,
    sparse,
    use_run_dma: tla.Constexpr[bool] = False,
    chunk_rows: tla.Constexpr[int] = _DECODE_CHUNK_ROWS,
):
    with tla.vector():
        half = (valid + 15) // 16 * 8
        first = tla.arch.sub_block_idx() * half
        l1 = _k_slot_ptr(bufs, slot)
        table = bt.ptr + seq * bt_width
        if sparse:
            local_valid = valid - first
            local_valid = local_valid if local_valid < half else half
            if local_valid > 0:
                copy_rows = (local_valid + 7) // 8 * 8
                layout = _vector_layout(copy_rows, 1)
                tla.copy(
                    tla.make_tensor(bufs.ub_phy_idx, layout),
                    tla.make_tensor(idx.ptr + idx0 + first, layout),
                )
                _signal_pipe(sync.idx_m2s0)
        for chunk in tla.range((half + chunk_rows - 1) // chunk_rows):
            offset = chunk * chunk_rows
            store_rows = half - offset
            store_rows = store_rows if store_rows < chunk_rows else chunk_rows
            if chunk % 2 == 0:
                _insert_decode_chunk(
                    l1,
                    bufs.ub_kv0,
                    bufs.ub_kv1,
                    kv,
                    bufs.ub_phy_idx,
                    table,
                    page_size,
                    start,
                    valid,
                    offset,
                    first + offset,
                    store_rows,
                    sparse,
                    sync.m_dq_rec0,
                    sync.m_dq_out0,
                    sync.kv_l1_free,
                    chunk == 0,
                    use_run_dma=use_run_dma,
                    chunk_rows=chunk_rows,
                )
            elif chunk_rows == 32:
                _insert_decode_chunk(
                    l1,
                    bufs.ub_o16,
                    bufs.ub_kv1,
                    kv,
                    bufs.ub_phy_idx,
                    table,
                    page_size,
                    start,
                    valid,
                    offset,
                    first + offset,
                    store_rows,
                    sparse,
                    sync.m_o16,
                    sync.m_dq_out0,
                    sync.kv_l1_free,
                    False,
                    use_run_dma=use_run_dma,
                    chunk_rows=chunk_rows,
                )
            else:
                _insert_decode_chunk(
                    l1,
                    bufs.ub_kv0 + _DECODE_CHUNK_ROWS * (REC_BYTES // 2),
                    bufs.ub_o16,
                    kv,
                    bufs.ub_phy_idx,
                    table,
                    page_size,
                    start,
                    valid,
                    offset,
                    first + offset,
                    store_rows,
                    sparse,
                    sync.m_dq_rec1,
                    sync.m_o16,
                    sync.kv_l1_free,
                    False,
                    use_run_dma=use_run_dma,
                    chunk_rows=chunk_rows,
                )
        _set_both_aiv(sync.kv_stage_ready, tla.pipes.MTE3)


@tla.jit
def _single_query_load_segment(
    kv,
    table,
    page_size,
    start,
    valid,
    capacity,
    n,
    base,
    l1,
    ub_record,
    ub_nz,
    sync,
    table_start=0,
):
    with tla.vector():
        half = capacity // 2
        offset = tla.arch.sub_block_idx() * half
        count = valid - offset
        count = count if count < half else half
        count = count if count > 0 else 0
        sync.m_dq_rec0.lock(pipe=tla.pipes.MTE2)
        _single_query_load_records(ub_record, kv.ptr, table.ptr + table_start, start + offset, count, page_size)
        sync.m_dq_rec0.unlock(pipe=tla.pipes.MTE2)
        sync.m_dq_rec0.lock(pipe=tla.pipes.VECTOR)
        sync.m_dq_out0.lock(pipe=tla.pipes.VECTOR)
        _single_query_dequant_nz(tla.recast_ptr(ub_nz, dtype=tla.UInt16), ub_record, count, half + 1, half)
        sync.m_dq_rec0.unlock(pipe=tla.pipes.VECTOR)
        sync.m_dq_out0.unlock(pipe=tla.pipes.VECTOR)
        sync.m_dq_out0.lock(pipe=tla.pipes.MTE3)
        _single_query_insert_nz(
            tla.recast_ptr(l1 + (base + offset) * 16, dtype=tla.UInt16),
            tla.recast_ptr(ub_nz, dtype=tla.UInt16),
            half,
            n,
            half + 1,
            HEAD_DIM,
        )
        sync.m_dq_out0.unlock(pipe=tla.pipes.MTE3)


@tla.jit
def _single_query_softmax(
    l1p,
    scores,
    prob_ub,
    sums,
    maxima,
    sinks,
    sink_ub,
    head_group,
    m,
    n,
    n_ori,
    n_cmp,
    scale,
    has_sinks,
    sync,
    shared_sinks=False,
    release_scores=False,
):
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        rows = m // 2
        dt = l1p.dtype
        p_pitch = _align16(rows)
        pitch = _align64(n)
        ub_p = tla.make_tensor(prob_ub, tla.make_layout_with_tag((rows, pitch), dt, tla.arch.zN))
        pc = tla.make_tensor(l1p, tla.make_layout_with_tag((m, n), dt, tla.arch.zN))
        sink_tile = _vector_tensor(sink_ub, rows, 1)
        if has_sinks and (not shared_sinks):
            sink_gm = _vector_tensor(sinks.ptr + head_group * m + sub * rows, rows, 1)
            tla.copy(sink_tile, sink_gm)
            _signal_pipe(sync.phy_m2v)
        _wait_both_aiv(sync.s_ready, tla.pipes.VECTOR)
        sync.m_p.lock(pipe=tla.pipes.VECTOR)
        sb = _matrix_tensor(scores, rows, pitch, pitch, 1)
        ub_sum = _stats(sums, rows)
        ub_max = _stats(maxima, rows)
        nc0 = n_ori if n_ori < 64 else 64
        nc1 = n_ori - nc0
        with tla.vec.func(mode="simd"):
            preg = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            one_lane, _ = tla.update_mask(1, dtype=tla.Float32)
            mask0, _ = tla.update_mask(nc0, dtype=tla.Float32)
            mask1, _ = tla.update_mask(nc1, dtype=tla.Float32)
            mask2, _ = tla.update_mask(n_cmp, dtype=tla.Float32)
            minreg = tla.full(MIN_F, dtype=tla.Float32)
            cast0 = _cast_slot(tla.params.RegSlot.ZERO)
            brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
            pack_store = tla.params.BlockStoreParams(block_stride=p_pitch)
            with_tail = n > KV_BLOCK
            for r in tla.range(rows):
                sink = minreg
                if has_sinks:
                    sink = _vector_view(sink_tile, r, 1).load(params=brc)
                s0 = _matrix_view(sb, r, 0, 1, 64).load()
                s1 = _matrix_view(sb, r, 1, 1, 64).load()
                v0 = tla.where(mask0, tla.mul(s0, scale, mask=preg), minreg)
                v1 = tla.where(mask1, tla.mul(s1, scale, mask=preg), minreg)
                vmax = tla.max(v0, v1, mask=preg)
                v2 = minreg
                if with_tail:
                    s2 = _matrix_view(sb, r, 2, 1, 64).load()
                    v2 = tla.where(mask2, tla.mul(s2, scale, mask=preg), minreg)
                    vmax = tla.max(vmax, v2, mask=preg)
                max_lane = vmax.reduce(tla.ReductionOp.MAX, mask=preg)
                max_val = tla.max(sink, tla.full(max_lane, dtype=tla.Float32), mask=preg)
                e0 = tla.exp(tla.sub(v0, max_val, mask=preg), mask=preg)
                e1 = tla.exp(tla.sub(v1, max_val, mask=preg), mask=preg)
                e0 = tla.where(mask0, e0, tla.full(0.0, dtype=tla.Float32))
                e1 = tla.where(mask1, e1, tla.full(0.0, dtype=tla.Float32))
                total = tla.add(
                    e0.reduce(tla.ReductionOp.ADD, mask=preg),
                    e1.reduce(tla.ReductionOp.ADD, mask=preg),
                    mask=preg,
                )
                e2 = tla.full(0.0, dtype=tla.Float32)
                if with_tail:
                    zero32 = tla.full(0.0, dtype=tla.Float32)
                    e2 = tla.where(
                        mask2,
                        tla.exp(tla.sub(v2, max_val, mask=preg), mask=preg),
                        zero32,
                    )
                    total = tla.add(total, e2.reduce(tla.ReductionOp.ADD, mask=preg), mask=preg)
                denom = tla.full(total, dtype=tla.Float32)
                if has_sinks:
                    denom = tla.add(
                        denom,
                        tla.exp(tla.sub(sink, max_val, mask=preg), mask=preg),
                        mask=preg,
                    )
                q0 = tla.div(e0, denom, mask=preg)
                q1 = tla.div(e1, denom, mask=preg)
                p0, _ = tla.deinterleave(q0.to(dt, cast0, mask=preg), q1.to(dt, cast0, mask=preg))
                _matrix_view(ub_p, r, 0, 1, 128).store(p0, params=pack_store)
                if with_tail:
                    q2 = tla.div(e2, denom, mask=preg)
                    p2, _ = tla.deinterleave(q2.to(dt, cast0, mask=preg), e2.to(dt, cast0, mask=preg))
                    half_mask, _ = tla.update_mask(64, dtype=dt)
                    _matrix_view(ub_p, r, 2, 1, 64).store(p2, params=pack_store, mask=half_mask)
                _vector_view(ub_sum, r, 1).store(
                    denom,
                    tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
                )
                _vector_view(ub_max, r, 1).store(
                    max_val,
                    tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
                )
        if release_scores:
            _set_both_aiv(sync.s_free, tla.pipes.VECTOR)
        sync.m_p.unlock(pipe=tla.pipes.VECTOR)
        sync.m_p.lock(pipe=tla.pipes.MTE3)
        _single_query_insert_nz(
            tla.recast_ptr(pc.ptr + sub * rows * 16, dtype=tla.UInt16),
            tla.recast_ptr(ub_p.ptr, dtype=tla.UInt16),
            rows,
            m,
            p_pitch,
            n,
        )
        sync.m_p.unlock(pipe=tla.pipes.MTE3)
        _set_both_aiv(sync.p_ready, tla.pipes.MTE3)


@dataclass
class SingleQueryStats:
    ub_sum: object
    ub_max: object
    ub_dm: object


@tla.jit
def _load_short_swa_by_columns(kv, table, first, visible, page, l1, raw, packed, sync):
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        half = KV_BLOCK // 2
        pitch = half + 1
        begin = sub * half
        avail = visible - begin
        avail = avail if avail < half else half
        avail = avail if avail > 0 else 0
        raw = tla.recast_ptr(raw, dtype=tla.UInt8)
        packed = tla.recast_ptr(packed, dtype=tla.UInt16)
        _single_query_load_records(raw, kv.ptr, table.ptr, first + begin, avail, page)
        _signal_pipe(sync.phy_m2v)
        # Publish each group of columns as soon as it reaches L1.
        for part in tla.range_constexpr(HEAD_DIM // D_CHUNK):
            bank = part % 2
            lock = sync.m_dq_out0 if bank == 0 else sync.m_dq_out1
            work = packed + bank * D_CHUNK * pitch
            lock.lock(pipe=tla.pipes.VECTOR)
            _pack_fp8_columns(work, raw, avail, pitch, part * 2)
            lock.unlock(pipe=tla.pipes.VECTOR)
            lock.lock(pipe=tla.pipes.MTE3)
            region = l1 + part * D_CHUNK * KV_BLOCK + begin * 16
            _single_query_insert_nz(
                tla.recast_ptr(region, dtype=tla.UInt16),
                work,
                half,
                KV_BLOCK,
                pitch,
                D_CHUNK,
            )
            lock.unlock(pipe=tla.pipes.MTE3)
            _set_both_aiv(sync.kv_stage_ready, tla.pipes.MTE3)


@tla.jit
def _single_query_pipeline(
    dense_compression: tla.Constexpr[bool],
    q: tla.Tensor,
    ori: tla.Tensor,
    cmp: tla.Tensor,
    bt_o: tla.Tensor,
    bt_c: tla.Tensor,
    cu_o: tla.Tensor,
    cu_c: tla.Tensor,
    sinks: tla.Tensor,
    out: tla.Tensor,
    lse: tla.Tensor,
    scale: tla.Float32,
    n: tla.Constexpr[int],
    page_o: tla.Constexpr[int],
    page_c: tla.Constexpr[int],
    has_sink: tla.Constexpr[bool],
    enable_lse: tla.Constexpr[bool],
    sparse_idx: tla.Tensor,
    topk: tla.Tensor,
):
    m = 16
    dt = q.ptr.dtype
    rows = m // 2
    cap_cmp = n - KV_BLOCK
    paged_swa = dense_compression and n == KV_BLOCK
    overlap_dequant = paged_swa or not dense_compression
    if tla.const_expr(dense_compression):
        half = max(KV_BLOCK // 2, cap_cmp // 2)
    else:
        half = n // 2
        local_idx = tla.allocate(cap_cmp, tla.Int32, tla.AddressSpace.ub, 256)
        raw_index = tla.allocate(cap_cmp + 128, tla.Int32, tla.AddressSpace.ub, 256) + 64
        positions = tla.allocate(cap_cmp + 64, tla.Int32, tla.AddressSpace.ub, 256)
        log_counts = tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256)
        compact_count = tla.allocate(8, tla.Int32, tla.AddressSpace.ub, 256)
    dq_in = tla.allocate(half * REC_BYTES, tla.UInt8, tla.AddressSpace.ub, 256)
    dq_rows = half + (1 if dense_compression else 2)
    dq_cols = 2 * D_CHUNK if overlap_dequant else HEAD_DIM
    dq_out = tla.allocate(dq_rows * dq_cols, dt, tla.AddressSpace.ub, 256)
    q_mem = tla.allocate(m * HEAD_DIM, dt, tla.AddressSpace.l1, 512)
    kv_mem = tla.allocate(n * HEAD_DIM, dt, tla.AddressSpace.l1, 512)
    p_mem = tla.allocate(m * n, dt, tla.AddressSpace.l1, 512)
    score_pitch = _align64(n)
    s_mem = tla.allocate(rows * score_pitch, tla.Float32, tla.AddressSpace.ub, 256)
    sink_mem = tla.allocate(rows, tla.Float32, tla.AddressSpace.ub, 256)
    ub_p = tla.allocate(_align16(rows) * score_pitch, dt, tla.AddressSpace.ub, 256)
    stats = SingleQueryStats(
        ub_sum=tla.allocate(rows, tla.Float32, tla.AddressSpace.ub, 256),
        ub_max=tla.allocate(rows, tla.Float32, tla.AddressSpace.ub, 256),
        ub_dm=tla.allocate(rows, tla.Float32, tla.AddressSpace.ub, 256),
    )
    sync = declare_sync(need_lse_war=enable_lse, need_fused_dequant=True)
    d_step = D_CHUNK
    banks = 2 if paged_swa else 1
    l0a = tla.allocate(banks * m * n, dt, tla.AddressSpace.l0a, 512)
    if tla.const_expr(not dense_compression):
        l0a1 = tla.allocate(m * 64, dt, tla.AddressSpace.l0a, 512)
    b_width = banks * d_step if dense_compression else 128 + 64
    l0b = tla.allocate(n * b_width, dt, tla.AddressSpace.l0b, 512)
    l0s = tla.allocate(m * n, tla.Float32, tla.AddressSpace.l0c, 1024)
    l0o = tla.allocate(m * HEAD_DIM, tla.Float32, tla.AddressSpace.l0c, 1024)
    head_group = tla.arch.block_idx()
    end = cu_o[1]
    start = end - KV_BLOCK if end > KV_BLOCK else 0
    visible = end - start
    if tla.const_expr(dense_compression):
        compressed = cu_c[1] if cap_cmp else tla.as_numeric(0)
        if tla.const_expr(overlap_dequant):
            _load_short_swa_by_columns(ori, bt_o, start, visible, page_o, kv_mem, dq_in, dq_out, sync)
        else:
            _single_query_load_segment(
                ori,
                bt_o,
                page_o,
                start,
                visible,
                KV_BLOCK,
                n,
                0,
                kv_mem,
                dq_in,
                dq_out,
                sync,
            )
        if cap_cmp:
            _single_query_load_segment(
                cmp,
                bt_c,
                page_c,
                0,
                compressed,
                cap_cmp,
                n,
                KV_BLOCK,
                kv_mem,
                dq_in,
                dq_out,
                sync,
            )
    else:
        compressed = cu_c[1]
        requested = topk[0]
        if requested < compressed:
            compressed = requested if requested > 0 else tla.as_numeric(0)
        if has_sink:
            with tla.vector():
                sub = tla.arch.sub_block_idx()
                sink_view = _vector_layout(rows, 1)
                tla.copy(
                    tla.make_tensor(sink_mem, sink_view),
                    tla.make_tensor(sinks.ptr + head_group * m + sub * rows, sink_view),
                )
        _single_query_load_csa(
            ori,
            cmp,
            bt_o,
            bt_c,
            sparse_idx,
            page_o,
            page_c,
            start,
            visible,
            compressed,
            cap_cmp,
            n,
            kv_mem,
            dq_in,
            dq_out,
            local_idx,
            raw_index,
            positions,
            log_counts,
            compact_count,
            sync,
        )
    if tla.const_expr(not overlap_dequant):
        with tla.vector():
            _set_both_aiv(sync.kv_stage_ready, tla.pipes.MTE3)
    with tla.cube():
        q_l1 = tla.make_tensor(q_mem, tla.make_layout_with_tag((m, HEAD_DIM), dt, tla.arch.zN))
        q_gm = tla.make_tensor(
            q.ptr + head_group * m * HEAD_DIM,
            tla.make_layout_with_tag((m, HEAD_DIM), dt, tla.arch.RowMajor),
        )
        k_l1 = tla.make_tensor(kv_mem, tla.make_layout_with_tag((HEAD_DIM, n), dt, tla.arch.nZ))
        s_l0 = tla.make_tensor(l0s, tla.make_layout_with_tag((m, n), tla.Float32, tla.arch.L0Clayout))
        s_ub = _matrix_tensor(s_mem, m, n, score_pitch, 1, tla.arch.RowMajor)
        tla.set_flag(sync.ab_free0)
        if tla.const_expr(overlap_dequant or not dense_compression):
            tla.set_flag(sync.ab_free1)
        tla.copy(q_l1, q_gm)
        _signal_pipe(sync.q_l1_ready)
        if tla.const_expr(not overlap_dequant):
            _wait_both_aiv(sync.kv_stage_ready, tla.pipes.MTE1)
        if tla.const_expr(dense_compression):
            for d in static_range(HEAD_DIM // d_step):
                bank = d % banks
                free = sync.ab_free0 if bank == 0 else sync.ab_free1
                ready = sync.ab_ready0 if bank == 0 else sync.ab_ready1
                a = _matrix_view(q_l1, 0, d, m, d_step)
                b = _matrix_view(k_l1, d, 0, d_step, n)
                qa = tla.make_tensor_like(l0a + bank * m * d_step, a)
                kb = tla.make_tensor_like(l0b + bank * n * d_step, b)
                tla.wait_flag(free)
                tla.copy(qa, a)
                if overlap_dequant:
                    _wait_both_aiv(sync.kv_stage_ready, tla.pipes.MTE1)
                tla.copy(kb, b)
                _signal_pipe(ready)
                tla.mmad(s_l0, qa, kb, init_c=d == 0)
                tla.set_flag(free)
        else:
            for offset, depth, alternate in (
                (0, 128, False),
                (128, 64, True),
                (192, 128, False),
                (320, 64, True),
                (384, 128, False),
            ):
                a = _matrix_tile(q_l1, 0, offset, m, depth)
                b = _matrix_tile(k_l1, offset, 0, depth, n)
                free = sync.ab_free1 if alternate else sync.ab_free0
                ready = sync.ab_ready1 if alternate else sync.ab_ready0
                qa = tla.make_tensor_like(l0a1 if alternate else l0a, a)
                kb = tla.make_tensor_like(l0b + n * 128 if alternate else l0b, b)
                tla.wait_flag(free)
                tla.copy(qa, a)
                # The load at offset 192 also waits for columns 256 through 383.
                if offset != 320:
                    _wait_both_aiv(sync.kv_stage_ready, tla.pipes.MTE1)
                tla.copy(kb, b)
                _signal_pipe(ready)
                tla.mmad(s_l0, qa, kb, init_c=offset == 0)
                tla.set_flag(free)
        _signal_pipe(sync.s_mm_ready)
        tla.copy(
            s_ub,
            s_l0,
            tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M),
        )
        _set_both_aiv(sync.s_ready, tla.pipes.FIX)
    if tla.const_expr(dense_compression):
        _single_query_softmax(
            p_mem,
            s_mem,
            ub_p,
            stats.ub_sum,
            stats.ub_max,
            sinks,
            sink_mem,
            head_group,
            m,
            n,
            visible,
            compressed,
            scale,
            has_sink,
            sync,
        )
    else:
        _normalize_csa_short(
            p_mem,
            s_mem,
            ub_p,
            stats.ub_sum,
            stats.ub_max,
            sink_mem,
            m,
            n,
            visible,
            compressed,
            compact_count,
            log_counts,
            scale,
            has_sink,
            sync,
        )
    if enable_lse:
        lse_copy_out(sync, stats, lse, head_group, m, rows)
    if tla.const_expr(dense_compression and not overlap_dequant):
        wait_p_ready(sync)
    with tla.cube():
        p_l1 = tla.make_tensor(p_mem, tla.make_layout_with_tag((m, n), dt, tla.arch.zN))
        pa = tla.make_tensor_like(l0a, p_l1)
        v_l1 = tla.make_tensor(kv_mem, tla.make_layout_with_tag((n, HEAD_DIM), dt, tla.arch.zN))
        if tla.const_expr(dense_compression):
            for d in static_range(HEAD_DIM // d_step):
                bank = d % banks
                free = sync.ab_free0 if bank == 0 else sync.ab_free1
                ready = sync.ab_ready0 if bank == 0 else sync.ab_ready1
                v = _matrix_view(v_l1, 0, d, n, d_step)
                vb = tla.make_tensor_like(l0b + bank * n * d_step, v)
                ob = tla.make_tensor(
                    l0o + d * m * d_step,
                    tla.make_layout_with_tag((m, d_step), tla.Float32, tla.arch.L0Clayout),
                )
                tla.wait_flag(free)
                if tla.const_expr(overlap_dequant):
                    tla.copy(vb, v)
                    if d == 0:
                        _wait_both_aiv(sync.p_ready, tla.pipes.MTE1)
                        tla.copy(pa, p_l1)
                else:
                    if d == 0:
                        tla.copy(pa, p_l1)
                    tla.copy(vb, v)
                _signal_pipe(ready)
                tla.mmad(ob, pa, vb, init_c=True)
                tla.set_flag(free)
        else:
            for offset, depth, alternate in (
                (128, 64, True),
                (0, 128, False),
                (320, 64, True),
                (192, 128, False),
                (384, 128, False),
            ):
                v = _matrix_tile(v_l1, 0, offset, n, depth)
                vb = tla.make_tensor_like(l0b + n * 128 if alternate else l0b, v)
                ob = tla.make_tensor(
                    l0o + offset * m,
                    tla.make_layout_with_tag((m, depth), tla.Float32, tla.arch.L0Clayout),
                )
                free = sync.ab_free1 if alternate else sync.ab_free0
                ready = sync.ab_ready1 if alternate else sync.ab_ready0
                tla.wait_flag(free)
                tla.copy(vb, v)
                if offset == 128:
                    _wait_both_aiv(sync.p_ready, tla.pipes.MTE1)
                    tla.copy(pa, p_l1)
                _signal_pipe(ready)
                tla.mmad(ob, pa, vb, init_c=True)
                tla.set_flag(free)
        o_l0 = tla.make_tensor(
            l0o,
            tla.make_layout_with_tag((m, HEAD_DIM), tla.Float32, tla.arch.L0Clayout),
        )
        o_gm = tla.make_tensor(
            out.ptr + head_group * m * HEAD_DIM,
            tla.make_layout_with_tag((m, HEAD_DIM), dt, tla.arch.RowMajor),
        )
        _signal_pipe(sync.o_mm_ready0)
        tla.copy(o_gm, o_l0)


@tla.kernel
def sparse_flash_mla_single_query_kernel(
    q: tla.Tensor,
    ori: tla.Tensor,
    cmp: tla.Tensor,
    bt_o: tla.Tensor,
    bt_c: tla.Tensor,
    cu_o: tla.Tensor,
    cu_c: tla.Tensor,
    sinks: tla.Tensor,
    out: tla.Tensor,
    lse: tla.Tensor,
    scale: tla.Float32,
    n: tla.Constexpr[int],
    page_o: tla.Constexpr[int],
    page_c: tla.Constexpr[int],
    has_sink: tla.Constexpr[bool],
    enable_lse: tla.Constexpr[bool],
) -> None:
    _single_query_pipeline(
        True,
        q,
        ori,
        cmp,
        bt_o,
        bt_c,
        cu_o,
        cu_c,
        sinks,
        out,
        lse,
        scale,
        n,
        page_o,
        page_c,
        has_sink,
        enable_lse,
        None,
        None,
    )


@tla.jit
def _single_query_load_csa(
    ori,
    cmp,
    ori_table,
    cmp_table,
    indices,
    page_o,
    page_c,
    start,
    visible,
    compressed,
    cap_cmp,
    n,
    l1,
    raw,
    nz,
    ub_index,
    raw_index,
    positions,
    log_counts,
    compact_count,
    sync,
):
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        ori_half = KV_BLOCK // 2
        cmp_half = cap_cmp // 2
        ori_offset = sub * ori_half
        cmp_offset = sub * cmp_half
        if compressed > 0:
            full_index = _vector_layout(cap_cmp, 1)
            tla.copy(
                tla.make_tensor(raw_index, full_index),
                tla.make_tensor(indices.ptr, full_index),
            )
        ori_count = visible - ori_offset
        ori_count = ori_count if ori_count < ori_half else ori_half
        ori_count = ori_count if ori_count > 0 else 0
        raw_cmp = raw + ori_half * REC_BYTES
        ori_rows = ori_half + 1
        cmp_rows = cmp_half + 1
        packed = tla.recast_ptr(nz, dtype=tla.UInt16)
        sync.m_dq_rec0.lock(pipe=tla.pipes.MTE2)
        _single_query_load_records(raw, ori.ptr, ori_table.ptr, start + ori_offset, ori_count, page_o)
        groups = tla.as_numeric(0)
        if compressed > 0:
            _signal_pipe(sync.phy_m2v)
            _fold_one_cmp_row(raw_index, positions, ub_index, log_counts, compact_count, compressed)
            _signal_pipe(sync.phy_vs)
            count = _vector_tensor(compact_count, 1, 1)[0]
            groups = count if count >= 0 else -count
        cmp_count = groups - cmp_offset
        cmp_count = cmp_count if cmp_count < cmp_half else cmp_half
        cmp_count = cmp_count if cmp_count > 0 else 0
        if cmp_count > 0:
            _gather_fp8_records(
                raw_cmp,
                cmp.ptr,
                ub_index + cmp_offset,
                cmp_table.ptr,
                cmp_count,
                page_c,
            )
        sync.m_dq_rec0.unlock(pipe=tla.pipes.MTE2)
        for part in tla.range_constexpr(HEAD_DIM // D_CHUNK):
            bank = part % 2
            pack_lock = sync.m_dq_out0 if bank == 0 else sync.m_dq_out1
            nz_o = packed + bank * (ori_rows + cmp_rows) * D_CHUNK
            nz_c = nz_o + ori_rows * D_CHUNK
            sync.m_dq_rec0.lock(pipe=tla.pipes.VECTOR)
            pack_lock.lock(pipe=tla.pipes.VECTOR)
            _pack_fp8_columns(nz_o, raw, ori_count, ori_rows, part * 2)
            _pack_fp8_columns(nz_c, raw_cmp, cmp_count, cmp_rows, part * 2)
            sync.m_dq_rec0.unlock(pipe=tla.pipes.VECTOR)
            pack_lock.unlock(pipe=tla.pipes.VECTOR)
            pack_lock.lock(pipe=tla.pipes.MTE3)
            column_base = l1 + part * D_CHUNK * n
            _single_query_insert_nz(
                tla.recast_ptr(column_base + ori_offset * 16, dtype=tla.UInt16),
                nz_o,
                ori_half,
                n,
                ori_rows,
                D_CHUNK,
            )
            _single_query_insert_nz(
                tla.recast_ptr(column_base + (KV_BLOCK + cmp_offset) * 16, dtype=tla.UInt16),
                nz_c,
                cmp_half,
                n,
                cmp_rows,
                D_CHUNK,
            )
            pack_lock.unlock(pipe=tla.pipes.MTE3)
            _set_both_aiv(sync.kv_stage_ready, tla.pipes.MTE3)


_CSA_SHORT_NORM = r"""
#include "kernel_operator.h"
using namespace AscendC::MicroAPI;

static constexpr CastTrait prob_bf16 = {RegLayout::ZERO, SatMode::SAT,
                                       MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

__simd_vf__ void NormalizeShortRows(__ubuf__ bfloat16_t* probs, __ubuf__ float* scores,
                                  __ubuf__ float* sinks, __ubuf__ float* sums, __ubuf__ float* maxima,
                                  __ubuf__ float* log_counts, int32_t n_ori, int32_t n_cmp,
                                  float scale, int32_t has_sink) {
    auto all = CreateMask<float, MaskPattern::ALL>();
    auto bf16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
    auto bf16_half = CreateMask<bfloat16_t, MaskPattern::H>();
    uint32_t size0 = n_ori < 64 ? n_ori : 64;
    uint32_t size1 = n_ori > 64 ? n_ori - 64 : 0;
    uint32_t size2 = n_cmp;
    uint32_t single = 1;
    auto valid0 = UpdateMask<float>(size0);
    auto valid1 = UpdateMask<float>(size1);
    auto valid2 = UpdateMask<float>(size2);
    auto one = UpdateMask<float>(single);
    RegTensor<float> neg, unity, logs, scale_reg;
    RegTensor<bfloat16_t> zero;
    if (n_cmp > 0) {
        LoadAlign(logs, log_counts);
    } else {
        Duplicate(logs, 0.0f);
    }
    Duplicate(scale_reg, scale);
    Duplicate(neg, -3.4028234663852886e38f);
    Duplicate(unity, 1.0f);
    Duplicate(zero, 0);
    UnalignRegForStore max_store, sum_store;
    for (uint16_t row = 0; row < 8; ++row) {
        auto* data = scores + row * 192;
        RegTensor<float> a, b, c, peak, sink, joined, denom, element, inv;
        LoadAlign(a, data);
        LoadAlign(b, data + 64);
        LoadAlign(c, data + 128);
        Muls(a, a, scale, all);
        Muls(b, b, scale, all);
        RegTensor<float> weighted = logs;
        MulAddDst(weighted, c, scale_reg, all);
        c = weighted;
        Select(a, a, neg, valid0);
        Select(b, b, neg, valid1);
        Select(c, c, neg, valid2);
        Max(peak, a, b, all);
        Max(peak, peak, c, all);
        ReduceMax(peak, peak, all);
        Duplicate(peak, peak, all);
        if (has_sink) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(sink, sinks + row);
            Max(peak, peak, sink, all);
        }
        ExpSub(a, a, peak, valid0);
        ExpSub(b, b, peak, valid1);
        ExpSub(c, c, peak, valid2);
        Add(joined, a, b, all);
        Add(joined, joined, c, all);
        ReduceSum(denom, joined, all);
        if (has_sink) {
            ExpSub(element, sink, peak, one);
            Add(denom, denom, element, one);
        }
        Div(inv, unity, denom, one);
        Duplicate(inv, inv, all);
        Mul(a, a, inv, all);
        Mul(b, b, inv, all);
        Mul(c, c, inv, all);
        RegTensor<bfloat16_t> p0, p1, p2, packed, last, unused;
        Cast<bfloat16_t, float, prob_bf16>(p0, a, all);
        Cast<bfloat16_t, float, prob_bf16>(p1, b, all);
        Cast<bfloat16_t, float, prob_bf16>(p2, c, all);
        DeInterleave(packed, unused, p0, p1);
        DeInterleave(last, unused, p2, zero);
        auto* row_start = probs + row * 16;
        auto* tail = row_start + 128 * 16;
        StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
            row_start, packed, 16, 1, bf16);
        StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
            tail, last, 16, 1, bf16_half);
        StoreUnAlign(maxima, peak, max_store, 1);
        StoreUnAlign(sums, denom, sum_store, 1);
    }
    StoreUnAlignPost(maxima, max_store, 0);
    StoreUnAlignPost(sums, sum_store, 0);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
}

extern "C" [aicore] __attribute__((always_inline)) void csa_short_norm(
    uint64_t p, uint64_t s, uint64_t h, uint64_t z, uint64_t m, uint64_t logs,
    int32_t n_ori, int32_t n_cmp, float scale, int32_t has_sink) {
    NormalizeShortRows(reinterpret_cast<__ubuf__ bfloat16_t*>(p),
                       reinterpret_cast<__ubuf__ float*>(s),
                       reinterpret_cast<__ubuf__ float*>(h),
                       reinterpret_cast<__ubuf__ float*>(z),
                       reinterpret_cast<__ubuf__ float*>(m), reinterpret_cast<__ubuf__ float*>(logs),
                       n_ori, n_cmp, scale, has_sink);
}
"""


@tla.extern(source=_CSA_SHORT_NORM, name="csa_short_norm")
def _csa_short_norm(
    p: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    s: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    h: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    z: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    m: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    logs: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    n_ori: tla.Int32,
    n_cmp: tla.Int32,
    scale: tla.Float32,
    has_sink: tla.Int32,
) -> None: ...


@tla.jit
def _normalize_csa_short(
    l1p,
    scores,
    prob_ub,
    sums,
    maxima,
    sink_ub,
    m,
    n,
    n_ori,
    n_cmp,
    compact_count,
    logs,
    scale,
    has_sinks,
    sync,
):
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        rows = m // 2
        dt = l1p.dtype
        p_pitch = _align16(rows)
        pitch = _align64(n)
        ub_p = tla.make_tensor(prob_ub, tla.make_layout_with_tag((rows, pitch), dt, tla.arch.zN))
        pc = tla.make_tensor(l1p, tla.make_layout_with_tag((m, n), dt, tla.arch.zN))
        _wait_both_aiv(sync.s_ready, tla.pipes.VECTOR)
        groups = tla.as_numeric(0)
        if n_cmp > 0:
            count = _vector_tensor(compact_count, 1, 1)[0]
            groups = count if count >= 0 else -count
        sync.m_p.lock(pipe=tla.pipes.VECTOR)
        _csa_short_norm(
            ub_p.ptr,
            scores,
            sink_ub,
            sums,
            maxima,
            logs,
            n_ori,
            groups,
            scale,
            tla.as_numeric(int(has_sinks)),
        )
        sync.m_p.unlock(pipe=tla.pipes.VECTOR)
        sync.m_p.lock(pipe=tla.pipes.MTE3)
        _single_query_insert_nz(
            tla.recast_ptr(pc.ptr + sub * rows * 16, dtype=tla.UInt16),
            tla.recast_ptr(ub_p.ptr, dtype=tla.UInt16),
            rows,
            m,
            p_pitch,
            n,
        )
        sync.m_p.unlock(pipe=tla.pipes.MTE3)
        _set_both_aiv(sync.p_ready, tla.pipes.MTE3)


@tla.kernel
def sparse_flash_mla_csa_short_kernel(
    q: tla.Tensor,
    ori: tla.Tensor,
    cmp: tla.Tensor,
    bt_o: tla.Tensor,
    bt_c: tla.Tensor,
    cu_o: tla.Tensor,
    cu_c: tla.Tensor,
    sinks: tla.Tensor,
    out: tla.Tensor,
    lse: tla.Tensor,
    sparse_idx: tla.Tensor,
    topk: tla.Tensor,
    scale: tla.Float32,
    n: tla.Constexpr[int],
    page_o: tla.Constexpr[int],
    page_c: tla.Constexpr[int],
    has_sink: tla.Constexpr[bool],
    enable_lse: tla.Constexpr[bool],
) -> None:
    _single_query_pipeline(
        False,
        q,
        ori,
        cmp,
        bt_o,
        bt_c,
        cu_o,
        cu_c,
        sinks,
        out,
        lse,
        scale,
        n,
        page_o,
        page_c,
        has_sink,
        enable_lse,
        sparse_idx,
        topk,
    )


@dataclass
class RollingHcaBuffers:
    l1_q: object
    l1_k: object
    l1_p: object
    l0a: object
    l0b: object
    l0c_s: object
    l0c_o: object
    ub_s: object
    ub_p: object
    ub_sink: object
    ub_sum: object
    ub_max: object
    ub_dm: object
    ub_kv0: object
    ub_kv1: object
    q_rows: object


@tla.jit
def _decode_hca_resident_cmp(sync, bufs, kv, table, valid, page, width: tla.Constexpr[int]):
    with tla.vector():
        first = tla.arch.sub_block_idx() * (width // 2)
        l1 = _k_slot_ptr(bufs, 2)
        for chunk in tla.range_constexpr(width // (2 * _DECODE_CHUNK_ROWS)):
            row = first + chunk * _DECODE_CHUNK_ROWS
            _insert_decode_chunk(
                l1,
                bufs.ub_kv0,
                bufs.ub_kv1,
                kv,
                None,
                table.ptr,
                page,
                0,
                valid,
                0,
                row,
                _DECODE_CHUNK_ROWS,
                False,
                sync.m_dq_rec1,
                sync.m_dq_out1,
                None,
                False,
                dst_pitch=width,
            )
        _set_both_aiv(sync.kv_stage_ready, tla.pipes.MTE3)


@tla.jit
def _load_hca_shared_cmp(kv, table, ptr, valid, page, stride, width, sync):
    dt = kv.ptr.dtype
    with tla.cube():
        dst = tla.make_tensor(ptr, tla.make_layout_with_tag((HEAD_DIM, width), dt, tla.arch.nZ))
        pos = tla.as_numeric(0)
        for offset in tla.range(0, valid, page):
            count = valid - offset
            count = count if count < page else page
            phys = table[offset // page]
            phys = phys if phys >= 0 else 0
            src_view = _matrix_layout(HEAD_DIM, count, 1, HEAD_DIM, tla.arch.ColumnMajor)
            src = tla.make_tensor(kv.ptr + phys * stride, src_view)
            tla.copy(_matrix_tile(dst, 0, offset, HEAD_DIM, count), src)
            pos = offset + count
        first = table[0]
        first = first if first >= 0 else 0
        row_view = _matrix_layout(HEAD_DIM, 1, 1, HEAD_DIM, tla.arch.ColumnMajor)
        row = tla.make_tensor(kv.ptr + first * stride, row_view)
        for padding in tla.range(pos, width):
            tla.copy(_matrix_tile(dst, 0, padding, HEAD_DIM, 1), row)
        _signal_pipe(sync.k_l1_ready2)


@tla.jit
def _rolling_hca_qk(buf, slot, cmp_width, sync, inline_records: tla.Constexpr[bool] = False):
    m = Q_ROWS
    rows = m // 2
    width = KV_BLOCK + cmp_width
    pitch = (width + VL - 1) // VL * VL
    dt = buf.l1_q.dtype
    with tla.cube():
        q_l1 = tla.make_tensor(
            _q_slot_ptr(buf, 2 * slot),
            tla.make_layout_with_tag((m, HEAD_DIM), dt, tla.arch.zN),
        )
        acc = buf.l0c_s + slot * m * width
        s_l0 = tla.make_tensor(acc, tla.make_layout_with_tag((m, width), tla.Float32, tla.arch.L0Clayout))
        s_ub = _matrix_tensor(buf.ub_s + slot * rows * pitch, m, width, pitch, 1, tla.arch.RowMajor)
        if slot == 0:
            tla.wait_flag(sync.q_l1_ready)
            tla.wait_flag(sync.s_fix_done)
        else:
            tla.wait_flag(sync.q_second_ready)
            tla.wait_flag(sync.s_fix_done1)
        if inline_records:
            _wait_both_aiv(sync.kv_stage_ready, tla.pipes.MTE1)
        else:
            _k_slot_ready_wait(sync, slot)
        for part in (0, 1):
            n = KV_BLOCK if part == 0 else cmp_width
            mem = _k_slot_ptr(buf, slot) if part == 0 else _k_slot_ptr(buf, 2)
            k_l1 = tla.make_tensor(mem, tla.make_layout_with_tag((HEAD_DIM, n), dt, tla.arch.nZ))
            frag = tla.make_tensor(
                acc + part * m * KV_BLOCK,
                tla.make_layout_with_tag((m, n), tla.Float32, tla.arch.L0Clayout),
            )
            for d in (0, 1, 2, 3):
                ab = d % 2
                free = sync.ab_free0 if ab == 0 else sync.ab_free1
                ready = sync.ab_ready0 if ab == 0 else sync.ab_ready1
                a = _matrix_view(q_l1, 0, d, m, D_CHUNK)
                b = _matrix_view(k_l1, d, 0, D_CHUNK, n)
                qa = tla.make_tensor_like(buf.l0a + ab * m * D_CHUNK, a)
                kb = tla.make_tensor_like(buf.l0b + ab * D_CHUNK * KV_BLOCK, b)
                tla.wait_flag(free)
                tla.copy(qa, a)
                tla.copy(kb, b)
                _signal_pipe(ready)
                tla.mmad(frag, qa, kb, init_c=d == 0)
                tla.set_flag(free)
        if slot == 0:
            tla.set_flag(sync.q_l0a_free)
            tla.set_flag(sync.s_mm_ready)
        else:
            tla.set_flag(sync.q_second_free)
            tla.set_flag(sync.s_mm_ready1)
        _wait_both_aiv(sync.s_free, tla.pipes.FIX)
        if slot == 0:
            tla.wait_flag(sync.s_mm_ready)
        else:
            tla.wait_flag(sync.s_mm_ready1)
        tla.copy(
            s_ub,
            s_l0,
            tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M),
        )
        if slot == 0:
            tla.set_flag(sync.s_fix_done)
        else:
            tla.set_flag(sync.s_fix_done1)
        _set_both_aiv(sync.s_ready, tla.pipes.FIX)


@tla.jit
def _rolling_hca_pv(buf, out, token, slot, cmp_width, sync, inline_records: tla.Constexpr[bool] = False):
    m = Q_ROWS
    n = KV_BLOCK + cmp_width
    dt = buf.l1_q.dtype
    wait_p_ready(sync)
    with tla.cube():
        pc = tla.make_tensor(buf.l1_p + slot * m * n, tla.make_layout_with_tag((m, n), dt, tla.arch.zN))
        tla.wait_flag(sync.o_fix_done0)
        for part in (0, 1):
            width = KV_BLOCK if part == 0 else cmp_width
            mem = _k_slot_ptr(buf, slot) if part == 0 else _k_slot_ptr(buf, 2)
            vv = tla.make_tensor(mem, tla.make_layout_with_tag((width, HEAD_DIM), dt, tla.arch.zN))
            pa = _matrix_tile(pc, 0, part * KV_BLOCK, m, width)
            # The compressed part is only a few keys wide, so fold as many
            # output dim panels into one mmad as a single L0B slot can hold.
            tight = ((D_CHUNK * KV_BLOCK) // cmp_width) // D_CHUNK * D_CHUNK
            panel = D_CHUNK + part * (tight - D_CHUNK)
            panels = HEAD_DIM // panel
            for d in tla.range_constexpr(panels):
                ab = d % 2
                free = sync.ab_free0 if ab == 0 else sync.ab_free1
                ready = sync.ab_ready0 if ab == 0 else sync.ab_ready1
                vp = _matrix_view(vv, 0, d, width, panel)
                p0 = tla.make_tensor_like(buf.l0a + ab * m * D_CHUNK, pa)
                v0 = tla.make_tensor_like(buf.l0b + ab * D_CHUNK * KV_BLOCK, vp)
                oo = tla.make_tensor(
                    buf.l0c_o + d * m * panel,
                    tla.make_layout_with_tag((m, panel), tla.Float32, tla.arch.L0Clayout),
                )
                tla.wait_flag(free)
                if d < 2:
                    tla.copy(p0, pa)
                tla.copy(v0, vp)
                _signal_pipe(ready)
                tla.mmad(oo, p0, v0, init_c=part == 0)
                tla.set_flag(free)
            if part == 0:
                if inline_records:
                    _set_both_aiv(sync.kv_l1_free, tla.pipes.MTE1)
                else:
                    _k_slot_free(sync, slot)
        acc = tla.make_tensor(
            buf.l0c_o,
            tla.make_layout_with_tag((m, HEAD_DIM), tla.Float32, tla.arch.L0Clayout),
        )
        dst = tla.make_tensor(
            out.ptr + token * m * HEAD_DIM,
            tla.make_layout_with_tag((m, HEAD_DIM), dt, tla.arch.RowMajor),
        )
        _signal_pipe(sync.o_mm_ready0)
        tla.copy(dst, acc, cache_policy=tla.params.CachePolicy.DISABLE)
        tla.set_flag(sync.o_fix_done0)


@tla.kernel
def sparse_flash_mla_rolling_hca_kernel(
    q: tla.Tensor,
    ori_kv: tla.Tensor,
    cmp_kv: tla.Tensor,
    ori_bt: tla.Tensor,
    cmp_bt: tla.Tensor,
    cu_q: tla.Tensor,
    cu_kv: tla.Tensor,
    cu_cmp: tla.Tensor,
    sinks: tla.Tensor,
    out: tla.Tensor,
    lse: tla.Tensor,
    softmax_scale: tla.Float32,
    ori_pa_block_size: tla.Constexpr[int],
    ori_pa_stride: tla.Constexpr[int],
    cmp_pa_block_size: tla.Constexpr[int],
    cmp_pa_stride: tla.Constexpr[int],
    cmp_blk: tla.Constexpr[int],
    has_sinks: tla.Constexpr[bool],
    enable_lse: tla.Constexpr[bool],
    inline_records: tla.Constexpr[bool] = False,
    preprocessing: _KvPreparation | None = None,
) -> None:
    m = Q_ROWS
    rows = m // 2
    width = KV_BLOCK + cmp_blk
    pitch = (width + VL - 1) // VL * VL
    dt = q.ptr.dtype
    storage = None
    if tla.const_expr(preprocessing is not None):
        storage = tla.allocate(_ATTENTION_UB_BYTES, tla.UInt8, tla.AddressSpace.ub, 256)
        _prepare_kv_phase(preprocessing, ori_kv, cmp_kv, storage)
    arena = _phase_view(storage)
    buf = RollingHcaBuffers(
        l1_q=tla.allocate(2 * m * HEAD_DIM, dt, tla.AddressSpace.l1, 512),
        l1_k=tla.allocate((2 * KV_BLOCK + cmp_blk) * HEAD_DIM, dt, tla.AddressSpace.l1, 512),
        l1_p=tla.allocate(2 * m * width, dt, tla.AddressSpace.l1, 512),
        l0a=tla.allocate(2 * m * D_CHUNK, dt, tla.AddressSpace.l0a, 512),
        l0b=tla.allocate(2 * KV_BLOCK * D_CHUNK, dt, tla.AddressSpace.l0b, 512),
        l0c_s=tla.allocate(2 * m * width, tla.Float32, tla.AddressSpace.l0c, 1024),
        l0c_o=tla.allocate(m * HEAD_DIM, tla.Float32, tla.AddressSpace.l0c, 1024),
        ub_s=_take_ub(arena, 2 * rows * pitch, tla.Float32, 256),
        ub_p=_take_ub(arena, rows * pitch, dt, 256),
        ub_sink=_take_ub(arena, rows, tla.Float32, 256),
        ub_sum=_take_ub(arena, rows, tla.Float32, 256),
        ub_max=_take_ub(arena, rows, tla.Float32, 256),
        ub_dm=_take_ub(arena, rows, tla.Float32, 256),
        ub_kv0=_take_ub(arena, _DECODE_CHUNK_ROWS * REC_BYTES, tla.UInt8, 256) if inline_records else None,
        ub_kv1=_take_ub(arena, _DECODE_CHUNK_PITCH * HEAD_DIM, tla.UInt16, 256) if inline_records else None,
        q_rows=Q_ROWS,
    )
    sync = declare_sync(
        need_lse_war=enable_lse,
        two_q_slots=True,
        direct_kv=inline_records,
        need_fused_dequant=inline_records,
    )
    init_sync(sync)
    init_sync_preload(sync)
    with tla.cube():
        tla.set_flag(sync.q_second_free)
    with tla.vector():
        if has_sinks:
            shape = _vector_layout(rows, 1)
            src = tla.make_tensor(sinks.ptr + tla.arch.sub_block_idx() * rows, shape)
            tla.copy(tla.make_tensor(buf.ub_sink, shape), src)
            _signal_pipe(sync.phy_m2v)
    q_len = cu_q[1]
    ori_len = cu_kv[1]
    cmp_len = cu_cmp[1]
    quota = (q_len + tla.arch.block_num() - 1) // tla.arch.block_num()
    first = tla.arch.block_idx() * quota
    count = q_len - first
    count = count if count < quota else quota
    if count > 0:
        if inline_records:
            with tla.cube():
                for _ in tla.range_constexpr(2):
                    _set_both_aiv(sync.kv_l1_free, tla.pipes.MTE1)
            _decode_hca_resident_cmp(sync, buf, cmp_kv, cmp_bt, cmp_len, cmp_pa_block_size, cmp_blk)
            with tla.cube():
                _wait_both_aiv(sync.kv_stage_ready, tla.pipes.MTE1)
        else:
            _load_hca_shared_cmp(
                cmp_kv,
                cmp_bt,
                _k_slot_ptr(buf, 2),
                cmp_len,
                cmp_pa_block_size,
                cmp_pa_stride,
                cmp_blk,
                sync,
            )
        for step in tla.range(count + 2):
            if step < count:
                token = first + step
                slot = step % 2
                window_end = ori_len - q_len + token + 1
                visible = window_end if window_end < KV_BLOCK else KV_BLOCK
                load_rolling_q(sync, buf, q, token, m, slot)
                if inline_records:
                    _swa_load_quantized_window(
                        sync,
                        buf,
                        ori_kv,
                        ori_bt,
                        window_end,
                        visible,
                        slot,
                        step >= 2,
                        ori_pa_block_size,
                    )
                else:
                    load_rolling_window(
                        sync,
                        buf,
                        ori_kv,
                        ori_bt,
                        window_end,
                        visible,
                        slot,
                        step >= 2,
                        ori_pa_block_size,
                        ori_pa_stride,
                    )
            if step > 0 and step <= count:
                query = first + step - 1
                compute_slot = (step - 1) % 2
                compute_end = ori_len - q_len + query + 1
                compute_visible = compute_end if compute_end < KV_BLOCK else KV_BLOCK
                _rolling_hca_qk(buf, compute_slot, cmp_blk, sync, inline_records)
                _single_query_softmax(
                    buf.l1_p + compute_slot * m * width,
                    buf.ub_s + compute_slot * rows * pitch,
                    buf.ub_p,
                    buf.ub_sum,
                    buf.ub_max,
                    sinks,
                    buf.ub_sink,
                    0,
                    m,
                    width,
                    compute_visible,
                    cmp_len,
                    softmax_scale,
                    has_sinks,
                    sync,
                    True,
                    True,
                )
                if enable_lse:
                    lse_copy_out(sync, buf, lse, query, m, rows)
            if step >= 2:
                _rolling_hca_pv(
                    buf,
                    out,
                    first + step - 2,
                    (step - 2) % 2,
                    cmp_blk,
                    sync,
                    inline_records,
                )


_GROUP_QUERY_DMA_SOURCE = r"""
#include "kernel_operator.h"

extern "C" {
[aicore] __attribute__((always_inline)) void load_group_query(
    uint64_t dst, uint64_t src, int32_t queries) {
    constexpr uint64_t heads = 16;
    constexpr uint64_t head_dim = 512;
    const uint64_t dst_pitch = heads * queries;
    set_mte2_nz_para((heads << 48) | (dst_pitch << 32) | (1ULL << 16) | queries);
    copy_gm_to_cbuf_multi_nd2nz(reinterpret_cast<__cbuf__ half *>(dst),
        reinterpret_cast<__gm__ half *>(src), 0, head_dim * 2, 0, heads, head_dim,
        64 * head_dim * 2, false);
}

}
"""


@tla.extern(source=_GROUP_QUERY_DMA_SOURCE, name="load_group_query")
def _load_group_query(
    dst: tla.Pointer[tla.Float16, tla.AddressSpace.l1],
    src: tla.Pointer[tla.Float16, tla.AddressSpace.gm],
    count: tla.Int32,
) -> None: ...


@tla.jit
def _load_grouped_hca(
    kv,
    cmp,
    table,
    cmp_bt,
    start,
    n_ori,
    n_cmp,
    seq,
    page_size,
    table_width,
    cmp_page_size,
    cmp_width,
    n,
    l1,
    record,
    packed,
    sync,
):
    with tla.vector():
        half = n // 2
        row = tla.arch.sub_block_idx() * half
        n_first = n_ori - row
        n_first = n_first if n_first < half else half
        n_last = 0
        if row + n_first == n_ori:
            n_last = n_cmp if n_cmp < half - n_first else half - n_first
        sync.m_dq_rec0.lock(pipe=tla.pipes.MTE2)
        _single_query_load_records(
            record,
            kv.ptr,
            table.ptr + seq * table_width,
            start + row,
            n_first,
            page_size,
        )
        if n_last > 0:
            _single_query_load_records(
                record + n_first * REC_BYTES,
                cmp.ptr,
                cmp_bt.ptr + seq * cmp_width,
                0,
                n_last,
                cmp_page_size,
            )
        sync.m_dq_rec0.unlock(pipe=tla.pipes.MTE2)
        sync.m_dq_rec0.lock(pipe=tla.pipes.VECTOR)
        for slab in static_range(HEAD_DIM // D_CHUNK):
            slot = slab % 2
            lease = sync.m_dq_out0 if slot == 0 else sync.m_dq_out1
            dst = tla.recast_ptr(packed + slot * (half + 1) * D_CHUNK, dtype=tla.UInt16)
            lease.lock(pipe=tla.pipes.VECTOR)
            _pack_fp8_columns(dst, record, n_first + n_last, half + 1, slab * 2)
            lease.unlock(pipe=tla.pipes.VECTOR)
            lease.lock(pipe=tla.pipes.MTE3)
            _single_query_insert_nz(
                tla.recast_ptr(l1 + slab * n * D_CHUNK + row * 16, dtype=tla.UInt16),
                dst,
                half,
                n,
                half + 1,
                D_CHUNK,
            )
            lease.unlock(pipe=tla.pipes.MTE3)
            _set_both_aiv(sync.kv_stage_ready, tla.pipes.MTE3)
        sync.m_dq_rec0.unlock(pipe=tla.pipes.VECTOR)


@tla.jit
def _grouped_softmax(
    prob_l1,
    prob_ub,
    scores_ptr,
    sinks_ub,
    lse_ub,
    sinks,
    lse,
    group,
    first_query,
    q_count,
    m,
    n,
    scale,
    has_sinks,
    enable_lse,
    sync,
    has_cmp: tla.Constexpr[bool] = False,
    compressed=0,
):
    with tla.vector():
        rows = m // 2
        sub = tla.arch.sub_block_idx()
        row0 = sub * rows
        pitch = _align64(n)
        src = _matrix_tensor(scores_ptr, rows, pitch, pitch, 1)
        p_pitch = _align16(rows)
        dst = tla.make_tensor(prob_ub, tla.make_layout_with_tag((rows, pitch), prob_l1.dtype, tla.arch.zN))
        svec = _stats(sinks_ub, 16)
        if has_sinks:
            sgm = _vector_tensor(sinks.ptr + group * 16, 16, 1)
            tla.copy(svec, sgm)
            _signal_pipe(sync.phy_m2v)
        stats = _stats(lse_ub, rows)
        _wait_both_aiv(sync.s_ready, tla.pipes.VECTOR)
        with tla.vec.func(mode="simd"):
            all32 = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            one, _ = tla.update_mask(1, dtype=tla.Float32)
            zero = tla.full(0.0, dtype=tla.Float32)
            low = tla.full(MIN_F, dtype=tla.Float32)
            lanes = tla.arange(base=0, order="increase", dtype=tla.Int32)
            brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
            cast = _cast_slot(tla.params.RegSlot.ZERO)
            block_store = tla.params.BlockStoreParams(block_stride=p_pitch)
            for query in tla.range(q_count // 2):
                token = sub * (q_count // 2) + query
                masks = ()
                for c in tla.range_constexpr(pitch // 64):
                    ids = tla.add(lanes, c * 64)
                    mask = tla.bitwise_and(tla.cmp(ids, token, "ge"), tla.cmp(ids, token + KV_BLOCK, "lt"))
                    if has_cmp:
                        ori_count = q_count + KV_BLOCK - 1
                        mask = tla.bitwise_or(
                            mask,
                            tla.bitwise_and(
                                tla.cmp(ids, ori_count, "ge"),
                                tla.cmp(ids, ori_count + compressed, "lt"),
                            ),
                        )
                    masks += (mask,)
                for head in tla.range(16):
                    r = query * 16 + head
                    seed = low
                    if has_sinks:
                        seed = _vector_view(svec, head, 1).load(params=brc)
                    max_lane = seed
                    values = ()
                    for c in tla.range_constexpr(pitch // 64):
                        ss = _matrix_view(src, r, c, 1, 64).load()
                        val = tla.where(masks[c], tla.mul(ss, scale, mask=all32), low)
                        values += (val,)
                        max_lane = tla.max(max_lane, val, mask=all32)
                    max_v = tla.full(
                        max_lane.reduce(tla.ReductionOp.MAX, mask=all32),
                        dtype=tla.Float32,
                    )
                    exps = ()
                    sums = zero
                    for c in tla.range_constexpr(pitch // 64):
                        val = tla.where(
                            masks[c],
                            tla.exp(tla.sub(values[c], max_v, mask=all32), mask=all32),
                            zero,
                        )
                        exps += (val,)
                        sums = tla.add(sums, val, mask=all32)
                    part_sum = tla.full(sums.reduce(tla.ReductionOp.ADD, mask=all32), dtype=tla.Float32)
                    if has_sinks:
                        part_sum = tla.add(
                            part_sum,
                            tla.exp(tla.sub(seed, max_v, mask=all32), mask=all32),
                            mask=all32,
                        )
                    inv = tla.div(tla.full(1.0, dtype=tla.Float32), part_sum, mask=all32)
                    for c in tla.range_constexpr((pitch + 127) // 128):
                        e0 = tla.mul(exps[2 * c], inv, mask=all32).to(prob_l1.dtype, cast, mask=all32)
                        if 2 * c + 1 < pitch // 64:
                            e1 = tla.mul(exps[2 * c + 1], inv, mask=all32).to(prob_l1.dtype, cast, mask=all32)
                            p0, _ = tla.deinterleave(e0, e1)
                            _matrix_view(dst, r, c, 1, 128).store(p0, params=block_store)
                        else:
                            p1, _ = tla.deinterleave(e0, e0)
                            half_mask, _ = tla.update_mask(64, dtype=prob_l1.dtype)
                            _matrix_view(dst, r, 2 * c, 1, 64).store(p1, params=block_store, mask=half_mask)
                    if enable_lse:
                        _vector_view(stats, r, 1).store(
                            tla.add(tla.log(part_sum, mask=all32), max_v, mask=all32),
                            tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
                        )
        _signal_pipe(sync.p_data_ready)
        _single_query_insert_nz(
            tla.recast_ptr(prob_l1 + row0 * 16, dtype=tla.UInt16),
            tla.recast_ptr(prob_ub, dtype=tla.UInt16),
            rows,
            m,
            p_pitch,
            n,
        )
        _set_both_aiv(sync.p_ready, tla.pipes.MTE3)
        if enable_lse:
            shape = tla.make_shape(q_count // 2, 16)
            dest = tla.make_tensor(
                lse.ptr + (first_query + row0 // 16) * 64 + group * 16,
                tla.make_layout(shape, tla.make_stride(64, 1)),
            )
            source = tla.make_tensor(lse_ub, tla.make_layout(shape, tla.make_stride(16, 1)))
            tla.copy(dest, source)


@tla.kernel
def sparse_flash_mla_grouped_dense_kernel(
    q: tla.Tensor,
    kv: tla.Tensor,
    cmp: tla.Tensor,
    page_table: tla.Tensor,
    cmp_bt: tla.Tensor,
    cu_kv: tla.Tensor,
    cu_cmp: tla.Tensor,
    sinks: tla.Tensor,
    out: tla.Tensor,
    lse: tla.Tensor,
    scale: tla.Float32,
    q_count: tla.Constexpr[int],
    page_size: tla.Constexpr[int],
    table_width: tla.Constexpr[int],
    cmp_page_size: tla.Constexpr[int],
    cmp_table_width: tla.Constexpr[int],
    has_sinks: tla.Constexpr[bool],
    enable_lse: tla.Constexpr[bool],
) -> None:
    m = 16 * q_count
    dt = q.ptr.dtype
    rows = m // 2
    ori_count = KV_BLOCK + q_count - 1
    has_cmp = cmp_page_size > 0
    n = KV_BLOCK + 16 + (64 if has_cmp else 0)
    raw_half = n // 2
    score_pitch = _align64(n)
    dq_in = tla.allocate(raw_half * REC_BYTES, tla.UInt8, tla.AddressSpace.ub, 256)
    dq_out = tla.allocate(
        (raw_half + 1) * (2 * D_CHUNK if has_cmp else HEAD_DIM),
        dt,
        tla.AddressSpace.ub,
        256,
    )
    s_ub_ptr = tla.allocate(rows * score_pitch, tla.Float32, tla.AddressSpace.ub, 256)
    p_ub = tla.allocate(_align16(rows) * score_pitch, dt, tla.AddressSpace.ub, 256)
    sinks_ub = tla.allocate(16, tla.Float32, tla.AddressSpace.ub, 256)
    lse_ub = tla.allocate(rows, tla.Float32, tla.AddressSpace.ub, 256)
    q_l1_ptr = tla.allocate(m * HEAD_DIM, dt, tla.AddressSpace.l1, 512)
    k_l1_ptr = tla.allocate(n * HEAD_DIM, dt, tla.AddressSpace.l1, 512)
    p_l1_ptr = tla.allocate(m * n, dt, tla.AddressSpace.l1, 512)
    d_step = 64
    l0a = tla.allocate(m * n, dt, tla.AddressSpace.l0a, 512)
    l0b = tla.allocate(2 * n * d_step, dt, tla.AddressSpace.l0b, 512)
    l0c = tla.allocate(m * HEAD_DIM, tla.Float32, tla.AddressSpace.l0c, 1024)
    sync = declare_sync(need_fused_dequant=True)
    task = tla.arch.block_idx()
    group = task % 4
    seq = task // 4
    first_query = seq * q_count
    end = cu_kv[seq + 1] - cu_kv[seq]
    compressed = tla.as_numeric(0)
    if has_cmp:
        compressed = cu_cmp[seq + 1] - cu_cmp[seq]
        _load_grouped_hca(
            kv,
            cmp,
            page_table,
            cmp_bt,
            end - ori_count,
            ori_count,
            compressed,
            seq,
            page_size,
            table_width,
            cmp_page_size,
            cmp_table_width,
            n,
            k_l1_ptr,
            dq_in,
            dq_out,
            sync,
        )
    else:
        _single_query_load_segment(
            kv,
            page_table,
            page_size,
            end - ori_count,
            ori_count,
            n,
            n,
            0,
            k_l1_ptr,
            dq_in,
            dq_out,
            sync,
            table_start=seq * table_width,
        )
        with tla.vector():
            _set_both_aiv(sync.kv_stage_ready, tla.pipes.MTE3)
    with tla.cube():
        q_l1 = tla.make_tensor(q_l1_ptr, tla.make_layout_with_tag((m, HEAD_DIM), dt, tla.arch.zN))
        k_l1 = tla.make_tensor(k_l1_ptr, tla.make_layout_with_tag((HEAD_DIM, n), dt, tla.arch.nZ))
        scores = tla.make_tensor(l0c, tla.make_layout_with_tag((m, n), tla.Float32, tla.arch.L0Clayout))
        s_ub = _matrix_tensor(s_ub_ptr, m, n, score_pitch, 1, tla.arch.RowMajor)
        tla.set_flag(sync.ab_free0)
        tla.set_flag(sync.ab_free1)
        _load_group_query(
            tla.recast_ptr(q_l1_ptr, dtype=tla.Float16),
            tla.recast_ptr(q.ptr + (first_query * 64 + group * 16) * HEAD_DIM, dtype=tla.Float16),
            q_count,
        )
        _signal_pipe(sync.q_l1_ready)
        if not has_cmp:
            _wait_both_aiv(sync.kv_stage_ready, tla.pipes.MTE1)
        for d in static_range(HEAD_DIM // d_step):
            if has_cmp and d * d_step % D_CHUNK == 0:
                _wait_both_aiv(sync.kv_stage_ready, tla.pipes.MTE1)
            a = _matrix_view(q_l1, 0, d, m, d_step)
            b = _matrix_view(k_l1, d, 0, d_step, n)
            slot = d % 2
            qa = tla.make_tensor_like(l0a + slot * m * d_step, a)
            kb = tla.make_tensor_like(l0b + slot * n * d_step, b)
            free = sync.ab_free0 if slot == 0 else sync.ab_free1
            ready = sync.ab_ready0 if slot == 0 else sync.ab_ready1
            tla.wait_flag(free)
            tla.copy(qa, a)
            tla.copy(kb, b)
            _signal_pipe(ready)
            tla.mmad(scores, qa, kb, init_c=d == 0)
            tla.set_flag(free)
        _signal_pipe(sync.s_mm_ready)
        tla.copy(
            s_ub,
            scores,
            tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M),
        )
        _set_both_aiv(sync.s_ready, tla.pipes.FIX)
    _grouped_softmax(
        p_l1_ptr,
        p_ub,
        s_ub_ptr,
        sinks_ub,
        lse_ub,
        sinks,
        lse,
        group,
        first_query,
        q_count,
        m,
        n,
        scale,
        has_sinks,
        enable_lse,
        sync,
        has_cmp=has_cmp,
        compressed=compressed,
    )
    wait_p_ready(sync)
    with tla.cube():
        p_l1 = tla.make_tensor(p_l1_ptr, tla.make_layout_with_tag((m, n), dt, tla.arch.zN))
        v_l1 = tla.make_tensor(k_l1_ptr, tla.make_layout_with_tag((n, HEAD_DIM), dt, tla.arch.zN))
        for d in static_range(HEAD_DIM // d_step):
            acc = tla.make_tensor(
                l0c + d * m * d_step,
                tla.make_layout_with_tag((m, d_step), tla.Float32, tla.arch.L0Clayout),
            )
            slot = d % 2
            v = _matrix_view(v_l1, 0, d, n, d_step)
            pa = tla.make_tensor(l0a, tla.make_layout_with_tag((m, n), dt, tla.arch.zN))
            vb = tla.make_tensor(
                l0b + slot * n * d_step,
                tla.make_layout_with_tag((n, d_step), dt, tla.arch.nZ),
            )
            free = sync.ab_free0 if slot == 0 else sync.ab_free1
            ready = sync.ab_ready0 if slot == 0 else sync.ab_ready1
            tla.wait_flag(free)
            if d == 0:
                tla.wait_flag(sync.ab_free1)
                tla.copy(pa, p_l1)
                tla.set_flag(sync.ab_free1)
            tla.copy(vb, v)
            _signal_pipe(ready)
            tla.mmad(acc, pa, vb, init_c=True)
            tla.set_flag(free)
        _signal_pipe(sync.o_mm_ready0)
        full_out = tla.make_tensor(
            l0c,
            tla.make_layout_with_tag((m, HEAD_DIM), tla.Float32, tla.arch.L0Clayout),
        )
        for t in static_range(q_count):
            g = tla.make_tensor(
                out.ptr + ((first_query + t) * 64 + group * 16) * HEAD_DIM,
                tla.make_layout_with_tag((16, HEAD_DIM), dt, tla.arch.RowMajor),
            )
            a = _matrix_view(full_out, t, 0, 16, HEAD_DIM)
            tla.copy(g, a)


NPU_ARCH = "--npu-arch 3510"
UB_RELEASE_FLAGS = " --cce-disable-asc-reserved-ubuf --cce-disable-vf-stack-reserved-ubuf"
KV_STAGE_BYTES_EL = 3 * 128 * 512
_LAYOUT_CONST = {"BSND": 0, "TND": 1, "PA_BBND": 2}
_OUT_POOL = {}
_LSE_POOL = {}
_ZERO_LEN = {}
_OUT_POOL_SLOTS = 4
_POOL_KEYS = 32
_EXECUTOR_CACHE = {}
_EXECUTOR_CACHE_LIMIT = 16
_BINDING_CACHE = {}
_BINDING_CACHE_LIMIT = 512
_DUMMY_CACHE = {}
_DEV_PROP = {}


def _stream_id(device):
    if device.type == "npu":
        return torch_npu.npu.current_stream(device).npu_stream
    return None


def _pool_acquire(pool, key, slots, make):
    """Return the next buffer of a small round-robin pool, bounding pool keys."""
    state = pool.get(key)
    if state is None:
        if len(pool) >= _POOL_KEYS:
            pool.clear()
        state = {"bufs": [], "i": 0}
        pool[key] = state
    while len(state["bufs"]) < slots:
        state["bufs"].append(make())
    buf = state["bufs"][state["i"] % slots]
    state["i"] += 1
    return buf


def _pooled_output(q):
    key = (str(q.device), _stream_id(q.device), tuple(q.shape), q.dtype)
    return _pool_acquire(_OUT_POOL, key, _OUT_POOL_SLOTS, lambda: torch.empty_like(q))


def _pooled_lse(device, shape):
    key = (str(device), _stream_id(device), tuple(shape))
    return _pool_acquire(
        _LSE_POOL,
        key,
        _OUT_POOL_SLOTS,
        lambda: torch.empty(tuple(shape), dtype=torch.float32, device=device),
    )


def _zero_len(device):
    key = str(device)
    cached = _ZERO_LEN.get(key)
    if cached is None:
        cached = torch.empty((0,), dtype=torch.float32, device=device)
        _ZERO_LEN[key] = cached
    return cached


def _cube_cores(device):
    key = str(device)
    cores = _DEV_PROP.get(key)
    if cores is None:
        cores = int(torch_npu.npu.get_device_properties(device).cube_core_num)
        if cores < 1:
            raise RuntimeError("NPU device reports no available Cube cores")
        _DEV_PROP[key] = cores
    return cores


def _tla_tensor(value, layout_tag=None, element_type=None):
    key = (
        value.data_ptr(),
        tuple(value.shape),
        value.dtype,
        layout_tag or tla.arch.RowMajor,
        element_type,
    )
    hit = _BINDING_CACHE.get(key)
    if hit is not None:
        return hit[1]
    contiguous = value.contiguous()
    bound = from_dlpack(
        contiguous,
        layout_tag=layout_tag or tla.arch.RowMajor,
        element_type=element_type,
    )
    bound._torch_storage = contiguous
    if len(_BINDING_CACHE) >= _BINDING_CACHE_LIMIT:
        _BINDING_CACHE.clear()
    _BINDING_CACHE[key] = (value, bound)
    return bound


def _dummy(device, dtype):
    key = (str(device), str(dtype))
    cached = _DUMMY_CACHE.get(key)
    if cached is None:
        cached = torch.zeros(1, dtype=dtype, device=device)
        _DUMMY_CACHE[key] = cached
    return cached


def _align128(n):
    return (int(n) + 127) // 128 * 128


def _check_tensor(name, value, dtype, ndim=None):
    if value is None:
        raise ValueError(f"{name} is required")
    if value.dtype != dtype:
        raise ValueError(f"{name} must be {dtype}")
    if not value.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if ndim is not None and value.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-D")


_CU_CACHE = {}
_BT_CACHE = {}
_LAUNCH_PLAN = {}
_PLAN_LIMIT = 64
_SCRATCH = {}


def _scratch(device, n, dtype, zero=True):
    key = (str(device), _stream_id(device), int(n), str(dtype), bool(zero))
    buf = _SCRATCH.get(key)
    if buf is None:
        if len(_SCRATCH) >= 32:
            _SCRATCH.clear()
        buf = (torch.zeros if zero else torch.empty)(int(n), dtype=dtype, device=device)
        _SCRATCH[key] = buf
    return buf


def _metadata_cache_key(value):
    version = value._version if isinstance(value, torch.Tensor) and (not value.is_inference()) else None
    return (id(value), version)


def _build_cu(cu, seqused, batch, per_batch, device):
    key = (
        _metadata_cache_key(cu),
        _metadata_cache_key(seqused),
        batch,
        per_batch,
        str(device),
        _stream_id(device),
    )
    hit = _CU_CACHE.get(key)
    if hit is not None and hit[0] is cu and (hit[1] is seqused):
        return hit[2]
    result = _build_cu_impl(cu, seqused, batch, per_batch, device)
    if len(_CU_CACHE) >= 64:
        _CU_CACHE.clear()
    _CU_CACHE[key] = (cu, seqused, result)
    return result


def _build_cu_impl(cu, seqused, batch, per_batch, device):
    i32 = torch.int32
    if cu is not None:
        _check_tensor("cu_seqlens", cu, i32, 1)
        t = cu.to(i32).contiguous()
        return (t, [int(v) for v in t.reshape(-1).tolist()])
    if seqused is not None:
        _check_tensor("seqused", seqused, i32, 1)
        vals = [int(v) for v in seqused.reshape(-1).tolist()]
        acc = [0]
        for v in vals:
            acc.append(acc[-1] + v)
        return (torch.tensor(acc, dtype=i32, device=device), acc)
    if per_batch is not None:
        n, step = (int(per_batch[0]), int(per_batch[1]))
        acc = [i * step for i in range(n + 1)]
        return (torch.tensor(acc, dtype=i32, device=device), acc)
    if batch is None:
        raise ValueError("cannot derive cu_seqlens: pass cu_seqlens_* or seqused_*")
    acc = [0] * (int(batch) + 1)
    return (torch.tensor(acc, dtype=i32, device=device), acc)


def _block_table(bt, kv, device):
    key = (
        _metadata_cache_key(bt),
        id(kv),
        None if kv is None else tuple(kv.shape),
        str(device),
        _stream_id(device),
    )
    hit = _BT_CACHE.get(key)
    if hit is not None and hit[0] is bt and (hit[1] is kv):
        return hit[2]
    result = _block_table_impl(bt, kv, device)
    if len(_BT_CACHE) >= 64:
        _BT_CACHE.clear()
    _BT_CACHE[key] = (bt, kv, result)
    return result


def _block_table_impl(bt, kv, device):
    i32 = torch.int32
    if bt is None:
        return (torch.zeros(1, dtype=i32, device=device), 0, 0, 0, 1)
    _check_tensor("block_table", bt, i32, 2)
    b = bt.to(i32).contiguous()
    block_size = int(kv.shape[1])
    pa_stride = int(kv.numel() // kv.shape[0])
    max_blocks = int(b.shape[1])
    pages = 1 + (KV_BLOCK - 1 + max(block_size, 1) - 1) // max(block_size, 1)
    return (b.reshape(-1), block_size, pa_stride, max_blocks, pages)


def _vectorize_flag(route, layout_kv, ori_kv, cmp_kv, ori_bt, cmp_bt, ori_w, cmp_w):
    if route not in ("csa", "os", "ocs"):
        return 0
    if layout_kv == "PA_BBND":
        ori_bs = int(ori_kv.shape[1])
        ori_ok = int(ori_bs & ori_bs - 1 == 0)
        if route == "os":
            blocksize_flag = ori_ok
            pa = int(ori_bt.shape[1]) * 4 if ori_bt is not None else 0
        else:
            cmp_bs = int(cmp_kv.shape[1])
            cmp_ok = int(cmp_bs & cmp_bs - 1 == 0)
            blocksize_flag = int(ori_ok and cmp_ok)
            max_blocks = 0
            if ori_bt is not None:
                max_blocks = max(max_blocks, int(ori_bt.shape[1]))
            if cmp_bt is not None:
                max_blocks = max(max_blocks, int(cmp_bt.shape[1]))
            pa = max_blocks * 4
    else:
        blocksize_flag = 1
        pa = 0
    vec_ub = max(pa + _align128(cmp_w) * 12, pa + _align128(ori_w) * 12)
    if blocksize_flag == 0 or vec_ub > 184 * 1024:
        return 0
    return 1


def _fa_s2_max_num(
    route,
    cu_q,
    cu_kv,
    cu_cmp,
    ori_topk,
    cmp_topk,
    ori_w,
    cmp_w,
    ori_mask_mode,
    win_l,
    win_r,
    cmp_mask_mode,
    cmp_ratio,
    resid,
    block_num,
    g_split,
):
    nseq = len(cu_q) - 1
    kv_block = KV_BLOCK

    def _ceil_div(a, b):
        return (a + b - 1) // b if a > 0 else 0

    tiles = []
    for tok in range(len(cu_q) - 1):
        seq = 0
        rowq = tok
        for bb in range(1, nseq):
            if tok >= cu_q[bb]:
                seq = bb
                rowq = tok - cu_q[bb]
        q_len = cu_q[seq + 1] - cu_q[seq]
        kv_len = cu_kv[seq + 1] - cu_kv[seq]
        causal = kv_len - q_len
        next_tok = kv_len
        pre_tok = q_len
        if ori_mask_mode == 3:
            next_tok = causal
        elif ori_mask_mode == 4:
            pre_tok = q_len if win_l == -1 else win_l - causal
            next_tok = kv_len if win_r == -1 else causal + win_r
            if pre_tok > q_len:
                pre_tok = q_len
        end = max(0, min(rowq + next_tok + 1, kv_len))
        start = max(0, min(rowq - pre_tok, kv_len))
        range_len = max(0, end - start)
        n = 0
        cmp_lines = 0
        if route in ("csa", "ocs"):
            cmp_len = cu_cmp[seq + 1] - cu_cmp[seq]
            next_cmp = cmp_len * cmp_ratio
            if cmp_mask_mode != 0:
                next_cmp = cmp_len * cmp_ratio + resid[seq] - q_len
            cmp_lines = min(max(0, (rowq + 1 + next_cmp) // cmp_ratio), cmp_len)
            if cmp_topk is not None:
                cmp_lines = min(cmp_lines, max(0, min(cmp_topk[tok], cmp_w)))
        if route == "csa":
            n += _ceil_div(range_len, kv_block)
            n += _ceil_div(cmp_lines, kv_block)
        elif route == "os":
            lines = min(range_len, kv_len)
            if ori_topk is not None:
                lines = min(lines, max(0, min(ori_topk[tok], ori_w)))
            n += _ceil_div(lines, kv_block)
        else:
            ori_lines = min(range_len, kv_len)
            if ori_topk is not None:
                ori_lines = min(ori_lines, max(0, min(ori_topk[tok], ori_w)))
            n += _ceil_div(ori_lines, kv_block)
            n += _ceil_div(cmp_lines, kv_block)
        tiles.append(n)
    per_core = [0] * max(block_num, 1)
    for t in range(len(tiles) * g_split):
        per_core[t % max(block_num, 1)] += tiles[t // g_split]
    return max(per_core) if per_core else 0


def _describe_kv(name, kv, table, cu, used, layout):
    dimensions = 3 if layout == "TND" else 4
    if kv.ndim != dimensions:
        raise ValueError(f"{layout} {name} requires a {dimensions}-D tensor")
    if layout == "PA_BBND":
        if used is None:
            raise ValueError(f"paged {name} requires seqused")
        _check_tensor(f"{name} block table", table, torch.int32, 2)
        return 0
    if layout == "TND":
        if cu is None and used is None:
            raise ValueError(f"TND {name} requires cu_seqlens or seqused")
        return 0
    return int(kv.shape[1])


def _packed_index(used, stride, batch, device):
    if used is None:
        return None
    lengths = [int(length) for length in used.reshape(-1).tolist()]
    if len(lengths) != batch or all(length == stride for length in lengths):
        return None
    parts = [
        torch.arange(seq * stride, seq * stride + length, device=device)
        for seq, length in enumerate(lengths)
        if length > 0
    ]
    return torch.cat(parts).to(torch.long) if parts else None


def _select_rows(tensor, indices):
    return tensor if indices is None else tensor.index_select(0, indices)


def _flatten_sparse(indices, lengths, total_rows, width, selection):
    ids = _select_rows(indices.reshape(total_rows, width), selection)
    sizes = _select_rows(lengths.reshape(-1), selection)
    return ids.reshape(-1).to(torch.int32).contiguous(), sizes.to(torch.int32).contiguous()


def _bind_launch_arguments(inputs):
    tensors = tuple(_tla_tensor(value) for value in inputs)
    shapes = [tuple(value.shape) for value in inputs]
    return tensors, shapes


def _record_compile_key(plan):
    if plan is None:
        return None
    row_shape = () if plan.row_index is None else tuple(plan.row_index.origin_shape)
    return (
        plan.config,
        str(plan.records.dtype),
        tuple(plan.records.origin_shape),
        tuple(plan.pages.origin_shape),
        row_shape,
    )


def _paired_launch_key(plan):
    if plan is None:
        return None
    inputs, _config, _blocks, compile_key = plan
    return (id(inputs[0]), id(inputs[3]), id(inputs[5]), id(inputs[8]), compile_key)


def _record_launch_key(plan):
    return None if plan is None else (id(plan.records), id(plan.pages), plan.config)


def _bind_record_destination(value, width, indices, preparation):
    matrix = value.reshape(-1, width)
    if preparation is None or indices is None:
        return _select_rows(matrix, indices).contiguous(), preparation
    total = int(indices.numel())
    tile = _blocks_for(total)
    storage = _pooled_kv(value.device, total, value.dtype)
    config = _RecordDequantConfig(tile, 0, total // tile)
    prepared = _RecordDequantInputs(preparation.records, preparation.pages, config, _tla_tensor(indices))
    return storage, prepared


def attention_run(
    q,
    ori_kv,
    cmp_kv,
    ori_sparse_indices,
    cmp_sparse_indices,
    ori_block_table,
    cmp_block_table,
    cu_seqlens_q,
    cu_seqlens_ori_kv,
    cu_seqlens_cmp_kv,
    seqused_q,
    seqused_ori_kv,
    seqused_cmp_kv,
    cmp_residual_kv,
    ori_topk_length,
    cmp_topk_length,
    sinks,
    metadata,
    softmax_scale,
    cmp_ratio,
    ori_mask_mode,
    cmp_mask_mode,
    ori_win_left,
    ori_win_right,
    layout_q,
    layout_kv,
    return_softmax_lse,
    *,
    compile_only=False,
    fused_dequant=0,
    single_query_kv=0,
    grouped_window_rows=0,
    rolling_records=False,
    dequant_pair=None,
    ori_preparation=None,
    cmp_preparation=None,
    _kernel=None,
):
    stream = None if compile_only else _stream_id(q.device)
    # 缓存的启动计划会重放上一次的 host 准备结果，因此必须持有这些输入对象的强引用：
    # 只要计划还在缓存里，id() 就不可能被新对象复用；命中前再做一次身份校验，
    # 杜绝“同 id 不同张量”的静默错误命中。
    plan_inputs = (
        q,
        ori_kv,
        cmp_kv,
        ori_sparse_indices,
        cmp_sparse_indices,
        ori_block_table,
        cmp_block_table,
        cu_seqlens_q,
        cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv,
        seqused_q,
        seqused_ori_kv,
        seqused_cmp_kv,
        cmp_residual_kv,
        ori_topk_length,
        cmp_topk_length,
        sinks,
        metadata,
    )
    sig = (
        stream,
        id(q),
        id(ori_kv),
        id(cmp_kv),
        id(ori_sparse_indices),
        id(cmp_sparse_indices),
        _metadata_cache_key(ori_block_table),
        _metadata_cache_key(cmp_block_table),
        _metadata_cache_key(cu_seqlens_q),
        _metadata_cache_key(cu_seqlens_ori_kv),
        _metadata_cache_key(cu_seqlens_cmp_kv),
        _metadata_cache_key(seqused_q),
        _metadata_cache_key(seqused_ori_kv),
        _metadata_cache_key(seqused_cmp_kv),
        id(cmp_residual_kv),
        id(ori_topk_length),
        id(cmp_topk_length),
        id(sinks),
        id(metadata),
        None if softmax_scale is None else float(softmax_scale),
        int(cmp_ratio),
        int(ori_mask_mode),
        int(cmp_mask_mode),
        int(ori_win_left),
        int(ori_win_right),
        str(layout_q),
        str(layout_kv),
        bool(return_softmax_lse),
        bool(compile_only),
        int(fused_dequant),
        int(single_query_kv),
        int(grouped_window_rows),
        bool(rolling_records),
        _paired_launch_key(dequant_pair),
        _record_launch_key(ori_preparation),
        _record_launch_key(cmp_preparation),
    )
    plan = _LAUNCH_PLAN.get(sig)
    if plan is not None:
        cached_inputs, make_outputs, launch, post, direct_out, direct_lse = plan
        if all(cached is current for cached, current in zip(cached_inputs, plan_inputs)):
            # 每次命中都重新取输出/ lse 缓冲，避免把上一次已返回的缓冲原地覆盖。
            out_buf, lse_buf = make_outputs()
            launch(
                out_buf if direct_out else None,
                lse_buf if direct_lse else None,
            )
            post(out_buf, lse_buf)
            return (out_buf, lse_buf)
    dtype = q.dtype
    if dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("q must be float16 or bfloat16")
    if not q.is_contiguous():
        raise ValueError("q must be contiguous")
    if int(q.shape[-1]) != HEAD_DIM:
        raise ValueError(f"head_dim must be {HEAD_DIM}")
    heads = int(q.shape[-2])
    if heads < 1:
        raise ValueError("q must have at least one head")
    if layout_q not in ("TND", "BSND"):
        raise ValueError("layout_q must be TND or BSND")
    if layout_kv not in ("TND", "BSND", "PA_BBND"):
        raise ValueError("layout_kv must be TND, BSND or PA_BBND")
    if layout_kv != "PA_BBND" and layout_q != layout_kv:
        raise ValueError("non-paged Q and KV layouts must match")
    ori_records = int(fused_dequant) & 2 == 2
    cmp_records = int(fused_dequant) & 1 == 1
    if ori_records or cmp_records:
        for _name, _kv, _flag in (
            ("ori_kv", ori_kv, ori_records),
            ("cmp_kv", cmp_kv, cmp_records),
        ):
            if _kv is None or not _flag:
                continue
            if _kv.dtype not in (torch.uint8, torch.int8):
                raise ValueError(f"{_name} records must be uint8/int8")
            if not _kv.is_contiguous():
                raise ValueError(f"{_name} records must be contiguous")
            if int(_kv.shape[-1]) != REC_BYTES:
                raise ValueError(f"{_name} records must have {REC_BYTES} bytes per row")
    if not ori_records:
        _check_tensor("ori_kv", ori_kv, dtype)
    if int(ori_kv.shape[-2]) != 1:
        raise ValueError("only a single KV head (num_kv_heads == 1) is supported")
    ori_mask_mode = int(ori_mask_mode)
    cmp_mask_mode = int(cmp_mask_mode)
    cmp_ratio = int(cmp_ratio)
    if ori_mask_mode not in (0, 3, 4):
        raise ValueError("ori_mask_mode must be 0, 3 or 4")
    if cmp_mask_mode not in (0, 3):
        raise ValueError("cmp_mask_mode must be 0 or 3")
    if cmp_ratio < 1:
        raise ValueError("cmp_ratio must be positive")
    if cmp_kv is None and cmp_mask_mode != 0:
        raise ValueError("cmp_mask_mode must be 0 without compressed KV")
    if cmp_kv is None and cmp_sparse_indices is not None:
        raise ValueError("compressed sparse indices require compressed KV")
    if metadata is None or metadata.dtype != torch.int32:
        raise ValueError("metadata must be int32")
    if metadata.ndim != 1:
        raise ValueError("metadata must be 1-D")
    scale_value = float(softmax_scale)
    want_lse = bool(return_softmax_lse)
    has_cmp = cmp_kv is not None
    has_ori_idx = ori_sparse_indices is not None
    has_cmp_idx = cmp_sparse_indices is not None
    paged = layout_kv == "PA_BBND"
    if layout_q == "TND":
        if q.ndim != 3:
            raise ValueError("TND query layout requires q [T1, N1, 512]")
        if cu_seqlens_q is None and seqused_q is None:
            raise ValueError("TND query layout requires int32 cu_seqlens_q")
        batch = int(cu_seqlens_q.numel()) - 1 if cu_seqlens_q is not None else int(seqused_q.numel())
        total_rows = int(q.shape[0])
        s1_len = 0
    else:
        if q.ndim != 4:
            raise ValueError("BSND query layout requires q [B, S1, N1, 512]")
        batch = int(q.shape[0])
        s1_len = int(q.shape[1])
        total_rows = batch * s1_len
    kv_bs = _describe_kv(
        "ori_kv",
        ori_kv,
        ori_block_table,
        cu_seqlens_ori_kv,
        seqused_ori_kv,
        layout_kv,
    )
    if paged and ori_block_table.shape[0] != batch:
        raise ValueError("ori_block_table batch mismatch")
    cmp_bs = 0
    if has_cmp:
        if not cmp_records:
            _check_tensor("cmp_kv", cmp_kv, dtype)
        cmp_bs = _describe_kv(
            "cmp_kv",
            cmp_kv,
            cmp_block_table,
            cu_seqlens_cmp_kv,
            seqused_cmp_kv,
            layout_kv,
        )
    for name, value in (
        ("ori_sparse_indices", ori_sparse_indices),
        ("cmp_sparse_indices", cmp_sparse_indices),
        ("ori_topk_length", ori_topk_length),
        ("cmp_topk_length", cmp_topk_length),
        ("seqused_q", seqused_q),
        ("seqused_ori_kv", seqused_ori_kv),
        ("seqused_cmp_kv", seqused_cmp_kv),
        ("cmp_residual_kv", cmp_residual_kv),
    ):
        if value is not None:
            _check_tensor(name, value, torch.int32)
    if sinks is not None:
        if sinks.dtype != torch.float32 or not sinks.is_contiguous():
            raise ValueError("sinks must be contiguous float32")
        if int(sinks.numel()) != heads:
            raise ValueError("sinks must have N1 elements")
    ori_w = int(ori_sparse_indices.shape[-1]) if has_ori_idx else 0
    cmp_w = int(cmp_sparse_indices.shape[-1]) if has_cmp_idx else 0
    if has_ori_idx:
        if int(ori_sparse_indices.numel()) != total_rows * ori_w:
            raise ValueError("ori_sparse_indices shape does not match the query rows")
    if has_cmp_idx:
        if int(cmp_sparse_indices.numel()) != total_rows * cmp_w:
            raise ValueError("cmp_sparse_indices shape does not match the query rows")
    if has_cmp_idx and has_ori_idx:
        route = "ocs"
    elif has_cmp_idx:
        route = "csa"
    elif has_ori_idx:
        if has_cmp:
            raise ValueError("ori sparse indices with compressed KV require cmp_sparse_indices (ORI_CMP_SPARSE route)")
        route = "os"
    elif has_cmp:
        route = "hca"
    else:
        route = "swa"
    if (
        (ori_records or cmp_records)
        and route != "csa"
        and (not (single_query_kv or grouped_window_rows or rolling_records))
    ):
        raise ValueError("fused_dequant (R-15 内联反量化) 只实现于 CSA 分支")
    if route == "csa" and cmp_topk_length is None:
        raise ValueError("CSA route requires cmp_topk_length")
    if route == "os" and ori_topk_length is None:
        raise ValueError("ORI_SPARSE route requires ori_topk_length")
    if route == "ocs" and (ori_topk_length is None or cmp_topk_length is None):
        raise ValueError("ORI_CMP_SPARSE route requires both *_topk_length")
    device = q.device
    i32 = torch.int32
    f32 = torch.float32
    zero_len = _zero_len(device)
    if total_rows == 0:
        output = _pooled_output(q)
        lse = (
            _pooled_lse(
                device,
                (1, total_rows, heads) if layout_q == "TND" else (batch, 1, s1_len, heads),
            )
            if want_lse
            else zero_len
        )
        return (output, lse)
    per_q = (batch, s1_len) if layout_q == "BSND" else None
    per_kv = (batch, kv_bs) if layout_kv == "BSND" else None
    cu_q_t, cu_q = _build_cu(cu_seqlens_q, seqused_q, batch, per_q, device)
    cu_kv_t, cu_kv = _build_cu(cu_seqlens_ori_kv, seqused_ori_kv, batch, per_kv, device)
    num_seqs = len(cu_q) - 1

    q_rows_idx = _packed_index(seqused_q, s1_len, batch, device) if layout_q == "BSND" else None
    kv_rows_idx = _packed_index(seqused_ori_kv, kv_bs, batch, device) if layout_kv == "BSND" else None
    cmp_rows_idx = _packed_index(seqused_cmp_kv, cmp_bs, batch, device) if has_cmp and layout_kv == "BSND" else None
    run_rows = int(q_rows_idx.numel()) if q_rows_idx is not None else total_rows
    if has_cmp:
        cmp_per_batch = (batch, cmp_bs) if layout_kv == "BSND" else None
        cu_cmp_t, cu_cmp = _build_cu(cu_seqlens_cmp_kv, seqused_cmp_kv, batch, cmp_per_batch, device)
    else:
        cu_cmp_t, cu_cmp = (None, [0, 0])
    bt_o_t, pa_o_bs, pa_o_stride, pa_o_max, pa_o_pages = _block_table(ori_block_table, ori_kv, device)
    if has_cmp:
        bt_c_t, pa_c_bs, pa_c_stride, pa_c_max, pa_c_pages = _block_table(cmp_block_table, cmp_kv, device)
    else:
        bt_c_t = _dummy(device, i32)
        pa_c_bs = pa_c_stride = pa_c_max = pa_c_pages = 0
    g_split = 2 if heads > 64 else 1
    # Wide-M SWA: every head of one query shares a single KV tile, so a full
    # 128-row Q panel is always valid (one attention task per query token).
    if (
        route == "swa"
        and heads == 128
        and g_split == 2
        and dtype == torch.bfloat16
        and ori_mask_mode == 4
        and int(ori_win_right) == 0
        and 0 <= int(ori_win_left) <= KV_BLOCK - 1
        and int(cu_q[-1]) > 1
        and all(int(cu_kv[i + 1]) > int(cu_kv[i]) for i in range(num_seqs))
    ):
        g_split = 1
    if g_split == 1 and heads % 4 == 0 and (int(cu_q[-1]) == 1):
        g_split = 4 if route in ("swa", "hca") else 2
    block_num = min(_cube_cores(device), WS_BLOCKS)
    if (
        route == "swa"
        and rolling_records
        and block_num == 28
        and run_rows >= 26 * KV_BLOCK
        and (_SWA_CACHE_WRITE_PHASES * _SWA_CACHE_ROW_BUDGET) // run_rows == 2
    ):
        queries_per_core = (run_rows + 25) // 26
        # Keep the query ranges from sharing a single writeback phase.
        if queries_per_core % _SWA_CACHE_WRITE_PHASES != 0:
            block_num = 26
    _n_task = int(cu_q[-1]) * g_split if cu_q else 0
    if 0 < _n_task < block_num:
        block_num = _n_task
    direct_kv = (
        route == "csa"
        and fused_dequant == 3
        and (run_rows > 1)
        and (heads == Q_ROWS)
        and (dtype == torch.bfloat16)
        and (ori_kv.dtype == cmp_kv.dtype == torch.uint8)
        and (pa_o_bs > 0)
        and (pa_c_bs > 0)
        and (cmp_w % KV_BLOCK == 0)
    )
    split_decode = (
        not compile_only
        and direct_kv
        and paged
        and (layout_q == "TND")
        and (cmp_mask_mode == 0)
        and (ori_mask_mode == 4)
        and (ori_win_left == KV_BLOCK - 1)
        and (ori_win_right == 0)
        and (cu_q[0] == 0)
        and (cu_q[-1] == run_rows)
        and (block_num < run_rows <= block_num * 3 // 2)
        and (cmp_w >= 2 * KV_BLOCK)
        and (cmp_w % (2 * KV_BLOCK) == 0)
        and all((0 <= cu_q[i + 1] - cu_q[i] <= cu_kv[i + 1] - cu_kv[i] for i in range(num_seqs)))
    )
    bounded_decode = split_decode and g_split == 1 and (cmp_w <= 1024)
    bounded_batch = (
        direct_kv
        and not compile_only
        and g_split == 1
        and cmp_mask_mode == 0
        and _FUSED_MAX_Q_ROWS < run_rows == num_seqs * 4
        and cmp_w <= 1024
        and all(offset == 4 * i for i, offset in enumerate(cu_q))
    )
    output = torch.empty_like(q) if split_decode else _pooled_output(q)
    pad_heads_e = 0
    pad_out_e = None
    pad_lse_e = None
    if want_lse:
        lse_shape = (1, total_rows, heads) if layout_q == "TND" else (batch, 1, s1_len, heads)
        lse = torch.empty(lse_shape, dtype=f32, device=device) if split_decode else _pooled_lse(device, lse_shape)
        lse_flat = (
            torch.empty(run_rows * heads, dtype=f32, device=device) if q_rows_idx is not None else lse.reshape(-1)
        )
    else:
        lse = zero_len
        lse_flat = torch.empty(run_rows * heads, dtype=f32, device=device)
    q_rows_flat = _select_rows(q.reshape(total_rows, heads * HEAD_DIM), q_rows_idx)
    q2 = q_rows_flat.reshape(-1, HEAD_DIM).contiguous()
    kv_width = REC_BYTES if ori_records else HEAD_DIM
    kv2, ori_preparation = _bind_record_destination(ori_kv, kv_width, kv_rows_idx, ori_preparation)
    if q_rows_idx is not None:
        out_pack = torch.empty(run_rows, heads * HEAD_DIM, dtype=output.dtype, device=device)
        out2 = out_pack.reshape(-1, HEAD_DIM)
    else:
        out_pack = None
        out2 = output.reshape(total_rows * heads, HEAD_DIM)
    cmp2 = None
    if has_cmp:
        cmp_width = REC_BYTES if cmp_records else HEAD_DIM
        cmp2, cmp_preparation = _bind_record_destination(cmp_kv, cmp_width, cmp_rows_idx, cmp_preparation)
    sinks_use = sinks if sinks is not None else torch.zeros(heads, dtype=f32, device=device)
    has_sinks = 0 if sinks is None else 1
    resid = (
        cmp_residual_kv.reshape(-1).to(i32).contiguous()
        if cmp_residual_kv is not None and cmp_ratio > 1 and (cmp_mask_mode != 0)
        else torch.zeros(num_seqs, dtype=i32, device=device)
    )
    kv_layout = _LAYOUT_CONST[layout_kv]
    is_vec = _vectorize_flag(
        route,
        layout_kv,
        ori_kv,
        cmp_kv if has_cmp else ori_kv,
        ori_block_table,
        cmp_block_table if has_cmp else None,
        ori_w,
        cmp_w,
    )
    tiling = _scratch(device, 4, i32, zero=True)
    tiling.zero_()
    if route in ("csa", "os", "ocs") and g_split == 2:
        ori_topk = [int(v) for v in ori_topk_length.reshape(-1).tolist()] if ori_topk_length is not None else None
        cmp_topk = [int(v) for v in cmp_topk_length.reshape(-1).tolist()] if cmp_topk_length is not None else None
        resid_list = [int(v) for v in resid.reshape(-1).tolist()]
        tiling[1] = _fa_s2_max_num(
            route,
            cu_q,
            cu_kv,
            cu_cmp,
            ori_topk,
            cmp_topk,
            ori_w,
            cmp_w,
            ori_mask_mode,
            int(ori_win_left),
            int(ori_win_right),
            cmp_mask_mode,
            cmp_ratio,
            resid_list,
            block_num,
            g_split,
        )
    scale_t = tla.Float32(scale_value)
    if route in ("os", "ocs"):
        ws = _scratch(device, WS_BLOCKS * KV_STAGE_BYTES_EL, dtype)
    else:
        ws = _dummy(device, dtype)
    fold_preparation = None
    # Cube operands and the score fixpipe SPLIT_M halves only line up on whole
    # 16-row fractals. For per-task head tiles that are not 16-aligned, run the
    # sparse/HCA kernels on a padded head tile and compact the real heads back.
    q_use = q2
    sinks_use2 = sinks_use
    out_use = out2
    lse_use = lse_flat
    heads_e = heads
    if (
        g_split == 2
        and ((heads + 1) // 2) % 16 != 0
        and out_pack is None
        and not single_query_kv
        and not grouped_window_rows
        and not rolling_records
        and route in ("hca", "csa")
    ):
        half_g = (heads + 1) // 2
        m_pad = (half_g + 15) // 16 * 16
        heads_e = m_pad * g_split
        n_tok = int(q2.shape[0]) // heads
        q_pad = torch.zeros((n_tok * heads_e, HEAD_DIM), dtype=q2.dtype, device=device)
        q_pad.view(n_tok, heads_e, HEAD_DIM)[:, :heads] = q2.view(n_tok, heads, HEAD_DIM)
        q_use = q_pad
        s_pad = torch.zeros(heads_e, dtype=f32, device=device)
        s_pad[:heads] = sinks_use
        sinks_use2 = s_pad
        out_use = torch.empty((run_rows * heads_e, HEAD_DIM), dtype=output.dtype, device=device)
        lse_use = torch.empty(run_rows * heads_e, dtype=f32, device=device)
        pad_heads_e = heads_e
        pad_out_e = out_use
        pad_lse_e = lse_use

    if grouped_window_rows:
        cmp_input = cmp2 if has_cmp else kv2
        cmp_lengths = cu_cmp_t if has_cmp else cu_kv_t
        inputs = (
            q2,
            kv2,
            cmp_input,
            bt_o_t,
            bt_c_t,
            cu_kv_t,
            cmp_lengths,
            sinks_use,
            out2,
            lse_flat,
        )
        tensor_args, tensor_shapes = _bind_launch_arguments(inputs)
        const_args = (
            grouped_window_rows,
            pa_o_bs,
            pa_o_max,
            pa_c_bs,
            pa_c_max,
            bool(has_sinks),
            want_lse,
        )
        block_num = num_seqs * (heads // 16)
        kernel_fn = sparse_flash_mla_grouped_dense_kernel
    elif single_query_kv:
        cmp_input = cmp2 if has_cmp else kv2
        cmp_lengths = cu_cmp_t if has_cmp else cu_kv_t
        inputs = (
            q2,
            kv2,
            cmp_input,
            bt_o_t,
            bt_c_t,
            cu_kv_t,
            cmp_lengths,
            sinks_use,
            out2,
            lse_flat,
        )
        kernel_fn = sparse_flash_mla_single_query_kernel
        if cmp_sparse_indices is not None:
            inputs += (
                cmp_sparse_indices.reshape(-1).contiguous(),
                cmp_topk_length.reshape(-1).contiguous(),
            )
            kernel_fn = sparse_flash_mla_csa_short_kernel
        tensor_args, tensor_shapes = _bind_launch_arguments(inputs)
        const_args = (single_query_kv, pa_o_bs, pa_c_bs, bool(has_sinks), want_lse)
        block_num = heads // 16
    elif route == "swa":
        t_kv = _tla_tensor(kv2, element_type=tla.UInt8) if rolling_records else _tla_tensor(kv2)
        m_rows = heads // g_split - heads // g_split // 2
        rows8 = (m_rows + 7) // 8 * 8
        bc_stride = m_rows * HEAD_DIM + rows8 * 2
        bc_ws = _scratch(device, block_num * 2 * bc_stride, f32)
        tensor_args = (
            _tla_tensor(q2),
            t_kv,
            _tla_tensor(bt_o_t),
            _tla_tensor(sinks_use),
            _tla_tensor(cu_q_t),
            _tla_tensor(cu_kv_t),
            _tla_tensor(out2),
            _tla_tensor(lse_flat),
            _tla_tensor(tiling),
            _tla_tensor(bc_ws),
        )
        tensor_shapes = [
            tuple(t.shape)
            for t in (
                q2,
                kv2,
                bt_o_t,
                sinks_use,
                cu_q_t,
                cu_kv_t,
                out2,
                lse_flat,
                tiling,
                bc_ws,
            )
        ]
        balance_task_ranges = rolling_records and 0 < _n_task % block_num <= block_num // 4
        const_args = (
            heads,
            HEAD_DIM,
            num_seqs,
            ori_mask_mode,
            int(ori_win_left),
            int(ori_win_right),
            pa_o_bs,
            pa_o_stride,
            pa_o_max,
            pa_o_pages,
            g_split,
            has_sinks,
            1 if want_lse else 0,
            0,
            paged
            and num_seqs == 1
            and (heads == 64)
            and (run_rows >= KV_BLOCK)
            and (ori_mask_mode == 4)
            and (ori_win_left == KV_BLOCK - 1)
            and (ori_win_right == 0)
            and (pa_o_bs >= KV_BLOCK)
            and (pa_o_bs % KV_BLOCK == 0)
            and (cu_kv[-1] >= KV_BLOCK),
            rolling_records,
            balance_task_ranges,
            rolling_records and block_num == 28,
        )
        kernel_fn = sparse_flash_mla_swa_kernel
    elif route == "hca":
        cmp_len_max = max((cu_cmp[i + 1] - cu_cmp[i] for i in range(len(cu_cmp) - 1)), default=0)
        cmp_blk = (
            CMP_BLK_SMALL
            if cmp_len_max <= CMP_BLK_SMALL
            else CMP_BLK_MEDIUM
            if cmp_len_max <= CMP_BLK_MEDIUM
            else CMP_BLK_LARGE
        )
        rolling_hca = (
            paged
            and layout_q == "TND"
            and (num_seqs == 1)
            and (heads == Q_ROWS)
            and (dtype == torch.bfloat16)
            and (run_rows >= KV_BLOCK)
            and (cmp_mask_mode == 0)
            and (cu_q == [0, run_rows])
            and (cu_kv[0] == cu_cmp[0] == 0)
            and (cu_kv[-1] >= run_rows)
            and (0 < cmp_len_max <= 64)
            and (ori_mask_mode == 4)
            and (ori_win_left == KV_BLOCK - 1)
            and (ori_win_right == 0)
            and (pa_o_bs >= KV_BLOCK)
            and (pa_o_bs % KV_BLOCK == 0)
            and (pa_c_bs > 0)
        )
        if rolling_hca:
            inputs = (
                q2,
                kv2,
                cmp2,
                bt_o_t,
                bt_c_t,
                cu_q_t,
                cu_kv_t,
                cu_cmp_t,
                sinks_use,
                out2,
                lse_flat,
            )
            tensor_args, tensor_shapes = _bind_launch_arguments(inputs)
            const_args = (
                pa_o_bs,
                pa_o_stride,
                pa_c_bs,
                pa_c_stride,
                cmp_blk,
                bool(has_sinks),
                want_lse,
                rolling_records,
            )
            kernel_fn = sparse_flash_mla_rolling_hca_kernel
        else:
            q_hca = q_use
            sinks_hca = sinks_use2
            out_e = out_use
            lse_e = lse_use
            tensor_args, tensor_shapes = _bind_launch_arguments(
                (
                    q_hca,
                    kv2,
                    cmp2,
                    bt_o_t,
                    bt_c_t,
                    cu_q_t,
                    cu_kv_t,
                    cu_cmp_t,
                    resid,
                    sinks_hca,
                    out_e,
                    lse_e,
                    tiling,
                )
            )
            const_args = (
                heads_e,
                HEAD_DIM,
                num_seqs,
                cmp_ratio,
                cmp_mask_mode,
                ori_mask_mode,
                int(ori_win_left),
                int(ori_win_right),
                pa_o_bs,
                pa_o_stride,
                pa_o_max,
                pa_o_pages,
                pa_c_bs,
                pa_c_stride,
                pa_c_max,
                pa_c_pages,
                g_split,
                has_sinks,
                1 if want_lse else 0,
                int(cmp_blk),
            )
            kernel_fn = sparse_flash_mla_hca_kernel
    elif route == "csa":
        idx, topk = _flatten_sparse(cmp_sparse_indices, cmp_topk_length, total_rows, cmp_w, q_rows_idx)
        phy_w = _align128(cmp_w) if is_vec == 1 else 1
        fold_runs = (
            not compile_only
            and (not fused_dequant)
            and paged
            and (layout_q == "TND")
            and (num_seqs == 1)
            and (heads == Q_ROWS)
            and (run_rows >= KV_BLOCK)
            and (dtype == torch.bfloat16)
            and (cmp_mask_mode == 0)
            and (ori_mask_mode == 4)
            and (ori_win_left == KV_BLOCK - 1)
            and (ori_win_right == 0)
            and (pa_o_bs >= KV_BLOCK)
            and (pa_o_bs % KV_BLOCK == 0)
            and (pa_c_bs > 0)
            and (pa_c_bs & pa_c_bs - 1 == 0)
            and (pa_c_max <= 256)
            and (cu_q == [0, run_rows])
            and (cu_kv[0] == cu_cmp[0] == 0)
            and (cu_kv[-1] >= max(KV_BLOCK, run_rows - block_num))
            and (0 < cmp_w <= 1024)
            and (cmp_w % KV_BLOCK == 0)
        )
        mark_span = _align64(cu_cmp[-1])
        paired_fold = fold_runs and 128 <= mark_span <= 2048
        overlap_folded_pv = paired_fold
        compact_probabilities = overlap_folded_pv and run_rows > 64 * block_num
        paired_prefix = block_num if paired_fold and cu_kv[-1] < run_rows else 0
        single_probability_bank = paired_fold and run_rows > 64 * block_num
        warm_query_groups = (
            single_probability_bank
            and cmp_w <= HEAD_DIM
            and (cu_kv[-1] - run_rows >= 32)
            and (118 * block_num < run_rows <= 128 * block_num)
        )
        keep_folded_q_suffix = warm_query_groups or (single_probability_bank and run_rows > 120 * block_num)
        prefetch_folded_v = warm_query_groups and run_rows <= 122 * block_num
        # Use the linear pipeline when each core owns exactly 128 query rows.
        aligned_linear_pairs = (
            run_rows == 128 * block_num and cmp_w == 4 * KV_BLOCK and pa_o_bs == KV_BLOCK and dequant_pair is not None
        )
        linear_pairs = (
            keep_folded_q_suffix
            and not paired_prefix
            and (aligned_linear_pairs or 136 * block_num < run_rows <= 256 * block_num)
        )
        contiguous_pairs = (
            single_probability_bank
            and (not paired_prefix)
            and (
                112 * block_num < run_rows <= 120 * block_num
                or (warm_query_groups and (not prefetch_folded_v))
                or (keep_folded_q_suffix and (not warm_query_groups) and (run_rows <= 136 * block_num))
                or linear_pairs
            )
        )
        tail_queries = run_rows % (2 * block_num)
        arithmetic_tail_setup = (
            contiguous_pairs
            and cmp_w <= 512
            and (120 * block_num < run_rows <= 132 * block_num)
            and (0 < tail_queries <= 5)
        )
        leading_tail_queries = arithmetic_tail_setup or (
            contiguous_pairs and warm_query_groups and (cu_kv[-1] - run_rows >= 96) and (0 < tail_queries <= 8)
        )
        split_tail_queries = leading_tail_queries or (
            contiguous_pairs and 132 * block_num < run_rows <= 256 * block_num and (16 <= tail_queries <= block_num)
        )
        trailing_tail_queries = (
            linear_pairs
            and cmp_w <= 512
            and (run_rows > 140 * block_num)
            and (cu_kv[-1] - run_rows < KV_BLOCK)
            and (0 < tail_queries <= 8)
        )
        if split_tail_queries or trailing_tail_queries:
            paired_prefix = tail_queries
            linear_pairs = True
        center_pair_tail = (
            contiguous_pairs and (not linear_pairs) and (tail_queries == 2) and (132 * block_num < run_rows)
        )
        if bounded_batch:
            ws = _dummy(device, f32)
        elif not split_decode:
            stage_slots = KV_SLOTS + int(linear_pairs and run_rows % KV_BLOCK == 0)
            ws = _scratch(device, WS_BLOCKS * stage_slots * KV_STAGE_STRIDE, dtype)
        if fold_runs:
            folded_idx = torch.empty_like(idx)
            folded_topk = (
                torch.empty(run_rows * TOPK_STRIDE, dtype=i32, device=device) if paired_fold else torch.empty_like(topk)
            )
            cmp_phy = torch.empty_like(idx, dtype=f32)
            chunk_rows = (
                (CHUNK_ROWS_PAIRED if cmp_w <= HEAD_DIM else CHUNK_ROWS_WIDE)
                if paired_fold
                else (CHUNK_ROWS_LINEAR if cmp_w <= HEAD_DIM else CHUNK_ROWS_WIDE)
            )
            fold_preparation = _FoldInputs(
                _tla_tensor(idx),
                _tla_tensor(topk),
                _FoldConfig(
                    run_rows,
                    cu_kv[-1],
                    cu_cmp[-1],
                    cmp_w,
                    mark_span,
                    chunk_rows,
                    paired_prefix,
                    overlap_folded_pv,
                    center_pair_tail,
                    trailing_tail_queries,
                    paired_fold,
                ),
            )
            idx, topk = (folded_idx, folded_topk)
        elif split_decode:
            splits = run_rows - block_num
            ws = torch.empty(splits * Q_ROWS * HEAD_DIM, dtype=torch.float32, device=device)
            stats_size = splits * 2 * Q_ROWS + (block_num * 16 if bounded_decode else 0)
            cmp_phy = torch.empty(stats_size, dtype=torch.float32, device=device)
        elif bounded_batch:
            cmp_phy = torch.empty(block_num * 16, dtype=torch.float32, device=device)
        else:
            cmp_phy = torch.zeros(run_rows * phy_w, dtype=torch.int64, device=device)
        ori_etype = None
        if ori_records:
            ori_etype = tla.Int8 if kv2.dtype == torch.int8 else tla.Float8E4M3FN
        cmp_etype = None
        if cmp_records:
            cmp_etype = tla.Int8 if cmp2.dtype == torch.int8 else tla.Float8E4M3FN
        tensor_args = (
            _tla_tensor(q_use),
            _tla_tensor(kv2, element_type=ori_etype),
            _tla_tensor(cmp2, element_type=cmp_etype),
            _tla_tensor(bt_o_t),
            _tla_tensor(bt_c_t),
            _tla_tensor(idx),
            _tla_tensor(topk),
            _tla_tensor(cu_q_t),
            _tla_tensor(cu_kv_t),
            _tla_tensor(cu_cmp_t),
            _tla_tensor(resid),
            _tla_tensor(sinks_use2),
            _tla_tensor(out_use),
            _tla_tensor(lse_use),
            _tla_tensor(tiling),
            _tla_tensor(ws),
            _tla_tensor(cmp_phy),
        )
        tensor_shapes = [
            tuple(t.shape)
            for t in (
                q_use,
                kv2,
                cmp2,
                bt_o_t,
                bt_c_t,
                idx,
                topk,
                cu_q_t,
                cu_kv_t,
                cu_cmp_t,
                resid,
                sinks_use2,
                out_use,
                lse_use,
                tiling,
                ws,
                cmp_phy,
            )
        ]
        q_span = cu_q[1]
        if not all(value == i * q_span for i, value in enumerate(cu_q)):
            q_span = 0
        const_args = (
            heads_e,
            HEAD_DIM,
            num_seqs,
            cmp_w,
            ori_mask_mode,
            int(ori_win_left),
            int(ori_win_right),
            cmp_mask_mode,
            cmp_ratio,
            pa_o_bs,
            pa_o_stride,
            pa_o_max,
            pa_o_pages,
            pa_c_bs,
            pa_c_stride,
            pa_c_max,
            g_split,
            has_sinks,
            1 if want_lse else 0,
            1,
            kv_layout,
            is_vec,
            phy_w,
            int(fused_dequant),
            paged
            and heads % (2 * g_split) == 0
            and (ori_mask_mode == 4)
            and any((cu_q[i + 1] - cu_q[i] > cu_kv[i + 1] - cu_kv[i] for i in range(num_seqs))),
            direct_kv,
            fold_runs,
            pa_c_bs.bit_length() - 1 if fold_runs else 0,
            split_decode,
            paired_fold,
            paired_prefix,
            overlap_folded_pv,
            compact_probabilities,
            single_probability_bank,
            contiguous_pairs,
            single_probability_bank,
            prefetch_folded_v,
            run_rows if linear_pairs else 0,
            cu_kv[-1] if linear_pairs else 0,
            cu_cmp[-1] if linear_pairs else 0,
            split_tail_queries,
            center_pair_tail,
            leading_tail_queries,
            arithmetic_tail_setup,
            trailing_tail_queries,
            q_span,
        )

        kernel_fn = sparse_flash_mla_csa_kernel
        if bounded_decode or bounded_batch:
            uniform_ori = all((value == i * cu_kv[1] for i, value in enumerate(cu_kv)))
            uniform_cmp = all((value == i * cu_cmp[1] for i, value in enumerate(cu_cmp)))
            tensor_args = tensor_args[:10] + tensor_args[11:14] + tensor_args[15:]
            tensor_shapes = tensor_shapes[:10] + tensor_shapes[11:14] + tensor_shapes[15:]
            const_args = (
                num_seqs,
                cmp_w,
                pa_o_bs,
                pa_o_max,
                pa_c_bs,
                pa_c_max,
                has_sinks,
                want_lse,
                q_span,
                uniform_ori,
                uniform_cmp,
                bounded_batch,
            )
            kernel_fn = sparse_flash_mla_csa_bounded_decode_kernel
    elif route == "os":
        idx, topk = _flatten_sparse(ori_sparse_indices, ori_topk_length, total_rows, ori_w, q_rows_idx)
        phy_w = _align128(ori_w) if is_vec == 1 else 1
        ori_phy = torch.zeros(run_rows * phy_w, dtype=torch.int64, device=device)
        tensor_args, tensor_shapes = _bind_launch_arguments(
            (
                q2,
                kv2,
                bt_o_t,
                idx,
                topk,
                cu_q_t,
                cu_kv_t,
                sinks_use,
                out2,
                lse_flat,
                tiling,
                ws,
                ori_phy,
            )
        )
        const_args = (
            heads,
            HEAD_DIM,
            num_seqs,
            ori_w,
            ori_mask_mode,
            int(ori_win_left),
            int(ori_win_right),
            1 if want_lse else 0,
            pa_o_bs,
            pa_o_stride,
            pa_o_max,
            g_split,
            has_sinks,
            1,
            kv_layout,
            is_vec,
            phy_w,
        )
        kernel_fn = sparse_flash_mla_ori_sparse_kernel
    else:
        ori_idx, ori_topk = _flatten_sparse(ori_sparse_indices, ori_topk_length, total_rows, ori_w, q_rows_idx)
        cmp_idx, cmp_topk = _flatten_sparse(cmp_sparse_indices, cmp_topk_length, total_rows, cmp_w, q_rows_idx)
        ori_phy_w = _align128(ori_w) if is_vec == 1 else 1
        cmp_phy_w = _align128(cmp_w) if is_vec == 1 else 1
        ori_phy = torch.zeros(run_rows * ori_phy_w, dtype=torch.int64, device=device)
        cmp_phy = torch.zeros(run_rows * cmp_phy_w, dtype=torch.int64, device=device)
        tensor_args, tensor_shapes = _bind_launch_arguments(
            (
                q2,
                kv2,
                cmp2,
                bt_o_t,
                bt_c_t,
                ori_idx,
                ori_topk,
                cmp_idx,
                cmp_topk,
                cu_q_t,
                cu_kv_t,
                cu_cmp_t,
                resid,
                sinks_use,
                out2,
                lse_flat,
                tiling,
                ws,
                ori_phy,
                cmp_phy,
            )
        )
        const_args = (
            heads,
            HEAD_DIM,
            num_seqs,
            ori_w,
            cmp_w,
            ori_mask_mode,
            int(ori_win_left),
            int(ori_win_right),
            cmp_mask_mode,
            cmp_ratio,
            pa_o_bs,
            pa_o_stride,
            pa_o_max,
            pa_c_bs,
            pa_c_stride,
            pa_c_max,
            g_split,
            has_sinks,
            1 if want_lse else 0,
            1,
            kv_layout,
            is_vec,
            ori_phy_w,
            cmp_phy_w,
        )
        kernel_fn = sparse_flash_mla_ori_cmp_sparse_kernel
    key = (
        id(kernel_fn),
        str(device),
        str(dtype),
        tuple(tensor_shapes),
        # 绑定视图的 dtype / element_type 决定 kernel 的编译类型：记录型 KV 的
        # int8 与 uint8 行宽相同、shape 相同，但分别编译成 Int8 与
        # Float8E4M3FN，所以必须进键，避免错误复用另一符号性的执行器。
        tuple(str(t.dtype) for t in tensor_args),
        tuple((int(v) for v in const_args)),
    )
    record_kernel = kernel_fn in (
        sparse_flash_mla_swa_kernel,
        sparse_flash_mla_hca_kernel,
        sparse_flash_mla_rolling_hca_kernel,
        sparse_flash_mla_csa_kernel,
        sparse_flash_mla_ori_sparse_kernel,
        sparse_flash_mla_ori_cmp_sparse_kernel,
    )
    extra = ()
    if record_kernel:
        preparation = None
        if ori_preparation is not None or cmp_preparation is not None or dequant_pair or fold_preparation:
            pages = _paired_dequant_inputs(dequant_pair) if dequant_pair else None
            preparation = _KvPreparation(ori_preparation, cmp_preparation, pages, fold_preparation)
        extra = (preparation,)
        key += (
            _record_compile_key(ori_preparation),
            _record_compile_key(cmp_preparation),
            dequant_pair[3] if dequant_pair else None,
            None if fold_preparation is None else fold_preparation.config,
        )

    def _build_executor():
        compile_args = tensor_args + (scale_t,) + const_args + extra
        try:
            return tla.compile(kernel_fn, *compile_args, options=NPU_ARCH)
        except Exception as exc:
            if "253952" not in str(exc):
                raise
            return tla.compile(kernel_fn, *compile_args, options=NPU_ARCH + UB_RELEASE_FLAGS)

    if _kernel is None:
        executor = _EXECUTOR_CACHE.get(key)
        if executor is None:
            executor = _build_executor()
            if len(_EXECUTOR_CACHE) >= _EXECUTOR_CACHE_LIMIT:
                _EXECUTOR_CACHE.clear()
            _EXECUTOR_CACHE[key] = executor
    else:
        executor = _kernel.compile(key, _build_executor)
    if compile_only:
        return (output, lse)

    # 直接路径：kernel 直接写 output / lse；暂存路径：kernel 写 out_pack / pad 缓冲，
    # 再由 _post 归并/回填到调用方缓冲。
    direct_out = pad_out_e is None and out_pack is None
    direct_lse = direct_out and want_lse
    out_binding = _tla_tensor(out_use)
    out_idx = next((i for i, t in enumerate(tensor_args) if t is out_binding), None)
    lse_idx = None
    if direct_lse:
        lse_binding = _tla_tensor(lse_use)
        lse_idx = next((i for i, t in enumerate(tensor_args) if t is lse_binding), None)
    cacheable = (not direct_out or out_idx is not None) and (not direct_lse or lse_idx is not None)

    def _make_outputs():
        """取一组本次调用专用的输出 / lse 缓冲（池化轮转；split_decode 走独立分配）。"""
        if split_decode:
            out_buf = torch.empty_like(q)
            lse_buf = torch.empty(lse_shape, dtype=f32, device=device) if want_lse else zero_len
        else:
            out_buf = _pooled_output(q)
            lse_buf = _pooled_lse(device, lse_shape) if want_lse else zero_len
        return out_buf, lse_buf

    def _launch(out_buf=None, lse_buf=None):
        if out_buf is None:
            executor(*tensor_args, scale_t, *extra, block_num=block_num)
            return
        args = list(tensor_args)
        args[out_idx] = _tla_tensor(out_buf.reshape(total_rows * heads, HEAD_DIM))
        if lse_idx is not None:
            args[lse_idx] = _tla_tensor(lse_buf.reshape(-1))
        executor(*args, scale_t, *extra, block_num=block_num)

    def _post(out_buf, lse_buf):
        if pad_out_e is not None:
            out_buf.copy_(pad_out_e.view(run_rows, pad_heads_e, HEAD_DIM)[:, :heads])
            if want_lse:
                lse_buf.copy_(pad_lse_e.view(run_rows, pad_heads_e)[:, :heads].unsqueeze(0))
            return
        if out_pack is None:
            return
        out_buf.zero_()
        out_buf.reshape(total_rows, heads * HEAD_DIM).index_copy_(0, q_rows_idx, out_pack)
        if want_lse:
            lse_buf.zero_()
            lse_buf.reshape(total_rows, heads).index_copy_(0, q_rows_idx, lse_flat.reshape(run_rows, heads))

    if cacheable:
        if len(_LAUNCH_PLAN) >= _PLAN_LIMIT:
            _LAUNCH_PLAN.clear()
        _LAUNCH_PLAN[sig] = (plan_inputs, _make_outputs, _launch, _post, direct_out, direct_lse)
    _launch()
    _post(output, lse)
    return (output, lse)


class MixedQuantSparseFlashMla:
    """Dispatch / compile cache for the mixed-quant sparse MLA kernels."""

    def __init__(self):
        self._compiled = {}

    def compile(self, key, build):
        """Return the compiled executor for ``key``, compiling it on first use."""
        executor = self._compiled.get(key)
        if executor is None:
            executor = build()
            if len(self._compiled) >= _EXECUTOR_CACHE_LIMIT:
                self._compiled.clear()
            self._compiled[key] = executor
        return executor

    def __call__(self, *args, **kwargs):
        return attention_run(*args, _kernel=self, **kwargs)


@lru_cache(maxsize=None)
def _get_kernel():
    return MixedQuantSparseFlashMla()


SUPPORTED_QUANT_MODE = 1
METADATA_FA_SIZE = 1024
_KV_POOL = {}
_KV_POOL_SLOTS = 2
_DERIVED = {}
_OUT_VIEW = {}
_BIND = {}
_BIND_LIMIT = 64
_META_VIEW = {}
_CORE_NUM = {}
_PAGE_CACHE = {}
_PAGES_T = {}
_FUSED_DEQUANT = True
_FUSED_ORI = True
_FUSED_MAX_Q_ROWS = 128
_BATCHED_CSA_MAX_Q_ROWS = 2048
_FUSED_MAX_WIN = 512


def _fused_dequant_ok(
    q,
    ori_kv,
    cmp_kv,
    layout_kv,
    ori_sparse_indices,
    cmp_sparse_indices,
    ori_mask_mode,
    ori_win_left,
    topk_value_mode,
    *,
    batched_decode=False,
):
    if not _FUSED_DEQUANT:
        return False
    if layout_kv != "PA_BBND" or ori_kv is None or cmp_kv is None:
        return False
    if ori_sparse_indices is not None or cmp_sparse_indices is None:
        return False
    if int(topk_value_mode) != 1:
        return False
    if int(ori_mask_mode) != 4 or not 0 <= int(ori_win_left) <= _FUSED_MAX_WIN:
        return False
    for kv in (ori_kv, cmp_kv):
        if int(kv.shape[-1]) != REC_BYTES:
            return False
        if kv.dtype != torch.uint8:
            return False
    n_q = int(q.shape[0]) if q.ndim == 3 else int(q.shape[0]) * int(q.shape[1])
    if not (0 < n_q <= _FUSED_MAX_Q_ROWS or batched_decode):
        return 0
    return 3 if _FUSED_ORI else 1


def _batched_csa_decode(
    q,
    ori_kv,
    cmp_kv,
    cmp_idx,
    layout_q,
    layout_kv,
    ori_mask,
    cmp_mask,
    win_left,
    win_right,
    cu_q,
    q_used,
    cu_ori,
    ori_used,
):
    if (
        layout_q != "TND"
        or layout_kv != "PA_BBND"
        or q.ndim != 3
        or q.shape[1:] != (Q_ROWS, HEAD_DIM)
        or q.dtype != torch.bfloat16
        or not _FUSED_MAX_Q_ROWS < q.shape[0] <= _BATCHED_CSA_MAX_Q_ROWS
        or (ori_mask, cmp_mask, win_left, win_right) != (4, 0, KV_BLOCK - 1, 0)
        or ori_kv is None
        or cmp_kv is None
        or cmp_idx is None
        or cu_q is None
        or ori_used is None
        or cmp_idx.ndim < 1
        or cmp_idx.shape[-1] % KV_BLOCK != 0
        or ori_kv.ndim != 4
        or cmp_kv.ndim != 4
        or not ori_kv.is_contiguous()
        or not cmp_kv.is_contiguous()
    ):
        return False
    batch = cu_q.numel() - 1
    if batch < 1 or q.shape[0] != 4 * batch:
        return False
    _, query_offsets = _build_cu(cu_q, q_used, batch, None, q.device)
    if not all(offset == 4 * i for i, offset in enumerate(query_offsets)):
        return False
    _, kv_offsets = _build_cu(cu_ori, ori_used, batch, None, q.device)
    return all(right - left >= KV_BLOCK + 3 for left, right in zip(kv_offsets, kv_offsets[1:]))


def _pooled_kv(device, rows, dtype):
    key = (str(device), _stream_id(device), rows, str(dtype))
    return _pool_acquire(
        _KV_POOL,
        key,
        _KV_POOL_SLOTS,
        lambda: torch.empty(rows, HEAD_DIM, dtype=dtype, device=device),
    )


def _dequant_blocks(device):
    key = str(device)
    n = _CORE_NUM.get(key)
    if n is None:
        try:
            props = torch.npu.get_device_properties(device)
            n = int(getattr(props, "vector_core_num", 0)) or int(props.cube_core_num)
        except Exception:
            n = 64
        n = max(1, min(int(n), 64))
        _CORE_NUM[key] = n
    return n


def _blocks_for(rows):
    block = 64
    while block > 1 and rows % block:
        block //= 2
    return block


def _rows_for_pages(bs, n_pages, device):
    cores = _dequant_blocks(device)
    cands = [c for c in (16, 32, 64) if bs % c == 0]
    if not cands:
        best = 1
        while best * 2 <= bs and bs % (best * 2) == 0:
            best *= 2
        return best
    for cand in cands:
        if n_pages * (bs // cand) <= 4 * cores:
            return cand
    return cands[-1]


def _bind(tensor, role, element_type=None):
    key = (id(tensor), role)
    hit = _BIND.get(key)
    if hit is not None and hit[0] is tensor:
        return hit[1]
    bound = from_dlpack(tensor, layout_tag=tla.arch.RowMajor, element_type=element_type)
    bound._torch_storage = tensor
    if len(_BIND) >= _BIND_LIMIT:
        _BIND.clear()
    _BIND[key] = (tensor, bound)
    return bound


def _record_views(src_kv):
    key = (id(src_kv), str(src_kv.device), tuple(src_kv.shape))
    hit = _DERIVED.get(key)
    if hit is not None and hit[0] is src_kv:
        return hit[1:]
    rows = src_kv.reshape(-1, REC_BYTES)
    nope = rows.view(torch.int8)
    rope = rows.view(torch.bfloat16)
    element_type = tla.Int8 if src_kv.dtype == torch.int8 else tla.Float8E4M3FN
    t_nope = from_dlpack(nope, layout_tag=tla.arch.RowMajor, element_type=element_type)
    t_rope = from_dlpack(rope, layout_tag=tla.arch.RowMajor)
    t_nope._torch_storage = nope
    t_rope._torch_storage = rope
    if len(_DERIVED) >= _BIND_LIMIT:
        _DERIVED.clear()
    entry = (src_kv, rows, t_nope, t_rope, element_type)
    _DERIVED[key] = entry
    return entry[1:]


def _flat_window_pages(src_kv, seqused, act_q, win_left, win_right, cu=None):
    """Pages of a packed TND buffer that a causal window can touch, in row space."""
    rows = int(src_kv.shape[0])
    key = (
        "flat_window",
        _metadata_cache_key(seqused),
        _metadata_cache_key(cu),
        rows,
        act_q,
        win_left,
        win_right,
    )
    hit = _PAGE_CACHE.get(key)
    if hit is not None and hit[0] is seqused and hit[1] is cu:
        return hit[2]
    if cu is not None:
        starts = [int(v) for v in cu.reshape(-1).tolist()]
        if len(starts) < 2 or starts[0] != 0 or starts[-1] != rows:
            return None
        acts = [b - a for a, b in zip(starts, starts[1:])]
        if any(a < 0 for a in acts):
            return None
        offsets = starts[:-1]
    else:
        acts = [int(v) for v in seqused.reshape(-1).tolist()]
        if sum(acts) != rows:
            return None
        offsets = []
        base = 0
        for a in acts:
            offsets.append(base)
            base += a
    pages = []
    seen = set()
    for a, base in zip(acts, offsets):
        if a > 0:
            lo = a - act_q - win_left - 1
            if lo < 0:
                lo = 0
            hi = a if win_right == -1 else min(a, a + win_right)
            if hi > lo:
                p0 = (base + lo) // KV_BLOCK
                p1 = (base + hi - 1) // KV_BLOCK
                for page in range(p0, p1 + 1):
                    if page not in seen:
                        seen.add(page)
                        pages.append(page)
    if not pages:
        return None
    if len(_PAGE_CACHE) >= 64:
        _PAGE_CACHE.clear()
    _PAGE_CACHE[key] = (seqused, cu, pages)
    return pages


def _used_pages(
    src_kv,
    layout_kv,
    seqused,
    block_table,
    ratio=1,
    residual=None,
    side="ori",
    mask_mode=0,
    win_left=-1,
    win_right=-1,
    act_q=0,
    has_sparse=False,
    flat_pages=False,
    flat_cu=None,
):
    if layout_kv != "PA_BBND":
        if (
            flat_pages
            and layout_kv == "TND"
            and seqused is not None
            and block_table is None
            and side == "ori"
            and not has_sparse
            and int(mask_mode) == 4
            and int(win_left) >= 0
            and int(act_q) > 0
            and src_kv is not None
            and int(src_kv.shape[0]) > 0
            and int(src_kv.shape[0]) % KV_BLOCK == 0
        ):
            return _flat_window_pages(
                src_kv,
                seqused,
                int(act_q),
                int(win_left),
                int(win_right),
                flat_cu,
            )
        return None
    if seqused is None or block_table is None:
        return None
    key = (
        _metadata_cache_key(block_table),
        _metadata_cache_key(seqused),
        _metadata_cache_key(residual),
        tuple(block_table.shape),
        int(ratio),
        side,
        int(mask_mode),
        int(win_left),
        int(win_right),
        int(act_q),
        bool(has_sparse),
    )
    hit = _PAGE_CACHE.get(key)
    if hit is not None and hit[0] is block_table and (hit[1] is seqused) and (hit[2] is residual):
        return hit[3]
    bs = int(src_kv.shape[1])
    acts = [int(v) for v in seqused.reshape(-1).tolist()]
    if residual is not None:
        acts = [a + (int(r) + ratio - 1) // ratio for a, r in zip(acts, residual.reshape(-1).tolist())]
    narrow = side == "ori" and (not has_sparse) and (int(mask_mode) == 4) and (int(win_left) >= 0) and (int(act_q) > 0)
    pages = []
    seen = set()
    bt_w = int(block_table.shape[1])
    for b, a in enumerate(acts):
        lo, hi = (0, a)
        if narrow:
            lo = max(0, a - int(act_q) - int(win_left) - 1)
            if int(win_right) != -1:
                hi = min(a, a + int(win_right))
        if hi <= lo:
            continue
        p0 = lo // bs
        p1 = min((hi - 1) // bs, bt_w - 1)
        if p1 < p0:
            continue
        for phys in block_table[b, p0 : p1 + 1].cpu().tolist():
            if phys >= 0 and phys not in seen:
                seen.add(phys)
                pages.append(int(phys))
    if len(_PAGE_CACHE) >= 64:
        _PAGE_CACHE.clear()
    _PAGE_CACHE[key] = (block_table, seqused, residual, pages)
    return pages


def _pages_tensor(pages, device):
    cap = (len(pages) + 7) // 8 * 8
    plist = list(pages) + [pages[-1]] * (cap - len(pages))
    key = (str(device), _stream_id(device), tuple(plist))
    hit = _PAGES_T.get(key)
    if hit is not None:
        return hit
    tensor = torch.tensor(plist, dtype=torch.int32, device=device)
    if len(_PAGES_T) >= 64:
        _PAGES_T.clear()
    _PAGES_T[key] = tensor
    return tensor


def _prepare_dequant_pair(src_a, pages_a, src_b, pages_b, dtype_q):
    dev = src_a.device
    rows_a, t_nope_a, t_rope_a, et_a = _record_views(src_a)
    rows_b, t_nope_b, t_rope_b, et_b = _record_views(src_b)
    bs_a = int(src_a.shape[1])
    bs_b = int(src_b.shape[1])
    block_a = _rows_for_pages(bs_a, (len(pages_a) + 7) // 8 * 8, dev)
    block_b = _rows_for_pages(bs_b, (len(pages_b) + 7) // 8 * 8, dev)
    if dtype_q == torch.bfloat16 and et_a == et_b == tla.Float8E4M3FN and (bs_b % 32 == 0):
        block_b = 32
    out_a = _pooled_kv(dev, rows_a.shape[0], dtype_q)
    out_b = _pooled_kv(dev, rows_b.shape[0], dtype_q)
    pt_a = _pages_tensor(pages_a, dev)
    pt_b = _pages_tensor(pages_b, dev)
    t_pages_a = _bind(pt_a, "pages")
    t_pages_b = _bind(pt_b, "pages")
    t_scale_a = _bind(_dummy(dev, torch.float32), "cscale")
    t_scale_b = t_scale_a
    t_out_a = _bind(out_a, "out")
    t_out_b = _bind(out_b, "out")
    cfg = DequantPagesPairCfg(block_a, bs_a, block_b, bs_b, len(pages_a), len(pages_b))
    key = (
        "pair",
        str(dev),
        dtype_q,
        str(et_a),
        str(et_b),
        rows_a.shape[0],
        rows_b.shape[0],
        int(pt_a.numel()),
        int(pt_b.numel()),
        block_a,
        bs_a,
        block_b,
        bs_b,
        len(pages_a),
        len(pages_b),
    )
    gms = (
        t_nope_a,
        t_rope_a,
        t_scale_a,
        t_pages_a,
        t_out_a,
        t_nope_b,
        t_rope_b,
        t_scale_b,
        t_pages_b,
        t_out_b,
    )
    blocks = len(pages_a) * (bs_a // block_a) + len(pages_b) * (bs_b // block_b)
    return (
        _out_view(out_a, src_a.shape),
        _out_view(out_b, src_b.shape),
        (gms, cfg, blocks, key),
    )


def _paired_dequant_inputs(plan):
    tensors, config, _, _ = plan
    return _PairedDequantInputs(
        _PageDequantInputs(*tensors[:4]),
        _PageDequantInputs(*tensors[5:9]),
        config,
    )


def _prepare_record_kv(source, dtype, pages):
    row_view, nope_view, _, _ = _record_views(source)
    count = row_view.shape[0]
    device = row_view.device
    if count == 0:
        return torch.zeros(*source.shape[:-1], HEAD_DIM, dtype=dtype, device=device), None
    out = _pooled_kv(device, count, dtype)
    if pages:
        page_size = int(source.shape[1]) if source.ndim == 4 else KV_BLOCK
        tile_rows = _rows_for_pages(page_size, (len(pages) + 7) // 8 * 8, device)
        table = _pages_tensor(pages, device)
        tiles = len(pages) * (page_size // tile_rows)
    else:
        page_size = 0
        tile_rows = _blocks_for(count)
        table = _dummy(device, torch.int32)
        tiles = count // tile_rows
    config = _RecordDequantConfig(tile_rows, page_size, tiles)
    inputs = _RecordDequantInputs(nope_view, _bind(table, "pages"), config)
    return _out_view(out, source.shape), inputs


def _out_view(out, shape):
    key = (id(out), tuple(shape))
    hit = _OUT_VIEW.get(key)
    if hit is not None and hit[0] is out:
        return hit[1]
    view = out.reshape(*shape[:-1], HEAD_DIM)
    if len(_OUT_VIEW) >= _BIND_LIMIT:
        _OUT_VIEW.clear()
    _OUT_VIEW[key] = (out, view)
    return view


_TOPK_FULL = {}


def _topk_length(indices, given, dtype=torch.int32):
    if given is not None:
        return given
    if indices is None:
        return None
    shape = tuple(indices.shape[:-1])
    key = (str(indices.device), _stream_id(indices.device), shape, indices.shape[-1])
    cached = _TOPK_FULL.get(key)
    if cached is None:
        cached = torch.full(shape, indices.shape[-1], dtype=dtype, device=indices.device)
        if len(_TOPK_FULL) >= 32:
            _TOPK_FULL.clear()
        _TOPK_FULL[key] = cached
    return cached


def _single_query_tile_width(
    q,
    ori_kv,
    cmp_kv,
    ori_indices,
    cmp_indices,
    layout_q,
    layout_kv,
    cu_q,
    used_q,
    cu_ori,
    used_ori,
    cu_cmp,
    used_cmp,
    ori_mask,
    cmp_mask,
    win_left,
    win_right,
):
    if (
        layout_q != "TND"
        or layout_kv != "PA_BBND"
        or tuple(q.shape) != (1, 64, HEAD_DIM)
        or (q.dtype != torch.bfloat16)
        or (ori_indices is not None)
        or (cmp_indices is not None)
        or (cmp_mask != 0)
        or (ori_mask not in (3, 4))
        or (ori_mask == 4 and (win_left != KV_BLOCK - 1 or win_right != 0))
    ):
        return 0
    for kv in (ori_kv, cmp_kv):
        if kv is not None and (
            kv.ndim != 4
            or kv.shape[-2:] != (1, REC_BYTES)
            or (not kv.shape[0])
            or (not kv.shape[1])
            or (kv.dtype != torch.uint8)
            or (not kv.is_contiguous())
        ):
            return 0

    def length(cu, used):
        if cu is not None and cu.ndim == 1 and (cu.numel() == 2):
            begin, end = cu.tolist()
            if begin == 0:
                return int(end)
        if cu is None and used is not None and (used.ndim == 1) and (used.numel() == 1):
            return int(used.item())
        return 0

    if ori_kv is None or length(cu_q, used_q) != 1:
        return 0
    n_ori = length(cu_ori, used_ori)
    if n_ori <= 0 or (ori_mask == 3 and n_ori > KV_BLOCK):
        return 0
    if cmp_kv is None:
        return KV_BLOCK
    n_cmp = length(cu_cmp, used_cmp)
    if not 0 < n_cmp <= 64:
        return 0
    return KV_BLOCK + (n_cmp + 15) // 16 * 16


def _grouped_window_rows(
    q,
    kv,
    ori_sparse_indices,
    cmp_kv,
    cmp_sparse_indices,
    cu_q,
    cu_kv,
    cu_cmp,
    layout_q,
    layout_kv,
    ori_mask,
    cmp_mask,
    win_left,
    win_right,
):
    if (
        layout_q != "TND"
        or layout_kv != "PA_BBND"
        or q.ndim != 3
        or (q.shape[1:] != (64, HEAD_DIM))
        or (q.dtype != torch.bfloat16)
        or (ori_sparse_indices is not None)
        or (cmp_sparse_indices is not None)
        or (cmp_mask != 0)
        or (not 1 < q.shape[0] <= 64)
        or (ori_mask != 4)
        or (win_left != KV_BLOCK - 1)
        or (win_right != 0)
        or (cu_q is None)
        or (cu_kv is None)
        or (cu_q.ndim != 1)
        or (cu_kv.ndim != 1)
        or (cu_q.numel() < 2)
        or (cu_kv.numel() != cu_q.numel())
    ):
        return 0
    if (
        kv is None
        or kv.ndim != 4
        or kv.shape[-2:] != (1, REC_BYTES)
        or (not kv.shape[0])
        or (not kv.shape[1])
        or (kv.dtype != torch.uint8)
        or (not kv.is_contiguous())
    ):
        return 0
    if (cu_q.numel() - 1) * 4 > _cube_cores(q.device):
        return 0
    q_offsets = cu_q.tolist()
    if q_offsets[0] != 0 or q_offsets[-1] != q.shape[0]:
        return 0
    rows = q_offsets[1]
    if rows not in (2, 4, 6) or any((right - left != rows for left, right in zip(q_offsets, q_offsets[1:]))):
        return 0
    kv_offsets = cu_kv.tolist()
    if kv_offsets[0] != 0 or any(
        (right - left < KV_BLOCK + rows - 1 for left, right in zip(kv_offsets, kv_offsets[1:]))
    ):
        return 0
    if cmp_kv is not None:
        if (
            cmp_kv.ndim != 4
            or cmp_kv.shape[-2:] != (1, REC_BYTES)
            or (not cmp_kv.shape[0])
            or (not cmp_kv.shape[1])
            or (cmp_kv.dtype != torch.uint8)
            or (not cmp_kv.is_contiguous())
            or (cu_cmp is None)
            or (cu_cmp.ndim != 1)
            or (cu_cmp.numel() != len(q_offsets))
        ):
            return 0
        cmp_offsets = cu_cmp.tolist()
        if cmp_offsets[0] != 0 or not all(
            (0 < right - left <= 64 for left, right in zip(cmp_offsets, cmp_offsets[1:]))
        ):
            return 0
    return rows


def run(
    q,
    quant_mode,
    ori_kv=None,
    cmp_kv=None,
    ori_sparse_indices=None,
    cmp_sparse_indices=None,
    ori_block_table=None,
    cmp_block_table=None,
    cu_seqlens_q=None,
    cu_seqlens_ori_kv=None,
    cu_seqlens_cmp_kv=None,
    seqused_q=None,
    seqused_ori_kv=None,
    seqused_cmp_kv=None,
    cmp_residual_kv=None,
    ori_topk_length=None,
    cmp_topk_length=None,
    sinks=None,
    metadata=None,
    rope_head_dim=None,
    softmax_scale=None,
    cmp_ratio=1,
    ori_mask_mode=0,
    cmp_mask_mode=0,
    ori_win_left=-1,
    ori_win_right=-1,
    layout_q="BSND",
    layout_kv="BSND",
    topk_value_mode=1,
    return_softmax_lse=False,
):
    """Run mixed-quantized MLA on the current NPU stream."""
    if int(quant_mode) != SUPPORTED_QUANT_MODE:
        raise NotImplementedError("mixed_quant_sparse_flash_mla DSL implements quant_mode=1")
    if rope_head_dim is not None and int(rope_head_dim) != ROPE_DIM:
        raise NotImplementedError("only rope_head_dim=64 is implemented")
    if int(topk_value_mode) == 2 and layout_kv == "PA_BBND":
        raise NotImplementedError("topk_value_mode=2 with PA_BBND needs physical->logical remap")
    dtype_q = q.dtype
    if seqused_q is not None:
        act_q_max = max((int(v) for v in seqused_q.reshape(-1).tolist()))
    elif cu_seqlens_q is not None:
        cu = [int(v) for v in cu_seqlens_q.reshape(-1).tolist()]
        act_q_max = max((cu[i + 1] - cu[i] for i in range(len(cu) - 1)), default=0)
    else:
        act_q_max = int(q.shape[1]) if q.ndim == 4 else 0
    dequant_pair = None
    ori_preparation = None
    cmp_preparation = None
    fused = _fused_dequant_ok(
        q,
        ori_kv,
        cmp_kv,
        layout_kv,
        ori_sparse_indices,
        cmp_sparse_indices,
        ori_mask_mode,
        ori_win_left,
        topk_value_mode,
        batched_decode=_batched_csa_decode(
            q,
            ori_kv,
            cmp_kv,
            cmp_sparse_indices,
            layout_q,
            layout_kv,
            ori_mask_mode,
            cmp_mask_mode,
            ori_win_left,
            ori_win_right,
            cu_seqlens_q,
            seqused_q,
            cu_seqlens_ori_kv,
            seqused_ori_kv,
        ),
    )
    sparse_short = (
        cmp_kv is not None
        and cmp_sparse_indices is not None
        and (cmp_topk_length is not None)
        and (cmp_sparse_indices.dtype == cmp_topk_length.dtype == torch.int32)
        and (cmp_sparse_indices.numel() >= 64)
        and (cmp_topk_length.numel() == 1)
        and (int(topk_value_mode) == 1)
    )
    single_query_kv = _single_query_tile_width(
        q,
        ori_kv,
        cmp_kv,
        ori_sparse_indices,
        None if sparse_short else cmp_sparse_indices,
        layout_q,
        layout_kv,
        cu_seqlens_q,
        seqused_q,
        cu_seqlens_ori_kv,
        seqused_ori_kv,
        cu_seqlens_cmp_kv,
        seqused_cmp_kv,
        ori_mask_mode,
        cmp_mask_mode,
        ori_win_left,
        ori_win_right,
    )
    if sparse_short and single_query_kv > KV_BLOCK + 32:
        single_query_kv = 0
    grouped_window_rows = _grouped_window_rows(
        q,
        ori_kv,
        ori_sparse_indices,
        cmp_kv,
        cmp_sparse_indices,
        cu_seqlens_q,
        cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv,
        layout_q,
        layout_kv,
        ori_mask_mode,
        cmp_mask_mode,
        ori_win_left,
        ori_win_right,
    )
    rolling_records = (
        layout_q == "TND"
        and layout_kv == "PA_BBND"
        and (q.ndim == 3)
        and (q.shape[1:] == (Q_ROWS, HEAD_DIM))
        and (q.shape[0] >= KV_BLOCK)
        and (q.dtype in (torch.bfloat16, torch.float16))
        and (ori_kv is not None)
        and (ori_kv.ndim == 4)
        and (ori_kv.shape[-2:] == (1, REC_BYTES))
        and (ori_kv.dtype == torch.uint8)
        and ori_kv.is_contiguous()
        and (ori_block_table is not None)
        and (ori_block_table.ndim == 2)
        and (ori_block_table.shape[0] == 1)
        and (ori_kv.shape[1] >= KV_BLOCK)
        and (ori_kv.shape[1] % KV_BLOCK == 0)
        and (ori_sparse_indices is None)
        and (cmp_sparse_indices is None)
        and ((ori_mask_mode, ori_win_left, ori_win_right) == (4, KV_BLOCK - 1, 0))
    )
    if rolling_records:
        _, q_lengths = _build_cu(cu_seqlens_q, seqused_q, 1, None, q.device)
        _, ori_lengths = _build_cu(cu_seqlens_ori_kv, seqused_ori_kv, 1, None, q.device)
        rolling_records = (
            q_lengths == [0, q.shape[0]]
            and len(ori_lengths) == 2
            and (ori_lengths[0] == 0)
            and (ori_lengths[1] >= KV_BLOCK)
        )
    if rolling_records and cmp_kv is not None:
        rolling_records = (
            q.dtype == torch.bfloat16
            and cmp_kv.ndim == 4
            and cmp_kv.shape[-2:] == (1, REC_BYTES)
            and cmp_kv.dtype == torch.uint8
            and cmp_kv.is_contiguous()
            and cmp_kv.shape[1] > 0
            and cmp_block_table is not None
            and cmp_block_table.ndim == 2
            and cmp_block_table.shape[0] == 1
            and cmp_mask_mode == 0
            and ori_lengths[1] >= q.shape[0]
        )
        if rolling_records:
            _, cmp_lengths = _build_cu(cu_seqlens_cmp_kv, seqused_cmp_kv, 1, None, q.device)
            rolling_records = len(cmp_lengths) == 2 and cmp_lengths[0] == 0 and 0 < cmp_lengths[1] <= 64
    if single_query_kv or grouped_window_rows or rolling_records:
        fused = 2 if cmp_kv is None else 3
    fused_ori = fused & 2 == 2
    fused_cmp = fused & 1 == 1
    ori_kv_pages = (
        _used_pages(
            ori_kv,
            layout_kv,
            seqused_ori_kv,
            ori_block_table,
            side="ori",
            mask_mode=int(ori_mask_mode),
            win_left=int(ori_win_left),
            win_right=int(ori_win_right),
            act_q=act_q_max,
            has_sparse=ori_sparse_indices is not None,
            flat_pages=(ori_sparse_indices is None),
            flat_cu=(cu_seqlens_ori_kv if layout_kv == "TND" else None),
        )
        if ori_kv is not None and (not fused_ori)
        else None
    )
    cmp_kv_pages = (
        _used_pages(
            cmp_kv,
            layout_kv,
            seqused_cmp_kv,
            cmp_block_table,
            int(cmp_ratio),
            cmp_residual_kv,
            side="cmp",
        )
        if cmp_kv is not None and (not fused_cmp)
        else None
    )
    ori_k, cmp_k = ori_kv, cmp_kv
    paired_pages = (
        ori_kv_pages
        and cmp_kv_pages
        and ori_sparse_indices is None
        and cmp_sparse_indices is not None
        and dtype_q == torch.bfloat16
        and ori_kv.dtype == cmp_kv.dtype == torch.uint8
    )
    if paired_pages:
        ori_k, cmp_k, dequant_pair = _prepare_dequant_pair(ori_kv, ori_kv_pages, cmp_kv, cmp_kv_pages, dtype_q)
    else:
        if ori_kv is not None and not fused_ori:
            ori_k, ori_preparation = _prepare_record_kv(ori_kv, dtype_q, ori_kv_pages)
        if cmp_kv is not None and not fused_cmp:
            cmp_k, cmp_preparation = _prepare_record_kv(cmp_kv, dtype_q, cmp_kv_pages)
    meta = metadata
    if meta is None:
        meta = torch.zeros(METADATA_FA_SIZE, dtype=torch.int32, device=q.device)
    else:
        key = id(metadata)
        hit = _META_VIEW.get(key)
        if hit is not None and hit[0] is metadata:
            meta = hit[1]
        else:
            meta = metadata.reshape(-1)[:METADATA_FA_SIZE]
            if not meta.is_contiguous():
                meta = meta.contiguous()
            if len(_META_VIEW) >= 16:
                _META_VIEW.clear()
            _META_VIEW[key] = (metadata, meta)
    scale = 512 ** (-0.5) if softmax_scale is None else float(softmax_scale)
    return _get_kernel()(
        q,
        ori_k,
        cmp_k,
        ori_sparse_indices,
        cmp_sparse_indices,
        ori_block_table,
        cmp_block_table,
        cu_seqlens_q,
        cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv,
        seqused_q,
        seqused_ori_kv,
        seqused_cmp_kv,
        cmp_residual_kv,
        _topk_length(ori_sparse_indices, ori_topk_length),
        _topk_length(cmp_sparse_indices, cmp_topk_length),
        sinks,
        meta,
        scale,
        int(cmp_ratio),
        int(ori_mask_mode),
        int(cmp_mask_mode),
        int(ori_win_left),
        int(ori_win_right),
        layout_q,
        layout_kv,
        bool(return_softmax_lse),
        fused_dequant=fused,
        single_query_kv=single_query_kv,
        grouped_window_rows=grouped_window_rows,
        rolling_records=rolling_records,
        dequant_pair=dequant_pair,
        ori_preparation=ori_preparation,
        cmp_preparation=cmp_preparation,
    )
