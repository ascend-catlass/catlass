# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""log_softmax 前向/反向 (NPU TLA DSL)

  * 列宽无上限: 整行能驻留 UB 时走合批/整行; 否则走流式 (GM 分片两遍扫描)。
    整行阈值: 半精度/bwd-f32 为 21120; fwd-f32 为 31744。
  * 行数无上限: 行按 r ≡ pid (mod 向量核数) 分发, 核数运行时查询。
  * fp16/bf16: 核内升 f32 计算再降回; 支持任意维输入与 autograd。

约束: 列宽非对齐部分由宿主补 -inf/0, 计算后切回原宽。
"""

import argparse
from functools import lru_cache

import catlass.tla as tla
import torch
import torch_npu

# ===================== UB 预算 (字节/元素) =====================
# 决定整行阈值与流式片大小:
#   流式: fwd-f32 8B; fwd-半精度 12B; bwd-f32 12B; bwd-半精度 18B
#   合批/整行: fwd-f32 8B; fwd-半精度 12B (h2f 10B); bwd 均为 12B (输出原地复用)
# 行级状态 (行max / 行Σexp / 行Σg, 各 256B) 仅流式需要, 须跨分片存活;
# 合批/整行的中间量驻 VF 寄存器, 不占 UB。
# ================================================================

LANES = 64  # f32 向量寄存器 lane 数 (256B/4B)

# 整行阈值 = 可用UB / 每元素字节, 向下取到该路径补齐粒度 (半精度 128 / f32 64)。
# 可用UB = 248KiB = 253952B (物理 256KB, 预留 8KB)。
#   21120 = 253952//12  半精度(合批)/bwd-f32 均 12B (恰为 128 倍数)
#   31744 = 253952//8   fwd-f32 仅 8B, 单独阈值   (恰为 128 倍数)
WHOLE_MAX = 21120
F32_FWD_WHOLE = 31744
# ---- 流式片大小 ( ≈233KB UB 需多缓冲, 留余量) ----
FWD_HALF_CHUNK = 155 * 128  # 19840; 12B/元素 → ≈233KB
BWD_HALF_CHUNK = 103 * 128  # 13184; BwdStreamH 仍 18B/元素 → ≈233KB
FWD_F32_GROUPS = 465  # fwd 每片 465 组
FWD_F32_CHUNK = LANES * FWD_F32_GROUPS  # 29760 元素; 双缓冲 2×29760×4B ≈ 233KB
BWD_F32_GROUPS = 310  # bwd 每片 310 组
BWD_F32_CHUNK = LANES * BWD_F32_GROUPS  # 19840 元素; 3 缓冲 ×19840×4B ≈ 233KB

# 流式行 max 状态的初始值: 用 f32 最小有限值而非 -inf。
# 若首片全为 -inf, -inf 初始化会使 exp(m_old - m_new) = exp(NaN) 污染行和;
# 有限下界对全 -inf 片贡献仍为 0, 对正常数据逐位无影响。
NEG_INF_FLOOR = -3.4028234663852886e38


# ========================= 行扫描原语 (@tla.jit) =========================
# 服务合批与流式两条路径: 合批传 (r=组内行, c=chunk), 流式传 (r=0, c=组号)。
@tla.jit
def fmax(x_ub, r, c, acc):
    """acc = max(acc, x[c])：对第 c 个 chunk 求最大值。"""
    return tla.max(
        acc, tla.tile_view(x_ub, tla.make_shape(1, LANES), tla.make_coord(r, c)).load()
    )


@tla.jit
def fsumexp(x_ub, r, c, acc, m_b):
    """acc += exp(x[c] - m_b)：减去行最大值后累加 exp。"""
    return acc + tla.exp(
        tla.tile_view(x_ub, tla.make_shape(1, LANES), tla.make_coord(r, c)).load() - m_b
    )


@tla.jit
def fsub(x_ub, y_ub, r, c, m_b, ls):
    """y[c] = x[c] - m_b - ls：写出 log_softmax 结果。"""
    tla.tile_view(y_ub, tla.make_shape(1, LANES), tla.make_coord(r, c)).store(
        tla.tile_view(x_ub, tla.make_shape(1, LANES), tla.make_coord(r, c)).load()
        - m_b
        - ls
    )


@tla.jit
def bsumg(g_ub, r, c, acc):
    """acc += g[c]：累加上游梯度。"""
    return (
        acc + tla.tile_view(g_ub, tla.make_shape(1, LANES), tla.make_coord(r, c)).load()
    )


@tla.jit
def bsub(y_ub, g_ub, o_ub, r, c, dot_b):
    """o[c] = g[c] - exp(y[c]) * dot_b：写出反向梯度。"""
    tla.tile_view(o_ub, tla.make_shape(1, LANES), tla.make_coord(r, c)).store(
        tla.tile_view(g_ub, tla.make_shape(1, LANES), tla.make_coord(r, c)).load()
        - tla.exp(
            tla.tile_view(y_ub, tla.make_shape(1, LANES), tla.make_coord(r, c)).load()
        )
        * dot_b
    )


# ============ 半精度 (f16/bf16) packed 升/降宽 ============
# widen_row : 半精度 -> f32 偶/奇分块
# narrow_row: f32 -> 半精度输出; depack_row: f32 偶/奇 -> 自然序 f32 (仅 h2f 用)
# 半精度 packed cast 参数: 一次 128-lane 拆成 偶数半(ZERO)/奇数半(ONE) 两个 64-lane
CParams = tla.params.CastParams  # cast 三旋钮: reg_slot / sat_mode / round_mode
SLOT = tla.params.RegSlot  # 结果落在 packed 寄存器的偶/奇半: ZERO=even, ONE=odd
NOSAT = tla.params.SatMode.NOSAT  # 不饱和: 溢出按 IEEE(inf/NaN), 保留 NaN
RMODE = tla.params.RoundMode  # 舍入模式
# 升宽 f16/bf16 -> f32 (无损, CAST_NONE): W0 放偶位, W1 放奇位
W0 = CParams(reg_slot=SLOT.ZERO)  # 升宽用默认: SatMode.UNKNOWN + CAST_NONE
W1 = CParams(reg_slot=SLOT.ONE)
# 降宽 f32 -> f16/bf16 (有损, CAST_RINT 就近取偶): N0 偶位, N1 奇位
N0 = CParams(reg_slot=SLOT.ZERO, sat_mode=NOSAT, round_mode=RMODE.CAST_RINT)
N1 = CParams(reg_slot=SLOT.ONE, sat_mode=NOSAT, round_mode=RMODE.CAST_RINT)


@tla.jit
def widen_row(src_ub, dst_ub, j, npk):
    """行 j: npk 个 packed 片 (每个 128 个半精度) 升宽
    → 偶/奇位 f32 (j, 2k)/(j, 2k+1)。"""
    for k in tla.range_constexpr(0, npk, 1):
        v = tla.tile_view(src_ub, tla.make_shape(1, 128), tla.make_coord(j, k)).load()
        tla.tile_view(dst_ub, tla.make_shape(1, 64), tla.make_coord(j, 2 * k)).store(
            v.to(tla.Float32, W0)
        )
        tla.tile_view(
            dst_ub, tla.make_shape(1, 64), tla.make_coord(j, 2 * k + 1)
        ).store(v.to(tla.Float32, W1))


@tla.jit
def narrow_row(src_ub, dst_ub, j, npk, dt):
    """行 j: f32 (j, 2k)/(j, 2k+1) → 合并降宽半精度 (j, k)。"""
    for k in tla.range_constexpr(0, npk, 1):
        lo = tla.tile_view(
            src_ub, tla.make_shape(1, 64), tla.make_coord(j, 2 * k)
        ).load()
        hi = tla.tile_view(
            src_ub, tla.make_shape(1, 64), tla.make_coord(j, 2 * k + 1)
        ).load()
        tla.tile_view(dst_ub, tla.make_shape(1, 128), tla.make_coord(j, k)).store(
            lo.to(dt, N0) + hi.to(dt, N1)
        )


@tla.jit
def depack_row(src_ub, dst_ub, j, npk):
    """行 j: f32 even/odd 分块 (j, 2k)/(j, 2k+1) → 自然序 f32 (同宽, 无损)。

    half_to_float 用: 保留 f32 全精度直出, 替代 narrow_row 的半精度归一。
    """
    for k in tla.range_constexpr(0, npk, 1):
        even = tla.tile_view(
            src_ub, tla.make_shape(1, 64), tla.make_coord(j, 2 * k)
        ).load()
        odd = tla.tile_view(
            src_ub, tla.make_shape(1, 64), tla.make_coord(j, 2 * k + 1)
        ).load()
        lo, hi = tla.interleave(even, odd)
        tla.tile_view(dst_ub, tla.make_shape(1, 64), tla.make_coord(j, 2 * k)).store(lo)
        tla.tile_view(
            dst_ub, tla.make_shape(1, 64), tla.make_coord(j, 2 * k + 1)
        ).store(hi)


@tla.jit
def fwd_scan_ub(x_ub, y_ub, j, nc):
    """第 j 行三遍扫描: max → Σexp → 写出。

    Args:
        x_ub, y_ub: (g, n_cols) 输入/输出 tile。
        j: 组内行号。
        nc: chunk 数 (n_cols // LANES); 列宽 ≤3072 传 int (循环摊平),
            更宽传 Numeric (摊平会超出向量寄存器栈)。
    """
    unroll = tla.const_expr(isinstance(nc, int))
    mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
    # ---- 第一遍: 行最大值 ----
    m_vec = tla.full(-float("inf"), dtype=tla.Float32)
    if tla.const_expr(unroll):
        for c1 in tla.range_constexpr(0, nc, 1):
            m_vec = fmax(x_ub, j, c1, m_vec)
    else:
        for c1 in tla.range(0, nc, 1):
            m_vec = fmax(x_ub, j, c1, m_vec)
    # reduce 64 lanes to a scalar: row max
    m_b = tla.full(m_vec.reduce(tla.ReductionOp.MAX, mask=mask), dtype=tla.Float32)
    # ---- 第二遍: Σexp(x−max), 减 max 防溢出 ----
    s_vec = tla.full(0.0, dtype=tla.Float32)
    if tla.const_expr(unroll):
        for c2 in tla.range_constexpr(0, nc, 1):
            s_vec = fsumexp(x_ub, j, c2, s_vec, m_b)
    else:
        for c2 in tla.range(0, nc, 1):
            s_vec = fsumexp(x_ub, j, c2, s_vec, m_b)
    ls = tla.log(
        tla.full(s_vec.reduce(tla.ReductionOp.ADD, mask=mask), dtype=tla.Float32)
    )
    # ---- 第三遍: 逐位写出 y = x − m − ln(Σexp) ----
    if tla.const_expr(unroll):
        for c3 in tla.range_constexpr(0, nc, 1):
            fsub(x_ub, y_ub, j, c3, m_b, ls)
    else:
        for c3 in tla.range(0, nc, 1):
            fsub(x_ub, y_ub, j, c3, m_b, ls)


@tla.jit
def bwd_scan_ub(y_ub, g_ub, o_ub, j, nc):
    """第 j 行两遍扫描: Σg → 写出 grad = g − exp(y)·Σg。nc 规则同 fwd。"""
    unroll = tla.const_expr(isinstance(nc, int))
    mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
    # ---- 第一遍: 上游梯度行求和 Σg ----
    d_vec = tla.full(0.0, dtype=tla.Float32)
    if tla.const_expr(unroll):
        for c1 in tla.range_constexpr(0, nc, 1):
            d_vec = bsumg(g_ub, j, c1, d_vec)
    else:
        for c1 in tla.range(0, nc, 1):
            d_vec = bsumg(g_ub, j, c1, d_vec)
    dot_b = tla.full(
        d_vec.reduce(tla.ReductionOp.ADD, mask=mask), dtype=tla.Float32
    )  # 行 Σg 标量
    # ---- 第二遍: 逐位写出 dx = g − exp(y)·Σg ----
    if tla.const_expr(unroll):
        for c2 in tla.range_constexpr(0, nc, 1):
            bsub(y_ub, g_ub, o_ub, j, c2, dot_b)
    else:
        for c2 in tla.range(0, nc, 1):
            bsub(y_ub, g_ub, o_ub, j, c2, dot_b)


class FwdBatch:
    """合批 kernel: 满组 g 行一批 (g=1 即整行), 余数行逐行收尾。
    g>1 用 int 摊平循环, g=1 用 Numeric 循环。
    半精度 dt 走核内转换 (packed 升宽 → f32 扫描 → packed 降宽)。"""

    def __init__(self, n_cols: int, g: int, dt, out_f32: bool = False):
        self.n_cols = n_cols
        self.g = g
        self.gn = g * n_cols  # 预乘, 避免属性算术进 tile 坐标
        self.n_chunks = n_cols // LANES
        self.dt = dt
        self.half = dt is not tla.Float32
        self.out_f32 = out_f32 and self.half  # h2f: 半精度入, f32 直出
        self.n_packed = n_cols // 128

    @tla.kernel
    def kernel(self, x_mem, y_mem):
        n_cols = self.n_cols
        g = self.g
        gn = self.gn
        n_chunks = self.n_chunks
        half = self.half
        dt = self.dt
        out_f32 = self.out_f32
        n_packed = self.n_packed
        n_rows = x_mem.origin_shape[0]
        n_full = n_rows // g
        rem = n_rows % g
        r_base = n_full * g
        pid = tla.arch.block_idx()
        nb = tla.arch.block_num()
        g_dyn = tla.as_numeric(g)
        nc_dyn = tla.as_numeric(n_chunks)
        rem_dyn = tla.as_numeric(rem)
        in_ptr = tla.allocate(gn, dt, tla.AddressSpace.ub, 256)
        if tla.const_expr(not (half and out_f32)):
            out_ptr = tla.allocate(gn, dt, tla.AddressSpace.ub, 256)
        if tla.const_expr(half):
            x32_ptr = tla.allocate(gn, tla.Float32, tla.AddressSpace.ub, 256)
            y32_ptr = tla.allocate(gn, tla.Float32, tla.AddressSpace.ub, 256)
        if tla.const_expr(g > 1):
            ncl = n_chunks  # int → 循环摊平
        else:
            ncl = nc_dyn  # Numeric → 循环保留

        with tla.vector():
            tla.arch.set_ctrl(
                tla.params.CTRLValue(
                    saturation_strategy=tla.params.OverrideStrategy.USE_API
                )
            )

        # ---- 满组: g 行一批 (g=1 即整行) ----
        for grp in tla.range(pid, n_full, nb):
            # 坐标单位 = tile 自身高: (grp, 0) 定位第 grp 组; g=1 时 grp 即行号
            x_gm = tla.tile_view(
                x_mem, tla.make_shape(g, n_cols), tla.make_coord(grp, 0)
            )
            y_gm = tla.tile_view(
                y_mem, tla.make_shape(g, n_cols), tla.make_coord(grp, 0)
            )
            xh_ub = tla.make_tensor_like(in_ptr, x_gm, tla.arch.RowMajor)
            if tla.const_expr(half):
                x_ub = tla.make_tensor_like(x32_ptr, x_gm, tla.arch.RowMajor)
                y_ub = tla.make_tensor_like(y32_ptr, y_gm, tla.arch.RowMajor)
                if tla.const_expr(out_f32):  # 复用已用完的 x32 作自然序 f32 输出
                    yh_ub = tla.make_tensor_like(x32_ptr, y_gm, tla.arch.RowMajor)
                else:
                    yh_ub = tla.make_tensor_like(out_ptr, y_gm, tla.arch.RowMajor)
            else:
                x_ub = xh_ub
                yh_ub = tla.make_tensor_like(out_ptr, y_gm, tla.arch.RowMajor)
                y_ub = yh_ub
            with tla.vector():
                tla.copy(xh_ub, x_gm)
                tla.pipe_barrier(tla.pipes.ALL)
                if tla.const_expr(
                    half
                ):  # packed 升宽: 每行 n_packed 个 128 片 → lo/hi f32
                    with tla.vec.func(mode="simd"):
                        for j in tla.range(0, g_dyn, 1):
                            widen_row(xh_ub, x_ub, j, n_packed)
                    tla.pipe_barrier(tla.pipes.ALL)
                with tla.vec.func(mode="simd"):
                    for j in tla.range(0, g_dyn, 1):
                        fwd_scan_ub(x_ub, y_ub, j, ncl)
                tla.pipe_barrier(tla.pipes.ALL)
                if tla.const_expr(half):
                    if tla.const_expr(out_f32):  # 反置换直出 f32 (全精度)
                        with tla.vec.func(mode="simd"):
                            for j in tla.range(0, g_dyn, 1):
                                depack_row(y_ub, yh_ub, j, n_packed)
                    else:  # 降宽合并回半精度
                        with tla.vec.func(mode="simd"):
                            for j in tla.range(0, g_dyn, 1):
                                narrow_row(y_ub, yh_ub, j, n_packed, dt)
                    tla.pipe_barrier(tla.pipes.ALL)
                tla.copy(y_gm, yh_ub)
                tla.pipe_barrier(tla.pipes.ALL)

        # ---- 余数行: 每行 (1, n_cols), 分散到各核 (g=1 时 rem=0 跳过) ----
        for qr in tla.range(pid, rem_dyn, nb):
            x_gm_r = tla.tile_view(
                x_mem, tla.make_shape(1, n_cols), tla.make_coord(r_base + qr, 0)
            )
            y_gm_r = tla.tile_view(
                y_mem, tla.make_shape(1, n_cols), tla.make_coord(r_base + qr, 0)
            )
            xh_ub_r = tla.make_tensor_like(in_ptr, x_gm_r, tla.arch.RowMajor)
            if tla.const_expr(half):
                x_ub_r = tla.make_tensor_like(x32_ptr, x_gm_r, tla.arch.RowMajor)
                y_ub_r = tla.make_tensor_like(y32_ptr, y_gm_r, tla.arch.RowMajor)
                if tla.const_expr(out_f32):
                    yh_ub_r = tla.make_tensor_like(x32_ptr, y_gm_r, tla.arch.RowMajor)
                else:
                    yh_ub_r = tla.make_tensor_like(out_ptr, y_gm_r, tla.arch.RowMajor)
            else:
                x_ub_r = xh_ub_r
                yh_ub_r = tla.make_tensor_like(out_ptr, y_gm_r, tla.arch.RowMajor)
                y_ub_r = yh_ub_r
            with tla.vector():
                tla.copy(xh_ub_r, x_gm_r)
                tla.pipe_barrier(tla.pipes.ALL)
                if tla.const_expr(half):
                    with tla.vec.func(mode="simd"):
                        widen_row(xh_ub_r, x_ub_r, 0, n_packed)
                    tla.pipe_barrier(tla.pipes.ALL)
                with tla.vec.func(mode="simd"):
                    fwd_scan_ub(x_ub_r, y_ub_r, 0, nc_dyn)
                tla.pipe_barrier(tla.pipes.ALL)
                if tla.const_expr(half):
                    if tla.const_expr(out_f32):
                        with tla.vec.func(mode="simd"):
                            depack_row(y_ub_r, yh_ub_r, 0, n_packed)
                    else:
                        with tla.vec.func(mode="simd"):
                            narrow_row(y_ub_r, yh_ub_r, 0, n_packed, dt)
                    tla.pipe_barrier(tla.pipes.ALL)
                tla.copy(y_gm_r, yh_ub_r)
                tla.pipe_barrier(tla.pipes.ALL)


class BwdBatch:
    """合批 kernel (反向); 半精度输出原地复用 → 12B/元素 (o=g32, oh=y半)。"""

    def __init__(self, n_cols: int, g: int, dt):
        self.n_cols = n_cols
        self.g = g
        self.gn = g * n_cols
        self.n_chunks = n_cols // LANES
        self.dt = dt
        self.half = dt is not tla.Float32
        self.n_packed = n_cols // 128

    @tla.kernel
    def kernel(self, y_mem, g_mem, out_mem):
        n_cols = self.n_cols
        g = self.g
        gn = self.gn
        n_chunks = self.n_chunks
        n_rows = y_mem.origin_shape[0]
        n_full = n_rows // g
        rem = n_rows % g
        r_base = n_full * g
        pid = tla.arch.block_idx()
        nb = tla.arch.block_num()
        g_dyn = tla.as_numeric(g)
        nc_dyn = tla.as_numeric(n_chunks)
        rem_dyn = tla.as_numeric(rem)
        half = self.half
        dt = self.dt
        n_packed = self.n_packed
        yc_ptr = tla.allocate(gn, dt, tla.AddressSpace.ub, 256)
        gc_ptr = tla.allocate(gn, dt, tla.AddressSpace.ub, 256)
        if tla.const_expr(half):
            y32_ptr = tla.allocate(gn, tla.Float32, tla.AddressSpace.ub, 256)
            g32_ptr = tla.allocate(gn, tla.Float32, tla.AddressSpace.ub, 256)
        if tla.const_expr(g > 1):
            ncl = n_chunks  # int → 循环摊平
        else:
            ncl = nc_dyn  # Numeric → 循环保留

        with tla.vector():
            tla.arch.set_ctrl(
                tla.params.CTRLValue(
                    saturation_strategy=tla.params.OverrideStrategy.USE_API
                )
            )

        # ---- 满组: g 行一批 (g=1 即整行) ----
        for grp in tla.range(pid, n_full, nb):
            y_gm = tla.tile_view(
                y_mem, tla.make_shape(g, n_cols), tla.make_coord(grp, 0)
            )
            g_gm = tla.tile_view(
                g_mem, tla.make_shape(g, n_cols), tla.make_coord(grp, 0)
            )
            o_gm = tla.tile_view(
                out_mem, tla.make_shape(g, n_cols), tla.make_coord(grp, 0)
            )
            yh_ub = tla.make_tensor_like(yc_ptr, y_gm, tla.arch.RowMajor)
            gh_ub = tla.make_tensor_like(gc_ptr, g_gm, tla.arch.RowMajor)
            if tla.const_expr(half):
                y_ub = tla.make_tensor_like(y32_ptr, y_gm, tla.arch.RowMajor)
                g_ub = tla.make_tensor_like(g32_ptr, g_gm, tla.arch.RowMajor)
                o_ub = g_ub  # 原地: grad 覆写 g32
                oh_ub = yh_ub  # 复用 y 半精度输入缓冲作输出
            else:
                y_ub, g_ub = yh_ub, gh_ub
                o_ub = gh_ub  # 原地
                oh_ub = gh_ub
            with tla.vector():
                tla.copy(yh_ub, y_gm)
                tla.copy(gh_ub, g_gm)
                tla.pipe_barrier(tla.pipes.ALL)
                if tla.const_expr(half):  # 双输入升宽
                    with tla.vec.func(mode="simd"):
                        for j in tla.range(0, g_dyn, 1):
                            widen_row(yh_ub, y_ub, j, n_packed)
                            widen_row(gh_ub, g_ub, j, n_packed)
                    tla.pipe_barrier(tla.pipes.ALL)
                with tla.vec.func(mode="simd"):
                    for j in tla.range(0, g_dyn, 1):
                        bwd_scan_ub(y_ub, g_ub, o_ub, j, ncl)
                tla.pipe_barrier(tla.pipes.ALL)
                if tla.const_expr(half):  # 输出降宽
                    with tla.vec.func(mode="simd"):
                        for j in tla.range(0, g_dyn, 1):
                            narrow_row(o_ub, oh_ub, j, n_packed, dt)
                    tla.pipe_barrier(tla.pipes.ALL)
                tla.copy(o_gm, oh_ub)
                tla.pipe_barrier(tla.pipes.ALL)

        # ---- 余数行 (g=1 时 rem=0 跳过) ----
        for wr in tla.range(pid, rem_dyn, nb):
            y_gm_r = tla.tile_view(
                y_mem, tla.make_shape(1, n_cols), tla.make_coord(r_base + wr, 0)
            )
            g_gm_r = tla.tile_view(
                g_mem, tla.make_shape(1, n_cols), tla.make_coord(r_base + wr, 0)
            )
            o_gm_r = tla.tile_view(
                out_mem, tla.make_shape(1, n_cols), tla.make_coord(r_base + wr, 0)
            )
            yh_ub_r = tla.make_tensor_like(yc_ptr, y_gm_r, tla.arch.RowMajor)
            gh_ub_r = tla.make_tensor_like(gc_ptr, g_gm_r, tla.arch.RowMajor)
            if tla.const_expr(half):
                y_ub_r = tla.make_tensor_like(y32_ptr, y_gm_r, tla.arch.RowMajor)
                g_ub_r = tla.make_tensor_like(g32_ptr, g_gm_r, tla.arch.RowMajor)
                o_ub_r = g_ub_r  # 原地
                oh_ub_r = yh_ub_r  # 复用
            else:
                y_ub_r, g_ub_r = yh_ub_r, gh_ub_r
                o_ub_r = gh_ub_r
                oh_ub_r = gh_ub_r
            with tla.vector():
                tla.copy(yh_ub_r, y_gm_r)
                tla.copy(gh_ub_r, g_gm_r)
                tla.pipe_barrier(tla.pipes.ALL)
                if tla.const_expr(half):
                    with tla.vec.func(mode="simd"):
                        widen_row(yh_ub_r, y_ub_r, 0, n_packed)
                        widen_row(gh_ub_r, g_ub_r, 0, n_packed)
                    tla.pipe_barrier(tla.pipes.ALL)
                with tla.vec.func(mode="simd"):
                    bwd_scan_ub(y_ub_r, g_ub_r, o_ub_r, 0, nc_dyn)
                tla.pipe_barrier(tla.pipes.ALL)
                if tla.const_expr(half):
                    with tla.vec.func(mode="simd"):
                        narrow_row(o_ub_r, oh_ub_r, 0, n_packed, dt)
                    tla.pipe_barrier(tla.pipes.ALL)
                tla.copy(o_gm_r, oh_ub_r)
                tla.pipe_barrier(tla.pipes.ALL)


# ==================== 流式路径 (n_cols > 21120) ====================
# 行宽超 UB, 切片两遍扫 (GM 每行读 2 遍):
#   pass A: cmt/cst 逐片累加 (行max, 行Σexp), 更新式见 lse_acc
#   pass B: y = x − cmt − log(cst) 逐片重读写出
# 尾片与满片只差组数, 共用一个 range_constexpr 循环;
# 每片的偏移/长度/组数由 const_expr 在编译期选定。


@tla.jit
def lse_acc(buf, nc, cmt, cst):
    """片内 max/Σexp 并入行级状态 cmt(行max)/cst(行Σexp, 64-lane 广播 tile)。"""
    mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
    amv = tla.full(-float("inf"), dtype=tla.Float32)
    for j1 in tla.range(0, nc, 1):
        amv = fmax(buf, 0, j1, amv)
    m_old = cmt.load()
    # m_new = max(m_old, 片max); cst 按 e^(m_old−m_new) 重缩放后累加本片
    m_new = tla.max(
        m_old, tla.full(amv.reduce(tla.ReductionOp.MAX, mask=mask), dtype=tla.Float32)
    )
    asv = tla.full(0.0, dtype=tla.Float32)
    for j2 in tla.range(0, nc, 1):
        asv = fsumexp(buf, 0, j2, asv, m_new)
    new_s = cst.load() * tla.exp(m_old - m_new) + tla.full(
        asv.reduce(tla.ReductionOp.ADD, mask=mask), dtype=tla.Float32
    )
    cst.store(new_s)
    cmt.store(m_new)


@tla.jit
def sub_write(buf, obuf, nc, cmt, cst):
    """流式 fwd pass-B 单片: y = x − m − lse 逐组写出。"""
    m = cmt.load()
    lse = cst.load()
    for j in tla.range(0, nc, 1):
        fsub(buf, obuf, 0, j, m, lse)


@tla.jit
def dot_acc(gbuf, nc, cdt):
    """流式 bwd pass-A 单片: Σg 累加到行级状态 cdt。"""
    mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
    b1v = tla.full(0.0, dtype=tla.Float32)
    for j in tla.range(0, nc, 1):
        b1v = bsumg(gbuf, 0, j, b1v)
    cdt.store(
        cdt.load()
        + tla.full(b1v.reduce(tla.ReductionOp.ADD, mask=mask), dtype=tla.Float32)
    )


@tla.jit
def bwd_write(ybuf, gbuf, obuf, nc, cdt):
    """流式 bwd pass-B 单片: grad = g − exp(y)·Σg 逐组写出。"""
    d = cdt.load()
    for j in tla.range(0, nc, 1):
        bsub(ybuf, gbuf, obuf, 0, j, d)


@tla.jit
def row_tile(ptr, x_mem, r, w):
    """以 (1, w) GM 视图为形状模板, 用 UB 指针 ptr 构造行 tile。"""
    gm_view = tla.tile_view(x_mem, tla.make_shape(1, w), tla.make_coord(r, 0))
    return tla.make_tensor_like(ptr, gm_view, tla.arch.RowMajor)


class StreamBase:
    """流式分片几何: n_cols 按 inner 组/片切成满片 + 尾片。"""

    def __init__(self, n_cols: int, inner: int):
        self.full_chunks = (n_cols // LANES) // inner
        self.tail_groups = (n_cols // LANES) % inner
        self.tail_elems = self.tail_groups * LANES
        self.has_tail = 1 if self.tail_groups > 0 else 0


class FwdStream(StreamBase):
    """online logsumexp, 算法见段头。
    pass A 双缓冲软件流水 — copy(片 k+1) 先于 compute(片 k) 发射到 MTE2,
    VECTOR 计算片 k 时 MTE2 在取片 k+1, 两管线硬件级重叠, 无需 flag。
    两个整片缓冲加行级状态在 233KB UB 预算内。"""

    def __init__(self, n_cols: int):
        super().__init__(n_cols, FWD_F32_GROUPS)

    @tla.kernel
    def kernel(self, x_mem, y_mem):
        full_chunks = self.full_chunks
        tail_elems = self.tail_elems
        has_tail = self.has_tail
        n_rows = x_mem.origin_shape[0]
        pid = tla.arch.block_idx()
        nb = tla.arch.block_num()
        nf_dyn = tla.as_numeric(FWD_F32_GROUPS)
        nt_dyn = tla.as_numeric(self.tail_groups)
        c0_ptr = tla.allocate(FWD_F32_CHUNK, tla.Float32, tla.AddressSpace.ub, 256)
        c1_ptr = tla.allocate(FWD_F32_CHUNK, tla.Float32, tla.AddressSpace.ub, 256)
        cm_ptr = tla.allocate(LANES, tla.Float32, tla.AddressSpace.ub, 256)
        cs_ptr = tla.allocate(LANES, tla.Float32, tla.AddressSpace.ub, 256)
        total = full_chunks + has_tail  # 总片数 (整片 + 可能尾片)
        for r in tla.range(pid, n_rows, nb):
            c0 = row_tile(c0_ptr, x_mem, r, FWD_F32_CHUNK)
            c1 = row_tile(c1_ptr, x_mem, r, FWD_F32_CHUNK)
            cmt = tla.tile_view(
                row_tile(cm_ptr, x_mem, r, LANES),
                tla.make_shape(1, LANES),
                tla.make_coord(0, 0),
            )
            cst = tla.tile_view(
                row_tile(cs_ptr, x_mem, r, LANES),
                tla.make_shape(1, LANES),
                tla.make_coord(0, 0),
            )
            with tla.vector():
                # ---- pass A: online logsumexp (双缓冲软件流水) ----
                with tla.vec.func(mode="simd"):
                    cmt.store(tla.full(NEG_INF_FLOOR, dtype=tla.Float32))
                    cst.store(tla.full(0.0, dtype=tla.Float32))
                tla.pipe_barrier(tla.pipes.ALL)
                # 预填片 0
                tla.copy(
                    tla.tile_view(
                        c0, tla.make_shape(1, FWD_F32_CHUNK), tla.make_coord(0, 0)
                    ),
                    tla.tile_view(
                        x_mem, tla.make_shape(1, FWD_F32_CHUNK), tla.make_coord(r, 0)
                    ),
                )
                tla.pipe_barrier(tla.pipes.ALL)  # 等 DMA 0 完成
                # 流水: copy(k+1) 先发 → compute(k) → barrier
                for k1 in tla.range_constexpr(0, total, 1):
                    buf = k1 % 2
                    ob = 1 - buf
                    kf = k1 if tla.const_expr(k1 < full_chunks) else full_chunks
                    el = (
                        FWD_F32_CHUNK
                        if tla.const_expr(k1 < full_chunks)
                        else tail_elems
                    )
                    ng = nf_dyn if tla.const_expr(k1 < full_chunks) else nt_dyn
                    # ① 先发 DMA 取片 k1+1 (进 MTE2 队列, 非阻塞, 写另一 buffer)
                    #    尾片按 tail_elems 截短 (与 pass-B / BwdStream 同口径),
                    #    避免末行读到张量分配范围之外。
                    if tla.const_expr(k1 + 1 < total):
                        kf_n = (
                            (k1 + 1)
                            if tla.const_expr(k1 + 1 < full_chunks)
                            else full_chunks
                        )
                        el_n = (
                            FWD_F32_CHUNK
                            if tla.const_expr(k1 + 1 < full_chunks)
                            else tail_elems
                        )
                        if tla.const_expr(ob == 0):
                            tla.copy(
                                tla.tile_view(
                                    c0,
                                    tla.make_shape(1, el_n),
                                    tla.make_coord(0, 0),
                                ),
                                tla.tile_view(
                                    x_mem,
                                    tla.make_shape(1, FWD_F32_CHUNK),
                                    tla.make_coord(r, kf_n),
                                ),
                            )
                        else:
                            tla.copy(
                                tla.tile_view(
                                    c1,
                                    tla.make_shape(1, el_n),
                                    tla.make_coord(0, 0),
                                ),
                                tla.tile_view(
                                    x_mem,
                                    tla.make_shape(1, FWD_F32_CHUNK),
                                    tla.make_coord(r, kf_n),
                                ),
                            )
                    # ② 计算 片 k1 (数据在上一轮 barrier 已就绪)
                    if tla.const_expr(buf == 0):
                        with tla.vec.func(mode="simd"):
                            lse_acc(c0, ng, cmt, cst)
                    else:
                        with tla.vec.func(mode="simd"):
                            lse_acc(c1, ng, cmt, cst)
                    # ③ barrier: 等 compute(k1) + DMA(k1+1) 都完成
                    tla.pipe_barrier(tla.pipes.ALL)
                with tla.vec.func(mode="simd"):
                    cst.store(tla.log(cst.load()))
                tla.pipe_barrier(tla.pipes.ALL)
                # ---- pass B: 写出 (串行, c0 读 + c1 写) ----
                for k2 in tla.range_constexpr(0, total, 1):
                    kf2 = k2 if tla.const_expr(k2 < full_chunks) else full_chunks
                    el2 = (
                        FWD_F32_CHUNK
                        if tla.const_expr(k2 < full_chunks)
                        else tail_elems
                    )
                    ng2 = nf_dyn if tla.const_expr(k2 < full_chunks) else nt_dyn
                    tla.copy(
                        tla.tile_view(c0, tla.make_shape(1, el2), tla.make_coord(0, 0)),
                        tla.tile_view(
                            x_mem,
                            tla.make_shape(1, FWD_F32_CHUNK),
                            tla.make_coord(r, kf2),
                        ),
                    )
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simd"):
                        sub_write(c0, c1, ng2, cmt, cst)
                    tla.pipe_barrier(tla.pipes.ALL)
                    y_tile = row_tile(c1_ptr, y_mem, r, FWD_F32_CHUNK)
                    tla.copy(
                        tla.tile_view(
                            y_mem,
                            tla.make_shape(1, FWD_F32_CHUNK),
                            tla.make_coord(r, kf2),
                        ),
                        tla.tile_view(
                            y_tile, tla.make_shape(1, el2), tla.make_coord(0, 0)
                        ),
                    )
                    tla.pipe_barrier(tla.pipes.ALL)
                tla.pipe_barrier(tla.pipes.ALL)


class FwdStreamH:
    """流式半精度 fwd: GM 直入 f16/bf16, 片内 packed 升宽 → f32 扫描 → 降宽写出。
    h2f 时: 片内 f32 反置换直出 f32 (全精度, 无宿主 cast)。"""

    def __init__(self, n_cols: int, dt, out_f32: bool = False):
        self.full = n_cols // FWD_HALF_CHUNK
        self.tail = n_cols % FWD_HALF_CHUNK
        self.has_tail = 1 if self.tail else 0
        self.dt = dt
        self.out_f32 = out_f32

    @tla.kernel
    def kernel(self, x_mem, y_mem):
        full = self.full
        tail = self.tail
        has_tail = self.has_tail
        dt = self.dt
        out_f32 = self.out_f32
        n_rows = x_mem.origin_shape[0]
        pid = tla.arch.block_idx()
        nb = tla.arch.block_num()
        chunk_h_ptr = tla.allocate(FWD_HALF_CHUNK, dt, tla.AddressSpace.ub, 256)
        chunk_ptr = tla.allocate(FWD_HALF_CHUNK, tla.Float32, tla.AddressSpace.ub, 256)
        out32_ptr = tla.allocate(FWD_HALF_CHUNK, tla.Float32, tla.AddressSpace.ub, 256)
        out_h_ptr = chunk_h_ptr  # 占位; 非 h2f 分支重建为独立缓冲
        cm_ptr = tla.allocate(
            LANES, tla.Float32, tla.AddressSpace.ub, 256
        )  # 行max 状态
        cs_ptr = tla.allocate(
            LANES, tla.Float32, tla.AddressSpace.ub, 256
        )  # 行Σexp 状态
        with tla.vector():
            tla.arch.set_ctrl(
                tla.params.CTRLValue(
                    saturation_strategy=tla.params.OverrideStrategy.USE_API
                )
            )
        for r in tla.range(pid, n_rows, nb):
            chunk_h = row_tile(chunk_h_ptr, x_mem, r, FWD_HALF_CHUNK)
            chunk = row_tile(chunk_ptr, x_mem, r, FWD_HALF_CHUNK)
            outb = row_tile(out32_ptr, y_mem, r, FWD_HALF_CHUNK)
            out_h = row_tile(out_h_ptr, y_mem, r, FWD_HALF_CHUNK)
            cmt = tla.tile_view(
                row_tile(cm_ptr, x_mem, r, LANES),
                tla.make_shape(1, LANES),
                tla.make_coord(0, 0),
            )
            cst = tla.tile_view(
                row_tile(cs_ptr, x_mem, r, LANES),
                tla.make_shape(1, LANES),
                tla.make_coord(0, 0),
            )
            with tla.vector():
                # ---- pass A: online logsumexp ----
                with tla.vec.func(mode="simd"):
                    cmt.store(tla.full(NEG_INF_FLOOR, dtype=tla.Float32))
                    cst.store(tla.full(0.0, dtype=tla.Float32))
                tla.pipe_barrier(tla.pipes.ALL)
                for k1 in tla.range_constexpr(0, full + has_tail, 1):
                    kf = k1 if tla.const_expr(k1 < full) else full
                    el = FWD_HALF_CHUNK if tla.const_expr(k1 < full) else tail
                    npk = (
                        FWD_HALF_CHUNK // 128
                        if tla.const_expr(k1 < full)
                        else tail // 128
                    )
                    ng = tla.as_numeric(el // 64)
                    tla.copy(
                        tla.tile_view(
                            chunk_h, tla.make_shape(1, el), tla.make_coord(0, 0)
                        ),
                        tla.tile_view(
                            x_mem,
                            tla.make_shape(1, FWD_HALF_CHUNK),
                            tla.make_coord(r, kf),
                        ),
                    )
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simd"):
                        widen_row(chunk_h, chunk, 0, npk)
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simd"):
                        lse_acc(chunk, ng, cmt, cst)
                    tla.pipe_barrier(tla.pipes.ALL)
                with tla.vec.func(mode="simd"):
                    cst.store(tla.log(cst.load()))
                tla.pipe_barrier(tla.pipes.ALL)
                # ---- pass B: 写出 ----
                for k2 in tla.range_constexpr(0, full + has_tail, 1):
                    kf = k2 if tla.const_expr(k2 < full) else full
                    el = FWD_HALF_CHUNK if tla.const_expr(k2 < full) else tail
                    npk = (
                        FWD_HALF_CHUNK // 128
                        if tla.const_expr(k2 < full)
                        else tail // 128
                    )
                    ng = tla.as_numeric(el // 64)
                    tla.copy(
                        tla.tile_view(
                            chunk_h, tla.make_shape(1, el), tla.make_coord(0, 0)
                        ),
                        tla.tile_view(
                            x_mem,
                            tla.make_shape(1, FWD_HALF_CHUNK),
                            tla.make_coord(r, kf),
                        ),
                    )
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simd"):
                        widen_row(chunk_h, chunk, 0, npk)
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simd"):
                        sub_write(chunk, outb, ng, cmt, cst)
                    tla.pipe_barrier(tla.pipes.ALL)
                    if tla.const_expr(out_f32):
                        # 反置换直出 f32 (复用 chunk 作自然序输出缓冲)
                        with tla.vec.func(mode="simd"):
                            depack_row(outb, chunk, 0, npk)
                        tla.pipe_barrier(tla.pipes.ALL)
                        tla.copy(
                            tla.tile_view(
                                y_mem,
                                tla.make_shape(1, FWD_HALF_CHUNK),
                                tla.make_coord(r, kf),
                            ),
                            tla.tile_view(
                                chunk, tla.make_shape(1, el), tla.make_coord(0, 0)
                            ),
                        )
                    else:
                        with tla.vec.func(mode="simd"):
                            narrow_row(outb, out_h, 0, npk, dt)
                        tla.pipe_barrier(tla.pipes.ALL)
                        tla.copy(
                            tla.tile_view(
                                y_mem,
                                tla.make_shape(1, FWD_HALF_CHUNK),
                                tla.make_coord(r, kf),
                            ),
                            tla.tile_view(
                                out_h, tla.make_shape(1, el), tla.make_coord(0, 0)
                            ),
                        )
                    tla.pipe_barrier(tla.pipes.ALL)
                tla.pipe_barrier(tla.pipes.ALL)


class BwdStream(StreamBase):
    """流式 bwd: 两遍扫描(Σg 跨片累加 → 重读写出), chunk=19840。"""

    def __init__(self, n_cols: int):
        super().__init__(n_cols, BWD_F32_GROUPS)

    @tla.kernel
    def kernel(self, y_mem, g_mem, out_mem):
        full_chunks = self.full_chunks
        tail_elems = self.tail_elems
        has_tail = self.has_tail
        n_rows = y_mem.origin_shape[0]
        pid = tla.arch.block_idx()
        nb = tla.arch.block_num()
        nf_dyn = tla.as_numeric(BWD_F32_GROUPS)
        nt_dyn = tla.as_numeric(self.tail_groups)
        yc_ptr = tla.allocate(
            BWD_F32_CHUNK, tla.Float32, tla.AddressSpace.ub, 256
        )  # 77.5KB
        gc_ptr = tla.allocate(
            BWD_F32_CHUNK, tla.Float32, tla.AddressSpace.ub, 256
        )  # 77.5KB
        oc_ptr = tla.allocate(
            BWD_F32_CHUNK, tla.Float32, tla.AddressSpace.ub, 256
        )  # 77.5KB
        cd_ptr = tla.allocate(
            LANES, tla.Float32, tla.AddressSpace.ub, 256
        )  # 256B, 行Σg 状态
        for r in tla.range(pid, n_rows, nb):
            yc = row_tile(yc_ptr, y_mem, r, BWD_F32_CHUNK)
            gc = row_tile(gc_ptr, g_mem, r, BWD_F32_CHUNK)
            oc = row_tile(oc_ptr, out_mem, r, BWD_F32_CHUNK)
            cdt = tla.tile_view(
                row_tile(cd_ptr, y_mem, r, LANES),
                tla.make_shape(1, LANES),
                tla.make_coord(0, 0),
            )
            with tla.vector():
                # ---- pass A: Σg ----
                with tla.vec.func(mode="simd"):
                    cdt.store(tla.full(0.0, dtype=tla.Float32))
                tla.pipe_barrier(tla.pipes.ALL)
                for k1 in tla.range_constexpr(0, full_chunks + has_tail, 1):
                    kf = k1 if tla.const_expr(k1 < full_chunks) else full_chunks
                    el = (
                        BWD_F32_CHUNK
                        if tla.const_expr(k1 < full_chunks)
                        else tail_elems
                    )
                    ng = nf_dyn if tla.const_expr(k1 < full_chunks) else nt_dyn
                    tla.copy(
                        tla.tile_view(gc, tla.make_shape(1, el), tla.make_coord(0, 0)),
                        tla.tile_view(
                            g_mem,
                            tla.make_shape(1, BWD_F32_CHUNK),
                            tla.make_coord(r, kf),
                        ),
                    )
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simd"):
                        dot_acc(gc, ng, cdt)
                    tla.pipe_barrier(tla.pipes.ALL)
                # ---- pass B: 梯度写出 ----
                for k2 in tla.range_constexpr(0, full_chunks + has_tail, 1):
                    kf = k2 if tla.const_expr(k2 < full_chunks) else full_chunks
                    el = (
                        BWD_F32_CHUNK
                        if tla.const_expr(k2 < full_chunks)
                        else tail_elems
                    )
                    ng = nf_dyn if tla.const_expr(k2 < full_chunks) else nt_dyn
                    tla.copy(
                        tla.tile_view(yc, tla.make_shape(1, el), tla.make_coord(0, 0)),
                        tla.tile_view(
                            y_mem,
                            tla.make_shape(1, BWD_F32_CHUNK),
                            tla.make_coord(r, kf),
                        ),
                    )
                    tla.copy(
                        tla.tile_view(gc, tla.make_shape(1, el), tla.make_coord(0, 0)),
                        tla.tile_view(
                            g_mem,
                            tla.make_shape(1, BWD_F32_CHUNK),
                            tla.make_coord(r, kf),
                        ),
                    )
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simd"):
                        bwd_write(yc, gc, oc, ng, cdt)
                    tla.pipe_barrier(tla.pipes.ALL)
                    tla.copy(
                        tla.tile_view(
                            out_mem,
                            tla.make_shape(1, BWD_F32_CHUNK),
                            tla.make_coord(r, kf),
                        ),
                        tla.tile_view(oc, tla.make_shape(1, el), tla.make_coord(0, 0)),
                    )
                    tla.pipe_barrier(tla.pipes.ALL)
                tla.pipe_barrier(tla.pipes.ALL)


class BwdStreamH:
    """流式半精度 bwd: 内核内 packed 升宽 → f32 计算 → 降宽写出 (18B/元素)。

    与 fwd 的 FwdStreamH 对称: 半精度入/出, 计算全程 f32, 免宿主 .float() 回退。
    pass A 逐片累加 Σg; pass B 重读 y/g 逐片算出 grad 并降宽写回。
    """

    def __init__(self, n_cols: int, dt):
        self.full = n_cols // BWD_HALF_CHUNK
        self.tail = n_cols % BWD_HALF_CHUNK
        self.has_tail = 1 if self.tail else 0
        self.dt = dt

    @tla.kernel
    def kernel(self, y_mem, g_mem, out_mem):
        full = self.full
        tail = self.tail
        has_tail = self.has_tail
        dt = self.dt
        n_rows = y_mem.origin_shape[0]
        pid = tla.arch.block_idx()
        nb = tla.arch.block_num()
        yh_ptr = tla.allocate(BWD_HALF_CHUNK, dt, tla.AddressSpace.ub, 256)
        gh_ptr = tla.allocate(BWD_HALF_CHUNK, dt, tla.AddressSpace.ub, 256)
        y32_ptr = tla.allocate(BWD_HALF_CHUNK, tla.Float32, tla.AddressSpace.ub, 256)
        g32_ptr = tla.allocate(BWD_HALF_CHUNK, tla.Float32, tla.AddressSpace.ub, 256)
        o32_ptr = tla.allocate(BWD_HALF_CHUNK, tla.Float32, tla.AddressSpace.ub, 256)
        oh_ptr = tla.allocate(BWD_HALF_CHUNK, dt, tla.AddressSpace.ub, 256)
        cd_ptr = tla.allocate(LANES, tla.Float32, tla.AddressSpace.ub, 256)  # 行Σg 状态
        with tla.vector():
            tla.arch.set_ctrl(
                tla.params.CTRLValue(
                    saturation_strategy=tla.params.OverrideStrategy.USE_API
                )
            )
        for r in tla.range(pid, n_rows, nb):
            yh = row_tile(yh_ptr, y_mem, r, BWD_HALF_CHUNK)
            gh = row_tile(gh_ptr, g_mem, r, BWD_HALF_CHUNK)
            y32 = row_tile(y32_ptr, y_mem, r, BWD_HALF_CHUNK)
            g32 = row_tile(g32_ptr, g_mem, r, BWD_HALF_CHUNK)
            o32 = row_tile(o32_ptr, out_mem, r, BWD_HALF_CHUNK)
            oh = row_tile(oh_ptr, out_mem, r, BWD_HALF_CHUNK)
            cdt = tla.tile_view(
                row_tile(cd_ptr, y_mem, r, LANES),
                tla.make_shape(1, LANES),
                tla.make_coord(0, 0),
            )
            with tla.vector():
                # ---- pass A: Σg ----
                with tla.vec.func(mode="simd"):
                    cdt.store(tla.full(0.0, dtype=tla.Float32))
                tla.pipe_barrier(tla.pipes.ALL)
                for k1 in tla.range_constexpr(0, full + has_tail, 1):
                    kf = k1 if tla.const_expr(k1 < full) else full
                    el = BWD_HALF_CHUNK if tla.const_expr(k1 < full) else tail
                    npk = (
                        BWD_HALF_CHUNK // 128
                        if tla.const_expr(k1 < full)
                        else tail // 128
                    )
                    ng = tla.as_numeric(el // 64)
                    tla.copy(
                        tla.tile_view(gh, tla.make_shape(1, el), tla.make_coord(0, 0)),
                        tla.tile_view(
                            g_mem,
                            tla.make_shape(1, BWD_HALF_CHUNK),
                            tla.make_coord(r, kf),
                        ),
                    )
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simd"):
                        widen_row(gh, g32, 0, npk)
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simd"):
                        dot_acc(g32, ng, cdt)
                    tla.pipe_barrier(tla.pipes.ALL)
                # ---- pass B: 梯度写出 ----
                for k2 in tla.range_constexpr(0, full + has_tail, 1):
                    kf = k2 if tla.const_expr(k2 < full) else full
                    el = BWD_HALF_CHUNK if tla.const_expr(k2 < full) else tail
                    npk = (
                        BWD_HALF_CHUNK // 128
                        if tla.const_expr(k2 < full)
                        else tail // 128
                    )
                    ng = tla.as_numeric(el // 64)
                    tla.copy(
                        tla.tile_view(yh, tla.make_shape(1, el), tla.make_coord(0, 0)),
                        tla.tile_view(
                            y_mem,
                            tla.make_shape(1, BWD_HALF_CHUNK),
                            tla.make_coord(r, kf),
                        ),
                    )
                    tla.copy(
                        tla.tile_view(gh, tla.make_shape(1, el), tla.make_coord(0, 0)),
                        tla.tile_view(
                            g_mem,
                            tla.make_shape(1, BWD_HALF_CHUNK),
                            tla.make_coord(r, kf),
                        ),
                    )
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simd"):
                        widen_row(yh, y32, 0, npk)
                        widen_row(gh, g32, 0, npk)
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simd"):
                        bwd_write(y32, g32, o32, ng, cdt)
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simd"):
                        narrow_row(o32, oh, 0, npk, dt)
                    tla.pipe_barrier(tla.pipes.ALL)
                    tla.copy(
                        tla.tile_view(
                            out_mem,
                            tla.make_shape(1, BWD_HALF_CHUNK),
                            tla.make_coord(r, kf),
                        ),
                        tla.tile_view(oh, tla.make_shape(1, el), tla.make_coord(0, 0)),
                    )
                    tla.pipe_barrier(tla.pipes.ALL)
                tla.pipe_barrier(tla.pipes.ALL)


# ==================== 编译缓存与 Python API ====================

TORCH_TO_TLA = {
    torch.float32: tla.Float32,
    torch.float16: tla.Float16,
    torch.bfloat16: tla.BFloat16,
}


def pick_g(n_rows: int, n_cols: int, per_row_bytes: int) -> int:
    """选择合批行数 g: min(UB 可容纳, 核数); 仅当 g>=8 且列宽<=3072 才合批。"""
    fill = 238592 // (per_row_bytes * n_cols)  # 233KB UB 保守目标
    par = max(1, n_rows // 64)
    g = min(fill, par)
    return g if g >= 8 and n_cols <= 3072 else 1


@lru_cache(maxsize=128)
def compiled_fwd(n_rows, n_cols, stream, dt, out_f32: bool = False, dev: int = 0):
    """选择/编译正向 kernel (lru 缓存, 同配置只编一次)。

    参数:
        n_rows, n_cols: 补齐后的二维形状。
        stream: 列宽是否超过整行上限 (走流式 kernel)。
        dt: TLA 元素类型 (Float32/Float16/BFloat16)。
        out_f32: h2f 模式 (半精度入, f32 出)。
        dev: NPU 设备号。编译对象在首次启动时绑定设备, 跨卡须分别缓存。
    返回:
        编译好的 kernel (art), 供 Python API 启动。
    """
    out_dt = tla.Float32 if out_f32 else dt

    def mk(d):
        # 假张量: 只描述形状/步长/类型/布局, 不占显存, 供编译用。
        return tla.make_fake_tensor(
            d, (n_rows, n_cols), (n_cols, 1), layout_tag=tla.arch.RowMajor
        )

    if stream:  # 整行放不下 UB -> 流式 kernel
        if dt is tla.Float32:
            return tla.compile(
                FwdStream(n_cols).kernel, mk(dt), mk(dt), options="--npu-arch 3510"
            )
        # 半精度流式: 核内升宽 f32 计算再降宽; h2f 直出 f32
        return tla.compile(
            FwdStreamH(n_cols, dt, out_f32).kernel,
            mk(dt),
            mk(out_dt),
            options="--npu-arch 3510",
        )
    # 整行放得下 -> 合批/整行 kernel (g=1 整行, g>1 合批)
    # per_row: 每元素估算字节 (f32 8B / 半精度 12B), 交给 pick_g 定合几行
    per_row = 8 if dt is tla.Float32 else 12
    return tla.compile(
        FwdBatch(n_cols, pick_g(n_rows, n_cols, per_row), dt, out_f32).kernel,
        mk(dt),
        mk(out_dt),
        options="--npu-arch 3510",
    )


@lru_cache(maxsize=128)
def compiled_bwd(
    n_rows: int,
    n_cols: int,
    stream: bool,
    dt=tla.Float32,
    out_f32: bool = False,
    dev: int = 0,
):
    """选择/编译反向 kernel (lru 缓存, 同配置只编一次)。

    参数:
        n_rows, n_cols: 补齐后的二维形状。
        stream: 列宽是否超过整行上限 (走流式 kernel)。
        dt: TLA 元素类型 (Float32/Float16/BFloat16)。
        out_f32: 仅为与启动签名对齐; 反向恒输出输入类型。
        dev: NPU 设备号。编译对象在首次启动时绑定设备, 跨卡须分别缓存。
    返回:
        编译好的 kernel (art), 供 Python API 启动。
    """

    # 假张量: 只描述形状/步长/类型/布局, 不占显存, 供编译用 (y/grad/out 各一个)。
    def mk():
        return tla.make_fake_tensor(
            dt, (n_rows, n_cols), (n_cols, 1), layout_tag=tla.arch.RowMajor
        )

    if stream:  # 整行放不下 UB -> 流式 kernel
        if dt is tla.Float32:
            return tla.compile(
                BwdStream(n_cols).kernel, mk(), mk(), mk(), options="--npu-arch 3510"
            )
        # 半精度流式: 核内 packed 升宽 f32 计算再降宽
        return tla.compile(
            BwdStreamH(n_cols, dt).kernel, mk(), mk(), mk(), options="--npu-arch 3510"
        )
    # 整行放得下 -> 合批 (g=1 整行, g>1 合批)
    per_row = 12  # 半精度 bwd 复用缓冲 -> 12B/元素; f32 12B
    return tla.compile(
        BwdBatch(n_cols, pick_g(n_rows, n_cols, per_row), dt).kernel,
        mk(),
        mk(),
        mk(),
        options="--npu-arch 3510",
    )


def check_shape(x):
    if x.dim() < 1:
        raise ValueError("at least 1 dim required")
    if x.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("fp32/fp16/bf16 only")
    if x.shape[-1] == 0:
        raise ValueError("empty last dim")


# 缓存小输入张量的 DLPack 视图, 避免每次调用重新打包。
# 按 data_ptr 作键 (不用 id): detach()/view() 每次都会生成新对象。
# 只缓存小输入 (<=1M 元素, <=16 条), 以限制内存占用。
_TLA_INPUTS = {}
_VIEW_CAP = 16
_VIEW_MAX_ELEMS = 1_000_000
_CORE_CACHE = {}


def _tla_input(t):
    if t.numel() > _VIEW_MAX_ELEMS:
        return tla.from_dlpack(t, layout_tag=tla.arch.RowMajor)
    key = (t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype, str(t.device))
    view = _TLA_INPUTS.get(key)
    if view is not None:
        return view
    view = tla.from_dlpack(t, layout_tag=tla.arch.RowMajor)
    if len(_TLA_INPUTS) >= _VIEW_CAP:
        _TLA_INPUTS.clear()
    _TLA_INPUTS[key] = view
    return view


def _dev_idx(dev):
    return dev.index if dev.index is not None else torch.npu.current_device()


def _block_num(n_rows, dev):
    idx = _dev_idx(dev)
    cores = _CORE_CACHE.get(idx)
    if cores is None:
        try:
            cores = torch.npu.get_device_properties(idx).vector_core_num
        except Exception:  # noqa: BLE001
            cores = 1
        _CORE_CACHE[idx] = cores
    return max(1, min(cores, n_rows))


def _launch(art, ins, out, n_rows, dev):
    """把输入/输出绑成 TLA 张量, 在输入所在的设备上启动 kernel 并同步等待。"""
    with torch.npu.device(_dev_idx(dev)):
        art(
            *[_tla_input(t) for t in ins],
            tla.from_dlpack(out, layout_tag=tla.arch.RowMajor),
            block_num=_block_num(n_rows, dev),
        )
        torch.npu.synchronize()


def _pad(cols, align, *tensors_and_values):
    """把最后一维右补到 align 的倍数; 返回 (补后的张量, 原列宽, pad)。"""
    pad = (-cols) % align
    out = []
    for i in range(0, len(tensors_and_values), 2):
        t, v = tensors_and_values[i], tensors_and_values[i + 1]
        out.append(torch.nn.functional.pad(t, (0, pad), value=v) if pad else t)
    return tuple(out), cols, pad


def log_softmax_dsl(x, half_to_float=False):
    """y = log_softmax(x, dim=-1) (仅最后一维)。"""
    check_shape(x)
    x = x.detach().contiguous()
    orig_shape = x.shape
    x = x.view(-1, x.shape[-1])
    n_rows, n_cols = x.shape
    if n_rows == 0:
        out_dt = (
            torch.float32
            if (half_to_float and x.dtype is not torch.float32)
            else x.dtype
        )
        return torch.empty(orig_shape, dtype=out_dt, device=x.device)
    if x.dtype is torch.float32:
        (x,), cols, pad = _pad(n_cols, LANES, x, float("-inf"))
        pw = x.shape[1]
        out = torch.empty_like(x)
        art = compiled_fwd(
            n_rows, pw, pw > F32_FWD_WHOLE, tla.Float32, False, _dev_idx(x.device)
        )
    else:
        (x,), cols, pad = _pad(n_cols, 128, x, float("-inf"))
        pw = x.shape[1]
        out_f32 = bool(half_to_float)
        out = (
            torch.empty(x.shape, dtype=torch.float32, device=x.device)
            if out_f32
            else torch.empty_like(x)
        )
        art = compiled_fwd(
            n_rows,
            pw,
            pw > WHOLE_MAX,
            TORCH_TO_TLA[x.dtype],
            out_f32,
            _dev_idx(x.device),
        )
    _launch(art, (x,), out, n_rows, x.device)
    if pad:
        out = out[:, :cols].contiguous()
    return out.view(orig_shape)


def log_softmax_bwd_dsl(y, grad):
    """dx = g - exp(y)·Σg (仅最后一维)。"""
    check_shape(y)
    check_shape(grad)
    # kernel 按 y 的 dtype 编译、按 y 的行数下发; grad 不一致会静默产出错误梯度。
    if grad.dtype is not y.dtype or grad.shape != y.shape:
        raise ValueError("grad must have the same dtype and shape as y")
    y = y.detach().contiguous()
    grad = grad.detach().contiguous()
    orig_shape = y.shape
    y = y.view(-1, y.shape[-1])
    grad = grad.view(-1, y.shape[-1])
    n_rows, n_cols = y.shape
    if n_rows == 0:
        return torch.empty(orig_shape, dtype=y.dtype, device=y.device)
    align = LANES if y.dtype is torch.float32 else 128
    (y, grad), cols, pad = _pad(n_cols, align, y, float("-inf"), grad, 0.0)
    pw = y.shape[1]
    out = torch.empty_like(y)
    dt = tla.Float32 if y.dtype is torch.float32 else TORCH_TO_TLA[y.dtype]
    art = compiled_bwd(n_rows, pw, pw > WHOLE_MAX, dt, False, _dev_idx(y.device))
    _launch(art, (y, grad), out, n_rows, y.device)
    if pad:
        out = out[:, :cols].contiguous()
    return out.view(orig_shape)


def npu_log_softmax_bi_dsl(x, dim=-1):
    """autograd 入口 (仅最后一维; 输入输出同 dtype, 不支持 h2f)。"""
    if dim not in (-1, x.dim() - 1):
        raise ValueError("only last dim supported")
    return LogSoftmaxFn.apply(x)


class LogSoftmaxFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        check_shape(x)
        y = log_softmax_dsl(x)
        ctx.save_for_backward(y)
        ctx.input_dtype = x.dtype
        return y

    @staticmethod
    def backward(ctx, g):
        (y,) = ctx.saved_tensors
        gx = log_softmax_bwd_dsl(y.detach(), g.detach().contiguous())
        return (gx.to(ctx.input_dtype),)


# ==================== CLI (正向+反向精度自检) ====================


def run(x, half_to_float=False):
    """正向入口 (等价 log_softmax_dsl)。"""
    return log_softmax_dsl(x, half_to_float=half_to_float)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="log_softmax fwd/bwd (CATLASS TLA DSL)"
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--m", type=int, default=64)
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--dtype", choices=["f32", "f16", "bf16"], default="f32")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.npu.set_device(args.device)
    torch.manual_seed(args.seed)
    dev = f"npu:{args.device}"
    dt = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}[
        args.dtype
    ]
    x = torch.randn(args.m, args.n, dtype=dt, device=dev)

    y = run(x)
    ref = torch.log_softmax(x.float(), dim=-1)
    fwd_err = (y.float() - ref).abs().max().item()

    g = torch.randn_like(x)
    dx = log_softmax_bwd_dsl(y.detach(), g)
    ref_b = g.float() - torch.exp(y.float()) * g.float().sum(dim=-1, keepdim=True)
    bwd_err = (dx.float() - ref_b).abs().max().item()
    torch.npu.synchronize()

    print(
        f"shape={tuple(y.shape)} dtype={y.dtype} fwd_err={fwd_err:.3e} bwd_err={bwd_err:.3e}"
    )
    # f16/bf16 的输出量化误差随 |值| 放大 (eps ≈ 4.9e-4 / 3.9e-3), 平顶阈值会误判,
    # 与 reduce_mean_batch_invariant 样例同口径: rtol + atol; f32 维持 1e-5。
    tol = 1e-5 if dt is torch.float32 else 1e-2
    ok = torch.allclose(y.float(), ref, rtol=tol, atol=tol) and torch.allclose(
        dx.float(), ref_b, rtol=tol, atol=tol
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
