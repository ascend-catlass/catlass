# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""软同步样例：4 个 AIV 核基于 GM 工作区实现全核同步。

每个核负责一行数据：核 ``i`` 将 ``src`` 的第 ``i`` 行搬到 ``dst`` 的第 ``i`` 行，
同步后读取环上下一个参与核写入的 ``dst`` 行，搬到 ``out`` 的第 ``i`` 行，即
``out[i] = src[(i + 1) % aiv_num]``。问题在于核 ``i`` 无法确定下一个参与核何时
完成写入；硬件提供 ``tla.sync_all()`` 完成全核同步，本样例不使用该接口，而是在
GM 工作区上实现等价语义。

工作区共 128 字节，4 个核各占 32 字节（8 个 int32）私有槽。每个核只读写自身
私有槽，槽之间没有共享写入，因此不需要原子操作。槽内下标 0 记录本核的到达代数
（每次同步加 1），初始值为 0，由 host 在首次启动前清零。

一次同步包含两个阶段：

1. 到达：读取本核槽的代数，加 1 后写回。
2. 等待：将整片工作区搬到 UB，累加参与核槽代数，判断总和是否达到同步目标
   ``参与核数 * 本核到达代数``。

第一次同步时，各核到达后代数为 1，核 0 的同步目标为 ``4*1=4``::

    核 1、2 已到达，核 3 未到达：  1+1+1+0 = 3   未达到目标，重读
    核 3 已到达：                1+1+1+1 = 4   达到目标，放行

达到目标后，核 ``i`` 才读取环上下一个参与核的 ``dst`` 行。

槽内记录本核到达代数而非全局到达总数，使同一块工作区可在 kernel 内连续复用：
中间不清零，第二次同步时各核代数为 2，同步目标随之变为 ``4*2=8``。工作区仅在
首次启动前清零。

判据使用"不小于"而非"等于"：各核进度不同，核 0 等待第一代（目标 4）时，核 1
可能已完成第一代并进入第二代，其槽代数为 2，核 0 求和得到 ``1+2+1+1=5``。若
判据为等于 4，核 0 将因总和单调递增而永久等待。

kernel 连续执行两代同步（``dst``/``out`` 与 ``dst2``/``out2``），每代为"写本核
行 -> 同步 -> 读环上参与核的行"。同步未生效时会读到 host 预填的标记值或未写完
的数据。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import catlass.tla as tla
from catlass.types import TlaFlag

_DSL_EXAMPLE_PATH = str(next(p for p in Path(__file__).resolve().parents if (p / "helpers").is_dir()))

if _DSL_EXAMPLE_PATH not in sys.path:
    sys.path.append(_DSL_EXAMPLE_PATH)

# 每个核处理一行，列数取一个向量寄存器能覆盖的规模。
BLOCKS = 4
TILE = 16384
# ``slot_count`` 固定展开 4 个槽的累加。修改 ``BLOCKS`` 必须同步扩展，否则参与
# 核数超过 4 时求和会遗漏后续槽，同步目标无法达到。
if BLOCKS != 4:
    raise RuntimeError(f"slot_count covers exactly 4 slots, got BLOCKS={BLOCKS}")
# 每个核的私有槽为 32 字节，等于 8 个 int32，与硬件工作区块大小一致。
SLOT = 8
# host 预填的标记值：正常计算不会产生该值，输出残留标记值说明对应位置未被写入。
# 四个缓冲各用不同取值，用于区分未写入的缓冲。
SENTINEL = -1
DESCRIPTION = "Soft all-core sync over per-core generations in GM."


@tla.jit
def get_aiv_idx(is_aiv_kernel: tla.Constexpr[bool] = True) -> int:
    if tla.const_expr(is_aiv_kernel):
        return tla.arch.block_idx()
    else:
        return tla.arch.block_idx() * tla.arch.sub_block_num() + tla.arch.sub_block_idx()


@tla.jit
def get_aiv_num(is_aiv_kernel: tla.Constexpr[bool] = True) -> int:
    if tla.const_expr(is_aiv_kernel):
        return tla.arch.block_num()
    else:
        return tla.arch.block_num() * tla.arch.sub_block_num()


# ---------------------------------------------------------------------------
# 软同步
# ---------------------------------------------------------------------------


@tla.jit
def slot_count(ub_all: tla.Tensor, aiv_num: int) -> int:
    """累加参与核的槽代数。

    只累加前 ``aiv_num`` 个核的槽代数（核 ``i`` 的代数位于 ``ub_all[i * SLOT]``），
    与参与本次同步的核对应。``BLOCKS`` 是编译期常量，因此按核展开，不使用循环。
    """
    count = tla.as_numeric(0)
    if 0 < aiv_num:
        count = count + ub_all[0 * SLOT]
    if 1 < aiv_num:
        count = count + ub_all[1 * SLOT]
    if 2 < aiv_num:
        count = count + ub_all[2 * SLOT]
    if 3 < aiv_num:
        count = count + ub_all[3 * SLOT]
    return count


@tla.jit
def lag_delay(lag_cycles: int) -> None:
    """晚到核的标量等待：忙等到系统周期计数器经过 ``lag_cycles`` 个刻度。

    仅由 ``--lag-core`` 指定的核调用。起始与当前计数都由
    ``tla.arch.get_system_cycle()`` 读取，循环条件依赖计数差，编译器无法把循环
    消除。等待时长应数倍于其余核完成两代同步的时间；时长不足时，时序用例在真机
    上可能不稳定。
    """
    start = tla.arch.get_system_cycle()
    deadline = tla.Int64(lag_cycles)
    elapsed = start - start
    while elapsed < deadline:
        elapsed = tla.arch.get_system_cycle() - start


@tla.jit
def soft_sync_all_aiv(
    gm_workspace: tla.Tensor,
    ub_workspace: tla.Tensor,
    used_cores: int,
    slot_in: TlaFlag,
    slot_out: TlaFlag,
    slot_ack: TlaFlag,
    bulk_in: TlaFlag,
) -> None:
    """在 GM 工作区上执行一次 AIV 全核软同步：每个核更新自身槽的到达代数，然后
    等待参与核的槽代数之和达到同步目标。

    ``gm_workspace`` 是调用方管理的一维 GM 工作区（``VectorLayout``，长度
    ``BLOCKS * SLOT``），每个核占 ``SLOT`` 个 int32 的私有槽，槽内下标 0 记录
    本核到达代数。工作区在首次启动前应为 0；之后无需复位，每次调用将代数加 1。

    ``ub_workspace`` 是调用方在 kernel 中分配的一维 UB 缓冲（``VectorLayout``，
    长度 ``BLOCKS * SLOT``，32 字节对齐），本函数只借用、不分配。缓冲复用两种
    用途：到达阶段用前 ``SLOT`` 个 int32 暂存本核槽数据，等待阶段整块读取工作区
    镜像。同一 kernel 中的多次同步共用一块即可——``tla.allocate`` 是编译期静态
    分配，每次调用都新申请会按调用次数累加 UB 占用。

    ``used_cores`` 传 0 表示取本次启动的 AIV 核数，传非 0 表示参与核数——仅当
    实际参与核少于启动核数时需要传入。取值必须在 ``0..BLOCKS``：槽代数累加仅
    展开到 ``BLOCKS`` 个槽，超出时同步目标无法达到；样例 host 侧已在启动设备前校验
    并拒绝越界值。

    四个 ``Flag`` 由调用方创建，定义如下流水交接：读取本核槽 ``MTE2 -> S``、
    代数加 1 后写回槽 ``S -> MTE3``、写回完成后整片重读 ``MTE3 -> MTE2``、整片
    读入 UB 后求和 ``MTE2 -> S``。同一 kernel 中连续调用两次时共用这四个 Flag，
    前后两次同步不重叠。

    到达阶段每个核只读改写自身槽，槽间无竞争；等待阶段将整片工作区 DMA 到 UB
    求和，不逐槽标量读取 GM。求和槽数由 ``aiv_num`` 决定，仅参与核计入：非参与
    核照样调用本函数并将自身槽代数加 1，但不计入求和。判据为各槽代数之和不小于
    ``aiv_num * 本核到达代数``——先到达的核可能已使总和超过目标，使用等于判据会
    在两次重读之间错过目标值，导致永久等待。
    """
    aiv_num = get_aiv_num()
    if used_cores != 0:
        aiv_num = used_cores
    aiv_idx = get_aiv_idx()
    tla.pipe_barrier(tla.pipes.ALL)

    slot_shape = tla.make_shape(SLOT)
    own = tla.tile_view(gm_workspace, slot_shape, tla.make_coord(aiv_idx))

    # UB 缓冲复用：到达阶段用前 SLOT 个 int32 暂存本核槽数据，等待阶段整块读取
    # 工作区镜像。写回完成且 MTE3 -> MTE2 交接后才整片重读，此时代数已计算完成，
    # 槽数据被覆盖不影响结果。
    ub_all = ub_workspace
    ub_own = tla.tile_view(ub_workspace, slot_shape, tla.make_coord(0))

    # 到达：读取本核槽代数，加 1 后写回；DMA 与标量访存之间通过 flag 交接。
    tla.copy(ub_own, own)
    tla.set_flag(slot_in)
    tla.wait_flag(slot_in)
    cur = ub_own[0] + 1
    ub_own[0] = cur
    tla.set_flag(slot_out)
    tla.wait_flag(slot_out)
    tla.copy(own, ub_own)
    # 写回完成后才能整片重读（MTE3 -> MTE2），否则可能读到尚未写入的旧值。
    tla.set_flag(slot_ack)
    tla.wait_flag(slot_ack)

    # 等待：将整片工作区 DMA 到 UB，在 UB 上累加参与核槽代数；本核槽此时已是 cur。
    tla.copy(ub_all, gm_workspace)
    tla.set_flag(bulk_in)
    tla.wait_flag(bulk_in)
    count = slot_count(ub_all, aiv_num)

    # 同步目标为 "参与核数 * 本核到达代数"。各槽代数单调不减，先到达的核可能已
    # 使总和超过目标；使用等于判据会在两次重读之间错过目标值，导致永久等待，
    # 因此使用不小于判据。
    while count < aiv_num * cur:
        tla.pipe_barrier(tla.pipes.ALL)
        tla.copy(ub_all, gm_workspace)
        tla.set_flag(bulk_in)
        tla.wait_flag(bulk_in)
        count = slot_count(ub_all, aiv_num)


# ---------------------------------------------------------------------------
# Kernel
# ---------------------------------------------------------------------------


@tla.kernel
def soft_sync_all_kernel(
    src: tla.Tensor,
    dst: tla.Tensor,
    out: tla.Tensor,
    dst2: tla.Tensor,
    out2: tla.Tensor,
    gm_workspace: tla.Tensor,
    used_cores: int,
    lag_core: int,
    lag_cycles: int,
    lag_generation: int,
) -> None:
    with tla.vector():
        aiv_idx = get_aiv_idx()
        row_shape = tla.make_shape(1, TILE)
        ub_ptr = tla.allocate(TILE, tla.Int32, tla.AddressSpace.ub, 256)
        ub = tla.make_tensor_like(
            ub_ptr,
            tla.tile_view(dst, row_shape, tla.make_coord(0, 0)),
            tla.arch.RowMajor,
        )
        # 同步用 UB 中转缓冲：整个 kernel 只分配一次，两代同步共用。
        ws_ub_ptr = tla.allocate(BLOCKS * SLOT, tla.Int32, tla.AddressSpace.ub, 32)
        ws_ub = tla.make_tensor_like(ws_ub_ptr, gm_workspace, tla.arch.VectorLayout)
        src_loaded = tla.flag("src_row_loaded", tla.pipes.MTE2, tla.pipes.MTE3)
        peer_loaded = tla.flag("peer_row_loaded", tla.pipes.MTE2, tla.pipes.MTE3)

        slot_in = tla.flag("soft_sync_slot_in", tla.pipes.MTE2, tla.pipes.SCALAR)
        slot_out = tla.flag("soft_sync_slot_out", tla.pipes.SCALAR, tla.pipes.MTE3)
        slot_ack = tla.flag("soft_sync_slot_ack", tla.pipes.MTE3, tla.pipes.MTE2)
        bulk_in = tla.flag("soft_sync_bulk_in", tla.pipes.MTE2, tla.pipes.SCALAR)

        aiv_num = BLOCKS
        if used_cores != 0:
            aiv_num = used_cores
        # 参与核按 (i + 1) % aiv_num 构成环：核 i 读取环上下一个参与核写入的行。
        # 非参与核不参与环，peer 回落到行 0，避免超出 blocks。
        peer = aiv_idx + 1
        if aiv_num <= peer:
            peer = 0

        # 受控晚到：--lag-core 指定的核按系统周期计数器等待 --lag-cycles 个刻度，
        # 将本核到达推迟到其余核之后。--lag-generation 选择等待发生在第一代还是
        # 第二代屏障之前；等待结束时把探针写入本核槽下标 1（槽内下标 0 仍记录本核
        # 代数，语义不变），host 按晚到核是否参与同步校验探针：
        #   - 第一代探针记录核 0 的到达代数：参与同步（lag_core < aiv_num）时其余核
        #     的第一代同步必须等待它，核 0 停留在第一代，代数应为 1；若同步未阻塞
        #     （如删除等待循环），核 0 已完成两代，读数为 2。不参与同步
        #     （lag_core >= aiv_num）时核 0 不应等待它，应已完成两代，代数为 2；
        #     若同步目标错误地包含全部启动核，核 0 停留在第一代，读数为 1。
        #   - 第二代探针记录核 0 的 out2 首元素：参与同步时核 0 停在第二代屏障，
        #     out2 保持预填标记值；若第二代等待被跳过，核 0 已写入 out2，核 2 的
        #     out2 也会残留标记值。不参与同步时核 0 应已完成两代并写入 out2。
        slot_shape = tla.make_shape(SLOT)
        ub_lag = tla.tile_view(ws_ub, slot_shape, tla.make_coord(aiv_idx))
        probe = tla.as_numeric(0)
        if lag_core >= 1:
            if lag_generation == 1:
                if aiv_idx == lag_core:
                    lag_delay(lag_cycles)
                    tla.copy(ws_ub, gm_workspace)
                    tla.set_flag(bulk_in)
                    tla.wait_flag(bulk_in)
                    # 核 A 写入 GM 的数据，核 B 立即读取可能得到旧值，因此整片重读多次
                    # 后再读取核 0 的代数（实测重读 1 次得到 0，重读 20 次以上才稳定）。
                    # 核 0 无论停留在第一代（1）还是完成两代（2）均非 0，重读次数不
                    # 影响判据。
                    probe_reads = tla.as_numeric(0)
                    while probe_reads < 64:
                        tla.copy(ws_ub, gm_workspace)
                        tla.set_flag(bulk_in)
                        tla.wait_flag(bulk_in)
                        probe = ws_ub[0 * SLOT]
                        probe_reads = probe_reads + 1
                    ub_lag[1] = probe
                    tla.set_flag(slot_out)
                    tla.wait_flag(slot_out)
                    tla.copy(
                        tla.tile_view(gm_workspace, slot_shape, tla.make_coord(aiv_idx)),
                        ub_lag,
                    )

        # 第一代：同步前每个核只写本核行，其他核尚未同步。
        tla.copy(ub, tla.tile_view(src, row_shape, tla.make_coord(aiv_idx, 0)))
        tla.set_flag(src_loaded)
        tla.wait_flag(src_loaded)
        tla.copy(tla.tile_view(dst, row_shape, tla.make_coord(aiv_idx, 0)), ub)

        soft_sync_all_aiv(gm_workspace, ws_ub, used_cores, slot_in, slot_out, slot_ack, bulk_in)

        tla.copy(ub, tla.tile_view(dst, row_shape, tla.make_coord(peer, 0)))
        tla.set_flag(peer_loaded)
        tla.wait_flag(peer_loaded)
        tla.copy(tla.tile_view(out, row_shape, tla.make_coord(aiv_idx, 0)), ub)
        tla.pipe_barrier(tla.pipes.ALL)

        # 第二代：复用同一块 gm_workspace，不清零。
        if lag_core >= 1:
            if lag_generation == 2:
                if aiv_idx == lag_core:
                    lag_delay(lag_cycles)
                    # 探针改为核 0 的 out2 首元素：核 0 若停在第二代屏障，out2 保持
                    # 预填标记值；若屏障提前放行，核 0 已写入 out2。
                    tla.copy(ub, tla.tile_view(out2, row_shape, tla.make_coord(0, 0)))
                    tla.set_flag(bulk_in)
                    tla.wait_flag(bulk_in)
                    probe = ub[0, 0]
                    tla.copy(ws_ub, gm_workspace)
                    tla.set_flag(bulk_in)
                    tla.wait_flag(bulk_in)
                    ub_lag[1] = probe
                    tla.set_flag(slot_out)
                    tla.wait_flag(slot_out)
                    tla.copy(
                        tla.tile_view(gm_workspace, slot_shape, tla.make_coord(aiv_idx)),
                        ub_lag,
                    )
        tla.copy(ub, tla.tile_view(src, row_shape, tla.make_coord(aiv_idx, 0)))
        tla.set_flag(src_loaded)
        tla.wait_flag(src_loaded)
        tla.copy(tla.tile_view(dst2, row_shape, tla.make_coord(aiv_idx, 0)), ub)

        soft_sync_all_aiv(gm_workspace, ws_ub, used_cores, slot_in, slot_out, slot_ack, bulk_in)

        tla.copy(ub, tla.tile_view(dst2, row_shape, tla.make_coord(peer, 0)))
        tla.set_flag(peer_loaded)
        tla.wait_flag(peer_loaded)
        tla.copy(tla.tile_view(out2, row_shape, tla.make_coord(aiv_idx, 0)), ub)
        tla.pipe_barrier(tla.pipes.ALL)


# ---------------------------------------------------------------------------
# Host
# ---------------------------------------------------------------------------


def run(args: argparse.Namespace) -> int:
    # 参与核数超过 BLOCKS 时，slot_count 只展开 4 个槽，同步目标无法达到，设备
    # 将永久等待；负值同理。因此在启动设备前拒绝。
    if not 0 <= args.used_cores <= BLOCKS:
        print(
            f"error: --used-cores must be in [0, {BLOCKS}], got {args.used_cores}",
            file=sys.stderr,
        )
        return 2
    # 晚到核不能是核 0：探针读取核 0 的到达代数或 out2，选择核 0 会读到自身状态。
    if args.lag_core < -1 or args.lag_core == 0 or args.lag_core >= BLOCKS:
        print(
            f"error: --lag-core must be -1 or in [1, {BLOCKS - 1}], got {args.lag_core}",
            file=sys.stderr,
        )
        return 2
    if args.lag_generation not in (1, 2):
        print(
            f"error: --lag-generation must be 1 or 2, got {args.lag_generation}",
            file=sys.stderr,
        )
        return 2

    import torch
    import torch_npu  # noqa: F401

    from helpers import create_tla_tensor

    torch.npu.set_device(args.device)
    print(
        f"--- soft_sync_all_aiv blocks={BLOCKS} tile={TILE} slot={SLOT} "
        f"used_cores={args.used_cores} lag_core={args.lag_core} "
        f"lag_cycles={args.lag_cycles} lag_generation={args.lag_generation} ---"
    )

    base = torch.arange(BLOCKS * TILE, dtype=torch.int32).reshape(BLOCKS, TILE)
    src = base.npu()
    dst = torch.full_like(src, SENTINEL).npu()
    out = torch.full_like(src, SENTINEL).npu()
    dst2 = torch.full_like(src, SENTINEL - 1).npu()
    out2 = torch.full_like(src, SENTINEL - 2).npu()
    # 每核一个 32 字节私有槽，一维连续排布，只在首次启动前清零。
    workspace = torch.zeros(BLOCKS * SLOT, dtype=torch.int32).npu()

    src_t = create_tla_tensor(src, "row")
    dst_t = create_tla_tensor(dst, "row")
    out_t = create_tla_tensor(out, "row")
    dst2_t = create_tla_tensor(dst2, "row")
    out2_t = create_tla_tensor(out2, "row")
    ws_t = create_tla_tensor(workspace, "vector")

    artifact = tla.compile(
        soft_sync_all_kernel,
        src_t,
        dst_t,
        out_t,
        dst2_t,
        out2_t,
        ws_t,
        args.used_cores,
        args.lag_core,
        args.lag_cycles,
        args.lag_generation,
        options="--npu-arch 3510",
    )
    artifact(
        src_t,
        dst_t,
        out_t,
        dst2_t,
        out2_t,
        ws_t,
        args.used_cores,
        args.lag_core,
        args.lag_cycles,
        args.lag_generation,
        block_num=BLOCKS,
    )
    torch.npu.synchronize()

    aiv_num = BLOCKS if args.used_cores == 0 else args.used_cores
    expected = base.cpu()
    # 参与核按 out[i] = src[(i + 1) % aiv_num] 构成环，只校验前 aiv_num 行。
    expected_peer = torch.roll(expected[:aiv_num], shifts=-1, dims=0)
    dst_ok = bool(torch.equal(dst.cpu(), expected))
    out_ok = bool(torch.equal(out[:aiv_num].cpu(), expected_peer))
    dst2_ok = bool(torch.equal(dst2.cpu(), expected))
    out2_ok = bool(torch.equal(out2[:aiv_num].cpu(), expected_peer))
    ws = workspace.cpu().reshape(BLOCKS, SLOT)
    # 两代同步后，参与核槽代数应为 2。非参与核照常调用同步并将自身槽代数加 1，
    # 但不计入同步目标，因此只校验参与核。槽内其余 int32 应保持 0；晚到核的探针
    # 位置（ws[lag_core, 1]）除外，由 lag_obs_ok 单独判定。
    slots_data_ok = ws[:, 1:] == 0
    if args.lag_core >= 1:
        slots_data_ok[args.lag_core, 0] = True
    slots_ok = bool((ws[:aiv_num, 0] == 2).all()) and bool(slots_data_ok.all())
    # 晚到探针。第一代记录晚到核等待结束时核 0 的到达代数：晚到核参与同步时，
    # 其余核必须等待它，核 0 应停留在第一代（1）；晚到核不参与时，核 0 应在它
    # 到达前完成两代（2）。第二代记录晚到核等待结束时核 0 的 out2 首元素：核 0
    # 若停在第二代屏障，out2 保持预填标记值；屏障提前放行时核 0 已写入 out2。
    # 读数与期望不符说明等待行为不正确。
    lag_obs_ok = True
    if args.lag_core >= 1:
        if args.lag_generation == 1:
            expected_obs = 1 if args.lag_core < aiv_num else 2
        else:
            expected_obs = SENTINEL - 2 if args.lag_core < aiv_num else int(expected_peer[0, 0])
        lag_obs_ok = bool(ws[args.lag_core, 1] == expected_obs)
    print(
        f"dst_ok={dst_ok} out_ok={out_ok} dst2_ok={dst2_ok} out2_ok={out2_ok} "
        f"slots_ok={slots_ok} lag_obs_ok={lag_obs_ok} "
        f"generations={ws[:, 0].tolist()} "
        f"cache_key={artifact.cache_key}"
    )
    return 0 if dst_ok and out_ok and dst2_ok and out2_ok and slots_ok and lag_obs_ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--used-cores",
        type=int,
        default=0,
        help=f"参与同步的核数，取值 0..{BLOCKS}，0 表示取本次启动的 AIV 核数",
    )
    parser.add_argument(
        "--lag-core",
        type=int,
        default=-1,
        help=f"受控晚到核编号，取值 1..{BLOCKS - 1}，-1 关闭；等待结束时将探针写入本核槽下标 1，供 host 校验等待行为",
    )
    parser.add_argument(
        "--lag-cycles",
        type=int,
        default=1_000_000,
        help="晚到核按系统周期计数器等待的刻度数，应数倍于其余核完成两代同步的时间",
    )
    parser.add_argument(
        "--lag-generation",
        type=int,
        default=1,
        help="晚到核在第几代屏障前等待，取值 1 或 2；第一代探针记录核 0 的到达代数，第二代探针记录核 0 的 out2 首元素",
    )
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
