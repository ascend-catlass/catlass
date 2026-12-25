# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check PE queries on four Ascend 950 NPUs, including a strided team of WORLD PEs 1 and 3."""

import os

from catlass import tla, tla_dist


@tla.jit
def write_pe_queries(out: tla.Tensor, team: tla.Int32):
    out[0, 0] = tla_dist.my_pe()
    out[0, 1] = tla_dist.n_pes()
    out[0, 2] = tla_dist.team_my_pe(0)  # ACLSHMEM_TEAM_WORLD
    out[0, 3] = tla_dist.team_n_pes(0)
    out[0, 4] = tla_dist.team_my_pe(-1)  # ACLSHMEM_TEAM_INVALID
    out[0, 5] = tla_dist.team_n_pes(-1)
    out[0, 6] = tla_dist.team_my_pe(team)
    out[0, 7] = tla_dist.team_n_pes(team)


@tla.kernel
def read_pe_queries(out: tla.Tensor, team: tla.Int32, mixed: tla.Constexpr[bool], simt: tla.Constexpr[bool]):
    if tla.const_expr(mixed):
        with tla.cube():
            tla.pipe_barrier(tla.pipes.ALL)
    with tla.vector():
        if tla.arch.block_idx() == 0 and tla.arch.sub_block_idx() == 0:
            if tla.const_expr(simt):
                with tla.vec.func(mode="simt", thread_block_dim=1):
                    write_pe_queries(out, team)
            else:
                write_pe_queries(out, team)


def main():
    if os.environ.get("WORLD_SIZE") != "4" or "LOCAL_RANK" not in os.environ:
        raise SystemExit("launch with torchrun --standalone --nproc-per-node=4")
    import shmem
    from tla_dist_runtime import initialized_runtime

    with initialized_runtime() as runtime:
        torch, rank = runtime.torch, runtime.rank
        team = shmem.team_split_strided(shmem.ACLSHMEM_TEAM_WORLD, 1, 2, 2)
        try:
            member = rank in (1, 3)
            expected = torch.tensor(
                [[rank, 4, rank, 4, -1, -1, (rank - 1) // 2 if member else -1, 2 if member else -1]],
                dtype=torch.int32,
            )
            for mixed in (False, True):
                for simt in (False, True):
                    out = torch.full((1, 8), -99, dtype=torch.int32, device="npu")
                    args = (tla.from_dlpack(out, layout_tag=tla.arch.RowMajor), tla.Int32(team))
                    artifact = runtime.compile(read_pe_queries, *args, mixed, simt)
                    runtime.launch(artifact, *args)
                    runtime.assert_equal(out, expected)
                    if rank == 0:
                        print(
                            f"PASS PE queries ({'MIX' if mixed else 'AIV'}, {'SIMT' if simt else 'scalar'})", flush=True
                        )
        finally:
            if team != shmem.ACLSHMEM_TEAM_INVALID:
                shmem.team_destroy(team)


if __name__ == "__main__":
    main()
