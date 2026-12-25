# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Two-PE scalar store and wait tests on directly connected Ascend 950 NPUs."""

import argparse
import os

from catlass import tla, tla_dist


SENTINEL = -37
SIGNAL_INDEX = 3
INITIAL_SIGNAL = 5


@tla.kernel
def signal_exchange(
    words: tla.Tensor,
    observed: tla.Tensor,
    rank: tla.Int32,
    pe: tla.Int32,
    wait: tla.Constexpr[str],
):
    with tla.cube():
        tla.pipe_barrier(tla.pipes.ALL)
    with tla.vector():
        if tla.arch.sub_block_idx() == 0:
            word = tla.tile_view(words, tla.make_shape(1, 1), tla.make_coord(0, SIGNAL_INDEX))
            outgoing = 17 + rank * 14
            incoming = 17 + pe * 14
            # PE 1 must observe the request before it sends the reply to PE 0.
            if rank == 0:
                tla_dist.p(word, outgoing, pe)
            if tla.const_expr(wait == "signal_wait"):
                observed[0, 0] = tla_dist.signal_wait(word, tla_dist.CMP_EQ, incoming)
            elif tla.const_expr(wait == "wait_op"):
                tla_dist.wait_op(word, tla_dist.CMP_GE, incoming)
                observed[0, 0] = tla.arch.load_bypass_dcache(words.ptr + SIGNAL_INDEX)
            else:
                tla_dist.wait(word, INITIAL_SIGNAL)
                observed[0, 0] = tla.arch.load_bypass_dcache(words.ptr + SIGNAL_INDEX)
            if rank == 1:
                tla_dist.p(word, outgoing, pe)


def run_case(runtime, allocate, case):
    torch = runtime.torch
    rank = runtime.rank
    pe = 1 - rank
    error = None
    try:
        words = allocate((1, 8), torch.int32)
        words.fill_(SENTINEL)
        observed = torch.full_like(words, SENTINEL)
        expected_words = torch.full((1, 8), SENTINEL, dtype=torch.int32)
        expected_observed = expected_words.clone()
        words[0, SIGNAL_INDEX] = INITIAL_SIGNAL
        incoming = 17 + pe * 14
        expected_words[0, SIGNAL_INDEX] = incoming
        expected_observed[0, 0] = incoming
        args = (
            tla.from_dlpack(words, layout_tag=tla.arch.RowMajor),
            tla.from_dlpack(observed, layout_tag=tla.arch.RowMajor),
            tla.Int32(rank),
            tla.Int32(pe),
        )
    except Exception as exc:  # noqa: BLE001 - propagate preparation failures to both ranks
        error = f"input preparation failed: {exc}"
    runtime.check_errors(error)

    artifact = runtime.compile(signal_exchange, *args, case)
    runtime.launch(artifact, *args)
    runtime.assert_equal(words, expected_words)
    runtime.assert_equal(observed, expected_observed)


def main():
    cases = ("wait", "wait_op", "signal_wait")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=cases, help="run one case (default: run all)")
    options = parser.parse_args()
    if os.environ.get("WORLD_SIZE") != "2" or "LOCAL_RANK" not in os.environ:
        parser.error("launch with torchrun --standalone --nproc-per-node=2")
    from tla_dist_runtime import initialized_runtime

    with initialized_runtime() as runtime:
        for case in (options.case,) if options.case else cases:
            if runtime.rank == 0:
                print(f"RUN  {case}", flush=True)
            with runtime.allocations() as allocate:
                run_case(runtime, allocate, case)
            if runtime.rank == 0:
                print(f"PASS {case}", flush=True)


if __name__ == "__main__":
    main()
