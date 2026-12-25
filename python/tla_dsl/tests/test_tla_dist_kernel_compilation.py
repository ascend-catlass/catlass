# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Verify communication, printing and instruction prefetch select compatible bitcode."""

import json
from pathlib import Path

import pytest

from catlass import bc_compile, compiler_bridge, execution, tla, tla_dist
from catlass._mlir import ir
from catlass.base_dsl import BaseDSL
from catlass.tla_dist import _bc_compile, _pipeline


@tla.kernel
def _prefetch(cube: tla.Constexpr, vector: tla.Constexpr):
    if cube is not None:
        with tla.cube():
            if cube:
                tla.arch.icache_prefetch(2)
            else:
                tla.pipe_barrier(tla.pipes.ALL)
    with tla.vector():
        if vector:
            tla.arch.icache_prefetch(2)
        else:
            _ = tla.arch.get_icache_prefetch_status()
        tla_dist.quiet(1, tla_dist.params.UDMARemoteCopyParams())


@pytest.mark.parametrize(
    ("cube", "vector", "templates"),
    [
        (None, True, ("aiv.icache",)),
        (None, False, ("aiv",)),
        (True, False, ("aic.icache", "aiv")),
        (False, True, ("aic", "aiv.icache")),
        (True, True, ("aic.icache", "aiv.icache")),
    ],
)
def test_prefetch_links_per_issuing_core(isolated_compile_cache, cube, vector, templates):
    artifact = tla.compile(_prefetch, cube, vector)
    assert artifact.kernel_binary_path.is_file()
    manifest = json.loads((artifact.kernel_binary_path.parent / "manifest.json").read_text())
    expected = [f"meta_op.{t}.c310.bc" for t in templates]
    expected.append("shmem.aiv.c310.bc" if cube is None else "shmem.mix_aiv.c310.bc")
    assert [Path(p).name for p in manifest["helper_bitcode_files"]] == expected


@tla.kernel
def _print_fusion(src: tla.Tensor, mixed: tla.Constexpr, prefetch: tla.Constexpr):
    if mixed:
        with tla.cube():
            tla.pipe_barrier(tla.pipes.ALL)
    with tla.vector():
        if prefetch:
            tla.arch.icache_prefetch(2)
        tla.print(src, 4)
        tla_dist.quiet(1, tla_dist.params.UDMARemoteCopyParams())


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("prefetch", [False, True])
def test_print_fusion_links_selected_templates(isolated_compile_cache, monkeypatch, mixed, prefetch):
    monkeypatch.setenv("CATLASS_DSL_FORCE_RECOMPILE", "1")
    src = tla.make_fake_tensor(
        tla.Float32, (8, 16), (16, 1), addrspace=tla.AddressSpace.gm, layout_tag=tla.arch.RowMajor
    )
    artifact = tla.compile(_print_fusion, src, mixed, prefetch)
    manifest = json.loads((artifact.kernel_binary_path.parent / "manifest.json").read_text())
    paths = [Path(path) for path in manifest["helper_bitcode_files"]]
    templates = bc_compile.get_bc_paths(
        "mix" if mixed else "aiv", variant="print", icache_cores=frozenset({"aiv"} if prefetch else ())
    )
    assert paths == [*map(Path, templates.split(",")), _bc_compile.get_bitcodes()["mix" if mixed else "aiv"]]
    assert artifact.kernel_binary_path.is_file()


@tla.kernel
def _signal_exchange(words: tla.Tensor, observed: tla.Tensor, pe: tla.Int32, mixed: tla.Constexpr[bool]):
    if tla.const_expr(mixed):
        with tla.cube():
            tla.pipe_barrier(tla.pipes.ALL)
    with tla.vector():
        if tla.arch.block_idx() == 0 and tla.arch.sub_block_idx() == 0:
            word = tla.tile_view(words, tla.make_shape(1, 1), tla.make_coord(0, 3))
            tla_dist.p(word, 7, pe)
            tla_dist.wait(word, 0)
            tla_dist.wait_op(word, tla_dist.CMP_GT, 1)
            observed[0, 0] = tla_dist.signal_wait(word, tla_dist.CMP_EQ, 7)


@pytest.mark.parametrize("mixed", [False, True])
def test_signal_exchange_links_device_bitcode(isolated_compile_cache, mixed):
    word = tla.make_fake_tensor(tla.Int32, (1, 8), (8, 1), layout_tag=tla.arch.RowMajor)
    artifact = tla.compile(_signal_exchange, word, word, tla.Int32(0), mixed)
    assert artifact.kernel_binary_path.is_file()


@tla.kernel(core_ratio=tla.arch.C1V1)
def mixed_copy(src: tla.Tensor, dst: tla.Tensor, communicate: tla.Constexpr):
    with tla.cube():
        tla.arch.icache_prefetch(2)
    with tla.vector():
        tile = tla.tile_view(src, tla.make_shape(8, 16), tla.make_coord(0, 0))
        ptr = tla.allocate(128, tla.Float32, tla.AddressSpace.ub, 256)
        ub = tla.make_tensor_like(ptr, dst, tla.arch.RowMajor)
        tla.copy(ub, tile)
        flag = tla.flag("copy", tla.pipes.MTE2, tla.pipes.MTE3)
        tla.set_flag(flag)
        tla.wait_flag(flag)
        tla.copy(dst, ub)
        if communicate:
            tla_dist.quiet(1, tla_dist.params.UDMARemoteCopyParams())


@pytest.mark.parametrize("communicate", [False, True])
def test_mixed_kernel_lowering_matches_cli(compile_ir, communicate):
    def tensor():
        return tla.make_fake_tensor(tla.Float32, (8, 16), (16, 1), layout_tag=tla.arch.RowMajor)

    args = (tensor().mark_layout_dynamic(), tensor(), communicate)
    lowered = BaseDSL()._lower(mixed_copy.fn, kind=mixed_copy.kind, options=mixed_copy.options, type_args=args)
    assert _pipeline.contains_communication(lowered.module) == communicate
    cli = compile_ir(lowered.asm(generic=True))
    native = compiler_bridge.lower_tlair_module_to_mlir(
        lowered.module, pipeline_extension=_pipeline.extension if communicate else None
    )
    assert native.runtime_metadata.kernel_mode == "mix"
    assert native.runtime_metadata.aiv_subblock_count == 1
    assert native.icache_prefetch_cores == {"aic"}
    assert native.ub_static_bytes > 0
    assert native.ub_programmable_bytes > 0
    with lowered.module.context:
        # Generic assembly ignores location metadata and normalizes SSA names.
        assert ir.Module.parse(cli).operation.get_asm(print_generic_op_form=True) == ir.Module.parse(
            native.lowered_mlir
        ).operation.get_asm(print_generic_op_form=True)


@pytest.mark.parametrize("operation", ["signal", "simt", "query", "quiet"])
def test_auto_sync_rejects_communication_in_kernel(isolated_compile_cache, operation):
    @tla.kernel(auto_sync="v0")
    def kernel(word: tla.Tensor, peer: tla.Int32):
        with tla.vector():
            if tla.const_expr(operation == "signal"):
                tla_dist.signal_wait(word, tla_dist.CMP_EQ, 1)
            elif tla.const_expr(operation == "simt"):
                with tla.vec.func(mode="simt", thread_block_dim=32):
                    tla_dist.put_warp(word, word, peer)
            elif tla.const_expr(operation == "query"):
                word[0, 0] = tla_dist.my_pe()
            else:
                tla_dist.quiet(peer, tla_dist.params.UDMARemoteCopyParams())

    word = tla.make_fake_tensor(tla.Int32, (1, 1), (1, 1), layout_tag=tla.arch.RowMajor)
    with pytest.raises(execution.TlaKernelCompileError, match="auto_sync cannot be combined"):
        tla.compile(kernel, word, tla.Int32(1))
