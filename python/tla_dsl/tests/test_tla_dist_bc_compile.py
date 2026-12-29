# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise SHMEM device code compilation and cache isolation."""

import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from catlass import bc_compile
from catlass.tla_dist import _bc_compile as shmem
from catlass.tla_dist._rdma import RdmaConfig, get_rdma_config
from catlass.tla_dist._rma_types import REMOTE_COPY_TYPES


def test_device_headers_are_resolved_from_installed_package(tmp_path, monkeypatch):
    package = tmp_path / "package"
    monkeypatch.setattr(shmem, "find_spec", lambda _: SimpleNamespace(origin=package / "__init__.py"))
    for subdir in ("include", "src/device", "src/device_simt", "src/host_device"):
        (package / subdir).mkdir(parents=True)
    (package / "include/shmem.h").touch()
    assert shmem._shmem_root() == package.resolve()


def test_missing_shmem_package_reports_dependency(monkeypatch):
    monkeypatch.setattr(shmem, "find_spec", lambda _: None)
    with pytest.raises(RuntimeError, match="cann-shmem"):
        shmem._shmem_root()


def test_incomplete_shmem_package_reports_dependency(tmp_path, monkeypatch):
    package = tmp_path / "package"
    (package / "include").mkdir(parents=True)
    (package / "include/shmem.h").touch()
    monkeypatch.setattr(shmem, "find_spec", lambda _: SimpleNamespace(origin=package / "__init__.py"))
    with pytest.raises(RuntimeError, match="Missing SHMEM device headers"):
        shmem._shmem_root()


def test_prebuild_without_toolchain_defers_error(monkeypatch):
    monkeypatch.delenv("ASCEND_HOME_PATH", raising=False)
    shmem.autobuild_on_import()
    with pytest.raises(RuntimeError, match="ASCEND_HOME_PATH"):
        shmem.get_bitcodes()


def test_shmem_cache_tracks_build_inputs(tmp_path, monkeypatch):
    cfg = bc_compile._resolve_config()
    sources = tmp_path / "bc"
    shutil.copytree(cfg.paths.bc_stubs.parent / "tla_dist/bc", sources)
    types = tmp_path / "RemoteCopyTypes.inc"
    shutil.copyfile(shmem._TYPES, types)
    monkeypatch.setattr(shmem, "_TYPES", types)
    headers = tmp_path / "shmem"
    (headers / "src/device").mkdir(parents=True)
    configs = (RdmaConfig("NONE"), RdmaConfig("XSCALE"), RdmaConfig("HNS_1825", 0), RdmaConfig("HNS_1825", 1))

    def key(config=cfg, rdma=configs[0]):
        return shmem._cache_key(config, sources, headers, rdma.compiler_flags())

    assert len({key(rdma=rdma) for rdma in configs}) == len(configs)
    assert key(replace(cfg, catlass_arch=cfg.catlass_arch + 1)) != key()
    assert key(replace(cfg, toolchain=replace(cfg.toolchain, llvm_link=tmp_path / "llvm-link"))) != key()
    for path in (
        sources / "Vector/rma.cpp",
        types,
        headers / "version.info",
        headers / "src/device/example.h",
    ):
        before = key()
        path.write_bytes(b"changed")
        assert key() != before, path


def test_missing_device_source_cannot_produce_partial_library(tmp_path):
    cfg = bc_compile._resolve_config()
    sources = tmp_path / "tla_dist/bc"
    shutil.copytree(cfg.paths.bc_stubs.parent / "tla_dist/bc", sources)
    (sources / "Vector/direct.cpp").unlink()
    paths = replace(cfg.paths, bc_stubs=tmp_path / "bc")
    with pytest.raises(FileNotFoundError, match="direct.cpp"):
        shmem._prepare(replace(cfg, paths=paths, cache_dir=tmp_path / "cache"))


def test_aiv_and_mix_use_vector_abi(tmp_path, monkeypatch):
    cfg = bc_compile._resolve_config()
    sources = cfg.paths.bc_stubs.parent / "tla_dist/bc"
    commands = []
    monkeypatch.setattr(subprocess, "run", lambda args, **kwargs: commands.append(args))
    flags = RdmaConfig("HNS_1825", 0).compiler_flags()
    shmem._build(cfg, sources, tmp_path, flags, tmp_path)
    compiled = []
    linked = []
    for args in commands:
        if args[0] == str(cfg.toolchain.ccec):
            compiled.append(args)
            continue
        assert args[0] == str(cfg.toolchain.llvm_link)
        output = Path(args[-1]).name
        linked.append(output)
        assert sorted(Path(p).stem for p in args[1:-2]) == ["collective", "direct", "mem", "rma"]
        assert len(compiled) == 4
        for command in compiled:
            assert set(flags).issubset(command)
            assert "--cce-aicore-arch=dav-c310-vec" in command
            assert ("-D__CCE_AICORE_ENABLE_MIX__=1" in command) == ("mix_aiv" in output)
            assert ("-DTLA_DIST_REQUIRE_MIX_SYNC" in command) == ("mix_aiv" in output)
        compiled.clear()
    assert linked == ["shmem.aiv.c310.bc", "shmem.mix_aiv.c310.bc"]


def test_failure_does_not_publish_partial_bitcode(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CATLASS_DSL_CACHE_DIR", str(tmp_path))

    def fail(cfg, sources, headers, flags, tmp):
        (tmp / "shmem.aiv.c310.bc").touch()
        raise subprocess.CalledProcessError(1, "ccec")

    monkeypatch.setattr(shmem, "_build", fail)
    shmem.autobuild_on_import()
    assert "SHMEM bitcode prebuild skipped" in capsys.readouterr().err
    assert not list(tmp_path.rglob("*.bc"))


def test_missing_mix_output_rebuilds_both_helpers(tmp_path, monkeypatch):
    monkeypatch.setenv("CATLASS_DSL_CACHE_DIR", str(tmp_path))
    calls = []

    def build(cfg, sources, headers, flags, tmp):
        calls.append(tmp)
        for kind in ("aiv", "mix_aiv"):
            (tmp / f"shmem.{kind}.c310.bc").write_text(str(len(calls)))

    monkeypatch.setattr(shmem, "_build", build)
    bitcodes = shmem.get_bitcodes()
    aiv, mix = bitcodes["aiv"], bitcodes["mix"]
    assert len(calls) == 1
    mix.unlink()
    assert shmem.get_bitcodes()["mix"] == mix
    assert mix.read_text() == aiv.read_text() == "2"


def test_first_import_serializes_and_reuses_shmem_bitcode(tmp_path):
    # Isolate the communication cache while keeping the prebuilt compute helpers.
    root = tmp_path / "bc"
    root.mkdir()
    compute = bc_compile._ensure_cache(bc_compile._resolve_config())
    (root / compute.name).symlink_to(compute, target_is_directory=True)
    env = {**os.environ, "CATLASS_DSL_CACHE_DIR": str(tmp_path)}
    script = """
import sys
from catlass import tla
assert 'catlass.tla_dist' not in sys.modules
assert 'shmem' not in sys.modules
from catlass import tla_dist
"""

    def run():
        return subprocess.run(
            [sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True
        ).stderr

    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(run) for _ in range(2)]
        log = "".join(job.result() for job in jobs)
    assert log.count("building SHMEM bitcode") == 1, log
    outputs = sorted((root / "tla_dist").glob("*/*.bc"))
    assert [p.name for p in outputs] == ["shmem.aiv.c310.bc", "shmem.mix_aiv.c310.bc"], log
    stamps = [p.stat().st_mtime_ns for p in outputs]
    assert "building SHMEM bitcode" not in run()
    assert stamps == [p.stat().st_mtime_ns for p in outputs]


@pytest.mark.parametrize(("kind", "core"), [("aiv", "aiv"), ("mix", "mix_aiv")])
def test_device_entry_points(kind, core):
    bitcode = shmem.get_bitcodes()[kind]
    assert bitcode.name == f"shmem.{core}.c310.bc"
    assert bitcode.stat().st_size
    if not shutil.which("llvm-nm"):
        pytest.skip("llvm-nm is needed to inspect device exports")
    listing = subprocess.check_output(["llvm-nm", "--defined-only", "-j", bitcode], text=True)
    symbols = set(listing.splitlines())
    assert {
        "tla_dist_auto_barrier_all",
        "tla_dist_signal_op",
        "shmem_ptr_addr",
        "shmem_udma_has_credit",
        "dist_simt_p_float",
    } <= symbols
    rdma_enabled = get_rdma_config().backend != "NONE"
    assert ("tla_dist_rdma_sync_all" in symbols) == rdma_enabled
    for mlir, device in REMOTE_COPY_TYPES.items():
        suffix = "" if mlir == "f32" else "_" + device
        for direction in ("get", "put"):
            assert f"_mlir_ciface_shmem_remote_{direction}_gm_row_major_to_gm_row_major_{device}" in symbols
        assert f"_mlir_ciface_shmem_udma_put_submit_ro_fence{suffix}" in symbols
        assert (f"_mlir_ciface_shmem_rdma_get{suffix}" in symbols) == rdma_enabled
