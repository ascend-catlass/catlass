# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Build the AIV and mixed-kernel SHMEM helpers with the active CANN toolchain."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from catlass import bc_compile

from ._rdma import get_rdma_config

_MODES = ("aiv", "mix_aiv")
_STUBS = ("collective", "direct", "mem", "rma")
_TYPES = Path(__file__).with_name("RemoteCopyTypes.inc")
_SHMEM_DIRS = ("include", "src/device", "src/device_simt", "src/host_device")


def _shmem_root() -> Path:
    # A packaged runtime supplies its matching device headers. A source checkout
    # can also compile MTE and UDMA helpers offline without a host runtime.
    spec = find_spec("shmem")
    roots = []
    if spec and spec.origin:
        roots.append(Path(spec.origin).parent)
    source = os.environ.get("CATLASS_DSL_SHMEM_ROOT")
    roots.append(Path(source).expanduser() if source else Path(__file__).resolve().parents[2] / "3rdparty/shmem")
    for root in roots:
        if (root / "include/shmem.h").is_file() and all((root / d).is_dir() for d in _SHMEM_DIRS):
            return root.resolve()
    raise RuntimeError(
        "Missing SHMEM device headers. Install cann-shmem or set CATLASS_DSL_SHMEM_ROOT to the SHMEM source tree."
    )


def _cache_key(cfg: bc_compile.BCConfig, sources: Path, shmem: Path, rdma_flags: tuple[str, ...]) -> str:
    digest = hashlib.sha256()
    for tool in (cfg.toolchain.ccec, cfg.toolchain.llvm_link):
        digest.update(bc_compile._ccec_id(tool).encode() + b"\0")
    for value in (str(cfg.toolchain.ascend_home.resolve()), cfg.cce_arch, str(cfg.catlass_arch), *rdma_flags):
        digest.update(value.encode() + b"\0")

    def add(path: Path, root: Path) -> None:
        digest.update(str(path.relative_to(root)).encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())

    for file in (Path(__file__), Path(bc_compile.__file__), _TYPES):
        add(file, file.parent)
    for name in _STUBS:
        add(sources / "Vector" / f"{name}.cpp", sources)
    for header in ("common.h", "dma_common.h"):
        add(cfg.paths.bc_include / header, cfg.paths.bc_include)
    for header in (
        "catlass/catlass.hpp",
        "catlass/matrix_coord.hpp",
        "catlass/numeric_size.hpp",
    ):
        add(cfg.paths.catlass_include / header, cfg.paths.catlass_include)
    for subdir in ("catlass/arch", "catlass/layout", "tla"):
        for header in sorted((cfg.paths.catlass_include / subdir).rglob("*.hpp")):
            add(header, cfg.paths.catlass_include)
    if (shmem / "version.info").is_file():
        add(shmem / "version.info", shmem)
    for subdir in _SHMEM_DIRS:
        for header in sorted((shmem / subdir).rglob("*.h*")):
            if header.suffix in (".h", ".hpp"):
                add(header, shmem)
    return digest.hexdigest()[:24]


def _build(cfg: bc_compile.BCConfig, sources: Path, shmem: Path, rdma_flags: tuple[str, ...], tmp: Path) -> None:
    common = (
        "-mllvm",
        "-disable-llvm-optzns",
        "-DL2_CACHE_HINT",
        *rdma_flags,
        f"-I{_TYPES.parent}",
        f"-I{shmem / 'include'}",
        f"-I{shmem / 'src'}",
        f"-I{shmem / 'src/device'}",
        f"-I{shmem / 'src/device_simt'}",
    )
    modules = [tmp / f"{name}.bc" for name in _STUBS]
    with ThreadPoolExecutor(max_workers=min(len(_STUBS), os.cpu_count() or 1)) as pool:
        for mode in _MODES:
            # Select hardware synchronization in the MIX headers without
            # transforming the helpers' plain C entry points into mixed kernels.
            flags = common
            if mode == "mix_aiv":
                flags += ("-D__CCE_AICORE_ENABLE_MIX__=1", "-DTLA_DIST_REQUIRE_MIX_SYNC")
            jobs = [
                pool.submit(
                    bc_compile.compile_stub, sources / "Vector" / f"{name}.cpp", output, "aiv", cfg, extra_flags=flags
                )
                for name, output in zip(_STUBS, modules)
            ]
            for job in jobs:
                job.result()
            bc_compile.link_bc(modules, tmp / f"shmem.{mode}.{cfg.cce_arch}.bc", cfg)


def _prepare(cfg: bc_compile.BCConfig) -> Path:
    sources = cfg.paths.bc_stubs.parent / "tla_dist/bc"
    if not sources.is_dir() or not _TYPES.is_file():
        raise RuntimeError("Missing communication BC inputs. Run 'bash build.sh --enable-dist' in python/tla_dsl.")
    shmem = _shmem_root()
    flags = get_rdma_config().compiler_flags()
    directory = cfg.cache_dir / "tla_dist" / _cache_key(cfg, sources, shmem, flags)
    outputs = [directory / f"shmem.{mode}.{cfg.cce_arch}.bc" for mode in _MODES]
    if all(p.is_file() for p in outputs):
        return directory
    # Serialize with both other ranks and the common BC cache cleaner.
    with bc_compile._cache_lock(cfg.cache_dir):
        if all(p.is_file() for p in outputs):
            return directory
        directory.mkdir(parents=True, exist_ok=True)
        print(f"catlass: building SHMEM bitcode in {directory}", file=sys.stderr)
        with TemporaryDirectory(dir=directory) as tmp:
            _build(cfg, sources, shmem, flags, Path(tmp))
            for output in outputs:
                (Path(tmp) / output.name).replace(output)
    return directory


def get_bitcodes() -> dict[str, Path]:
    """Resolve both templates before lowering determines the kernel mode."""
    cfg = bc_compile._resolve_config()
    directory = _prepare(cfg)
    return {
        "aiv": directory / f"shmem.aiv.{cfg.cce_arch}.bc",
        "mix": directory / f"shmem.mix_aiv.{cfg.cce_arch}.bc",
    }


def autobuild_on_import() -> None:
    """Keep the compiler plugin importable off-device, like the compute frontend."""
    try:
        cfg = bc_compile._resolve_config()
    except (OSError, RuntimeError):
        return
    try:
        _prepare(cfg)
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"catlass: SHMEM bitcode prebuild skipped: {exc}", file=sys.stderr)
