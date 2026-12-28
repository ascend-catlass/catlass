from __future__ import annotations

import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

from catlass import bc_compile


@pytest.fixture
def helper_sources():
    return {
        "Cube": (
            "printf",
            "mmad",
            "debug_tunnel",
            "dma",
            "print_tensor",
            "loadimg2local",
            "system_counter",
        ),
        "Vector": (
            "arange_reg",
            "gather_block",
            "vdiv",
            "printf",
            "dma",
            "print_tensor",
            "vf_print",
            "data_sync_barrier_ub",
            "sub_abs",
            "axpy",
            "lowp_cast",
            "mul_inplace_add",
            "muls_cast",
            "pack_reg",
            "system_counter",
            "log",
            "log_bases",
            "simt_log_bases",
            "simt_log1p",
            "simt_math",
            "simt_fma",
            "simt_rem",
            "simt_rsqrt",
            "basic_arithmetic",
            "load",
            "store",
            "vec_b64_2xvl",
        ),
        # Shared core-agnostic stubs, compiled once per core type and linked
        # into both meta-op bitcodes (see bc_compile._SHARED_SUBDIRS).
        "Scalar": ("atomic", "data_sync_barrier", "nop", "program_counter", "scalar_bit_op", "store_bypass_dcache", "trace"),
    }


@pytest.fixture
def helper_config(tmp_path: Path, helper_sources):
    source_root = tmp_path / "stubs"
    for subdir, names in helper_sources.items():
        directory = source_root / subdir
        directory.mkdir(parents=True)
        for name in names:
            (directory / f"{name}.cpp").write_text(name)
    (source_root / "print_scalar.h").write_text("scalar print helper")
    ccec = tmp_path / "ccec"
    ccec.write_bytes(b"test compiler")
    return bc_compile.BCConfig(
        paths=bc_compile.BCPaths(source_root, tmp_path, source_root),
        toolchain=bc_compile.BCToolchain(ccec, tmp_path / "llvm-link", tmp_path),
        cce_arch="c310",
        catlass_arch=3510,
        cache_dir=tmp_path / "bc",
    )


@pytest.fixture
def helper_build(helper_config, monkeypatch):
    cfg = helper_config
    compiled = []

    def compile_stub(cpp, output, core_type, config):
        compiled.append((core_type, cpp.stem))
        output.write_text(cpp.stem + "\n")

    def link_bc(inputs, output, config):
        output.write_text("".join(path.read_text() for path in inputs))

    monkeypatch.setattr(bc_compile, "compile_stub", compile_stub)
    monkeypatch.setattr(bc_compile, "link_bc", link_bc)
    monkeypatch.setattr(bc_compile, "_resolve_paths", lambda: cfg.paths)
    monkeypatch.setattr(bc_compile, "_resolve_toolchain", lambda *args: cfg.toolchain)
    monkeypatch.setattr(bc_compile, "_resolve_cache_dir", lambda: cfg.cache_dir)
    return cfg, compiled


def test_build_variants_preserves_print_order_and_compiles_components_once(
    helper_build,
    helper_sources,
):
    cfg, compiled = helper_build
    cache = bc_compile.init()

    # Link order follows the combined sorted glob: Cube/ < Scalar/ but
    # Scalar/ < Vector/, so the shared stubs land last for aic, first for aiv.
    shared = "atomic\ndata_sync_barrier\nnop\nprogram_counter\nscalar_bit_op\nstore_bypass_dcache\ntrace\n"
    vector = sorted(helper_sources["Vector"])
    print_only = {"print_tensor", "printf", "vf_print"}
    assert (cache / "meta_op.aic.c310.bc").read_text() == ("dma\nloadimg2local\nmmad\nsystem_counter\n" + shared)
    assert (cache / "meta_op.aiv.c310.bc").read_text() == (
        shared + "".join(f"{name}\n" for name in vector if name not in print_only)
    )
    assert (cache / "meta_op.aic.print.c310.bc").read_text() == (
        "debug_tunnel\ndma\nloadimg2local\nmmad\nprint_tensor\nprintf\nsystem_counter\n" + shared
    )
    assert (cache / "meta_op.aiv.print.c310.bc").read_text() == (shared + "".join(f"{name}\n" for name in vector))
    compiled_once = len(set(compiled))
    assert len(compiled) == compiled_once
    # The shared scalar stubs are compiled once per core type, not per variant;
    # the ub helper is AIV-only (same-name-different-body hazard, see
    # bc/Vector/data_sync_barrier_ub.cpp).
    assert {core for core, stem in compiled if stem == "data_sync_barrier"} == {
        "aic",
        "aiv",
    }
    assert {core for core, stem in compiled if stem == "data_sync_barrier_ub"} == {
        "aiv",
    }
    manifest = json.loads((cache / "manifest.json").read_text())
    assert {item["name"] for item in manifest["bc_files"]} == {path.name for path in cache.glob("*.bc")}

    # Both aggregates reuse their existing outputs during an ordinary rebuild.
    bc_compile.init()
    assert len(compiled) == compiled_once


@pytest.mark.parametrize(
    "relative_path",
    [
        "Cube/dma.cpp",
        "Cube/loadimg2local.cpp",
        "Cube/print_tensor.cpp",
        "Scalar/atomic.cpp",
        "Scalar/nop.cpp",
        "Scalar/program_counter.cpp",
        "Scalar/scalar_bit_op.cpp",
        "Scalar/store_bypass_dcache.cpp",
        "Scalar/trace.cpp",
        "Vector/system_counter.cpp",
        "Vector/simt_math.cpp",
        "Vector/simt_fma.cpp",
        "Vector/simt_rem.cpp",
        "Vector/sub_abs.cpp",
        "Vector/axpy.cpp",
        "Vector/gather_block.cpp",
        "Vector/mul_inplace_add.cpp",
        "Vector/muls_cast.cpp",
        "Vector/simt_log1p.cpp",
        "Vector/simt_rsqrt.cpp",
        "Vector/basic_arithmetic.cpp",
        "Vector/load.cpp",
        "Vector/store.cpp",
        "Vector/log_bases.cpp",
        "Vector/simt_log_bases.cpp",
        "Vector/pack_reg.cpp",
        "Vector/vec_b64_2xvl.cpp",
        "Vector/printf.cpp",
        "print_scalar.h",
    ],
)
def test_helper_edit_invalidates_helper_cache(helper_build, relative_path):
    cfg, compiled = helper_build
    first = bc_compile.init()
    compiled_once = len(compiled)
    source = cfg.paths.bc_stubs / relative_path
    source.write_text("changed helper implementation")
    second = bc_compile.init()
    assert first != second
    assert len(compiled) == 2 * compiled_once
    assert (second / "meta_op.aic.c310.bc").is_file()
    assert (second / "meta_op.aiv.c310.bc").is_file()


@pytest.mark.parametrize("source", ["simt_fma.cpp", "simt_log_bases.cpp", "simt_rem.cpp"])
@pytest.mark.parametrize("has_header", [False, True])
def test_simt_asc_include_paths(helper_config, tmp_path, source, has_header):
    asc = helper_config.toolchain.ascend_home / "asc"
    headers = asc / "include" / "simt_api"
    headers.mkdir(parents=True)
    if has_header:
        (headers / "asc_fp16.h").touch()
        (headers / "asc_bf16.h").touch()

    cpp = helper_config.paths.bc_stubs / "Vector" / source
    with patch.object(bc_compile.subprocess, "run") as run:
        bc_compile.compile_stub(cpp, tmp_path / "out.bc", "aiv", helper_config)
    run.assert_called_once()
    args = run.call_args.args[0]
    extra = [f"-I{asc / 'include'}", f"-I{asc}"]
    if has_header and source != "simt_rem.cpp":
        # Keep the SDK's existing header search order ahead of the fallback.
        default = f"-I{helper_config.toolchain.ascend_home}/compiler/tikcpp/tikcfw/interface"
        assert args.index(default) < args.index(extra[0]) < args.index(extra[1])
    else:
        assert not set(extra).intersection(args)


@pytest.mark.parametrize("source, defer", [("simt_rem.cpp", True), ("simt_fma.cpp", False)])
def test_simt_math_compile_flags(helper_config, tmp_path, source, defer):
    cpp = helper_config.paths.bc_stubs / "Vector" / source
    with patch.object(bc_compile.subprocess, "run") as run:
        bc_compile.compile_stub(cpp, tmp_path / "out.bc", "aiv", helper_config)
    run.assert_called_once()
    args = run.call_args.args[0]
    flag = "-disable-llvm-passes"
    if defer:
        assert args.count(flag) == 1
        index = args.index(flag)
        assert index > 0 and args[index - 1] == "-Xclang"
    else:
        assert flag not in args


def test_simt_rem_compile_revision_invalidates_helper_cache(helper_build, monkeypatch):
    _, compiled = helper_build
    first = bc_compile.init()
    compiled.clear()
    monkeypatch.setattr(bc_compile, "_SIMT_REM_COMPILE_REVISION", "simt-rem-test-revision")
    second = bc_compile.init()
    assert first != second
    assert ("aiv", "simt_rem") in compiled

    compiled.clear()
    assert bc_compile.init() == second
    assert not compiled


@pytest.mark.parametrize("variant", ["normal", "print"])
@pytest.mark.parametrize("mode,cores", [("aic", ["aic"]), ("aiv", ["aiv"]), ("mix", ["aic", "aiv"])])
def test_variant_lookup_selects_expected_cores_in_order(helper_build, variant, mode, cores):
    cache = bc_compile.init()
    suffix = ".print" if variant == "print" else ""

    actual = bc_compile.get_bc_paths(mode, variant=variant, bc_dir=cache)

    assert actual.split(",") == [str(cache / f"meta_op.{core}{suffix}.c310.bc") for core in cores]


def test_default_variant_is_print_and_unknown_variant_is_rejected(helper_build):
    cache = bc_compile.init()

    assert Path(bc_compile.get_bc_paths("aic", bc_dir=cache)).name == ("meta_op.aic.print.c310.bc")
    with pytest.raises(ValueError, match="Unknown BC aggregate variant"):
        bc_compile.get_bc_paths("aic", variant="unknown", bc_dir=cache)


@pytest.mark.parametrize("filename", ["meta_op.aic.c310.bc", "meta_op.aiv.print.c310.bc"])
def test_check_bc_requires_both_variants(helper_build, filename):
    cache = bc_compile.init()
    bc_compile.check_bc(bc_dir=cache)
    (cache / filename).unlink()

    with pytest.raises(RuntimeError, match=filename.replace(".", r"\.")):
        bc_compile.check_bc(bc_dir=cache)


def test_force_rebuild_replaces_legacy_aggregate_without_removing_kernel_cache(helper_build, monkeypatch):
    cfg, compiled = helper_build
    cache = bc_compile.init()
    legacy_aggregate = cache / "meta_op.aic.c310.bc"
    legacy_aggregate.write_bytes((cache / "meta_op.aic.print.c310.bc").read_bytes())
    (cache / "stale_component.aic.c310.bc").write_text("stale")
    kernel_dir = cfg.cache_dir.parent / "kernel-key"
    kernel_dir.mkdir()
    kernel_binary = kernel_dir / "kernel.o"
    kernel_binary.write_bytes(b"existing compiled kernel")
    compiled_once = set(compiled)
    compiled.clear()
    monkeypatch.setattr(sys, "argv", ["bc_compile", "--force"])

    bc_compile.main()

    assert (
        legacy_aggregate.read_text()
        == "dma\nloadimg2local\nmmad\nsystem_counter\natomic\ndata_sync_barrier\nnop\nprogram_counter\nscalar_bit_op\nstore_bypass_dcache\ntrace\n"
    )
    assert (cache / "meta_op.aic.print.c310.bc").read_text().startswith("debug_tunnel\ndma\nloadimg2local\n")
    assert not (cache / "stale_component.aic.c310.bc").exists()
    assert kernel_binary.read_bytes() == b"existing compiled kernel"
    assert set(compiled) == compiled_once
    assert len(compiled) == len(compiled_once)
    bc_compile.check_bc(bc_dir=cache)
