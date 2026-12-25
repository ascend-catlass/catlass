from __future__ import annotations

from dataclasses import dataclass, make_dataclass, replace
from enum import IntEnum
from typing import NamedTuple
from pathlib import Path
import importlib.util
import json
import math
import os
import re
import struct
import sys
import types

import pytest


tla = pytest.importorskip("catlass.tla", exc_type=ImportError)
execution = pytest.importorskip("catlass.execution", exc_type=ImportError)
base_dsl_mod = pytest.importorskip("catlass.base_dsl", exc_type=ImportError)
compiler_bridge = pytest.importorskip("catlass.compiler_bridge", exc_type=ImportError)
ascend_runtime = pytest.importorskip(
    "catlass.base_dsl.runtime.ascend", exc_type=ImportError
)
jit_executor_mod = pytest.importorskip(
    "catlass.base_dsl.jit_executor", exc_type=ImportError
)


from catlass import file_lock as file_lock_mod
from catlass.base_dsl.runtime.argument_tree import ArgumentTreeError
from catlass.base_dsl.runtime.print_config import _PrintLaunchConfig
from catlass.tla.runtime import make_fake_tensor
from catlass.compiler_metadata import KernelRuntimeMetadata, PrintTensorMetadata


_EXAMPLES_DIR = Path(__file__).resolve().parents[3] / "examples" / "python" / "tla_dsl"


def _load_debug_print_example(*, mixed: bool = False):
    fake_catlass = types.ModuleType("catlass")
    fake_catlass.kernel = lambda function: function
    if mixed:
        fake_catlass.Int32 = int
        fake_catlass.Float32 = float
    previous = sys.modules.get("catlass")
    sys.modules["catlass"] = fake_catlass
    example_dir = _EXAMPLES_DIR / "dsl_tutorials/debug_print"
    previous_debug_print = sys.modules.get("debug_print")
    try:
        if mixed:
            dependency_path = example_dir / "debug_print.py"
            dependency_spec = importlib.util.spec_from_file_location(
                "debug_print", dependency_path
            )
            assert dependency_spec and dependency_spec.loader
            dependency = importlib.util.module_from_spec(dependency_spec)
            sys.modules["debug_print"] = dependency
            dependency_spec.loader.exec_module(dependency)
        filename = "debug_print_mixed.py" if mixed else "debug_print.py"
        path = example_dir / filename
        spec = importlib.util.spec_from_file_location(f"{path.stem}_example", path)
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        if mixed:
            if previous_debug_print is None:
                del sys.modules["debug_print"]
            else:
                sys.modules["debug_print"] = previous_debug_print
        if previous is None:
            del sys.modules["catlass"]
        else:
            sys.modules["catlass"] = previous


def _load_print_tensor_example():
    fake_catlass = types.ModuleType("catlass")
    fake_catlass.kernel = lambda function: function
    fake_catlass.jit = lambda function: function
    fake_catlass.TlaExecutionError = execution.TlaExecutionError
    previous = sys.modules.get("catlass")
    sys.modules["catlass"] = fake_catlass
    try:
        path = _EXAMPLES_DIR / "dsl_tutorials/print_tensor/print_tensor.py"
        spec = importlib.util.spec_from_file_location("print_tensor_example", path)
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        if previous is None:
            del sys.modules["catlass"]
        else:
            sys.modules["catlass"] = previous


def _load_basic_mixed_example():
    fake_catlass = types.ModuleType("catlass")
    fake_catlass.kernel = lambda function: function
    fake_catlass.TlaExecutionError = execution.TlaExecutionError
    previous = sys.modules.get("catlass")
    sys.modules["catlass"] = fake_catlass
    try:
        path = _EXAMPLES_DIR / "tla/kernel/matmul/basic_mixed/basic_mixed.py"
        spec = importlib.util.spec_from_file_location("basic_mixed_example", path)
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        if previous is None:
            del sys.modules["catlass"]
        else:
            sys.modules["catlass"] = previous


def test_basic_mixed_output_accepts_unordered_distinct_subblocks() -> None:
    example = _load_basic_mixed_example()
    values = ", ".join(["3.0"] * 16)
    records = [
        "tla.print dtype=float32 position=UB subblock=1 "
        f"shape=[16,32] count=16 values=[{values}]",
        "tla.print dtype=float32 position=UB subblock=0 "
        f"shape=[16,32] count=16 values=[{values}]",
    ]

    assert example._verify_mixed_print_output("\n".join(records)) == records


def test_basic_mixed_output_rejects_duplicate_subblock() -> None:
    example = _load_basic_mixed_example()
    values = ", ".join(["3.0"] * 16)
    record = (
        "tla.print dtype=float32 position=UB subblock=0 "
        f"shape=[16,32] count=16 values=[{values}]"
    )

    with pytest.raises(execution.TlaExecutionError, match="duplicate subblock=0"):
        example._verify_mixed_print_output("\n".join((record, record)))


def test_print_tensor_output_verifies_and_formats_canonical_record() -> None:
    example = _load_print_tensor_example()
    stable = example._format_record(example.EXPECTED_VALUES)

    assert example._verify_public_output(stable) == (
        "tla.print dtype=float32 subblock=0 shape=[8,4] count=16 "
        "values=[0.0, -0.0, 1.0, -2.5, nan, inf, -inf, 3.25, "
        "0.0, -0.0, 1.0, -2.5, nan, inf, -inf, 3.25]"
    )


def test_print_tensor_output_formats_ub_physical_copy_shape() -> None:
    example = _load_print_tensor_example()
    values = [float(value) for value in range(16)]
    stable = example._format_record(values, shape=example.UB_SHAPE)

    assert example.UB_SHAPE == (4, 8)
    assert math.prod(example.UB_SHAPE) == 32
    assert example._verify_public_output(
        stable, values=values, shape=example.UB_SHAPE
    ) == (
        "tla.print dtype=float32 subblock=0 shape=[4,8] count=16 "
        "values=[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, "
        "9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0]"
    )


@pytest.mark.parametrize(
    ("case", "kernel_name"),
    (
        ("base", "print_tensor_ub_base_kernel"),
        ("aligned-offset", "print_tensor_ub_aligned_offset_kernel"),
        ("dynamic", "print_tensor_ub_dynamic_kernel"),
    ),
)
def test_print_tensor_example_selects_ub_kernel(case, kernel_name) -> None:
    example = _load_print_tensor_example()
    args = types.SimpleNamespace(storage="ub", case=case, calls=1)

    assert example._kernel(args).fn.__name__ == kernel_name


def _empty_mlir_module():
    from catlass._mlir import ir
    from catlass._tla_type_bridge import load_tla_dialect

    with ir.Context() as context:
        load_tla_dialect(context)
        context.allow_unregistered_dialects = True
        return ir.Module.parse("module {}")


def test_hivmc_stamp_attrs_uses_aic_print_tensor_helper(require_bc) -> None:
    # BC is compiled by the require_bc fixture into tests/.cache (see conftest.py).
    template_bc = execution._get_bc_paths("aic")
    metadata = KernelRuntimeMetadata(
        "kernel", kernel_mode="aic", uses_tensor_print=True, print_helper_core="aic"
    )

    assert execution._hivmc_stamp_attrs(metadata, template_bc) == [
        ("hivm.aic_bitcode", template_bc)
    ]
    assert Path(template_bc).name == "meta_op.aic.print.c310.bc"


def test_hivmc_stamp_attrs_rejects_outdated_print_tensor_aggregate(
    require_bc, tmp_path
) -> None:
    template_bc = Path(execution._get_bc_paths("aiv"))
    stale_aggregate = tmp_path / "meta_op.aiv.print.c310.bc"
    stale_aggregate.write_bytes(
        template_bc.read_bytes().replace(execution._PRINT_TENSOR_HELPER_ABI_MARKER, b"")
    )
    metadata = KernelRuntimeMetadata(
        "kernel", kernel_mode="aiv", uses_tensor_print=True, print_helper_core="aiv"
    )

    with pytest.raises(execution.TlaRuntimeUnavailableError, match="ABI marker"):
        execution._hivmc_stamp_attrs(metadata, str(stale_aggregate))


def test_hivmc_stamp_attrs_uses_mixed_split_helpers(require_bc) -> None:
    template_bc = execution._get_bc_paths("mix")
    metadata = KernelRuntimeMetadata(
        "kernel", kernel_mode="mix", uses_tensor_print=True, print_helper_core="both"
    )

    attrs = execution._hivmc_stamp_attrs(metadata, template_bc)

    assert [name for name, _ in attrs] == ["hivm.aic_bitcode", "hivm.aiv_bitcode"]
    assert [Path(path).name for _, path in attrs] == [
        "meta_op.aic.print.c310.bc",
        "meta_op.aiv.print.c310.bc",
    ]


def test_debug_print_output_accepts_unordered_f32_records_from_distinct_blocks() -> (
    None
):
    example = _load_debug_print_example()

    example._verify_debug_output(
        "\n".join(
            (
                "TLA printf: core=0 block=3 [AIC Block 0/1] v=1.250000",
                "TLA printf: core=1 block=1 [AIV Block 0/1] v=1.250000",
                "TLA printf: core=0 block=0 [AIC Block 0/1] v=1.250000",
                "TLA printf: core=1 block=2 [AIV Block 0/1] v=1.250000",
            )
        ),
        dtype="f32",
        expected_value="1.250000",
        expect_count=4,
    )


def test_debug_print_output_ignores_cann_diagnostic_records() -> None:
    example = _load_debug_print_example()

    example._verify_debug_output(
        "\n".join(
            (
                "TLA printf: core=0 block=0 [WARNING]: CANN TimeStamp is invalid",
                "TLA printf: core=0 block=0 [AIC Block 0/1] x=-128",
            )
        ),
        dtype="i8",
        expected_value="-128",
        expect_count=1,
    )


def test_debug_print_output_rejects_unexpected_scalar_records() -> None:
    example = _load_debug_print_example()

    with pytest.raises(RuntimeError):
        example._verify_debug_output(
            "\n".join(
                (
                    "TLA printf: core=0 block=0 [AIC Block 0/1] x=-128",
                    "TLA printf: core=0 block=0 [AIC Block 0/1] x=127",
                )
            ),
            dtype="i8",
            expected_value="-128",
            expect_count=1,
        )


def test_debug_print_output_rejects_duplicate_multiblock_records() -> None:
    example = _load_debug_print_example()

    with pytest.raises(RuntimeError, match="distinct blocks"):
        example._verify_debug_output(
            "\n".join(
                "TLA printf: core=0 block=0 [AIC Block 0/1] v=1.250000"
                for _ in range(4)
            ),
            dtype="f32",
            expected_value="1.250000",
            expect_count=4,
        )


def test_debug_print_example_exposes_full_scalar_matrix() -> None:
    example = _load_debug_print_example()

    assert tuple(example.DTYPE_SPECS) == (
        "i8",
        "i16",
        "i32",
        "u8",
        "u16",
        "u32",
        "f16",
        "f32",
    )
    assert example._parser().parse_args(["--all-dtypes"]).all_dtypes is True
    assert {
        token: (
            spec.parser,
            spec.value,
            spec.expected,
        )
        for token, spec in example.DTYPE_SPECS.items()
    } == {
        "i8": ("signed8", -128, "-128"),
        "i16": ("signed16", -32768, "-32768"),
        "i32": ("signed32", -37, "-37"),
        "u8": ("unsigned8", 255, "255"),
        "u16": ("unsigned16", 65535, "65535"),
        "u32": ("unsigned32", 4294967295, "4294967295"),
        "f16": ("float16", 1.25, "1.250000"),
        "f32": ("float32", 1.25, "1.250000"),
    }


def test_debug_print_expression_matrix_excludes_unsigned_arithmetic() -> None:
    example = _load_debug_print_example()
    args = example._parser().parse_args(["--all-dtypes", "--expression"])

    assert tuple(example.EXPRESSION_DTYPES) == ("i8", "i16", "i32", "f16", "f32")
    assert dict(example.EXPRESSION_SPECS) == {
        "i8": (-37, 5, "-32"),
        "i16": (-30000, 123, "-29877"),
        "i32": (-37, 5, "-32"),
        "f16": (1.25, 0.75, "2.000000"),
        "f32": (1.25, 0.75, "2.000000"),
    }
    assert [dtype for dtype, _, _ in example._selected_cases(args)] == list(
        example.EXPRESSION_DTYPES
    )


@pytest.mark.parametrize("dtype", ("u8", "u16", "u32"))
def test_debug_print_expression_rejects_unsigned_arithmetic(dtype: str) -> None:
    example = _load_debug_print_example()
    args = example._parser().parse_args(["--dtype", dtype, "--expression"])

    with pytest.raises(
        ValueError,
        match=rf"--expression does not support {dtype}; expected one of "
        r"i8, i16, i32, f16, f32",
    ):
        example._kernel(args)


@pytest.mark.parametrize(
    ("dtype", "expected_value", "line"),
    (
        ("i8", "-128", "TLA printf: core=0 block=0 [AIC Block 0/1] x=-128"),
        ("i16", "-32768", "TLA printf: core=0 block=0 [AIC Block 0/1] x=-32768"),
        ("i32", "-37", "TLA printf: core=0 block=0 [AIC Block 0/1] x=-37"),
        ("u8", "255", "TLA printf: core=0 block=0 [AIC Block 0/1] x=255"),
        ("u16", "65535", "TLA printf: core=0 block=0 [AIC Block 0/1] x=65535"),
        (
            "u32",
            "4294967295",
            "TLA printf: core=0 block=0 [AIC Block 0/1] x=4294967295",
        ),
        ("f16", "1.250000", "TLA printf: core=0 block=0 [AIC Block 0/1] v=1.250000"),
        ("f32", "1.250000", "TLA printf: core=0 block=0 [AIC Block 0/1] v=1.250000"),
    ),
)
def test_debug_print_output_accepts_full_scalar_matrix(
    dtype: str, expected_value: str, line: str
) -> None:
    example = _load_debug_print_example()

    example._verify_debug_output(
        line, dtype=dtype, expected_value=expected_value, expect_count=1
    )


@pytest.mark.parametrize(
    ("print_region", "output"),
    (
        ("cube", "TLA printf: core=0 block=0 [AIC Block 0/1] x=-37"),
        (
            "vector",
            "\n".join(
                (
                    "TLA printf: core=1 block=0 [AIV Block 0/1] v=1.250000",
                    "TLA printf: core=2 block=0 [AIV Block 0/1] v=1.250000",
                )
            ),
        ),
        (
            "both",
            "\n".join(
                (
                    "TLA printf: core=1 block=0 [AIV Block 0/1] v=1.250000",
                    "TLA printf: core=2 block=0 [AIV Block 0/1] v=1.250000",
                    "TLA printf: core=0 block=0 [AIC Block 0/1] x=-37",
                )
            ),
        ),
    ),
)
def test_debug_print_mixed_output_accepts_requested_region(
    print_region: str, output: str
) -> None:
    example = _load_debug_print_example(mixed=True)

    example._verify_mixed_debug_output(output, print_region=print_region)


def test_debug_print_mixed_output_ignores_cann_diagnostic_records() -> None:
    example = _load_debug_print_example(mixed=True)

    example._verify_mixed_debug_output(
        "\n".join(
            (
                "TLA printf: core=0 block=0 [WARNING]: CANN TimeStamp is invalid",
                "TLA printf: core=0 block=0 [AIC Block 0/1] x=-37",
            )
        ),
        print_region="cube",
    )


@pytest.mark.parametrize(
    ("print_region", "expected_kernel"),
    (
        ("cube", "debug_print_mixed_cube_kernel"),
        ("vector", "debug_print_mixed_vector_kernel"),
        ("both", "debug_print_mixed_both_kernel"),
    ),
)
def test_debug_print_mixed_selects_fixed_region_kernel(
    print_region: str, expected_kernel: str
) -> None:
    example = _load_debug_print_example(mixed=True)
    args = example._parser().parse_args(["--print-region", print_region])

    assert example._kernel(args).fn.__name__ == expected_kernel


def test_debug_print_mixed_defaults_to_both_regions() -> None:
    example = _load_debug_print_example(mixed=True)

    assert example._parser().parse_args([]).print_region == "both"


def test_debug_print_mixed_exposes_full_scalar_matrix() -> None:
    example = _load_debug_print_example(mixed=True)

    assert example._parser().parse_args(["--all-dtypes"]).all_dtypes is True
    assert tuple(example.DTYPE_SPECS) == (
        "i8",
        "i16",
        "i32",
        "u8",
        "u16",
        "u32",
        "f16",
        "f32",
    )


@pytest.mark.parametrize(
    ("print_region", "dtype", "expected_value", "output"),
    (
        (
            "cube",
            "u32",
            "4294967295",
            "TLA printf: core=0 block=0 [AIC Block 0/1] x=4294967295",
        ),
        (
            "vector",
            "i8",
            "-128",
            "\n".join(
                (
                    "TLA printf: core=1 block=0 [AIV Block 0/1] x=-128",
                    "TLA printf: core=2 block=0 [AIV Block 0/1] x=-128",
                )
            ),
        ),
        (
            "both",
            "f16",
            "1.250000",
            "\n".join(
                (
                    "TLA printf: core=1 block=0 [AIV Block 0/1] v=1.250000",
                    "TLA printf: core=2 block=0 [AIV Block 0/1] v=1.250000",
                    "TLA printf: core=0 block=0 [AIC Block 0/1] v=1.250000",
                )
            ),
        ),
    ),
)
def test_debug_print_mixed_output_accepts_typed_matrix(
    print_region: str, dtype: str, expected_value: str, output: str
) -> None:
    example = _load_debug_print_example(mixed=True)

    example._verify_mixed_debug_output(
        output,
        print_region=print_region,
        dtype=dtype,
        expected_value=expected_value,
    )


@pytest.mark.parametrize(
    ("print_region", "output"),
    (
        (
            "vector",
            "\n".join(
                (
                    "TLA printf: core=1 block=0 [AIV Block 0/1] v=1.250000",
                    "TLA printf: core=1 block=0 [AIV Block 0/1] v=1.250000",
                )
            ),
        ),
        (
            "vector",
            "\n".join(
                (
                    "TLA printf: core=1 block=0 [AIV Block 0/1] v=1.250000",
                    "TLA printf: core=2 block=1 [AIV Block 0/1] v=1.250000",
                )
            ),
        ),
        ("cube", "\n".join(("TLA printf: core=0 block=0 [AIC Block 0/1] x=-36",))),
        (
            "both",
            "\n".join(
                (
                    "TLA printf: core=1 block=0 [AIV Block 0/1] v=1.250000",
                    "TLA printf: core=2 block=0 [AIV Block 0/1] v=1.250000",
                )
            ),
        ),
    ),
    ids=[
        "duplicate-vector-core",
        "wrong-vector-block",
        "wrong-cube-value",
        "missing-both-cube",
    ],
)
def test_debug_print_mixed_output_rejects_invalid_native_frames(
    print_region: str, output: str
) -> None:
    example = _load_debug_print_example(mixed=True)

    with pytest.raises(RuntimeError, match="expected"):
        example._verify_mixed_debug_output(output, print_region=print_region)


@pytest.mark.parametrize(
    ("dtype", "expected_value", "line"),
    (
        ("i32", "-37", "TLA printf: core=0 block=0 [AIC Block 0/1] x=-37"),
        ("f32", "1.250000", "TLA printf: core=0 block=0 [AIC Block 0/1] v=1.250000"),
    ),
)
def test_debug_print_aic_output_uses_scalar_frame(
    dtype: str, expected_value: str, line: str
) -> None:
    example = _load_debug_print_example()

    example._verify_debug_output(
        line, dtype=dtype, expected_value=expected_value, expect_count=1
    )


class _FakeLowered:
    def __init__(
        self,
        text: str,
        module: object | None = None,
        argument_trees: tuple[object | None, ...] = (),
    ) -> None:
        self.module = module
        self.extern_compile_specs = ()
        self._text = text
        self.entrypoint = (
            "aggregate_kernel" if "aggregate_kernel" in text else "zero_arg_kernel"
        )
        self.argument_trees = argument_trees

    def asm(self, *, generic: bool = False) -> str:
        del generic
        return self._text


def _zero_arg_kernel() -> None:
    pass


def _zero_arg_kernel_abi() -> compiler_bridge.KernelAbiLayout:
    return compiler_bridge.KernelAbiLayout(
        schema_version=3,
        entrypoint="zero_arg_kernel",
        total_size=0,
        arguments=(),
    )


@tla.kernel
def _zero_arg_tla_kernel() -> None:
    pass


def test_public_compile_dry_run_invokes_typed_bridge_and_inprocess_hivmc(
    monkeypatch, tmp_path
) -> None:
    tlair_mlir = "module {\n  tla.func @zero_arg_kernel() { tla.return }\n}"
    lowered_module = object()
    bridge_path = tmp_path / "_tla_type_bridge_native.so"
    template_bc = tmp_path / "bc" / "meta_op.aiv.c310.bc"
    bridge_path.write_text("")
    template_bc.parent.mkdir(parents=True)
    template_bc.write_bytes(b"bc")

    def fake_lower(
        self, fn, *, kind, options, generic=False, type_args=None, location=None
    ):
        del self, fn, options, type_args, location
        assert kind == "kernel"
        assert generic is False
        return _FakeLowered(tlair_mlir, module=lowered_module)

    monkeypatch.setattr(base_dsl_mod.BaseDSL, "_lower", fake_lower)
    monkeypatch.setattr(execution, "resolve_bridge_extension_path", lambda: bridge_path)
    monkeypatch.setattr(execution, "_tool_version", lambda _x: "test-version")
    monkeypatch.setattr(
        execution,
        "lower_tlair_module_to_mlir",
        lambda module, **_kwargs: compiler_bridge.TlaLoweringResult(
            "module { func.func @zero_arg_kernel() }\n",
            kernel_abi=_zero_arg_kernel_abi(),
            runtime_metadata=KernelRuntimeMetadata("zero_arg_kernel"),
        ),
    )
    helper_lookups = []

    def get_helper_paths(scope, *, variant):
        helper_lookups.append((scope, variant))
        return str(template_bc.resolve())

    monkeypatch.setattr(execution, "_get_bc_paths", get_helper_paths)

    recorded: list[dict[str, object]] = []
    compiled_inputs: list[str] = []

    def fake_compile(mlir_text, *, output_path, **kwargs):
        compiled_inputs.append(mlir_text)
        recorded.append({"output_path": output_path, **kwargs})
        Path(output_path).write_bytes(b"obj")
        return compiler_bridge.KernelCompileResult(
            output_path=Path(output_path), compiler_output=""
        )

    monkeypatch.setattr(execution, "compile_module_to_kernel", fake_compile)
    monkeypatch.setenv("CATLASS_DSL_CACHE", "0")
    monkeypatch.setenv("CATLASS_DSL_CACHE_DIR", str(tmp_path / "cache"))
    compiled = tla.compile(
        _zero_arg_tla_kernel,
        options="--npu-arch 3510",
    )

    assert compiled.artifacts.compiler_bridge_path == bridge_path
    assert compiled.artifacts.LLVM == "module { func.func @zero_arg_kernel() }\n"
    assert compiled.jit_module.print_config.uses_tensor_print is False
    assert compiled.jit_module.print_config.uses_scalar_print is False
    assert compiled.jit_module.print_config.mixed_core is False
    assert compiled.execution_args.abi_packer is not None
    cache_dir = compiled.artifacts.cache_dir
    assert cache_dir is not None
    assert not (cache_dir / "lowered.hivmc-input.mlir").exists()
    assert helper_lookups == [("aiv", "normal")]
    manifest = json.loads((cache_dir / "manifest.json").read_text())
    assert manifest["bc_aggregate_variant"] == "normal"
    assert manifest["helper_bitcode_files"] == [str(template_bc.resolve())]
    assert len(recorded) == 1
    staged_output = Path(recorded[0]["output_path"])
    assert staged_output.parent.parent == cache_dir
    assert staged_output != compiled.kernel_binary_path
    assert not staged_output.parent.exists()
    assert compiled.kernel_binary_path.read_bytes() == b"obj"
    assert recorded[0] == {
        "output_path": staged_output,
        "target": "Ascend950PR_9589",
        "bitcode_paths": [str(template_bc.resolve())],
        "stamp_attrs": [],
        "disable_ffts": True,
        "compile_hivm": False,
        "enable_debug_info": False,
        "append_bisheng_options": (
            "-mllvm --cce-vf-auto-sync=fused"
            " -mllvm -cce-enable-dynamic-misched=true"
            " -mllvm -cce-vf-aa-between-iters=false"
        ),
    }
    assert recorded[0]["stamp_attrs"] == []


def test_hivmc_stamp_attrs_stamps_debug_print(tmp_path) -> None:
    template_bc = tmp_path / "meta_op.aic.print.c310.bc"
    template_bc.write_bytes(b"bc")
    metadata = KernelRuntimeMetadata("kernel", kernel_mode="aic", uses_scalar_print=True)

    assert execution._hivmc_stamp_attrs(metadata, str(template_bc.resolve())) == [
        ("hivm.aic_bitcode", str(template_bc.resolve()))
    ]


@pytest.mark.parametrize(
    ("workspace_attr", "expected"),
    (
        ("", "normal"),
        ("tla.debug_print.workspace", "print"),
        ("tla.print_tensor.workspace", "print"),
        ("tla.debug_tunnel.state", "print"),
    ),
    ids=("ordinary", "scalar-print", "tensor-print", "local-memory"),
)
def test_select_bc_aggregate_variant(workspace_attr, expected) -> None:
    metadata = KernelRuntimeMetadata(
        "kernel",
        uses_scalar_print=workspace_attr == "tla.debug_print.workspace",
        uses_tensor_print=workspace_attr == "tla.print_tensor.workspace",
        uses_debug_tunnel=workspace_attr == "tla.debug_tunnel.state",
    )

    assert execution._select_bc_aggregate_variant(metadata) == expected


def test_hivmc_stamp_attrs_rejects_normal_aggregate_for_tensor_print(tmp_path) -> None:
    normal_bc = tmp_path / "meta_op.aiv.c310.bc"
    normal_bc.write_bytes(execution._PRINT_TENSOR_HELPER_ABI_MARKER)
    metadata = KernelRuntimeMetadata(
        "kernel", kernel_mode="aiv", uses_tensor_print=True, print_helper_core="aiv"
    )

    with pytest.raises(
        execution.TlaRuntimeUnavailableError,
        match="aggregate print tensor bitcode was not selected",
    ):
        execution._hivmc_stamp_attrs(metadata, str(normal_bc))


def test_hivmc_stamp_attrs_keeps_selected_icache_helper(tmp_path) -> None:
    selected = str(tmp_path / "meta_op.aic.icache.c310.bc")
    Path(selected).write_bytes(b"bc")
    metadata = KernelRuntimeMetadata("kernel", kernel_mode="aic")

    assert execution._hivmc_stamp_attrs(metadata, selected) == [
        ("hivm.aic_bitcode", selected)
    ]


def test_hivmc_stamp_attrs_empty_for_normal_kernel(tmp_path) -> None:
    normal_bc = str(tmp_path / "meta_op.aic.c310.bc")

    assert execution._hivmc_stamp_attrs(KernelRuntimeMetadata("kernel"), normal_bc) == []


@pytest.mark.parametrize("release_after", (None, 6, 1500))
def test_cache_artifact_lock_survives_long_contention(monkeypatch, tmp_path, release_after) -> None:
    import errno

    elapsed = 0.0
    retries = 0
    sleeps = []

    def busy_lock(_fd, _operation):
        nonlocal retries
        retries += 1
        if release_after is None or retries <= release_after:
            raise OSError(errno.EAGAIN, "lock busy")

    def advance_time(delay):
        nonlocal elapsed
        sleeps.append(delay)
        elapsed += delay

    monkeypatch.setattr(file_lock_mod.fcntl, "flock", busy_lock)
    monkeypatch.setattr(execution.time, "sleep", advance_time)
    monkeypatch.setattr(execution.time, "monotonic", lambda: elapsed)
    if release_after is None:
        with pytest.raises(TimeoutError, match="waiting for compilation cache lock"):
            with execution._cache_artifact_lock(tmp_path / "kernel-cache"):
                pytest.fail("a held lock must not be acquired")
        assert elapsed >= 60.0
    else:
        with execution._cache_artifact_lock(tmp_path / "kernel-cache"):
            assert retries == release_after + 1
        assert elapsed < 60.0
    assert sleeps[:6] == pytest.approx([0.001, 0.002, 0.004, 0.008, 0.008, 0.008])
    assert all(delay == 0.008 for delay in sleeps[3:])
    if release_after != 6:
        assert retries > 1024


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires fork")
@pytest.mark.parametrize("shared", (False, True), ids=("exclusive", "shared"))
@pytest.mark.parametrize("fail_body", (False, True), ids=("success", "exception"))
def test_cache_lock_releases_while_forked_child_lives(tmp_path, shared, fail_body):
    import select

    ready_r, ready_w = os.pipe()
    finish_r, finish_w = os.pipe()
    pid = None
    try:
        try:
            with execution._cache_artifact_lock(tmp_path / "cache", shared=shared):
                pid = os.fork()
                if pid == 0:
                    os.close(ready_r)
                    os.close(finish_w)
                    os.write(ready_w, b"ready")
                    select.select([finish_r], [], [], 10)
                    os._exit(0)
                os.close(ready_w)
                os.close(finish_r)
                assert select.select([ready_r], [], [], 5)[0]
                assert os.read(ready_r, 5) == b"ready"
                if fail_body:
                    raise ValueError("compile failed")
        except ValueError:
            assert fail_body
        # The child still owns its inherited descriptor. The parent's release
        # must nevertheless allow an independent writer to publish immediately.
        with execution._cache_artifact_lock(tmp_path / "cache", timeout=0.2):
            pass
    finally:
        if pid:
            os.close(finish_w)
            os.waitpid(pid, 0)
            os.close(ready_r)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires fork")
def test_forked_child_leaving_scope_does_not_unlock_parent(tmp_path):
    import select

    ready_r, ready_w = os.pipe()
    pid = None
    try:
        with execution._cache_artifact_lock(tmp_path / "cache"):
            pid = os.fork()
            if pid:
                os.close(ready_w)
                assert select.select([ready_r], [], [], 5)[0]
                assert os.read(ready_r, 5) == b"ready"
                with pytest.raises(TimeoutError):
                    with execution._cache_artifact_lock(tmp_path / "cache", timeout=0.05):
                        pytest.fail("child must not unlock the parent's critical section")
        if pid == 0:
            os.write(ready_w, b"ready")
            os._exit(0)
    finally:
        if pid:
            os.waitpid(pid, 0)
            os.close(ready_r)


def test_generated_kernel_bridge_lowers_live_module(monkeypatch, tmp_path) -> None:
    tlair_mlir = "module {\n  tla.func @zero_arg_kernel() { tla.return }\n}"
    lowered_module = object()
    template_bc = tmp_path / "meta_op.aiv.c310.bc"
    template_bc.write_bytes(b"bc")

    monkeypatch.setattr(
        base_dsl_mod.BaseDSL,
        "_lower",
        lambda *_a, **_k: _FakeLowered(tlair_mlir, module=lowered_module),
    )
    monkeypatch.setattr(execution, "resolve_bridge_extension_path", lambda: None)
    monkeypatch.setattr(execution, "_tool_version", lambda _x: "test-version")
    monkeypatch.setattr(
        execution, "_get_bc_paths", lambda scope, **_kwargs: str(template_bc.resolve())
    )

    bridge_calls: list[tuple[object, dict[str, object]]] = []

    def fake_lower_tlair_module_to_mlir(module, **kwargs):
        bridge_calls.append((module, kwargs))
        return compiler_bridge.TlaLoweringResult(
            "module { func.func @zero_arg_kernel() }\n",
            kernel_abi=_zero_arg_kernel_abi(),
            runtime_metadata=KernelRuntimeMetadata("zero_arg_kernel"),
        )

    monkeypatch.setattr(
        execution, "lower_tlair_module_to_mlir", fake_lower_tlair_module_to_mlir
    )

    def fake_compile(mlir_text, *, output_path, **kwargs):
        del mlir_text, kwargs
        Path(output_path).write_bytes(b"obj")
        return compiler_bridge.KernelCompileResult(
            output_path=Path(output_path), compiler_output=""
        )

    monkeypatch.setattr(execution, "compile_module_to_kernel", fake_compile)

    execution.compile_and_cache(
        _zero_arg_kernel,
        kind="kernel",
        options={},
        compile_option=execution.TlaCompileOption(
            cache_enabled=False, cache_dir=tmp_path / "cache"
        ),
        type_args=None,
        decorator_location=None,
    )

    assert bridge_calls == [
        (
            lowered_module,
            {
                "pipeline_extension": None,
                "mlir_print_ir_before": (),
                "mlir_print_ir_after": (),
                "mlir_print_ir_before_all": False,
                "mlir_print_ir_after_all": False,
            },
        )
    ]


def test_compile_and_cache_preserves_diagnostics_when_writing_pass_ir_dump(
    monkeypatch, tmp_path
) -> None:
    tlair_mlir = "module { tla.func @zero_arg_kernel() { tla.return } }"
    diagnostic = compiler_bridge.BridgeDiagnostic(
        severity="error",
        message="typed pipeline failed",
        rendered="kernel.py:7:2: error: typed pipeline failed",
    )
    pass_ir_dump = "// ----- IR Dump After failing-pass -----\\nmodule {}\\n"
    dump_dir = tmp_path / "dumps"

    monkeypatch.setenv("CATLASS_DSL_KEEP", "tla-passes")
    monkeypatch.setenv("CATLASS_DSL_DUMP_DIR", str(dump_dir))

    monkeypatch.setattr(
        base_dsl_mod.BaseDSL,
        "_lower",
        lambda *_args, **_kwargs: _FakeLowered(tlair_mlir, module=object()),
    )
    monkeypatch.setattr(execution, "resolve_bridge_extension_path", lambda: None)
    monkeypatch.setattr(execution, "_tool_version", lambda _path: "test-version")
    monkeypatch.setattr(
        execution,
        "_run_tla_lowering_to_mlir",
        lambda **_kwargs: (_ for _ in ()).throw(
            execution.TlaKernelCompileError(
                "typed bridge failed",
                diagnostics=(diagnostic,),
                pass_ir_dump=pass_ir_dump,
            )
        ),
    )

    with pytest.raises(execution.TlaKernelCompileError) as exc_info:
        execution.compile_and_cache(
            _zero_arg_kernel,
            kind="kernel",
            options={},
            compile_option=execution.TlaCompileOption(
                cache_enabled=False, cache_dir=tmp_path / "cache", print_ir=True
            ),
        )

    assert exc_info.value.diagnostics == (diagnostic,)
    assert exc_info.value.pass_ir_dump == pass_ir_dump
    assert "pass IR dump:" not in str(exc_info.value)
    assert "pass IR dump:" in exc_info.value.format(verbose=True)
    assert len(list((tmp_path / "cache").rglob("failed-pass-ir-dump.mlir"))) == 1
    assert not list((tmp_path / "cache").rglob(".compile-*"))
    assert (dump_dir / "zero_arg_kernel.tla-passes.mlir").read_text() == pass_ir_dump


def test_force_recompile_refreshes_launched_artifact_in_memory_cache(
    monkeypatch, tmp_path
) -> None:
    tlair_mlir = "module { tla.func @zero_arg_kernel() { tla.return } }"
    lowered_module = object()
    template_bc = tmp_path / "bc" / "meta_op.aiv.c310.bc"
    template_bc.parent.mkdir(parents=True)
    template_bc.write_bytes(b"bc")

    monkeypatch.setattr(execution, "_MEMORY_COMPILE_CACHE", {})
    monkeypatch.setattr(
        base_dsl_mod.BaseDSL,
        "_lower",
        lambda *_args, **_kwargs: _FakeLowered(tlair_mlir, module=lowered_module),
    )
    monkeypatch.setattr(execution, "resolve_bridge_extension_path", lambda: None)
    monkeypatch.setattr(execution, "_tool_version", lambda _path: "test-version")
    monkeypatch.setattr(
        execution, "_get_bc_paths", lambda scope, **_kwargs: str(template_bc.resolve())
    )
    monkeypatch.setattr(
        execution,
        "lower_tlair_module_to_mlir",
        lambda *_args, **_kwargs: compiler_bridge.TlaLoweringResult(
            "module { func.func @zero_arg_kernel() }\n",
            kernel_abi=_zero_arg_kernel_abi(),
            runtime_metadata=KernelRuntimeMetadata("zero_arg_kernel"),
        ),
    )

    compiled_binaries: list[bytes] = []

    def fake_compile(mlir_text, *, output_path, **kwargs):
        del mlir_text, kwargs
        binary = f"obj-{len(compiled_binaries) + 1}".encode()
        compiled_binaries.append(binary)
        Path(output_path).write_bytes(binary)
        return compiler_bridge.KernelCompileResult(
            output_path=Path(output_path), compiler_output=""
        )

    monkeypatch.setattr(execution, "compile_module_to_kernel", fake_compile)

    loaded_binaries: list[bytes] = []
    launched_functions: list[int] = []
    _install_fake_launch_context(monkeypatch, device=0, stream=90)

    def fake_load_binary(**kwargs):
        loaded_binaries.append(kwargs["kernel_binary_path"].read_bytes())
        sequence = len(loaded_binaries)
        return 100 + sequence, 200 + sequence

    monkeypatch.setattr(execution, "load_binary", fake_load_binary)
    monkeypatch.setattr(
        execution,
        "launch_kernel",
        lambda **kwargs: launched_functions.append(kwargs["function_handle"]),
    )

    compile_option = execution.TlaCompileOption(
        cache_enabled=True, cache_dir=tmp_path / "cache"
    )
    first = execution.compile_and_cache(
        _zero_arg_kernel,
        kind="kernel",
        options={},
        compile_option=compile_option,
    )
    assert isinstance(first.jit_module, jit_executor_mod.JitModule)
    assert loaded_binaries == []
    _execute_kernel_with_new_context(
        first,
        compile_option=compile_option,
        launch_args=[],
        launch_kwargs={"block_num": 1},
    )
    assert execution._MEMORY_COMPILE_CACHE[first.cache_key] is first

    memory_hit = execution.compile_and_cache(
        _zero_arg_kernel,
        kind="kernel",
        options={},
        compile_option=compile_option,
    )
    assert memory_hit is not first
    assert memory_hit.artifacts == first.artifacts
    assert memory_hit.kernel_mode == first.kernel_mode
    assert memory_hit.jit_module is not first.jit_module
    assert memory_hit.execution_args is not first.execution_args
    assert memory_hit.execution_args.kernel_abi is first.execution_args.kernel_abi
    assert memory_hit._executor is None
    assert execution._MEMORY_COMPILE_CACHE[first.cache_key] is memory_hit

    recompiled = execution.compile_and_cache(
        _zero_arg_kernel,
        kind="kernel",
        options={},
        compile_option=replace(compile_option, force_recompile=True),
    )
    cached = execution.compile_and_cache(
        _zero_arg_kernel,
        kind="kernel",
        options={},
        compile_option=compile_option,
    )
    assert cached is not recompiled
    assert cached.artifacts == recompiled.artifacts

    _execute_kernel_with_new_context(
        cached,
        compile_option=compile_option,
        launch_args=[],
        launch_kwargs={"block_num": 1},
    )

    assert compiled_binaries == [b"obj-1", b"obj-2"]
    assert loaded_binaries == [b"obj-1", b"obj-2"]
    assert launched_functions == [201, 202]


@pytest.fixture
def stub_kernel_compiler(monkeypatch):
    def install(*binaries):
        calls = []

        def compile_module(module, *, output_path, **kwargs):
            data = binaries[len(calls)] if binaries else b"complete-object"
            calls.append(data)
            output_path.write_bytes(data)
            return compiler_bridge.KernelCompileResult(output_path=output_path)

        monkeypatch.setattr(execution, "compile_module_to_kernel", compile_module)
        return calls

    return install


@pytest.fixture
def stub_cache_compile(monkeypatch, tmp_path):
    template = tmp_path / "meta_op.aiv.c310.bc"
    template.write_bytes(b"bc")
    monkeypatch.setattr(execution, "_MEMORY_COMPILE_CACHE", {})
    monkeypatch.setattr(execution, "resolve_bridge_extension_path", lambda: None)
    monkeypatch.setattr(
        execution, "_get_bc_paths", lambda *_args, **_kwargs: str(template)
    )
    monkeypatch.setattr(
        base_dsl_mod.BaseDSL,
        "_lower",
        lambda *_args, **_kwargs: _FakeLowered("module {}", module=object()),
    )
    monkeypatch.setattr(
        execution,
        "lower_tlair_module_to_mlir",
        lambda *_args, **_kwargs: compiler_bridge.TlaLoweringResult(
            "module { func.func @zero_arg_kernel() }\n",
            kernel_abi=_zero_arg_kernel_abi(),
            runtime_metadata=KernelRuntimeMetadata("zero_arg_kernel"),
        ),
    )

    def compile_kernel(**options):
        return execution.compile_and_cache(
            _zero_arg_kernel,
            kind="kernel",
            options={},
            compile_option=execution.TlaCompileOption(
                cache_dir=tmp_path / "cache", **options
            ),
        )

    return compile_kernel


@pytest.fixture
def stub_extern_cache_compile(monkeypatch, stub_cache_compile):
    lowered = _FakeLowered("module {}", module=object())
    lowered.extern_compile_specs = (
        types.SimpleNamespace(source="extern source", core_types=frozenset({"aiv"}), include_dirs=()),
    )
    monkeypatch.setattr(base_dsl_mod.BaseDSL, "_lower", lambda *a, **kw: lowered)
    monkeypatch.setattr(execution, "_ascendc_compile_environment_identity", lambda: {})
    monkeypatch.setattr(execution, "_ascendc_compiler_inputs", lambda: (Path("ccec"), ()))
    monkeypatch.setattr(execution, "_compile_ascendc_extern_source", lambda *a, **kw: ((), {}))
    monkeypatch.setattr(execution, "_scan_ascendc_extern_source_dependencies", lambda *a, **kw: {})
    return stub_cache_compile


def test_extern_scan_allows_publication_and_rechecks_manifest(
    monkeypatch, stub_extern_cache_compile, stub_kernel_compiler
):
    from concurrent.futures import ThreadPoolExecutor
    import threading

    builds = stub_kernel_compiler(b"object-a", b"object-b")
    first = stub_extern_cache_compile()
    scan_started = threading.Event()
    release_scan = threading.Event()
    scans = []

    def scan(*args, **kwargs):
        scans.append(None)
        scan_started.set()
        assert release_scan.wait(timeout=5)
        return {}

    monkeypatch.setattr(execution, "_scan_ascendc_extern_source_dependencies", scan)
    monkeypatch.setattr(execution, "_CACHE_ARTIFACT_LOCK_TIMEOUT_S", 0.5)
    with ThreadPoolExecutor(max_workers=1) as pool:
        reader = pool.submit(stub_extern_cache_compile)
        try:
            assert scan_started.wait(timeout=5)
            published = stub_extern_cache_compile(force_recompile=True)
            assert not reader.done()
        finally:
            release_scan.set()
        restored = reader.result(timeout=5)

    assert builds == [b"object-a", b"object-b"]
    assert len(scans) == 2, "publication during the scan requires validating the new manifest"
    assert first.jit_module.kernel_binary_data == b"object-a"
    assert published.jit_module.kernel_binary_data == b"object-b"
    assert restored.jit_module.kernel_binary_data == b"object-b"


def test_extern_manifest_retry_uses_original_deadline(
    monkeypatch, stub_extern_cache_compile, stub_kernel_compiler
):
    builds = stub_kernel_compiler()
    first = stub_extern_cache_compile()
    path = first.artifacts.cache_dir / "manifest.json"
    elapsed = 0.0
    scans = []

    def scan(*args, **kwargs):
        nonlocal elapsed
        scans.append(None)
        manifest = json.loads(path.read_text())
        manifest["ub_programmable_bytes"] += 1
        path.write_text(json.dumps(manifest))
        elapsed += 0.004
        return {}

    def advance_time(delay):
        nonlocal elapsed
        elapsed += delay

    monkeypatch.setattr(execution, "_scan_ascendc_extern_source_dependencies", scan)
    monkeypatch.setattr(execution, "_CACHE_ARTIFACT_LOCK_TIMEOUT_S", 0.012)
    monkeypatch.setattr(execution.time, "monotonic", lambda: elapsed)
    monkeypatch.setattr(execution.time, "sleep", advance_time)
    with pytest.raises(execution.TlaKernelCompileError, match="consistent cache snapshot"):
        stub_extern_cache_compile()
    assert len(scans) == 3
    assert len(builds) == 1
    assert elapsed < 0.017


@pytest.mark.parametrize(
    "corruption",
    (
        "missing-hash",
        "kernel_binary",
        "lowered_mlir",
        "empty_kernel_binary",
        "empty_lowered_mlir",
        "kernel_abi",
    ),
)
def test_cache_rebuilds_when_manifest_artifact_integrity_fails(
    monkeypatch, stub_cache_compile, stub_kernel_compiler, corruption, caplog
):
    calls = stub_kernel_compiler()

    first = stub_cache_compile()
    cache = first.artifacts.cache_dir
    manifest_path = cache / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if corruption == "missing-hash":
        manifest.pop("artifact_sha256")
        manifest_path.write_text(json.dumps(manifest))
    elif corruption == "kernel_abi":
        manifest["kernel_abi"] = []
        manifest_path.write_text(json.dumps(manifest))
    elif corruption.startswith("empty_"):
        field = corruption.removeprefix("empty_")
        (cache / manifest[field]).write_bytes(b"")
    else:
        (cache / manifest[corruption]).write_bytes(b"corrupted")
    execution._MEMORY_COMPILE_CACHE.clear()

    rebuilt = stub_cache_compile()

    assert len(calls) == 2
    assert rebuilt.kernel_binary_path.read_bytes() == b"complete-object"
    assert (cache / "lowered.mlir").read_text() == (
        "module { func.func @zero_arg_kernel() }\n"
    )
    assert "rebuilding:" in caplog.text


def test_cache_rebuilds_when_declared_pass_dump_is_missing(
    monkeypatch, stub_cache_compile, stub_kernel_compiler
):
    lowering_calls = []
    compile_calls = stub_kernel_compiler()

    def lower(*_args, **_kwargs):
        lowering_calls.append(1)
        return compiler_bridge.TlaLoweringResult(
            "module { func.func @zero_arg_kernel() }\n",
            pass_ir_dump="pass dump",
            kernel_abi=_zero_arg_kernel_abi(),
            runtime_metadata=KernelRuntimeMetadata("zero_arg_kernel"),
        )

    monkeypatch.setattr(execution, "lower_tlair_module_to_mlir", lower)
    first = stub_cache_compile()
    cache = first.artifacts.cache_dir
    manifest = json.loads((cache / "manifest.json").read_text())
    pass_dump_path = cache / manifest["pass_ir_dump"]
    assert pass_dump_path.read_text() == "pass dump"
    assert manifest["artifact_sha256"][manifest["pass_ir_dump"]] == execution._file_sha256(
        pass_dump_path
    )
    pass_dump_path.unlink()
    execution._MEMORY_COMPILE_CACHE.clear()

    rebuilt = stub_cache_compile()

    assert len(lowering_calls) == 2
    assert len(compile_calls) == 2
    assert pass_dump_path.read_text() == "pass dump"
    assert rebuilt.artifacts.PASS_IR_DUMP == "pass dump"


def test_keep_dump_failure_does_not_recompile_valid_cache(
    monkeypatch, stub_cache_compile, stub_kernel_compiler, tmp_path
):
    calls = stub_kernel_compiler()

    stub_cache_compile()
    execution._MEMORY_COMPILE_CACHE.clear()
    dump_path = tmp_path / "dump-is-a-file"
    dump_path.write_text("not a directory")
    monkeypatch.setenv("CATLASS_DSL_KEEP", "kernel")
    monkeypatch.setenv("CATLASS_DSL_DUMP_DIR", str(dump_path))

    with pytest.raises(FileExistsError):
        stub_cache_compile()

    assert len(calls) == 1


@pytest.mark.parametrize("peer", (False, True))
def test_manifest_publish_failure_invalidates_previous_cache(
    monkeypatch, stub_cache_compile, stub_kernel_compiler, peer
):
    calls = stub_kernel_compiler(b"object-1", b"object-2", b"object-3")
    first = stub_cache_compile()
    reader_memory = execution._MEMORY_COMPILE_CACHE
    real_replace = os.replace

    def fail_manifest_replace(source, destination):
        if Path(destination).name == "manifest.json":
            raise OSError("injected manifest publish failure")
        return real_replace(source, destination)

    with monkeypatch.context() as publisher:
        if peer:
            publisher.setattr(execution, "_MEMORY_COMPILE_CACHE", {})
        publisher.setattr(execution.os, "replace", fail_manifest_replace)
        second = stub_cache_compile(force_recompile=True)

    assert second.jit_module.kernel_binary_data == b"object-2"
    assert not (first.artifacts.cache_dir / "manifest.json").exists()
    if peer:
        assert reader_memory[first.cache_key] is first
    else:
        assert first.cache_key not in reader_memory
    rebuilt = stub_cache_compile()
    assert calls == [b"object-1", b"object-2", b"object-3"]
    assert rebuilt.kernel_binary_path.read_bytes() == b"object-3"


def test_directory_manifest_keeps_completed_binary_fallback(monkeypatch, stub_cache_compile, stub_kernel_compiler):
    builds = stub_kernel_compiler(b'object-1', b'object-2')

    first = stub_cache_compile()
    manifest = first.artifacts.cache_dir / "manifest.json"
    manifest.unlink()
    manifest.mkdir()
    rebuilt = stub_cache_compile()

    assert builds == [b"object-1", b"object-2"]
    assert rebuilt.jit_module.kernel_binary_data == b"object-2"
    assert rebuilt.cache_key not in execution._MEMORY_COMPILE_CACHE
    assert manifest.is_dir()


def test_failed_invalidation_preserves_published_generation(monkeypatch, stub_cache_compile, stub_kernel_compiler):
    builds = stub_kernel_compiler(b'object-1', b'object-2')

    first = stub_cache_compile()
    manifest = first.artifacts.cache_dir / "manifest.json"
    old_manifest = manifest.read_bytes()
    real_unlink = Path.unlink

    def fail_manifest_unlink(path, *args, **kwargs):
        if path == manifest:
            raise PermissionError("cannot invalidate manifest")
        return real_unlink(path, *args, **kwargs)

    with monkeypatch.context() as failure:
        failure.setattr(Path, "unlink", fail_manifest_unlink)
        with pytest.raises(PermissionError, match="cannot invalidate manifest"):
            stub_cache_compile(force_recompile=True)

    assert manifest.read_bytes() == old_manifest
    assert first.kernel_binary_path.read_bytes() == b"object-1"
    assert stub_cache_compile().jit_module.kernel_binary_data == b"object-1"
    assert builds == [b"object-1", b"object-2"]


@pytest.mark.parametrize("keep", (False, True))
def test_restored_function_lazy_load_uses_verified_binary_bytes(
    monkeypatch, stub_cache_compile, stub_kernel_compiler, tmp_path, keep
):
    calls = stub_kernel_compiler()
    stub_cache_compile()
    execution._MEMORY_COMPILE_CACHE.clear()
    restored = stub_cache_compile()
    cache = restored.artifacts.cache_dir
    (cache / "kernel.o").write_bytes(b"replaced-after-validation")
    if keep:
        dump_dir = tmp_path / "dumps"
        monkeypatch.setenv("CATLASS_DSL_KEEP", "kernel")
        monkeypatch.setenv("CATLASS_DSL_DUMP_DIR", str(dump_dir))
        restored = stub_cache_compile()
        dumped = list(dump_dir.glob("*.o"))
        assert len(dumped) == 1
        assert dumped[0].read_bytes() == b"complete-object"

    _install_fake_launch_context(monkeypatch, device=0, stream=90)
    loaded_binaries = []

    def load_binary(**kwargs):
        loaded_binaries.append(kwargs["kernel_binary_data"])
        return 100, 200

    monkeypatch.setattr(execution, "load_binary", load_binary)
    monkeypatch.setattr(execution, "launch_kernel", lambda **kwargs: None)
    _execute_kernel_with_new_context(
        restored,
        compile_option=execution.TlaCompileOption(cache_dir=cache),
        launch_args=[],
        launch_kwargs={"block_num": 1},
    )
    assert loaded_binaries == [b"complete-object"]
    assert len(calls) == 1


def test_memory_cache_invalidates_when_manifest_generation_changes(
    monkeypatch, stub_cache_compile, stub_kernel_compiler
):
    calls = stub_kernel_compiler(b'object-a')

    first = stub_cache_compile()
    cache = first.artifacts.cache_dir
    assert execution._MEMORY_COMPILE_CACHE[first.cache_key] is first

    new_kernel = b"object-b"
    new_mlir = b"module { func.func @replacement() }\n"
    (cache / "kernel.o").write_bytes(new_kernel)
    (cache / "lowered.mlir").write_bytes(new_mlir)
    manifest_path = cache / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["artifact_sha256"]["kernel.o"] = execution._file_sha256(
        cache / "kernel.o"
    )
    manifest["artifact_sha256"]["lowered.mlir"] = execution._file_sha256(
        cache / "lowered.mlir"
    )
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    restored = stub_cache_compile()

    assert len(calls) == 1
    assert restored is not first
    assert restored.jit_module.kernel_binary_data == new_kernel
    assert restored.artifacts.LLVM == new_mlir.decode()
    assert execution._MEMORY_COMPILE_CACHE[first.cache_key] is restored


@pytest.mark.parametrize("cache_enabled", (False, True))
def test_concurrent_publishes_keep_kernel_and_manifest_consistent(
    monkeypatch, stub_cache_compile, cache_enabled
):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    import time

    compile_barrier = threading.Barrier(2, timeout=10)
    data_by_thread = {}
    outputs = []
    data_lock = threading.Lock()
    publish_paused = threading.Event()
    release_publish = threading.Event()
    paused_thread = []

    def compile_module(module, *, output_path, **kwargs):
        with data_lock:
            data = (b"object-a", b"object-b")[len(data_by_thread)]
            data_by_thread[threading.get_ident()] = data
            outputs.append(output_path)
        assert not (output_path.parent.parent / "kernel.o").exists()
        output_path.write_bytes(b"partial")
        compile_barrier.wait()
        output_path.write_bytes(data)
        return compiler_bridge.KernelCompileResult(output_path=output_path)

    monkeypatch.setattr(execution, "compile_module_to_kernel", compile_module)
    real_replace = os.replace
    pause_lock = threading.Lock()

    def controlled_replace(source, destination):
        should_pause = False
        if Path(destination).name == "kernel.o":
            with pause_lock:
                if not paused_thread:
                    paused_thread.append(threading.get_ident())
                    should_pause = True
        if should_pause:
            publish_paused.set()
            assert release_publish.wait(timeout=10)
        return real_replace(source, destination)

    monkeypatch.setattr(execution.os, "replace", controlled_replace)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(stub_cache_compile, cache_enabled=cache_enabled) for _ in range(2)]
        assert publish_paused.wait(timeout=10)
        time.sleep(0.1)
        assert not any(future.done() for future in futures)
        release_publish.set()
        first, second = (future.result(timeout=20) for future in futures)

    assert len(paused_thread) == 1
    assert first.cache_key == second.cache_key
    assert first.kernel_binary_path == second.kernel_binary_path
    assert len({path.parent for path in outputs}) == 2
    cache = second.artifacts.cache_dir
    assert list(cache.rglob("*.o")) == [cache / "kernel.o"]
    assert not list(cache.glob(".compile-*"))
    expected_final = next(
        data for ident, data in data_by_thread.items() if ident != paused_thread[0]
    )
    manifest = json.loads((cache / "manifest.json").read_text())
    assert manifest["kernel_binary"] == "kernel.o"
    assert manifest["lowered_mlir"] == "lowered.mlir"
    assert (cache / "kernel.o").read_bytes() == expected_final
    assert manifest["artifact_sha256"]["kernel.o"] == execution._file_sha256(
        cache / "kernel.o"
    )
    assert manifest["artifact_sha256"]["lowered.mlir"] == execution._file_sha256(
        cache / "lowered.mlir"
    )

    execution._MEMORY_COMPILE_CACHE.clear()
    monkeypatch.setattr(
        execution,
        "compile_module_to_kernel",
        lambda *_args, **_kwargs: pytest.fail("consistent cache should hit"),
    )
    restored = stub_cache_compile()
    assert restored.jit_module.kernel_binary_data == expected_final


def test_cache_artifact_lock_allows_shared_readers_and_blocks_writer(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    import threading

    artifact_dir = tmp_path / "cache" / "key"
    shared_barrier = threading.Barrier(2, timeout=10)
    readers_ready = threading.Event()
    release_readers = threading.Event()
    writer_started = threading.Event()
    writer_acquired = threading.Event()
    release_writer = threading.Event()

    def hold_shared_lock():
        with execution._cache_artifact_lock(artifact_dir, shared=True):
            shared_barrier.wait()
            readers_ready.set()
            assert release_readers.wait(timeout=10)

    def hold_exclusive_lock():
        writer_started.set()
        with execution._cache_artifact_lock(artifact_dir):
            writer_acquired.set()
            assert release_writer.wait(timeout=10)

    with ThreadPoolExecutor(max_workers=3) as pool:
        readers = [pool.submit(hold_shared_lock) for _ in range(2)]
        assert readers_ready.wait(timeout=10)
        writer = pool.submit(hold_exclusive_lock)
        assert writer_started.wait(timeout=10)
        assert not writer_acquired.wait(timeout=0.2)
        release_readers.set()
        assert writer_acquired.wait(timeout=10)
        release_writer.set()
        for future in (*readers, writer):
            future.result(timeout=20)


@pytest.mark.parametrize(
    "lock_state", ("read-only-file", "read-only-dir-no-lock")
)
def test_read_only_cache_hit_does_not_require_writable_lock(
    lock_state, monkeypatch, stub_cache_compile, stub_kernel_compiler
):
    calls = stub_kernel_compiler()

    first = stub_cache_compile()
    cache = first.artifacts.cache_dir
    lock_path = cache.parent / (cache.name + ".lock")
    assert lock_path.is_file()
    if lock_state == "read-only-dir-no-lock":
        lock_path.unlink()
    execution._MEMORY_COMPILE_CACHE.clear()

    real_open = os.open

    def restricted_open(path, flags, mode=0o777):
        if Path(path) == lock_path:
            if lock_state == "read-only-dir-no-lock":
                if flags & os.O_CREAT:
                    raise PermissionError(13, "Read-only cache directory", str(path))
            elif flags & (os.O_WRONLY | os.O_RDWR):
                raise PermissionError(13, "Read-only lock file", str(path))
        return real_open(path, flags, mode)

    monkeypatch.setattr(execution.os, "open", restricted_open)
    cached = stub_cache_compile()

    assert len(calls) == 1
    assert cached.jit_module.kernel_binary_data == b"complete-object"
    assert cached.artifacts.cache_dir == cache


def test_unreadable_existing_lock_is_not_silently_bypassed(tmp_path):
    import fcntl

    if os.geteuid() == 0:
        pytest.skip("root bypasses file permissions")
    directory = tmp_path / "cache"
    lock = tmp_path / "cache.lock"
    lock.write_bytes(b"")
    fd = os.open(lock, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        lock.chmod(0)
        with pytest.raises(PermissionError):
            with execution._cache_artifact_lock(directory, shared=True):
                pytest.fail("cannot ignore an existing publisher lock")
    finally:
        lock.chmod(0o644)
        os.close(fd)


@pytest.mark.parametrize("interruption", ("artifact", "manifest", "missing-manifest"))
def test_read_only_snapshot_retries_concurrent_publication(
    interruption, monkeypatch, stub_cache_compile, stub_kernel_compiler
):
    from contextlib import nullcontext

    builds = stub_kernel_compiler(b'object-a')

    first = stub_cache_compile()
    cache = first.artifacts.cache_dir
    path = cache / "manifest.json"
    manifest = json.loads(path.read_text())
    execution._MEMORY_COMPILE_CACHE.clear()
    manifest["ub_programmable_bytes"] = 4096
    replacement = b"object-b" if interruption == "artifact" else b"object-a"
    manifest["artifact_sha256"]["kernel.o"] = execution.hashlib.sha256(replacement).hexdigest()
    switched = False
    real_read = execution._read_verified_manifest_artifact
    real_load = execution._load_manifest

    def publish():
        nonlocal switched
        switched = True
        (cache / "kernel.o").write_bytes(replacement)
        path.write_text(json.dumps(manifest))

    def read_artifact(artifact_path, snapshot, field):
        if field == "kernel_binary" and not switched:
            if interruption == "artifact":
                publish()
                return real_read(artifact_path, snapshot, field)
            data = real_read(artifact_path, snapshot, field)
            publish()
            return data
        return real_read(artifact_path, snapshot, field)

    def load_manifest(manifest_path):
        if interruption == "missing-manifest" and not switched:
            path.unlink()
            snapshot = real_load(manifest_path)
            publish()
            return snapshot
        return real_load(manifest_path)

    monkeypatch.setattr(execution, "_cache_artifact_lock", lambda *a, **kw: nullcontext(False))
    monkeypatch.setattr(execution, "_read_verified_manifest_artifact", read_artifact)
    monkeypatch.setattr(execution, "_load_manifest", load_manifest)
    restored = stub_cache_compile()

    assert len(builds) == 1
    assert restored.jit_module.kernel_binary_data == replacement
    assert restored.jit_module.ub_programmable_bytes == 4096
    assert execution._MEMORY_COMPILE_CACHE[first.cache_key] is restored


def test_read_only_snapshot_retry_is_bounded(monkeypatch, stub_cache_compile, stub_kernel_compiler):
    from contextlib import nullcontext

    builds = stub_kernel_compiler(b'object-a')

    stub_cache_compile()
    elapsed = 0.0

    def advance_time(delay):
        nonlocal elapsed
        elapsed += delay

    monkeypatch.setattr(execution, "_cache_artifact_lock", lambda *a, **kw: nullcontext(False))
    monkeypatch.setattr(execution, "_load_manifest", lambda _path: None)
    monkeypatch.setattr(execution, "_CACHE_ARTIFACT_LOCK_TIMEOUT_S", 0.012)
    monkeypatch.setattr(execution.time, "monotonic", lambda: elapsed)
    monkeypatch.setattr(execution.time, "sleep", advance_time)
    with pytest.raises(execution.TlaKernelCompileError, match="consistent cache snapshot"):
        stub_cache_compile()
    assert elapsed == pytest.approx(0.012)
    assert len(builds) == 1


def test_cache_hit_preserves_recursive_tree_and_launches_same_payload(
    monkeypatch, tmp_path
) -> None:
    """A cached artifact must retain the logical tree used by the launcher."""

    from catlass.base_dsl.runtime.argument_tree import build_runtime_argument_tree
    from catlass.tla.runtime import make_fake_tensor

    tensor = make_fake_tensor(
        tla.Float32,
        (8,),
        (1,),
        origin_shape=(8,),
        layout_tag=tla.arch.RowMajor,
    )
    tensor.data_ptr = 0x1234
    tensor._external_binding = True
    value = (tensor, 3)
    tree = build_runtime_argument_tree(value)
    tlair_mlir = "module { func.func @aggregate_kernel(!llvm.ptr, i32) }"
    layout = compiler_bridge.KernelAbiLayout(
        schema_version=3,
        entrypoint="aggregate_kernel",
        total_size=16,
        arguments=(
            compiler_bridge.KernelAbiArgument(
                index=0,
                kind=compiler_bridge.KernelAbiArgumentKind.POINTER,
                scalar=None,
                mlir_type="!llvm.ptr",
                offset=0,
                storage_size=8,
                alignment=4,
            ),
            compiler_bridge.KernelAbiArgument(
                index=1,
                kind=compiler_bridge.KernelAbiArgumentKind.SCALAR,
                scalar=compiler_bridge.KernelAbiScalarDescriptor(
                    compiler_bridge.KernelAbiScalarCategory.INTEGER,
                    32,
                    compiler_bridge.KernelAbiIntegerSignedness.SIGNLESS,
                    None,
                ),
                mlir_type="i32",
                offset=8,
                storage_size=4,
                alignment=4,
            ),
        ),
    )

    template_bc = tmp_path / "bc" / "meta_op.aiv.c310.bc"
    template_bc.parent.mkdir(parents=True)
    template_bc.write_bytes(b"bc")
    monkeypatch.setattr(execution, "_MEMORY_COMPILE_CACHE", {})
    monkeypatch.setattr(
        base_dsl_mod.BaseDSL,
        "_lower",
        lambda *_args, **_kwargs: _FakeLowered(
            tlair_mlir, module=object(), argument_trees=(tree,)
        ),
    )
    monkeypatch.setattr(execution, "resolve_bridge_extension_path", lambda: None)
    monkeypatch.setattr(execution, "_tool_version", lambda _path: "test-version")
    monkeypatch.setattr(
        execution, "_get_bc_paths", lambda scope, **_kwargs: str(template_bc.resolve())
    )
    monkeypatch.setattr(
        execution,
        "lower_tlair_module_to_mlir",
        lambda *_args, **_kwargs: compiler_bridge.TlaLoweringResult(
            "module { func.func @aggregate_kernel(!llvm.ptr, i32) }\n",
            kernel_abi=layout,
            runtime_metadata=KernelRuntimeMetadata(layout.entrypoint),
        ),
    )

    compiled_binaries: list[bytes] = []

    def fake_compile(mlir_text, *, output_path, **kwargs):
        del mlir_text, kwargs
        binary = f"obj-{len(compiled_binaries) + 1}".encode()
        compiled_binaries.append(binary)
        Path(output_path).write_bytes(binary)
        return compiler_bridge.KernelCompileResult(
            output_path=Path(output_path), compiler_output=""
        )

    monkeypatch.setattr(execution, "compile_module_to_kernel", fake_compile)

    compile_option = execution.TlaCompileOption(
        cache_enabled=True, cache_dir=tmp_path / "cache"
    )
    first = execution.compile_and_cache(
        lambda _aux: None,
        kind="kernel",
        options={},
        compile_option=compile_option,
        type_args=(value,),
    )
    second = execution.compile_and_cache(
        lambda current_aux: None,
        kind="kernel",
        options={},
        compile_option=compile_option,
        type_args=(value,),
    )

    assert compiled_binaries == [b"obj-1"]
    assert second is not first
    assert second.jit_module is not first.jit_module
    assert tuple(second.execution_args.signature.parameters) == ("current_aux",)
    assert tuple(first.execution_args.signature.parameters) == ("_aux",)
    assert second.execution_args.argument_trees == (tree,)
    assert second.execution_args.generate_launch_payload([value])[:8] == (
        0x1234
    ).to_bytes(8, byteorder="little")
    assert (
        int.from_bytes(
            second.execution_args.generate_launch_payload([value])[8:12],
            byteorder="little",
            signed=True,
        )
        == 3
    )


def test_artifact_manifest_does_not_require_a_python_tree() -> None:
    manifest = {
        "debug_print_workspace_abi_revision": execution._DEBUG_PRINT_WORKSPACE_ABI_REVISION,
        "print_tensor_workspace_abi_revision": execution._PRINT_TENSOR_WORKSPACE_ABI_REVISION,
        "debug_tunnel_state_abi_revision": execution._DEBUG_TUNNEL_STATE_ABI_REVISION,
    }
    assert execution._cache_manifest_has_current_workspace_abis(manifest)


@pytest.mark.parametrize("storage", ("memory", "disk"))
@pytest.mark.parametrize("helper_record", ("absent", "stale"))
def test_cache_hits_ignore_helper_manifest_records(
    storage, helper_record, monkeypatch, tmp_path
) -> None:
    """BC aggregate variants are provenance, not an additional cache validity check."""
    helper = tmp_path / "meta_op.aiv.c310.bc"
    helper.write_bytes(b"bc")
    monkeypatch.setattr(execution, "_MEMORY_COMPILE_CACHE", {})
    monkeypatch.setattr(
        base_dsl_mod.BaseDSL,
        "_lower",
        lambda *_args, **_kwargs: _FakeLowered(
            "module { tla.func @zero_arg_kernel() { tla.return } }", module=object()
        ),
    )
    monkeypatch.setattr(execution, "resolve_bridge_extension_path", lambda: None)
    monkeypatch.setattr(execution, "_tool_version", lambda _path: "test-version")
    monkeypatch.setattr(
        execution, "_get_bc_paths", lambda *_args, **_kwargs: str(helper)
    )
    monkeypatch.setattr(
        execution,
        "lower_tlair_module_to_mlir",
        lambda *_args, **_kwargs: compiler_bridge.TlaLoweringResult(
            "module { func.func @zero_arg_kernel() }",
            kernel_abi=_zero_arg_kernel_abi(),
            runtime_metadata=KernelRuntimeMetadata("zero_arg_kernel"),
        ),
    )

    def fake_compile(mlir_text, *, output_path, **kwargs):
        del mlir_text, kwargs
        Path(output_path).write_bytes(b"obj")
        return compiler_bridge.KernelCompileResult(
            output_path=Path(output_path), compiler_output=""
        )

    monkeypatch.setattr(execution, "compile_module_to_kernel", fake_compile)
    kwargs = dict(
        kind="kernel",
        options={},
        compile_option=execution.TlaCompileOption(
            cache_enabled=True, cache_dir=tmp_path / "cache"
        ),
    )
    first = execution.compile_and_cache(_zero_arg_kernel, **kwargs)
    manifest_path = first.artifacts.cache_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if helper_record == "absent":
        manifest.pop("bc_aggregate_variant")
        manifest.pop("helper_bitcode_files")
    else:
        manifest["bc_aggregate_variant"] = "print"
        manifest["helper_bitcode_files"] = [str(tmp_path / "missing.print.bc")]
    manifest_path.write_text(json.dumps(manifest))
    helper.unlink()
    if storage == "disk":
        execution._MEMORY_COMPILE_CACHE.clear()

    def unexpected_compile(*_args, **_kwargs):
        pytest.fail("cache hit must not select helpers, lower or compile again")

    for operation in (
        "_select_bc_aggregate_variant",
        "_get_bc_paths",
        "_run_tla_lowering_to_mlir",
        "compile_module_to_kernel",
    ):
        monkeypatch.setattr(execution, operation, unexpected_compile)
    cached = execution.compile_and_cache(_zero_arg_kernel, **kwargs)

    assert cached.cache_key == first.cache_key
    assert cached.kernel_binary_path == first.kernel_binary_path
    assert cached.kernel_binary_path.read_bytes() == b"obj"
    assert json.loads(manifest_path.read_text()) == manifest


@pytest.mark.parametrize(
    ("lowered_mlir", "abi_entrypoint", "error"),
    (
        (
            "module { func.func @zero_arg_kernel() }\n",
            "wrong_kernel",
            "does not match",
        ),
        ("", "zero_arg_kernel", "Compiler produced empty lowered MLIR"),
        (" \n", "zero_arg_kernel", "Compiler produced empty lowered MLIR"),
    ),
    ids=("kernel-abi", "empty-mlir", "whitespace-mlir"),
)
def test_compile_rejects_invalid_lowering_before_hivmc(
    monkeypatch, tmp_path, lowered_mlir, abi_entrypoint, error
) -> None:
    tlair_mlir = "module { tla.func @zero_arg_kernel() { tla.return } }"
    kernel_abi = replace(_zero_arg_kernel_abi(), entrypoint=abi_entrypoint)

    monkeypatch.setattr(
        base_dsl_mod.BaseDSL,
        "_lower",
        lambda *_args, **_kwargs: _FakeLowered(tlair_mlir, module=object()),
    )
    monkeypatch.setattr(execution, "resolve_bridge_extension_path", lambda: None)
    monkeypatch.setattr(execution, "_tool_version", lambda _path: "test-version")
    monkeypatch.setattr(
        execution,
        "lower_tlair_module_to_mlir",
        lambda *_args, **_kwargs: compiler_bridge.TlaLoweringResult(
            lowered_mlir,
            kernel_abi=kernel_abi,
            runtime_metadata=KernelRuntimeMetadata("zero_arg_kernel"),
        ),
    )
    monkeypatch.setattr(
        execution,
        "compile_module_to_kernel",
        lambda *_args, **_kwargs: pytest.fail("hivmc must not run"),
    )

    with pytest.raises(execution.TlaKernelCompileError, match=error):
        execution.compile_and_cache(
            _zero_arg_kernel,
            kind="kernel",
            options={},
            compile_option=execution.TlaCompileOption(
                cache_enabled=False, cache_dir=tmp_path / "cache"
            ),
        )


def test_compile_option_npu_arch_defaults_core_until_mlir() -> None:
    compile_option = execution.compile_option_from_kwargs(
        {"options": "--npu-arch 3510"}
    )
    # AIC/AIV is inferred later from lowered MLIR; Host only selects chip arch.
    assert compile_option.arch_scope == "aiv.c310"
    assert compile_option.kernel_mode == "aiv"


def test_compile_option_rejects_unknown_npu_arch() -> None:
    with pytest.raises(ValueError, match="Unsupported --npu-arch"):
        execution.compile_option_from_kwargs({"options": "--npu-arch sm_100"})


def test_typed_bridge_raises_without_live_module(tmp_path) -> None:
    with pytest.raises(
        execution.TlaCompilerBridgeUnavailableError, match="live MLIR module"
    ):
        execution._run_typed_bridge_to_mlir(
            lowered_module=None, mlir_path=tmp_path / "lowered.mlir"
        )


def test_lower_tlair_module_to_mlir_uses_typed_extension(monkeypatch) -> None:
    module = object()
    calls: list[tuple[object, list[str], list[str], bool, bool]] = []

    class _FakeExtension:
        def lower_to_mlir(
            self,
            module_arg: object,
            before: list[str],
            after: list[str],
            before_all: bool,
            after_all: bool,
        ) -> dict[str, str]:
            calls.append((module_arg, before, after, before_all, after_all))
            return {
                "lowered_mlir": "module { func.func @zero_arg_kernel() }\n",
                "pass_ir_dump": "after-pass-dump",
                "runtime_metadata": KernelRuntimeMetadata("zero_arg_kernel").to_dict(),
                "diagnostics": [
                    {
                        "severity": "warning",
                        "message": "visible through MLIR's default handler",
                    }
                ],
            }

    monkeypatch.setattr(
        compiler_bridge, "_load_bridge_extension", lambda: _FakeExtension()
    )

    lowered = compiler_bridge.lower_tlair_module_to_mlir(
        module,
        mlir_print_ir_before=["tla-lower-func"],
        mlir_print_ir_after=["tla-finalize-memref"],
        mlir_print_ir_before_all=True,
    )

    assert lowered.lowered_mlir == "module { func.func @zero_arg_kernel() }\n"
    assert lowered.pass_ir_dump == "after-pass-dump"
    assert calls == [
        (
            module,
            ["tla-lower-func"],
            ["tla-finalize-memref"],
            True,
            False,
        )
    ]


def test_lower_tlair_module_to_mlir_preserves_pass_dump_on_failure(
    monkeypatch,
) -> None:
    module = object()

    class _FakeExtension:
        def lower_to_mlir(self, *_args) -> dict[str, object]:
            return {
                "success": False,
                "error": "pipeline failed",
                "lowered_mlir": "",
                "pass_ir_dump": "// ----- IR Dump After failing-pass -----\nmodule {}\n",
            }

    monkeypatch.setattr(
        compiler_bridge, "_load_bridge_extension", lambda: _FakeExtension()
    )

    with pytest.raises(
        compiler_bridge.BridgeLoweringError, match="pipeline failed"
    ) as exc_info:
        compiler_bridge.lower_tlair_module_to_mlir(module, mlir_print_ir_after_all=True)

    assert "IR Dump After failing-pass" in exc_info.value.pass_ir_dump


def test_lower_tlair_module_to_mlir_renders_anonymous_snapshot_frame(
    monkeypatch,
) -> None:
    input_mlir = "module {\n  tla.func @kernel() {\n    tla.invalid\n  }\n}\n"

    class _FakeOperation:
        def get_asm(self, *, assume_verified: bool) -> str:
            assert assume_verified is False
            return input_mlir

    class _FakeModule:
        operation = _FakeOperation()

    class _FakeExtension:
        def lower_to_mlir(self, *_args) -> dict[str, object]:
            return {
                "success": False,
                "error": "pipeline failed",
                "diagnostics": [
                    {
                        "severity": "error",
                        "message": "invalid operation",
                        "locations": [{"filename": "-", "line": 3, "column": 4}],
                    }
                ],
            }

    monkeypatch.setattr(
        compiler_bridge, "_load_bridge_extension", lambda: _FakeExtension()
    )

    with pytest.raises(compiler_bridge.BridgeLoweringError) as exc_info:
        compiler_bridge.lower_tlair_module_to_mlir(_FakeModule())

    rendered = str(exc_info.value)
    assert " --> <in-memory TLA MLIR>:3:4" in rendered
    assert ">3 |     tla.invalid" in rendered


def test_bridge_lowering_error_renders_anonymous_mlir_source_frame() -> None:
    diagnostic = compiler_bridge.BridgeDiagnostic(
        severity="error",
        message="invalid operation",
        locations=(compiler_bridge.BridgeSourceLocation("-", 3, 3),),
    )
    error = compiler_bridge.BridgeLoweringError(
        "pipeline failed",
        diagnostics=(diagnostic,),
        pass_ir_dump="after failing pass",
        input_mlir="module {\n  tla.func @kernel() {\n    tla.invalid\n  }\n}\n",
    )

    rendered = str(error)
    assert "invalid operation" in rendered
    assert " --> <in-memory TLA MLIR>:3:3" in rendered
    assert ">3 |     tla.invalid" in rendered
    assert "Pass IR dump" not in rendered
    assert "after failing pass" in error.format(verbose=True)


def test_kernel_compile_error_renders_bridge_diagnostics_and_backend_detail() -> None:
    diagnostic = compiler_bridge.BridgeDiagnostic(
        severity="error",
        message="invalid operation",
        locations=(compiler_bridge.BridgeSourceLocation("-", 2, 1),),
    )
    bridge_error = execution.TlaKernelCompileError(
        "bridge failed",
        diagnostics=(diagnostic,),
    )
    backend_error = execution.TlaKernelCompileError(
        "hivmc-a5 failed",
        compiler_output=("hivmc-a5: error: malformed input", "backend stdout"),
        verbose_detail="cmd: hivmc-a5 broken.mlir",
    )

    assert " --> <in-memory TLA MLIR>:2:1" in str(bridge_error)
    assert str(backend_error) == "hivmc-a5: error: malformed input\nbackend stdout"
    assert "cmd: hivmc-a5 broken.mlir" in backend_error.format(verbose=True)


def test_kernel_compile_error_shows_backend_output_for_generic_diagnostic() -> None:
    diagnostic = compiler_bridge.BridgeDiagnostic(
        severity="error",
        message="Failed to compile BiShengLIR for device",
    )
    error = execution.TlaKernelCompileError(
        "In-process hivmc compile failed.",
        diagnostics=(diagnostic,),
        compiler_output=("[ERROR] Cannot find bisheng under $PATH",),
    )

    assert "[ERROR] Cannot find bisheng under $PATH" in str(error)
    verbose = error.format(verbose=True)
    assert "Failed to compile BiShengLIR for device" in verbose
    assert "[ERROR] Cannot find bisheng under $PATH" in verbose


def test_kernel_compile_error_keeps_backend_output_for_verbose_specific_diagnostic() -> None:
    diagnostic = compiler_bridge.BridgeDiagnostic(
        severity="error",
        message="unsupported operation",
    )
    error = execution.TlaKernelCompileError(
        "In-process hivmc compile failed.",
        diagnostics=(diagnostic,),
        compiler_output=("[ERROR] backend detail",),
    )

    assert "unsupported operation" in str(error)
    assert "[ERROR] backend detail" not in str(error)
    assert "[ERROR] backend detail" in error.format(verbose=True)


def test_bridge_diagnostic_prefers_python_provenance_without_dropping_mlir(
    monkeypatch,
) -> None:
    class _FakeExtension:
        def lower_to_mlir(self, *_args) -> dict[str, object]:
            return {
                "success": False,
                "error": "pipeline failed",
                "diagnostics": [
                    {
                        "severity": "error",
                        "message": "invalid operation",
                        "rendered": "kernels/example.py:17:9: error: invalid operation",
                        "locations": [
                            {"filename": "-", "line": 4, "column": 3},
                            {
                                "filename": "kernels/example.py",
                                "line": 17,
                                "column": 9,
                            },
                        ],
                    },
                    {
                        "severity": "note",
                        "message": "emitted after the error",
                        "rendered": "kernels/example.py:18:1: note: emitted after the error",
                        "locations": [
                            {
                                "filename": "kernels/example.py",
                                "line": 18,
                                "column": 1,
                            }
                        ],
                    },
                    {
                        "severity": "warning",
                        "message": "a warning remains structured on failure",
                        "rendered": "warning: a warning remains structured on failure",
                    },
                    {
                        "severity": "remark",
                        "message": "a remark remains structured on failure",
                        "rendered": "remark: a remark remains structured on failure",
                    },
                ],
            }

    monkeypatch.setattr(
        compiler_bridge, "_load_bridge_extension", lambda: _FakeExtension()
    )

    with pytest.raises(compiler_bridge.BridgeLoweringError) as exc_info:
        compiler_bridge.lower_tlair_module_to_mlir(object())

    diagnostic = next(
        diagnostic
        for diagnostic in exc_info.value.diagnostics
        if diagnostic.severity == "error" and diagnostic.message == "invalid operation"
    )
    assert diagnostic.locations == (
        compiler_bridge.BridgeSourceLocation("-", 4, 3),
        compiler_bridge.BridgeSourceLocation("kernels/example.py", 17, 9),
    )
    assert diagnostic.preferred_location == compiler_bridge.BridgeSourceLocation(
        "kernels/example.py", 17, 9
    )
    assert diagnostic.rendered == "kernels/example.py:17:9: error: invalid operation"
    assert exc_info.value.diagnostics[1] == compiler_bridge.BridgeDiagnostic(
        severity="note",
        message="emitted after the error",
        locations=(compiler_bridge.BridgeSourceLocation("kernels/example.py", 18, 1),),
        rendered="kernels/example.py:18:1: note: emitted after the error",
    )
    assert [diagnostic.severity for diagnostic in exc_info.value.diagnostics] == [
        "error",
        "note",
        "warning",
        "remark",
    ]


def test_lower_tlair_module_to_mlir_tolerates_malformed_diagnostic_payload(
    monkeypatch,
) -> None:
    class _FakeExtension:
        def lower_to_mlir(self, *_args) -> dict[str, object]:
            return {
                "success": False,
                "error": "pipeline failed",
                "diagnostics": [
                    {
                        "severity": "error",
                        "message": "valid diagnostic",
                        "locations": [
                            {"filename": "kernel.py", "line": "bad", "column": 2},
                            {"filename": "kernel.py", "line": 8, "column": "bad"},
                        ],
                    }
                ],
            }

    monkeypatch.setattr(
        compiler_bridge, "_load_bridge_extension", lambda: _FakeExtension()
    )

    with pytest.raises(compiler_bridge.BridgeLoweringError) as exc_info:
        compiler_bridge.lower_tlair_module_to_mlir(object())

    assert exc_info.value.diagnostics == (
        compiler_bridge.BridgeDiagnostic(
            severity="error",
            message="valid diagnostic",
            locations=(compiler_bridge.BridgeSourceLocation("kernel.py", 8, 0),),
        ),
    )


@pytest.mark.parametrize(
    ("locations", "expected_locations"),
    [
        (None, ()),
        ("not a location list", ()),
        ({"filename": "kernel.py", "line": 8}, ()),
        (
            [
                None,
                "not a location record",
                {"filename": "kernel.py", "line": 8, "column": 2},
            ],
            (compiler_bridge.BridgeSourceLocation("kernel.py", 8, 2),),
        ),
    ],
)
def test_lower_tlair_module_to_mlir_ignores_malformed_location_collections(
    monkeypatch, locations, expected_locations
) -> None:
    class _FakeExtension:
        def lower_to_mlir(self, *_args) -> dict[str, object]:
            return {
                "success": False,
                "error": "pipeline failed",
                "diagnostics": [
                    {
                        "severity": "error",
                        "message": "valid diagnostic",
                        "locations": locations,
                    }
                ],
            }

    monkeypatch.setattr(
        compiler_bridge, "_load_bridge_extension", lambda: _FakeExtension()
    )

    with pytest.raises(compiler_bridge.BridgeLoweringError) as exc_info:
        compiler_bridge.lower_tlair_module_to_mlir(object())

    rendered = str(exc_info.value)
    assert "error: valid diagnostic" in rendered
    if expected_locations:
        assert " --> kernel.py:8:2" in rendered
    else:
        assert " --> " not in rendered
    assert exc_info.value.diagnostics[0].locations == expected_locations


@pytest.mark.parametrize("diagnostics", [None, "not a record stream", {"error": 1}])
def test_lower_tlair_module_to_mlir_ignores_invalid_diagnostic_collections(
    monkeypatch, diagnostics
) -> None:
    class _FakeExtension:
        def lower_to_mlir(self, *_args) -> dict[str, object]:
            return {
                "success": False,
                "error": "pipeline failed",
                "diagnostics": diagnostics,
            }

    monkeypatch.setattr(
        compiler_bridge, "_load_bridge_extension", lambda: _FakeExtension()
    )

    with pytest.raises(compiler_bridge.BridgeLoweringError) as exc_info:
        compiler_bridge.lower_tlair_module_to_mlir(object())

    assert str(exc_info.value) == "pipeline failed"
    assert exc_info.value.diagnostics == ()


def test_lower_tlair_module_to_mlir_ignores_malformed_diagnostic_elements(
    monkeypatch,
) -> None:
    class _FakeExtension:
        def lower_to_mlir(self, *_args) -> dict[str, object]:
            return {
                "success": False,
                "error": "pipeline failed",
                "diagnostics": [
                    None,
                    "not a diagnostic record",
                    {
                        "severity": "error",
                        "message": "valid diagnostic",
                        "locations": [
                            {"filename": "kernel.py", "line": 8, "column": 2}
                        ],
                    },
                ],
            }

    monkeypatch.setattr(
        compiler_bridge, "_load_bridge_extension", lambda: _FakeExtension()
    )

    with pytest.raises(compiler_bridge.BridgeLoweringError) as exc_info:
        compiler_bridge.lower_tlair_module_to_mlir(object())

    rendered = str(exc_info.value)
    assert "error: not a diagnostic record" in rendered
    assert "error: valid diagnostic" in rendered
    assert " --> kernel.py:8:2" in rendered
    assert exc_info.value.diagnostics == (
        compiler_bridge.BridgeDiagnostic(
            severity="error",
            message="not a diagnostic record",
            rendered="not a diagnostic record",
        ),
        compiler_bridge.BridgeDiagnostic(
            severity="error",
            message="valid diagnostic",
            locations=(compiler_bridge.BridgeSourceLocation("kernel.py", 8, 2),),
        ),
    )


def test_typed_bridge_preserves_diagnostics_on_runtime_error(
    monkeypatch, tmp_path
) -> None:
    diagnostic = compiler_bridge.BridgeDiagnostic(
        severity="error",
        message="invalid operation",
        locations=(compiler_bridge.BridgeSourceLocation("kernel.py", 7, 2),),
        rendered="kernel.py:7:2: error: invalid operation",
    )

    def fail_lowering(*_args, **_kwargs):
        raise compiler_bridge.BridgeLoweringError(
            "pipeline failed", diagnostics=(diagnostic,), pass_ir_dump="pass dump"
        )

    monkeypatch.setattr(execution, "lower_tlair_module_to_mlir", fail_lowering)

    with pytest.raises(execution.TlaKernelCompileError) as exc_info:
        execution._run_typed_bridge_to_mlir(
            lowered_module=object(), mlir_path=tmp_path / "lowered.mlir"
        )

    assert exc_info.value.diagnostics == (diagnostic,)
    assert exc_info.value.pass_ir_dump == "pass dump"


def test_lower_tlair_module_to_mlir_rejects_wrong_capsule_name() -> None:
    module = _empty_mlir_module()
    # The module capsule has a valid MLIR name distinct from the pipeline extension name.
    with pytest.raises(ValueError, match="PyCapsule_GetPointer called with incorrect name"):
        compiler_bridge.lower_tlair_module_to_mlir(module, pipeline_extension=module._CAPIPtr)


def test_compile_propagates_inprocess_hivmc_backend_output(
    monkeypatch, tmp_path
) -> None:
    tlair_mlir = "module { tla.func @zero_arg_kernel() { tla.return } }"
    template_bc = tmp_path / "meta_op.aiv.c310.bc"
    template_bc.write_bytes(b"bc")
    diagnostic = compiler_bridge.BridgeDiagnostic(
        severity="error",
        message="typed pipeline failed",
        locations=(compiler_bridge.BridgeSourceLocation("kernel.py", 7, 2),),
        rendered="kernel.py:7:2: error: typed pipeline failed",
    )
    compiled_inputs: list[str] = []

    monkeypatch.setattr(
        base_dsl_mod.BaseDSL,
        "_lower",
        lambda *_args, **_kwargs: _FakeLowered(tlair_mlir, module=object()),
    )
    monkeypatch.setattr(execution, "resolve_bridge_extension_path", lambda: None)
    monkeypatch.setattr(execution, "_tool_version", lambda _path: "test-version")
    monkeypatch.setattr(
        execution, "_get_bc_paths", lambda scope, **_kwargs: str(template_bc.resolve())
    )
    monkeypatch.setattr(
        execution,
        "lower_tlair_module_to_mlir",
        lambda *_args, **_kwargs: compiler_bridge.TlaLoweringResult(
            "module { func.func @zero_arg_kernel() }\n",
            kernel_abi=_zero_arg_kernel_abi(),
            runtime_metadata=KernelRuntimeMetadata("zero_arg_kernel"),
        ),
    )

    def fail_compile(mlir_text, **_kwargs):
        compiled_inputs.append(mlir_text)
        raise compiler_bridge.BridgeLoweringError(
            "typed pipeline failed",
            diagnostics=(diagnostic,),
            compiler_output="bisheng stderr",
        )

    monkeypatch.setattr(execution, "compile_module_to_kernel", fail_compile)

    with pytest.raises(execution.TlaKernelCompileError) as exc_info:
        execution.compile_and_cache(
            _zero_arg_kernel,
            kind="kernel",
            options={},
            compile_option=execution.TlaCompileOption(
                cache_enabled=False, cache_dir=tmp_path / "cache"
            ),
        )

    assert len(compiled_inputs) == 1
    assert exc_info.value.diagnostics == (diagnostic,)
    assert exc_info.value.compiler_output == ("bisheng stderr",)
    verbose = exc_info.value.format(verbose=True)
    assert "typed pipeline failed" in verbose
    assert "bisheng stderr" in verbose


def test_compile_module_to_kernel_preserves_diagnostic_notes(monkeypatch, tmp_path) -> None:
    class _FakeExtension:
        def compile_module_to_kernel(self, *_args, **_kwargs):
            return {
                "success": False,
                "error": "Failed to run the HIVMC pipeline.",
                "compiler_output": "[ERROR] Cannot find bisheng under $PATH",
                "diagnostics": [
                    {
                        "severity": "error",
                        "message": "Failed to compile BiShengLIR for device",
                        "rendered": "bad.mlir:3:1: error: Failed to compile BiShengLIR for device",
                        "locations": [{"filename": "bad.mlir", "line": 3, "column": 1}],
                    },
                    {
                        "severity": "note",
                        "message": "see current operation:",
                        "rendered": "bad.mlir:3:1: note: see current operation:",
                        "locations": [{"filename": "bad.mlir", "line": 3, "column": 1}],
                    },
                ],
            }

    monkeypatch.setattr(
        compiler_bridge, "_load_bridge_extension", lambda: _FakeExtension()
    )

    with pytest.raises(compiler_bridge.BridgeLoweringError) as exc_info:
        compiler_bridge.compile_module_to_kernel(
            object(), output_path=tmp_path / "kernel.o"
        )

    assert [diagnostic.severity for diagnostic in exc_info.value.diagnostics] == [
        "error",
        "note",
    ]
    assert exc_info.value.diagnostics[1].locations == (
        compiler_bridge.BridgeSourceLocation("bad.mlir", 3, 1),
    )
    assert "[ERROR] Cannot find bisheng under $PATH" in str(exc_info.value)


def test_lower_tlair_module_to_mlir_requires_typed_extension(monkeypatch) -> None:
    module = object()

    monkeypatch.setattr(
        compiler_bridge,
        "_load_bridge_extension",
        lambda: (_ for _ in ()).throw(
            compiler_bridge.BridgeUnavailableError("missing typed bridge")
        ),
    )

    with pytest.raises(
        compiler_bridge.BridgeUnavailableError, match="missing typed bridge"
    ):
        compiler_bridge.lower_tlair_module_to_mlir(module)


def test_run_checked_hides_process_detail_unless_verbose(monkeypatch, tmp_path) -> None:
    command = ["ccec", "broken.mlir"]

    def fake_run(*_args, **_kwargs):
        raise execution.subprocess.CalledProcessError(
            2, command, output="backend stdout", stderr="backend stderr"
        )

    monkeypatch.setattr(execution.subprocess, "run", fake_run)

    with pytest.raises(execution.TlaKernelCompileError) as exc_info:
        execution._run_checked(command, label="ccec", cwd=tmp_path)

    assert str(exc_info.value) == "backend stderr\nbackend stdout"
    assert "cmd:" not in str(exc_info.value)
    assert exc_info.value.__cause__ is None
    verbose = exc_info.value.format(verbose=True)
    assert "cmd: ccec broken.mlir" in verbose
    assert "exit code 2" in verbose


def test_run_tla_lowering_to_mlir_propagates_typed_bridge_error(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(
        execution,
        "_run_typed_bridge_to_mlir",
        lambda **_kwargs: (_ for _ in ()).throw(
            execution.TlaKernelCompileError("typed bridge failed")
        ),
    )

    with pytest.raises(execution.TlaKernelCompileError, match="typed bridge failed"):
        execution._run_tla_lowering_to_mlir(
            lowered_module=object(),
            mlir_path=tmp_path / "lowered.mlir",
            compile_option=execution.TlaCompileOption(),
        )


def test_run_tla_lowering_to_mlir_preserves_typed_failure(
    monkeypatch, tmp_path
) -> None:
    diagnostic = compiler_bridge.BridgeDiagnostic(
        severity="error",
        message="typed pipeline failed",
        rendered="kernel.py:7:2: error: typed pipeline failed",
    )
    monkeypatch.setattr(
        execution,
        "_run_typed_bridge_to_mlir",
        lambda **_kwargs: (_ for _ in ()).throw(
            execution.TlaKernelCompileError(
                "typed bridge failed", diagnostics=(diagnostic,)
            )
        ),
    )

    with pytest.raises(execution.TlaKernelCompileError) as exc_info:
        execution._run_tla_lowering_to_mlir(
            lowered_module=object(),
            mlir_path=tmp_path / "lowered.mlir",
            compile_option=execution.TlaCompileOption(),
        )

    assert exc_info.value.diagnostics == (diagnostic,)


def test_resolve_compile_option_from_metadata_updates_kernel_mode():
    updated = execution._resolve_compile_option_from_metadata(
        execution.TlaCompileOption(), KernelRuntimeMetadata("kernel", kernel_mode="aic")
    )
    assert updated.kernel_mode == "aic"
    assert updated.arch_scope == "aic.c310"


def _record_inprocess_compile(
    monkeypatch, tmp_path, template_bc, *, kernel_mode, arch_scope
):
    """Drive one compile, recording the kwargs ``compile_module_to_kernel`` receives."""
    tlair_mlir = "module { tla.func @zero_arg_kernel() { tla.return } }"
    template_bc.write_bytes(b"bc")

    monkeypatch.setattr(
        base_dsl_mod.BaseDSL,
        "_lower",
        lambda *_args, **_kwargs: _FakeLowered(tlair_mlir, module=object()),
    )
    monkeypatch.setattr(execution, "resolve_bridge_extension_path", lambda: None)
    monkeypatch.setattr(execution, "_tool_version", lambda _path: "test-version")
    monkeypatch.setattr(
        execution, "_get_bc_paths", lambda scope, **_kwargs: str(template_bc.resolve())
    )
    monkeypatch.setattr(
        execution,
        "lower_tlair_module_to_mlir",
        lambda *_args, **_kwargs: compiler_bridge.TlaLoweringResult(
            "module { func.func @zero_arg_kernel() }\n",
            kernel_abi=_zero_arg_kernel_abi(),
            runtime_metadata=KernelRuntimeMetadata("zero_arg_kernel"),
        ),
    )

    recorded: list[dict[str, object]] = []

    def fake_compile(mlir_text, *, output_path, **kwargs):
        del mlir_text
        recorded.append({"output_path": output_path, **kwargs})
        Path(output_path).write_bytes(b"obj")
        return compiler_bridge.KernelCompileResult(
            output_path=Path(output_path), compiler_output=""
        )

    monkeypatch.setattr(execution, "compile_module_to_kernel", fake_compile)

    execution.compile_and_cache(
        _zero_arg_kernel,
        kind="kernel",
        options={},
        compile_option=execution.TlaCompileOption(
            kernel_mode=kernel_mode,
            arch_scope=arch_scope,
            cache_enabled=False,
            cache_dir=tmp_path / "cache",
        ),
    )
    assert len(recorded) == 1
    return recorded[0]


def test_append_bisheng_options_links_template_bitcode_for_aic(
    monkeypatch, tmp_path
) -> None:
    template_bc = tmp_path / "meta_op.aic.c310.bc"

    recorded = _record_inprocess_compile(
        monkeypatch, tmp_path, template_bc, kernel_mode="aic", arch_scope="aic.c310"
    )

    assert recorded["bitcode_paths"] == [str(template_bc.resolve())]


def test_append_bisheng_options_links_template_bitcode_for_aiv(
    monkeypatch, tmp_path
) -> None:
    template_bc = tmp_path / "meta_op.aiv.c310.bc"

    recorded = _record_inprocess_compile(
        monkeypatch, tmp_path, template_bc, kernel_mode="aiv", arch_scope="aiv.c310"
    )

    assert recorded["bitcode_paths"] == [str(template_bc.resolve())]


def test_compile_stamps_non_ascii_bitcode_path(monkeypatch, tmp_path) -> None:
    tlair_mlir = "module { tla.func @zero_arg_kernel() { tla.return } }"
    template_bc = tmp_path / "缓存" / "meta_op.aic.print.c310.bc"
    template_bc.parent.mkdir()
    template_bc.write_bytes(b"bc")
    metadata = KernelRuntimeMetadata(
        "zero_arg_kernel",
        kernel_mode="aic",
        uses_scalar_print=True,
        print_argument_layout=("user", "fifo"),
    )

    monkeypatch.setattr(
        base_dsl_mod.BaseDSL,
        "_lower",
        lambda *_args, **_kwargs: _FakeLowered(tlair_mlir, module=object()),
    )
    monkeypatch.setattr(execution, "resolve_bridge_extension_path", lambda: None)
    monkeypatch.setattr(execution, "_tool_version", lambda _path: "test-version")
    monkeypatch.setattr(
        execution, "_get_bc_paths", lambda scope, **_kwargs: str(template_bc.resolve())
    )
    monkeypatch.setattr(
        execution,
        "lower_tlair_module_to_mlir",
        lambda *_args, **_kwargs: compiler_bridge.TlaLoweringResult(
            "module { func.func @zero_arg_kernel() }\n",
            kernel_abi=_zero_arg_kernel_abi(),
            runtime_metadata=metadata,
        ),
    )

    recorded: list[dict[str, object]] = []

    def fake_compile(module, *, output_path, **kwargs):
        del module
        recorded.append(kwargs)
        Path(output_path).write_bytes(b"obj")
        return compiler_bridge.KernelCompileResult(output_path=Path(output_path))

    monkeypatch.setattr(execution, "compile_module_to_kernel", fake_compile)

    execution.compile_and_cache(
        _zero_arg_kernel,
        kind="kernel",
        options={},
        compile_option=execution.TlaCompileOption(
            kernel_mode="aic",
            arch_scope="aic.c310",
            cache_enabled=False,
            cache_dir=tmp_path / "cache",
        ),
    )

    assert recorded[0]["stamp_attrs"] == [
        ("hivm.aic_bitcode", str(template_bc.resolve()))
    ]


def test_compile_consumes_in_memory_lowered_mlir_without_disk_read(
    monkeypatch, tmp_path
) -> None:
    """The typed path compiles the live lowered module in memory.

    The device-compile path must not read ``lowered.mlir`` back from disk, while
    the on-disk artifact is still persisted for cache reload / ``--keep``.
    """
    tlair_mlir = "module { tla.func @zero_arg_kernel() { tla.return } }"
    template_bc = tmp_path / "meta_op.aiv.c310.bc"
    template_bc.write_bytes(b"bc")
    sentinel = "module {\n  func.func @zero_arg_kernel() // in-memory\n}\n"
    module_sentinel = object()

    monkeypatch.setattr(
        base_dsl_mod.BaseDSL,
        "_lower",
        lambda *_args, **_kwargs: _FakeLowered(tlair_mlir, module=module_sentinel),
    )
    monkeypatch.setattr(execution, "resolve_bridge_extension_path", lambda: None)
    monkeypatch.setattr(execution, "_tool_version", lambda _path: "test-version")
    monkeypatch.setattr(
        execution, "_get_bc_paths", lambda scope, **_kwargs: str(template_bc.resolve())
    )
    monkeypatch.setattr(
        execution,
        "lower_tlair_module_to_mlir",
        lambda *_args, **_kwargs: compiler_bridge.TlaLoweringResult(
            sentinel,
            kernel_abi=_zero_arg_kernel_abi(),
            runtime_metadata=KernelRuntimeMetadata("zero_arg_kernel"),
        ),
    )

    seen: dict[str, object] = {}

    def fake_compile(module, *, output_path, **_kwargs):
        seen["module"] = module
        Path(output_path).write_bytes(b"obj")
        return compiler_bridge.KernelCompileResult(output_path=Path(output_path))

    monkeypatch.setattr(execution, "compile_module_to_kernel", fake_compile)

    real_read_text = Path.read_text

    def guard_read_text(self, *args, **kwargs):
        if self.name == "lowered.mlir":
            raise AssertionError(
                "compile path must not read lowered.mlir back from disk"
            )
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", guard_read_text)

    cache_dir = tmp_path / "cache"
    execution.compile_and_cache(
        _zero_arg_kernel,
        kind="kernel",
        options={},
        compile_option=execution.TlaCompileOption(
            kernel_mode="aiv",
            arch_scope="aiv.c310",
            cache_enabled=False,
            cache_dir=cache_dir,
        ),
    )

    # The compiler received the live lowered module object (no handle, no text).
    assert seen["module"] is module_sentinel
    # The on-disk artifact is still written, preserving the original behaviour.
    lowered_artifacts = list(cache_dir.rglob("lowered.mlir"))
    assert len(lowered_artifacts) == 1
    assert real_read_text(lowered_artifacts[0]) == sentinel


def test_compile_uses_in_memory_module_not_text(monkeypatch, tmp_path) -> None:
    """The typed path compiles the live module object directly (no text path)."""
    tlair_mlir = "module { tla.func @zero_arg_kernel() { tla.return } }"
    template_bc = tmp_path / "meta_op.aiv.c310.bc"
    template_bc.write_bytes(b"bc")
    module_sentinel = object()

    monkeypatch.setattr(
        base_dsl_mod.BaseDSL,
        "_lower",
        lambda *_args, **_kwargs: _FakeLowered(tlair_mlir, module=module_sentinel),
    )
    monkeypatch.setattr(execution, "resolve_bridge_extension_path", lambda: None)
    monkeypatch.setattr(execution, "_tool_version", lambda _path: "test-version")
    monkeypatch.setattr(
        execution, "_get_bc_paths", lambda scope, **_kwargs: str(template_bc.resolve())
    )
    monkeypatch.setattr(
        execution,
        "lower_tlair_module_to_mlir",
        lambda *_args, **_kwargs: compiler_bridge.TlaLoweringResult(
            "module { func.func @zero_arg_kernel() }\n",
            kernel_abi=_zero_arg_kernel_abi(),
            runtime_metadata=KernelRuntimeMetadata("zero_arg_kernel"),
        ),
    )

    seen: dict[str, object] = {}

    def fake_module_compile(module, *, output_path, **kwargs):
        seen["module"] = module
        seen["kwargs"] = kwargs
        Path(output_path).write_bytes(b"obj")
        return compiler_bridge.KernelCompileResult(output_path=Path(output_path))

    monkeypatch.setattr(execution, "compile_module_to_kernel", fake_module_compile)

    cache_dir = tmp_path / "cache"
    execution.compile_and_cache(
        _zero_arg_kernel,
        kind="kernel",
        options={},
        compile_option=execution.TlaCompileOption(
            kernel_mode="aiv",
            arch_scope="aiv.c310",
            cache_enabled=False,
            cache_dir=cache_dir,
        ),
    )

    assert seen["module"] is module_sentinel
    assert seen["kwargs"]["stamp_attrs"] == []  # plain kernel => no attrs to stamp
    assert list(cache_dir.rglob("lowered.mlir"))  # artifact still persisted


def test_append_bisheng_options_always_overrides_autosync_to_fused() -> None:
    flags = execution._append_bisheng_options(
        execution.TlaCompileOption(kernel_mode="aiv", arch_scope="aiv.c310")
    )

    assert "--cce-vf-auto-sync=fused" in flags
    assert "-cce-enable-dynamic-misched=true" in flags
    assert "-cce-vf-aa-between-iters=false" in flags


class _TypedPointer:
    dtype = "f32"

    def __init__(self, pointer: int) -> None:
        self._pointer = pointer

    def __c_pointers__(self) -> list[int]:
        return [self._pointer]


def _debug_kernel_abi(launch_args, *, entrypoint: str):
    arguments = []
    offset = 0
    for arg in launch_args:
        offset = (offset + 3) & ~3
        if isinstance(arg, execution.Numeric):
            abi_type = str(type(arg).dtype).lower()
            storage_size = (
                8 if abi_type == "index" else max(1, int(type(arg).width) // 8)
            )
            arguments.append(("scalar", abi_type, abi_type, offset, storage_size, 4))
        else:
            storage_size = 8
            arguments.append(
                ("pointer", "pointer", "!llvm.ptr", offset, storage_size, 4)
            )
        offset += storage_size
    return _kernel_abi(
        *arguments,
        total_size=(offset + 7) & ~7,
        entrypoint=entrypoint,
    )


def _prepared_test_compiled_function(**compiled_fields):
    compiled_fields = dict(compiled_fields)
    option = compiled_fields.pop("compile_option", None)
    mode = compiled_fields.pop("kernel_mode", "aiv")
    option = option or execution.TlaCompileOption(kernel_mode=mode)
    entrypoint = compiled_fields["entrypoint"]
    legacy = compiled_fields.pop("legacy_print", {})
    packer = execution._prepare_abi_packer(
        compiled_fields["kernel_abi"], expected_entrypoint=entrypoint
    )
    pass_ir_dump = compiled_fields.pop("pass_ir_dump", "")
    result = execution._new_jit_compiled_function(
        **compiled_fields,
        compile_option=option,
        pass_ir_dump=pass_ir_dump,
        runtime_metadata=KernelRuntimeMetadata(
            entrypoint,
            kernel_mode=option.kernel_mode,
            aiv_subblock_count=2 if option.kernel_mode == "mix" else 1,
        ),
        abi_packer=packer,
    )
    # Legacy launch protocol tests construct runtime state directly. Compiler
    # metadata tests below exercise the new structured contract separately.
    return jit_executor_mod.JitCompiledFunction(
        jit_module=replace(
            result.jit_module,
            print_config=_legacy_print_config(result.jit_module.print_config, legacy),
        ),
        artifacts=result.artifacts,
    )


def _legacy_print_config(config, changes):
    changes = dict(changes)
    if "is_mixed" in changes:
        changes["mixed_core"] = changes.pop("is_mixed")
    return replace(config, **changes)


def _replace_prepared_test_compiled_function(compiled, **changes):
    option = changes.pop("compile_option", None)
    if option is not None:
        changes["kernel_mode"] = option.kernel_mode
        changes["is_mixed"] = option.kernel_mode == "mix"
        changes["aiv_subblock_count"] = 2 if option.kernel_mode == "mix" else 1
        if (
            compiled.jit_module.print_config.uses_tensor_print
            and option.kernel_mode != "mix"
        ):
            changes["print_helper_core"] = option.kernel_mode
    print_changes = {}
    for key in tuple(changes):
        if key != "kernel_mode":
            print_changes[key] = changes.pop(key)
    return jit_executor_mod.JitCompiledFunction(
        jit_module=replace(
            compiled.jit_module,
            print_config=_legacy_print_config(
                compiled.jit_module.print_config, print_changes
            ),
            **changes,
        ),
        artifacts=compiled.artifacts,
    )


def _debug_print_artifact(tmp_path, *, entrypoint="debug", launch_args=(tla.Int32(7),)):
    return _prepared_test_compiled_function(
        cache_key="cache",
        cache_dir=tmp_path,
        tlair_mlir="",
        lowered_llvm="",
        entrypoint=entrypoint,
        compiler_bridge_path=None,
        kernel_binary_path=tmp_path / "kernel.o",
        kernel_abi=_debug_kernel_abi(launch_args, entrypoint=entrypoint),
        legacy_print={"uses_scalar_print": True},
    )


def _print_tensor_artifact(
    tmp_path,
    *,
    entrypoint="dump",
    shape=(4, 4),
    storage="gm",
    static_length=None,
    mixed=False,
):
    return _prepared_test_compiled_function(
        cache_key="cache",
        cache_dir=tmp_path,
        tlair_mlir="",
        lowered_llvm="",
        entrypoint=entrypoint,
        compiler_bridge_path=None,
        kernel_binary_path=tmp_path / "kernel.o",
        kernel_abi=_kernel_abi(
            ("pointer", "pointer", "!llvm.ptr", 0, 8, 4),
            total_size=8,
            entrypoint=entrypoint,
        ),
        kernel_mode="mix" if mixed else "aiv",
        legacy_print={
            "print_metadata": (
                PrintTensorMetadata(
                    shape,
                    static_length,
                    "f32",
                    storage.upper(),
                    dynamic_execution=static_length is None,
                ),
            ),
            "print_helper_core": "aiv",
            "print_tensor_position": storage.upper()
            if storage in {"l1", "l0c"}
            else None,
        },
    )


def _two_print_tensor_artifact(tmp_path, *, storage="gm"):
    artifact = _print_tensor_artifact(tmp_path, shape=(2, 2), storage=storage)
    return _replace_prepared_test_compiled_function(
        artifact,
        print_metadata=tuple(
            PrintTensorMetadata((2, 2), length, "f32", storage.upper(), call=index)
            for index, length in enumerate((4, 2))
        ),
    )


def _launch_and_capture(
    *,
    artifact,
    compile_option,
    launch_args,
    block_num,
):
    """Run the real executor and expose the captured low-level launch."""
    compiled = (
        artifact
        if artifact.kernel_mode == compile_option.kernel_mode
        else _replace_prepared_test_compiled_function(
            artifact, compile_option=compile_option
        )
    )
    launches = []
    with pytest.MonkeyPatch.context() as monkeypatch:
        _install_fake_launch_context(monkeypatch, device=0, stream=0)
        monkeypatch.setattr(execution, "load_binary", lambda **_kwargs: (11, 12))
        monkeypatch.setattr(
            execution,
            "launch_kernel",
            lambda **kwargs: launches.append(kwargs),
        )
        module = compiled.jit_module
        assert isinstance(module, jit_executor_mod.JitModule)
        if module.print_config.print_metadata is not None:

            def _capture_launch(launch):
                launch()
                return ""

            monkeypatch.setattr(
                execution,
                "_capture_c_stdout",
                _capture_launch,
            )
            monkeypatch.setattr(
                execution,
                "_decode_native_print_tensor_records",
                lambda *_args, **_kwargs: (),
            )
        compiled(
            args=launch_args,
            block_num=block_num,
            stream=0,
        )

    assert len(launches) == 1
    launch = launches[0]
    return types.SimpleNamespace(
        entrypoint=module.entrypoint,
        kernel_mode=module.kernel_mode,
        block_num=launch["block_num"],
        payload=launch["payload"],
        uses_scalar_print=launch["print_config"].uses_scalar_print,
        uses_tensor_print=launch["print_config"].uses_tensor_print,
        is_mixed=launch["print_config"].mixed_core,
        print_tensor_position=launch["print_config"].print_tensor_position,
        device_id=launch.get("device_id"),
    )


def test_print_tensor_workspace_preserves_user_argument_and_uses_abi_marker(
    tmp_path,
) -> None:
    artifact = _print_tensor_artifact(tmp_path)

    plan = _launch_and_capture(
        artifact=artifact,
        compile_option=execution.TlaCompileOption(),
        launch_args=[_TypedPointer(0x1000)],
        block_num=1,
    )

    assert plan.payload == struct.pack(
        "<QQ", 0x1000, execution._PRINT_TENSOR_WORKSPACE_SENTINEL
    )
    assert plan.uses_tensor_print is True


def _install_fake_launch_context(
    monkeypatch, *, device: int = 7, stream: int = 99
) -> None:
    from types import ModuleType

    from catlass.base_dsl.runtime import ascend_stream_adapter as stream_mod

    monkeypatch.setattr(stream_mod, "current_device", lambda: device)
    monkeypatch.setattr(stream_mod, "current_stream", lambda _device: stream)
    # Early ACL availability check while constructing an execute context.
    monkeypatch.setattr(execution, "load_acl", lambda: ModuleType("fake_acl"))


def _execute_kernel_with_new_context(
    artifact,
    *,
    compile_option,
    launch_args,
    launch_kwargs,
):
    """Exercise the low-level launch path through the compiled function."""
    compiled = (
        artifact
        if artifact.kernel_mode == compile_option.kernel_mode
        else _replace_prepared_test_compiled_function(
            artifact, compile_option=compile_option
        )
    )
    return compiled(args=launch_args, **launch_kwargs)


def _install_print_tensor_loader(monkeypatch, output: str) -> None:
    _install_fake_launch_context(monkeypatch, device=1, stream=99)
    monkeypatch.setattr(execution, "load_binary", lambda **kwargs: (11, 12))

    def _launch_kernel(**kwargs) -> None:
        assert kwargs["print_config"].uses_tensor_print is True
        os.write(1, output.encode())

    monkeypatch.setattr(execution, "launch_kernel", _launch_kernel)


def test_execute_kernel_decodes_and_formats_native_print_tensor_for_ordinary_call(
    monkeypatch, tmp_path, capfd
) -> None:
    _install_print_tensor_loader(
        monkeypatch,
        "CANN address=0xdeadbeef\n"
        "tla.print: call=0, block=0, data_type=float32, "
        "position=GM, shape=[2,2] dump_size=4 [0, 1.5, -2, 3]\n",
    )

    _execute_kernel_with_new_context(
        _print_tensor_artifact(tmp_path, shape=(2, 2)),
        compile_option=execution.TlaCompileOption(
            kernel_mode="aic", arch_scope="aic.c310"
        ),
        launch_args=[_TypedPointer(0x1000)],
        launch_kwargs={"block_num": 1},
    )

    assert capfd.readouterr().out == (
        "tla.print dtype=float32 shape=[2,2] count=4 values=[0.0, 1.5, -2.0, 3.0]\n"
    )


@pytest.mark.parametrize("untagged_shape", ("2,2", "4"))
def test_tensor_only_launch_preserves_capture_and_validation_with_a_tag(
    monkeypatch, tmp_path, untagged_shape
) -> None:
    from contextlib import redirect_stdout
    from io import StringIO

    _install_print_tensor_loader(
        monkeypatch,
        "tla.print: call=0, block=0, data_type=float32, "
        f"position=GM, shape=[{untagged_shape}] dump_size=4 [0, 1, 2, 3]\n"
        "tla.print: call=1, block=0, desc=4294967295, data_type=float32, "
        "position=GM, shape=[2,2] dump_size=2 [0, 1]\n",
    )
    artifact = _replace_prepared_test_compiled_function(
        _two_print_tensor_artifact(tmp_path), tensor_tags=((False, 1, 4294967295),)
    )

    def launch():
        _execute_kernel_with_new_context(
            artifact,
            compile_option=execution.TlaCompileOption(
                kernel_mode="aic", arch_scope="aic.c310"
            ),
            launch_args=[_TypedPointer(0x1000)],
            launch_kwargs={"block_num": 1},
        )

    output = StringIO()
    with redirect_stdout(output):
        if untagged_shape == "2,2":
            launch()
        else:
            with pytest.raises(execution.TlaExecutionError, match="unexpected shape records"):
                launch()

    if untagged_shape == "2,2":
        assert output.getvalue() == (
            "tla.print call=0 block=0 dtype=float32 shape=[2,2] "
            "count=4 values=[0.0, 1.0, 2.0, 3.0]\n"
            "tla.print call=1 block=0 desc=4294967295 dtype=float32 "
            "shape=[2,2] count=2 values=[0.0, 1.0]\n"
        )
    else:
        assert output.getvalue() == ""


@pytest.mark.parametrize(("storage", "position"), (("gm", "GM"), ("ub", "UB")))
def test_execute_kernel_formats_combined_calls_and_blocks_in_arrival_order(
    monkeypatch, tmp_path, capfd, storage, position
) -> None:
    _install_print_tensor_loader(
        monkeypatch,
        "tla.print: call=1, block=1, data_type=float32, "
        f"position={position}, shape=[2,2] dump_size=2 [10, 11]\n"
        "tla.print: call=0, block=1, data_type=float32, "
        f"position={position}, shape=[2,2] dump_size=4 [4, 5, 6, 7]\n"
        "tla.print: call=1, block=0, data_type=float32, "
        f"position={position}, shape=[2,2] dump_size=2 [8, 9]\n"
        "tla.print: call=0, block=0, data_type=float32, "
        f"position={position}, shape=[2,2] dump_size=4 [0, 1, 2, 3]\n",
    )

    _execute_kernel_with_new_context(
        _two_print_tensor_artifact(tmp_path, storage=storage),
        compile_option=execution.TlaCompileOption(
            kernel_mode="aic", arch_scope="aic.c310"
        ),
        launch_args=[_TypedPointer(0x1000)],
        launch_kwargs={"block_num": 2},
    )

    assert capfd.readouterr().out == (
        "tla.print call=1 block=1 dtype=float32 shape=[2,2] "
        "count=2 values=[10.0, 11.0]\n"
        "tla.print call=0 block=1 dtype=float32 shape=[2,2] "
        "count=4 values=[4.0, 5.0, 6.0, 7.0]\n"
        "tla.print call=1 block=0 dtype=float32 shape=[2,2] "
        "count=2 values=[8.0, 9.0]\n"
        "tla.print call=0 block=0 dtype=float32 shape=[2,2] "
        "count=4 values=[0.0, 1.0, 2.0, 3.0]\n"
    )


def test_execute_aiv_kernel_formats_calls_blocks_and_subblocks_in_arrival_order(
    monkeypatch, tmp_path, capfd
) -> None:
    identities = (
        (0, 1, 0, "4, 5, 6, 7"),
        (1, 0, 0, "8, 9"),
        (1, 1, 0, "10, 11"),
        (0, 0, 0, "0, 1, 2, 3"),
    )
    output = "".join(
        _identified_print_tensor_record(
            call=call,
            block=block,
            subblock=subblock,
            count=2 if call else 4,
            values=values,
        )
        for call, block, subblock, values in identities
    )
    _install_print_tensor_loader(monkeypatch, output)

    _execute_kernel_with_new_context(
        _two_print_tensor_artifact(tmp_path),
        compile_option=execution.TlaCompileOption(),
        launch_args=[_TypedPointer(0x1000)],
        launch_kwargs={"block_num": 2},
    )

    lines = capfd.readouterr().out.splitlines()
    assert [
        tuple(
            int(value)
            for value in re.search(
                r"call=(\d+) block=(\d+).* subblock=(\d+)", line
            ).groups()
        )
        for line in lines
    ] == [(call, block, subblock) for call, block, subblock, _ in identities]


def _identified_print_tensor_record(
    *,
    call: int = 0,
    block: int = 0,
    native_dtype: str = "float32",
    position: str = "GM",
    shape: str = "2,2",
    count: int = 4,
    values: str = "0, 1, 2, 3",
    subblock: int | None = None,
) -> str:
    rendered_subblock = f"subblock={subblock}, " if subblock is not None else ""
    return (
        f"tla.print: call={call}, block={block}, "
        f"{rendered_subblock}"
        f"data_type={native_dtype}, position={position}, shape=[{shape}] "
        f"dump_size={count} "
        f"[{values}]\n"
    )


def test_print_tensor_parser_retains_logical_subblock() -> None:
    record = execution._parse_native_print_tensor_records(
        _identified_print_tensor_record(subblock=1)
    )[0]

    assert record.subblock == 1


@pytest.mark.parametrize(
    "output",
    (
        "",
        (
            _identified_print_tensor_record(subblock=0)
            + _identified_print_tensor_record(subblock=0)
        ),
    ),
    ids=("no-subblock-output", "repeated-subblock-output"),
)
def test_aiv_print_tensor_record_set_allows_partial_dynamic_output(output) -> None:
    metadata = (execution._PrintTensorMetadata((2, 2), 4, "f32", "GM", call=0),)

    decoded = execution._decode_native_print_tensor_records(
        output,
        metadata=metadata,
        expected_subblocks=(0,),
    )

    assert len(decoded) == (0 if not output else 2)


@pytest.mark.parametrize("subblock", (None, 1), ids=("missing-tag", "wrong-tag"))
def test_aiv_print_tensor_record_set_rejects_invalid_subblock(subblock) -> None:
    metadata = (execution._PrintTensorMetadata((2, 2), 4, "f32", "GM", call=0),)

    with pytest.raises(
        execution.TlaExecutionError, match="unexpected call/block/subblock"
    ):
        execution._decode_native_print_tensor_records(
            _identified_print_tensor_record(subblock=subblock),
            metadata=metadata,
            expected_subblocks=(0,),
        )


def test_mixed_aiv_print_tensor_record_set_allows_one_executed_subblock() -> None:
    metadata = (execution._PrintTensorMetadata((2, 2), 4, "f32", "GM", call=0),)

    decoded = execution._decode_native_print_tensor_records(
        _identified_print_tensor_record(subblock=0),
        metadata=metadata,
        expected_subblocks=(0, 1),
    )

    assert len(decoded) == 1


@pytest.mark.parametrize(
    ("output", "match"),
    (
        (
            _identified_print_tensor_record(call=0)
            + _identified_print_tensor_record(call=7),
            r"unexpected call/block/subblock identities \[\(7, 0, None\)\]",
        ),
        (
            _identified_print_tensor_record(call=0)
            + _identified_print_tensor_record(call=1, block=3),
            r"unexpected call/block/subblock identities \[\(1, 3, None\)\]",
        ),
        (
            _identified_print_tensor_record(call=0, native_dtype="int32")
            + _identified_print_tensor_record(call=1, count=2, values="8, 9"),
            "unexpected native dtype",
        ),
        (
            _identified_print_tensor_record(call=0, position="UB")
            + _identified_print_tensor_record(call=1, count=2, values="8, 9"),
            "unexpected position",
        ),
        (
            _identified_print_tensor_record(call=0, count=3, values="0, 1, 2")
            + _identified_print_tensor_record(call=1, count=2, values="8, 9"),
            "unexpected declared count",
        ),
        (
            _identified_print_tensor_record(values="0, nope, 2, 3")
            + _identified_print_tensor_record(call=1, count=2, values="8, 9"),
            "malformed records",
        ),
        (
            "tla.print: bogus header\n"
            + _identified_print_tensor_record(call=0)
            + _identified_print_tensor_record(call=1, count=2, values="8, 9"),
            "malformed native record",
        ),
        (
            "tla.print: data_type=float32 position=GM dump_size=4 [0, 1, 2, 3]\n",
            "malformed native record",
        ),
    ),
    ids=(
        "unknown-call",
        "out-of-range-block",
        "wrong-dtype",
        "wrong-position",
        "wrong-count",
        "bad-numeric-syntax",
        "extra-header",
        "missing-identity",
    ),
)
def test_print_tensor_record_set_rejects_invalid_output_without_public_lines(
    monkeypatch, tmp_path, capfd, output, match
) -> None:
    _install_print_tensor_loader(monkeypatch, output)

    with pytest.raises(execution.TlaExecutionError, match=match):
        _execute_kernel_with_new_context(
            _two_print_tensor_artifact(tmp_path),
            compile_option=execution.TlaCompileOption(
                kernel_mode="aic", arch_scope="aic.c310"
            ),
            launch_args=[_TypedPointer(0x1000)],
            launch_kwargs={"block_num": 1},
        )

    assert capfd.readouterr().out == ""


@pytest.mark.parametrize(
    ("output", "match"),
    (
        (
            _identified_print_tensor_record(call=9, values="bad")
            + _identified_print_tensor_record(call=0)
            + _identified_print_tensor_record(call=0),
            "malformed records",
        ),
        (
            _identified_print_tensor_record(call=9)
            + _identified_print_tensor_record(call=8)
            + _identified_print_tensor_record(call=0)
            + _identified_print_tensor_record(call=0),
            r"unexpected call/block/subblock identities "
            r"\[\(8, 0, None\), \(9, 0, None\)\]",
        ),
    ),
    ids=("malformed-first", "unexpected-before-repeated"),
)
def test_print_tensor_record_set_has_stable_error_priority_and_sorted_identities(
    output, match
) -> None:
    metadata = (
        execution._PrintTensorMetadata((2, 2), 4, "f32", "GM", call=0),
        execution._PrintTensorMetadata((2, 2), 2, "f32", "GM", call=1),
    )

    with pytest.raises(execution.TlaExecutionError, match=match):
        execution._decode_native_print_tensor_records(
            output, metadata=metadata, block_count=1
        )


def test_print_tensor_capacity_uses_exact_aligned_native_wire_bytes() -> None:
    assert (
        execution._print_tensor_native_wire_bytes(
            execution._PrintTensorMetadata((16,), 1, "f32", "GM")
        )
        == 152
    )
    assert (
        execution._print_tensor_native_wire_bytes(
            execution._PrintTensorMetadata((16,), 16, "f32", "GM")
        )
        == 184
    )
    assert (
        execution._print_tensor_native_wire_bytes(
            execution._PrintTensorMetadata((-1,), None, "f32", "GM")
        )
        == execution._PRINT_TENSOR_FIFO_BYTES - 8
    )
    assert (
        execution._print_tensor_native_wire_bytes(
            execution._PrintTensorMetadata((16,), 16, "f16", "UB")
        )
        == 152
    )
    assert (
        execution._print_tensor_native_wire_bytes(
            execution._PrintTensorMetadata((16,), 16, "i8", "GM")
        )
        == 152
    )


def test_print_tensor_record_set_decodes_mixed_dtypes_per_call() -> None:
    metadata = (
        execution._PrintTensorMetadata((2, 2), 4, "i8", "GM", call=0),
        execution._PrintTensorMetadata((2, 2), 2, "u16", "UB", call=1),
    )
    output = _identified_print_tensor_record(
        call=1,
        native_dtype="uint16",
        position="UB",
        count=2,
        values="0, 65535",
    ) + _identified_print_tensor_record(
        call=0,
        native_dtype="int8",
        values="-128, 127, 0, -1",
    )

    decoded = execution._decode_native_print_tensor_records(output, metadata=metadata)

    assert [values for _, _, values in decoded] == [
        [0, 65535],
        [-128, 127, 0, -1],
    ]


@pytest.mark.parametrize("calls", (1, 2))
@pytest.mark.parametrize(("core_type", "max_blocks"), (("aic", 108), ("aiv", 108)))
def test_print_tensor_workspace_uses_fixed_one_mib_core_records(
    tmp_path, calls, core_type, max_blocks
) -> None:
    artifact = (
        _print_tensor_artifact(tmp_path, shape=(2, 2), static_length=4)
        if calls == 1
        else _two_print_tensor_artifact(tmp_path)
    )

    plan = _launch_and_capture(
        artifact=artifact,
        compile_option=execution.TlaCompileOption(
            kernel_mode=core_type, arch_scope=f"{core_type}.c310"
        ),
        launch_args=[_TypedPointer(0x1000)],
        block_num=max_blocks,
    )
    assert plan.block_num == max_blocks

    with pytest.raises(execution.TlaExecutionError, match="fixed 1 MiB"):
        _launch_and_capture(
            artifact=artifact,
            compile_option=execution.TlaCompileOption(
                kernel_mode=core_type, arch_scope=f"{core_type}.c310"
            ),
            launch_args=[_TypedPointer(0x1000)],
            block_num=max_blocks + 1,
        )


@pytest.mark.parametrize("subblocks", [1, 2])
def test_mixed_aiv_print_tensor_capacity_counts_subblocks(
    tmp_path,
    subblocks,
) -> None:
    artifact = _print_tensor_artifact(tmp_path, storage="ub", mixed=True)
    artifact = _replace_prepared_test_compiled_function(
        artifact, aiv_subblock_count=subblocks
    )
    limit = execution._PRINT_TENSOR_CORE_RECORDS // subblocks
    accepted = _launch_and_capture(
        artifact=artifact,
        compile_option=execution.TlaCompileOption(kernel_mode="mix"),
        launch_args=[_TypedPointer(0x1000)],
        block_num=limit,
    )

    assert accepted.block_num == limit
    with pytest.raises(execution.TlaExecutionError, match="core records"):
        _launch_and_capture(
            artifact=artifact,
            compile_option=execution.TlaCompileOption(kernel_mode="mix"),
            launch_args=[_TypedPointer(0x1000)],
            block_num=limit + 1,
        )


def test_print_tensor_capacity_rejects_static_calls_exceeding_each_core_record(
    tmp_path,
) -> None:
    artifact = _two_print_tensor_artifact(tmp_path)
    artifact = _replace_prepared_test_compiled_function(
        artifact,
        print_metadata=tuple(
            replace(record, shape=(262112,), count=262112)
            for record in artifact.jit_module.print_config.print_metadata
        ),
    )

    with pytest.raises(execution.TlaExecutionError, match="statically executed"):
        _launch_and_capture(
            artifact=artifact,
            compile_option=execution.TlaCompileOption(),
            launch_args=[_TypedPointer(0x1000)],
            block_num=1,
        )


def test_print_tensor_capacity_allows_partial_dynamic_output(
    tmp_path,
) -> None:
    artifact = _two_print_tensor_artifact(tmp_path)
    artifact = _replace_prepared_test_compiled_function(
        artifact,
        print_metadata=(
            replace(
                artifact.jit_module.print_config.print_metadata[0],
                count=None,
                dynamic_execution=True,
            ),
            artifact.jit_module.print_config.print_metadata[1],
        ),
    )
    metadata = artifact.jit_module.print_config.print_metadata
    assert [record.count for record in metadata] == [None, 2]

    with pytest.warns(RuntimeWarning, match="cannot be validated"):
        plan = _launch_and_capture(
            artifact=artifact,
            compile_option=execution.TlaCompileOption(),
            launch_args=[_TypedPointer(0x1000)],
            block_num=1,
        )

    assert plan.block_num == 1


def test_print_tensor_capacity_warns_for_dynamic_control_flow(tmp_path) -> None:
    artifact = _two_print_tensor_artifact(tmp_path)
    artifact = _replace_prepared_test_compiled_function(
        artifact,
        print_metadata=(
            replace(
                artifact.jit_module.print_config.print_metadata[0],
                dynamic_execution=True,
            ),
            artifact.jit_module.print_config.print_metadata[1],
        ),
    )
    metadata = artifact.jit_module.print_config.print_metadata
    assert metadata[0].dynamic_execution is True

    with pytest.warns(RuntimeWarning, match="runtime control flow"):
        plan = _launch_and_capture(
            artifact=artifact,
            compile_option=execution.TlaCompileOption(),
            launch_args=[_TypedPointer(0x1000)],
            block_num=1,
        )

    assert plan.block_num == 1


@pytest.mark.parametrize("core_type", ("aic", "aiv"))
def test_print_tensor_launch_accepts_multiblock_block_num(tmp_path, core_type) -> None:
    plan = _launch_and_capture(
        artifact=_print_tensor_artifact(tmp_path),
        compile_option=execution.TlaCompileOption(
            kernel_mode=core_type, arch_scope=f"{core_type}.c310"
        ),
        launch_args=[_TypedPointer(0x1000)],
        block_num=2,
    )

    assert plan.block_num == 2
    assert plan.uses_tensor_print is True


def test_compiled_function_prepares_print_metadata_once(monkeypatch, tmp_path) -> None:
    compiled = _print_tensor_artifact(tmp_path)
    metadata = compiled.jit_module.print_config.print_metadata
    _install_fake_launch_context(monkeypatch, device=0, stream=0)
    monkeypatch.setattr(execution, "load_binary", lambda **_kwargs: (11, 12))
    monkeypatch.setattr(execution, "launch_kernel", lambda **_kwargs: None)

    def _capture_launch(launch):
        launch()
        return ""

    monkeypatch.setattr(
        execution,
        "_capture_c_stdout",
        _capture_launch,
    )
    monkeypatch.setattr(
        execution,
        "_decode_native_print_tensor_records",
        lambda *_args, **_kwargs: (),
    )

    for _ in range(2):
        compiled(
            args=[_TypedPointer(0x1000)],
            block_num=1,
            stream=0,
        )

    assert compiled.jit_module.print_config.print_metadata is metadata


@pytest.mark.parametrize(
    ("block_num", "accepted"),
    (
        (65536, True),
        (65537, False),
        (0, False),
        (-1, False),
    ),
)
def test_print_tensor_launch_checks_16_bit_block_identity(block_num, accepted) -> None:
    if accepted:
        assert execution._checked_print_tensor_block_count(block_num) == block_num
    else:
        with pytest.raises(execution.TlaExecutionError, match="16-bit block"):
            execution._checked_print_tensor_block_count(block_num)


def test_mixed_print_tensor_workspace_keeps_trailing_marker(tmp_path) -> None:
    plan = _launch_and_capture(
        artifact=_print_tensor_artifact(tmp_path, storage="ub", mixed=True),
        compile_option=execution.TlaCompileOption(kernel_mode="mix"),
        launch_args=[_TypedPointer(0x1000)],
        block_num=1,
    )

    assert plan.entrypoint == "dump"
    assert plan.payload == struct.pack(
        "<QQ", 0x1000, execution._PRINT_TENSOR_WORKSPACE_SENTINEL
    )
    assert plan.uses_tensor_print is True
    assert plan.is_mixed is True


def test_execute_mixed_aiv_print_preserves_position_and_subblocks(
    monkeypatch, tmp_path, capfd
) -> None:
    _install_print_tensor_loader(
        monkeypatch,
        _identified_print_tensor_record(subblock=1, position="UB", values="4, 5, 6, 7")
        + _identified_print_tensor_record(
            subblock=0, position="UB", values="0, 1, 2, 3"
        ),
    )

    _execute_kernel_with_new_context(
        _print_tensor_artifact(tmp_path, shape=(2, 2), storage="ub", mixed=True),
        compile_option=execution.TlaCompileOption(kernel_mode="mix"),
        launch_args=[_TypedPointer(0x1000)],
        launch_kwargs={"block_num": 1},
    )

    assert capfd.readouterr().out.splitlines() == [
        "tla.print dtype=float32 position=UB subblock=1 "
        "shape=[2,2] count=4 values=[4.0, 5.0, 6.0, 7.0]",
        "tla.print dtype=float32 position=UB subblock=0 "
        "shape=[2,2] count=4 values=[0.0, 1.0, 2.0, 3.0]",
    ]


def test_execute_mixed_aic_print_omits_subblock(monkeypatch, tmp_path, capfd) -> None:
    _install_print_tensor_loader(monkeypatch, _identified_print_tensor_record())
    artifact = _replace_prepared_test_compiled_function(
        _print_tensor_artifact(tmp_path, shape=(2, 2), mixed=True),
        print_helper_core="aic",
    )

    _execute_kernel_with_new_context(
        artifact,
        compile_option=execution.TlaCompileOption(kernel_mode="mix"),
        launch_args=[_TypedPointer(0x1000)],
        launch_kwargs={"block_num": 1},
    )

    assert capfd.readouterr().out == (
        "tla.print dtype=float32 position=GM shape=[2,2] count=4 "
        "values=[0.0, 1.0, 2.0, 3.0]\n"
    )


@pytest.mark.parametrize(
    ("launch_args", "expected_user_payload"),
    [
        (
            [_TypedPointer(0x1000), _TypedPointer(0x2000)],
            struct.pack("<QQ", 0x1000, 0x2000),
        ),
        ([tla.Int32(7), _TypedPointer(0x1000)], struct.pack("<i4xQ", 7, 0x1000)),
        ([_TypedPointer(0x1000), tla.Int32(7)], struct.pack("<Qi4x", 0x1000, 7)),
        (
            [tla.Int32(7), tla.Int32(9), _TypedPointer(0x1000)],
            struct.pack("<iiQ", 7, 9, 0x1000),
        ),
    ],
    ids=["pointer-pointer", "scalar-pointer", "pointer-scalar", "multi-scalar-pointer"],
)
def test_debug_print_workspace_preserves_normal_user_argument_slots(
    tmp_path, launch_args, expected_user_payload
) -> None:
    artifact = _debug_print_artifact(tmp_path, launch_args=launch_args)

    plan = _launch_and_capture(
        artifact=artifact,
        compile_option=execution.TlaCompileOption(),
        launch_args=launch_args,
        block_num=1,
    )

    assert plan.payload == expected_user_payload + struct.pack(
        "<Q", int.from_bytes(b"TLA_PRNT", byteorder="big")
    )
    assert plan.uses_scalar_print is True


def test_non_print_kernel_keeps_normal_pointer_payload(tmp_path) -> None:
    launch_args = [_TypedPointer(0x1000), _TypedPointer(0x2000)]
    artifact = _prepared_test_compiled_function(
        cache_key="cache",
        cache_dir=tmp_path,
        tlair_mlir="module { func.func @plain() }",
        lowered_llvm="module { func.func @plain() }",
        entrypoint="plain",
        compiler_bridge_path=None,
        kernel_binary_path=tmp_path / "kernel.o",
        kernel_abi=_debug_kernel_abi(launch_args, entrypoint="plain"),
    )

    plan = _launch_and_capture(
        artifact=artifact,
        compile_option=execution.TlaCompileOption(),
        launch_args=launch_args,
        block_num=1,
    )

    assert plan.payload == struct.pack("<QQ", 0x1000, 0x2000)
    assert plan.uses_scalar_print is False


def test_bc_build_identity_invalidates_counter_b64_and_simt_math_kernels(
    monkeypatch, tmp_path
):
    from catlass import bc_compile

    tools = tmp_path / "bin"
    tools.mkdir()
    ccec = tools / "ccec"
    ccec.write_bytes(b"first compiler")
    (tools / "llvm-link").touch()
    monkeypatch.setenv("ASCEND_HOME_PATH", str(tmp_path))
    kwargs = dict(
        entrypoint="kernel",
        compile_option=execution.TlaCompileOption(),
        compiler_bridge_path=None,
        target=execution.TlaKernelTarget("aiv.c310", "c310", "aiv", "dav-c310-vec"),
    )
    stubs = tmp_path / "stubs"
    for relative_path in bc_compile._CACHE_SOURCE_FILES:
        source = stubs / relative_path
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("original source")
    monkeypatch.setattr(
        bc_compile, "_resolve_paths", lambda: bc_compile.BCPaths(stubs, tmp_path, stubs)
    )
    ordinary = execution._cache_key(tlair_mlir="module {}", **kwargs)
    counter = execution._cache_key(tlair_mlir="tla.arch.get_system_cycle", **kwargs)
    signed = '"tla.adds"(%x, %s) : (!tla.vector<32xi64>, i64) -> !tla.vector<32xi64>'
    unsigned = '"tla.bitwise_not"(%x) : (!tla.vector<?xui64>) -> !tla.vector<?xui64>'
    load = '"tla.load"(%src) : (!tla.tensor<...>) -> !tla.vector<32xi64>'
    scalar = '"arith.addi"(%a, %b) : (i64, i64) -> i64'
    before = {
        ir: execution._cache_key(tlair_mlir=ir, **kwargs)
        for ir in (signed, unsigned, load, scalar)
    }
    (stubs / "Vector" / "basic_arithmetic.cpp").write_text("changed arithmetic")
    assert execution._cache_key(tlair_mlir=signed, **kwargs) != before[signed]
    assert execution._cache_key(tlair_mlir=unsigned, **kwargs) != before[unsigned]
    assert execution._cache_key(tlair_mlir=load, **kwargs) == before[load]
    assert execution._cache_key(tlair_mlir=scalar, **kwargs) == before[scalar]
    after_arithmetic_change = execution._cache_key(
        tlair_mlir="tla.arch.get_system_cycle", **kwargs
    )
    assert after_arithmetic_change != counter
    (stubs / "Cube" / "system_counter.cpp").write_text("changed source")
    assert execution._cache_key(tlair_mlir="module {}", **kwargs) == ordinary
    after_source_change = execution._cache_key(
        tlair_mlir="tla.arch.get_system_cycle", **kwargs
    )
    assert after_source_change != after_arithmetic_change
    ccec.write_bytes(b"a different compiler")
    assert execution._cache_key(tlair_mlir="module {}", **kwargs) == ordinary
    assert (
        execution._cache_key(tlair_mlir="tla.arch.get_system_cycle", **kwargs)
        != after_source_change
    )
    compare = '"tla.cmp"(%x, %y) : (!tla.vector_x2<ui64>, !tla.vector_x2<ui64>) -> !tla.mask<64>'
    compare_key = execution._cache_key(tlair_mlir=compare, **kwargs)
    compare_single = '"tla.cmp"(%x, %y) : (!tla.vector<32xui64>, !tla.vector<32xui64>) -> !tla.mask<32>'
    compare_single_key = execution._cache_key(tlair_mlir=compare_single, **kwargs)
    (stubs / "Vector" / "vec_b64_2xvl.cpp").write_text("changed double-VL comparison")
    assert execution._cache_key(tlair_mlir=compare, **kwargs) != compare_key
    assert execution._cache_key(tlair_mlir=compare_single, **kwargs) == compare_single_key
    assert execution._cache_key(tlair_mlir=load, **kwargs) == before[load]

    pack_x2 = '"tla.pack"(%x) : (!tla.vector_x2<ui64>) -> !tla.vector<64xui32>'
    pack_key = execution._cache_key(tlair_mlir=pack_x2, **kwargs)
    unpack_x2 = '"tla.unpack"(%x) : (!tla.vector<64xui32>) -> !tla.vector_x2<ui64>'
    unpack_key = execution._cache_key(tlair_mlir=unpack_x2, **kwargs)
    (stubs / "Vector" / "pack_reg.cpp").write_text("changed double-VL pack and unpack")
    assert execution._cache_key(tlair_mlir=pack_x2, **kwargs) != pack_key
    assert execution._cache_key(tlair_mlir=unpack_x2, **kwargs) != unpack_key

    wide_load = '"tla.load_x2"(%x) : (!tla.tensor<...>) -> !tla.vector_x2<ui64>'
    wide_load_key = execution._cache_key(tlair_mlir=wide_load, **kwargs)
    (stubs / "Vector" / "vec_b64_2xvl.cpp").write_text("changed register-pair helper")
    assert execution._cache_key(tlair_mlir=wide_load, **kwargs) != wide_load_key
    assert execution._cache_key(tlair_mlir=load, **kwargs) == before[load]

    simt_math_ops = [
        f'"tla.simt_{name}"(%x) : (f32) -> f32'
        for name in ("sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "erfc", "erfinv", "expm1")
    ] + [
        '"tla.simt_signbit"(%x) : (f32) -> i32',
        '"tla.arch.popc"(%x) : (i32) -> i32',
    ]
    simt_math_ops.extend(f'"tla.simt_{name}"(%x) : (f32) -> i1' for name in ("isnan", "isinf", "isfinite"))
    simt_math_keys = {
        ir: execution._cache_key(tlair_mlir=ir, **kwargs) for ir in simt_math_ops
    }
    (stubs / "Vector" / "simt_math.cpp").write_text("changed simt math")
    for ir, key in simt_math_keys.items():
        assert execution._cache_key(tlair_mlir=ir, **kwargs) != key, ir

    for name, ir in (
        ("log1p", '"tla.simt_log1p"(%x) : (f32) -> f32'),
        ("rsqrt", '"tla.simt_rsqrt"(%x) : (f32) -> f32'),
        ("fma", '"tla.simt_fma"(%x, %y, %z) : (f32, f32, f32) -> f32'),
        ("rem", '"tla.simt_rem"(%x, %y) : (f32, f32) -> f32'),
    ):
        key = execution._cache_key(tlair_mlir=ir, **kwargs)
        (stubs / "Vector" / f"simt_{name}.cpp").write_text(f"changed {name}")
        assert execution._cache_key(tlair_mlir=ir, **kwargs) != key, ir

    rem = '"tla.simt_rem"(%x, %y) : (f32, f32) -> f32'
    rem_key = execution._cache_key(tlair_mlir=rem, **kwargs)
    monkeypatch.setattr(bc_compile, "_SIMT_REM_COMPILE_REVISION", "simt-rem-test-revision")
    assert execution._cache_key(tlair_mlir=rem, **kwargs) != rem_key
    assert execution._cache_key(tlair_mlir=load, **kwargs) == before[load]
    assert execution._cache_key(tlair_mlir="module {}", **kwargs) == ordinary


def test_cache_key_uses_ir_and_debug_print_workspace_abi_revision(
    monkeypatch,
) -> None:
    target = execution.TlaKernelTarget("aiv.c310", "c310", "aiv", "dav-c310-vec")
    compile_option = execution.TlaCompileOption()
    monkeypatch.setattr(execution, "_tool_version", lambda _path: "test")
    monkeypatch.setattr(execution, "_tool_fingerprint", lambda _path: "test")

    plain_key = execution._cache_key(
        tlair_mlir="module { func.func @kernel() }",
        entrypoint="kernel",
        compile_option=compile_option,
        compiler_bridge_path=None,
        target=target,
    )
    same_plain_key = execution._cache_key(
        tlair_mlir="module { func.func @kernel() }",
        entrypoint="kernel",
        compile_option=compile_option,
        compiler_bridge_path=None,
        target=target,
    )
    debug_key = execution._cache_key(
        tlair_mlir="module { tla.debug_print %value : i32 }",
        entrypoint="kernel",
        compile_option=compile_option,
        compiler_bridge_path=None,
        target=target,
    )

    assert plain_key == same_plain_key
    assert debug_key != plain_key
    monkeypatch.setattr(
        execution,
        "_DEBUG_PRINT_WORKSPACE_ABI_REVISION",
        "debug-print-workspace-i64-v0",
    )
    assert (
        execution._cache_key(
            tlair_mlir="module { func.func @kernel() }",
            entrypoint="kernel",
            compile_option=compile_option,
            compiler_bridge_path=None,
            target=target,
        )
        != plain_key
    )


def test_cache_key_uses_print_tensor_workspace_abi_revision(
    monkeypatch,
) -> None:
    target = execution.TlaKernelTarget("aiv.c310", "c310", "aiv", "dav-c310-vec")
    compile_option = execution.TlaCompileOption()
    monkeypatch.setattr(execution, "_tool_version", lambda _path: "test")
    monkeypatch.setattr(execution, "_tool_fingerprint", lambda _path: "test")
    kwargs = {
        "tlair_mlir": (
            'module { "tla.print_tensor"(%value, %length) '
            "<{shape = array<i64: 4, 4>}> "
            ": (!tla.tensor, i64) -> () }"
        ),
        "entrypoint": "kernel",
        "compile_option": compile_option,
        "compiler_bridge_path": None,
        "target": target,
    }
    key = execution._cache_key(**kwargs)

    monkeypatch.setattr(
        execution,
        "_PRINT_TENSOR_WORKSPACE_ABI_REVISION",
        "print-tensor-workspace-i64-v0",
    )

    assert execution._cache_key(**kwargs) != key


@pytest.mark.parametrize("manifest_revision", [None, "debug-print-workspace-i64-v0"])
def test_debug_print_workspace_abi_manifest_requires_current_revision(
    manifest_revision,
) -> None:
    manifest = {}
    if manifest_revision is not None:
        manifest["debug_print_workspace_abi_revision"] = manifest_revision

    assert not execution._cache_manifest_has_current_debug_print_workspace_abi(manifest)
    manifest["debug_print_workspace_abi_revision"] = (
        execution._DEBUG_PRINT_WORKSPACE_ABI_REVISION
    )
    assert execution._cache_manifest_has_current_debug_print_workspace_abi(manifest)


@pytest.mark.parametrize("manifest_revision", [None, "print-tensor-workspace-i64-v0"])
def test_print_tensor_workspace_abi_manifest_requires_current_revision(
    manifest_revision,
) -> None:
    manifest = {}
    if manifest_revision is not None:
        manifest["print_tensor_workspace_abi_revision"] = manifest_revision

    assert not execution._cache_manifest_has_current_print_tensor_workspace_abi(
        manifest
    )
    manifest["print_tensor_workspace_abi_revision"] = (
        execution._PRINT_TENSOR_WORKSPACE_ABI_REVISION
    )
    assert execution._cache_manifest_has_current_print_tensor_workspace_abi(manifest)


@pytest.mark.parametrize("tunnel_revision", [None, "debug-tunnel-state-i64-v0"])
def test_combined_workspace_abi_manifest_requires_current_tunnel_revision(
    tunnel_revision,
) -> None:
    manifest = {
        "debug_print_workspace_abi_revision": (
            execution._DEBUG_PRINT_WORKSPACE_ABI_REVISION
        ),
        "print_tensor_workspace_abi_revision": (
            execution._PRINT_TENSOR_WORKSPACE_ABI_REVISION
        ),
    }
    if tunnel_revision is not None:
        manifest["debug_tunnel_state_abi_revision"] = tunnel_revision

    assert not execution._cache_manifest_has_current_workspace_abis(manifest)
    manifest["debug_tunnel_state_abi_revision"] = (
        execution._DEBUG_TUNNEL_STATE_ABI_REVISION
    )
    assert execution._cache_manifest_has_current_workspace_abis(manifest)


def _kernel_abi(
    *arguments: tuple[str, str, str, int, int, int],
    total_size: int,
    entrypoint: str = "kernel",
) -> compiler_bridge.KernelAbiLayout:
    def scalar_descriptor(
        abi_type: str,
    ) -> compiler_bridge.KernelAbiScalarDescriptor | None:
        if abi_type == "pointer":
            return None
        if abi_type == "index":
            return compiler_bridge.KernelAbiScalarDescriptor(
                compiler_bridge.KernelAbiScalarCategory.INDEX, 64, None, None
            )
        if abi_type in {"f16", "bf16", "f32"}:
            return compiler_bridge.KernelAbiScalarDescriptor(
                compiler_bridge.KernelAbiScalarCategory.FLOAT,
                int(abi_type[-2:]),
                None,
                compiler_bridge.KernelAbiFloatFormat(abi_type),
            )
        signedness = (
            compiler_bridge.KernelAbiIntegerSignedness.SIGNED
            if abi_type.startswith("si")
            else compiler_bridge.KernelAbiIntegerSignedness.UNSIGNED
            if abi_type.startswith("ui")
            else compiler_bridge.KernelAbiIntegerSignedness.SIGNLESS
        )
        return compiler_bridge.KernelAbiScalarDescriptor(
            compiler_bridge.KernelAbiScalarCategory.INTEGER,
            int(abi_type.lstrip("sui")),
            signedness,
            None,
        )

    return compiler_bridge.KernelAbiLayout(
        schema_version=3,
        entrypoint=entrypoint,
        total_size=total_size,
        arguments=tuple(
            compiler_bridge.KernelAbiArgument(
                index=index,
                kind=compiler_bridge.KernelAbiArgumentKind(kind),
                scalar=scalar_descriptor(abi_type),
                mlir_type=mlir_type,
                offset=offset,
                storage_size=storage_size,
                alignment=alignment,
            )
            for index, (
                kind,
                abi_type,
                mlir_type,
                offset,
                storage_size,
                alignment,
            ) in enumerate(arguments)
        ),
    )


@pytest.mark.parametrize(
    ("tlair_mlir", "has_e8m0_cast"),
    [
        ("module {}", False),
        (
            '%bytes = "tla.load"(%src) : (!tla.tensor) -> !tla.vector<256x!tla.f8e8m0>\n'
            '%half = "tla.cast"(%float) : (!tla.vector<64xf32>) -> !tla.vector<128xf16>',
            False,
        ),
        (
            '%scale = "tla.cast"(%bytes) <{trait = array<i32: 0, 2, 4>}> '
            ": (!tla.vector<256x!tla.f8e8m0>) -> !tla.vector<128xbf16>",
            True,
        ),
        (
            '%bytes = "tla.cast"(%scale) <{trait = array<i32: 0, 2, 4>}> '
            ": (!tla.vector<128xbf16>) -> !tla.vector<256x!tla.f8e8m0>",
            True,
        ),
    ],
)
def test_online_cache_key_serializes_kernel_abi_version(
    monkeypatch, tmp_path, tlair_mlir, has_e8m0_cast
) -> None:
    payloads: list[dict[str, object]] = []
    json_dumps = execution.json.dumps

    def capture_payload(payload, **kwargs):
        payloads.append(payload)
        return json_dumps(payload, **kwargs)

    monkeypatch.setattr(execution.json, "dumps", capture_payload)
    monkeypatch.setattr(execution, "_tool_fingerprint", lambda _path: "fingerprint")
    monkeypatch.setattr(execution, "_tool_version", lambda _path: "version")

    compile_option = execution.TlaCompileOption()
    execution._cache_key(
        tlair_mlir=tlair_mlir,
        entrypoint="kernel",
        compile_option=compile_option,
        compiler_bridge_path=tmp_path / "bridge.so",
        target=execution.TlaKernelTarget(
            arch_scope="aiv.c310",
            target_arch="c310",
            core_type="aiv",
            cce_arch="dav-c310-vec",
        ),
    )

    assert len(payloads) == 1
    assert payloads[0]["cache_abi_version"] == execution._ONLINE_CACHE_ABI_VERSION
    if has_e8m0_cast:
        assert payloads[0]["e8m0_cast_revision"] == 2
    else:
        assert "e8m0_cast_revision" not in payloads[0]
    assert "runtime_argument_tree_schemas" not in payloads[0]
    assert "runtime_argument_tree_protocol_version" not in payloads[0]


@pytest.mark.parametrize(
    ("scalar", "mlir_type", "storage_size", "expected"),
    [
        (tla.Int8(-91), "i8", 1, bytes.fromhex("a5")),
        (tla.Int16(-16657), "i16", 2, bytes.fromhex("efbe")),
        (tla.UInt16(0xBEEF), "i16", 2, bytes.fromhex("efbe")),
        (tla.Int32(-559038737), "i32", 4, bytes.fromhex("efbeadde")),
        (
            tla.Int64(-0x112233445566778),
            "i64",
            8,
            (-0x112233445566778).to_bytes(8, "little", signed=True),
        ),
        (tla.Float16(1.5), "f16", 2, bytes.fromhex("003e")),
        (tla.BFloat16(1.5), "bf16", 2, bytes.fromhex("c03f")),
        (tla.Float32(1.25), "f32", 4, bytes.fromhex("0000a03f")),
    ],
)
def test_pack_launch_args_writes_typed_scalar_bits_at_declared_width(
    scalar, mlir_type: str, storage_size: int, expected: bytes
) -> None:
    layout = _kernel_abi(
        ("scalar", mlir_type, mlir_type, 0, storage_size, 4), total_size=8
    )
    payload = execution._pack_launch_args([scalar], layout)

    assert len(payload) == 8
    assert payload == expected + bytes(8 - storage_size)


@pytest.mark.parametrize(
    ("value", "abi_type", "mlir_type", "storage_size", "expected"),
    [
        (False, "i1", "i1", 1, bytes.fromhex("00")),
        (True, "i1", "i1", 1, bytes.fromhex("01")),
        (17, "i32", "i32", 4, struct.pack("<i", 17)),
        (-17, "i32", "i32", 4, struct.pack("<i", -17)),
        (-(1 << 31), "i32", "i32", 4, struct.pack("<i", -(1 << 31))),
        ((1 << 31) - 1, "i32", "i32", 4, struct.pack("<i", (1 << 31) - 1)),
        (1.25, "f32", "f32", 4, bytes.fromhex("0000a03f")),
    ],
)
def test_pack_launch_args_writes_plain_python_scalar_bits_from_descriptor(
    value,
    abi_type: str,
    mlir_type: str,
    storage_size: int,
    expected: bytes,
) -> None:
    layout = _kernel_abi(
        ("scalar", abi_type, mlir_type, 0, storage_size, 4), total_size=8
    )

    payload = execution._pack_launch_args([value], layout)

    assert payload == expected + bytes(8 - storage_size)


@pytest.mark.parametrize("value", [-(1 << 31) - 1, 1 << 31])
def test_pack_launch_args_rejects_plain_python_int32_overflow(value: int) -> None:
    layout = _kernel_abi(("scalar", "i32", "i32", 0, 4, 4), total_size=8)

    with pytest.raises(execution.TlaUnsupportedAbiError, match="fit"):
        execution._pack_launch_args([value], layout)


@pytest.mark.parametrize(
    ("value", "abi_type", "mlir_type", "storage_size"),
    [
        (1, "index", "index", 8),
        (1, "si32", "si32", 4),
        (1, "i64", "i64", 8),
        (1.0, "f16", "f16", 2),
        (1.0, "bf16", "bf16", 2),
        (True, "index", "index", 8),
        (1, "i1", "i1", 1),
    ],
)
def test_pack_launch_args_rejects_plain_python_scalar_descriptor_mismatch(
    value, abi_type: str, mlir_type: str, storage_size: int
) -> None:
    layout = _kernel_abi(
        ("scalar", abi_type, mlir_type, 0, storage_size, 4), total_size=8
    )

    with pytest.raises(execution.TlaUnsupportedAbiError, match="does not match"):
        execution._pack_launch_args([value], layout)


@pytest.mark.parametrize("value", [False, 1, 1.0])
def test_pack_launch_args_rejects_plain_python_scalar_for_pointer(value) -> None:
    layout = _kernel_abi(("pointer", "pointer", "!llvm.ptr", 0, 8, 4), total_size=8)

    with pytest.raises(execution.TlaUnsupportedAbiError, match="pointer"):
        execution._pack_launch_args([value], layout)


class _HostInt(int):
    pass


class _HostFloat(float):
    pass


class _HostEnum(IntEnum):
    THREE = 3


@pytest.mark.parametrize(
    "abi_type,pack_format,valid,invalid",
    [
        ("i1", "?", False, [1, tla.Int8(1), "yes"]),
        ("i32", "i", 3, [1.0, True, 2**31, -(2**31) - 1, tla.Int64(3)]),
        ("f32", "f", 3.0, [1, True, 1e100, tla.Float16(3)]),
        ("i32", "i", _HostInt(3), [_HostInt(2**31), 1.0, True]),
        ("i32", "i", _HostEnum.THREE, [True, 3.0, 2**31]),
        ("f32", "f", _HostFloat(3), [_HostFloat(1e100), 3, True]),
        ("ui8", "B", tla.UInt8(255), [1, tla.Int8(1), tla.UInt16(1)]),
        ("ui32", "I", tla.UInt32(2**32 - 1), [1, tla.Int32(1), tla.UInt16(1)]),
        ("i64", "q", tla.Int64(-3), [1, tla.Int32(1)]),
        ("f16", "e", tla.Float16(3), [3.0, tla.Float32(3)]),
        ("f32", "f", tla.Float32(3), [3, tla.Float16(3)]),
    ],
)
def test_pack_launch_args_checks_scalar_types_and_ranges(
    abi_type, pack_format, valid, invalid
):
    size = struct.calcsize("<" + pack_format)
    layout = _kernel_abi(("scalar", abi_type, abi_type, 0, size, 4), total_size=8)
    value = valid.value if isinstance(valid, tla.Numeric) else valid
    expected = struct.pack("<" + pack_format, value) + bytes(8 - size)
    assert execution._pack_launch_args([valid], layout) == expected
    for value in invalid:
        with pytest.raises(execution.TlaUnsupportedAbiError):
            execution._pack_launch_args([value], layout)


def test_pack_scalar_argument_rejects_float_descriptor_without_format() -> None:
    descriptor = compiler_bridge.KernelAbiScalarDescriptor(
        compiler_bridge.KernelAbiScalarCategory.FLOAT,
        32,
        None,
        compiler_bridge.KernelAbiFloatFormat.F32,
    )
    object.__setattr__(descriptor, "float_format", None)

    with pytest.raises(
        execution.TlaUnsupportedAbiError,
        match="float scalar f32 has no format",
    ):
        execution._pack_scalar_argument(tla.Float32(1.0), descriptor, "f32", 4)


def test_pack_launch_args_rejects_missing_layout_after_validation(
    monkeypatch,
) -> None:
    monkeypatch.setattr(execution, "_validate_kernel_abi_layout", lambda _layout: None)

    with pytest.raises(
        execution.TlaUnsupportedAbiError,
        match="kernel ABI layout is missing",
    ):
        execution._pack_launch_args([], None)


def test_pack_launch_args_rejects_scalar_argument_without_descriptor(
    monkeypatch,
) -> None:
    layout = compiler_bridge.KernelAbiLayout(
        schema_version=3,
        entrypoint="kernel",
        total_size=8,
        arguments=(
            compiler_bridge.KernelAbiArgument(
                index=0,
                kind=compiler_bridge.KernelAbiArgumentKind.SCALAR,
                scalar=None,
                mlir_type="i32",
                offset=0,
                storage_size=4,
                alignment=4,
            ),
        ),
    )
    monkeypatch.setattr(execution, "_validate_kernel_abi_layout", lambda _layout: None)

    with pytest.raises(
        execution.TlaUnsupportedAbiError,
        match="scalar argument 0 has no scalar descriptor",
    ):
        execution._pack_launch_args([tla.Int32(1)], layout)


def test_pack_launch_args_naturally_aligns_trailing_host_pointer() -> None:
    class _Ptr:
        def __init__(self, value: int) -> None:
            self.value = value

        def __c_pointers__(self):
            return [self.value]

    layout = _kernel_abi(
        ("pointer", "pointer", "memref<8xi32>", 0, 8, 4),
        ("scalar", "i16", "i16", 8, 2, 4),
        ("pointer", "pointer", "memref<8xi32>", 12, 8, 4),
        total_size=24,
    )
    payload = execution._pack_launch_args(
        [
            _Ptr(0x1111111122222222),
            tla.Int16(-16657),
            _Ptr(0x3333333344444444),
        ],
        layout,
    )

    assert payload == (
        struct.pack("<Q", 0x1111111122222222)
        + bytes.fromhex("efbe000000000000")
        + struct.pack("<Q", 0x3333333344444444)
    )


def test_pack_launch_args_builds_dynamic_memref_fields_once_per_tensor() -> None:
    class _DynamicTensor:
        def __init__(self) -> None:
            self.build_calls = 0

        def build_memref_launch_fields(self):
            self.build_calls += 1
            return (0x1234, 0x1234, 7, 31, 1, 1, 1, 1, 1, 1, 1, 31, 1)

    fields = (
        "allocated",
        "aligned",
        "offset",
        "size0",
        "size1",
        "size2",
        "size3",
        "stride0",
        "stride1",
        "stride2",
        "stride3",
        "originShape0",
        "originShape1",
    )
    layout = compiler_bridge.KernelAbiLayout(
        schema_version=4,
        entrypoint="kernel",
        total_size=104,
        arguments=tuple(
            compiler_bridge.KernelAbiArgument(
                index=index,
                kind=compiler_bridge.KernelAbiArgumentKind.MEMREF_FIELD,
                scalar=None,
                mlir_type="memref<?xf16>",
                offset=index * 8,
                storage_size=8,
                alignment=4,
                logical_index=0,
                field=field,
            )
            for index, field in enumerate(fields)
        ),
    )
    tensor = _DynamicTensor()

    first = execution._pack_launch_args([tensor], layout)
    second = execution._pack_launch_args([tensor], layout)

    assert first == struct.pack(
        "<13Q", 0x1234, 0x1234, 7, 31, 1, 1, 1, 1, 1, 1, 1, 31, 1
    )
    assert second == first
    assert tensor.build_calls == 2


def test_pack_launch_args_host_payload_can_exceed_compiler_payload() -> None:
    class _Ptr:
        def __c_pointers__(self):
            return [0x1111111122222222]

    layout = _kernel_abi(
        ("scalar", "i16", "i16", 0, 2, 4),
        ("pointer", "pointer", "!llvm.ptr", 4, 8, 4),
        ("scalar", "i16", "i16", 12, 2, 4),
        total_size=16,
    )

    payload = execution._pack_launch_args([tla.Int16(1), _Ptr(), tla.Int16(2)], layout)

    assert len(payload) == 24
    assert payload == (
        bytes.fromhex("0100000000000000")
        + struct.pack("<Q", 0x1111111122222222)
        + bytes.fromhex("0200000000000000")
    )


@pytest.mark.parametrize(
    ("args", "argument", "total_size", "message"),
    [
        (
            [],
            ("scalar", "i32", "i32", 0, 4, 4),
            8,
            "argument count",
        ),
        (
            [tla.Int32(1)],
            ("pointer", "pointer", "memref<8xi32>", 0, 8, 4),
            8,
            "pointer",
        ),
        (
            [tla.Float32(1.0)],
            ("scalar", "i32", "i32", 0, 4, 4),
            8,
            "i32",
        ),
        (
            [tla.Int32(1)],
            ("scalar", "i32", "i32", 0, 8, 4),
            8,
            "storage size",
        ),
    ],
)
def test_pack_launch_args_rejects_invalid_count_kind_and_type(
    args,
    argument: tuple[str, str, int, int, int],
    total_size: int,
    message: str,
) -> None:
    layout = _kernel_abi(argument, total_size=total_size)
    with pytest.raises(execution.TlaUnsupportedAbiError, match=message):
        execution._pack_launch_args(args, layout)


def test_pack_launch_args_rejects_missing_layout() -> None:
    with pytest.raises(execution.TlaUnsupportedAbiError, match="ABI layout"):
        execution._pack_launch_args([tla.Int32(1)], None)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda layout: replace(layout, entrypoint=""), "entrypoint"),
        (
            lambda layout: replace(
                layout,
                arguments=(replace(layout.arguments[0], alignment=8),),
            ),
            "4-byte alignment",
        ),
        (
            lambda layout: replace(
                layout,
                arguments=(replace(layout.arguments[0], offset=2),),
            ),
            "4-byte aligned",
        ),
        (
            lambda layout: replace(
                layout,
                arguments=(replace(layout.arguments[0], storage_size=0),),
            ),
            "positive",
        ),
        (
            lambda layout: replace(
                layout,
                arguments=(
                    replace(
                        layout.arguments[0],
                        kind=compiler_bridge.KernelAbiArgumentKind.POINTER,
                        scalar=None,
                        mlir_type="!llvm.ptr",
                        storage_size=4,
                    ),
                ),
            ),
            "pointer storage size",
        ),
        (
            lambda layout: replace(layout, total_size=-8),
            "invalid total size",
        ),
        (
            lambda layout: replace(layout, total_size=4),
            "rounded to 8",
        ),
        (
            lambda layout: replace(layout, total_size=16),
            "exactly sufficient",
        ),
        (
            lambda layout: replace(
                layout, total_size=execution._MAX_KERNEL_ABI_PAYLOAD_SIZE + 8
            ),
            "maximum",
        ),
    ],
)
def test_pack_launch_args_rejects_malformed_layout_before_allocation(
    mutate, message: str
) -> None:
    layout = _kernel_abi(
        ("scalar", "i32", "i32", 0, 4, 4),
        total_size=8,
    )

    with pytest.raises(execution.TlaUnsupportedAbiError, match=message):
        execution._pack_launch_args([tla.Int32(1)], mutate(layout))


def test_kernel_abi_layout_rejects_overlapping_arguments() -> None:
    layout = _kernel_abi(
        ("pointer", "pointer", "!llvm.ptr", 0, 8, 4),
        ("scalar", "i32", "i32", 4, 4, 4),
        total_size=8,
    )
    with pytest.raises(execution.TlaUnsupportedAbiError, match="non-overlapping"):
        execution._pack_launch_args([object(), tla.Int32(1)], layout)


def test_kernel_abi_layout_entrypoint_must_match_artifact() -> None:
    layout = _kernel_abi(total_size=0, entrypoint="other")
    with pytest.raises(execution.TlaUnsupportedAbiError, match="does not match"):
        execution._validate_kernel_abi_layout(layout, expected_entrypoint="kernel")


def test_compiler_produced_kernel_abi_is_validated_before_artifact() -> None:
    layout = _kernel_abi(total_size=0, entrypoint="other")

    with pytest.raises(execution.TlaKernelCompileError, match="does not match"):
        execution._prepare_compiled_abi_packer(layout, expected_entrypoint="kernel")


def test_corrupt_manifest_layout_is_compile_error() -> None:
    layout = _kernel_abi(
        ("scalar", "i32", "i32", 0, 4, 4),
        total_size=8,
    )
    descriptor = compiler_bridge.kernel_abi_to_dict(layout)
    assert descriptor is not None
    descriptor["total_size"] = 16

    with pytest.raises(execution.TlaKernelCompileError, match="exactly sufficient"):
        execution._kernel_abi_from_manifest(
            {"entrypoint": "kernel", "kernel_abi": descriptor}
        )


def test_corrupt_manifest_logical_index_is_compile_error() -> None:
    layout = _kernel_abi(
        ("pointer", "pointer", "!llvm.ptr", 0, 8, 4),
        total_size=8,
    )
    layout = replace(
        layout,
        arguments=(replace(layout.arguments[0], logical_index=-1),),
    )

    with pytest.raises(execution.TlaKernelCompileError, match="logical_index"):
        execution._kernel_abi_from_manifest(
            {
                "entrypoint": "kernel",
                "kernel_abi": compiler_bridge.kernel_abi_to_dict(layout),
            }
        )


def test_manifest_rejects_descriptor_decoder_returning_none(
    monkeypatch,
) -> None:
    monkeypatch.setattr(execution, "kernel_abi_from_dict", lambda _value: None)

    with pytest.raises(
        execution.TlaKernelCompileError,
        match="decoded to no layout",
    ):
        execution._kernel_abi_from_manifest({"entrypoint": "kernel", "kernel_abi": {}})


def test_pack_launch_args_rejects_multi_value_host_argument() -> None:
    class _TwoPointers:
        def __c_pointers__(self):
            return [0x1111, 0x2222]

    layout = _kernel_abi(("pointer", "pointer", "memref<8xi32>", 0, 8, 4), total_size=8)
    with pytest.raises(execution.TlaUnsupportedAbiError, match="exactly one"):
        execution._pack_launch_args([_TwoPointers()], layout)


def test_pack_launch_args_rejects_pointer_storage_overflow() -> None:
    class _HugePointer:
        def __c_pointers__(self):
            return [1 << 64]

    layout = _kernel_abi(("pointer", "pointer", "memref<8xi32>", 0, 8, 4), total_size=8)
    with pytest.raises(execution.TlaUnsupportedAbiError, match="fit"):
        execution._pack_launch_args([_HugePointer()], layout)


def test_build_kernel_launch_plan_uses_logical_mixed_handoff(tmp_path) -> None:
    class _Tensor:
        def __init__(self, ptr: int, shape: tuple[int, int]) -> None:
            self._ptr = ptr
            self._flat_shape = shape
            self.stride = (shape[1], 1)

        def data_ptr(self) -> int:
            return self._ptr

    artifact = _prepared_test_compiled_function(
        cache_key="cache",
        cache_dir=tmp_path,
        tlair_mlir="module {}",
        lowered_llvm=(
            "module { "
            "func.func @basic_mixed_mix_aic("
            "%arg0: memref<32x32xf32>, %arg1: memref<32x32xf32>, "
            "%arg2: memref<32x32xf32>, %arg3: memref<32x32xf32>"
            ') attributes {mix_mode = "mix"} '
            "func.func @basic_mixed_mix_aiv("
            "%arg0: memref<32x32xf32>, %arg1: memref<32x32xf32>, "
            "%arg2: memref<32x32xf32>, %arg3: memref<32x32xf32>"
            ') attributes {mix_mode = "mix"} }'
        ),
        entrypoint="basic_mixed",
        compiler_bridge_path=None,
        kernel_binary_path=tmp_path / "kernel.o",
        kernel_abi=_kernel_abi(
            ("pointer", "pointer", "memref<32x32xf32>", 0, 8, 4),
            ("pointer", "pointer", "memref<32x32xf32>", 8, 8, 4),
            ("pointer", "pointer", "memref<32x32xf32>", 16, 8, 4),
            ("pointer", "pointer", "memref<32x32xf32>", 24, 8, 4),
            total_size=32,
            entrypoint="basic_mixed",
        ),
    )

    plan = _launch_and_capture(
        artifact=artifact,
        compile_option=execution.TlaCompileOption(kernel_mode="mix"),
        launch_args=[
            _Tensor(0x1000, (32, 32)),
            _Tensor(0x2000, (32, 32)),
            _Tensor(0x3000, (32, 32)),
            _Tensor(0x4000, (32, 32)),
        ],
        block_num=1,
    )

    assert plan.entrypoint == "basic_mixed"
    assert plan.kernel_mode == "mix"
    assert plan.block_num == 1
    assert plan.payload == struct.pack("<QQQQ", 0x1000, 0x2000, 0x3000, 0x4000)


def test_mixed_handoff_payload_follows_split_signature_not_fixed_four_args(
    tmp_path,
) -> None:
    class _Tensor:
        def __init__(self, ptr: int, shape: tuple[int, int]) -> None:
            self._ptr = ptr
            self._flat_shape = shape
            self.stride = (shape[1], 1)

        def data_ptr(self) -> int:
            return self._ptr

    artifact = _prepared_test_compiled_function(
        cache_key="cache",
        cache_dir=tmp_path,
        tlair_mlir="module {}",
        lowered_llvm=(
            "module { "
            "func.func @custom_mix_aic("
            "%arg0: i32, %arg1: memref<16x64xf32>, "
            "%arg2: memref<64x48xf32>, %arg3: memref<16x48xf32>, "
            "%arg4: memref<16x48xf32>"
            ') attributes {mix_mode = "mix"} '
            "func.func @custom_mix_aiv("
            "%arg0: i32, %arg1: memref<16x64xf32>, "
            "%arg2: memref<64x48xf32>, %arg3: memref<16x48xf32>, "
            "%arg4: memref<16x48xf32>"
            ') attributes {mix_mode = "mix"} }'
        ),
        entrypoint="custom",
        compiler_bridge_path=None,
        kernel_binary_path=tmp_path / "kernel.o",
        kernel_abi=_kernel_abi(
            ("scalar", "i32", "i32", 0, 4, 4),
            ("pointer", "pointer", "memref<16x64xf32>", 4, 8, 4),
            ("pointer", "pointer", "memref<64x48xf32>", 12, 8, 4),
            ("pointer", "pointer", "memref<16x48xf32>", 20, 8, 4),
            ("pointer", "pointer", "memref<16x48xf32>", 28, 8, 4),
            total_size=40,
            entrypoint="custom",
        ),
    )

    plan = _launch_and_capture(
        artifact=artifact,
        compile_option=execution.TlaCompileOption(kernel_mode="mix"),
        launch_args=[
            tla.Int32(7),
            _Tensor(0x1000, (16, 64)),
            _Tensor(0x2000, (64, 48)),
            _Tensor(0x3000, (16, 48)),
            _Tensor(0x4000, (16, 48)),
        ],
        block_num=210,
    )

    assert plan.entrypoint == "custom"
    assert plan.kernel_mode == "mix"
    assert plan.block_num == 210
    assert plan.payload == struct.pack(
        "<I4xQQQQ",
        7,
        0x1000,
        0x2000,
        0x3000,
        0x4000,
    )


def test_mixed_handoff_supplies_debug_workspace_without_public_argument(
    tmp_path,
) -> None:
    artifact = _prepared_test_compiled_function(
        cache_key="cache",
        cache_dir=tmp_path,
        tlair_mlir="module {}",
        lowered_llvm=(
            "module { "
            "func.func @debug_mixed_mix_aic("
            "%arg0: f32, %arg1: f32, "
            "%workspace: i64 "
            "{hacc.arg_type = #hacc.arg_type<workspace>, "
            'tla.debug_print.workspace}) attributes {mix_mode = "mix"} '
            "func.func @debug_mixed_mix_aiv("
            "%arg0: f32, %arg1: f32, "
            "%workspace: i64 "
            "{hacc.arg_type = #hacc.arg_type<workspace>, "
            'tla.debug_print.workspace}) attributes {mix_mode = "mix"} }'
        ),
        entrypoint="debug_mixed",
        legacy_print={"uses_scalar_print": True},
        compiler_bridge_path=None,
        kernel_binary_path=tmp_path / "kernel.o",
        kernel_abi=_kernel_abi(
            ("scalar", "f32", "f32", 0, 4, 4),
            ("scalar", "f32", "f32", 4, 4, 4),
            total_size=8,
            entrypoint="debug_mixed",
        ),
    )

    plan = _launch_and_capture(
        artifact=artifact,
        compile_option=execution.TlaCompileOption(kernel_mode="mix"),
        launch_args=[tla.Float32(1.0), tla.Float32(0.25)],
        block_num=1,
    )

    sentinel = int.from_bytes(b"TLA_PRNT", byteorder="big")
    assert plan.entrypoint == "debug_mixed"
    assert plan.payload == struct.pack("<ffQ", 1.0, 0.25, sentinel)
    assert plan.uses_scalar_print is True


def test_execute_kernel_uses_typed_launch_payload(monkeypatch, tmp_path) -> None:
    launches: list[tuple[str, object]] = []

    def _load_binary(**kwargs):
        launches.append(("load", kwargs))
        return (11, 12)

    def _launch_kernel(**kwargs) -> None:
        launches.append(("flat", kwargs))

    _install_fake_launch_context(monkeypatch, device=7, stream=99)
    monkeypatch.setattr(execution, "load_binary", _load_binary)
    monkeypatch.setattr(execution, "launch_kernel", _launch_kernel)

    artifact = _prepared_test_compiled_function(
        cache_key="cache",
        cache_dir=tmp_path,
        tlair_mlir=(
            'module { "tla.func"() ({}) '
            '{function_type = (i32) -> (), sym_name = "kernel"} : () -> () }'
        ),
        lowered_llvm="module {}",
        entrypoint="kernel",
        compiler_bridge_path=None,
        kernel_binary_path=tmp_path / "kernel.o",
        kernel_abi=_kernel_abi(
            ("scalar", "i32", "i32", 0, 4, 4),
            total_size=8,
        ),
    )
    compile_option = execution.TlaCompileOption()

    result = _execute_kernel_with_new_context(
        artifact,
        compile_option=compile_option,
        launch_args=[tla.Int32(123)],
        launch_kwargs={"block_num": 1},
    )

    assert result.binary_handle == 11
    assert result.function_handle == 12
    assert (
        "flat",
        {
            "function_handle": 12,
            "stream": 99,
            "block_num": 1,
            "payload": struct.pack("<I4x", 123),
            "dyn_ubuf_bytes": 0,
            "print_config": _PrintLaunchConfig(),
            "device_id": 7,
        },
    ) in launches


def test_execute_kernel_conveys_scalar_print_intent_to_loader(
    monkeypatch, tmp_path
) -> None:
    launches: list[dict[str, object]] = []

    _install_fake_launch_context(monkeypatch, device=7, stream=99)
    monkeypatch.setattr(execution, "load_binary", lambda **kwargs: (11, 12))
    monkeypatch.setattr(
        execution, "launch_kernel", lambda **kwargs: launches.append(kwargs)
    )
    artifact = _debug_print_artifact(tmp_path, entrypoint="debug")

    _execute_kernel_with_new_context(
        artifact,
        compile_option=execution.TlaCompileOption(),
        launch_args=[tla.Int32(7)],
        launch_kwargs={"block_num": 1},
    )

    assert launches == [
        {
            "function_handle": 12,
            "stream": 99,
            "block_num": 1,
            "payload": struct.pack(
                "<QQ", 7, int.from_bytes(b"TLA_PRNT", byteorder="big")
            ),
            "dyn_ubuf_bytes": 0,
            "print_config": _PrintLaunchConfig(uses_scalar_print=True),
            "device_id": 7,
        }
    ]


def test_execute_kernel_uses_empty_payload_for_zero_arg(monkeypatch, tmp_path) -> None:
    launches: list[tuple[str, object]] = []

    def _load_binary(**kwargs):
        launches.append(("load", kwargs))
        return (11, 12)

    def _launch_kernel(**kwargs) -> None:
        launches.append(("flat", kwargs))

    _install_fake_launch_context(monkeypatch, device=7, stream=99)
    monkeypatch.setattr(execution, "load_binary", _load_binary)
    monkeypatch.setattr(execution, "launch_kernel", _launch_kernel)

    artifact = _prepared_test_compiled_function(
        cache_key="cache",
        cache_dir=tmp_path,
        tlair_mlir='module { "tla.func"() ({}) {function_type = () -> (), sym_name = "kernel"} : () -> () }',
        lowered_llvm="module {}",
        entrypoint="kernel",
        compiler_bridge_path=None,
        kernel_binary_path=tmp_path / "kernel.o",
        kernel_abi=_kernel_abi(total_size=0),
    )
    compile_option = execution.TlaCompileOption()

    result = _execute_kernel_with_new_context(
        artifact,
        compile_option=compile_option,
        launch_args=[],
        launch_kwargs={"block_num": 1},
    )

    assert result.binary_handle == 11
    assert result.function_handle == 12
    # Plan-level payload stays empty; ``launch_kernel`` pads to 8 bytes
    # before PyACL launch_kernel.
    assert (
        "flat",
        {
            "function_handle": 12,
            "stream": 99,
            "block_num": 1,
            "payload": b"",
            "dyn_ubuf_bytes": 0,
            "print_config": _PrintLaunchConfig(),
            "device_id": 7,
        },
    ) in launches


def test_ascend_runtime_load_binary_does_not_cache(monkeypatch, tmp_path) -> None:
    calls: list[tuple[Path, str, str]] = []
    resolve_calls: list[Path] = []
    original_resolve = Path.resolve

    def _resolve(path, *args, **kwargs):
        resolve_calls.append(path)
        return original_resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", _resolve)

    def _register(*, kernel_binary_path, entrypoint, kernel_mode):
        calls.append((kernel_binary_path, entrypoint, kernel_mode))
        sequence = len(calls)
        return ascend_runtime._LoadedKernel(
            100 + sequence, 200 + sequence, kernel_binary_path
        )

    monkeypatch.setattr(ascend_runtime, "_register_kernel_binary", _register)
    kwargs = {
        "entrypoint": "kernel",
        "kernel_mode": "aiv",
        "kernel_binary_path": tmp_path / "kernel.o",
    }

    assert ascend_runtime.load_binary(**kwargs) == (101, 201)
    assert ascend_runtime.load_binary(**kwargs) == (102, 202)
    assert len(calls) == 2
    assert resolve_calls == [tmp_path / "kernel.o", tmp_path / "kernel.o"]
    assert ascend_runtime.__all__ == [
        "load_acl",
        "check_acl_errors",
        "load_binary",
        "launch_kernel",
    ]


def _runtime_cached_compiled_function(
    tmp_path, *, cache_key: str
) -> jit_executor_mod.JitCompiledFunction:
    return _prepared_test_compiled_function(
        cache_key=cache_key,
        cache_dir=tmp_path,
        tlair_mlir=(
            'module { "tla.func"() ({}) '
            '{function_type = () -> (), sym_name = "kernel"} : () -> () }'
        ),
        lowered_llvm="module {}",
        entrypoint="kernel",
        compiler_bridge_path=None,
        kernel_binary_path=tmp_path / f"{cache_key}.o",
        kernel_abi=_kernel_abi(total_size=0),
    )


def test_jit_compiled_function_owns_one_lazy_executor(monkeypatch, tmp_path) -> None:
    loads: list[tuple[str, str]] = []
    _install_fake_launch_context(monkeypatch, device=4, stream=90)

    def _load_binary(**kwargs):
        assert "device" not in kwargs
        loads.append((kwargs["kernel_binary_path"].name, kwargs["kernel_mode"]))
        sequence = len(loads)
        return 100 + sequence, 200 + sequence

    monkeypatch.setattr(execution, "load_binary", _load_binary)
    monkeypatch.setattr(execution, "launch_kernel", lambda **_kwargs: None)

    compiled = _runtime_cached_compiled_function(tmp_path, cache_key="first")
    assert not hasattr(tla, "JitExecutor")
    assert not hasattr(compiled, "to")
    assert compiled._executor is None
    first = compiled()
    executor = compiled._executor
    assert isinstance(executor, jit_executor_mod.JitExecutor)
    assert isinstance(compiled.jit_module, jit_executor_mod.JitModule)
    assert executor.jit_module is compiled.jit_module
    assert compiled.kernel_mode == "aiv"
    assert compiled.jit_module.kernel_mode == "aiv"
    assert not hasattr(compiled, "runtime")
    assert not hasattr(compiled.jit_module, "runtime")
    assert executor.device == 4
    assert executor.kernel_binary_path == compiled.kernel_binary_path
    repeated = compiled()
    assert (first.binary_handle, first.function_handle) == (101, 201)
    assert (repeated.binary_handle, repeated.function_handle) == (101, 201)

    other = _runtime_cached_compiled_function(tmp_path, cache_key="second")
    assert other._executor is None
    other_result = other()
    assert (other_result.binary_handle, other_result.function_handle) == (102, 202)
    assert other._executor is not executor
    assert loads == [
        ("first.o", "aiv"),
        ("second.o", "aiv"),
    ]


def test_compiled_function_reuses_one_executor(monkeypatch, tmp_path) -> None:
    _install_fake_launch_context(monkeypatch, device=3, stream=99)
    loads: list[int] = []

    def _load_binary(**_kwargs):
        loads.append(1)
        return 101, 202

    monkeypatch.setattr(execution, "load_binary", _load_binary)
    monkeypatch.setattr(execution, "launch_kernel", lambda **_kwargs: None)

    compiled = _runtime_cached_compiled_function(tmp_path, cache_key="default")
    first = compiled()
    repeated = compiled()

    assert (first.binary_handle, first.function_handle) == (101, 202)
    assert (repeated.binary_handle, repeated.function_handle) == (101, 202)
    assert len(loads) == 1
    assert compiled._executor is not None
    assert compiled._executor.device == 3


def test_compiled_function_queries_current_stream_for_each_launch(
    monkeypatch, tmp_path
) -> None:
    _install_fake_launch_context(monkeypatch, device=3, stream=0)
    from catlass.base_dsl.runtime import ascend_stream_adapter as stream_mod

    streams = iter((41, 42))
    monkeypatch.setattr(stream_mod, "current_stream", lambda _device: next(streams))
    loads: list[int] = []
    launches: list[int] = []
    monkeypatch.setattr(
        execution,
        "load_binary",
        lambda **_kwargs: loads.append(1) or (101, 202),
    )
    monkeypatch.setattr(
        execution,
        "launch_kernel",
        lambda **kwargs: launches.append(kwargs["stream"]),
    )

    compiled = _runtime_cached_compiled_function(tmp_path, cache_key="streams")
    compiled()
    compiled()

    assert len(loads) == 1
    assert launches == [41, 42]


def test_batch_schedule_reaches_pyacl_for_each_launch(monkeypatch, tmp_path) -> None:
    _install_fake_launch_context(monkeypatch)
    monkeypatch.setattr(execution, "load_binary", lambda **_kwargs: (101, 202))
    configs = []

    def launch_with_host_args(_function, _blocks, _stream, config, *_args):
        configs.append(config)
        return 0

    fake_acl = types.ModuleType("acl")
    fake_acl.rt = types.SimpleNamespace(launch_kernel_with_host_args=launch_with_host_args)
    monkeypatch.setitem(sys.modules, "acl", fake_acl)

    compiled = _runtime_cached_compiled_function(tmp_path, cache_key="batch-schedule")
    compiled()
    compiled(batch_schedule=True)
    compiled(batch_schedule=False)
    with pytest.raises(execution.TlaUnsupportedAbiError, match="batch_schedule.*bool"):
        compiled(batch_schedule=1)

    assert configs == [[], [{"id": 1, "value": 1}], []]


def test_compiled_function_rejects_launch_after_device_switch(
    monkeypatch, tmp_path
) -> None:
    from catlass.base_dsl.runtime import ascend_stream_adapter as stream_mod

    devices = [3]
    monkeypatch.setattr(stream_mod, "current_device", lambda: devices[0])
    monkeypatch.setattr(stream_mod, "current_stream", lambda _device: 99)
    monkeypatch.setattr(execution, "load_acl", lambda: types.ModuleType("fake_acl"))
    monkeypatch.setattr(execution, "load_binary", lambda **_kwargs: (101, 202))
    launches: list[int] = []
    monkeypatch.setattr(
        execution,
        "launch_kernel",
        lambda **_kwargs: launches.append(1),
    )

    compiled = _runtime_cached_compiled_function(tmp_path, cache_key="device-affinity")
    compiled()
    devices[0] = 4

    with pytest.raises(
        execution.TlaUnsupportedAbiError,
        match="loaded on device 3, but the current device is 4",
    ):
        compiled()

    assert launches == [1]


def test_launch_config_declares_dyn_ubuf_size_only_when_needed() -> None:
    """A SIMT kernel's UB must reach the launch as ACL's dyn_ubuf_size attribute.

    The SIMT Data Cache occupies whatever UB the kernel does not declare, so an
    undeclared kernel can only safely use the small compiler reserve. PyACL
    marshals ``cfg`` as ``{"id", "value"}`` dicts, and an empty list must keep
    the launch untouched for every kernel that declares nothing.
    """
    from catlass.base_dsl.runtime import ascend as ascend_mod

    assert ascend_mod._launch_config(0) == []
    assert ascend_mod._launch_config(221184) == [{"id": 2, "value": 221184}]
    assert ascend_mod._launch_config(0, batch_schedule=True) == [{"id": 1, "value": 1}]
    assert ascend_mod._launch_config(221184, batch_schedule=True) == [
        {"id": 1, "value": 1},
        {"id": 2, "value": 221184},
    ]


def _ub_module(**overrides):
    from catlass.base_dsl.jit_executor import ExecutionArgs, JitModule
    from pathlib import Path

    defaults = dict(
        kernel_binary_path=Path("kernel.o"),
        entrypoint="kernel",
        kernel_mode="aiv",
        execution_args=ExecutionArgs(kernel_abi=None, abi_packer=None),
        print_config=_PrintLaunchConfig(
            mixed_core=False,
            uses_scalar_print=False,
            print_helper_core=None,
            print_metadata=None,
        ),
    )
    defaults.update(overrides)
    return JitModule(**defaults)


def test_dynamic_ub_request_over_the_limit_names_the_maximum() -> None:
    """Asking for too much must say how much the kernel can actually be given.

    The region starts above the static allocations, so the usable amount is the
    kernel's limit less that base -- not the limit itself. A caller who is told
    only the limit would subtract the wrong number.
    """
    from catlass.base_dsl.jit_executor import _resolved_dyn_ubuf_bytes
    from catlass.execution import TlaExecutionError

    module = _ub_module(
        ub_static_bytes=512,
        ub_programmable_bytes=221184,
        ub_dynamic_base=512,
    )
    # 220672 = 221184 - 512 is the most this kernel can take, and the launch
    # declares that extent rather than where the region ends.
    assert _resolved_dyn_ubuf_bytes(module, 220672) == 220672

    with pytest.raises(TlaExecutionError) as excinfo:
        _resolved_dyn_ubuf_bytes(module, 220673)
    message = str(excinfo.value)
    assert "at most 220672 bytes" in message
    assert "starts at 512 bytes" in message


def test_dynamic_ub_request_without_a_region_is_rejected() -> None:
    """A kernel with no dynamic region has nothing to size."""
    from catlass.base_dsl.jit_executor import _resolved_dyn_ubuf_bytes
    from catlass.execution import TlaExecutionError

    module = _ub_module(ub_static_bytes=512, ub_programmable_bytes=221184)
    with pytest.raises(TlaExecutionError, match="declares no dynamic"):
        _resolved_dyn_ubuf_bytes(module, 4096)


def test_the_launch_declares_the_extent_not_the_end() -> None:
    """The launch attribute is the region's size, not where it ends.

    The runtime adds it to the static footprint recorded in the binary, so
    declaring base + extent counts the static allocations twice and costs the
    caller its own static footprint off the top of the ceiling -- measured as a
    refused launch at exactly the advertised maximum.
    """
    from catlass.base_dsl.jit_executor import _resolved_dyn_ubuf_bytes

    module = _ub_module(
        ub_static_bytes=1024,
        ub_programmable_bytes=253952,
        ub_dynamic_base=1024,
    )

    assert _resolved_dyn_ubuf_bytes(module, 6144) == 6144


def test_the_launch_backs_the_alignment_gap_too() -> None:
    """The region's base is rounded up, and that gap has to be backed as well.

    The launch attribute is measured from the static footprint the binary
    records, but the kernel addresses the region from its base -- the footprint
    rounded up to the pointer's alignment. Declaring only the extent leaves the
    rounding gap unbacked at the top, and the kernel writes past what it was
    given without faulting.

    Every kernel measured while developing this had a footprint that was already
    aligned, so the gap was zero and the bug was invisible.
    """
    from catlass.base_dsl.jit_executor import _resolved_dyn_ubuf_bytes

    module = _ub_module(
        ub_static_bytes=1000,  # not a multiple of the region's 256-byte alignment
        ub_programmable_bytes=253952,
        ub_dynamic_base=1024,  # 1000 rounded up: a 24-byte gap
    )

    assert _resolved_dyn_ubuf_bytes(module, 6144) == 24 + 6144


def test_a_region_at_zero_is_not_mistaken_for_absence() -> None:
    """A kernel can declare a region and allocate nothing statically.

    Its base is then 0, which is why absence is -1 rather than a falsy base.
    """
    from catlass.base_dsl.jit_executor import _resolved_dyn_ubuf_bytes

    module = _ub_module(
        ub_static_bytes=0, ub_programmable_bytes=253952, ub_dynamic_base=0
    )

    assert _resolved_dyn_ubuf_bytes(module, 4096) == 4096


@tla.kernel
def _cache_sequence_kernel(out: tla.Tensor, aux):
    out[0] = aux[0][0] + aux[1]


@tla.kernel
def _cache_dataclass_kernel(out: tla.Tensor, aux):
    out[0] = aux.bias[0] + aux.limit


@tla.kernel
def _cache_static_kernel(out: tla.Tensor, aux):
    out[0] = aux.tile[0]


@tla.kernel
def _cache_dynamic_ub_kernel(out: tla.Tensor, aux):
    static_ptr = tla.allocate(250, tla.Float32, tla.AddressSpace.ub, 32)
    dynamic_ptr = tla.arch.get_dyn_ub(tla.Float32, byte_alignment=256)
    static = tla.make_tensor_like(static_ptr, out, tla.arch.RowMajor)
    dynamic = tla.make_tensor_like(dynamic_ptr, out, tla.arch.RowMajor)
    with tla.vector():
        static[0] = aux[0][0]
        dynamic[0] = static[0] + aux[1]
        out[0] = dynamic[0] + tla.Float32(tla.arch.dynamic_ub_size())


@pytest.mark.parametrize("storage", ("memory", "disk"))
@pytest.mark.parametrize("structure", ("sequence", "namedtuple", "dataclass"))
def test_cache_reuses_code_with_current_argument_binding(
    storage, structure, monkeypatch, isolated_compile_cache
) -> None:
    if structure == "sequence":
        first_type, second_type = tuple, list
        first_value, second_value = (3.0,), [5.0]
        kernel = _cache_sequence_kernel
    elif structure == "namedtuple":
        first_type = NamedTuple("SameAux", [("bias", tla.Tensor), ("limit", float)])
        second_type = NamedTuple("SameAux", [("bias", tla.Tensor), ("limit", float)])
        kernel = _cache_sequence_kernel
    else:
        first_type = make_dataclass("SameAux", [("bias", tla.Tensor), ("limit", float)])
        second_type = make_dataclass(
            "SameAux", [("bias", tla.Tensor), ("limit", float)]
        )
        kernel = _cache_dataclass_kernel

    out, first_bias, second_bias = (
        make_fake_tensor(tla.Float32, (8,), (1,)) for _ in range(3)
    )
    for i, tensor in enumerate((out, first_bias, second_bias), 1):
        tensor.data_ptr = i * 0x1000
        tensor._external_binding = True
    if structure == "sequence":
        first_value = (first_bias, *first_value)
        second_value = [second_bias, *second_value]
    else:
        assert first_type is not second_type
        assert first_type.__qualname__ == second_type.__qualname__
        assert first_type.__module__ == second_type.__module__
        first_value = first_type(first_bias, 3.0)
        second_value = second_type(second_bias, 5.0)

    monkeypatch.setattr(execution, "_MEMORY_COMPILE_CACHE", {})
    builds = []
    original_compile = execution.compile_module_to_kernel

    def compile_module_to_kernel(mlir_text, **kwargs):
        builds.append(mlir_text)
        return original_compile(mlir_text, **kwargs)

    monkeypatch.setattr(execution, "compile_module_to_kernel", compile_module_to_kernel)
    monkeypatch.setenv("CATLASS_DSL_CACHE", "1")
    monkeypatch.setenv("CATLASS_DSL_FORCE_RECOMPILE", "0")
    options = dict(options="--npu-arch 3510")
    first = tla.compile(kernel, out, first_value, **options)
    if storage == "disk":
        execution._MEMORY_COMPILE_CACHE.clear()
    second = tla.compile(kernel, out, second_value, **options)

    assert len(builds) == 1
    assert first.cache_key == second.cache_key
    assert first.kernel_binary_path == second.kernel_binary_path
    assert first.execution_args is not second.execution_args
    assert (
        first.execution_args.argument_trees[1]
        is not second.execution_args.argument_trees[1]
    )
    assert first.execution_args.generate_launch_payload((out, first_value))
    payload = second.execution_args.generate_launch_payload((out, second_value))
    assert payload == execution._pack_launch_args(
        (out, second_bias, 5.0), second.execution_args.kernel_abi
    )
    with pytest.raises(ArgumentTreeError, match="exact type"):
        first.execution_args.generate_launch_payload((out, second_value))
    with pytest.raises(ArgumentTreeError, match="exact type"):
        second.execution_args.generate_launch_payload((out, first_value))


@pytest.mark.parametrize("storage", ("memory", "disk"))
def test_structured_cache_preserves_dynamic_ub_launch_metadata(
    storage, monkeypatch, isolated_compile_cache
) -> None:
    out, bias = (make_fake_tensor(tla.Float32, (8,), (1,)) for _ in range(2))
    for index, tensor in enumerate((out, bias), 1):
        tensor.data_ptr = index * 0x1000
        tensor._external_binding = True
    first_value, second_value = (bias, 3.0), [bias, 5.0]
    monkeypatch.setattr(execution, "_MEMORY_COMPILE_CACHE", {})
    monkeypatch.setenv("CATLASS_DSL_CACHE", "1")
    monkeypatch.setenv("CATLASS_DSL_FORCE_RECOMPILE", "0")
    first = tla.compile(
        _cache_dynamic_ub_kernel, out, first_value, options="--npu-arch 3510"
    )
    if storage == "disk":
        execution._MEMORY_COMPILE_CACHE.clear()
    monkeypatch.setattr(
        execution,
        "_run_tla_lowering_to_mlir",
        lambda **_kwargs: pytest.fail("cache hit must not lower the kernel again"),
    )
    second = tla.compile(
        _cache_dynamic_ub_kernel, out, second_value, options="--npu-arch 3510"
    )
    assert first.cache_key == second.cache_key
    assert first.kernel_binary_path == second.kernel_binary_path
    assert first.execution_args is not second.execution_args
    assert (
        first.execution_args.argument_trees[1]
        is not second.execution_args.argument_trees[1]
    )
    with pytest.raises(ArgumentTreeError, match="exact type"):
        first.execution_args.generate_launch_payload((out, second_value))
    with pytest.raises(ArgumentTreeError, match="exact type"):
        second.execution_args.generate_launch_payload((out, first_value))

    _install_fake_launch_context(monkeypatch)
    monkeypatch.setattr(execution, "load_binary", lambda **_kwargs: (11, 12))
    launches = []
    monkeypatch.setattr(
        execution, "launch_kernel", lambda **kwargs: launches.append(kwargs)
    )
    for compiled, value in ((first, first_value), (second, second_value)):
        module = compiled.jit_module
        # 250 f32 is 1000 bytes; UB reserves whole 32-byte blocks, so 1024.
        assert (module.ub_static_bytes, module.ub_dynamic_base) == (1024, 1024)
        assert module.ub_programmable_bytes == 253952
        assert module.uses_dynamic_ub_size
        assert compiled.get_kernel_ub_size() == 1024
        assert compiled.max_ub_bytes == 253952 - 1024
        expected = execution._pack_launch_args(
            (out, bias, value[1]), compiled.execution_args.kernel_abi
        )
        for ub in (4096, 8192):
            compiled(out, value, ub=ub)
            # The static footprint is block-aligned now, so the region starts
            # exactly where it ends and nothing is declared for the gap.
            assert launches[-1]["dyn_ubuf_bytes"] == ub
            assert launches[-1]["payload"] == expected + struct.pack("<Q", ub)


def test_recompile_static_value_uses_ir_identity(
    monkeypatch, isolated_compile_cache
) -> None:
    @dataclass
    class Config:
        tile: tla.Constexpr[list]

    monkeypatch.setattr(execution, "_MEMORY_COMPILE_CACHE", {})
    out = make_fake_tensor(tla.Float32, (8,), (1,))
    config = Config([128])
    monkeypatch.setenv("CATLASS_DSL_CACHE", "1")
    monkeypatch.setenv("CATLASS_DSL_FORCE_RECOMPILE", "0")
    options = dict(options="--npu-arch 3510")
    first = tla.compile(_cache_static_kernel, out, config, **options)
    original_key = first.cache_key
    original_ir = first.artifacts.MLIR
    config.tile[0] = 64
    assert first.cache_key == original_key
    assert first.artifacts.MLIR == original_ir
    second = tla.compile(_cache_static_kernel, out, config, **options)
    assert second.cache_key != original_key
    assert second.artifacts.MLIR != original_ir
