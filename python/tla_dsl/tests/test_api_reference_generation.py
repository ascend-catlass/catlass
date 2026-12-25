from __future__ import annotations

import ast
import difflib
import importlib
import pathlib
import re
import sys

import pytest


def _generated_kernel_section(relative: str, api_name: str) -> str:
    package_root = pathlib.Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(package_root / "tools"))
    generator = importlib.import_module("generate_kernel_api_reference")
    page = generator.generate_pages(docs_dir=package_root / "docs" / "en" / "api")[
        pathlib.Path(relative)
    ]
    heading = re.search(rf"(?m)^#{{2,6}} `{re.escape(api_name)}`$", page)
    assert heading is not None, f"missing API section: {api_name}"
    section = page[heading.end() :]
    return re.split(r"(?m)^#{2,6} ", section, maxsplit=1)[0]


def test_generated_comparison_keeps_mask_outside_the_mode_table() -> None:
    section = _generated_kernel_section("language/simd/compare_select.md", "tla.cmp")
    # Without a blank line the Markdown tables extension consumes this parameter
    # as an extra table row instead of a separate list item.
    assert re.search(r"(?m)^[ \t]*\|[^\n]*\|[ \t]*\n(?:[ \t]*\n)+- `mask`", section)


@pytest.mark.parametrize(
    ("relative", "api_name"),
    [
        ("language/system.md", "tla.arch.thread_idx"),
        ("language/system.md", "tla.arch.thread_block_dim"),
        ("language/system.md", "tla.arch.load_bypass_dcache"),
    ],
)
def test_generated_reference_separates_return_lists(
    relative: str, api_name: str
) -> None:
    section = _generated_kernel_section(relative, api_name)
    # A list cannot interrupt the preceding paragraph in Python-Markdown.
    assert re.search(r"(?m)^Returns:\n(?:[ \t]*\n)+- ", section)


def _assert_generated_pages_are_current(module_name: str, regen_hint: str) -> None:
    package_root = pathlib.Path(__file__).resolve().parents[1]
    docs_root = package_root / "docs" / "en" / "api"
    sys.path.insert(0, str(package_root / "tools"))
    gen = importlib.import_module(module_name)

    pages = gen.generate_pages(docs_dir=docs_root)
    assert pages, "generator returned no pages"
    for relative, expected in pages.items():
        doc = docs_root / relative
        assert doc.is_file(), f"missing checked-in API reference page: {doc}"
        existing = doc.read_text(encoding="utf-8")
        if existing == expected:
            continue
        diff = "\n".join(
            difflib.unified_diff(
                existing.splitlines(),
                expected.splitlines(),
                fromfile=str(doc),
                tofile="generated",
                lineterm="",
            )
        )
        raise AssertionError(
            f"{relative} is out of date. Regenerate with:\n"
            f"  cd python/tla_dsl && {regen_hint}\n"
            f"{diff}"
        )


def test_data_movement_trees_match() -> None:
    """Chinese and English data-movement pages are a hand-maintained pair."""
    package_root = pathlib.Path(__file__).resolve().parents[1]
    zh = package_root / "docs" / "zh" / "api" / "language" / "data_movement"
    en = package_root / "docs" / "en" / "api" / "language" / "data_movement"
    assert sorted(p.name for p in zh.glob("*.md")) == sorted(p.name for p in en.glob("*.md"))
    assert (zh / "l1_to_ub.md").is_file()
    for path in (package_root / "catlass" / "core_api.py", package_root / "catlass" / "tla" / "tensor.py"):
        text = path.read_text(encoding="utf-8")
        assert "docs/zh/api/language/data_movement/" in text
        assert "docs/en/api/language/data_movement/" in text
        assert "Supported routes and dtypes are listed" not in text
    stale_links = [
        str(path.relative_to(package_root))
        for path in (package_root / "docs").rglob("*.md")
        if re.search(r"\]\([^)]*data_movement\.md(?:#[^)]*)?\)", path.read_text(encoding="utf-8"))
    ]
    assert stale_links == []


def test_generated_api_reference_is_current() -> None:
    """Fail when the split Kernel reference pages are stale."""
    _assert_generated_pages_are_current(
        "generate_kernel_api_reference",
        "python3 tools/generate_kernel_api_reference.py",
    )


def test_trunc_keeps_a_single_section_under_the_math_namespace() -> None:
    package_root = pathlib.Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(package_root / "tools"))
    generator = importlib.import_module("generate_kernel_api_reference")
    pages = generator.generate_pages(docs_dir=package_root / "docs" / "en" / "api")
    page = pages[pathlib.Path("language/simd/arithmetic.md")]
    assert re.search(r"(?m)^## `tla\.math\.trunc`$", page)
    # `tla.trunc` is the same function object: it must not get a second
    # section that repeats the docstring and Example under the alias name.
    assert not re.search(r"(?m)^## `tla\.trunc`$", page)


def test_roundeven_keeps_a_single_section_under_the_math_namespace() -> None:
    package_root = pathlib.Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(package_root / "tools"))
    generator = importlib.import_module("generate_kernel_api_reference")
    pages = generator.generate_pages(docs_dir=package_root / "docs" / "en" / "api")
    page = pages[pathlib.Path("language/simd/arithmetic.md")]
    assert re.search(r"(?m)^## `tla\.math\.roundeven`$", page)
    # `tla.roundeven` is the same function object: it must not get a second
    # section that repeats the docstring and Example under the alias name.
    assert not re.search(r"(?m)^## `tla\.roundeven`$", page)


def test_round_keeps_a_single_section_under_the_math_namespace() -> None:
    package_root = pathlib.Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(package_root / "tools"))
    generator = importlib.import_module("generate_kernel_api_reference")
    pages = generator.generate_pages(docs_dir=package_root / "docs" / "en" / "api")
    page = pages[pathlib.Path("language/simd/arithmetic.md")]
    assert re.search(r"(?m)^## `tla\.math\.round`$", page)
    # `tla.round` is the same function object: it must not get a second section
    # that repeats the docstring and Example under the alias name.
    assert not re.search(r"(?m)^## `tla\.round`$", page)


def test_generated_host_api_reference_is_current() -> None:
    """Fail when the split Host reference pages are stale."""
    _assert_generated_pages_are_current(
        "generate_host_api_reference",
        "python3 tools/generate_host_api_reference.py",
    )


def test_split_reference_document_creates_topic_pages() -> None:
    """Split a generated Markdown document into a landing page and topics."""
    package_root = pathlib.Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(package_root / "tools"))
    common = importlib.import_module("common")
    markdown = """<!-- generated -->
# Reference

Intro.

---

## Table of Contents

- [One](#one)

---

## One

First topic.

---

## Group

Group intro.

### Child

Child topic.

---

## Three

Third topic.

---
"""
    pages = common.split_reference_document(
        markdown,
        index_path="ref/index.md",
        page_files={
            "1": "ref/one.md",
            "2": "ref/group/index.md",
            "2.1": "ref/group/child.md",
            "3": "ref/three.md",
        },
    )
    assert {path.as_posix() for path in pages} == {
        "ref/index.md",
        "ref/one.md",
        "ref/group/index.md",
        "ref/group/child.md",
        "ref/three.md",
    }
    assert "# Child" in pages[pathlib.Path("ref/group/child.md")]
    assert "[Child](child.md)" in pages[pathlib.Path("ref/group/index.md")]


def test_host_api_reference_includes_extern() -> None:
    """Keep the public extern decorator in the generated Host API reference."""
    package_root = pathlib.Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(package_root / "tools"))
    generator = importlib.import_module("generate_host_api_reference")

    extern = generator.parse_host_apis()["extern"]

    assert extern.qualified_name == "catlass.tla.ffi.extern"


def test_math_float_predicate_signatures_and_aliases() -> None:
    package_root = pathlib.Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(package_root / "tools"))
    generator = importlib.import_module("generate_kernel_api_reference")
    entries = generator.parse_core_api(package_root / "catlass" / "core_api.py")
    for name in ("isnan", "isinf", "isfinite"):
        entry = entries[f"tla.math.{name}"]
        assert entry.qualified_name == f"catlass.core_api.{name}"
        assert f"tla.{name}" not in entries
        expected_type = "Float32 | float" if name == "isfinite" else "Float16 | BFloat16 | Float32 | float"
        assert entry.params[0].annotation == expected_type
        assert [(p.name, p.kind, p.default) for p in entry.params] == [
            ("operand", "positional", None),
            ("mask", "keyword_only", "None"),
        ]
        assert entry.returns == "Bool"


def test_math_namespace_floor_is_generated() -> None:
    """The ``tla.math.floor`` spelling replaces the top-level alias section."""
    package_root = pathlib.Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(package_root / "tools"))
    generator = importlib.import_module("generate_kernel_api_reference")
    entries = generator.parse_core_api(package_root / "catlass" / "core_api.py")

    assert entries["tla.math.floor"].qualified_name == "catlass.core_api.floor"
    # The top-level alias shares the same function object and one doc section.
    assert "tla.floor" not in entries
    # ``math`` is a namespace, not a callable entry of its own.
    assert "tla.math" not in entries

    section = _generated_kernel_section("language/simd/arithmetic.md", "tla.math.floor")
    assert "tla.math.floor" in section
    assert "tla.floor" in section
    page = generator.generate_pages(docs_dir=package_root / "docs" / "en" / "api")[
        pathlib.Path("language/simd/arithmetic.md")
    ]
    assert "## `tla.floor`" not in page


@pytest.mark.parametrize(
    ("api_name", "qualified_name", "relative", "alias"),
    [
        ("tla.math.ceil", "catlass.core_api.ceil", "language/simd/arithmetic.md", "tla.ceil"),
        ("tla.math.log1p", "catlass.core_api.log1p", "language/simt.md", "tla.log1p"),
        (
            "tla.math.rsqrt",
            "catlass.core_api.rsqrt",
            "language/simt.md",
            "tla.rsqrt",
        ),
    ],
)
def test_new_math_namespace_apis_are_generated(
    api_name: str, qualified_name: str, relative: str, alias: str
) -> None:
    package_root = pathlib.Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(package_root / "tools"))
    generator = importlib.import_module("generate_kernel_api_reference")
    entries = generator.parse_core_api(package_root / "catlass" / "core_api.py")

    assert entries[api_name].qualified_name == qualified_name
    assert alias not in entries

    section = _generated_kernel_section(relative, api_name)
    assert api_name in section
    assert alias in section


def test_math_namespace_trig_is_generated(monkeypatch) -> None:
    """The trigonometric, inverse trigonometric, and hyperbolic API names come from the namespace binding."""
    package_root = pathlib.Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(package_root / "tools"))
    generator = importlib.import_module("generate_kernel_api_reference")
    entries = generator.parse_core_api(package_root / "catlass" / "core_api.py")

    page = generator.generate_pages(docs_dir=package_root / "docs" / "en" / "api")[
        pathlib.Path("language/simd/arithmetic.md")
    ]
    for name in ("sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh"):
        entry = entries[f"tla.math.{name}"]
        assert entry.qualified_name == f"catlass.core_api.{name}"
        assert [(param.name, param.annotation) for param in entry.params] == [("operand", "Numeric")]
        assert entry.returns == "Numeric"
        assert f"tla.{name}" not in entries
        assert page.count(f"## `tla.math.{name}`") == 1
        assert f"## `tla.{name}`" not in page
        assert f"`tla.{name}`" in page


def test_math_namespace_special_functions_are_generated(monkeypatch) -> None:
    """The formal ``tla.math.erfc/erfinv/expm1`` spellings come from the namespace binding."""
    package_root = pathlib.Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(package_root / "tools"))
    generator = importlib.import_module("generate_kernel_api_reference")
    entries = generator.parse_core_api(package_root / "catlass" / "core_api.py")
    pages = generator.generate_pages(docs_dir=package_root / "docs" / "en" / "api")
    page = pages[pathlib.Path("language/simt.md")]
    arithmetic = pages[pathlib.Path("language/simd/arithmetic.md")]

    for name in ("erfc", "erfinv", "expm1"):
        entry = entries[f"tla.math.{name}"]
        assert entry.qualified_name == f"catlass.core_api.{name}"
        assert [(param.name, param.annotation) for param in entry.params] == [("operand", "Numeric")]
        assert entry.returns == "Numeric"
        assert f"tla.{name}" not in entries
        assert page.count(f"### `tla.math.{name}`") == 1
        assert f"## `tla.{name}`" not in page
        assert f"`tla.{name}`" in page
        assert f"tla.math.{name}" not in arithmetic


def test_math_namespace_signbit_is_generated(monkeypatch) -> None:
    """The formal ``tla.math.signbit`` spelling comes from the namespace binding."""
    package_root = pathlib.Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(package_root / "tools"))
    generator = importlib.import_module("generate_kernel_api_reference")
    entries = generator.parse_core_api(package_root / "catlass" / "core_api.py")
    pages = generator.generate_pages(docs_dir=package_root / "docs" / "en" / "api")
    page = pages[pathlib.Path("language/simt.md")]

    entry = entries["tla.math.signbit"]
    assert entry.qualified_name == "catlass.core_api.signbit"
    assert [(param.name, param.annotation) for param in entry.params] == [("operand", "Numeric")]
    assert entry.returns == "Int32"
    assert "tla.signbit" not in entries
    assert page.count("### `tla.math.signbit`") == 1
    assert "## `tla.signbit`" not in page
    assert "`tla.signbit`" in page


def test_arch_popc_is_generated(monkeypatch) -> None:
    """The ``tla.arch.popc`` spelling comes from the arch namespace binding."""
    package_root = pathlib.Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(package_root / "tools"))
    generator = importlib.import_module("generate_kernel_api_reference")
    entries = generator.parse_core_api(package_root / "catlass" / "core_api.py")
    pages = generator.generate_pages(docs_dir=package_root / "docs" / "en" / "api")
    page = pages[pathlib.Path("language/system.md")]

    entry = entries["tla.arch.popc"]
    assert entry.qualified_name == "catlass.core_api.arch_popc"
    assert [(param.name, param.annotation) for param in entry.params] == [("value", "Any")]
    assert entry.returns == "Int32"
    assert page.count("### `tla.arch.popc`") == 1


def test_scalar_aware_aliases_have_public_signatures() -> None:
    """Do not expose the narrower vector-helper signature for scalar overloads."""
    package_root = pathlib.Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(package_root / "tools"))
    generator = importlib.import_module("generate_kernel_api_reference")
    tree = ast.parse(
        (package_root / "catlass" / "core_api.py").read_text(encoding="utf-8")
    )

    unary = generator._collect_unary_aliases(
        tree,
        {"exp", "sqrt", "abs", "neg"},
        generator._unary_op_template(tree),
    )
    for name in ("exp", "sqrt", "abs"):
        assert unary[name].params[0].annotation == "VectorSSA | Numeric"
        assert unary[name].returns == "VectorSSA | Numeric"
    assert unary["neg"].params[0].annotation == "VectorSSA"
    assert unary["neg"].returns == "VectorSSA"

    # Logarithms have a mode parameter in addition to the unary arguments.
    entries = generator.parse_core_api(package_root / "catlass" / "core_api.py")
    for name in ("tla.log", "tla.math.log2", "tla.math.log10"):
        log_entry = entries[name]
        assert [param.name for param in log_entry.params] == ["operand", "mask", "mode"]
        assert log_entry.params[0].annotation == "VectorSSA | Numeric"
        assert log_entry.returns == "VectorSSA | Numeric"

    for name in ("log2", "log10"):
        entry = entries[f"tla.math.{name}"]
        assert entry.qualified_name == f"catlass.core_api.{name}"
        assert f"tla.{name}" not in entries
        assert f"`tla.{name}`" in entry.docstring

    binary = generator._collect_scalar_aware_binary_aliases(tree, {"max", "min"})
    assert set(binary) == {"max", "min"}
    assert all(entry.returns == "VectorSSA | Numeric" for entry in binary.values())
