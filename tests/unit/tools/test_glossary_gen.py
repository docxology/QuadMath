from __future__ import annotations

import ast
import os

import pytest

from quadmath.tools.glossary_gen import (
    _format_function_signature,
    build_api_index,
    generate_markdown_table,
    inject_between_markers,
)


def _signature_of(source: str) -> str:
    node = ast.parse(source).body[0]
    assert isinstance(node, ast.FunctionDef)
    return _format_function_signature(node)


def test_format_function_signature_renders_positional_only_separator():
    assert _signature_of("def atomic_savez(path, /, **arrays): pass") == "(path, /, **arrays)"


def test_format_function_signature_renders_keyword_only_separator():
    assert (
        _signature_of("def time_callable(fn, *, trials=5, warmup=1): pass")
        == "(fn, *, trials=, warmup=)"
    )


def test_format_function_signature_handles_posonly_vararg_and_kwonly():
    assert (
        _signature_of("def f(a, b=1, /, *args, c=2, **kwargs): pass")
        == "(a, b, /, *args, c=, **kwargs)"
    )


def test_build_api_index_skips_underscore_prefixed_constants(tmp_path):
    (tmp_path / "mod.py").write_text("_PRIVATE_LIMIT = 3\nPUBLIC_LIMIT = 4\n", encoding="utf-8")
    entries = build_api_index(str(tmp_path))
    assert [(e.module, e.name, e.kind) for e in entries] == [("mod", "PUBLIC_LIMIT", "constant")]


def test_build_api_index_raises_on_syntax_error(tmp_path):
    (tmp_path / "broken.py").write_text("def broken(:\n", encoding="utf-8")
    with pytest.raises(SyntaxError):
        build_api_index(str(tmp_path))


def test_build_api_index_includes_public_symbols():
    src_dir = os.path.join(os.path.dirname(__file__), "..", "..", "..", "src", "quadmath")
    src_dir = os.path.abspath(src_dir)
    entries = build_api_index(src_dir)
    # Basic sanity: expect at least a few known entries
    names = {(e.module, e.name) for e in entries}
    assert ("core.quadray", "Quadray") in names
    assert ("inference.information", "free_energy") in names
    assert ("core.linalg_utils", "bareiss_determinant_int") in names


def test_generate_markdown_table_formats_rows():
    from dataclasses import dataclass

    @dataclass
    class E:
        module: str
        name: str
        kind: str
        signature: str | None
        summary: str

    rows = [
        E("m", "f", "function", "(x)", "do f"),
        E("m", "C", "class", None, "class C"),
    ]
    table = generate_markdown_table(rows)  # type: ignore[arg-type]
    assert "| Module | Symbol | Kind | Signature | Summary |" in table
    assert "`m` | `f` | function | `(x)` | do f" in table
    assert "| `m` | `C` | class |  | class C |" in table
    assert "``" not in table


def test_inject_between_markers_inserts_payload_when_missing_markers():
    original = "alpha"
    begin, end = "<!-- BEGIN X -->", "<!-- END X -->"
    payload = "content"
    updated = inject_between_markers(original, begin, end, payload)
    assert begin in updated and end in updated and payload in updated


def test_inject_between_markers_replaces_between_existing_markers():
    begin, end = "<!-- BEGIN X -->", "<!-- END X -->"
    text = f"pre\n{begin}\nold\n{end}\npost\n"
    updated = inject_between_markers(text, begin, end, "new")
    assert "old" not in updated and "new" in updated


