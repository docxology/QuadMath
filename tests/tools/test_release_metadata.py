"""Check development metadata separately from published release identities."""
from __future__ import annotations

import ast
import json
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _dated_release(citation: str, version: str, changelog: str) -> None:
    heading = re.search(
        rf"^##\s+\[?{re.escape(version)}\]?\s+[\u2014\u2013-]\s+(\d{{4}}-\d{{2}}-\d{{2}})\s*$",
        changelog,
        re.MULTILINE,
    )
    assert heading, f"CHANGELOG has no dated {version} release heading"
    assert re.search(rf"^version:\s*[\"']?{re.escape(version)}[\"']?\s*$", citation, re.MULTILINE)
    released = re.search(r'^date-released:\s*["\']?(\d{4}-\d{2}-\d{2})["\']?\s*$', citation, re.MULTILINE)
    assert released and released.group(1) == heading.group(1)


def test_citation_version_and_date_match_release() -> None:
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    _, _, references = citation.partition("\nreferences:\n")
    top = "\n".join(line for line in citation.splitlines() if line and not line[0].isspace())
    reference = next(
        entry for entry in references.split("  - type: software\n")
        if 'url: "https://github.com/docxology/QuadMath/releases/tag/0.7.0"' in entry
    )
    fields = "\n".join(line[4:] for line in reference.splitlines() if line.startswith("    "))
    _dated_release(fields, "0.7.0", changelog)
    assert "date-released: 2026-11-09" in fields.splitlines()
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    version = project["project"]["version"]
    if f"## [{version}] (planned)" in changelog.splitlines():
        assert re.fullmatch(r"\d{4}\.\d{1,2}\.\d{1,2}(?:\.\d+)?", version)
        assert f'version: "{version}"' in top.splitlines()
        assert not re.search(r"^(?:date-released|doi):", top, re.MULTILINE)
    else:
        _dated_release(top, version, changelog)


def test_development_version_matches_package_and_lock() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    packages = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))["package"]
    package, = (p for p in packages if p["name"] == project["name"])
    source = ast.parse((ROOT / "src/quadmath/__init__.py").read_text(encoding="utf-8"))
    value, = (
        ast.literal_eval(node.value) for node in source.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "__version__" for t in node.targets)
    )
    meta = json.loads((ROOT / "codemeta.json").read_text(encoding="utf-8"))
    assert project["version"] == package["version"] == value == meta["version"]
