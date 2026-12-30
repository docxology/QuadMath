"""The manuscript projection config describes current sources, not archived v1."""
from __future__ import annotations

import re
import tomllib
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "docs" / "manuscript" / "config.yaml"


def _scalar(raw: str) -> str:
    return raw.split("#", 1)[0].strip().strip("\"'")


def _block_fields(lines: list[str], header: str, indent: int) -> dict[str, str]:
    header_prefix = " " * indent
    field_prefix = " " * (indent + 2)
    fields: dict[str, str] = {}
    inside = False
    for line in lines:
        if line == f"{header_prefix}{header}:":
            inside = True
            continue
        if inside:
            if line and (len(line) - len(line.lstrip(" "))) <= indent:
                break
            match = re.match(rf"^{field_prefix}([a-z0-9_]+):\s*(.*)$", line)
            if match and _scalar(match.group(2)):
                fields[match.group(1)] = _scalar(match.group(2))
    return fields


def test_projection_config_matches_current_source():
    lines = CONFIG.read_text(encoding="utf-8").splitlines()
    paper = _block_fields(lines, "paper", 0)
    publication = _block_fields(lines, "publication", 0)
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    heading = re.search(
        rf"^##\s+\[?{re.escape(version)}\]?\s+[\u2014\u2013-]\s+(\d{{4}}-\d{{2}}-\d{{2}})\s*$",
        changelog,
        re.MULTILINE,
    )
    assert paper["version"] == version
    if f"## [{version}] (planned)" in changelog.splitlines():
        assert heading is None
        assert re.fullmatch(r"\d{4}\.\d{1,2}\.\d{1,2}(?:\.\d+)?", version)
        year, month, day = map(int, version.split(".")[:3])
        assert paper["date"] == date(year, month, day).isoformat()
    else:
        assert heading, "CHANGELOG has no dated heading for the current version"
        assert paper["date"] == heading.group(1)
    assert publication["release_status"] == "unreleased"
    assert "doi" not in publication


def test_archived_v1_deposit_metadata_is_not_current_projection_identity():
    lines = CONFIG.read_text(encoding="utf-8").splitlines()
    paper = _block_fields(lines, "paper", 0)
    publication = _block_fields(lines, "publication", 0)
    archived = _block_fields(lines, "archived_v1", 2)
    assert archived == {
        "version": "1.0.0",
        "date": "2025-08-16",
        "doi": "10.5281/zenodo.16887800",
        "record_url": "https://zenodo.org/records/16887800",
        "note": archived["note"],
    }
    assert paper["version"] != archived["version"]
    assert paper["date"] != archived["date"]
    assert "10.5281/zenodo.16887800" not in paper.values()
    assert "10.5281/zenodo.16887800" not in publication.values()
