"""Release metadata agreement between CITATION, pyproject and CHANGELOG."""
from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_citation_version_and_date_match_release():
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    heading = re.search(
        rf"^##\s+\[?{re.escape(version)}\]?\s+[\u2014\u2013-]\s+(\d{{4}}-\d{{2}}-\d{{2}})\s*$",
        changelog,
        re.MULTILINE,
    )
    assert heading, f"CHANGELOG has no dated {version} release heading"
    assert re.search(rf"^version:\s*[\"']?{re.escape(version)}[\"']?\s*$", citation, re.MULTILINE)
    released = re.search(r'^date-released:\s*["\']?(\d{4}-\d{2}-\d{2})["\']?\s*$', citation, re.MULTILINE)
    assert released and released.group(1) == heading.group(1)
