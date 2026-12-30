# Versioning and releases

QuadMath uses calendar versions for new development. Use `YYYY.MM.DD`
for a snapshot and add a numeric suffix for another snapshot on the same
day. The current development version is `2026.12.29`.

Keep `pyproject.toml`, `uv.lock`, `quadmath.__version__`, `codemeta.json`,
`CITATION.cff`, the manuscript configuration and the planned changelog
entry in sync. Cite development checkouts by commit. The release date
in the citation reference belongs to [0.7.0](https://github.com/docxology/QuadMath/releases/tag/0.7.0),
published on 2026-11-09. Its artifacts and the archived v1 PDF retain
their existing identities.

For an approved release, date its changelog heading and top-level
citation, preserve earlier release references and update the development
snapshot test for the next cycle.

Before release: regenerate derived docs, run tests, add release notes under
`docs/releases/`, and tag only with maintainer authorization. Never move or
delete tags or minted DOIs.
