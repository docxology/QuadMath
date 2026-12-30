# Manuscript sources, generated projection and rendering evidence

## Edit canonical chapters, then regenerate the template projection

| Tree | Role | Update path |
|---|---|---|
| [`docs/chapters/`](chapters/01_introduction.md) | Authoritative preamble, chapters, equations, captions and API glossary | Edit authored chapters; regenerate the glossary |
| [`docs/manuscript/`](manuscript/config.yaml) | Generated template-layout projection and copied figures | Run [`port_from_source.py`](manuscript/port_from_source.py); do not hand-edit projected chapters |
| `quadmath/output/` or `QUADMATH_OUTPUT_DIR` | Generated Python figure/data artifacts | Run the registered figure generators |
| `quadmath/output/pdf/`, `quadmath/output/tex/` | Local shell renderer's publications | Run [`render_pdf.sh`](../quadmath/scripts/render_pdf.sh) with its real media/TeX prerequisites |

The source has preamble `00` and chapters `01`–`18`. The projection maps chapter
`07_resources.md` to `99_resources.md` and `10_symbols_glossary.md` to
`98_symbols_glossary.md`; other numbered chapters retain their filenames.
The porter rewrites figure/section/resource links and copies available figures.
Its required manuscript-figure inventory is a render-input contract, not a
claim that every generated PNG is cited in the paper.

## Regenerate Python artifacts without overwriting local output

Run from the repository root, with the scientific and media prerequisites in
the [build guide](../quadmath/README.md):

```bash
OUT="$(mktemp -d)"
export MPLBACKEND=Agg
export QUADMATH_OUTPUT_DIR="$OUT"
export UV_PROJECT_ENVIRONMENT="$OUT/environment"
uv run --locked --python 3.13 --group dev python quadmath/scripts/make_all_figures.py
uv run --locked --python 3.13 --group dev python quadmath/scripts/generate_glossary.py
uv run --locked --python 3.13 --group dev python quadmath/scripts/validate_markdown.py --strict
uv run --locked --python 3.13 --group dev python docs/manuscript/port_from_source.py --figures-dir "$OUT/figures"
uv run --locked --python 3.13 --group dev python docs/development/check_links.py
```

The figure runner's `FIGURE_SCRIPTS` list defines which generators run.
Its manifest contains deduplicated emitted paths relative to the configured
output root. The porter uses its own required asset inventory to select
which files are copied into `docs/figures/`.

The output override isolates Python figure and data generation. The glossary
command still updates the marked block in `docs/chapters/10_symbols_glossary.md`,
and the porter still writes the tracked projection and selected figures.
Use `generate_glossary.py --check` for a read-only glossary check. Preserve
unrelated local edits and keep the generated default output intact.

## Keep mathematical captions aligned with actual simulations

- The Quadray abstract draws a rank-three quotient in physical scale-one XYZ,
  actual basis-ray lengths and a complete twelve-around-one contact cluster.
- Regression figures distinguish actual fitted/generating coefficients, loss
  gradients and their Gram matrices. They do not simulate a biological agent
  or establish geodesic motion.
- Categorical free energy is sampled on its declared feasible simplex face;
  the displayed minimum is grid-restricted. Ideal entropy curvature is labeled
  separately from the library's pseudocount-smoothed objective.
- Integer Nelder–Mead snapshots include the final recorded frame. The marked
  best vertex is measured from that frame, not hard-coded at the origin.

## Separate source checks, PDF builds and archived publications

The local shell pipeline regenerates figures/glossary, validates the canonical
chapters and builds per-chapter plus combined PDFs through Pandoc/XeLaTeX.
`--skip-figures` skips figure generation, not glossary or source validation.
Python output helpers honor `QUADMATH_OUTPUT_DIR`. The shell renderer keeps
PDF and TeX output under `quadmath/output/` and writes its combined PDF as
`quadmath/output/pdf/quadmath_review.pdf`. Use a separate checkout to
isolate its glossary and output writes.

The [Linux verification workflow](../.github/workflows/verify.yml) provisions
the real font/TeX/Pandoc/video toolchain and exercises the manuscript build.
The local macOS build previously failed to load the required DejaVu fonts;
source validation or an alternate-font diagnostic is not evidence that this
production-font build succeeded.

`docs/manuscript/config.yaml` describes the current scripted projection: `paper.version` and `paper.date` agree with the current source snapshot, `publication.release_status` is `unreleased`, and no current deposit DOI is declared. The archived v1 PDF metadata (version 1.0.0, date 2025-08-16, DOI 10.5281/zenodo.16887800) is retained only under `publication.archived_v1` as historical provenance and must not be read as metadata for the current projection. A regression test asserts this separation.

Zenodo preserves the [v1 manuscript PDF](https://zenodo.org/records/16887800) and the [0.1 software snapshot](https://zenodo.org/records/16887791) in separate deposits. GitHub release assets identify their archived versions. Neither their page
counts nor old render/test statistics describe a changed `main` checkout.
Current release and verification boundaries are in the [changelog](../CHANGELOG.md)
and [suite guide](https://github.com/docxology/symergetics/blob/main/docs/synergetics-suite.md).

## Render the pinned Template editions

Use Git, Python 3.13 for the QuadMath fixture, the pinned Template
environment, Pandoc 3.14 and its compatible pandoc-crossref, XeLaTeX,
BibTeX, and Poppler. This workflow stages the committed PNG figures in
the disposable reader's `output/figures/` and writes a fresh geometry
evidence record. The SVG companion remains in the tracked figure source
tree. The porter includes both the PNG and SVG in its required assets.
The published archives and local shell build retain their own provenance.

Start from a clean QuadMath checkout. Run the equation linker on the matched
Stage 03 PDF and HTML before Stage 04 records their fingerprints.
[HTML equation linking](manuscript/README.md#link-equations-in-the-template-html-reader)

```bash
set -e
source_checkout="$(pwd -P)"
source_commit="$(git rev-parse HEAD)"
scratch="$(mktemp -d)"
renderer="$scratch/template"
git clone https://github.com/docxology/template.git "$renderer"
git -C "$renderer" checkout --detach 87704feae0a4490ef7dad9c931d268e8c30273c2
mkdir -p "$renderer/projects/working"
git clone "$source_checkout" "$renderer/projects/working/QuadMath"
cd "$renderer/projects/working/QuadMath"
git checkout --detach "$source_commit"
printf '\n/output/\n' >> .git/info/exclude

uv run --locked --python 3.13 python quadmath/scripts/validate_markdown.py --strict
uv run --locked --python 3.13 python docs/development/check_links.py .
uv run --locked --python 3.13 python docs/manuscript/geometry_evidence.py
mkdir -p output/figures
cp docs/figures/*.png output/figures/

cd "$renderer"
uv sync --locked
uv run --no-sync python scripts/pipeline/stage_03_render.py --project working/QuadMath
(
  cd "$renderer/projects/working/QuadMath"
  uv run --locked --python 3.13 python quadmath/scripts/link_web_equations.py output
)
uv run --no-sync python scripts/pipeline/stage_04_validate.py --project working/QuadMath
printf '%s\n' "$renderer/projects/working/QuadMath/output"
```

The combined PDF is `pdf/QuadMath_combined.pdf` and the combined HTML
entry is `web/index.html` under that output directory. The geometry receipt
is `data/tetra-volume-fixture.json`. Render and validation reports are
in `reports/`.
