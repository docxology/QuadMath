# Generated manuscript projection and published figure assets

Edit [canonical chapters](../chapters/01_introduction.md), then
regenerate this template-layout tree. The [manuscript workflow](../MANUSCRIPT_STATUS.md)
owns setup, isolation and production-font rendering requirements.

## Authoritative content versus maintained template metadata

| Files | Role | Editing rule |
|---|---|---|
| `00_abstract.md` | Separately authored overview outside the chapter port | Align with the current development version |
| Ported numbered chapters, `preamble.md` | Projection of `docs/chapters/` | Edit source, regenerate glossary if needed, then re-port |
| `98_symbols_glossary.md` | Projection of source chapter `10` | Regenerate through `generate_glossary.py`, not here |
| `99_resources.md` | Projection of source chapter `07` | Edit canonical bibliography prose and re-port |
| `docs/figures/` | Required generated raster assets and graphical-abstract SVG companion | Regenerate through the owning figure scripts, then re-port |
| Configuration, bibliography, [claim ledger](claim-ledger.yaml), and directory guides | Maintained template metadata, evidence and guidance | Keep numeric claims tied to their declared formulas, recorded inputs or exact receipts |

## Port only the current source; do not retain repair shims

```bash
uv run --locked --python 3.13 --group dev python docs/manuscript/port_from_source.py --figures-dir /path/to/isolated-run/figures
```

The porter rebases images to the shared figure directory and uses public
repository URLs for chapter and source links in the projected edition.
The projection uses dollar-delimited inline math for the shared renderer.
Canonical chapters retain checkout-relative links. The porter also maps
the resource and glossary filenames. Other content, including the already-closed preamble, comes
from the canonical source unchanged. Correct code anchors in the source;
there is no separate repair-only version of chapter 09.

The porter copies only files named in `FIGURE_NAMES` in
[`port_from_source.py`](port_from_source.py), including the graphical
abstract's PNG and SVG, into `docs/figures/`. A missing named file raises
`FileNotFoundError`. The porter writes the tracked projection and figure
files before checking relative links and Markdown fragments. Preserve
unrelated local changes or use a disposable checkout for regeneration.

## Inspect the vector abstract and numerical figure boundaries

The [graphical abstract SVG](../figures/graphical_abstract_quadray.svg) preserves
the actual scale-one basis rays and full twelve-around-one FCC contact cluster.
Its PNG counterpart is embedded in the manuscript for the PDF toolchain.
The regression, categorical and simplex figures label their actual models,
units, feasible domains and recorded rather than presumed convergence.

## Current projection metadata versus the archived v1 deposit

`config.yaml` describes the current scripted projection: its `paper.version` and `paper.date` match the current source snapshot, `publication.release_status` is `unreleased`, and it declares no current deposit DOI. Archived v1 publication metadata (version 1.0.0, date 2025-08-16, DOI `10.5281/zenodo.16887800`) lives only under `publication.archived_v1` as historical provenance, not as an identity for a fresh render.

## Distinguish template compatibility from a successful PDF build

This layout supplies numbered chapters, fenced preamble, bibliography and
configuration for the external template renderer. The local production
pipeline is [`render_pdf.sh`](../../quadmath/scripts/render_pdf.sh); its real
font/TeX/Pandoc/video build has a separate Linux CI gate. Old deposited PDFs
and release assets remain evidence for their archived versions, not for an
unrendered changed checkout.

## Link equations in the Template HTML reader

Run this web-only step after Template Stage 03 has produced PDF and HTML
together, and before Stage 04 records the output fingerprints. From the
QuadMath checkout, use the Python 3.13 environment in the
[pinned reader workflow](../MANUSCRIPT_STATUS.md#render-the-pinned-template-editions)
and pass the output directory from that run.

```bash
uv run --locked --python 3.13 python quadmath/scripts/link_web_equations.py output
```

The step reads numbered equation entries from the combined PDF's auxiliary
file. It checks their order against the combined HTML, then links equation
references in the combined and section pages. Section pages link back to the
combined reader when the equation is in another section. The generated
equation IDs are separate from heading IDs. The step leaves the PDF, authored
chapters, and displayed formulas intact. Use matched outputs from the same
Stage 03 run. After an interruption, rerun this step on those outputs. It checks
already-linked pages against the same PDF before replacing any remaining pages.
