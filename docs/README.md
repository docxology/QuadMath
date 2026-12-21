# QuadMath Documentation: Operational Guides and Canonical Mathematics

This index describes the development checkout, not a frozen package release or
a new receipt for the [archived manuscript DOI](https://zenodo.org/records/16887800).

## Choose a task

| Need | Guide |
|---|---|
| Install, import and orient yourself | [Root README](../README.md), [repository tour](overview.md) |
| Understand runtime modules and exactness | [Source guide](../src/README.md), [architecture](architecture.md) |
| Find package exports and output boundaries | [Python interfaces](api/README.md) |
| Change code/docs safely, then integrate | [Workflow](workflow.md), [development checks](development/README.md), [tests](../tests/README.md) |
| Fit fields, extend boundary values or identify trajectories | [Learning operations](learning/README.md) |
| Measure runtime, analyze samples or render statistics figures | [Analysis operations](analysis/README.md) |
| Understand Lean declarations and trust limits | [Lean scope](lean/README.md) |
| Generate figures, PDF or TeX | [Manuscript tools](../quadmath/README.md) |
| Understand the template-layout projection | [Projection guide](manuscript/README.md), [manuscript status](MANUSCRIPT_STATUS.md) |
| Inspect original/rebuilt wheels and release evidence | [Package receipts](workflow.md#installed-distribution-evidence-by-python-version), [0.7.0 notes](../CHANGELOG.md#070--2026-11-09), [authoritative suite guide](https://github.com/docxology/symergetics/blob/main/docs/synergetics-suite.md) |

## Canonical mathematical reading

[`docs/chapters/`](chapters/README.md) is the editing source of
truth. Start with [SPEC.md](specification.md),
[quadray methods](chapters/03_quadray_methods.md), and
[conversions](chapters/14_conversions_spec.md). Specialized treatments:
[field learning](chapters/11_ivm_field_learning.md),
[dynamics](chapters/12_ivm_dynamics.md),
[evaluation](chapters/15_learning_evaluation.md),
[benchmarks/statistics](chapters/17_benchmarks_statistics.md), and
[API glossary](chapters/10_symbols_glossary.md).

`docs/manuscript/` is a scripted projection with rewritten layout/figure paths;
its numbered chapters come from the canonical source. The porter copies
generated figures into `docs/figures/`. For figure recipes and the asset
handoff, see the [figure tools](../quadmath/README.md#python-figure-recipes-with-isolated-outputs)
and [projection guide](manuscript/README.md#port-only-the-current-source-do-not-retain-repair-shims).
Operational pages link to canonical explanations rather than maintaining
conflicting mathematical summaries or current test/file counts.

## Scientific commands and output safety

[Package metadata](../pyproject.toml) declares Python 3.11 or newer. The
checkout’s [`.python-version`](../.python-version) pins the local default to
Python 3.15. For this gallery, follow the [scientific workflow](workflow.md#figure-generation-without-tracked-output-writes)
with locked Python 3.13 commands from the repository root.

```bash
uv sync --locked --python 3.13
QUADMATH_OUTPUT_DIR="$(mktemp -d)/quadmath-results" MPLBACKEND=Agg \
  uv run --locked --python 3.13 python quadmath/scripts/stats_gallery.py
```

This isolates cooperating **Python** generator outputs. The shell PDF renderer
and cleanup script use fixed checkout paths; the override does not isolate their
writes. Preserve tracked and user-generated outputs and use a separate checkout
for isolated PDF work. Validation/build recipes belong to the
[integration workflow](workflow.md); workers do not run suites/builds merely
because they edited documentation. A green command is not semantic or visual
review of every mathematical claim.
