# Core contributor guide

Follow the [source rules](../../AGENTS.md). Use the [module guide](README.md)
to find implementations, the [specification](../../../docs/specification.md)
for the stated conventions, and the
[methods chapter](../../../docs/chapters/03_quadray_methods.md) for derivations.

- Preserve the stored-label behavior of `Quadray` and common-offset invariance
  for quotient geometry. Verify custom `to_xyz` maps row by row, including
  maps that do depend on a common offset. Keep rational results and the point
  at which floating inputs round consistent with the public contract.
- For embedding changes, check large common offsets and integer cancellation,
  custom rational and floating rows, one-shot row iterators, and invalid
  shapes. The built-in integer path and general matrix path share the same
  floating boundary for the built-in coefficients.
- Keep native IVM volume, the scale-one XYZ volume, and edge-length
  normalization explicit in code and examples. Check the primitive and unit
  lattice tetrahedra against both exact determinant implementations. Preserve
  orientation for signed volume and the vertex-order behavior it implies.
- Put behavior regressions in [tests/unit/core](../../../tests/unit/core).
  During integration, use the [test guide](../../../tests/README.md) for the
  locked environment, coverage gate, and full verification. The focused suite
  runs with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --locked --python 3.13 pytest -q tests/unit/core`.
