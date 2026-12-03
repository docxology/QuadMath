# Core geometry and arithmetic

`quadmath.core` contains quadray coordinates, tetrahedron geometry, and the
shared numerical routines used by the lattice and example modules. Start with
the [source module map](../../README.md) for package boundaries and the
[methods chapter](../../../docs/chapters/03_quadray_methods.md) for derivations.

| Module | Choose it for |
| --- | --- |
| [`quadray.py`](quadray.py) | Quadray labels, XYZ embeddings, exact metrics and affine operations, native tetrahedron volumes, and quaternion helpers |
| [`linalg_utils.py`](linalg_utils.py) | Bareiss determinant and rank, and integer adjugate |
| [`cayley_menger.py`](cayley_menger.py) | Floating tetrahedron volume and radii from a squared-distance matrix |
| [`geometry.py`](geometry.py) | Minkowski interval, Lorentz factor, proper time, and spacetime classification |
| [`metrics.py`](metrics.py) | Information metrics, Fisher matrix diagnostics, and quaternion error and dispersion |
| [`symbolic.py`](symbolic.py) | SymPy expressions for tetrahedron volume and volume conversion |
| [`examples.py`](examples.py) | Worked IVM neighbor, tetrahedron, and optimization configurations |

## Coordinates and units

- A `Quadray` stores a four-component label. Adding a common offset to every
  component represents the same point; `normalize()` subtracts the minimum to
  select the representative with a zero component. Dataclass equality compares
  stored labels.
- `to_xyz(q, embedding)` takes three rows of four coefficients. A zero-sum row
  cancels a common offset. Rational inputs and coefficients give exact values
  for that row, while finite floating inputs are evaluated as represented
  binary rationals before rounding the result to float. The built-in embedding
  has floating coefficients and applies integer sums directly to plain integer
  `Quadray` labels before returning floats.
- `squared_distance_exact` and the other exact metric helpers report `Fraction`
  values where their result is scalar and rational. Use the metric helper's
  documented embedding and units when comparing values.
- `integer_tetra_volume` and `ace_tetravolume_5x5` return a `Fraction` in native
  IVM units. The lattice determinant magnitude is divided by four, so the
  primitive tetrahedron has volume `1/4`. Under the scale-one XYZ embedding,
  XYZ volume is `8/3` times the native volume.

See the [specification](../../../docs/specification.md) for conventions, the
[conversion chapter](../../../docs/chapters/14_conversions_spec.md) for inverse
conversion APIs, and the [core contributor guide](AGENTS.md) for regression
checks.
