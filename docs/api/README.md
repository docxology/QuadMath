# QuadMath Python interfaces

The wheel exposes `quadmath` and its submodules. [Package metadata](../../pyproject.toml)
declares Python 3.11 or newer and no installed console command. The
[development workflow](../workflow.md) specifies the interpreters used for
verification and scientific reproduction. Use [checkout tools](../../quadmath/README.md)
for figure generation and manuscript commands.

## Work with coordinates

Use [`quadmath.core.quadray`](../../src/quadmath/core/quadray.py) for rank-three
quadray geometry. `Quadray.normalize()` chooses the representative with minimum
coordinate zero. `integer_tetra_volume` returns a `Fraction` in native IVM units.
`to_xyz(q, embedding)` accepts a 3×4 embedding. Rational inputs with rational
embedding weights retain exact arithmetic. Floating data crosses the float
boundary. Use `DEFAULT_EMBEDDING` for the package convention and
[the specification](../specification.md) for scale, volume, and gauge.

`xyz_to_quadray_canonical(xyz, M=None)` is the exact partial inverse on the
embedding image. It returns a canonical integer `Quadray`, checks the embedding
shape, rank and gauge, and raises when the represented input has no integer
preimage. For approximate geometry, see the separate `quadray_from_xyz`
contract and the [conversion guide](../chapters/14_conversions_spec.md).

## Choose the appropriate data and output boundary

- The [field and dynamics guide](../learning/README.md) explains the two radius
  conventions and distinguishes unconstrained fitting, hard-boundary extension,
  and time evolution. Use the types and parameter names in the source modules.
- [Analysis operations](../analysis/README.md) documents input samples and output
  rows for statistics and timing. Timing depends on the measured environment.
- `Pipeline.then` returns a new pipeline, and `Pipeline.run` passes each result
  to the next `Step`. Call the underlying modules directly when you need their
  full parameters. `run_validation` returns ordered `ValidationReport` records
  for the requested quaternion checks. It records a check's `ValueError` as a
  failed report and propagates other exceptions.
- `get_output_dir`, `get_figure_dir`, and `get_data_dir` return strings and create
  their requested directories. Installed wheel users can set `QUADMATH_OUTPUT_DIR`
  to an explicit destination. Render helpers that use a bare output filename can
  resolve it under the figure directory. Scripts that pass explicit paths or use
  the standalone shell PDF recipe have separate output ownership. Use
  [isolated figure recipes](../../quadmath/README.md#python-figure-recipes-with-isolated-outputs)
  for headless rendering.

## Package-level exports

The entries below are also importable from `quadmath`. Use the linked source
module for full signatures and error handling. Concrete module imports expose
additional interfaces. For example, `quadmath.viz.vis_lattice.gallery` and
`quadmath.viz.vis_stats.gallery` stay in their respective modules. Utilities such
as `quadmath.viz._common` support the implementation. The
[source module guide](../../src/README.md) describes these boundaries and links
underlying mathematical chapters.

| Source module | Package-level exports |
| --- | --- |
| [`quadmath.paths`](../../src/quadmath/paths.py) | `get_repo_root`, `get_output_dir`, `get_data_dir`, `get_figure_dir` |
| [`quadmath.core.quadray`](../../src/quadmath/core/quadray.py) | `Quadray`, `to_xyz`, `integer_tetra_volume`, `ace_tetravolume_5x5`, `DEFAULT_EMBEDDING`, `magnitude`, `dot`, `distance`, `angle`, `centroid`, `centroid_exact`, `affine_combination_exact`, `dot_exact`, `signed_tetra_volume_exact`, `squared_distance_exact`, `squared_norm_exact`, `triangle_area_squared_exact`, `quadray_from_xyz`, `qmul`, `qconjugate`, `qrotate`, `slerp`, `rotate_about_axis` |
| [`quadmath.core.linalg_utils`](../../src/quadmath/core/linalg_utils.py) | `bareiss_determinant_int`, `bareiss_rank`, `integer_adjugate` |
| [`quadmath.core.cayley_menger`](../../src/quadmath/core/cayley_menger.py) | `tetra_volume_cayley_menger`, `ivm_tetra_volume_cayley_menger`, `squared_distances_from_quadrays`, `tetra_circumradius`, `tetra_inradius` |
| [`quadmath.core.geometry`](../../src/quadmath/core/geometry.py) | `minkowski_interval`, `lorentz_factor`, `proper_time`, `spacetime_classify` |
| [`quadmath.core.metrics`](../../src/quadmath/core/metrics.py) | `shannon_entropy`, `information_length`, `fim_eigenspectrum`, `fisher_condition_number`, `fisher_curvature_analysis`, `fisher_quadray_comparison`, `kl_divergence`, `jensen_shannon_divergence`, `fisher_rao_metric`, `angle_error`, `quat_log_euclidean_dispersion` |
| [`quadmath.core.symbolic`](../../src/quadmath/core/symbolic.py) | `cayley_menger_volume_symbolic`, `convert_xyz_volume_to_ivm_symbolic` |
| [`quadmath.core.examples`](../../src/quadmath/core/examples.py) | `example_ivm_neighbors`, `example_volume`, `example_optimize`, `example_cuboctahedron_neighbors`, `example_cuboctahedron_vertices_xyz`, `example_partition_tetra_volume` |
| [`quadmath.lattice.omni_numbering`](../../src/quadmath/lattice/omni_numbering.py) | `NEIGHBOR_MOVES`, `MAX_SHELL`, `shell_count`, `cumulative_count`, `generate_shell`, `sites_through_shell`, `site_index`, `site_at_index` |
| [`quadmath.lattice.ivm_field`](../../src/quadmath/lattice/ivm_field.py) | `IVM_NEIGHBOR_STEPS`, `IVMField`, `TetrahedronFit`, `shell_ball_sites`, `fit_geometry`, `is_ivm_site`, `quadray_shell_norm`, `shell_cardinalities`, `shell_sites` |
| [`quadmath.lattice.ivm_dynamics`](../../src/quadmath/lattice/ivm_dynamics.py) | `DynamicsParams`, `FitResult`, `IVMLattice`, `Trajectory`, `conservative_heat_step`, `dirichlet_energy`, `graph_laplacian`, `fit_trajectory`, `heat_step`, `is_nonincreasing`, `make_lattice`, `majority_step`, `neighbor_shifts`, `render_dynamics_demo`, `simulate`, `site_radius_sq`, `step`, `sum_of_squares` |
| [`quadmath.lattice.lattice_search`](../../src/quadmath/lattice/lattice_search.py) | `squared_distance`, `nearest`, `within_radius` |
| [`quadmath.lattice.conversions`](../../src/quadmath/lattice/conversions.py) | `urner_embedding`, `quadray_to_xyz`, `xyz_to_quadray_canonical`, `quadray_roundtrip`, `embedding_basis` |
| [`quadmath.optimize.nelder_mead_quadray`](../../src/quadmath/optimize/nelder_mead_quadray.py) | `SimplexState`, `order_simplex`, `centroid_excluding`, `project_to_lattice`, `compute_volume`, `nelder_mead_quadray` |
| [`quadmath.optimize.discrete_variational`](../../src/quadmath/optimize/discrete_variational.py) | `neighbor_moves_ivm`, `apply_move`, `DiscretePath`, `discrete_ivm_descent` |
| [`quadmath.inference.information`](../../src/quadmath/inference/information.py) | `fisher_information_matrix`, `fisher_information_quadray`, `natural_gradient_step`, `free_energy`, `finite_difference_gradient`, `perception_update`, `action_update`, `expected_free_energy`, `active_inference_step`, `information_geometric_distance`, `mutual_information`, `information_gain` |
| [`quadmath.stats.statistics`](../../src/quadmath/stats/statistics.py) | `bootstrap_ci`, `cohens_d`, `p_adjust_bonferroni`, `permutation_test`, `sample_mean`, `scaling_fit`, `scaling_predict`, `summarize`, `jackknife_ci`, `benjamini_hochberg`, `welch_t_test`, `rotation_stats` |
| [`quadmath.stats.benchmarks`](../../src/quadmath/stats/benchmarks.py) | `BENCH_DEFAULTS`, `BenchRow`, `time_callable`, `bench_conversions`, `bench_shell_enumeration`, `bench_lattice_search`, `bench_field_fit`, `summary_table`, `run_all` |
| [`quadmath.learn.learning_eval`](../../src/quadmath/learn/learning_eval.py) | `CrossValidationResult`, `LearningCurveResult`, `TrajectorySplitResult`, `cross_validate_field`, `enclosing_radius`, `kfold_site_splits`, `learning_curve`, `trajectory_train_test`, `three_way_split`, `RidgeSiteFit`, `ridge_site_fit`, `GradientDescentTrainer` |
| [`quadmath.viz.visualize`](../../src/quadmath/viz/visualize.py) | `plot_ivm_neighbors`, `animate_simplex`, `plot_simplex_trace`, `plot_partition_tetrahedron`, `animate_discrete_path` |
| [`quadmath.viz.vis_lattice`](../../src/quadmath/viz/vis_lattice.py) | `DEFAULT_PLANE`, `boundary_comparison`, `dynamics_comparison`, `dynamics_strip`, `field_slice`, `shell_scatter`, `SiteLike` |
| [`quadmath.viz.vis_stats`](../../src/quadmath/viz/vis_stats.py) | `plot_ci_bars`, `plot_ecdf`, `plot_latency_hist`, `plot_scaling_loglog` |
| [`quadmath.viz.animations`](../../src/quadmath/viz/animations.py) | `Frame`, `GRID_SIZE`, `diffusion_frames`, `frames_to_gif`, `lattice_frames`, `simplex_frames` |
| [`quadmath.viz.plots`](../../src/quadmath/viz/plots.py) | `plot_error_histogram`, `plot_loss_history`, `plot_shell_growth`, `plot_lattice_shell_3d` |
| [`quadmath.validate`](../../src/quadmath/validate/__init__.py) | `ValidationReport`, `check_associativity`, `check_conjugate_inverse`, `check_double_cover`, `check_normalization`, `check_slerp_midpoint`, `run_validation` |
| [`quadmath.pipeline`](../../src/quadmath/pipeline.py) | `FieldLearner`, `FieldModel`, `Fittable`, `LatticeBall`, `LatticeSource`, `Pipeline`, `Step`, `dynamics_step`, `learn_step`, `sites_step` |
| [`quadmath.tools.glossary_gen`](../../src/quadmath/tools/glossary_gen.py) | `ApiEntry`, `build_api_index`, `generate_markdown_table`, `inject_between_markers` |
