# Fiber search (prototype, not in the package)

Proposes missing crystal orientations from the residual of a fit, as an alternative to scoring a grid of orientations
(`diffractom.orientation_search.score_candidates`). Kept here so it is not lost; Martin decided (2026-11-09) to add it to
the package only when a sample needs it.

**Idea.** A residual peak at rotation bin o, azimuth bin c in data channel p is the scattering vector g of one of the
channel's plane normals a. Every orientation with U a = g puts a spot there: a one-parameter family (a fiber, the
rotations about g of one such U). Distinct fibers per spot = symmetry classes of the +-normals in the channel (Al: 1-2;
hornblende median 5, max 71; albite median 8, max 84). Per tile: seeds = the M strongest peaks on the rays through it;
each fiber point is scored at all its predicted spots with the Poisson score test on the tile's ray sums,
z = sum w e / sqrt(sum w d) (e, d as `poisson_score_inputs`, wrapped like the grid search); the null is the eta-scrambled
residual. The top lists have the format `select_candidates` reads, so selection and linking are unchanged.

**GPU (fiber_gpu.py).** tile_rays (ray sums of a tile), pass1 (one work-group per fiber: best two points on the strongest
axes, A1FRAC 0.4 of the weight), pass2 (all axes on the best N1 points per tile +-W steps), score_U (given rotations).
Plane normals, the Bragg angle of every normal and the weights come from a one-orientation SinglePhaseForwardOperator
(`operator_axes`). Spot prediction: rho cos(omega + alpha) = -s sin(theta); the e2 component of the rotated normal is
+-sqrt(rho^2 - sin^2 theta), opposite solutions differ by pi in eta (two atan2 per normal, no sincos).

**Results (2026-11-09).**
- Bed (simulated 1 deg Al, 48 injected crystals; liberal selection, 60-epoch refit): fiber 36/48 recovered, held-out
  0.2394, +97 orientations; grid 4 deg 36, 0.2463, +155; oracle 48, 0.2366. M 500/1000/1500/3000: 32/35/36/38 recovered.
  Orientations 0.10 deg median from the truth (no refinement step). Search 17 s (V100).
- Amphibolite with injected crystals: recovered hornblende 31/48, albite 20/48, held-out 21.079 vs grid 27/14, 21.228
  (oracle 21.094).
- Real amphibolite (residual of tvt10): held-out 21.086 -> grid 20.942, fiber M 1500 20.871, M 3000 20.855; grid + fiber
  union 20.898. The added crystals hold ~0.3 % (hornblende) / ~1 % (albite) of the weight: the bulk-ODF starting basis
  already holds almost all of it, so on this sample the search is not the bottleneck.
- Speed (V100): amphibolite ~3.5 min per phase for the grid search incl. refinement; fiber ~6 min (M 1500) / ~10 min
  (M 3000) per phase.

**Files.** fiber_gpu.py (module), index_search.py (geometry, residual peaks, NumPy predict_spots / score_fibers),
fiber_bed.py (bed driver), am_fiber.py (amphibolite: MODE check | subset | full, PART i:n), fiber_merge.py (merge parts),
merge_union.py, check_numpy.py (GPU == NumPy score), fiber_numpy_bed.py (NumPy prototype with diagnostics),
bench_kernel.py (kernel timing). They read data from the scratch workspaces (BED_DIR, AM_DIR); the original copies with
British names are in claude_scratch/searchbed and claude_scratch/am_night.

**To put it in the package:** a `fiber_candidates(op, inputs, tiles, ...)` next to `score_candidates`, returning its top
lists; tests against index_search (NumPy) and a small injected-crystal test.
