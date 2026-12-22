# Changelog

## 0.5.2: exact cell spectra for the Bragg-edge model in one batched GPU pass

### Changed default: `exact_cell_matrix(method="batched")`
- The exact spectra of orientation cells (Bragg-edge model, cells = unions of Voronoi regions) are computed many cells
  per GPU launch: each Voronoi piece is found as a polytope in the gnomonic chart about its center (Qhull), its
  largest rotation angle is taken from the farthest vertex, and only the half-spaces that touch it are kept. The sums,
  the wavelength kernel and the piece volumes are done on the GPU, deterministically (no atomics).
- Agrees with the cell-by-cell loop to the quadrature error (K 3072 cells, 4 beams, against 4x finer arc steps:
  loop 2.3e-4, batched 3.4e-4 relative L2; batched vs loop 4e-4, K 384 1.1e-4). 23x faster per cell and beam at
  K 3072 (V100); K 16384 with 4 beams in about 1 min.
- `exact_cell_matrix(method="reference")` gives the earlier cell-by-cell loop, bitwise as before.

### Documentation
- `docs/for_agents.md`: general rules from rock and steel runs (reused inputs and script defaults are decisions;
  global vs local use of a basis by grain size; OSEM vs SPDHG; factors on the prediction; several phases; fitted vs
  held-out gaps; comparable score spaces).

## 0.5.1: eta with pyFAI 2026.9, detector frames to ring data, measured background

### Fixed: eta with pyFAI 2026.9 and a detector orientation other than 3
- pyFAI 2026.9 changed chi (and `integrate2d`) for ponis with `orientation` 1, 2 or 4: it now follows the orientation
  (1: turned by 180 deg, 2 and 4: mirrored); up to 2026.1 it did not. `geometry_from_pyfai` and `RingBinner` assumed
  the old rule, so with the new pyFAI their eta directions were wrong for those ponis (also in 0.5.0). They now
  measure the installed pyFAI's rule. Orientation 3 (pyFAI's default) and older pyFAI versions: unchanged. Integrate
  the data with the same pyFAI and poni as are given to `geometry_from_pyfai`.
- `DetectorGeometry.from_pyfai` (raw-detector model) takes ponis of all four detector orientations, with pyFAI's
  2 theta and chi; for 1, 2 and 4 it returned 2 theta off by up to 0.02 rad (0.5.0).

### Background measured beside the rings
- `RingBinner(..., side_windows=rings.side_windows(profile))` and `binner(frames, background=True)`: also returns the
  background of every segment, from the counts in a window on each side of its ring, interpolated in two-theta, in the
  units of the data, for `Poisson(..., background=)`. It is linear in the counts, so a powder and a few large grains
  with the same mean radial profile get the same background (a median over the rotation takes a powder ring itself as
  background).
- `RingTable.side_windows(profile)`: places the windows on the measured mean radial profile, clear of peak tails and of
  peaks that are not in the table.
- Without these arguments nothing changes. Which background suits which data: section 3.6 of docs/for_agents.md.

### Changed default: the refiner's largest rotation per step
- `OrientationRefiner(max_rot=...)`: 1 deg (was 0.2 deg). Held-out deviance in the same time, 0.2 -> 1 deg: FeSi
  9.0 -> 7.8, superalloy 9.5 -> 8.3, NMC 2.76 -> 2.74, simulation 0.045 -> 0.023, Al1050 and Cu2O the same, alumina
  41.0 -> 41.3. `max_rot=np.deg2rad(0.2)` gives the old steps.

### geometry_from_pyfai takes the detector's readout
- `geometry_from_pyfai(ai, rotation_axis, rows=..., columns=..., frame=None)`: `rows` and `columns` = the direction in
  which the row and column index grow on the detector, seen from the sample (`"up"`, `"down"`, `"left"`, `"right"`;
  DanMAX `rows="down", columns="right"`, ID11 `rows="up", columns="right"`). It returns `eta_0_direction`, `eta_sign`
  and `wavelength`; pyFAI's chi goes into `eta_angles` as is. This also covers detectors whose stored image is
  transposed. `RingBinner` takes `rows` and `columns` too. ImageD11: o11 = -1 means rows "down", +1 "up"; o22 = -1
  columns "right", +1 "left".
- New optional cfg key `eta_sign` (+1 default, -1): eta turns left-handed about the beam (eta = 90 deg along
  eta_0_direction x beam_direction), so data whose azimuth runs the other way keep their angles. Without the key
  results are bitwise unchanged.
- The 0.5.0 call `geometry_from_pyfai(ai, rotation_axis, chi, origin)` still works, with a DeprecationWarning; it
  describes the same geometry and returns what it returned (eta_angles = chi or -chi). The geometry of 0.5.0 was
  correct; this is a change of interface only.

### Frames to ring data
- `RingTable` (integration windows from a `Material`, merged families, select/drop, JSON) and `RingBinner` (sums
  detector frames over (eta bin, ring window) segments with pyFAI's geometry; solid angle and polarization 0.99 by
  default; returns the data with b / gain = photon counts, plus `gain`, `weights` and the cfg keys of
  `geometry_from_pyfai`). The user guide's "Preparing your data" uses it; integrate2d data still work (`pyfai_gain`).
- pyFAI is a dependency.
- Memory plans: `diffractom.memory`, `solver.plan_memory()`, `estimate_memory` (merged 2026-12-15).

## 0.5.0.post1: README on PyPI

- The README's images load on PyPI (and on phones): the media come from raw files in diffractom-media instead of
  release downloads, the logo and links are absolute, and the PyPI copy uses smaller versions of the large
  animations and links its section anchors to GitHub. No code changes.

## 0.5.0: pip install diffractom, sparse counts, OSEM refits

### Install from PyPI
- `pip install diffractom` (wheel and sdist on PyPI; `pip install -U diffractom` updates). The conda environment
  stays the tested setup; `pip install "git+https://github.com/msaca-okse/diffractom.git"` gives main between
  releases. Releases are published by the GitHub workflow `publish` (trusted publishing) when a GitHub release is
  made.
- No dependency needs a compiler any more (pyclblast is gone, see below).
- gemmi is a dependency (it was only in the conda environment): `Material.from_cif` needs it for CIFs that give
  only the space group, and the structure-factor ring intensities use it.
- psutil is a dependency (it was only in the conda environment): the memory plans read the available host memory
  with it (without it only on Linux).

### Fixed: geometry_from_pyfai's eta (breaking: new required arguments)
- pyFAI's azimuth chi is measured in the stored image, from its column axis (chi = 0) towards its row axis
  (chi = 90 deg), whatever the poni's `orientation` (the flag only moves the poni's reference corner). Whether chi
  turns right- or left-handed about the beam therefore depends on how the detector stores its image. The 0.4 function
  assumed one fixed layout and returned an `eta_0_direction` for `eta_angles = chi` that was wrong for every real
  layout: off by pi about the beam for a detector stored with pixel (0, 0) at the top left seen from the sample
  (DanMAX's Pilatus), mirrored across the plane of beam and rotation axis for pyFAI's native bottom-left layout (ESRF
  ID11). Bulk data fit equally well in the mirrored geometry with the opposite rotation sense, so a fit did not show it.
- `geometry_from_pyfai(ai, rotation_axis, chi, origin, frame=None)`: `chi` = the integrate2d result (or chi in
  radians), `origin` = where pixel (0, 0) is seen from the sample ("top left", "top right", "bottom left", "bottom
  right"), both required; returns `eta_angles` (chi or -chi), `eta_0_direction` and `wavelength`. 0.4 calls with two
  arguments raise a TypeError. ImageD11's o11 = -1 means "top", +1 "bottom"; o22 = -1 "left", +1 "right".
- Checked end to end on a simulated scan (stored image in all four layouts, both rotation senses, both translation
  directions): pyFAI + diffractom and ImageD11 recover the true grains and map.
- The published Al1050 results used eta = chi with eta_0_direction [0, -1, 0] set by hand: correct for DanMAX's
  layout, unchanged.

### Changed: OSEM uses 2 subsets by default
- `OSEM(op, loss)` now splits the fitted angles into 2 subsets (was 8): lower held-out deviance at the same epochs on
  five ID11 datasets (alumina 109.2 vs 114.6), about 8 % more GPU memory. `subsets=8` reproduces earlier results;
  the deprecated `OSEMPoisson` keeps 8.

### Changed: the refiner's refit is OSEM
- `OrientationRefiner.run(x)` refits the coefficients between Gauss-Newton steps with `epochs` OSEM epochs over 2
  subsets (was SPDHG). On five ESRF ID11 datasets (alumina, Cu2O, NMC, FeSi, a superalloy; same basis and steps, OSEM
  also for the fit before refinement) the refined held-out deviance was 17-26 % lower; 2 subsets as good as or
  better than 8. `run(x, refit="spdhg")` reproduces earlier results.

### Sparse counts
- `SparseCounts` (optimization.sparse_counts): data stored as the cells with counts only. `OSEM` and `SPDHG` with
  `Poisson(SparseCounts)` run on those cells (empty cells through the sensitivity), for binnings whose dense data
  do not fit: ID11 alumina at 0.5 x 0.25 deg (2.1e9 cells, 22 % nonzero) fits and refines in 25 GB.
- `OrientationRefiner(..., subsets=M)` works over angle subsets (compact residual and curvature).
- Cell lists: the local-basis and the `(K, Ny, Nx)` operators evaluate the forward, the adjoint and the periodic
  adjoints (sums over the empty cells) at the counted cells only (`cells="auto"`). `OSEM`, `SPDHG` and
  `OrientationRefiner` on `SparseCounts` then hold no data-sized array: the refinement at fine binning goes from GBs to
  MBs. Full-resolution ID11 fits (every translation, 0.25 deg rotation bins) run in 4-30 GB.
- `TV` with sparse counts (SPDHG) and with the local basis (neighbours through the shared voxels).
- `PDHG(op, Poisson(SparseCounts))` runs as SPDHG with one subset; `FISTA` and Huber / least squares warn that they
  expand sparse counts to dense data.
- `op.set_pf_pruning(keep)`: the stored sparse PF only at the (angle, segment) columns with counts.
- Probed directions are factored above 1 GB (`coords_storage="auto"`): two small tables instead of one
  (rotation node, eta node, ring) table; bitwise unchanged below.
- `EventBuilder.add_imaged11_scan`: ImageD11 sparse (segmented) files into raw-detector events. ImageD11 drops pixels
  at or below its threshold; they are read as zero counts, which biases a fitted background low.

### New helpers
- `evaluation`: `null_model` (texture-free reference), `coarse_deviance` (deviance in a common coarse space),
  `median_background`, `poisson_best_scale` (one global scale).
- `utils.counting.spot_widths` (spot FWHM in rotation and eta, suggested bins), `utils.rotation_center`
  (`rotation_center_friedel`: the axis of 360-degree and half scans from Friedel symmetry; `sample_radius`,
  `disk_support`), `utils.detector_corrections` (coverage, polarization x solid angle per (eta, ring) cell,
  Lorentz-blind band).

### Memory and speed
- Refinement: the SPDHG refit shares the refiner's data and buffers; memory plans raise MemoryError before a run;
  `detector_coordinates` 2x faster (bitwise); `poisson_best_scale` over the counted cells only.

### Fix: large images in the local-basis operator
- `LocalSinglePhaseForwardOperator` no longer applies the 2^31-element check of the (Nx, Ny, K_batch) image and
  (N_Omega, My, K_batch) sinogram batches, which it does not have: large images with large orientation batches (1616 x
  1616 steel images with 4-5 rings) failed at set-up unless max_gb was made very small. Results unchanged.

### Own matrix products in OpenCL: pyclblast and CLBlast are no longer needed
- The batched matrix products of the dense PF path (`pf_mode="dense"`), `MatrixTomographicOperator` and the
  experimental `FISTAGram` use diffractom's own GEMM (`diffractom.operators.gemm`, plain OpenCL like the rest of the
  package) instead of CLBlast through pyclblast. `pip install diffractom` no longer has to build pyclblast (no
  wheels on PyPI, no conda-forge package; it needed a C++ compiler and CLBlast), and `import diffractom` no longer
  fails without it.
- The kernel: 64 x 128 tiles of C per work-group (4 x 8 outputs per work-item, 64 x 64 and 32 x 32 for small
  matrices), K in chunks of 16 through local memory, any sizes, transposes, strides and offsets. Each chunk is
  summed on its own before it is added (two-level summation).
- Faster than CLBlast on the shapes the package uses (ms, ours / CLBlast; R batches of M x K times K x N; L40S and
  V100-PCIe): dense PF of the README example (R 180, M 103, K 543, N 900): forward 1.29 / 2.10 and 2.88 / 4.17,
  adjoint 1.34 / 1.97 and 2.96 / 3.64. A larger dense case (R 250, M 200, K 1000, N 3000): forward 18.3 / 28.3 and
  41.9 / 53.7, adjoint 18.3 / 28.4 and 41.7 / 56.0. FISTAGram Gram build (R 180, 544 x 900 x 544): 5.6 / 7.9 and
  12.8 / 15.0. Over 14 benchmark shapes: 0.54-0.74x CLBlast's time on the L40S, 0.48-0.87x on V100s (PCIe and SXM2)
  except one (R 90, 64 x 600 x 128: 1.04x).
- Results change at float32 rounding level (not bitwise; the summation order differs): ours is closer to a float64
  reference than CLBlast (max relative error 2e-7 to 1.1e-6 vs 5e-7 to 4e-6, median 3e-8 to 1.4e-7 vs 8e-8 to
  6e-7). Against the CLBlast results (V100): dense forward / adjoint of the README example 4.7e-7 / 1.7e-7 (max
  difference over max value), 10 FISTA iterations on the dense path 4.3e-7, MatrixTomographicOperator 7e-7,
  FISTAGram Gram matrices 6e-7 and 20 iterations 7e-6. Every other path is bitwise unchanged (sparse, generated,
  spots and auto products, SPDHG, OSEM).

### Provenance: what the "auto" options chose, and how to replay it
- `op.resolved()` (`SinglePhaseForwardOperator`, `LocalSinglePhaseForwardOperator`; `SumOperator`,
  `RayFactorOperator`, `AbsorptionOperator` and `WindowedOperator` pass on their operators') and `solver.resolved()`
  (`FISTA`, `PDHG`, `SPDHG`, `OSEM`): one entry per option with an "auto" or memory-derived default, `{"requested",
  "used", "reason", "affects_results"}`: normalized, quadrature, projector, the Radon kernel timing, max_gb (the
  orientation batches), reserve_coefficient_arrays, sparse_max_gb (and where it came from), pf_mode, pf_storage;
  L, rho, subsets, seed, tv_prob, resident, store_sensitivities, compact, data_storage, diagnostics_interval.
- `resolved()["replay"]`: the keyword arguments that make the same result-affecting choices on any machine
  (`pf_mode`, `projector`, `quadrature`, `normalized`, `max_gb`; the solvers' `rho` or `L`). `quadrature=` now also
  takes a dict of `QuadratureRule` fields (as the record gives it, also after JSON).
- `diffractom.provenance(*objects, **extra)`: versions (and the git commit of a checkout), GPU, time and the
  `resolved()` of each object, JSON-serializable. User guide: memory.md, "Reproducibility".
- `pf_mode="auto"` with a budget from the GPU memory, and `projector="auto"` above 400 x 400 pixels (pyvkfft
  installed or not), log one line each (logger `"diffractom"`, INFO; also printed with `verbose=True`) naming the
  replay argument. `pf_mode="sparse"` that does not fit `sparse_max_gb` still raises MemoryError; its message names
  `pf_mode="generated"` (bitwise the same products, nothing stored).
- Fix: an `OSEM` run with x streamed from host memory (`resident="none"`, or "auto" when x does not fit) from
  `x0=None` now starts from bitwise the same flat level as the resident run (the sum of the sensitivities was taken
  in per-batch partial sums, which rounded differently), so the iterates of the two are bitwise equal. The resident
  run is unchanged.
- Results unchanged (bitwise, checked against 81e8275 on every PF-mode branch and short runs of the four solvers).

### PF from spots: pf_mode="auto" uses it where the stored sparse PF does not fit
- `pf_mode="spots"` stores only a list of spots (a signed pole and the rotation bins where it is within the kernel's
  cut, ~16 bytes per spot) and computes the PF entries in the products: the azimuthal profile in closed form over
  the eta bins (the exact kernel's Gaussian approximation), the rotation bins with the quadrature nodes. PF memory
  11-99x smaller than the stored sparse PF. Al1050 (250 x 151 x 360 x 14, K 29461, sigma 0.6 deg, L40S, SPDHG 30
  epochs): 23.8 s vs 24.0 s sparse, PF 289 MB vs 5.1 GB; setup 4.8 s vs 1.5 s. Every eighth Al1050 orientation
  (K 3683) at sigma 1 / 2 / 3.5 / 5 deg: 1.07 / 0.92 / 0.77 / 0.62x the sparse time. Held-out deviance within
  0.4 % of the sparse PF (the eta profile differs from the exact kernel for wide kernels).
- Now also with `window_parallax` (one factor per orientation, rotation bin and pole axis, the arithmetic of the
  sparse modes), for `LocalSinglePhaseForwardOperator` (opt-in), for decreasing rotation and eta angles, and in
  the differentiable model: `PFGradient` (all groups and the Gauss-Newton blocks; dense and local layouts) and
  `ProjGradient`. A Gauss-Newton refinement (K 300, sigma 2 deg) reached the same held-out deviance with spots as
  with the sparse PF (0.1324 per point).
- Changed default: `pf_mode="auto"` computes the PF from spots where it picked the partly generated sparse PF
  (not every adjoint CSR fits `sparse_max_gb`; Al1050 with a 1.5 GB budget: SPDHG 23.7 s, before 30.4 s) or the
  dense path by fill fraction (Al8 at sigma 5 deg: SPDHG 21.7 s; before dense, which has no omega subsets, so SPDHG
  could not run); with `window_parallax` too (before: partly generated, or dense and an error). Where the sparse
  PF fits, auto keeps it (results unchanged, bitwise). The local-basis operator's auto is unchanged. Spots need
  monotonic rotation angles and kernels below 20 deg; otherwise auto does as before. To reproduce the old choice:
  `pf_mode="generated"` (or `"sparse"` / `"dense"`), or set
  `diffractom.operators.single_phase.pf_matrix.AUTO_SPOTS = AUTO_SPOTS_DENSE = False`.
- Where the sparse PF fits it stays the choice: the speed of spots relative to it depends on the GPU (V100-SXM2,
  SPDHG: README example sigma 1-5 deg 1.08-1.32x the sparse time, Al1050 1.22x, Al8 sigma 3.5 deg 0.83x; L40S:
  as fast or faster from 2 eta bins of sigma). Al1050 bulk ODF (`reconstruct_odf`, levels 0 and 2 now spots,
  before dense and generated; V100-SXM2): 547 s vs 560 s, residuals within 0.1 %.
- `adjoint_multi_cl` (orientation search) and `AbsorptionOperator` need the stored or generated sparse PF: their
  error names `pf_mode="generated"` when auto chose spots.
- Fix: the sparse `PFGradient` left out the per-orientation ring factors (`set_ring_factors`): its entries now carry
  them as the sparse forward does (checked against central differences and the spots gradient). Without ring
  factors bitwise unchanged.

### Coarser eta bins for wide kernels (option, off by default)
- `EtaBinnedOperator(inner, f)` with `eta_binned_cfg(cfg, f)`: the model on f-times wider eta bins (any operator:
  dense, local, with windows, in a `SumOperator` or under a `RayFactorOperator`), spread back to the data's bins
  (each fine bin gets the coarse bin's mean; the adjoint sums the f bins, the exact transpose). Data, weights, losses
  and held-out scores stay on the data's bins. Worth it for kernels much wider than the eta bins: NWA 7034 slice 36,
  the 8 broad aggregates (8 deg kernels, 2.5 deg bins), 6 OSEM epochs (A100): f 1 / 2 / 3 / 4 / 6 / 8: 213 / 94 /
  64 / 53 / 38 / 33 s, held-out deviance +0 / 0.02 / 0.10 / 0.18 / 0.41 / 0.61 %. Not for sharp spots: Al1050
  (0.6 deg kernels, 1 deg bins) f 2: held-out 65.9 -> 77.8.
- `reconstruct_odf(..., eta_binning=None | f | [f per level])`, `bulk_operator(..., eta_binning=f)`.
- Eta-binned ODF levels take L from `lipschitz_bound(op, iterations=2)` (power steps from ones): the 6 steps from
  a random start were 3x low on an Al1050 level and FISTA diverged.
- Fix: `RayFactorOperator.device_bytes()` no longer counts factors given as a pyopencl array (one array shared by
  all phases was counted once per phase: OSEM's memory plan refused NWA slice 36 on 32 and 48 GB GPUs).

### Faster large host-device copies and a faster streamed power iteration
- Large copies between NumPy arrays and the GPU (the solvers' end-of-run x and state, data and weights uploads,
  `op.direct` / `op.adjoint` with NumPy arrays) go in chunks through cached page-locked buffers, the DMA overlapping
  a multi-threaded memcpy (`diffractom.utils.transfer`): NVIDIA copied large pageable arrays device-to-host with one
  CPU thread at 2.7 GB/s (V100 node; 1 GB/s into an untouched `np.zeros` array on the L40S node). V100, 6.4 GB:
  2.3 -> 0.6 s down, 1.35 -> 0.7 s up. SPDHG, K 10000, 400 x 400, 4 epochs (V100): 58.0 -> 52.2 s.
- The streamed power iteration of `FISTA(L="auto")` (`estimate_L_power_streamed`) computes its float64 dot products
  while the adjoint pass downloads (the GPU waited for them) and normalizes during the next upload: the same L
  (bitwise), FISTA setup 69.3 -> 48.1 s (V100, K 10000, 400 x 400), 33.3 -> 21.9 s (L40S, K 100000, 120 x 120).
- Same results (bitwise) everywhere.
- New option (off by default): `FISTA(L="bound")`, an upper bound of the Lipschitz constant guaranteed for the
  non-negative native projector, from power steps started at the all-ones vector (`power_iterations`, default 2;
  `operators.power.lipschitz_bound`); `power_iterations` also sets the steps of `L="auto"` (default 6; fewer
  diverged in tests: the estimate from the random start is 0.45 of the converged value after 3 steps).

### Runs without a GPU (PoCL); one environment for GPU and CPU
- `environment.yml` now installs pyopencl from conda-forge with PoCL (`pocl-cpu`, OpenCL on the CPU) and
  `ocl-icd-system` (the system's GPU drivers): the same environment runs on a GPU, or on the CPU where there is none.
  Same results (V100, README example: bitwise identical to the pip pyopencl environment; full GPU suite passes).
  CPU speed: README example 60 s on a 12-core laptop (V100: 3 s); see "Running without a GPU" in the docs.
- Default device (no `PYOPENCL_CTX`, no `ctx=`/`queue=`): a GPU from its vendor's driver first, then another GPU, a
  CPU last, with a `RuntimeWarning` (about 80 times slower; on a cluster, a sign of a CPU node). Before: the first
  device listed.
- On CPU devices the memory budgets use the host's available memory (psutil or /proc/meminfo).
- The OpenCL kernel `mix` (differentiable windows) is now `window_mix`: `mix` clashed with the OpenCL built-in.
- CI: a GitHub Actions job runs the tests on PoCL at every push, without the slowest (`tests/slow_tests.txt`,
  `pytest -m "not slow"`).

### Native Radon projector: forward skips zero weights, kernels timed per direction at the first call
- The forward kernels (`radon_forward_k`, `radon_forward_tiled`) add only the pixel-bin terms with a nonzero weight
  (warp-uniform branch; 4 bins per work item instead of 3 from 200 x 200 pixels: 10-20 % faster there). Same projections bitwise for finite
  inputs; a NaN / Inf pixel now reaches only the bins its footprint touches (before, also the other bins of the strips
  that read it).
- `ParallelRadon(tiled="auto")` times the candidates of each direction at its first call on that call's arrays (no
  scratch stack, the real channel count): tiled, plain in slices of 128 or 256 channels, or plain over all channels in
  one launch (new; up to 3.5x faster on small grids). Subset projectors share one timing. Plain slices of 64 channels
  are gone (half of each work-group idle); `tiled=False` uses 128.

### Bulk ODF on coarser rotation bins (option, off by default)
- `reconstruct_odf(..., rotation_binning=None)`: an int k fits every level to the mean of k consecutive rotation
  bins (new `odf_basis.bin_rotations`: centers and widths of the coarse bins, a partial last bin kept, step scans
  as one step of rotation per frame). `ODFLevel.rotation_binning` records k; a custom `fit` finds the counts in `op.rotation_bin_counts`.
  Default None: unchanged (bitwise). Al1050 at 500 rotation bins (L40S): ODF 493 s (k 1), 204 s (k 2), 108 s (k 3),
  97 s (k 5). Held-out deviance of the basis fitted on the full data at equal K: the same for large bases
  (K 29464: 65.7, 65.4, 65.5, 66.3) but worse for small ones (K 9210: 73.9, 77.5, 82.1, 93.4).

### Local operator: cooperative adjoint at every batch size
- With its data lines staged in local memory the cooperative PF adjoint is faster than the chunked kernel at every
  orientation batch size (NWA slice 36, L40S: 5.3x at 12 patches per tile, 1.6x at 116; V100 5.7x / 1.7x), so "auto"
  now always uses it (the limit of 16 patches is gone; `DIFFRACTOM_PF_ADJOINT=chunked` gives the earlier kernel).
  Batch size: the adjoint time is flat from max_gb 1-2 on; the default (2 GB) is there, max_gb 0.4 cost 1.6x.

### OSEM: no full forward passes it does not need
- `OSEM.run` computes the deviance per epoch only when verbose (`diagnostics_interval=None`, as SPDHG; each one
  cost a full forward, about half an epoch); `final_f` is computed on first access. The engine (`OSEMPoisson`) with
  `diagnostics_interval=0` no longer runs a full forward at the end (final_f None). Same iterates (bitwise).
  NWA 7034 slice 36 (V100): 21 s of a 63 s fixed cost per call. `diagnostics_interval=1` restores the per-epoch values.

### SPDHG: the full objective only when asked
- `SPDHG` (and `SPDHGPoisson`) no longer computes the objective of the full data after every epoch by default: it
  needs a forward pass of its own (about 15 % of an epoch). Default `diagnostics_interval=None`: every epoch when
  `verbose`, otherwise only at the end (`iter_stats[i]["f"]` is None before the last epoch; `final_f` as before).
  Same iterates (bitwise). 14-15 % faster (V100: K 10000, 400 x 400, 4 epochs 65.2 -> 55.4 s; K 2000, 120 x 120,
  10 epochs 1.02 -> 0.88 s). `diagnostics_interval=1` gives the earlier behavior.

### OSEM does not run out of GPU memory
- `OSEM` plans its GPU memory before the run allocates anything (free device memory, 1.5 GB margin). It stores the
  subset sensitivities A_m^T(w / g) that fit and recomputes the others (`store_sensitivities="auto"`, the new
  default; before: all M, which ran out of memory on large problems: K 10000, 400 x 400 with 8 subsets needs 8 x
  6.4 GB). When x does not fit on the GPU, or is larger than the device's largest buffer, it stays in host memory and
  is streamed batch by batch (`resident="auto"`; `"all"` / `"none"` force one; dense layout without TV). A problem
  that fits neither way raises MemoryError with the sizes before the run starts. Same iterates in every mode
  (bitwise; the streamed run up to the rounding of the flat start level). `solver.engine.memory_plan` shows the plan.
  The plan counts the compact subset arrays and the bfloat16 data storage; streaming works with both.
- `SPDHG` streams the coefficient arrays when one of them is larger than the device's largest buffer (NVIDIA: a
  quarter of the memory); before, `resident="auto"` tried to keep x on the GPU and failed with INVALID_BUFFER_SIZE
  (K 10000, 600 x 600: 14.4 GB on a 48 GB L40S).

### Faster adjoint of the local operator
- The adjoint PF product of `LocalSinglePhaseForwardOperator` shares each orientation patch's row among several
  work-items when a tile holds at most 16 patches (orientation batches up to 16): 2.6-7x faster adjoint at small
  batches (NWA 7034 Oligoclase aggregate at max_gb 0.4: A100 22.7 s -> 3.2 s, A40 36.3 -> 14.0 s); larger
  batches keep the earlier kernel. Same adjoint up to the order of the additions (~3e-7 relative).
  `DIFFRACTOM_PF_ADJOINT=chunked` (earlier kernel) / `coop` force one.

### Deterministic reflection order
- `Material.compute_reflections` orders families with the same 2θ (to 1e-9) by hkl. Before, families with the same
  d-spacing that are not symmetry-equivalent (hkl / khl in Laue classes 6/m, 4/m, -3, e.g. chlorapatite) were ordered
  by last-bit float noise, which differs between CPUs: reflection indices stored on one machine (window or ring lists)
  named other reflections on another. Positions of such tied families can change once; all other positions are
  unchanged. New `Material.reflection_index(hkl)` finds a family by any member: store hkl, not positions.

## 0.4.0: production cleanup

Breaking changes to the API. Results are unchanged (bitwise, checked against 0.3.0.dev0 d4f7ffe) except where noted.

### One eta key: eta is right-handed about the beam
- `eta_90_direction` is gone: eta = 90 deg lies along `beam_direction` x `eta_0_direction` (eta is right-handed about
  the beam, as the rotation angle is about `rotation_axis`, and as pyFAI's chi is). The key, or the keyword, raises
  with this explanation; for data whose eta runs the other way, negate `eta_angles`. Every right-handed pair gives
  the same results (bitwise). `geometry_from_pyfai` returns `eta_0_direction` and `wavelength`. The keys of
  diffractom <= 0.3 (`detector_direction_positive_90`) still work as before; `upgrade_cfg` negates `eta_angles` for
  a pair that ran the other way.

### Your own axes: cfg keys beam_direction and rotation_axis
- New optional cfg keys `beam_direction` (default `[1, 0, 0]`) and `rotation_axis` (default `[0, 0, 1]`): the beam and
  the rotation axis in the user's axes (a beamline's, e.g. cSAXS: beam `[0, 0, 1]`, axis `[0, 1, 0]`; or the sample's
  RD, TD, ND). `eta_0_direction`, the orientations of the basis and `op.orientations` (new: the
  basis orientations, refined ones included, as (K, 3, 3) matrices) are then in those axes; the operators convert at
  the boundary and work in the default axes inside (`Scan.frame`). Without the keys nothing changes (bitwise).
  `geometry_from_pyfai(..., frame=cfg)` returns `eta_0_direction` in the cfg's axes. The differentiable tools
  (`set_pf_parameters`, `rotate_orientations`, `op.grid_rot_cpu`) stay in the default axes.
- orix is a required dependency (was optional: `.[odf]`, `.[examples]`); `OrientationSet.uniform` needs it.

### Angles in radians, normalized="auto", wavelength from the material (round 3)
- Every angle in diffractom is in radians, except the lattice angles alpha, beta, gamma of a unit cell (degrees, as
  in CIF files). Before, these were in degrees: the cfg angles `rotation_angles`, `rotation_bin_width`, `eta_angles`
  (`np.deg2rad` of pyFAI's `integrate2d(...).azimuthal` and of motor angles); `rotation_angles_from_frames` (in and
  out); the beam angles of the Bragg-edge operators; and the orientation-space parameters below. Parameters named
  `*_deg` lost the suffix; calling with the old name raises a TypeError that names the new one. Values that cannot be
  radians raise a ValueError (they look like degrees): cfg angles above 4 pi in magnitude, kernel widths, grid
  spacings, distances and tolerances in orientation space above pi / 4 (`utils.angles.check_radians`). Small values
  in degrees cannot be told apart: convert every call. The old cfg keys (`angle_range`, `eta_angle_range`) keep
  their degrees; `upgrade_cfg` now returns radians. Results equal those of degree inputs to rounding (the angles
  differ in the last bits: e.g. `np.deg2rad(7.5)` vs `7.5 / 180 * pi`).

  | Before (degrees) | Now (radians) |
  |---|---|
  | `OrientationSet.uniform(resolution_deg, ...)`, `.prune(theta_deg)` | `uniform(resolution, ...)`, `prune(theta)` |
  | `odf_basis`: `uniform_fundamental_zone(spacing_deg)`, `bulk_operator(sigma_deg)`, `refine_orientations(spacing_deg)`, `reconstruct_odf(spacing_deg=4.0)`, `reconstruct_odf_phases(spacing_deg=4.0)` (phase key `sigma_deg`), `basis_from_odf(min_distance_deg=0.2)`, `sample_from_odf(min_distance_deg=0.2)`, `thin(min_distance_deg)`, `thin_cells(cell_deg)`, `chord(theta_deg)`, `chord_to_deg`, `nearest_misorientation_deg`, `ODFLevel.spacing_deg / .sigma_deg` | `spacing`, `sigma`, `spacing=np.deg2rad(4.0)`, phase key `sigma`, `min_distance=np.deg2rad(0.2)`, `min_distance`, `cell`, `chord(theta)`, `chord_to_angle`, `nearest_misorientation`, `ODFLevel.spacing / .sigma` |
  | `OrientationRefiner(max_rot_deg=0.2, sigma_min_deg="auto", sigma_max_deg=5.0)`; step info `rot_deg_median`, `rot_deg_max`, `sigma_deg_median`; `.sigma_min_deg` | `max_rot=np.deg2rad(0.2)`, `sigma_min`, `sigma_max=np.deg2rad(5.0)`; `rot_median`, `rot_max`, `sigma_median`; `.sigma_min` |
  | `LocalSupport.from_candidates(tol_deg=1.0)`; `mean_shift_orientations(tol_deg)` outputs `shift_deg`, `spread_deg` | `tol=np.deg2rad(1.0)`; `tol`, outputs `shift`, `spread` |
  | `orientation_search.select_candidates(sep_deg=8, link_deg=5)`, `refine_candidates(levels)` in degrees | `sep`, `link`, `levels` in radians |
  | `OrientationTree(rotations, symmetry, radii_deg, top_edge)` | `radii`, `top_edge` in radians: a `TreeTV` weight is now per radian (the same penalty as before needs the old weight x 180 / pi) |
  | `BraggEdgeTomographicOperator(beam_angles_deg=...)`, `bragg_edge_matrix(beam_angles_deg)`, `build_bragg_matrix_*(beam_angles_deg)` | `beam_angles` |
  | `bragg_cell_integration`: `beam_directions(angles_deg)`, `CellIntegrator(h_arc_deg)`, `exact_cell_matrix(h_arc_deg)`, `VoronoiCells.piece_radii(margin_deg)` | `angles`, `h_arc`, `margin` |
  | `segment_coverage(two_theta, eta_deg, ..., eta_edges_deg)`, `segment_coverage_pyfai(..., eta_edges_deg)` | `eta`, `eta_edges` |
  | `differentiable.exit_classes(op, width_deg=2.0)` | `width=np.deg2rad(2.0)` |
- `SinglePhaseForwardOperator(normalized="auto")` is the default: False for a material with atoms (ring
  intensities from structure factors: `Material.from_cif`, `from_sites`), True for one without
  (`from_lattice_parameters`, which could not run with the old default False). Scripts that ran before give the same
  results.
- The cfg may leave out `wavelength` / `energy`: the operator then takes the material's (`Material.wavelength_A`, set
  by the factories' `wavelength_A` / `energy_keV`). A warning when both are given and differ.
- `diffractom.evaluation.total_variation(x, support=None)`: TV(x) as the `TV` regularizer defines it (for the weight
  recipe `TV(c * D / total_variation(x0))`).
- Moved out of the top level (the old names still work, with a DeprecationWarning): `estimate_L_power`
  (`diffractom.operators.power`), `estimate_L_sum` (`diffractom.optimization.fista_sum`),
  `estimate_L_power_streamed` (`diffractom.optimization.streaming`), `build_so3_interpolation_kernel`,
  `interpolate_so3`, `build_s2_interpolation_kernel`, `interpolate_s2`, `project_rotations_to_s2`
  (`diffractom.utils.reinterpolation`).

### Data shape, orientation grids, experimental parts (round 2)
- Data are shaped `(N_Omega, My, N_eta, N_rings)` (`op.data_shape`; `op.direct` returns that shape;
  `op.N_rings`). The flat `(N_Omega, My, N_eta * N_rings)` of earlier versions is still accepted, with a
  `DeprecationWarning` (the same array; an output buffer of that shape is written in place). Weights, gain and
  background may also be given per ring `(N_rings,)`; `em_scales(channels=)` one channel per ring. Results unchanged.
- `OrientationSet.uniform(resolution, symmetry, sigma)`: a cubochoric grid of the fundamental zone (orix);
  every orientation within about `resolution` of a grid point (radians since round 3).
- The local basis (`LocalSinglePhaseForwardOperator`, `LocalSupport`) moved to `diffractom.experimental`; the
  top-level names still work, with a `DeprecationWarning`.
- Every cfg key can be given as a keyword argument of the operator, by the same name (tested).
- `use_flat_data()` (`diffractom.utils.arrays`): a transition aid for scripts written for the flat data shape.
  The old cfg keys, the flat data shape and `use_flat_data` will be removed in a future version.

### Every solver with every loss and regularizer
- `FISTA`, `PDHG`, `SPDHG` and `OSEM` each take the Poisson loss and the Huber loss, with `L1`, `TV` or both. On one
  small problem all four reach the same objective for every combination (FISTA, PDHG, SPDHG and MLEM within
  2e-4 of each other, OSEM with 4 subsets within 4e-3; `tests/test_solver_matrix.py`). New in the engines: FISTA with Poisson + TV (TV proximal step in the
  diagonal metric of the backtracking step, `optimization.tv_metric`); PDHG with least squares / Huber and TV (TV as a
  second dual block); SPDHG with least squares / Huber (closed-form dual steps, automatic rho); OSEM with least
  squares / Huber (ISRA, IRLS weights for Huber) and TV (EM-TV). `TreeTV` stays SPDHG's (local basis, experimental).
- `Huber(b)` without `delta` is least squares; `LeastSquares(b, weights)` is the same loss (a subclass).
- Changed results:
  - `FISTA` with `TV(weight)`: the TV weight is now `weight` (an exact proximal step). Before, the TV step of
    `prox_kind="nonneg_tv"` had an effective weight of `weight x L`. The deprecated `FISTAHuber(prox_kind=
    "nonneg_tv", lam=)` keeps the old step.
  - `OSEM` with `L1` and `subsets=M > 1`: the weight enters each subset update as `weight / M`, so the fixed point
    minimizes the same objective as the other solvers. Before, OSEM's fixed point had `M x weight`. MLEM
    (`subsets=None`) and the deprecated `OSEMPoisson` are unchanged.

### Experimental (`diffractom.experimental`; the interface may change)
- `mean_shift_orientations`: the orientation of each voxel as the maximum of its ODF next to its strongest kernel
  (mean shift), between the basis orientations.
- `FISTAGram`: weighted least squares with FISTA in Gram form (G = P W P^T per rotation), for bases of up to a few
  thousand orientations.
- `lcurve_scan`, `lcurve_corner`: a regularization weight from the corner of the L-curve.
- Raw detector counts as data (`diffractom.detector`, `ListModeSPDHG`, `ListModeMLEM`, `DetectorRefinement`).
- `SinglePhaseForwardOperator.set_ring_factors(factors)`: per-orientation ring factors in the sparse and generated
  PF modes. Faster operator setup (kernels built once per process; local operators skip the projector timing).
- `prototypes/fiber_search`: a fiber orientation search prototype (not in the package).

### Solvers: losses, regularizers and algorithms
- A reconstruction is now a loss, optional regularizers and a solver: `LeastSquares(b, weights)`, `Huber(b, delta,
  weights)`, `Poisson(b, gain, weights, background)` (with `rows=`: the fitted rotation angles; `loss(prediction,
  rows=..., per_point=...)` scores a prediction); `L1(weight)`, `TV(weight)`, `TreeTV(tree, weight)`; `FISTA`, `PDHG`,
  `SPDHG`, `OSEM(operator, loss, regularizer, ...)`, `.run(n, x0=None)`, `.describe()`. The step parameters are
  automatic (`FISTA` with least squares or Huber: `L="auto"`, 1.1 x a power-iteration estimate; `rho="auto"` as
  before).
- Deprecated (they still work, with a `DeprecationWarning`): `FISTAHuber`, `FISTAPoisson`, `PDHGPoisson`,
  `SPDHGPoisson`, `OSEMPoisson`. The new solvers run them as engines: the same iterates bitwise as the old calls.
- `odf_basis.refine_orientations` (the refinement step of `reconstruct_odf`, public); `reconstruct_odf(fit=)` takes
  another fit of a level.
- `PDHG` with `LeastSquares` (closed-form dual step, no Lipschitz constant; `rho="auto"` calibrated on the Al1050
  bulk ODF: a lower objective than `FISTA` after the same number of iterations).
- `FISTA` with `TV` takes a NumPy `x0` (or none) and returns NumPy, like the other combinations.
- `differentiable.OrientationRefiner(op, loss)` takes the `Poisson` loss of the fit (the separate `b`, `weights`,
  `gain`, `background`, `fit_rows` still work); `sigma_min_deg="auto"` (new default, was 0.05): a quarter of the
  smaller bin width, with the operator's quadrature rule raised to it when needed
  (`differentiable.set_quadrature`).
- An automatic sparse-PF memory budget (`sparse_max_gb=None`) is measured again at every rebuild of the PF matrix
  (`differentiable.set_pf_parameters`, the refiner's steps): kernels that widen no longer run the GPU out of memory;
  fewer batches are stored instead. A rebuild of an operator set up sparse stays sparse (it could switch to the
  dense path, which such an operator cannot run).
- `OrientationRefiner.run(x)` needs no more arguments: the coefficient refit defaults to 5 `SPDHG` epochs of the
  refiner's `Poisson` loss, and the number of steps to "until the deviance on the fitted angles falls by less than
  0.5 % in two steps in a row, at most 20" (`tol`, `patience`, `max_steps`). `run(x, solve, n_steps)` works as
  before; `callback(step, x)` is called after every step.

### Configuration (cfg) keys
- The cfg describes the scan in diffractom's fixed frame (beam along +x, rotation axis +z) and can still be written
  before the data are loaded. New keys: `translations` (the translation positions, any length unit, equally spaced)
  with `rotation_axis_position` (default: their middle) and `voxel_size` (default: one translation step) in the same
  unit; `rotation_angles` (degrees, the center of every rotation bin, any spacing) with `rotation_motion`
  (`"continuous"`: the sample turns during each exposure and the pole figures are integrated over the bin;
  `"step"`: it stands still, no integration over the rotation) and, for continuous scans with unequal bins,
  `rotation_bin_width`; `eta_angles` (degrees, the azimuthal bin centers, e.g. pyFAI's `integrate2d(...).azimuthal`);
  `eta_0_direction` (where azimuth 0 points; see "One eta key" above); `wavelength` (Angstrom) or
  `energy` (keV).
- Replaced, with a `DeprecationWarning` (same results, bitwise): `My`, `cor_offset` (translation steps),
  `N_Omega`, `angle_range`, `N_eta`, `eta_angle_range`, `detector_direction_origin`,
  `detector_direction_positive_90`. `k_direction_0` and `p_direction_0` are gone (values other than +z and +x
  raise: the projector never used them). `diffractom.upgrade_cfg(cfg)` converts an old cfg (e.g. one stored in a
  reconstruction file). A cfg with the new keys rejects unknown keys.
- `diffractom.geometry_from_pyfai(poni, rotation_axis)`: `eta_0_direction` and `wavelength` for
  data integrated with pyFAI (eta = chi), given the direction about which the rotation angles turn the sample
  ("up" or "down"). DanMAX (Al1050 and the rock scans, rotation angles as the fits found them): `"down"`.
- `diffractom.rotation_angles_from_frames(omega, label, frames_per_bin)`: the bin centers of a continuous scan from
  the frames' recorded angles, stating which point of each exposure was recorded ("start", "center", "end").
- Operator attributes: `rotation_motion`, `rotation_widths` (radians), `beam_direction`, `rotation_axis` (moved by
  the axis-tilt refinement instead of `cfg["k_direction_0"]`), `eta_0_direction`, `eta_90_direction`,
  `wavelength`; `angle_range` is None for unequal bins; `op.cfg` is the cfg as given.

### Operator memory defaults
- `max_gb` (`SinglePhaseForwardOperator`, `LocalSinglePhaseForwardOperator`) is optional: 2 GB by default (the value
  of the examples and benchmarks), a quarter of the device memory on devices with less than 8 GB.
- `reserve_coefficient_arrays="auto"` (new default, was 3): 3 when three coefficient-sized arrays take at most a
  quarter of the free device memory, else 0 (coefficients that large are streamed from host memory). Larger
  problems built without this argument get a larger automatic sparse-PF budget, so more of the matrix is stored;
  pass `reserve_coefficient_arrays=3` for the old budget (FISTA on GPU arrays with a large basis).

### OpenCL context
- Operators built without `ctx`/`queue` share one context and queue per process (`utils.context.default_context`).
  Before, each made a context of its own, which failed ("Context failed") on GPUs in exclusive-process compute mode
  (common on clusters) as soon as a script built a second operator, e.g. after `reconstruct_odf`.

### Documentation
- Documentation site on GitHub Pages (https://msaca-okse.github.io/diffractom/), built from `docs/` at every push to
  `main`; the API reference is generated from `diffractom.__all__` and the tutorials from the notebooks in
  `examples/`. `docs/DOCUMENTATION.md` now points there.
- New tutorials on the simulated data: `examples/poisson_gain`, `examples/local_basis`,
  `examples/orientation_refinement`.
- README: how it works in four steps with animations of the Al1050 pipeline.

### Examples
- One folder per example: the simulated example moved to `examples/simulated/`.
- New `examples/al1050_odf_basis/`: measured DanMAX Al1050 data, orientation basis from the bulk ODF (coarse to
  fine, no indexing), Poisson texture tomography with SPDHG; with the integration script, detector calibration and
  mask, and the material parameters.
- The Al1050 example then refines the orientations and widths of that basis (`OrientationRefiner`), scored on
  held-out rotation angles against a control.

### Removed
- `MultiPhaseForwardOperator`: use one operator per phase and `SumOperator` (below). The 2θ-bin model it implemented
  is a `rings` model with one window per 2θ bin.
- `BulkTextureForwardOperator` (use `odf_basis.bulk_operator`), `NeutronMaterial` (use `Material.from_neutron_sites`),
  `FISTAL2` (use `FISTAHuber(..., huber_delta=np.inf)`: the same iterates), `Grid` and `MatrixGrid` (use
  `OrientationSet`), the `lattice.py` presets.
- The gratopy projector (`projector="gratopy"`) and the gratopy dependency. The native projector with
  `radon_kernel="hat"` is gratopy's discretization (agreement to float32 rounding). `MatrixTomographicOperator`'s
  default angle weights are gratopy's rule, now computed by `gap_angle_weights`.
- `Material`: the 0..100 `intensity` column, `intensities()`, `filter_by_intensity`, `reflection()`, `summary()`,
  `global_intensity_norm`, the aliases `symmetry_group=` and `energy_kev=`.

### Added
- `OrientationSet`: orientations as arrays (`matrices` (K, 3, 3), `sigmas` (K,)); `random_fundamental_zone(n,
  symmetry, sigma, seed=)`, `from_matrices`, `from_rotations`, `prune(theta_deg, target=, symmetry=)` (returns a new
  set; misorientation under the set's symmetry by default, `symmetry=None` for plain rotation distances as
  `Grid.prune_close_orientations` did), `subset`, `with_sigma`, `rotations`, `plot_stereographic`.
- `SumOperator(operators)`: several phases predicting the same data, flat joint coefficients (`split`, `join`), for
  the Poisson solvers and `FISTAHuber` (omega subsets, TV on local-basis phases).
- `diffractom.__version__`; `crystallography.cell`, `.symmetry`, `.scattering` (the pieces of `Material`);
  `point_groups.for_crystal_system`, `point_groups.matrices`.
- Operators raise `TypeError` for unknown keyword arguments (they used to be kept, unused, in `cfg`).

### Renamed
- `Material`: `direct_lattice`, `reciprocal_lattice`, `basis_frac`, `elements`, `occupancies`, `uiso`, `sym_ops`,
  `hkl_operations`, `laue_rotations`, `neutron_sites` (were private), `set_symmetry_operations`,
  `neutron_sf_squared` (was `compute_neutron_sf_sq`); `from_lattice_parameters(space_group_symbol=)` (was `symbol=`).
- `FISTAHuber.run(x0, b, niter, *, weights=, ...)` (was `x0_gpu`, `out_gpu`). Solver options are keyword-only in
  every constructor and `run()`. `em_scales(niter=)` (was `iters`), `FISTASum(lam=)` (was `l1`).
- `BraggEdgeTomographicOperator(material, grid, beam_angles_deg, wavelengths_A, sigma=)` (was `beam_angles`, `lam`,
  `sigma_grid`); `bragg_edge_matrix(..., wavelengths_A, sigma)`.
- Reinterpolation: `build_so3_interpolation_kernel`, `interpolate_so3`, `build_s2_interpolation_kernel`,
  `interpolate_s2`, `SO3InterpolationKernel`, `S2InterpolationKernel` (modules `so3.py`, `s2.py`).
- Public helpers: `spdhg_poisson.patch_neighbours`, `fista_sum.data_term`, `differentiable.reference.perp_basis`,
  `form_factors.FORM_FACTOR_DATA`; `operators.power.estimate_L_power` (one function for every operator).
- `single_phase_forward_operator.py` is split into `operators/single_phase/` (geometry, pf_matrix, subsets, apply);
  `create_pfo_matrix.py` is `pf_eval.py`.

### Changed results
- `em_scales`: the per-segment sums run over blocks of lines (float within a block, double across); scales agree
  with 0.3 to about 1e-6 (relative); 13x faster (V100, 3 components, 180 x 121 x 864 data, 20 iterations: 0.55 s -> 0.04 s).
- SO(3) / S² interpolation: the CSR rows are sorted (the GPU build filled them in a random order, so repeated builds
  differed in rounding); building takes about 0.35 s longer for 2e4 x 2e4 (V100: 0.28 -> 0.63 s). Above 1e5 grid
  orientations (`method="auto"`) the neighbors come from a KD-tree on the host (float64 weights).
- `Material.filter_extinct` / `filter_by_two_theta` also update `h_vecs` and `point_group_matrices` (before, a
  `from_lattice_parameters(space_group_number=...)` material kept the vectors of the removed reflections).

### Faster (results unchanged)
- Sparse PF modes: the native projector skips the padding channels of the last, partial orientation batch.
- `FISTAHuber`: the objective and ||x|| (with TV three passes over the coefficients) only every
  `diagnostics_interval` iterations. `FISTAPoisson`: extrapolation and copy in one pass.
- Dense PF evaluation with an explicit work-group size.
