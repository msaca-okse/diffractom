# diffractom documentation

diffractom reconstructs spatially resolved orientation distribution functions
(ODFs) from diffraction data. The ODF of each pixel is a non-negative
combination of K Gaussian kernels on an orientation grid, and the forward
operator combines a pole-figure transform with a parallel-beam Radon
transform. Everything that scales with the problem size runs in OpenCL.

For installation and a first example, see the [README](../README.md) and
`examples/simulated/example_diffractom_pipeline.ipynb`; an example on measured data is in
`examples/al1050_odf_basis/`.

## Package layout

```
diffractom/
├── crystallography/      Material, reflections, ring intensities, lattices, point groups, space groups
├── operators/            Forward and adjoint operators (GPU), local support, quadrature
├── optimization/         Poisson solvers (FISTA, PDHG, SPDHG, OSEM), FISTA least squares / Huber, prox, TV, EM scales
├── differentiable/       Gradients with respect to orientations, widths, geometry, lattice and absorption
├── utils/                Orientation grids, support masks, gains, coverage, reinterpolation, GPU memory logger
├── evaluation.py         Held-out splits and Poisson deviance
├── odf_basis.py          Bulk ODF to orientation basis
└── orientation_search.py Residual orientation search
```

The top-level package exports (`diffractom.__all__`) `Material`, `IntensityModel`, `OrientationSet`,
`fov_support_mask`, `pyfai_gain`, `gain_from_pairs`, `SinglePhaseForwardOperator`, `QuadratureRule`, `MatrixTomographicOperator`, `BraggEdgeTomographicOperator`, `bragg_edge_matrix`,
the losses `LeastSquares`, `Huber`, `Poisson`, the regularizers `L1`, `TV`, `TreeTV`, the solvers `FISTA`, `PDHG`,
`SPDHG`, `OSEM`, `FISTASum` (and the deprecated solver classes `SPDHGPoisson`, `PDHGPoisson`, `FISTAPoisson`,
`OSEMPoisson`, `FISTAHuber`),
`em_scales` and `OrientationTree`. The step-size estimators (`operators.power.estimate_L_power`,
`optimization.fista_sum.estimate_L_sum`, `optimization.streaming.estimate_L_power_streamed`; the solvers estimate L
themselves) and the reinterpolation functions (`utils.reinterpolation`) are imported from their modules (from the top
level they still work, with a DeprecationWarning). All angles are in radians, except the lattice angles alpha, beta,
gamma of a unit cell (degrees, as in CIF files).
Experimental (the interface may change): `diffractom.experimental` exports the local basis,
`LocalSinglePhaseForwardOperator` and `LocalSupport` (their old top-level names still work, with a DeprecationWarning).

## Array conventions

| Array | Shape | Memory order |
|-------|-------|--------------|
| Coefficients `x` | `(K, Ny, Nx)`: `x[k]` is the image of orientation k (rows y, columns x) | C |
| Data `b` (single-phase operator) | `(N_Omega, My, N_eta, N_rings)` (the flat form `(N_Omega, My, N_eta * N_rings)` still works, with a DeprecationWarning) | C |
| Weights, gain, background (losses) | per ring `(N_rings,)`, per segment `(N_eta, N_rings)`, per (translation, segment) or data-shaped | C |
| Support mask | `(Ny, Nx)`, boolean | C |

All arrays are float32 and C-contiguous; `op.coeff_shape` and `op.data_shape`
give the shapes. K is the number of active leaf nodes of the orientation grid.
The solvers and `direct` / `adjoint` take NumPy arrays (converted to
C-contiguous float32 if needed; the coefficients are then streamed through the
GPU, see below) or `pyopencl.array.Array` objects on the operator's queue
(`op.queue`), which must already be C-contiguous float32 of the right shape;
otherwise a `ValueError` or `TypeError` says what is wrong.

## Configuration (`cfg`)

The operators take the scan geometry as a plain dictionary, set in the script or
notebook (see `examples/simulated/example_diffractom_pipeline.ipynb`). Any key can be
overridden as a keyword argument of the operator, e.g.
`SinglePhaseForwardOperator(cfg, mat, grid, Nx=64)`. Keys with a default may be left
out; an unknown key raises. The frame is fixed: the beam runs along +x and the sample
turns about +z (a positive rotation angle turns it counterclockwise seen from +z); the
translation index runs along the image's y. Directions are in the sample frame at
rotation angle 0.

| Key | Type | Description |
|-----|------|-------------|
| `Nx`, `Ny` | int | Reconstruction grid size in voxels. |
| `translations` | (My,) array | Positions of the translation scan, equally spaced, in any length unit (`My` = their number). |
| `rotation_axis_position` | float | Where the beam crosses the rotation axis, in the unit of `translations` (default: the middle of the translations). |
| `voxel_size` | float | Voxel edge in the unit of `translations` (default: one translation step). |
| `rotation_angles` | (N_Omega,) array | Rotation angle of every data bin (its center), radians, any spacing. |
| `rotation_motion` | str | `"continuous"` (the sample turns during the exposure of a bin) or `"step"` (it stands still). |
| `rotation_bin_width` | float or (N_Omega,) | Continuous scans: the rotation each bin covers, radians (default: the spacing of equally spaced `rotation_angles`). |
| `eta_angles` | (N_eta,) array | Azimuth of every azimuthal bin (its center), radians, equally spaced. |
| `eta_0_direction` | [3] | Direction of azimuth 0 (perpendicular to the beam). |
| `eta_90_direction` | [3] | Direction of azimuth π/2. |
| `wavelength` or `energy` | float | Wavelength in Å or energy in keV (at most one; wavelength = 12.398 / energy). It sets the ring 2θ of the detector geometry. Default: the material's wavelength (`Material.from_cif(..., wavelength_A=...)`); a warning if both are given and differ. |
| `N_Omega_subdivisions`, `N_eta_subdivisions` | int | Integration nodes per bin with `quadrature="midpoint"` (default 1). |

Helpers: `geometry_from_pyfai(poni, rotation_axis)` gives `eta_0_direction`,
`eta_90_direction` and `wavelength` for data integrated with pyFAI (eta = pyFAI's chi);
`rotation_angles_from_frames(omega, label, frames_per_bin)` gives the bin centers of a
continuous scan from the frames' recorded angles. The keys of diffractom <= 0.3 (`My`,
`N_Omega`, `angle_range`, `cor_offset`, `N_eta`, `eta_angle_range`,
`detector_direction_origin`, `detector_direction_positive_90`, `k_direction_0`,
`p_direction_0`, `j_direction_0`; angles in degrees) still work with a DeprecationWarning and give the same
results; `diffractom.upgrade_cfg(cfg)` converts such a cfg (angles to radians). A cfg with angles above 4π in
magnitude raises a ValueError: they look like degrees (diffractom <= 0.3 took degrees).

## `crystallography`

| Module | Contents |
|--------|----------|
| `material.py` | `Material`: a phase (cell, symmetry, atoms or neutron sites) and its reflection families. |
| `cif_parser.py` | `parse_cif(path)`, a pure-Python CIF parser used by `Material.from_cif`. |
| `form_factors.py` | X-ray atomic form factors (Cromer-Mann): `form_factor`, `form_factor_array`. |
| `space_group_centering.py` | Space-group number/symbol table (`resolve_space_group`) and the integral (centering) reflection conditions. |
| `cell.py` | `lattice_matrix(a, b, c, alpha, beta, gamma)` (columns = lattice vectors, ImageD11's frame), `reciprocal_lattice(A)` = 2π (A⁻¹)ᵀ, crystal systems from space groups or the metric. |
| `symmetry.py` | Space-group operations on Miller indices (`hkl_operations`, `equivalent_hkls`) and as Cartesian Laue rotations (`laue_rotations_cartesian`). |
| `scattering.py` | `xray_structure_factor` (form factors, Debye-Waller, anomalous dispersion) and `neutron_sf_squared`. |
| `intensity.py` | `IntensityModel`, `reflection_intensities`, `ring_intensities`, `ring_scale_factors`, `group_reflections_into_rings`. |
| `point_groups.py` | Proper point groups as tuples of `scipy.spatial.transform.Rotation`: `trivial`, `cyclic_2`, `cyclic_3`, `cyclic_4`, `cyclic_6`, `orthorhombic`, `trigonal`, `tetragonal`, `hexagonal`, `tetrahedral`, `cubic` (= `octahedral`); `for_crystal_system(name)` and `matrices(name)`. |

### `Material`

Factory methods (all keyword arguments after the first):

```python
# From a CIF file: structure factors and intensities are computed
mat = Material.from_cif("Al.cif", wavelength_A=0.35,
                        min_two_theta=np.deg2rad(2), max_two_theta=np.deg2rad(15))

# From lattice parameters: no atomic basis (no structure factors)
mat = Material.from_lattice_parameters(a=4.05, space_group_number=225, wavelength_A=0.35,
                                       hkl_list=[(1, 1, 1), (2, 0, 0), (2, 2, 0)])

# From a lattice matrix and a crystal system
mat = Material.from_lattice_parameters(lattice_matrix=A, lattice_matrix_kind="direct",
                                       crystal_system="cubic", wavelength_A=0.35, hkl_list=hkls)

# From neutron scattering sites (for Bragg-edge imaging)
mat = Material.from_neutron_sites(sites, a=3.596, space_group_number=225)
```

- **Radiation:** give either `wavelength_A` (Å) or `energy_keV` (keV).
- **Reflections:** select them with `hkl_list`, a 2θ range
  (`min_two_theta` and `max_two_theta`, in radians) or a q range (`q_min`, `q_max`,
  in Å⁻¹, q = 2π/d).
- **Space group:** `space_group_number` or `space_group_symbol` sets it. Reflections
  forbidden by the lattice centering are then removed (`filter_extinct`).
  Glide and screw extinctions are not applied, and R-centred groups assume
  hexagonal axes.

Reflections are stored in the structured array `mat.reflections`, one row per
family, with fields `hkl`, `multiplicity`, `d_spacing`, `two_theta` (radians)
and `sf_squared` (|F|² of one reflection, NaN without atoms). Accessors:
`hkls()`, `multiplicities()`, `two_theta()`, `d_spacings()`; `filter_extinct`
and `filter_by_two_theta` remove reflections in place. Ring intensities
(m |F|² with the Lorentz factor) are in `crystallography.intensity`.

The cell is in `mat.direct_lattice` (columns = lattice vectors, ImageD11's
crystal frame) and `mat.reciprocal_lattice` (with 2π); the atoms in
`basis_frac`, `elements`, `occupancies`, `uiso`; the space-group operations in
`sym_ops` and their Laue rotations in `laue_rotations`. `structure_factors(hkl)`
gives X-ray F, `neutron_sf_squared(hkl)` neutron |F|² and
`neutron_bragg_table(lam_min, lam_max)` the input of the Bragg-edge operator.

`compute_reflections` also sets the arrays the operators read: `h_vecs`
(B h), `h_vecs_normed` and `point_group_matrices` (the Laue rotations of the
space group if known, otherwise the point group of the crystal system:
triclinic → `trivial`, monoclinic → `cyclic_2`, orthorhombic, trigonal,
tetragonal, hexagonal and cubic → the group of the same name). Note that
`cyclic_2` rotates about z, while the conventional monoclinic unique axis is b.

## `operators`

All operators share the same interface:

- `direct(x)` returns a new data array: a NumPy array for a NumPy `x` (the
  coefficients are streamed to the GPU batch by batch), a pyopencl array for a
  pyopencl `x`;
- `direct_cl(x, b)` writes the result of the forward operator into `b`;
- `adjoint(b)` returns a new coefficient array, NumPy for a NumPy `b` (streamed
  back batch by batch), pyopencl for a pyopencl `b`;
- `adjoint_cl(b, x)` writes the result of the adjoint into `x`;
- `adjoint_batches_cl(b, out_batch, update)` computes the adjoint one orientation
  batch at a time into a batch-sized buffer and calls `update(k0, Kb)` after each
  batch (used by the fused FISTA update);
- `free_memory()` releases the operator's GPU buffers.

Each operator creates its own OpenCL context unless `ctx` and `queue` are
passed; select the device with the `PYOPENCL_CTX` environment variable.

| Module | Contents |
|--------|----------|
| `single_phase_forward_operator.py`, `single_phase/` | `SinglePhaseForwardOperator`: the class and its parts (geometry, PF matrix, omega subsets, products). |
| `local_forward_operator.py`, `local_support.py` | `LocalSinglePhaseForwardOperator` and `LocalSupport` (the local basis; exported from `diffractom.experimental`). |
| `sum_operator.py` | `SumOperator`: several phases predicting the same data. |
| `power.py` | `estimate_L_power`. |
| `matrix_tomographic_operator.py` | `MatrixTomographicOperator`. |
| `bragg_edge_tomographic_operator.py` | `BraggEdgeTomographicOperator`, `build_bragg_matrix_cpu`, `build_bragg_matrix_gpu`, `build_bragg_matrix_quadrature`. |
| `parallel_radon.py` | `ParallelRadon`, the parallel-beam Radon transform vectorised over orientations. |
| `pf_eval.py`, `pf_kernels.py`, `pf_generate.py`, `*.cl` | OpenCL programs for pole-figure matrix evaluation, batched GEMM and sparse products. |

### `SinglePhaseForwardOperator(cfg, material, grid, max_gb, ...)`

Computes `b = PF @ Radon(x)` for one material. Reflections with the same 2θ
form one ring, i.e. one data channel, so the data have one channel per ring
and azimuthal bin. Arguments:

- `max_gb`: GPU memory budget in GB for the batches of orientations that are
  processed together.
- `normalized`: if True, the pole-figure matrix is not scaled by the
  reflection intensities (every ring has the same weight; the data are normalized per ring). Default `"auto"`:
  False for a material with atoms (structure-factor ring intensities), True for one without
  (`Material.from_lattice_parameters`).
- `pf_mode`: `"auto"` (default), `"sparse"`, `"generated"` or `"dense"`.
  - The sparse mode evaluates the pole-figure matrix once and stores it in CSR
    format.
  - The dense mode applies it with batched GEMMs, re-evaluating it batch by
    batch when all orientations do not fit in one batch.
  - The generated mode is the same sparse matrix, not stored but generated
    batch by batch in every call (little memory).
  - `"auto"` chooses sparse unless the fill fraction exceeds `sparse_max_fill`
    (default 0.3), or exceeds `sparse_max_fill_partial` (default 0.1) when the
    matrix does not fit in `sparse_max_gb`; a matrix that does not fit is
    stored in part and generated in part.
- `projector`: `"auto"` (default: `"fft"` above 400 x 400 pixels when pyvkfft is
  installed, else `"native"`), `"native"` (`ParallelRadon`), `"fft"` (Fourier
  slice, `FourierRadon`). With `radon_kernel="hat"` the native projector agrees
  with gratopy (the projector before 0.2.0) to float32 rounding; the default is
  `"trapezoid"` (the pixel footprint).
- Defaults that changed results, and the arguments that reproduce earlier ones:
  `quadrature="auto"` (Gauss, since 0.3.0; `"midpoint"` before),
  `radon_kernel="trapezoid"` (`"hat"` before), `pf_cutoff_sigma=4` (`None` =
  the old 3.46-sigma threshold).
- `verbose`: prints a summary of the GPU buffers.

`support_mask()` returns the `(Ny, Nx)` field-of-view mask used by the solvers.

Array indices are 64-bit, so the coefficient and data arrays may exceed 2³¹
elements. A single orientation batch must stay below 2³¹ elements, and the
operator raises an error that asks for a lower `max_gb` otherwise.

### `MatrixTomographicOperator(B, angles, N_Omega, My, Nx, Ny, K, N_seg, ...)`

Computes `b = B @ P(x)`, where P is the parallel-beam projection (diffractom's
`ParallelRadon`, `radon_kernel` `"trapezoid"` or `"hat"`) and `B` is a
user-supplied matrix of shape `(N_Omega, K, N_seg)`. `angles` are in radians;
the default angle weights are half the gap to the neighboring angles (gratopy's
rule, `gap_angle_weights`).

### `BraggEdgeTomographicOperator(material, grid, beam_angles, wavelengths_A, ...)`

A `MatrixTomographicOperator` for time-of-flight neutron Bragg-edge imaging.
It builds `B` (`bragg_edge_matrix`) from a material with neutron sites, an
`OrientationSet`, the beam angles (radians) and the wavelength grid (Å). The
instrument pulse shape is set by `pulse_tail_fn`, e.g.
`diffractom.utils.instrument.raden_pulse_tail`, the peak shape by `profile`
(`"legacy"` or `"emg"`).

### `SumOperator(operators)`

The multi-phase model: `A x = sum_i A_i x_i` for operators with the same data
shape (one `SinglePhaseForwardOperator` or `LocalSinglePhaseForwardOperator`
per phase, with `rings` for windows the phases share). The coefficients are
flat, the phases one after the other (`split` and `join` convert); the solvers
run on it with all arrays on the GPU, including omega
subsets (SPDHG, OSEM) and, for local-basis phases, TV.

### `estimate_L_power(op, niter=20, seed=0, eps=1e-30, verbose=0)`

Estimates the Lipschitz constant ‖AᵀA‖ with a power iteration, for any
operator (`operators/power.py`). The solvers need an upper bound, so pass a
margin, e.g. `L=1.1 * estimate_L_power(op)`.

## `optimization`

| Module | Contents |
|--------|----------|
| `losses.py` | `LeastSquares`, `Huber`, `Poisson`: the data, weights, gain, background and fitted angles (`rows=`); `loss(prediction, rows=..., per_point=...)` scores a prediction. |
| `regularizers.py` | `L1`, `TV`, `TreeTV` (weights in the units of the loss). |
| `solvers.py` | `FISTA`, `PDHG`, `SPDHG`, `OSEM`(operator, loss, regularizer, ...): the algorithms, with automatic step parameters and `describe()` (README "Losses, regularizers and solvers"). They run the engines below. |
| `spdhg_poisson.py` | Engine of `SPDHG`: stochastic PDHG over omega subsets, Poisson deviance (recommended). |
| `pdhg_poisson.py` | Engine of `PDHG`: PDHG, Poisson deviance. |
| `fista_poisson.py` | Engine of `FISTA` with the Poisson loss: FISTA with backtracking. |
| `osem_poisson.py` | Engine of `OSEM`: ordered-subsets EM (dense, overlapping problems). |
| `em_scales.py` | `em_scales`: EM updates of per-segment or per-ring scale factors. |
| `fista_sum.py` | `FISTASum`, `estimate_L_sum`: data that are the sum of several operators' predictions, one coefficient set per operator (e.g. one `SinglePhaseForwardOperator` per phase). |
| `fista_huber.py` | Engine of `FISTA` with `LeastSquares` or `Huber`. |
| `prox.py` | Non-negativity and L1 proximal operators, support projection. |
| `prox_tv.py` | Non-negative total-variation prox (Chambolle), applied per orientation channel. |
| `launch.py` | Launch sizes for the 64-bit-indexed element-wise kernels. |

### `FISTA` with a least-squares or Huber loss

```python
solver = FISTA(op, Huber(b, 30, weights=w), L1(0.1))   # or LeastSquares(b, weights=w); regularizer None, L1 or TV
x = solver.run(100, x0=x, verbose=1, diagnostics_interval=10)
```

The arguments are:

- the loss: `LeastSquares(b, weights=w)` or `Huber(b, delta, weights=w)`, with
  `delta` the threshold between the quadratic and linear parts of the Huber
  loss, in the units of the data.
- the regularizer: none, `L1(weight)` or `TV(weight)` (non-negative coefficients
  always).
- `L`: `"auto"` (1.1 x a 6-step power-iteration estimate of ‖A‖² x max(w)) or
  the Lipschitz constant of the gradient (the step is 1/L); or give the step
  `tau` directly.
- `tv_niter`: the number of inner iterations of the TV prox.
- `support`: the support constraint.
  - `"fov"` (the default) restricts the reconstruction to the operator's
    field-of-view disk, i.e. it assumes that the sample stays in the beam
    during the scan.
  - `None` disables the constraint.
  - An `(Ny, Nx)` boolean array gives a custom support.
- `fused` (default `True`): fuse the gradient step, the prox and the momentum
  update into the adjoint, one orientation batch at a time. Each batch of the
  gradient is consumed as soon as it is computed, so the solver keeps two
  coefficient-sized arrays (`x` and `y`) instead of four (`x`, `y`, `x_old`
  and the gradient), with identical iterates. It applies to the element-wise
  proxes (`"nonneg"`, `"l1"`, `"nonneg_l1"`) with an operator that provides
  `adjoint_batches_cl` (`SinglePhaseForwardOperator`); otherwise the unfused
  update runs.

`run(niter, x0=x)` starts from the current values of `x` (default zeros) and
returns the solution. A NumPy `x` streams the coefficients from host memory (below)
and is updated in place if it is C-contiguous float32 (otherwise a converted
copy is updated and returned); a pyopencl `x` keeps everything on the GPU and
is updated in place. `b` may be a NumPy array (uploaded for the run) or a
pyopencl array.

- The loss's `weights` hold one weight per ring `(N_rings,)` or per segment, i.e. per
  (eta bin, ring): shaped `(N_eta, N_rings)`,
  a NumPy or a C-contiguous float32 pyopencl array. The same weights apply to every
  rotation and translation, so the array is small. Zero weights exclude
  segments, e.g. the eta bins along the rotation axis or gaps between
  detector modules. The residual is computed in place in the prediction
  buffer, so the solver holds two data-sized arrays: `b` and that buffer.
- `verbose` and `diagnostics_interval` control the progress output.
- After the run, `solver.iter_stats` holds one dict per iteration and
  `solver.final_stats` holds a summary.

#### Coefficients in host memory (streaming)

If `x` is a NumPy array (shape `(K, Ny, Nx)`, float32) instead
of a GPU array, `FISTA.run` keeps the coefficient arrays (`x` and `y`) in
host memory and streams them through the GPU one orientation batch at a time.
The GPU then holds the data, the prediction/residual and a few batch-sized
staging buffers, independent of K; host memory holds `x` (updated in place)
and one more array of its size. Transfers overlap the computation (one upload
and one download thread, pinned staging buffers, multi-threaded host copies).
It needs the fused update (an element-wise prox). With large grids the cost is
small: on a V100 with a 400 x 400 grid, 360 rotations, 360 eta bins and 14
rings, an iteration costs 0.84 ms per orientation GPU-resident and 0.83-0.86 ms
per orientation streamed, for K = 3000 up to K = 20000 (2 x 12.8 GB of
coefficients). On small grids the transfers are relatively more expensive
(+12 % on 99 x 99).

```python
op = SinglePhaseForwardOperator(cfg, mat, grid, max_gb=1.0, normalized=True,
                                reserve_coefficient_arrays=0)  # no coefficient arrays on the GPU
x = FISTA(op, Huber(b, 100, weights=w)).run(200)   # L="auto": estimate_L_power_streamed
```

`reserve_coefficient_arrays` (default 3) is the number of coefficient-sized
arrays the operator's default sparse-PF budget leaves room for on the GPU;
pass 0 when streaming, so that the sparse PF matrix gets the memory.
`estimate_L_power_streamed(op, niter, seed)` is `estimate_L_power` with its
two coefficient-sized vectors in host memory.

## `utils`

| Module | Contents |
|--------|----------|
| `orientations.py` | `OrientationSet`: the orientations and kernel widths of a basis. |
| `support.py` | `fov_support_mask(Nx, Ny, n_detectors, angles, ...)`. |
| `reinterpolation/` | Interpolation of coefficients between orientation grids (SO(3)) and of values on the sphere (S²). |
| `gpu_live_tracker.py` | `GPUMemoryLogger`, which polls GPU memory through nvidia-smi. |
| `instrument.py` | `raden_pulse_tail`, the pulse-tail model of the RADEN beamline (J-PARC). |

### `OrientationSet`

K rotation matrices (crystal to sample frame, `matrices`, (K, 3, 3)) and the
kernel width of every basis function (`sigmas`, radians). The operators take
one as `grid`.

```python
grid = OrientationSet.random_fundamental_zone(50000, "cubic", np.deg2rad(2.0), seed=0)
grid = grid.prune(np.deg2rad(3.0), target=15000)     # greedy: orientations at least 3 deg apart
grid = OrientationSet.from_matrices(R_mats, np.deg2rad(0.5))   # (N, 3, 3), orthonormalized
grid = OrientationSet(R_mats, sigmas)    # matrices as given, one sigma or one per orientation
```

`rotations` (a scipy Rotation), `subset(index)`, `with_sigma(sigma)` and
`plot_stereographic(direction, symmetry)` (needs matplotlib).

### Reinterpolation

`build_so3_interpolation_kernel(queue, grid_mats, eval_mats, symmetry_ops, sigma_interp)`
builds a sparse GPU kernel that evaluates coefficients given on `grid_mats` at
the orientations `eval_mats`. `interpolate_so3(out, coeffs, kernel, queue)`
applies it. `build_s2_interpolation_kernel` and `interpolate_s2` do the same for
values on the sphere, and `project_rotations_to_s2(rotations, direction)` maps
orientations to poles.

### `GPUMemoryLogger`

```python
logger = GPUMemoryLogger(interval=0.2, gpu_id=0)
logger.start()
# ... GPU work ...
logger.stop()
t, mem_mb = logger.as_arrays()
```

## Dependencies

- **numpy** and **scipy**: arrays, rotations and KD-trees.
- **pyopencl**: GPU computation.
- **pyclblast** (CLBlast): batched GEMM.
- **pyvkfft** (optional, `pip install ".[fft]"`): the Fourier-slice projector.
- **matplotlib** (optional): `OrientationSet.plot_stereographic`.
- **h5py**, **orix**, **notebook** (optional, `pip install ".[examples]"`): the example notebooks.

CIF files are read by the package's own parser (`cif_parser.py`); no crystallography
package is needed. `environment.yml` pins the versions that were tested.
