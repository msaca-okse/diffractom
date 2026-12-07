# diffractom

diffractom is a GPU-accelerated (OpenCL) Python library for texture tomography of scanning diffraction
data, in particular scanning three-dimensional X-ray diffraction (s3DXRD). In such a scan a pencil beam is
translated across a slice of a polycrystalline sample at every rotation step, and each detector frame is
azimuthally integrated over a set of powder rings. From these ring intensities, indexed by rotation angle ω,
translation y, azimuth η and ring, diffractom reconstructs the orientation distribution function (ODF) of
every pixel in the slice.

Because it works with ring intensities rather than individual diffraction spots, the method does not need
the spots of each voxel to be separable and indexable. It also applies to fine-grained, strongly textured or
deformed samples, where the spots merge into rings.

## How it works

- **Model.** The ODF of each pixel is a non-negative combination of K Gaussian kernels centred on an
  orientation grid. The grid can be uniform over the fundamental zone of the crystal symmetry, or tailored
  to the sample, for example from the orientations found by point-by-point indexing.
- **Forward operator.** A pole-figure transform gives, for every kernel orientation, the intensity it
  diffracts into each (ω, η, ring) bin, from the crystal structure and the scan geometry. A parallel-beam
  Radon transform then sums the pixels along the beam at every translation.
- **Inverse problem.** The default data term is the Poisson likelihood of the detected photons, minimised for
  non-negative coefficients by stochastic primal-dual iterations over subsets of the rotation angles (SPDHG).
  Least-squares and Huber data terms are available too; every solver takes every data term, with ℓ1 and
  total-variation regularization.
- **Crystal frame.** Orientation matrices U map the crystal Cartesian frame to the sample frame, with the
  crystal frame of ImageD11 (Busing & Levy: a* along x, b* in the xy-plane, c along z), so U from ImageD11
  indexing can be used directly. Before version 0.3 diffractom put a along x, which differs for hexagonal,
  trigonal, monoclinic and triclinic cells (by 30° about c for hexagonal ones); cubic, tetragonal and
  orthorhombic results are unchanged.
- **Scale.** The pole-figure matrix is stored sparse, or generated on the fly when it does not fit in GPU
  memory. Large grids use a Fourier-slice projector. The coefficients can stay in host memory and be
  streamed through the GPU, so the number of orientations and pixels is not limited by GPU memory.

Single-phase data on integrated rings use `SinglePhaseForwardOperator`. The package also contains operators
for multi-phase data on 2θ bins, for bulk texture without tomography, and for neutron Bragg-edge imaging.
See [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md).

## Requirements

- Python 3.11 or newer.
- A working OpenCL installation: GPU drivers (NVIDIA, AMD or Intel) and an
  OpenCL runtime. On HPC systems this usually means running on a GPU node and
  loading the relevant modules. The GPU should appear in the output of
  `python -c "import pyopencl as cl; print(cl.get_platforms())"`.
- Enough GPU memory for the problem. The forward operators take a `max_gb`
  argument that limits the size of the batches they keep on the GPU.

## Installation

Clone the repository:

```bash
git clone https://github.com/msaca-okse/diffractom.git
cd diffractom
```

Create and activate the conda environment. It installs numpy, scipy, pyopencl,
pyvkfft, CLBlast and pyclblast, at the versions diffractom was tested
with:

```bash
conda env create -f environment.yml
conda activate diffractom
```

Install the package in editable mode, with the packages the example notebooks
need (h5py, matplotlib, orix, notebook):

```bash
pip install -e ".[examples]"
```

Without the extras (`pip install -e .`) only the core dependencies are
installed; `.[fft]` adds pyvkfft for the Fourier-slice projector if it is not
in the environment already.

Conda and pip are mixed on purpose: CLBlast comes from conda-forge, while
pyopencl and pyclblast are installed with pip. If pyopencl finds no
platform, or CLBlast fails to load, check the system's OpenCL drivers first.
When several OpenCL devices are available, set `PYOPENCL_CTX` (for example
`PYOPENCL_CTX=0:1`) to choose one.

Tested with Python 3.11, numpy 2.3.5, scipy 1.17.1, pyopencl 2026.1.2,
pyclblast 1.4.0 with CLBlast 1.5.2 and pyvkfft 2025.1.1, on
Linux with NVIDIA GPUs (V100, A40, L40S, A100).

## Examples

Every example has its own folder in `examples/` (overview in
[examples/README.md](examples/README.md)):

- `examples/simulated/`: a small simulated s3DXRD data set of an aluminium
  sample (`example_data.h5`: 180 rotation steps, 103 translations, 180
  azimuthal bins and 5 rings, on a 99 × 99 grid), reconstructed with an
  orientation grid tailored to the sample (`apriori_grid.npy`) and with a
  uniform grid over the cubic fundamental zone, then shown as inverse pole
  figure maps. It runs from the repository root or from its folder, in about a
  minute on a 16 GB V100.
- `examples/al1050_odf_basis/`: measured data, an Al1050 slice from the DanMAX
  beamline (MAX IV). The orientation basis is found from the data alone: the
  bulk ODF is reconstructed coarse to fine from the data summed over the
  translations, and its support becomes the basis of a Poisson (SPDHG)
  texture tomography. Includes the detector calibration, mask, material
  parameters and the integration script.

## Basic usage

A reconstruction consists of five steps:

1. Describe the scan geometry in a dictionary.
2. Set up the material, from lattice parameters (`Material.from_lattice_parameters`)
   or from a CIF file (`Material.from_cif`).
3. Build an orientation grid.
4. Construct the forward operator.
5. Solve the inverse problem.

The following runs on the example data from the repository root:

```python
import h5py
import numpy as np
from diffractom import Material, OrientationSet, SinglePhaseForwardOperator, Poisson, SPDHG

with h5py.File("examples/simulated/example_data.h5", "r") as f:
    data = f["data_array"][...].squeeze()     # (N_Omega, My, N_eta, N_rings)
    lattice = f["lattice"][...]               # direct lattice vectors (Å)
    hkl_list = f["hkl_list"][...]             # one reflection family per ring
    wavelength = float(f["wavelength"][...])  # Å
N_Omega, My, N_eta, N_rings = data.shape

# The scan: beam along +x, rotation axis +z; directions in the sample frame at rotation angle 0
cfg = {
    "Nx": 99, "Ny": 99,                 # reconstruction grid (voxel size = translation step)
    "translations": np.arange(My),      # positions of the translation scan (any unit); rotation axis in the middle
    "rotation_angles": np.deg2rad((np.arange(N_Omega) + 0.5) * 180 / N_Omega),  # radians, every rotation bin's center
    "rotation_motion": "continuous",    # the sample turns during each exposure ("step": it stands still)
    "eta_angles": np.deg2rad((np.arange(N_eta) + 0.5) * 360 / N_eta),           # radians, every azimuthal bin's center
    "eta_0_direction": [0, -1, 0],      # azimuth 0
    "eta_90_direction": [0, 0, -1],     # azimuth 90 deg
    "wavelength": wavelength,           # Å (or "energy" in keV)
}

# Material: lattice, wavelength and the diffraction rings in the data
mat = Material.from_lattice_parameters(
    lattice_matrix=lattice, crystal_system="cubic",
    wavelength_A=wavelength, hkl_list=hkl_list,
)

# Orientations: Gaussian kernels of width sigma (radians) at random orientations
# in the fundamental zone, pruned to orientations at least 3 deg apart
grid = OrientationSet.random_fundamental_zone(50000, "cubic", np.deg2rad(2.0), seed=0)
grid = grid.prune(np.deg2rad(3.0), target=15000)

# Forward operator; reserve_coefficient_arrays=0: the coefficients stay in host memory
op = SinglePhaseForwardOperator(cfg=cfg, material=mat, grid=grid, max_gb=0.5, normalized=True,
                                reserve_coefficient_arrays=0)

# NumPy arrays in and out: data (N_Omega, My, N_eta, N_rings), coefficients (K, Ny, Nx),
# coefficients[k] being the image of orientation k
b = data   # (N_Omega, My, N_eta, N_rings)

# The loss: the Poisson likelihood of the data. For measured data pass the counting gain (data units
# per detected photon, see "Losses, regularizers and solvers"); these simulated data need none.
loss = Poisson(b)

# Stochastic primal-dual iterations over 8 subsets of the rotation angles, 30 epochs from x = 0; the
# coefficients stay in host memory and are streamed through the GPU
solver = SPDHG(op, loss, subsets=8)
x = solver.run(30, verbose=1, diagnostics_interval=10)
print(solver.describe())   # what ran, with which step parameters
prediction = op.direct(x)  # (N_Omega, My, N_eta, N_rings)
```

[docs/DOCUMENTATION.md](docs/DOCUMENTATION.md) lists every key of `cfg`. Any
key can also be passed as a keyword argument of the operator, which overrides
the dictionary.

The solvers constrain the reconstruction to the field of view by default
(`support="fov"`: the pixels whose centre projects onto the detector at every
angle, i.e. for a full rotation the disk about the rotation axis inside the translation range). This
assumes that the sample stays in the beam during the scan. `support=None`
disables the constraint, and an `(Ny, Nx)` boolean array gives a custom
support.

### Losses, regularizers and solvers

A reconstruction is a loss (the data, their noise model and weights), optional
regularizers and a solver:

```python
from diffractom import Poisson, LeastSquares, Huber, L1, TV, SPDHG, PDHG, FISTA, OSEM

loss = Poisson(b, gain=gain, weights=weights)    # or LeastSquares(b, weights=...), Huber(b, delta, weights=...)
solver = SPDHG(op, loss, TV(0.1), subsets=8)     # regularizers: L1(weight), TV(weight), TreeTV(tree, weight)
x = solver.run(30)                               # from x0=None (zeros) or x0=x
```

Every solver takes every loss (`Poisson`, `Huber`; `LeastSquares` is `Huber`
without `delta`) with `L1`, `TV` or both, and they reach the same minimum:

| solver | when |
|---|---|
| `SPDHG(op, loss, reg, subsets=M)` | the default: the fewest passes over the data |
| `PDHG(op, loss, reg)` | deterministic primal-dual |
| `FISTA(op, loss, reg)` | accelerated proximal gradient |
| `OSEM(op, loss, reg, subsets=M)` | multiplicative updates (EM; `subsets=None`: MLEM) |

The coefficients are always non-negative (and zero outside `support`, see above).
The step parameters are set automatically and `solver.describe()` reports them.
A loss also scores a prediction: `loss(op.direct(x), rows=held, per_point=True)`.
`TreeTV(tree, weight)` (experimental, with the local basis) runs with SPDHG.
The solver classes of diffractom 0.3 (`SPDHGPoisson`, `PDHGPoisson`, `FISTAPoisson`, `OSEMPoisson`, `FISTAHuber`)
still work and warn that they are deprecated.

Photon-counting data are Poisson distributed, so the Poisson loss (the deviance
in photons) is the default choice: every data point is weighted by its own
counting statistics, which matters most for the many low-count and empty bins of
a scan. Four solvers minimize it:

- `SPDHG(op, loss, subsets=M)` (recommended): stochastic primal-dual hybrid
  gradient over `M` interleaved subsets of the rotation angles (see below). An
  epoch over all subsets costs about one forward and one adjoint of the full
  operator; good fits took 20-50 epochs. Without regularisation the fit gets
  speckled with many more (as other maximum-likelihood reconstructions): on the
  example data voxels inside grains become nearly empty (67 after 30 epochs, 107
  after 100). The regularizer `TV(weight)` adds the total variation of every
  orientation's image as one more block of the stochastic iteration; a weight of
  1-3 % of the data term at an unregularized fit (`weight = c * D / TV`) left
  11-36 such voxels after 100 epochs and predicted held-out angles slightly better.
- `PDHG`: the deterministic Chambolle-Pock method (diagonally
  preconditioned, no line search).
- `FISTA` with the Poisson loss: FISTA in a diagonal (separable quadratic surrogate)
  metric with backtracking, because the likelihood has no global Lipschitz constant.
- `OSEM(op, loss, subsets=M)`: expectation maximization (ordered subsets of
  the angles; `subsets=None` is MLEM). The update is multiplicative, so there is
  no step size; it cannot move a coefficient that is zero (`start_floor` lifts
  the start) and does not converge exactly with many subsets. On dense problems
  where many orientations overlap in every column it can beat SPDHG: on a
  phyllite slice 10 OSEM epochs lowered the held-out deviance from 45.6 to 41.7,
  more than SPDHG with Gauss-Newton steps (42.06). Coefficients stay on the GPU.

`Poisson(b, gain=..., weights=..., background=...)`, `solver.run(n, x0=...)`. A NumPy `x0`
(or none) keeps the coefficient arrays in host memory and streams them through the GPU (build
the operator with `reserve_coefficient_arrays=0`); a pyopencl `x0` keeps
everything on the GPU. The `gain` is the counting gain of the data (variance /
mean, in data units per detected photon); `pyfai_gain` computes it from the
integration's pyFAI geometry and settings (`gain_from_pairs` estimates it from
data recorded twice):

```python
from diffractom import pyfai_gain

# gain per (eta bin, ring) of ring-window sums of pyFAI integrate2d bins, with the integration's settings
gain, _ = pyfai_gain(ai, mask, npt_rad, N_eta, ring_windows, unit="q_nm^-1", radial_range=radial_range,
                     polarization_factor=polarization_factor)
gain = gain * ring_scale  # if the data were rescaled per ring (averaging n repeats: divide by n)
x = SPDHG(op, Poisson(b, gain=gain, weights=weights), subsets=8).run(30)
```

The gain may be given per segment, per (translation, segment) or per data
point; data that are not counts (e.g. simulations) need none, since a constant
gain does not change the minimiser. A known `background` is added to the
prediction. At low counts it matters: the likelihood penalises a prediction of
nearly zero where photons were detected, so diffuse scattering under the rings
should be modelled (or removed in the reduction) rather than left to the
orientations. The primal-dual step balance `rho` (`"auto"` by default) is
discussed in the docstrings of `diffractom.optimization.spdhg_poisson`.

`LeastSquares(b, weights=...)` or `Huber(b, delta, weights=...)` minimize a
weighted least-squares or Huber misfit instead, with any solver. The `weights` are
one per ring, one per segment (eta bin, ring) or one per data point, zero
excluding it. See [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md) for the full API.

### Subsets of the rotation angles

`op.set_omega_subsets(M)` splits the angles into `M` interleaved subsets (or
takes a list of index arrays); `op.direct_cl(x, data, subset=m)` and
`op.adjoint_cl(data, x, subset=m)` then compute only the data rows of subset `m`
(native or FFT projector, sparse PF modes; PF batches that are generated in
every call generate only the subset's rows). With the native projector a subset
costs about its share of the angles; the FFT projector repeats its 2D FFTs for
every subset, so it suits few subsets.
`SPDHG(op, loss, subsets=M)` uses them for stochastic primal-dual
(Chambolle, Ehrhardt, Richtárik & Schönlieb): every iteration updates the dual
variables of one subset, so an epoch over all subsets costs about one full
iteration, and good fits took several times fewer epochs than PDHG's or
FISTA's iterations (`run(n_epochs, x0=...)`). Each iteration is one
pass over the orientation batches; with a NumPy `x0` the coefficient arrays
that do not fit on the GPU (x, z = A^T y, the step sizes; `resident="auto"`)
stay in host memory and are streamed through it. Angles left out of the loss
(`rows=`, the fitted angles) or out of explicit subsets (lists of angle indices)
are not fitted (e.g. to hold angles out for validation). The local-basis operator below has subsets too.

### Held-out evaluation, scale factors and orientation refinement

Model choices are compared on rotation angles the fit did not see.
`diffractom.evaluation.block_split(N_Omega)` holds out every fifth block of 5
angles; a loss with `rows=fitted` fits the rest only (SPDHG and OSEM take
interleaved subsets of them, `evaluation.interleaved_subsets`), and
`loss(A x, rows=~fitted, per_point=True)` (`evaluation.poisson_deviance`) is the
held-out deviance per data point (lower is better; a perfect model gives about
0.5 at high counts).

```python
from diffractom import Poisson, SPDHG, em_scales
from diffractom.experimental import LocalSupport
from diffractom.differentiable import OrientationRefiner
from diffractom.evaluation import block_split

fitted = block_split(N_Omega)
loss = Poisson(b, gain=gain, weights=weights, rows=fitted)
x = SPDHG(op, loss, subsets=8).run(30)
# Gauss-Newton steps on every orientation's rotation and kernel width, each followed by a refit
ref = OrientationRefiner(op, b, gain=gain, weights=weights, fit_rows=fitted, max_rot=np.deg2rad(0.2),
                         sigma_min=np.deg2rad(0.1))
x = ref.run(x, lambda x: SPDHG(op, loss, subsets=8).run(20, x0=x), n_steps=6)
held_out = loss(op.direct(x), rows=~fitted, per_point=True)
```

- `OrientationRefiner` takes damped Gauss-Newton steps per orientation (rotation and width, from the
  `PFGradient` blocks), limited to a trust region, with a line search at fixed coefficients. It needs
  `pf_mode` "sparse" or "generated". On Al1050 it predicted the held-out angles 2.3 % better than an
  equally long fit without it (docs/differentiable_model.md).
- `em_scales(queue, [A_1 x_1, A_2 x_2, ...], b, channels=window_of_segment, ties=...)` fits a scale per
  component and channel by EM, with the components fixed: phase intensity shares, window scales shared
  by all phases (`ties`), per-phase window scales, a background level. Fit them on the fitted angles
  (`rows=fitted`).
- `LocalSupport.from_coefficients(x_global, top=3, dilate=2)` turns a fit with a global basis (a uniform
  10-15 degree grid or a bulk-ODF basis) into a local basis: the largest orientations of every voxel,
  grown by 2 voxels.

### Ring intensities from structure factors

With `normalized=True` the operator predicts every ring up to a scale, so the
data are usually divided by their ring totals. A material built from a CIF file
(any space group; `Material.from_cif`, or `Material.from_sites` for a list of
atoms) also predicts the ring intensities: m |F|^2 with the Debye-Waller factor,
the Lorentz factor of a rotation scan and a factor for how the data were reduced
(`IntensityModel`; the theory is in `diffractom/crystallography/intensity.py`).
For one phase, put the rings on their physical scale and keep the ring-normalised
operator:

```python
from diffractom import IntensityModel
from diffractom.crystallography import ring_scale_factors

mat = Material.from_cif("aluminum.cif", wavelength_A=wavelength, hkl_list=hkl_list)
mat.set_displacement(B=0.85)   # only if the CIF has no displacement parameters
model = IntensityModel(data="q_bin_mean")   # pyFAI integrate2d means in q bins, summed per ring
b = data * ring_scale_factors(mat, wavelength, model)   # (N_Omega, My, N_eta, N_rings)
```

`normalized=False, intensity_model=model` instead multiplies every ring by its
predicted intensity, so coefficients of different phases share one scale.
Unnormalised intensities need the background under the rings removed in the
data reduction and segments partly off the detector excluded
(`diffractom.utils.segment_coverage`).

A data channel can also be an integration window that holds several reflections
(`rings=[(reflection indices, weights), ...]`, e.g. a rock's phase windows). By
default all reflections of a window are evaluated at its mean two-theta. For
low-symmetry phases the reflections of one window can lie tenths of a degree
apart, which moves their spots in (omega, eta) by more than a narrow kernel's
width. `reflection_two_theta=True` evaluates every reflection at its own Bragg
angle. The probed directions are then stored once for all channels instead of
once per channel, so the memory of the quadrature nodes no longer grows with the
number of windows. The PF modes, the local basis and the gradients
(`differentiable.PFGradient`, `set_pf_parameters`) support it. The default keeps
earlier results bitwise.

Narrow windows also cut the radial profile of a reflection, and with a pencil beam
how much they cut depends on the grain: a grain at depth x along the beam has its
rings shifted by -(x / D) sin(2 theta) cos(2 theta), for a sample-detector distance
D. `window_parallax=dict(windows=..., sigma=..., distance=..., positions=...,
covariances=...)` replaces the fixed window weights by the fraction of the
reflection's radial profile (Gaussian, or pseudo-Voigt with `lorentz` and `gamma`)
inside its window at the shifted angle, per orientation and rotation angle; the
spread of the orientation's depths widens the profile. Give the reflections weight 1
in `rings`. It needs a sparse PF mode; `differentiable.PFGradient` supports it. On
a rock with windows of about 0.13 degrees it lowered the held-out misfit by 15 %.

### Local basis: orientations only where they occur

With a global basis every orientation has an image on the whole grid (K x Ny x Nx
coefficients) and is projected over the whole detector. When it is known beforehand
where an orientation can occur, e.g. from point-by-point indexing (the candidate grains
of every voxel), `LocalSinglePhaseForwardOperator` keeps coefficients only there. A
`LocalSupport` lists the allowed (orientation, voxel) pairs; the operator stores them as
small rectangular patches, projects each patch onto a strip of the detector a few bins
wider than the patch, and applies the PF matrix only where strips are. It is the same
operator as `SinglePhaseForwardOperator` on coefficients that are zero outside the
support (bitwise, with one patch per orientation).

```python
from diffractom import Poisson, SPDHG
from diffractom.experimental import LocalSupport, LocalSinglePhaseForwardOperator

# cand_iy, cand_ix: voxel of every pbp candidate on the TT grid (row, column);
# cand_U: its orientation matrix (crystal -> sample), (N, 3, 3); basis: the grid's (K, 3, 3)
support = LocalSupport.from_candidates(basis, cand_iy, cand_ix, cand_U, "cubic", (Ny, Nx),
                                       tol=np.deg2rad(1.0), dilate=2)
op = LocalSinglePhaseForwardOperator(cfg, mat, grid, max_gb=2.0, support=support, normalized=True)
x = SPDHG(op, Poisson(b, gain=gain), subsets=8).run(30)   # flat: only the allowed coefficients
coeffs = op.to_dense(x)                           # (K, Ny, Nx), zero outside the support
k, iy, ix, value = op.to_coo(x)                   # the same without the dense array
```

On the simulated aluminium samples (99 x 99 voxels; the best 2 pbp candidates per voxel,
1 degree, grown by 2 voxels) it gives the maps of the global basis with 2-5 % of its
coefficients; without growing, voxels at grain boundaries lose their orientation. The
restricted problem also allows a 4-7x larger FISTA step. On synthetic grain maps (A40,
360 x 360 x 14 rings, 4 orientations per grain) a FISTA iteration was 4-13x faster than
with the global basis, and the coefficients took megabytes instead of gigabytes (numbers
in `LocalSinglePhaseForwardOperator`'s docstring). The data array and the PF matrix are
as large as with the global basis. All solvers run on it except the TV prox;
`FISTASum` combines it with global operators (e.g. a coarse basis for a fine-grained
phase). Not supported: streaming (not needed), projectors other than the native one.

### Several phases

Each phase gets its own operator (its material, orientations and, where the
phases' rings overlap, `rings`: the reflections and window fractions of every
integration window shared by all phases). `SumOperator` adds their predictions;
the solvers then fit all phases at once on the joint coefficient vector:

```python
from diffractom import SumOperator, Poisson, SPDHG

op = SumOperator([op_quartz, op_feldspar])        # same data shape, same OpenCL context
x = SPDHG(op, Poisson(b, gain=gain), subsets=8).run(30)
x_quartz, x_feldspar = op.split(x)                # each phase's coefficients
```

`em_scales` fits one scale per phase (and per window) to fixed predictions, e.g. the
phases' intensity shares.

### Searching the residual for missing orientations

A basis built from indexing or from a bulk texture misses crystals. `diffractom.orientation_search`
looks for them in the residual of a fit. For every candidate orientation (e.g. a uniform grid over the
fundamental zone) and every pixel of a coarse image grid it computes the Poisson score test
z = (A^T e) / sqrt(A^T d), with e = w/g (b/mu - 1) and d = w/(g mu) from the data b, the fit's
prediction mu, the gain g and the weights w (`poisson_score_inputs`). A real crystal scores high on
the fitted angles and on held-out angles; the same residual with its azimuths scrambled (`scramble_eta`)
gives the size of z that structure without an orientation reaches.

```python
import pyopencl.array as cl_array
from diffractom.orientation_search import (poisson_score_inputs, scramble_eta, score_candidates,
                                           select_candidates, refine_candidates, candidate_support)

e, d = poisson_score_inputs(b, mu, gain, weights)
e0, d0 = scramble_eta(e, N_eta, N_rings), scramble_eta(d, N_eta, N_rings)
make_op = lambda R: SinglePhaseForwardOperator(cfg_coarse, material, OrientationSet(R, sigma),
                                               max_gb, pf_mode="generated", ctx=ctx, queue=queue)
dev = [cl_array.to_device(queue, a) for a in (e, d, e0, d0)]
fitted = (np.arange(N_Omega) // 5) % 5 != 2
real, null = score_candidates(make_op, grid_rotations, [(dev[0], dev[1]), (dev[2], dev[3])],
                              [fitted, ~fitted], pixels)
found = select_candidates(real, null, grid_rotations, pixels, (Ny_coarse, Nx_coarse), symmetry,
                          ratio=1.5, min_tiles=1)
found = refine_candidates(make_local_operator, found, e, d, fitted, tile_size, (Ny, Nx))
k, iy, ix = candidate_support(found, tile_size, (Ny, Nx), dilate=4)     # voxels for a LocalSupport
```

Added orientations cost little in the fit, so a liberal selection (`ratio=1.5, min_tiles=1`) with the joint
fit deciding finds more crystals than a strict one (`ratio=2, min_tiles=2`), and as many as a much finer
search grid. Start the added orientations with narrow kernels and let the Gauss-Newton steps set their width
(the score test cannot choose a width); with kernels several times wider than the spots most small crystals
are lost in the refit, even when their exact orientations are known. After the fit `orientation_weights`
and `prune_added` drop the additions it left empty.

Each chunk of candidates makes its PF matrix once for all inputs and row sets
(`SinglePhaseForwardOperator.adjoint_multi_cl`), with the same values as one adjoint per masked input:
on a V100, 30 000 candidates against two (e, d) pairs and two row sets took 27 s instead of 147 s.

## License

Apache License 2.0
