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
  Least-squares and Huber data terms (FISTA, also with ℓ1 or total-variation regularisation) are available.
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
pyvkfft, gratopy, CLBlast and pyclblast, at the versions diffractom was tested
with:

```bash
conda env create -f environment.yml
conda activate diffractom
```

Install the package in editable mode, with the packages the example notebook
needs (h5py, matplotlib, orix, notebook):

```bash
pip install -e ".[examples]"
```

Without the extras (`pip install -e .`) only the core dependencies are
installed; `.[fft]` adds pyvkfft for the Fourier-slice projector if it is not
in the environment already.

Conda and pip are mixed on purpose: CLBlast comes from conda-forge, while
pyopencl, pyclblast and gratopy are installed with pip. If pyopencl finds no
platform, or CLBlast fails to load, check the system's OpenCL drivers first.
When several OpenCL devices are available, set `PYOPENCL_CTX` (for example
`PYOPENCL_CTX=0:1`) to choose one.

Tested with Python 3.11, numpy 2.3.5, scipy 1.17.1, pyopencl 2026.1.2,
pyclblast 1.4.0 with CLBlast 1.5.2, gratopy 0.1.0 and pyvkfft 2025.1.1, on
Linux with NVIDIA GPUs (V100, A40, L40S, A100).

## Example

`examples/example_diffractom_pipeline.ipynb` reconstructs a small simulated
s3DXRD data set of an aluminium sample (`examples/example_data.h5`: 180 rotation
steps, 103 translations, 180 azimuthal bins and 5 rings, on a 99 × 99 grid). It
does so twice: with an orientation grid tailored to the sample
(`examples/apriori_grid.npy`) and with a uniform grid over the cubic
fundamental zone. It then plots inverse pole figure maps of the dominant
orientation in each pixel. All parameters are set in the notebook, which runs
from the repository root or from the `examples` folder, in about a minute on a
16 GB V100.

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
from diffractom import Material, Grid, SinglePhaseForwardOperator, SPDHGPoisson

with h5py.File("examples/example_data.h5", "r") as f:
    data = f["data_array"][...].squeeze()     # (N_Omega, My, N_eta, N_rings)
    lattice = f["lattice"][...]               # direct lattice vectors (Å)
    hkl_list = f["hkl_list"][...]             # one reflection family per ring
    wavelength = float(f["wavelength"][...])  # Å
N_Omega, My, N_eta, N_rings = data.shape

# Scan geometry; directions in the sample frame at rotation angle 0
cfg = {
    "Nx": 99, "Ny": 99,                 # reconstruction grid (pixel size = translation step)
    "My": My,                           # translations
    "N_Omega": N_Omega,                 # rotation steps, the midpoints of equal steps over angle_range
    "angle_range": [0, 180],            # deg
    "cor_offset": 0,                    # centre-of-rotation offset (translation steps)
    "N_eta": N_eta,                     # azimuthal bins, the midpoints of equal bins over eta_angle_range
    "eta_angle_range": [0, 360],        # deg
    "energy": 12.398 / wavelength,      # keV
    "k_direction_0": [0, 0, 1],         # rotation axis
    "p_direction_0": [1, 0, 0],         # beam
    "detector_direction_origin": [0, -1, 0],       # eta = 0 on the detector
    "detector_direction_positive_90": [0, 0, -1],  # eta = 90 deg on the detector
}

# Material: lattice, wavelength and the diffraction rings in the data
mat = Material.from_lattice_parameters(
    lattice_matrix=lattice, symmetry_group="cubic",
    wavelength_A=wavelength, hkl_list=hkl_list,
)

# Orientation grid: Gaussian kernels of width sigma (radians) at random
# orientations in the fundamental zone, pruned to orientations 3 deg apart
grid = Grid.from_random_fundamental_zone(50000, "cubic", np.deg2rad(2.0))
grid.prune_close_orientations(theta_deg=3.0, target=15000)

# Forward operator; reserve_coefficient_arrays=0: the coefficients stay in host memory
op = SinglePhaseForwardOperator(cfg=cfg, material=mat, grid=grid, max_gb=0.5, normalized=True,
                                reserve_coefficient_arrays=0)

# NumPy arrays in and out: data (N_Omega, My, N_eta * N_rings), coefficients (K, Ny, Nx),
# coefficients[k] being the image of orientation k
b = data.reshape(N_Omega, My, N_eta * N_rings)
x = np.zeros(op.coeff_shape, dtype=np.float32)

# Poisson likelihood, minimised by stochastic primal-dual iterations over 8 subsets of the rotation
# angles; x is updated in place (streamed through the GPU). For measured data pass the counting gain
# (data units per detected photon, see "Data terms and solvers"); these simulated data need none.
solver = SPDHGPoisson(op, subsets=8)
x = solver.run(x, b, n_epochs=30, verbose=1, diagnostics_interval=10)
prediction = op.direct(x)  # (N_Omega, My, N_eta * N_rings)
```

[docs/DOCUMENTATION.md](docs/DOCUMENTATION.md) lists every key of `cfg`. Any
key can also be passed as a keyword argument of the operator, which overrides
the dictionary.

The solvers constrain the reconstruction to the field of view by default
(`support="fov"`: the pixels whose centre projects onto the detector at every
angle, i.e. the disk r <= My/2 - |cor_offset| for a full rotation). This
assumes that the sample stays in the beam during the scan. `support=None`
disables the constraint, and an `(Ny, Nx)` boolean array gives a custom
support.

### Data terms and solvers

Photon-counting data are Poisson distributed, so diffractom minimises the Poisson
deviance by default: every data point is weighted by its own counting
statistics, which matters most for the many low-count and empty bins of a scan.
Three solvers minimise it, all for non-negative coefficients (`prox_kind`
`"nonneg"` or `"nonneg_l1"` with weight `lam`):

- `SPDHGPoisson(op, subsets=M)` (recommended): stochastic primal-dual hybrid
  gradient over `M` interleaved subsets of the rotation angles (see below). An
  epoch over all subsets costs about one forward and one adjoint of the full
  operator; good fits took 20-50 epochs. Without regularisation the fit gets
  speckled with many more (as other maximum-likelihood reconstructions): on the
  example data voxels inside grains become nearly empty (67 after 30 epochs, 107
  after 100). `tv=` adds the total variation of every orientation's image as one
  more block of the stochastic iteration; a weight of 1-3 % of the data term at an
  unregularised fit (`tv = c * D / TV`) left 11-36 such voxels after 100 epochs
  and predicted held-out angles slightly better.
- `PDHGPoisson`: the deterministic Chambolle-Pock method (diagonally
  preconditioned, no line search).
- `FISTAPoisson`: FISTA in a diagonal (separable quadratic surrogate) metric
  with backtracking, because the likelihood has no global Lipschitz constant.

`run(x0, b, ..., gain=..., background=..., weights=...)`. A NumPy `x0` keeps
the coefficient arrays in host memory and streams them through the GPU (build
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
x = SPDHGPoisson(op, subsets=8).run(x, b, n_epochs=30, gain=gain, weights=weights)
```

The gain may be given per segment, per (translation, segment) or per data
point; data that are not counts (e.g. simulations) need none, since a constant
gain does not change the minimiser. A known `background` is added to the
prediction. At low counts it matters: the likelihood penalises a prediction of
nearly zero where photons were detected, so diffuse scattering under the rings
should be modelled (or removed in the reduction) rather than left to the
orientations. The primal-dual step balance `rho` (`"auto"` by default) is
discussed in the solvers' docstrings.

`FISTAL2` and `FISTAHuber` minimise a least-squares or Huber misfit instead
(step `L` from `estimate_L_power` or `estimate_L_power_streamed`), with
`prox_kind` `"nonneg"`, `"l1"`, `"nonneg_l1"` and `"nonneg_tv"` (weight `lam`). Their `weights` are one per
segment (eta bin, ring), zero excluding the segment. See
[docs/DOCUMENTATION.md](docs/DOCUMENTATION.md) for the full API.

### Subsets of the rotation angles

`op.set_omega_subsets(M)` splits the angles into `M` interleaved subsets (or
takes a list of index arrays); `op.direct_cl(x, data, subset=m)` and
`op.adjoint_cl(data, x, subset=m)` then compute only the data rows of subset `m`
(native or FFT projector, sparse PF modes; PF batches that are generated in
every call generate only the subset's rows). With the native projector a subset
costs about its share of the angles; the FFT projector repeats its 2D FFTs for
every subset, so it suits few subsets.
`SPDHGPoisson(op, subsets=M)` uses them for stochastic primal-dual
(Chambolle, Ehrhardt, Richtárik & Schönlieb): every iteration updates the dual
variables of one subset, so an epoch over all subsets costs about one full
iteration, and good fits took several times fewer epochs than PDHGPoisson's or
FISTAPoisson's iterations (`run(x0, b, n_epochs, ...)`). Each iteration is one
pass over the orientation batches; with a NumPy `x0` the coefficient arrays
that do not fit on the GPU (x, z = A^T y, the step sizes; `resident="auto"`)
stay in host memory and are streamed through it. Passing lists of angle indices
that leave some angles out fits the others only (e.g. to hold angles out for
validation). The local-basis operator below has subsets too.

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
b = (data * ring_scale_factors(mat, wavelength, model)).reshape(N_Omega, My, N_eta * N_rings)
```

`normalized=False, intensity_model=model` instead multiplies every ring by its
predicted intensity, so coefficients of different phases share one scale.
Unnormalised intensities need the background under the rings removed in the
data reduction and segments partly off the detector excluded
(`diffractom.utils.segment_coverage`).

### Raw detector counts

Instead of integrated ring data, the model can be fitted to the detector counts themselves
(`diffractom.detector`): the expected counts of a pixel are its solid angle and polarisation
factor (from the pyFAI calibration) x a scale per ring x the ring's radial profile at the
pixel's two-theta x the operator's prediction at the pixel's azimuth (an operator with eta bins
finer than a pixel, e.g. 0.25 deg, interpolated linearly), and the data term is the Poisson
likelihood of the raw counts: nothing is normalised or summed in ring windows. Only pixels with
counts are stored (events); the pixels without counts enter through the sensitivity B^T 1.

```python
from diffractom import (DetectorPixels, DetectorCells, EventList, RadialProfiles, RawDetectorModel,
                        ListModeSPDHG, powder_ring_scales)

cfg["N_eta"] = 1440                               # 0.25 deg eta bins
op = SinglePhaseForwardOperator(cfg, mat, grid, max_gb=2.0, normalized=True)
pix = DetectorPixels.from_pyfai("calibration.poni", frame_shape, mask=mask, polarization_factor=1.0)
pix = pix.subset(pix.in_windows(op.two_theta_peaks, half_width))
builder = EventList.builder(pix, op.N_Omega, op.My)
for i_omega, i_y, frame in frames:                # raw frames (several may go into one bin)
    builder.add_dense(i_omega, i_y, frame)
pixel_events = builder.finish()
profiles = RadialProfiles.from_powder(pix.two_theta, pixel_events.unit_sums(), pix.factor,
                                      op.two_theta_peaks, half_width, bin_width=1e-4)
cells = DetectorCells(pix, profiles, op.N_eta, op.eta_angle_range)
events = pixel_events.to_cells(cells)
cells.set_ring_scales(powder_ring_scales(cells, events))
model = RawDetectorModel(op, cells, events, subsets=8)          # storage="host" for large data
x = ListModeSPDHG(model, subsets=8).run(np.zeros(op.coeff_shape, np.float32), 200)
```

`DetectorPixels.from_pyfai` maps pyFAI's azimuth chi onto the operator's eta as an integration
with `integrate2d` and `eta_angle_range = [0, 360]` does (eta = chi + 180 deg); re-binning raw
frames this way reproduces such an integration. Cells (`cell_of_pixel`) sum the counts of several
pixels, which keeps the likelihood exact Poisson and saves memory where most pixels count
(background). `ListModeSPDHG` is the list-mode SPDHG of Schramm & Holler (2022), with one dual
variable per event; `ListModeMLEM` (EM / OSEM) is the step-free reference.

The rest of the detector is modelled too. A smooth background (`BackgroundBasis`: hats in two-theta
x periodic hats in eta, per group of frames, e.g. per translation) is fitted with the texture.
Ring profiles are pseudo-Voigts with Caglioti widths (`PseudoVoigtProfiles`), the detector geometry
follows pyFAI plus MIDAS's distortion and sensor-parallax terms (`DetectorGeometry`), and the profile
can be integrated over the pixel (`DetectorPixels.with_subpixels`). The position of a voxel along the
beam moves its rings (a voxel at depth d puts ring r at 2theta_r + d sin 2theta_r cos 2theta_r / L):
`RawDetectorModel.set_depth_slabs` models this by cutting the sample into slabs by depth, each with its
own weighted projection and its own shifted profiles (`set_parallax` is the first-order version).
`RawGradients` gives the deviance's gradient and Gauss-Newton matrix for every parameter: orientations,
widths, Bragg angles, the rotation axis and per-angle shifts through `PFGradient` / `ProjGradient`;
profile widths and shifts, lattice parameters (any crystal system), geometry, ring scales, a
Debye-Waller B, the parallax scale and scan-varying intensity scales (`GaussianSmoother`) through
derivatives of the cell weights. `DetectorRefinement` refines the detector layer by
Levenberg-Marquardt with restraints, standard errors and parameter correlations (ideas from DIALS and
MIDAS). Not modelled yet: several phases.

On Al1050 (a reduced problem: 31 rotation bins, the four inner rings, 20 % of the angles held out;
held-out deviance per raw cell / per 2-degree window sum) the raw fit predicts the integrated data
better than a fit to the integrated data does: 230.5 / 413.6 against 237.8 / 422.1 (233.8 / 418.5 for
1-degree windows). Depth slabs lower the deviance of the counts by a quarter (174.9 / 408.0 with three
slabs, 171.7 / 408.1 with nine), and the fitted parallax scale is 1.01. Integrating the profile over
the pixel made no difference there.

On the simulated aluminium samples the raw-detector fit reaches the maps of an integration with
fine eta bins: ground-truth median misorientation 0.208 deg (1 deg sample) against 0.216 deg for
the 2-degree integration of the published pipeline and 0.209 deg for one with 0.5-degree bins, at
10 and 1 photons per intensity unit as well (10 deg sample at 1 photon: 0.325 / 0.330 / 0.324). An
epoch took 0.21 s for 24 million events (V100), 3.5 times one on the integrated data; the GPU holds
one data-sized array instead of the four of a fine-eta integrated fit.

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
from diffractom import LocalSupport, LocalSinglePhaseForwardOperator, SPDHGPoisson

# cand_iy, cand_ix: voxel of every pbp candidate on the TT grid (row, column);
# cand_U: its orientation matrix (crystal -> sample), (N, 3, 3); basis: the grid's (K, 3, 3)
support = LocalSupport.from_candidates(basis, cand_iy, cand_ix, cand_U, "cubic", (Ny, Nx),
                                       tol_deg=1.0, dilate=2)
op = LocalSinglePhaseForwardOperator(cfg, mat, grid, max_gb=2.0, support=support, normalized=True)
x = np.zeros(op.coeff_shape, dtype=np.float32)   # flat: only the allowed coefficients
x = SPDHGPoisson(op, subsets=8).run(x, b, n_epochs=30, gain=gain)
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

## License

Apache License 2.0
