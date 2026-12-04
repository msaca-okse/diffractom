<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/logo/wordmark_dark.webp">
    <img alt="diffractom: 3D texture reconstruction for diffraction data" src="docs/_static/logo/wordmark_light.webp" width="620">
  </picture>
</p>

<p align="center">
  <a href="https://msaca-okse.github.io/diffractom/"><img alt="Documentation" src="https://img.shields.io/badge/docs-msaca--okse.github.io-8c2981"></a>
  <a href="https://doi.org/10.5281/zenodo.20431766"><img alt="DOI 10.5281/zenodo.20431766" src="https://zenodo.org/badge/DOI/10.5281/zenodo.20431766.svg"></a>
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-blue">
  <img alt="GPU: OpenCL" src="https://img.shields.io/badge/GPU-OpenCL-8c2981">
</p>

**diffractom reconstructs the crystallographic texture inside polycrystalline samples from diffraction data.**
For scanning X-ray diffraction (scanning 3DXRD) it finds, for every voxel of a slice, the distribution of crystal
orientations. It fits the intensity along the diffraction rings rather than individual spots, so it also works where
spots overlap and grains cannot be indexed one by one: fine-grained, deformed and strongly textured materials, and
rocks of several minerals. It runs on one GPU (OpenCL); the coefficients can be streamed from host memory, so the
number of orientations and voxels is not limited by GPU memory.

<p align="center">
  <img alt="Animation: a small aluminum rod turns and steps across a pencil beam; the detector shows the measured diffraction pattern of each rotation angle and beam position" src="https://github.com/msaca-okse/diffractom/releases/download/docs-media/acquisition.webp" width="860">
</p>

<p align="center">
  <a href="https://msaca-okse.github.io/diffractom/">Documentation</a> ·
  <a href="#installation">Install</a> ·
  <a href="#basic-usage">Basic usage</a> ·
  <a href="https://msaca-okse.github.io/diffractom/tutorials/index.html">Tutorials</a> ·
  <a href="#citing">Cite</a>
</p>

## How it works

The animations follow one example pipeline on measured data (aluminum 1050, see [below](#example-deformed-aluminum)).
Each step can be done in other ways: other orientation bases, losses, regularizers and solvers. The library
provides the building blocks.

### 1. Measure

A pencil beam crosses one slice of the sample at every rotation angle ω and translation y, and every detector image
records the diffraction of all voxels along the beam (animation above).

### 2. Reduce

Each detector image is integrated over azimuthal bins η of every diffraction ring: one intensity per (ω, y, η, ring).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://github.com/msaca-okse/diffractom/releases/download/docs-media/unroll_dark.webp">
    <img alt="Animation: a detector image unrolls into azimuth and scattering angle, and each ring window becomes one band of intensities along the azimuth" src="https://github.com/msaca-okse/diffractom/releases/download/docs-media/unroll_light.webp" width="860">
  </picture>
</p>

### 3. Choose an orientation basis

The orientation distribution of each voxel is a non-negative sum of narrow Gaussian kernels centered on a set of
orientations. Here the set comes from the bulk texture: the data summed over all translations are fitted on a
uniform grid of the fundamental zone, refined from 4° to 0.5° around the orientations that carry weight, and the
orientations present form the basis. A uniform grid, the orientations found by point-by-point indexing, or a local
basis per voxel work as well.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://github.com/msaca-okse/diffractom/releases/download/docs-media/odf_basis_dark.webp">
    <img alt="Animation: the bulk orientation distribution in the Rodrigues fundamental zone, from a uniform grid to the few regions where the sample's orientations lie" src="https://github.com/msaca-okse/diffractom/releases/download/docs-media/odf_basis_light.webp" width="860">
  </picture>
</p>

### 4. Reconstruct

A forward operator predicts every measurement from the coefficients: a pole-figure transform gives, for every
kernel, the intensity it diffracts into each (ω, η, ring) bin, and a parallel-beam projection sums the voxels along
the beam at every translation. A solver then fits non-negative coefficients to the data; here 200 FISTA iterations
with a Huber loss.

<p align="center">
  <img alt="Animation of 200 FISTA iterations: the rod with the orientation map of the measured slice, the map in 2D, and the predicted against the measured data of one ring at one beam position" src="https://github.com/msaca-okse/diffractom/releases/download/docs-media/fitting.webp" width="860">
</p>

## Example: deformed aluminum

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://github.com/msaca-okse/diffractom/releases/download/docs-media/al1050_dark.webp">
    <img alt="Al1050 deformed 15 %: orientation map of the reconstructed slice with the lattice orientations of selected grains" src="https://github.com/msaca-okse/diffractom/releases/download/docs-media/al1050_light.webp" width="760">
  </picture>
</p>

Aluminum 1050, deformed by 15 %, measured at the DanMAX beamline (MAX IV): 151 translations of 10 µm, a full turn
in 3000 frames (binned to 500 rotation steps), 360 azimuthal bins and 14 rings, reconstructed on 115 × 115 voxels.
The basis comes from the bulk ODF (4 levels from 4° to 0.5°): its support above 3 % of the maximum, thinned to
0.4°, gives 34 845 orientations, each a Gaussian of width 0.4°. 200 FISTA iterations took 4 minutes on one L40S.
[`examples/al1050_odf_basis`](examples/al1050_odf_basis) runs the same pipeline from the published data (download,
integration, bulk ODF, basis, reconstruction with the Poisson loss).

## Requirements

- Python 3.11 or newer.
- A working OpenCL installation: GPU drivers (NVIDIA, AMD or Intel) and an OpenCL runtime. On HPC systems this
  usually means running on a GPU node and loading the relevant modules. The GPU should appear in the output of
  `python -c "import pyopencl as cl; print(cl.get_platforms())"`.
- Enough GPU memory for the problem. The forward operators take a `max_gb` argument that limits the size of the
  batches they keep on the GPU.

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

## Basic usage

A reconstruction consists of five steps:

1. Describe the scan geometry in a dictionary.
2. Set up the material, from lattice parameters (`Material.from_lattice_parameters`) or from a CIF file
   (`Material.from_cif`).
3. Build an orientation basis.
4. Construct the forward operator.
5. Choose a loss, optional regularizers and a solver, and run it.

The following runs on the example data from the repository root:

<!-- basic-usage:start -->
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
    lattice_matrix=lattice, crystal_system="cubic",
    wavelength_A=wavelength, hkl_list=hkl_list,
)

# Orientations: Gaussian kernels of width sigma (radians) at 543 orientations close to those of
# the sample's grains (the kind of basis indexing gives; without prior knowledge see "Orientation bases")
grid = OrientationSet.from_matrices(np.load("examples/simulated/apriori_grid.npy"), np.deg2rad(0.5))

# Forward operator; reserve_coefficient_arrays=0: the coefficients stay in host memory
op = SinglePhaseForwardOperator(cfg=cfg, material=mat, grid=grid, max_gb=0.5, normalized=True,
                                reserve_coefficient_arrays=0)

# NumPy arrays in and out: data (N_Omega, My, N_eta * N_rings), coefficients (K, Ny, Nx),
# coefficients[k] being the image of orientation k
b = data.reshape(N_Omega, My, N_eta * N_rings)

# The loss: the Poisson likelihood of the data. For measured data pass the counting gain (data units
# per detected photon, see "Losses, regularizers and solvers"); these simulated data need none.
loss = Poisson(b)

# Stochastic primal-dual iterations over 8 subsets of the rotation angles, 30 epochs from x = 0; the
# coefficients stay in host memory and are streamed through the GPU
solver = SPDHG(op, loss, subsets=8)
x = solver.run(30, verbose=1, diagnostics_interval=10)
print(solver.describe())   # what ran, with which step parameters
prediction = op.direct(x)  # (N_Omega, My, N_eta * N_rings)
```
<!-- basic-usage:end -->

Every key of `cfg` is listed in the [configuration reference](https://msaca-okse.github.io/diffractom/user-guide/configuration.html); any key can
also be passed as a keyword argument of the operator. The solvers constrain the reconstruction to the field of
view by default (`support="fov"`: the pixels whose center projects onto the detector at every angle); `support=None`
disables it, and an `(Ny, Nx)` boolean array gives a custom support.

### Losses, regularizers and solvers

| solver | loss | regularizers | step parameters |
|---|---|---|---|
| `SPDHG(op, loss, reg, subsets=M)` (recommended) | Poisson | L1, TV, TreeTV | `rho="auto"` |
| `PDHG(op, loss, reg)` | Poisson, LeastSquares | L1 | `rho="auto"` |
| `FISTA(op, loss, reg)` | LeastSquares, Huber | L1, TV | `L="auto"` (power iteration) |
| `FISTA(op, loss, reg)` | Poisson | L1 | none (backtracking) |
| `OSEM(op, loss, reg, subsets=M)` | Poisson | L1 | none |

`Poisson(b, gain=..., weights=..., background=..., rows=...)` is the likelihood of photon-counting data, the
default choice; `LeastSquares(b, weights=...)` and `Huber(b, delta, weights=...)` are the alternatives. A loss also
scores a prediction, e.g. on rotation angles held out of the fit: `loss(op.direct(x), rows=~fitted, per_point=True)`.
The solver classes of diffractom 0.3 (`SPDHGPoisson`, `PDHGPoisson`, `FISTAPoisson`, `OSEMPoisson`,
`FISTAHuber`) still work and warn that they are deprecated. Details: [losses, regularizers and
solvers](https://msaca-okse.github.io/diffractom/user-guide/data-terms.html).

### Orientation bases

- **Uniform** (`OrientationSet.random_fundamental_zone`, then `prune`; `odf_basis.uniform_fundamental_zone`): needs
  no prior knowledge; the number of orientations grows with the inverse cube of the spacing. The differentiable
  model can then move every kernel onto the sample's orientations (`differentiable.OrientationRefiner`).
- **From indexing** (`OrientationSet.from_matrices`): the orientations of point-by-point indexing (e.g. ImageD11),
  kernels of a fraction of a degree. Far fewer orientations and sharper maps where indexing works.
- **From the bulk ODF** (`odf_basis.reconstruct_odf`, `basis_from_odf`): the data summed over all translations,
  fitted coarse to fine; the support of the finest level is the basis. Needs no indexing (the example above).
- **Local basis** (`LocalSinglePhaseForwardOperator`, `LocalSupport`): each orientation only in the voxels where it
  occurs; 2-5 % of the coefficients and 4-13× faster iterations.

More in the [user guide](https://msaca-okse.github.io/diffractom/user-guide/orientation-bases.html).

## Documentation

The documentation at **[msaca-okse.github.io/diffractom](https://msaca-okse.github.io/diffractom/)** has the
[user guide](https://msaca-okse.github.io/diffractom/user-guide/index.html) (geometry and conventions, every option, the solvers, held-out evaluation,
the local basis, structure factors, several phases, GPU memory, the derivatives of the forward model), the
[tutorials](https://msaca-okse.github.io/diffractom/tutorials/index.html) (the notebooks of [`examples/`](examples/) with their outputs) and the
[API reference](https://msaca-okse.github.io/diffractom/api/index.html). It is built from this repository at every push to `main`.

Speed: a FISTA iteration with 10 000 orientations on a 120 × 120 grid (360 rotation steps, 360 azimuthal bins,
14 rings) takes 0.36 s on one NVIDIA A40, with 100 000 orientations 3.5 s ([benchmarks](benchmarks/RESULTS.md)).

## Citing

If you use diffractom, please cite the software ([CITATION.cff](CITATION.cff), concept DOI
[10.5281/zenodo.20431766](https://doi.org/10.5281/zenodo.20431766)).

## License

Apache License 2.0
