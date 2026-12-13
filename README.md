<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/msaca-okse/diffractom/main/docs/_static/logo/wordmark_dark.webp">
    <img alt="diffractom: 3D texture reconstruction for diffraction data" src="https://raw.githubusercontent.com/msaca-okse/diffractom/main/docs/_static/logo/wordmark_light.webp" width="620">
  </picture>
</p>

<p align="center">
  <a href="https://msaca-okse.github.io/diffractom/"><img alt="Documentation" src="https://img.shields.io/badge/docs-msaca--okse.github.io-8c2981"></a>
  <a href="https://doi.org/10.5281/zenodo.20431766"><img alt="DOI 10.5281/zenodo.20431766" src="https://zenodo.org/badge/DOI/10.5281/zenodo.20431766.svg"></a>
  <a href="https://github.com/msaca-okse/diffractom/blob/main/LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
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
  <img alt="Animation: a small aluminum rod turns and steps across a pencil beam; the detector shows the measured diffraction pattern of each rotation angle and beam position" src="https://raw.githubusercontent.com/msaca-okse/diffractom-media/main/readme/acquisition.webp" width="860">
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
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/msaca-okse/diffractom-media/main/readme/unroll_dark.webp">
    <img alt="Animation: a detector image unrolls into azimuth and scattering angle, and each ring window becomes one band of intensities along the azimuth" src="https://raw.githubusercontent.com/msaca-okse/diffractom-media/main/readme/unroll_light.webp" width="860">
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
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/msaca-okse/diffractom-media/main/readme/odf_basis_dark.webp">
    <img alt="Animation: the bulk orientation distribution in the Rodrigues fundamental zone, from a uniform grid to the few regions where the sample's orientations lie" src="https://raw.githubusercontent.com/msaca-okse/diffractom-media/main/readme/odf_basis_light.webp" width="860">
  </picture>
</p>

### 4. Reconstruct

A forward operator predicts every measurement from the coefficients: a pole-figure transform gives, for every
kernel, the intensity it diffracts into each (ω, η, ring) bin, and a parallel-beam projection sums the voxels along
the beam at every translation. A solver then fits non-negative coefficients to the data; here 100 epochs of SPDHG
with the Poisson loss.

<p align="center">
  <img alt="Animation of 100 SPDHG epochs: the rod with the orientation map of the measured slice, the map in 2D, and the predicted against the measured data of one ring at one beam position" src="https://raw.githubusercontent.com/msaca-okse/diffractom-media/main/readme/fitting_odfs.webp" width="860">
</p>

## Example: deformed aluminum

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/msaca-okse/diffractom-media/main/readme/al1050_odfs_dark.webp">
    <img alt="Al1050 deformed 15 %: orientation map of the reconstructed slice with the lattice orientations of selected grains" src="https://raw.githubusercontent.com/msaca-okse/diffractom-media/main/readme/al1050_odfs_light.webp" width="760">
  </picture>
</p>

Aluminum 1050, deformed by 15 %, measured at the DanMAX beamline (MAX IV): 151 translations of 10 µm, a full turn
in 3000 frames (binned to 500 rotation steps), 360 azimuthal bins and 14 rings, reconstructed on 115 × 115 voxels.
The basis comes from the bulk ODF (4 levels from 4° to 0.5°): its support above 3 % of the maximum, thinned to
0.4°, gives 34 845 orientations, each a Gaussian with a standard deviation of 0.4°. 100 SPDHG epochs with the Poisson
loss took 39 minutes on one V100 (with a snapshot after every epoch for the animation).
[`examples/al1050_odf_basis`](https://github.com/msaca-okse/diffractom/tree/main/examples/al1050_odf_basis) runs the same pipeline on the published data with lighter
settings (250 rotation steps, an ODF down to 1°, 30 SPDHG epochs) and then refines the orientation and width of every
kernel with the differentiable forward model; about 17 minutes on a V100.

## Requirements

- Python 3.11 or newer.
- A working OpenCL installation: GPU drivers (NVIDIA, AMD or Intel) and an OpenCL runtime. On HPC systems this
  usually means running on a GPU node and loading the relevant modules. The GPU should appear in the output of
  `python -c "import pyopencl as cl; print(cl.get_platforms())"`.
- Enough GPU memory for the problem. The forward operators take a `max_gb` argument that limits the size of the
  batches they keep on the GPU.
- No GPU? The same environment also runs diffractom on the CPU (through PoCL), about 80 times slower: fine for
  the examples and small scans, with a warning so that it is not missed; see
  [Running without a GPU](https://msaca-okse.github.io/diffractom/getting-started/cpu.html).

## Installation

```bash
pip install diffractom
```

`pip install -U diffractom` updates to the latest release. diffractom has no compiled parts of its own: its GPU
code is OpenCL, built at run time, so the wheel works on every platform pyopencl supports.

pyopencl finds the GPU through the system's OpenCL driver (NVIDIA, AMD or Intel). Without a GPU,
`pip install "pyopencl[pocl]"` adds PoCL, which runs diffractom on the CPU (if its kernels fail to build with
"unknown target CPU", the CPU is newer than that PoCL build knows: use the conda environment below). To choose a
device yourself, set `PYOPENCL_CTX` (for example `PYOPENCL_CTX=0:1`); if pyopencl finds no GPU, check the system's
OpenCL drivers first.

### The Fourier-slice projector (optional)

```bash
pip install "diffractom[fft]"
```

adds pyvkfft, the Fourier-slice projector: faster than the native projector on large grids, and the default above
400 x 400 pixels when it is installed. pyvkfft has no wheels on PyPI, so pip compiles it: that needs a C compiler
and the OpenCL headers (e.g. `opencl-headers` and `ocl-icd-devel` on Fedora). The conda environment below has it
prebuilt.

### Between releases

The newest code from the main branch: `pip install "git+https://github.com/msaca-okse/diffractom.git"`.

### The examples and the tested environment

The example notebooks and their data come with the repository. The conda environment pins the versions diffractom
was tested with (numpy, scipy, pyopencl, PoCL, pyvkfft, orix, gemmi; Linux: on macOS and Windows delete the line
`ocl-icd-system` first); the extra `examples` adds what the notebooks need (h5py, matplotlib, notebook):

```bash
git clone https://github.com/msaca-okse/diffractom.git
cd diffractom
conda env create -f environment.yml
conda activate diffractom
pip install -e ".[examples]"
```

Tested with Python 3.11, numpy 2.3.5, scipy 1.17.1, pyopencl 2026.1.5, PoCL
7.2, pyvkfft 2025.1.1 and orix 0.14.1, on Linux with NVIDIA GPUs (V100, A40,
L40S, A100) and on CPUs (PoCL).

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
from diffractom import (Material, OrientationSet, Poisson, SPDHG,
                        SinglePhaseForwardOperator)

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
    # sample rotation, in radians: the rotation angle at the center of every rotation bin (here 0 to 180 deg)
    "rotation_angles": np.deg2rad((np.arange(N_Omega) + 0.5) * 180 / N_Omega),
    "rotation_motion": "continuous",    # the sample turns during each exposure ("step": it stands still)
    # detector, in radians: the azimuth eta around the rings at the center of every azimuthal bin (0 to 360 deg)
    "eta_angles": np.deg2rad((np.arange(N_eta) + 0.5) * 360 / N_eta),
    # where eta = 0 points; eta turns right-handed about the beam (eta = 90 deg: beam x eta_0 = [0, 0, -1])
    "eta_0_direction": [0, -1, 0],
}

# the material also gives the operator its wavelength
mat = Material.from_lattice_parameters(
    lattice_matrix=lattice, crystal_system="cubic",
    wavelength_A=wavelength, hkl_list=hkl_list,
)

# 543 orientations close to the grains of the sample, as indexing would give,
# each a Gaussian kernel with a standard deviation of 0.5 degrees
grid = OrientationSet.from_matrices(np.load("examples/simulated/apriori_grid.npy"),
                                    np.deg2rad(0.5))

# the forward model: coefficients x (K, Ny, Nx) -> data (N_Omega, My, N_eta, N_rings)
op = SinglePhaseForwardOperator(cfg=cfg, material=mat, grid=grid)

b = data                 # (N_Omega, My, N_eta, N_rings)
loss = Poisson(b)        # measured data also need gain=, see "Preparing your data"

solver = SPDHG(op, loss, subsets=8)  # 8 subsets of the rotation angles
x = solver.run(30)                   # 30 epochs (passes over all angles); x: (K, Ny, Nx)
print(solver.describe())
prediction = op.direct(x)            # (N_Omega, My, N_eta, N_rings)
```
<!-- basic-usage:end -->

Every key of `cfg` is listed on the [geometry page](https://msaca-okse.github.io/diffractom/user-guide/geometry.html); any key can
also be passed as a keyword argument of the operator. The solvers constrain the reconstruction to the field of
view by default (`support="fov"`: the voxels that stay inside the translation range at every rotation angle; for a
full rotation, a disk about the rotation axis); `support=None`
disables it, and an `(Ny, Nx)` boolean array gives a custom support.

### Losses, regularizers and solvers

A fit combines a loss, optional regularizers (`L1`, `TV` or both) and a solver; every solver takes every loss and
regularizer.

| Loss | Suited to |
|---|---|
| `Poisson(b, gain=..., weights=..., background=...)` | counting data (needs the gain) |
| `LeastSquares(b, weights=...)` | noise of about the same size in every data point |
| `Huber(b, delta, weights=...)` | data with a few outliers |

| Solver | Method |
|---|---|
| `SPDHG(op, loss, reg, subsets=8)` | stochastic primal-dual hybrid gradient: one subset of the rotation angles at a time |
| `PDHG(op, loss, reg)` | primal-dual hybrid gradient: all rotation angles at once |
| `FISTA(op, loss, reg)` | accelerated proximal gradient |
| `OSEM(op, loss, reg, subsets=8)` | ordered-subsets expectation maximization (`subsets=None`: MLEM) |

SPDHG, PDHG and FISTA converge to the same minimum; OSEM with subsets ends close to it. Step sizes are set
automatically. Details:
[losses, regularizers and solvers](https://msaca-okse.github.io/diffractom/user-guide/data-terms.html).

### Orientation bases

- **Uniform** (`OrientationSet.uniform(resolution, symmetry, sigma)`, angles in radians): needs no prior knowledge; the number
  of orientations grows with the inverse cube of the spacing.
- **From indexing** (`OrientationSet.from_matrices`): the orientations of point-by-point indexing (e.g. ImageD11),
  kernels of a fraction of a degree. Far fewer orientations and sharper maps where indexing works.
- **From the bulk ODF** (`odf_basis.reconstruct_odf`, `basis_from_odf`): the orientation distribution of the whole
  slice (the data summed over all translations), fitted coarse to fine; the orientations it finds are the basis.
  Needs no indexing (the example above).

An experimental local basis (`diffractom.experimental`) keeps each orientation only in the voxels where it occurs.

More in the [user guide](https://msaca-okse.github.io/diffractom/user-guide/orientation-bases.html).

## Documentation

The documentation at **[msaca-okse.github.io/diffractom](https://msaca-okse.github.io/diffractom/)** has the
[user guide](https://msaca-okse.github.io/diffractom/user-guide/index.html) (the geometry and the scan, preparing the data, orientation bases, losses, regularizers and solvers; then held-out
evaluation, refinement, structure factors, several phases, GPU memory, the derivatives of the forward model and the
experimental parts), the
[tutorials](https://msaca-okse.github.io/diffractom/tutorials/index.html) (the notebooks of [`examples/`](https://github.com/msaca-okse/diffractom/tree/main/examples) with their outputs) and the
[API reference](https://msaca-okse.github.io/diffractom/api/index.html). It is built from this repository at every push to `main`.

Speed: a FISTA iteration with 10 000 orientations on a 120 × 120 grid (360 rotation steps, 360 azimuthal bins,
14 rings) takes 0.36 s on one NVIDIA A40, with 100 000 orientations 3.5 s ([benchmarks](https://github.com/msaca-okse/diffractom/blob/main/benchmarks/RESULTS.md)).

## Citing

If you use diffractom, please cite the software ([CITATION.cff](https://github.com/msaca-okse/diffractom/blob/main/CITATION.cff), concept DOI
[10.5281/zenodo.20431766](https://doi.org/10.5281/zenodo.20431766)).

## License

Apache License 2.0
