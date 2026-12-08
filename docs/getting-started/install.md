# Install

## Requirements

- Python 3.11 or newer.
- A working OpenCL installation: GPU drivers (NVIDIA, AMD or Intel) and an OpenCL runtime. On HPC systems this
  usually means running on a GPU node and loading the relevant modules. The GPU should appear in the output of
  `python -c "import pyopencl as cl; print(cl.get_platforms())"`.
- Enough GPU memory for the problem. The forward operators take a `max_gb` argument that limits the size of the
  batches they keep on the GPU.
- No GPU? diffractom also runs on the CPU through PoCL (OpenCL for CPUs), about 80 times slower: fine for the
  examples and small scans. See {doc}`cpu`.

## Installation

Clone the repository:

```bash
git clone https://github.com/msaca-okse/diffractom.git
cd diffractom
```

Create and activate the conda environment. It installs numpy, scipy, pyopencl, pyvkfft, CLBlast and
pyclblast, at the versions diffractom was tested with:

```bash
conda env create -f environment.yml
conda activate diffractom
```

Install the package in editable mode, with the packages the example notebooks need (h5py, matplotlib,
notebook):

```bash
pip install -e ".[examples]"
```

Without the extras (`pip install -e .`) only the core dependencies are installed; `.[fft]` adds pyvkfft for the
Fourier-slice projector if it is not in the environment already.

Conda and pip are mixed on purpose: CLBlast comes from conda-forge, while pyopencl and pyclblast are
installed with pip. If pyopencl finds no platform, or CLBlast fails to load, check the system's OpenCL drivers
first. When several OpenCL devices are available, set `PYOPENCL_CTX` (for example `PYOPENCL_CTX=0:1`) to choose
one.

Tested with Python 3.11, numpy 2.3.5, scipy 1.17.1, pyopencl 2026.1.2, pyclblast 1.4.0 with CLBlast 1.5.2,
and pyvkfft 2025.1.1, on Linux with NVIDIA GPUs (V100, A40, L40S, A100).

## Checking the installation

This script lists the OpenCL devices, builds a tiny operator, checks that its adjoint is its transpose
(`<A x, y> = <x, Aᵀ y>`) and fits noiseless data. It runs in a few seconds; on a V100 it printed a relative
difference of 6e-9 and a misfit of 0.003.

```python
import numpy as np
import pyopencl as cl
from diffractom import (Material, OrientationSet, Poisson, SPDHG,
                        SinglePhaseForwardOperator)

# the OpenCL devices
print([d.name for p in cl.get_platforms() for d in p.get_devices()])

cfg = {"Nx": 16, "Ny": 16, "translations": np.arange(17),
       "rotation_angles": np.deg2rad((np.arange(30) + 0.5) * 6), "rotation_motion": "continuous",
       "eta_angles": np.deg2rad((np.arange(36) + 0.5) * 10),
       "eta_0_direction": [0, -1, 0]}
mat = Material.from_lattice_parameters(
    a=4.05, crystal_system="cubic", wavelength_A=12.398 / 35.0,
    hkl_list=np.array([[1, 1, 1], [2, 0, 0], [2, 2, 0]]))
grid = OrientationSet.random_fundamental_zone(20, "cubic", np.deg2rad(3.0), seed=0)
op = SinglePhaseForwardOperator(cfg=cfg, material=mat, grid=grid)

# the adjoint is the transpose: <A x, y> = <x, A^T y> up to float32 rounding
rng = np.random.default_rng(0)
x = rng.random(op.coeff_shape, dtype=np.float32) * op.support_mask()
y = rng.random(op.data_shape, dtype=np.float32)
lhs = np.vdot(op.direct(x).astype(np.float64), y)
rhs = np.vdot(x.astype(np.float64), op.adjoint(y))
# below 1e-6
print(f"adjoint test: relative difference {abs(lhs - rhs) / abs(lhs):.1e}")

# a fit of noiseless data from x recovers its prediction
b = op.direct(x)
fit = SPDHG(op, Poisson(b), subsets=5).run(100)
misfit = np.linalg.norm(op.direct(fit) - b) / np.linalg.norm(b)
print(f"relative misfit after 100 epochs: {misfit:.3f}")
```

The test suite (`pytest tests`, about 270 tests) takes a few minutes on a GPU; on a CPU (PoCL) it takes much longer, and
`pytest tests -m "not slow"` leaves out the slowest tests (the CPU job of the continuous integration runs these).

## Scripts written for diffractom 0.3

Angles were in degrees: wrap them in `np.deg2rad`. Parameters named `*_deg` lost the suffix (an old name raises an
error that names the new one). The old cfg keys (`N_Omega`, `angle_range` in degrees, ...), the flat data shape and
the solver classes (`SPDHGPoisson`, `FISTAHuber`, ...) still work, with a warning; `diffractom.upgrade_cfg(cfg)`
converts an old `cfg`. The CHANGELOG lists every change.
