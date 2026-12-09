# Install

## Requirements

- Python 3.11 or newer.
- A working OpenCL installation: GPU drivers (NVIDIA, AMD or Intel) and an OpenCL runtime. On HPC systems this
  usually means running on a GPU node and loading the relevant modules. The GPU should appear in the output of
  `python -c "import pyopencl as cl; print(cl.get_platforms())"`.
- Enough GPU memory for the problem. The forward operators take a `max_gb` argument that limits the size of the
  batches they keep on the GPU.
- No GPU? The same environment also runs diffractom on the CPU (through PoCL), about 80 times slower: fine for
  the examples and small scans, with a warning so that it is not missed. See {doc}`cpu`.

## Installation

```bash
pip install diffractom
```

The extra `examples` adds the packages the example notebooks need (h5py, matplotlib, notebook):
`pip install "diffractom[examples]"`. Update to the latest release with `pip install -U diffractom`. diffractom has no
compiled parts of its own (its GPU code is OpenCL, built at run time), so the same wheel works on every platform
pyopencl supports.

The extra `fft` adds pyvkfft, the Fourier-slice projector (the default above 400 x 400 pixels when it is installed;
without it the native projector is used). pyvkfft has no wheels on PyPI, so pip compiles it: that needs a C compiler
and the OpenCL headers (e.g. `opencl-headers` and `ocl-icd-devel` on Fedora). The conda environment below has it
prebuilt from conda-forge.

pyopencl finds the GPU through the system's OpenCL driver (NVIDIA, AMD or Intel). Without a GPU,
`pip install "pyopencl[pocl]"` adds PoCL, which runs diffractom on the CPU (see {doc}`cpu`; if its kernels fail to
build with "unknown target CPU", the CPU is newer than that PoCL build knows: use the conda environment below). To choose a device
yourself, set `PYOPENCL_CTX` (for example `PYOPENCL_CTX=0:1`); if pyopencl finds no GPU, check the system's OpenCL
drivers first.

### The tested environment and the examples

The conda environment pins the versions diffractom was tested with (numpy, scipy, pyopencl, PoCL, pyvkfft, orix,
gemmi). It is written for Linux: on macOS and Windows delete the line `ocl-icd-system` first. The example notebooks
and their data come with the repository:

```bash
git clone https://github.com/msaca-okse/diffractom.git
cd diffractom
conda env create -f environment.yml
conda activate diffractom
pip install -e ".[examples]"
```

In this environment pyopencl comes from conda-forge and finds both the system's GPU drivers (through
`ocl-icd-system`) and PoCL.

### Between releases

The newest code from the main branch: `pip install "git+https://github.com/msaca-okse/diffractom.git"`.

Tested with Python 3.11, numpy 2.3.5, scipy 1.17.1, pyopencl 2026.1.5, PoCL 7.2, pyvkfft 2025.1.1 and orix
0.14.1, on Linux with NVIDIA GPUs (V100, A40, L40S, A100) and on CPUs (PoCL).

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
