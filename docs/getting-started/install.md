# Install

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

Create and activate the conda environment. It installs numpy, scipy, pyopencl, pyvkfft, gratopy, CLBlast and
pyclblast, at the versions diffractom was tested with:

```bash
conda env create -f environment.yml
conda activate diffractom
```

Install the package in editable mode, with the packages the example notebook needs (h5py, matplotlib, orix,
notebook):

```bash
pip install -e ".[examples]"
```

Without the extras (`pip install -e .`) only the core dependencies are installed; `.[fft]` adds pyvkfft for the
Fourier-slice projector if it is not in the environment already.

Conda and pip are mixed on purpose: CLBlast comes from conda-forge, while pyopencl, pyclblast and gratopy are
installed with pip. If pyopencl finds no platform, or CLBlast fails to load, check the system's OpenCL drivers
first. When several OpenCL devices are available, set `PYOPENCL_CTX` (for example `PYOPENCL_CTX=0:1`) to choose
one.

Tested with Python 3.11, numpy 2.3.5, scipy 1.17.1, pyopencl 2026.1.2, pyclblast 1.4.0 with CLBlast 1.5.2,
gratopy 0.1.0 and pyvkfft 2025.1.1, on Linux with NVIDIA GPUs (V100, A40, L40S, A100).

:::{placeholder} Checking the installation
:kind: text

A short script that lists the OpenCL devices, builds a tiny operator and checks that its adjoint matches its
forward (`<Ax, y> = <x, A^T y>`), so a user knows the GPU path works before loading data. To be written together
with a CPU-only route (PoCL) if that turns out to run the test suite.
:::
