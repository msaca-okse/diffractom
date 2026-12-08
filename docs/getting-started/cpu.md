# Running without a GPU

diffractom runs on a CPU through PoCL, an OpenCL implementation for CPUs. Nothing in the code changes: the same
kernels run, and the results agree with a GPU to float32 rounding (README example: largest relative difference
7e-7 against a V100). It is much slower than a GPU, so it suits the tutorials, the README example and small scans,
not synchrotron-size data.

## Install

The simplest route is one conda environment where pyopencl and PoCL both come from conda-forge. It works on Linux
(x86_64, aarch64), macOS (Intel and Apple silicon) and Windows. From the repository root:

```bash
conda env create -f environment-cpu.yml
conda activate diffractom-cpu
pip install -e ".[examples]"
```

`environment-cpu.yml` is `environment.yml` with PoCL added and pyopencl taken from conda-forge (the pip wheel of
pyopencl does not see a conda PoCL by itself). pyclblast is built from source by pip against the CLBlast of the
environment; it needs a C++ compiler and the environment activated (CMake finds CLBlast through it).

On Linux x86_64 there is also a pip-only route: `pip install "pyopencl[pocl]"` installs the PoCL binary
distribution with pyopencl.

Check that the CPU appears as an OpenCL device:

```bash
python -c "import pyopencl as cl; print([d.name for p in cl.get_platforms() for d in p.get_devices()])"
```

The check script of {doc}`install` then runs as on a GPU.

## Choosing the device

With several OpenCL devices (a GPU and PoCL, say), set `PYOPENCL_CTX`, e.g. `PYOPENCL_CTX=0` for the first platform,
or pass `ctx=` and `queue=` to the operator. diffractom creates one context per process.

PoCL uses all cores by default. Environment variables:

| Variable | Effect |
|---|---|
| `POCL_CPU_MAX_CU_COUNT` | number of compute units (threads) used |
| `POCL_CACHE_DIR` | where PoCL caches its compiled kernels (the first run compiles them) |

## Memory

On a CPU device the buffers live in host memory. The operators and solvers size their batches from the memory that
is available on the host when they are built (as they use the free memory of a GPU), so they do not push the
machine into swap; close large programs first if a problem is near the limit.

## Speed

The README example (99 × 99 voxels, 543 orientations, data 180 × 103 × 180 × 5 rings), 30 SPDHG epochs and the
whole script:

| Device | 30 SPDHG epochs | Whole script |
|---|---|---|
| NVIDIA V100 | 0.67 s | 3.3 s |
| Laptop, Intel Core Ultra 7 165U (12 cores, PoCL 7.2) | 50 s | 60 s |
| Xeon Gold 6226R, 8 cores (PoCL 3.0) | 53 s | |
| Xeon Gold 6226R, 4 cores | 100 s | |
| Xeon E5-2660 v3 (2014), 8 cores | 83 s | 142 s |

So a CPU is about 80-100 times slower than a GPU in the solvers. Building the operator takes 7-30 s on a CPU (0.5 s
on a GPU). The notebook of the simulated example (about 1 minute on a V100) takes 18 minutes on the laptop above:
1 minute for the tailored grid (543 orientations) and 17 minutes for the uniform one (9 899 orientations; 10 s on
the V100). The Al1050 notebook (17 minutes on a V100) would take about a day.
