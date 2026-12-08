# Running without a GPU

diffractom runs on a CPU through PoCL, an OpenCL implementation for CPUs. Nothing in the code changes: the same
kernels run, and the results agree with a GPU to float32 rounding (README example: largest relative difference
7e-7 against a V100). It is much slower than a GPU, so it suits the tutorials, the README example and small scans,
not synchrotron-size data.

## Install

Nothing extra: the environment of {doc}`install` contains PoCL, so the same installation runs on a GPU where there
is one and on the CPU where there is not. Tested on Linux (x86_64).

Check that the CPU appears as an OpenCL device:

```bash
python -c "import pyopencl as cl; print([d.name for p in cl.get_platforms() for d in p.get_devices()])"
```

The check script of {doc}`install` then runs as on a GPU.

Other systems: conda-forge has PoCL and pyopencl for macOS and Windows too, but not `ocl-icd-system` (delete that
line from `environment.yml`), and it has no CLBlast for Apple-silicon Macs, which pyclblast needs (Homebrew has
one). Neither is tested yet.

## Choosing the device

Without `PYOPENCL_CTX`, diffractom picks a GPU from its vendor's driver, then any other GPU, and the CPU only when
there is no GPU. Then it warns, once per process:

```text
RuntimeWarning: diffractom runs on the CPU (Portable Computing Language: cpu-haswell-...): no GPU OpenCL device
was found. A CPU is about 80 times slower than a GPU; on a cluster, run on a GPU node. Set PYOPENCL_CTX to choose
a device (this also silences the warning).
```

On a cluster this usually means the script ran on a login node or in a CPU queue. To use a device on purpose, set
`PYOPENCL_CTX` (e.g. `PYOPENCL_CTX=0` for the first platform; the list above shows the order) or pass `ctx=` and
`queue=` to the operator; neither warns. diffractom creates one context per process.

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
