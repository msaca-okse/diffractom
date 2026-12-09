# Operator options, GPU memory and speed

The defaults of `SinglePhaseForwardOperator` suit most problems. This page is for problems that are large, or for
results that must match earlier versions.

## Options of `SinglePhaseForwardOperator`

The main keyword arguments; the {doc}`API reference <../api/index>` has all of them.

| Option | Default | What it sets |
|---|---|---|
| `normalized` | `"auto"` | `True`: every ring has the same weight (data normalized per ring). `False`: each ring scaled by its intensity predicted from structure factors; needs a material with atoms, from a CIF file ({doc}`structure-factors`). `"auto"`: `False` with atoms, `True` without. |
| `max_gb` | 2 GB (a quarter of the device memory below 8 GB) | GPU memory budget in GB for the batches of orientations processed together. |
| `pf_mode` | `"auto"` | How the pole-figure matrix is applied: `"sparse"` (stored), `"generated"` (the same sparse matrix, generated again in every call), `"spots"` (only a list of spots stored, the entries computed in the products), `"dense"` (batched GEMM); `"auto"` picks from the fill fraction and the memory. |
| `projector` | `"auto"` | Parallel-beam projection: `"native"` or `"fft"` (Fourier slice, needs pyvkfft); `"auto"` uses `"fft"` above 400 × 400 pixels if pyvkfft is installed. |
| `radon_kernel` | `"trapezoid"` | Native projector only: the pixel footprint, or `"hat"` (linear interpolation, the discretization until version 0.2.0). |
| `quadrature` | `"auto"` | How a pole-figure entry is integrated over its (ω, η) bin: Gauss-Legendre with the fewest nodes that keep every entry within 5 % of its exact bin integral, or `"midpoint"` (the rule before version 0.3, with the cfg keys `N_Omega_subdivisions`, `N_eta_subdivisions`), or a `QuadratureRule`. |
| `pf_cutoff_sigma` | `4.0` | Where each pole's Gaussian is cut to zero, in units of its width. |
| `reserve_coefficient_arrays` | `"auto"` | Coefficient-sized arrays left room for on the GPU: 3 when three take at most a quarter of the free memory, else 0 (the solvers then stream the coefficients from host memory). |
| `ctx`, `queue` | `None` | An existing OpenCL context and queue, to share one context between several operators. |

When to change them:

- **`max_gb`**: leave room for the solver's arrays and for other processes on a shared GPU; with `verbose=True`
  the operator prints what it allocated.
- **`pf_mode`**: keep `"auto"`. `"generated"` gives the same results as `"sparse"` with little memory; the orientation
  search (`adjoint_multi_cl`) and `AbsorptionOperator` need `"sparse"` or `"generated"`.
- **`projector`**: the Fourier-slice projector repeats its 2D FFTs for every subset of the angles, so with many
  SPDHG subsets on a large grid compare it with `"native"`.
- **`quadrature`**: kernels much narrower than a rotation or azimuth bin need more nodes, which `"auto"` adds.
  `"midpoint"` reproduces results from before version 0.3.

The size of a problem that fits on one GPU, and the time per iteration, depend on how the pole-figure (PF) matrix is
applied (`pf_mode`), on the projector, and on whether the coefficient arrays are kept on the GPU or in host memory.

## The pole-figure matrix

`pf_mode` of the operator:

- `"sparse"`: the PF matrix is evaluated once, stored in a sparse (CSR) format and applied with sparse kernels.
  Its entries are exactly zero away from the poles, so this is the same operator.
- `"generated"`: the same sparse matrix, not stored: it is generated again batch by batch in every call (only the
  entries near the poles are evaluated). Identical results to `"sparse"`, little memory; for when the stored matrix
  would not fit.
- `"dense"`: the PF matrix is applied with a dense batched GEMM. If all orientations fit in one batch (`max_gb`),
  it is evaluated once and reused; otherwise it is re-evaluated batch by batch in every call.
- `"spots"`: only a list of spots is stored (a signed pole and the rotation bins where it is within the kernel's
  cut, about 16 bytes per spot); the entries are computed in the products, the azimuthal profile in closed form
  (the Gaussian approximation of the kernel). PF memory 11-99x smaller than the stored sparse matrix, independent
  of the bin sizes and kernel widths. Al1050 (K 29461, sigma 0.6 deg): as fast as the stored sparse matrix; with
  kernels of 3.5-5 deg 0.6-0.8x its time. Held-out deviance within 0.4 % of the sparse matrix.
- `"auto"` (default): sparse when the stored matrix fits. When it does not (not every batch fits the budget, or
  more than 30 % nonzero in the first batch, or more than 10 % when it does not fit in memory): spots, if they can
  represent the operator (monotonic rotation angles, kernels below 20 deg); else the sparse matrix stored in part
  and generated in part, or dense. Up to version 0.4.0 auto never chose spots: `pf_mode="generated"` gives
  those results.

## Projectors

- `"native"`: diffractom's parallel-beam projector, vectorized over the orientations; the pixel footprint
  (`radon_kernel="trapezoid"`) by default.
- `"fft"`: projections through the Fourier slice theorem (needs pyvkfft): the same geometry, a more accurate
  discretization, and faster for large grids. `projector="auto"` uses it above 400 × 400 pixels.

## Coefficients in host memory (streaming)

If the solver gets a NumPy coefficient array instead of a GPU array, the coefficient arrays stay in host memory
and are streamed through the GPU one orientation batch at a time. The GPU then holds the data, the prediction and a
few batch-sized staging buffers, independent of the number of orientations K. A batch goes through a small
page-locked staging buffer and is moved on its own command queue (one for uploads, one for downloads), so the next
batch is uploaded and the previous one downloaded while the current batch is computed. The default
`reserve_coefficient_arrays="auto"` leaves no room for coefficient arrays on the GPU when three of them would take
more than a quarter of the free memory, so the sparse PF matrix gets it; `reserve_coefficient_arrays=0` does the
same for smaller problems:

```python
op = SinglePhaseForwardOperator(cfg, mat, grid, max_gb=1.0, normalized=True,
                                # no coefficient arrays on the GPU
                                reserve_coefficient_arrays=0)
x = SPDHG(op, Poisson(b), subsets=8).run(30)     # NumPy x: streamed
```

## Arrays on the GPU

The operators and solvers also take `pyopencl.array.Array` objects on the operator's queue (`op.queue`), C-contiguous
float32 of the right shape: `solver.run(n, x0=x_gpu)` then keeps everything on the GPU. With TV, FISTA and PDHG
work on the GPU: a NumPy `x0` is copied there and the result copied back. `op.direct_cl(x, data)` and
`op.adjoint_cl(data, x)` are the GPU forms of `op.direct` and `op.adjoint`.

Angle subsets, for writing your own stochastic solver: `op.set_omega_subsets(M)` splits the angles into `M`
interleaved subsets (or takes a list of index arrays); `op.direct_cl(x, data, subset=m)` and
`op.adjoint_cl(data, x, subset=m)` then compute only the data rows of subset `m`. With the native projector a
subset costs its share of the angles; the FFT projector repeats its 2D FFTs for every subset.

## Reproducibility: what the "auto" options chose

Several defaults are resolved when the operator or solver is built or run, and some depend on the machine:
`pf_mode="auto"` sizes its sparse-matrix budget from the free GPU memory, so the same script can store the sparse
PF on one GPU and compute it from spots on another (the two differ by 0.05-0.25 %). `op.resolved()` and
`solver.resolved()` list every such option with what it became and why:

```python
op.resolved()["pf_mode"]
# {'requested': 'auto', 'used': 'sparse', 'affects_results': True,
#  'reason': 'fill fraction 2.31 %; the stored sparse PF fits the budget'}
op.resolved()["replay"]
# {'pf_mode': 'sparse', 'projector': 'native', 'normalized': True, 'max_gb': 2.0,
#  'quadrature': {'p_omega': 2, 'k_omega': 1, 'p_eta': 1, 'k_eta': 1}}
```

`"replay"` holds the keyword arguments that make the same result-affecting choices on any machine:
`SinglePhaseForwardOperator(cfg, material, grid, **replay)` (and `SPDHG(op, loss, **solver.resolved()["replay"])`
for the step-size ratio `rho`; FISTA: `L`). Choices that only decide where arrays live or which kernel is faster
(`pf_storage`, `sparse_max_gb`, `reserve_coefficient_arrays`, the Radon kernel timing, the solvers' `resident`
and `store_sensitivities`) are recorded with `affects_results: False` and not replayed: they give bitwise the
same results. When `pf_mode="auto"` took its budget from the GPU memory, the operator logs one line (logger
`"diffractom"`, level INFO; printed too with `verbose=True`) with the replay argument. The local-basis operator
records its adjoint PF kernel, which the environment variable `DIFFRACTOM_PF_ADJOINT` sets (cooperative by default),
but cannot replay it: set the variable to reproduce a run made with another kernel.

Save the record next to a result:

```python
import json
import diffractom

json.dump(diffractom.provenance(op, solver, data="slice36.h5"), open("result.json", "w"), indent=1)
```

`provenance(*objects, **extra)` holds the diffractom version (and the git commit when diffractom runs from a git
checkout), the Python, NumPy, PyOpenCL and pyvkfft versions, the GPU, the time, the `resolved()` of each object and
the extra values.

## Speed and memory by version

Seconds per iteration and peak GPU memory of the benchmark cases, for every version of diffractom since 28 September 2026. In the base case
(10 000 orientations on 120 × 120 voxels) an iteration went from 7.8 s to 0.36 s, and the larger grids run at all only with the coefficients streamed.
Choose a case; hover over a version for what changed.

```{raw} html
<div class="dt-widget" data-widget="benchmarks" data-src="../_static/data/benchmarks.json"></div>
```

:::{media}
:light: memory_light.webp
:dark: memory_dark.webp
:alt: Horizontal stacked bars of GPU memory for four runs: small and large problem, arrays on the GPU or streamed, split into data arrays, coefficient arrays, streaming buffers, pole-figure matrix and other.
:width: 1920
:height: 750

GPU memory of one SPDHG run, by array. On the large problem, streaming the coefficients from host memory cuts
the total from 31 to 18 GiB. On the small problem it costs more than it saves: NVIDIA's OpenCL backs the
page-locked streaming buffers with GPU memory of the same size.
:::
