# GPU memory and speed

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
- `"auto"` (default): sparse, unless the fill fraction of the first batch exceeds `sparse_max_fill` (30 %), or
  exceeds `sparse_max_fill_partial` (10 %) and both CSR copies would not fit in `sparse_max_gb` (then dense). A
  sparse matrix that does not fit is stored in part and generated in part.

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

`estimate_L_power_streamed(op, niter, seed)` is `estimate_L_power` with its two coefficient-sized vectors in host
memory, for the FISTA solvers.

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
