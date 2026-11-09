# GPU memory and speed

Three things decide how large a problem fits on one GPU and how fast an iteration is: how the pole-figure (PF)
matrix is applied, which projector computes the parallel-beam projections, and where the coefficient arrays live.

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

- `"native"`: diffractom's parallel-beam projector, vectorised over the orientations; the pixel footprint
  (`radon_kernel="trapezoid"`) by default.
- `"fft"`: projections through the Fourier slice theorem (needs pyvkfft): the same geometry, a more accurate
  discretisation, and faster for large grids. `projector="auto"` uses it above 400 × 400 pixels.
- `"gratopy"`: gratopy's projector, mainly for comparison.

## Coefficients in host memory (streaming)

If the solver gets a NumPy coefficient array instead of a GPU array, the coefficient arrays stay in host memory
and are streamed through the GPU one orientation batch at a time. The GPU then holds the data, the prediction and a
few batch-sized staging buffers, independent of the number of orientations K. A batch goes through a small
page-locked staging buffer and is moved on its own command queue (one for uploads, one for downloads), so the next
batch is uploaded and the previous one downloaded while the current batch is computed. Build the operator with
`reserve_coefficient_arrays=0` when streaming, so that the sparse PF matrix gets the memory:

```python
op = SinglePhaseForwardOperator(cfg, mat, grid, max_gb=1.0, normalized=True,
                                reserve_coefficient_arrays=0)  # no coefficient arrays on the GPU
x = np.zeros(op.coeff_shape, np.float32)
x = SPDHGPoisson(op, subsets=8).run(x, b, n_epochs=30)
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

The GPU memory of one SPDHGPoisson run, by array (measured: the total is the process's GPU memory). On the large problem, streaming the coefficients
cuts it from 31 to 18 GiB; `resident="auto"` (the default) had kept all three coefficient arrays on the GPU, filling 31 of 32 GiB. On the small
problem streaming costs more than it saves: the streaming buffers are page-locked host buffers, which NVIDIA's OpenCL backs with GPU memory of the
same size, and they are larger than the coefficients themselves. "Other" is the operator's batch and projector buffers, the GPU context, and driver
allocations not attributed to a single array. The four data-sized arrays scale with the data and do not stream.
:::
