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

:::{placeholder} Benchmarks
:kind: interactive figure

Seconds per iteration and peak GPU memory across versions and problem sizes, from the benchmark suite
(`benchmarks/results`, one A40, the same node for every run): chosen by case and mode, GPU arrays against
streamed coefficients. Until then: [benchmarks/RESULTS.md](https://github.com/msaca-okse/diffractom/blob/main/benchmarks/RESULTS.md).
:::

:::{placeholder} Where the memory goes
:kind: figure

A breakdown of the GPU memory of one reconstruction (data, prediction, PF matrix, projector buffers, batch slots)
for a small and a large problem, so a user can see which option to change when a problem does not fit.
:::
