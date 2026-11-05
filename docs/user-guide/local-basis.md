# Local basis: orientations only where they occur

With a global basis every orientation has an image on the whole grid (K × Ny × Nx coefficients) and is projected
over the whole detector. When it is known beforehand where an orientation can occur, e.g. from point-by-point
indexing (the candidate grains of every voxel), `LocalSinglePhaseForwardOperator` keeps coefficients only there. A
`LocalSupport` lists the allowed (orientation, voxel) pairs; the operator stores them as small rectangular patches,
projects each patch onto a strip of the detector a few bins wider than the patch, and applies the PF matrix only
where strips are. It is the same operator as `SinglePhaseForwardOperator` on coefficients that are zero outside the
support (bitwise, with one patch per orientation).

```python
from diffractom import LocalSupport, LocalSinglePhaseForwardOperator, SPDHGPoisson

# cand_iy, cand_ix: voxel of every pbp candidate on the TT grid (row, column);
# cand_U: its orientation matrix (crystal -> sample), (N, 3, 3); basis: the grid's (K, 3, 3)
support = LocalSupport.from_candidates(basis, cand_iy, cand_ix, cand_U, "cubic", (Ny, Nx),
                                       tol_deg=1.0, dilate=2)
op = LocalSinglePhaseForwardOperator(cfg, mat, grid, max_gb=2.0, support=support, normalized=True)
x = np.zeros(op.coeff_shape, dtype=np.float32)   # flat: only the allowed coefficients
x = SPDHGPoisson(op, subsets=8).run(x, b, n_epochs=30, gain=gain)
coeffs = op.to_dense(x)                           # (K, Ny, Nx), zero outside the support
k, iy, ix, value = op.to_coo(x)                   # the same without the dense array
```

On the simulated aluminium samples (99 × 99 voxels; the best 2 pbp candidates per voxel, 1 degree, grown by 2
voxels) it gives the maps of the global basis with 2-5 % of its coefficients; without growing, voxels at grain
boundaries lose their orientation. The restricted problem also allows a 4-7× larger FISTA step. On synthetic grain
maps (A40, 360 × 360 × 14 rings, 4 orientations per grain) a FISTA iteration was 4-13× faster than with the global
basis, and the coefficients took megabytes instead of gigabytes (numbers in `LocalSinglePhaseForwardOperator`'s
docstring). The data array and the PF matrix are as large as with the global basis. All solvers run on it except
the TV prox; `FISTASum` combines it with global operators (e.g. a coarse basis for a fine-grained phase). Not
supported: streaming (not needed), projectors other than the native one.

:::{placeholder} Patches and strips
:kind: interactive figure

One orientation's support as patches on the grid and the detector strips they project to, for every rotation
angle: what the local operator computes instead of the full image and sinogram.
:::
