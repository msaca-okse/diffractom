# Local basis: orientations only where they occur

With a global basis every orientation has an image on the whole grid (K × Ny × Nx coefficients) and is projected
over the whole detector. When it is known beforehand where an orientation can occur, e.g. from point-by-point
indexing (the candidate grains of every voxel), `LocalSinglePhaseForwardOperator` keeps coefficients only there. A
`LocalSupport` lists the allowed (orientation, voxel) pairs; the operator stores them as small rectangular patches,
projects each patch onto a strip of the detector a few bins wider than the patch, and applies the PF matrix only
where strips are. It is the same operator as `SinglePhaseForwardOperator` on coefficients that are zero outside the
support (bitwise, with one patch per orientation).

```python
from diffractom import LocalSupport, LocalSinglePhaseForwardOperator, Poisson, SPDHG

# cand_iy, cand_ix: voxel of every pbp candidate on the TT grid (row, column);
# cand_U: its orientation matrix (crystal -> sample), (N, 3, 3); basis: the grid's (K, 3, 3)
support = LocalSupport.from_candidates(basis, cand_iy, cand_ix, cand_U, "cubic", (Ny, Nx),
                                       tol_deg=1.0, dilate=2)
op = LocalSinglePhaseForwardOperator(cfg, mat, grid, max_gb=2.0, support=support, normalized=True)
x = SPDHG(op, Poisson(b, gain=gain), subsets=8).run(30)   # flat: only the allowed coefficients
coeffs = op.to_dense(x)                           # (K, Ny, Nx), zero outside the support
k, iy, ix, value = op.to_coo(x)                   # the same without the dense array
```

On the simulated aluminium samples (99 × 99 voxels; the best 2 pbp candidates per voxel, 1 degree, grown by 2
voxels) it gives the maps of the global basis with 2-5 % of its coefficients; without growing, voxels at grain
boundaries lose their orientation. The restricted problem also allows a 4-7× larger FISTA step. On synthetic grain
maps (A40, 360 × 360 × 14 rings, 4 orientations per grain) a FISTA iteration was 4-13× faster than with the global
basis, and the coefficients took megabytes instead of gigabytes (numbers in `LocalSinglePhaseForwardOperator`'s
docstring). The data array and the PF matrix are as large as with the global basis. All solvers run on it except
the TV prox; `SumOperator` combines it with global operators (e.g. a coarse basis for a fine-grained phase). Not
supported: streaming (not needed), projectors other than the native one.

Without indexing results, a first fit with a global basis (a uniform grid or a bulk-ODF basis) gives the support:
`LocalSupport.from_coefficients(x_global, top=3, dilate=2)` keeps the largest orientations of every voxel, grown
by 2 voxels ({doc}`../tutorials/examples/local_basis/local_basis`).

:::{media}
:light: local_patches_light.webp
:dark: local_patches_dark.webp
:alt: Animation: on a slice of grains, one orientation's image shrinks from the whole slice to a small rectangle around its grain; as the sample turns, the rectangle sweeps a band across the detector.
:width: 1280
:height: 640

A synthetic grain map. With a local basis, one orientation's coefficients are stored only in a rectangle around its voxels (the patch); the voxels of the
grain grown by 2 are free, the rest of the patch is held at zero. The rays that cross the patch (blue band) are the strip of translations that is projected
and stored: 46 bins wide at every angle (the widest it needs; where the strip runs past the detector edge, only bins on the detector exist). Here the patch
is 12 % of the image and the strip 40 % of the 115 translations, which span the image's diagonal. The projection S is what the pole-figure factor then
multiplies, which selects the rotation angles where this orientation actually diffracts.
:::
