# Local basis: orientations only where they occur

*Experimental*: in `diffractom.experimental`; the interface may change between versions.

With a global basis every orientation has an image on the whole grid (K × Ny × Nx coefficients) and is projected
over the whole detector. When it is known beforehand where an orientation can occur, e.g. from point-by-point
indexing (the candidate grains of every voxel), `LocalSinglePhaseForwardOperator` keeps coefficients only there. A
`LocalSupport` lists the allowed (orientation, voxel) pairs; the operator stores them as small rectangular patches,
projects each patch onto a strip of the detector a few bins wider than the patch, and applies the PF matrix only
where strips are. It is the same operator as `SinglePhaseForwardOperator` on coefficients that are zero outside the
support (bitwise, with one patch per orientation).

```python
from diffractom import Poisson, SPDHG
from diffractom.experimental import (LocalSinglePhaseForwardOperator,
                                     LocalSupport)

# cand_iy, cand_ix: voxel (row, column) of every candidate from
# point-by-point indexing; cand_U: its orientation matrix
# (crystal -> sample), (N, 3, 3); basis: the grid's (K, 3, 3)
support = LocalSupport.from_candidates(basis, cand_iy, cand_ix, cand_U,
                                       "cubic", (Ny, Nx),
                                       tol=np.deg2rad(1.0), dilate=2)
op = LocalSinglePhaseForwardOperator(cfg, mat, grid, support=support,
                                     normalized=True)
# flat: only the allowed coefficients
x = SPDHG(op, Poisson(b, gain=gain), subsets=8).run(30)
# (K, Ny, Nx), zero outside the support
coeffs = op.to_dense(x)
# the same without the dense array
k, iy, ix, value = op.to_coo(x)
```

On the simulated aluminum samples (99 × 99 voxels; the best 2 pbp candidates per voxel, 1 degree, grown by 2
voxels) it gives the maps of the global basis with 2-5 % of its coefficients; without growing, voxels at grain
boundaries lose their orientation. The restricted problem also allows a 4-7× larger FISTA step. On synthetic grain
maps (A40, 360 × 360 × 14 rings, 4 orientations per grain) a FISTA iteration was 4-13× faster than with the global
basis, and the coefficients took megabytes instead of gigabytes (numbers in `LocalSinglePhaseForwardOperator`'s
docstring). The data array and the PF matrix are as large as with the global basis. All solvers run on it, with
the L1 regularizer; TV needs coefficient images and is replaced by `TreeTV` (below). `SumOperator` combines it with
global operators (e.g. a coarse basis for a fine-grained phase). Not supported: streaming (not needed), projectors
other than the native one.

## Hierarchical total variation (`TreeTV`)

`TreeTV(tree, weight)` with an `OrientationTree` (`diffractom.optimization.orientation_tree`) penalizes the mass that
moves in orientation space between neighboring voxels, over nested cells of the basis, instead of every
orientation's image on its own: a smooth change of orientation inside a grain costs little, a grain boundary much.
It is available with SPDHG on the local basis.

Without indexing results, a first fit with a global basis (a uniform grid or a bulk-ODF basis) gives the support:
`LocalSupport.from_coefficients(x_global, top=3, dilate=2)` keeps the largest orientations of every voxel, grown
by 2 voxels ({doc}`../tutorials/examples/local_basis/local_basis`).

:::{media}
:light: local_patches_light.webp
:dark: local_patches_dark.webp
:alt: Animation: on a slice of grains, one orientation's image shrinks from the whole slice to a small rectangle around its grain; as the sample turns, the rectangle sweeps a band across the detector.
:width: 1280
:height: 640

With a local basis, the coefficients of one orientation are stored only in a rectangle (the patch) around the
voxels where it can occur. As the sample turns, the patch projects onto a strip of the detector (blue band), and
only that strip is computed and stored: here 46 of 115 translations.
:::
