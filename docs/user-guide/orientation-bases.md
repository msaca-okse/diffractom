# Orientation bases

diffractom describes the orientations in every voxel with a fixed set of K orientations, the *basis*. Each basis
orientation is blurred by a Gaussian kernel of width `sigma`, so the fit can also represent orientations between
them. The coefficient `x[k, iy, ix]` is how much of orientation k the voxel holds. The basis sets how finely the
fit resolves orientations; its size K sets the memory and the time per iteration, since there are K × Ny × Nx
coefficients.

A basis is an `OrientationSet`: rotation matrices, from the crystal axes to the sample axes ({doc}`geometry`), and
kernel widths. This page presents three ways of creating a basis.

## A uniform grid

```python
import numpy as np
from diffractom import OrientationSet

# every orientation within 4 degrees of a grid point;
# kernels of 2 degrees
grid = OrientationSet.uniform(np.deg2rad(4.0), "cubic",
                              np.deg2rad(2.0))
```

An even grid over all orientations that the crystal symmetry tells apart. It needs nothing but the symmetry
(`"cubic"`, `"hexagonal"`, `"trigonal"`, `"tetragonal"`, `"orthorhombic"`, `"monoclinic"` or `"triclinic"`), so
start with it. Choose a kernel width of about half the resolution, so that neighboring kernels overlap. K grows with
the inverse cube of the resolution: for cubic crystals, 11 935 orientations at 4° and 30 443 at 3°; lower
symmetries need more.

## Orientations from indexing

```python
# U: (K, 3, 3) orientation matrices of the indexed grains;
# kernels of 0.5 degrees
grid = OrientationSet.from_matrices(U, np.deg2rad(0.5))
```

If the grains were indexed (e.g. with ImageD11), use their orientations, with a kernel about as wide as the
orientation spread inside a grain. This gives far fewer orientations and sharper maps, wherever the indexing found
the grains. The crystal axes are those of ImageD11 (a* along x, b* in the xy-plane), so ImageD11's U matrices can
be used as they are.

The [Al1050 repository](https://github.com/msaca-okse/basis_adaptive_textom/tree/v2.1.0/adaptive_basis/indexing),
released with diffractom 0.3.0, indexes a slice point by point with ImageD11 (notebooks 01 to 04) and saves the U
matrices of the best orientations of every voxel as the basis. Its diffractom code uses the 0.3 API; the ImageD11
steps are unchanged.

## A basis from the bulk ODF

```python
from diffractom.odf_basis import basis_from_odf, reconstruct_odf

# the ODF of the whole slice, on grids of 4, 2, 1 and 0.5 degrees
levels = reconstruct_odf(cfg, mat, b, weights=weights,
                         spacing=np.deg2rad(4.0), levels=4)
# its orientations above 1 % of the largest weight,
# at least 0.2 degrees apart
U = basis_from_odf(levels[-1], mat)
grid = OrientationSet.from_matrices(U, np.deg2rad(0.4))
```

Summed over the translations, the data no longer depend on where in the slice an orientation sits: they measure the
orientation distribution (ODF) of the whole slice. `reconstruct_odf` fits it on a uniform grid, then on finer grids
around the orientations that carry weight. The strong orientations of the finest level become the basis. This needs
no indexing; an orientation that is rare in the slice can be missed. The
{doc}`Al1050 tutorial <../tutorials/examples/al1050_odf_basis/al1050_odf_basis>` builds such a basis from measured
data.

## Choosing

:::{media}
:light: bases3_light.webp
:dark: bases3_dark.webp
:alt: Four orientation maps of the same simulated sample (ground truth and three bases) and, below, maps of each reconstruction's misorientation to the ground truth, with the number of orientations, coefficients, time per iteration and median error.
:width: 1500
:height: 1020

One simulated dataset reconstructed with the three bases. The uniform grid needs 100 260 orientations and wide
kernels (1.3°), takes 8.9 s per iteration and is about 1.2° off everywhere. The bases from indexing and from the
bulk ODF use 0.4° kernels, take 0.2 and 0.6 s per iteration and reach about 0.3°; their errors sit at the grain
boundaries. The bulk-ODF basis misses a few orientations (the dark patches).
:::

Start with a uniform grid. Change to orientations from indexing or from the bulk ODF when the grid is too coarse
for your sample (a sharp texture, or small orientation differences inside grains) or when K × Ny × Nx coefficients
do not fit in memory ({doc}`memory`).
