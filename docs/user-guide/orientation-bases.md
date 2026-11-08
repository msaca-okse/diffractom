# Orientation bases

The orientation distribution of every voxel is a non-negative sum of Gaussian kernels centred on a set of
orientations, the basis. Its choice sets the resolution in orientation space, the number of unknowns
(K × Ny × Nx) and the cost of every iteration.

- **Uniform** (`Grid.from_random_fundamental_zone`, pruned to a spacing with `prune_close_orientations`): needs no
  prior knowledge; K grows with the inverse cube of the spacing.
- **From indexing** (`Grid.from_rotation_matrices`): the orientations of point-by-point indexing (e.g. ImageD11),
  kernels of a fraction of a degree. Far fewer orientations and sharper maps where indexing works.
- **From the bulk ODF** (`diffractom.odf_basis.reconstruct_odf`, `basis_from_odf`, `MatrixGrid`): the data summed
  over all translations, fitted on a uniform grid and refined level by level around the orientations that carry
  weight; the support of the finest level is the basis. Needs no indexing ({doc}`../how-it-works/index`, step 3).
  The cubochoric start grid needs orix (`pip install ".[odf]"`).
- **Local basis** (`LocalSinglePhaseForwardOperator`, `LocalSupport`): each orientation only in the voxels where
  it can occur, e.g. where indexing found it ({doc}`local-basis`).

```python
import numpy as np
from diffractom import Grid

# uniform: random orientations in the fundamental zone, thinned to about 15 000 nodes 3 degrees apart
grid = Grid.from_random_fundamental_zone(50000, "cubic", sigma=np.deg2rad(2.0))
grid.prune_close_orientations(theta_deg=3.0, target=15000)

# from indexing: (N, 3, 3) orientation matrices, crystal -> sample
grid = Grid.from_rotation_matrices(R_mats, sigma=np.deg2rad(0.5))
```

:::{media}
:light: odf_levels_light.webp
:dark: odf_levels_dark.webp
:alt: Five square panels: points in a slice of orientation space for four grid levels from 4 degrees to 0.5 degrees, coloured by fitted weight, and the final basis.
:width: 2176
:height: 663

How `reconstruct_odf` builds the basis for Al1050: a thin slice through the fundamental zone (Rodrigues vectors), one panel per level. Points are
orientations and their colour is the fitted weight. Every level halves the spacing, but only around orientations that carry weight, so the count grows
much more slowly than a uniform grid would (at 0.5° that would be about 6 million). `basis_from_odf` keeps the finest level's support. How it Works,
step 3, shows the same in 3D.
:::

:::{placeholder} The bulk-ODF basis step by step
:kind: tutorial

A notebook with `reconstruct_odf` on summed data, `basis_from_odf` with its support threshold and thinning, and the tomographic fit on the result.
:::

:::{media}
:light: bases_light.webp
:dark: bases_dark.webp
:alt: Five orientation maps of the same simulated sample (ground truth and four bases) and, below, maps of each reconstruction's misorientation to the ground truth, with the number of orientations, coefficients, time per iteration and median error.
:width: 1920
:height: 1080

The same data reconstructed with each basis. The uniform grid needs its kernels wide (1.3°) to cover orientation space with 100 260 orientations, and its maps are
about 1° off everywhere. The three bases built for the sample reach about 0.3°, where the remaining errors sit at grain boundaries. The local basis uses 4 % of
the indexed basis's coefficients and is twice as fast.
:::
