# Orientation bases

The orientation distribution of every voxel is a non-negative sum of Gaussian kernels centred on a set of
orientations, the basis. Its choice sets the resolution in orientation space, the number of unknowns
(K × Ny × Nx) and the cost of every iteration.

- **Uniform** (`OrientationSet.random_fundamental_zone`, pruned to a spacing with `prune`; or
  `odf_basis.uniform_fundamental_zone`): needs no prior knowledge; K grows with the inverse cube of the spacing.
- **From indexing** (`OrientationSet.from_matrices`): the orientations of point-by-point indexing (e.g. ImageD11),
  kernels of a fraction of a degree. Far fewer orientations and sharper maps where indexing works.
- **From the bulk ODF** (`diffractom.odf_basis.reconstruct_odf`, `basis_from_odf`): the data summed
  over all translations, fitted on a uniform grid and refined level by level around the orientations that carry
  weight; the support of the finest level is the basis. Needs no indexing ({doc}`../how-it-works/index`, step 3).
  The cubochoric start grid needs orix (`pip install ".[odf]"`).
- **Local basis** (`LocalSinglePhaseForwardOperator`, `LocalSupport`): each orientation only in the voxels where
  it can occur, e.g. where indexing found it ({doc}`local-basis`).

```python
import numpy as np
from diffractom import OrientationSet

# uniform: random orientations in the fundamental zone, thinned to about 15 000 nodes 3 degrees apart
grid = OrientationSet.random_fundamental_zone(50000, "cubic", np.deg2rad(2.0), seed=0)
grid = grid.prune(3.0, target=15000)

# from indexing: (N, 3, 3) orientation matrices, crystal -> sample
grid = OrientationSet.from_matrices(R_mats, np.deg2rad(0.5))
```

:::{media}
:light: odf_levels_light.webp
:dark: odf_levels_dark.webp
:alt: Five square panels: points in a slice of orientation space for four grid levels from 4 degrees to 0.5 degrees, coloured by fitted weight, and the final basis.
:width: 2176
:height: 663

How `reconstruct_odf` builds the basis for Al1050, from the measured data summed over all translations: a thin slice through the fundamental zone
(Rodrigues vectors), one panel per level; colour is the fitted weight, and the counts are for the whole zone. Every level halves the spacing, but only
around orientations that carry weight: the finest level has 1.6 million orientations where a uniform 0.5° grid would have about 6 million, and the basis
keeps 34 845 of them (`basis_from_odf`: above 3 % of the maximum, thinned to 0.4°). The coarsest panel shows a thicker slice so that its sparse points are
visible. How it Works, step 3, shows the same in 3D.
:::

## The bulk-ODF basis step by step

Summed over the translations, the data no longer depend on where in the slice an orientation is: they are a bulk
(powder-like) measurement of the orientation distribution of the whole slice. `reconstruct_odf` fits it on a
single voxel, level by level: a uniform grid of the fundamental zone first, then every level halves the spacing
around the strongest orientations that hold `keep_mass` of the weight. `basis_from_odf` keeps the orientations of
the finest level above `rel` times the maximum, thinned to `min_distance_deg`, and they become the basis of the
tomography:

```python
from diffractom import OrientationSet, Poisson, SinglePhaseForwardOperator, SPDHG
from diffractom.odf_basis import basis_from_odf, reconstruct_odf

odf_levels = reconstruct_odf(cfg, mat, b, weights=weights, spacing_deg=4.0, levels=3, sigma_factor=0.6,
                             niter_first=50, niter_between=50, niter=60, keep_mass=0.99)
basis = basis_from_odf(odf_levels[-1], mat, rel=0.03, min_distance_deg=0.4)     # rotation matrices (K, 3, 3)
grid = OrientationSet.from_matrices(basis, np.deg2rad(0.6))
op = SinglePhaseForwardOperator(cfg=cfg, material=mat, grid=grid, max_gb=4.0, normalized=True,
                                reserve_coefficient_arrays=0)
x = SPDHG(op, Poisson(b, gain=gain, weights=weights), subsets=8).run(30)
```

The {doc}`Al1050 tutorial <../tutorials/examples/al1050_odf_basis/al1050_odf_basis>` runs these steps on
measured data, with the timings and the maps.

:::{media}
:light: bases_light.webp
:dark: bases_dark.webp
:alt: Five orientation maps of the same simulated sample (ground truth and four bases) and, below, maps of each reconstruction's misorientation to the ground truth, with the number of orientations, coefficients, time per iteration and median error.
:width: 1920
:height: 1080

The same simulated data reconstructed with each basis (cubic symmetry; a coefficient is one orientation's weight in one voxel). The uniform grid needs
wide kernels (1.3°) to cover orientation space with 100 260 orientations, and its maps are about 1° off everywhere. The three bases built for the sample
use 0.4° kernels and reach about 0.3°; their remaining errors sit at grain boundaries, and the bulk-ODF basis misses a few orientations entirely (dark
patches inside grains). White: voxels without any orientation. The local basis uses 4 % of the indexed basis's coefficients and is twice as fast.
:::
