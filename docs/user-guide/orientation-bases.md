# Orientation bases

The orientation distribution of every voxel is a non-negative sum of Gaussian kernels centered on a set of
orientations, the basis. Its choice sets the resolution in orientation space, the number of unknowns
(K × Ny × Nx) and the cost of every iteration. A uniform grid works for any sample, at a coarser orientation
resolution; start with it. Orientations from indexing, or a basis from the bulk ODF (the orientation distribution
of the whole slice), are finer and need fewer orientations: use them when the orientations cluster (few grains, or
a sharp texture).

The crystal symmetry is named by its crystal system: `"cubic"`, `"hexagonal"`, `"trigonal"`, `"tetragonal"`,
`"orthorhombic"`, `"monoclinic"` or `"triclinic"` (as in `Material.from_lattice_parameters(crystal_system=...)`).

The kernel width `sigma` (radians) is the standard deviation of each kernel's Gaussian. On a uniform grid, use about
0.5–0.7 times the grid spacing, so that neighboring kernels overlap (4° grid: 2°); for orientations from indexing,
about the orientation spread inside a grain (a fraction of a degree).

- **Uniform** (`OrientationSet.uniform(resolution_deg, symmetry, sigma)`): an even grid over the fundamental zone
  (the orientations that are distinct under the crystal symmetry); needs orix, which `pip install ".[examples]"`
  or `".[odf]"` installs. Every orientation lies within about `resolution_deg` of a grid point.
  Needs no prior knowledge; K grows with the inverse cube of the resolution (cubic: 11 935 orientations at 4°,
  30 443 at 3°). The examples use `OrientationSet.random_fundamental_zone` followed by `prune` instead, a random
  grid with a set spacing that needs no orix; either works.
- **From indexing** (`OrientationSet.from_matrices`): the orientations of point-by-point indexing (e.g. ImageD11),
  kernels of a fraction of a degree. Far fewer orientations and sharper maps where indexing works.
- **From the bulk ODF** (`diffractom.odf_basis.reconstruct_odf`, `basis_from_odf`): the data summed
  over all translations, fitted on a uniform grid and refined level by level around the orientations that carry
  weight; the support of the finest level is the basis. Needs no indexing (figure below; the
  {doc}`Al1050 tutorial <../tutorials/examples/al1050_odf_basis/al1050_odf_basis>`).
  The start grid needs orix.

```python
import numpy as np
from diffractom import OrientationSet

# uniform: an even grid of the cubic fundamental zone, every orientation
# within 4 degrees of a grid point (11 935 orientations); spacing in
# degrees, kernel width sigma in radians
grid = OrientationSet.uniform(4.0, "cubic", np.deg2rad(2.0))

# from indexing: (N, 3, 3) orientation matrices, crystal -> sample
grid = OrientationSet.from_matrices(R_mats, np.deg2rad(0.5))
```

:::{media}
:light: odf_levels_light.webp
:dark: odf_levels_dark.webp
:alt: Five square panels: points in a slice of orientation space for four grid levels from 4 degrees to 0.5 degrees, colored by fitted weight, and the final basis.
:width: 2176
:height: 663

How `reconstruct_odf` builds the Al1050 basis: a thin slice through the fundamental zone at four levels from 4°
to 0.5°, and the basis; color is the fitted weight. Each level halves the spacing only around orientations with
weight: 1.6 million orientations at 0.5°, where a uniform grid would have about 6 million. The basis keeps
34 845 of them (`basis_from_odf`: above 3 % of the maximum, thinned to 0.4°).
:::

## The bulk-ODF basis step by step

Summed over the translations, the data no longer depend on where in the slice an orientation is: they are a bulk
(powder-like) measurement of the orientation distribution of the whole slice. `reconstruct_odf` fits it on a
single voxel, level by level: a uniform grid of the fundamental zone first, then every level halves the spacing
around the strongest orientations that hold `keep_mass` of the weight. `basis_from_odf` keeps the orientations of
the finest level above `rel` times the maximum, thinned to `min_distance_deg`, and they become the basis of the
tomography:

```python
from diffractom import (OrientationSet, Poisson, SPDHG,
                        SinglePhaseForwardOperator)
from diffractom.odf_basis import basis_from_odf, reconstruct_odf

# grid levels 4°, 2°, 1° and 0.5° (the figure); iterations per level: see the docstring
odf_levels = reconstruct_odf(cfg, mat, b, weights=weights, spacing_deg=4.0, levels=4)
# rotation matrices (K, 3, 3)
basis = basis_from_odf(odf_levels[-1], mat, rel=0.03, min_distance_deg=0.4)
grid = OrientationSet.from_matrices(basis, np.deg2rad(0.4))
op = SinglePhaseForwardOperator(cfg=cfg, material=mat, grid=grid, normalized=True)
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

One simulated dataset reconstructed with four bases. The uniform grid (100 260 orientations) needs 1.3° kernels
and is about 1° off everywhere. The three bases built for the sample use 0.4° kernels and reach about 0.3°; their
errors sit at grain boundaries. The bulk-ODF basis misses a few orientations (dark patches inside grains). The
experimental local basis ({doc}`local-basis`) needs 4 % of the coefficients of the indexed basis and is twice as
fast as it.
:::
