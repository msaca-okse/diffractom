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

:::{placeholder} The bulk-ODF basis step by step
:kind: tutorial

`reconstruct_odf` on summed data, the levels it refines, `basis_from_odf` with its support threshold and thinning,
and the tomographic fit on the result; the Al1050 numbers of {doc}`../how-it-works/index` as the worked example.
:::

:::{placeholder} The bases compared
:kind: figure

The same simulated sample reconstructed with a uniform grid, the indexed orientations, the bulk-ODF basis and a
local basis: orientation maps side by side, the number of orientations, the time per iteration and the
misorientation to the ground truth.
:::
