# First reconstruction

This script fits the simulated example data in the repository. Run it from the repository root; it took 6 s on a
V100.

```{include} ../../README.md
:start-after: <!-- basic-usage:start -->
:end-before: <!-- basic-usage:end -->
```

The script has five parts:

1. The scan geometry, a dictionary ({doc}`../user-guide/configuration` lists every key). Any key can also be
   passed as a keyword argument of the operator, which overrides the dictionary.
2. The material, from lattice parameters (`Material.from_lattice_parameters`) or a CIF file (`Material.from_cif`).
3. The orientation basis ({doc}`../user-guide/orientation-bases`).
4. The forward operator.
5. A loss, optional regularizers and a solver ({doc}`../user-guide/data-terms`).

The solvers keep the reconstruction inside the field of view by default (`support="fov"`): the pixels that the
beam crosses at every angle; for a full rotation, the disk about the rotation axis that stays inside the
translation range. `support=None` turns this off,
and a boolean `(Ny, Nx)` array sets a custom support.

:::{media}
:light: first_result_light.webp
:dark: first_result_dark.webp
:alt: Two orientation maps of the simulated sample, colored by orientation, and two images of one rotation step: the measured ring intensities and the prediction of the fit.
:width: 1920
:height: 660

Left: the orientation map with a uniform grid (orientations 3° apart, 2° kernels). Middle: the map from the
script above. Right: one rotation step of the data and of both predictions. The tailored grid reproduces the
spots; the wide kernels of the uniform grid blur them. The two maps differ by 2° (median). The white specks are
voxels the unregularized fit leaves nearly empty; a `TV` regularizer removes most of them.
:::
