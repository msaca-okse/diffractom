# First reconstruction

A reconstruction consists of five steps:

1. Describe the scan geometry in a dictionary ({doc}`../user-guide/configuration`).
2. Set up the material, from lattice parameters (`Material.from_lattice_parameters`) or from a CIF file
   (`Material.from_cif`).
3. Build an orientation basis ({doc}`../user-guide/orientation-bases`).
4. Construct the forward operator.
5. Choose a loss, optional regularizers and a solver, and run it ({doc}`../user-guide/data-terms`).

The following runs on the example data from the repository root:

```{include} ../../README.md
:start-after: <!-- basic-usage:start -->
:end-before: <!-- basic-usage:end -->
```

{doc}`../user-guide/configuration` lists every key of `cfg`. Any key can also be passed as a keyword argument of
the operator, which overrides the dictionary.

The solvers constrain the reconstruction to the field of view by default (`support="fov"`: the pixels whose
centre projects onto the detector at every angle, i.e. the disk r <= My/2 - |cor_offset| for a full rotation).
This assumes that the sample stays in the beam during the scan. `support=None` disables the constraint, and an
`(Ny, Nx)` boolean array gives a custom support.

:::{media}
:light: first_result_light.webp
:dark: first_result_dark.webp
:alt: Two orientation maps of the simulated sample, coloured by orientation, and two images of one rotation step: the measured ring intensities and the prediction of the fit.
:width: 1920
:height: 660

Left and middle: for every voxel the orientation with the largest coefficient, coloured by the crystal direction along the rotation axis z
(perpendicular to the slice), for a uniform grid (orientations 3° apart with 2° kernels: `OrientationSet.random_fundamental_zone(50000, "cubic",
np.deg2rad(2.0), seed=0).prune(3.0, target=15000)` in place of the tailored grid) and for the script above, whose tailored grid holds orientations
close to those of the simulated grains (the kind of prior knowledge that indexing gives, so the best case); voxels with little intensity are blank. The example has no ground-truth map: the two maps show the same grains and differ by 2° in orientation (median), about what a grid
3° apart allows. Right: one rotation step of the data (103 translations across the 99-voxel slice, against the azimuth) and both predictions, on the same
square-root colour scale. The uniform grid's wide kernels blur the spots and add weak ones that are not in the data; the tailored grid reproduces the
spots. The white specks in the tailored map are voxels that the unregularized fit leaves nearly empty (a `TV` regularizer removes most, {doc}`../user-guide/subsets`).
Comparisons with a ground truth are in {doc}`../user-guide/orientation-bases` and the {doc}`../tutorials/index` gallery. The script took 6 s on a V100.
:::
