# Tutorials

Notebooks from the repository's
[examples/](https://github.com/msaca-okse/diffractom/tree/main/examples) folder, shown with the outputs of a run
on one GPU (a 16 GB V100 unless noted). The simulated ones need only the data in `examples/simulated/`.

| Notebook | What it shows | Run time |
|---|---|---|
| {doc}`Simulated aluminum <examples/simulated/example_diffractom_pipeline>` | A tailored and a uniform orientation grid on the same simulated scan; orientation maps | about 1 min |
| {doc}`Al1050: a basis from the bulk ODF <examples/al1050_odf_basis/al1050_odf_basis>` | Measured DanMAX data: integrated rings, counting gain, bulk ODF from coarse to fine, reconstruction | |
| {doc}`Al1050: refining the basis <examples/al1050_odf_basis/al1050_refinement>` | Orientations and widths refined with the differentiable model: 14 % lower held-out deviance than with fixed kernels | about 9 min |
| {doc}`Poisson data, gain and background <examples/poisson_gain/poisson_gain>` | Counting gain from repeated translations, a background under the rings, least squares against Poisson on held-out angles | |
| {doc}`Indexed and local bases <examples/local_basis/local_basis>` | A basis from indexing, then a local basis: fewer coefficients, the same fit | |
| {doc}`Refining a uniform grid <examples/orientation_refinement/orientation_refinement>` | Gauss-Newton steps on every kernel of a 4° grid, scored on held-out angles and against the true orientations | |

```{toctree}
:hidden:

examples/simulated/example_diffractom_pipeline
examples/al1050_odf_basis/al1050_odf_basis
examples/al1050_odf_basis/al1050_refinement
examples/poisson_gain/poisson_gain
examples/local_basis/local_basis
examples/orientation_refinement/orientation_refinement
```

## Gallery

Colors: the crystal direction along the rotation axis z in every voxel. *Error*: misorientation between the
dominant orientation of a voxel and the ground truth.

### Al1050, deformed 15 % (measured)

:::{media}
:light: al1050_odfs_light.webp
:dark: al1050_odfs_dark.webp
:alt: Orientation map of the deformed aluminum slice with lattice cells of selected grains.
:width: 1056
:height: 660
:class: narrow

DanMAX (MAX IV): 151 translations of 10 µm, 500 rotation steps over 360°, 14 rings. 115 × 115 voxels, a bulk-ODF
basis of 34 845 orientations; 100 SPDHG epochs with the Poisson loss in 39 min on one V100. The dominant
orientation of 68 % of the voxels lies within 1° of the reconstruction on a basis from indexing (median 0.67°).
:::

### Simulated aluminum, grains with 1° spread

:::{media}
:light: gallery_sim1_light.webp
:dark: gallery_sim1_dark.webp
:alt: Ground truth and reconstruction of a simulated sample, colored by orientation.
:width: 1200
:height: 637

99 × 99 voxels, 360 rotation steps over 180°, 103 translations. Basis: 345 orientations from point-by-point
indexing (ImageD11). Median error 0.22°; 200 iterations in 6 s.
:::

### Simulated aluminum, grains with 10° spread

:::{media}
:light: gallery_sim10_light.webp
:dark: gallery_sim10_dark.webp
:alt: Ground truth and reconstruction of a simulated sample with a strong orientation spread, colored by orientation.
:width: 1200
:height: 637

The same scan, where spots of neighboring orientations merge. Basis from indexing, 3 025 orientations. Median
error 0.33°; 200 iterations in 23 s.
:::
