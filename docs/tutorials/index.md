# Tutorials

The notebooks of the repository's `examples/` folder, shown with the outputs of a run on one GPU (a 16 GB V100
unless noted). Download them from [examples/](https://github.com/msaca-okse/diffractom/tree/main/examples) to run
them yourself; the simulated ones need only the data in `examples/simulated/`.

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Simulated aluminium: from data to orientation maps
:link: examples/simulated/example_diffractom_pipeline
:link-type: doc

A small simulated s3DXRD scan reconstructed with an orientation grid tailored to the sample and with a uniform
grid, and their inverse pole figure maps. About a minute.
:::

:::{grid-item-card} Deformed aluminium (Al1050): a basis from the bulk ODF
:link: examples/al1050_odf_basis/al1050_odf_basis
:link-type: doc

Measured data from the DanMAX beamline (MAX IV): the integrated rings, the counting gain, the bulk orientation
distribution coarse to fine, and its support as the basis of the reconstruction. The integration script is in the
same folder.
:::

:::{grid-item-card} Al1050: refining the basis from the bulk ODF
:link: examples/al1050_odf_basis/al1050_refinement
:link-type: doc

The orientations and widths of that basis refined with the differentiable forward model, with the refiner's
defaults: on rotation angles held out of the fit, 14 % lower deviance than the same fit with the kernels fixed.
About 9 minutes.
:::

:::{grid-item-card} Poisson data, gain and background
:link: examples/poisson_gain/poisson_gain
:link-type: doc

The counting gain from two recordings of the same scan, a background under the rings, and least squares against
the Poisson loss on rotation angles the fits did not see.
:::

:::{grid-item-card} A basis from indexing, and a local basis
:link: examples/local_basis/local_basis
:link-type: doc

A basis of the orientations found in the sample, then a local basis that keeps in every voxel only the
orientations that matter there: fewer coefficients, the same fit.
:::

:::{grid-item-card} Refining the orientations of a uniform grid
:link: examples/orientation_refinement/orientation_refinement
:link-type: doc

The differentiable forward model moves every kernel of a 4° grid (Gauss-Newton steps on rotations and widths),
scored on held-out angles and against the orientations of the sample.
:::
::::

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

Reconstructions made with diffractom. The colours show, for every voxel, which crystal direction points along the sample's z axis (the rotation axis);
the key is in {doc}`../getting-started/first-reconstruction`. The *basis* is the set of orientations whose kernels describe each voxel's orientation
distribution ({doc}`../user-guide/orientation-bases`); the *error* is the misorientation between a voxel's dominant orientation and the ground truth.

::::{grid} 1
:gutter: 3

:::{grid-item-card} Deformed aluminium, Al1050 (measured)
```{raw} html
<img class="only-light dt-card-img" src="../_static/media/al1050_light.webp" alt="Orientation map of the deformed aluminium slice with lattice cells of selected grains">
<img class="only-dark dt-card-img" src="../_static/media/al1050_dark.webp" alt="Orientation map of the deformed aluminium slice with lattice cells of selected grains">
```
A rod of aluminium 1050 deformed by 15 %, measured at the DanMAX beamline (MAX IV): 151 translations of 10 µm, a full turn in 500 rotation steps,
360 azimuthal bins × 14 rings. Reconstructed on 115 × 115 voxels of 10 µm (the rod is narrower than the scan) with a basis from the bulk ODF,
34 845 orientations; 200 iterations took 4 minutes on one L40S GPU. There is no ground truth for measured data: the map agrees with the one
from point-by-point indexing of the same scan to within 1° in 78 % of the voxels.
Integration and reconstruction notebooks: [basis_adaptive_textom](https://github.com/msaca-okse/basis_adaptive_textom).
:::

:::{grid-item-card} Simulated aluminium, grains with 1° internal spread
```{raw} html
<img class="only-light dt-card-img" src="../_static/media/gallery_sim1_light.webp" alt="Ground truth and reconstruction of a simulated sample, coloured by orientation">
<img class="only-dark dt-card-img" src="../_static/media/gallery_sim1_dark.webp" alt="Ground truth and reconstruction of a simulated sample, coloured by orientation">
```
Simulated diffraction frames of a polycrystal whose grains each spread over about 1° of orientation: 99 × 99 voxels, 360 rotation steps over 180°,
103 translations, 180 × 16 (η, ring). Basis: the 345 orientations found by point-by-point indexing (ImageD11) of the same simulated frames.
Median error 0.22°; 200 iterations in 6 seconds.
Notebooks: [adaptive_basis_simulation](https://github.com/msaca-okse/adaptive_basis_simulation).
:::

:::{grid-item-card} Simulated aluminium, grains with 10° internal spread
```{raw} html
<img class="only-light dt-card-img" src="../_static/media/gallery_sim10_light.webp" alt="Ground truth and reconstruction of a simulated sample with strong orientation spread, coloured by orientation">
<img class="only-dark dt-card-img" src="../_static/media/gallery_sim10_dark.webp" alt="Ground truth and reconstruction of a simulated sample with strong orientation spread, coloured by orientation">
```
The same scan of grains that spread over about 10°, where spots of neighbouring orientations merge. Basis from point-by-point indexing, 3 025
orientations. Median error 0.33°; 200 iterations in 23 seconds.
:::
::::
