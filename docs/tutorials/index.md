# Tutorials

Notebooks are shown with the outputs of a run on a GPU; download them from the repository to run them yourself.

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Simulated aluminium: from data to orientation maps
:link: example-pipeline
:link-type: doc

The example notebook of the repository: a small simulated s3DXRD scan reconstructed with an orientation grid
tailored to the sample and with a uniform grid, and their inverse pole figure maps. About a minute on a 16 GB V100.
:::
::::

```{toctree}
:hidden:

example-pipeline
```

:::{placeholder} Deformed aluminium (Al1050), from integration to the orientation map
:kind: tutorial

The real-data pipeline of {doc}`../how-it-works/index`: azimuthal integration of the DanMAX frames, the counting
gain, the bulk-ODF basis and the reconstruction, with the published data set.
:::

:::{placeholder} A basis from point-by-point indexing
:kind: tutorial

ImageD11 orientations as the basis, and the local basis built from the candidates of every voxel.
:::

:::{placeholder} Poisson data, gain and background
:kind: tutorial

The counting gain from the integration, a background under the rings, and held-out angles to check the fit.
:::


## Gallery

::::{grid} 1 1 3 3
:gutter: 3

:::{grid-item-card} Deformed aluminium, Al1050
```{raw} html
<img class="only-light dt-card-img" src="../_static/media/al1050_light.webp" alt="Orientation map of the deformed aluminium slice with lattice cells of selected grains" loading="lazy">
<img class="only-dark dt-card-img" src="../_static/media/al1050_dark.webp" alt="Orientation map of the deformed aluminium slice with lattice cells of selected grains" loading="lazy">
```
Measured at DanMAX (MAX IV): 151 translations of 10 µm, 500 rotation steps, 360 × 14 (η, ring). Basis from the bulk ODF, 34 845 orientations;
115 × 115 voxels. 200 FISTA iterations in 4 minutes on an L40S.
[Notebooks](https://github.com/msaca-okse/basis_adaptive_textom)
:::

:::{grid-item-card} Simulated aluminium, 1° mosaicity
```{raw} html
<img class="only-light dt-card-img" src="../_static/media/gallery_sim1_light.webp" alt="Ground truth and reconstruction of a simulated sample, coloured by orientation" loading="lazy">
<img class="only-dark dt-card-img" src="../_static/media/gallery_sim1_dark.webp" alt="Ground truth and reconstruction of a simulated sample, coloured by orientation" loading="lazy">
```
99 × 99 voxels, 360 rotation steps over 180°, 103 translations, 180 × 16 (η, ring). Basis from point-by-point indexing, 345 orientations. Median error to the
ground truth 0.22°.
[Notebooks](https://github.com/msaca-okse/adaptive_basis_simulation)
:::

:::{grid-item-card} Simulated aluminium, 10° mosaicity
```{raw} html
<img class="only-light dt-card-img" src="../_static/media/gallery_sim10_light.webp" alt="Ground truth and reconstruction of a simulated sample with strong mosaicity, coloured by orientation" loading="lazy">
<img class="only-dark dt-card-img" src="../_static/media/gallery_sim10_dark.webp" alt="Ground truth and reconstruction of a simulated sample with strong mosaicity, coloured by orientation" loading="lazy">
```
The same scan of a sample whose grains spread over 10°. Basis from indexing, 3 025 orientations. Median error to the ground truth 0.33°.
[Notebooks](https://github.com/msaca-okse/adaptive_basis_simulation)
:::
::::
