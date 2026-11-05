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

:::{placeholder} Gallery of results
:kind: figure

Reconstructions made with diffractom, each with its data set, basis and run time, linked to the notebooks that
made them.
:::
