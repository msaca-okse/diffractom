# Get started

diffractom is a Python library. A reconstruction is a short script: describe the scan, the material and an
orientation basis, build the forward operator, and let a solver fit the data.

::::{grid} 1 1 3 3
:gutter: 3

:::{grid-item-card} Install
:link: install
:link-type: doc

Requirements, the conda environment and an editable install.
:::

:::{grid-item-card} First reconstruction
:link: first-reconstruction
:link-type: doc

The five steps of a reconstruction, on the example data in the repository.
:::

:::{grid-item-card} Example notebook
:link: ../tutorials/examples/simulated/example_diffractom_pipeline
:link-type: doc

The same with plots: a tailored and a uniform orientation grid, orientation maps.
:::
::::

```{toctree}
:hidden:

install
first-reconstruction
```
