# Get started

A reconstruction with diffractom is a short Python script: describe the scan, the material and a set of
orientations, build the forward operator, and let a solver fit the data.

1. {doc}`install`: the conda environment, OpenCL, and a check that the GPU works ({doc}`cpu`: without a GPU).
2. {doc}`first-reconstruction`: a fit of the simulated example data in the repository.
3. {doc}`The example notebook <../tutorials/examples/simulated/example_diffractom_pipeline>`: the same fit with
   plots, and with a uniform orientation grid instead of a tailored one.

```{toctree}
:hidden:

install
cpu
first-reconstruction
```
