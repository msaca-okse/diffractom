# User guide

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Geometry and conventions
:link: conventions
:link-type: doc

Frames, directions, angles and array layouts.
:::

:::{grid-item-card} Configuration and operator options
:link: configuration
:link-type: doc

Every key of `cfg` and the main options of the forward operator.
:::

:::{grid-item-card} Orientation bases
:link: orientation-bases
:link-type: doc

Uniform grids, orientations from indexing, the bulk ODF, a local basis.
:::

:::{grid-item-card} Data terms and solvers
:link: data-terms
:link-type: doc

Poisson likelihood with SPDHG (the default), least squares and Huber with FISTA.
:::

:::{grid-item-card} Subsets of the rotation angles
:link: subsets
:link-type: doc

Operators restricted to a subset of the angles, for stochastic solvers and held-out data.
:::

:::{grid-item-card} Local basis
:link: local-basis
:link-type: doc

Orientations only in the voxels where they occur.
:::

:::{grid-item-card} Ring intensities from structure factors
:link: structure-factors
:link-type: doc

Predict ring intensities instead of normalising every ring.
:::

:::{grid-item-card} GPU memory and speed
:link: memory
:link-type: doc

How the pole-figure matrix is stored, the projectors, streaming from host memory.
:::

:::{grid-item-card} Derivatives of the forward model
:link: differentiable
:link-type: doc

Gradients with respect to orientations, widths and geometry, for refinement.
:::
::::

```{toctree}
:hidden:

conventions
configuration
orientation-bases
data-terms
subsets
local-basis
structure-factors
memory
differentiable
```
