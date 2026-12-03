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

:::{grid-item-card} Preparing your data
:link: preparing-data
:link-type: doc

From detector frames to ring intensities: integration, sorting, missing segments, the counting gain.
:::

:::{grid-item-card} Orientation bases
:link: orientation-bases
:link-type: doc

Uniform grids, orientations from indexing, the bulk ODF, a local basis.
:::

:::{grid-item-card} Losses, regularizers and solvers
:link: data-terms
:link-type: doc

The Poisson loss with SPDHG (recommended), least squares and Huber with FISTA, L1 and TV, OSEM.
:::

:::{grid-item-card} Subsets of the rotation angles
:link: subsets
:link-type: doc

Operators restricted to a subset of the angles, for stochastic solvers and held-out data.
:::

:::{grid-item-card} Held-out evaluation and refinement
:link: held-out
:link-type: doc

Scoring fits on angles they did not see; scale factors; Gauss-Newton steps on the orientations.
:::

:::{grid-item-card} Local basis
:link: local-basis
:link-type: doc

Orientations only in the voxels where they occur.
:::

:::{grid-item-card} Ring intensities from structure factors
:link: structure-factors
:link-type: doc

Predict ring intensities instead of normalizing every ring.
:::

:::{grid-item-card} Several phases and integration windows
:link: multi-phase
:link-type: doc

One operator per phase, summed; windows with several reflections; window fractions with parallax.
:::

:::{grid-item-card} Searching the residual
:link: residual-search
:link-type: doc

Finding crystals that the basis misses, with a score test on the residual of a fit.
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
preparing-data
orientation-bases
data-terms
subsets
held-out
local-basis
structure-factors
multi-phase
residual-search
memory
differentiable
```
