# User guide

## Setting up a reconstruction

- {doc}`conventions`: axes, angles, the crystal frame and array layouts.
- {doc}`configuration`: every key of `cfg` and the options of the forward operator.
- {doc}`preparing-data`: from detector frames to ring intensities.
- {doc}`orientation-bases`: uniform grids, orientations from indexing, a basis from the bulk texture.

## Fitting

- {doc}`data-terms`: the Poisson loss with SPDHG, least squares and Huber with FISTA, L1 and TV, OSEM.
- {doc}`subsets`: stochastic solvers over subsets of the rotation angles.
- {doc}`held-out`: scoring a fit on rotation angles it did not see, scale factors, orientation refinement.

## Larger and harder problems

- {doc}`structure-factors`: ring intensities predicted from a CIF file.
- {doc}`multi-phase`: several phases, and integration windows that hold several reflections.
- {doc}`residual-search`: finding crystals that the basis misses.
- {doc}`memory`: how much fits on one GPU and how fast an iteration is.
- {doc}`differentiable`: derivatives with respect to orientations, widths and geometry.

## Other modalities

- {doc}`bragg-edge`: texture from time-of-flight neutron transmission.

## Experimental

The interface of these parts (`diffractom.experimental`) may change between versions.

- {doc}`local-basis`: orientations only in the voxels where they occur.
- In the {doc}`API reference <../api/index>` (section Experimental): the orientation of each voxel between the basis
  orientations (`mean_shift_orientations`), least squares with FISTA in Gram form for small bases (`FISTAGram`),
  a regularization weight from the L-curve (`lcurve_scan`, `lcurve_corner`) and a model of the raw detector counts
  (`RawDetectorModel`, `ListModeSPDHG`, `DetectorRefinement`).

```{toctree}
:hidden:
:caption: Setting up

conventions
configuration
preparing-data
orientation-bases
```

```{toctree}
:hidden:
:caption: Fitting

data-terms
subsets
held-out
```

```{toctree}
:hidden:
:caption: Larger and harder problems

structure-factors
multi-phase
residual-search
memory
differentiable
```

```{toctree}
:hidden:
:caption: Other modalities

bragg-edge
```

```{toctree}
:hidden:
:caption: Experimental

local-basis
```
