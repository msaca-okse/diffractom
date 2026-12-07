# User guide

## The basics

A reconstruction script describes the scan, the data, the orientations and the fit, one page each
({doc}`../getting-started/first-reconstruction` puts them together):

1. {doc}`geometry`: the scan and its axes, as a dictionary `cfg`.
2. {doc}`preparing-data`: from detector frames to the data array with pyFAI, with weights for missing data and
   the gain.
3. {doc}`orientation-bases`: which orientations the fit may use.
4. {doc}`data-terms`: a loss, optional regularizers and a solver.

## Going further

- {doc}`held-out`: scoring a fit on rotation angles it did not see, and choosing the regularization weight.
- {doc}`refinement`: refining the orientations of the basis, and scale factors of phases or windows.
- {doc}`structure-factors`: ring intensities predicted from a CIF file.
- {doc}`multi-phase`: several phases, and integration windows that hold several reflections.
- {doc}`residual-search`: finding crystals that the basis misses.
- {doc}`memory`: the operator's options, how much fits on one GPU, and how fast an iteration is.
- {doc}`differentiable`: derivatives with respect to orientations, widths and geometry.

## Other modalities

- {doc}`bragg-edge`: texture from time-of-flight neutron transmission.

## Experimental

These parts (`diffractom.experimental`) are being tested; their interface may change between versions.

- {doc}`local-basis`: orientations only in the voxels where they occur, and the hierarchical total variation.
- In the {doc}`API reference <../api/index>` (section Experimental): the orientation of each voxel between the basis
  orientations (`mean_shift_orientations`), least squares in Gram form for small bases (`FISTAGram`), a
  regularization weight from the L-curve (`lcurve_scan`, `lcurve_corner`) and a model of the raw detector counts
  (`RawDetectorModel`, `ListModeSPDHG`, `DetectorRefinement`).

```{toctree}
:hidden:
:caption: The basics

geometry
preparing-data
orientation-bases
data-terms
```

```{toctree}
:hidden:
:caption: Going further

held-out
refinement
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
