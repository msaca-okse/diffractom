# How it works

{.dt-lead}
The animations on this page follow one example pipeline on real data: a deformed aluminium rod (Al1050, 15 %
deformation) measured at the DanMAX beamline of MAX IV. Each step can be done in other ways; the library provides
the building blocks.

## <span class="dt-step-number">1</span>Measure

A pencil beam crosses one slice of the sample. At every rotation angle ω the sample is translated across the beam
(translation y), and each detector frame records the diffraction of all voxels along the beam.

:::{media}
:src: acquisition.webp
:alt: Animation: a small aluminium rod turns and steps across a pencil beam; the detector shows the measured diffraction pattern at every rotation angle and beam position.
:width: 1280
:height: 640

The rod turns and steps across the pencil beam; the detector shows measured frames of the Al1050 scan. The texture
inside the slice is what the reconstruction has to find.
:::

```{raw} html
<div class="dt-widget" data-widget="scan-explorer" data-mode="scan"></div>
```

Move the rotation and the translation: a voxel of the slice is measured whenever the beam passes through it. Every
frame therefore mixes all voxels on one line, and every voxel appears in the data along a sine curve. The directions and
axes behind this picture are in {doc}`../user-guide/conventions`.

## <span class="dt-step-number">2</span>Reduce

Each frame is integrated over azimuthal bins η of every diffraction ring: one intensity per rotation angle ω,
translation y, azimuth η and ring. These ring intensities are the data diffractom fits, an array of shape
`(N_Omega, My, N_eta, N_rings)`, passed as `(N_Omega, My, N_eta * N_rings)`.

:::{media}
:light: unroll_light.webp
:dark: unroll_dark.webp
:alt: Animation: a detector image unrolls into azimuth and scattering angle, and each ring window becomes one band of intensities along the azimuth.
:width: 900
:height: 450
:class: narrow

A detector frame of the scan unrolled into azimuth η and scattering angle 2θ; every ring window becomes one band
of intensities along η.
:::

:::{placeholder} Preparing your own data
:kind: text

Integration with pyFAI, sorting by translation and rotation, missing segments (detector gaps, beamstop, segments
partly off the detector), ring normalisation and the counting gain. Will live in the user guide, with the
integration notebook of the Al1050 data as the worked example.
:::

## <span class="dt-step-number">3</span>Choose an orientation basis

The orientation distribution of each voxel is a non-negative sum of narrow Gaussian kernels centred on a set of
orientations, the basis. Here the set comes from the bulk texture: the data summed over all translations are
fitted on a uniform grid of the fundamental zone, refined level by level around the orientations that carry
weight, and the orientations present at the finest level form the basis. A uniform grid, the orientations found by
point-by-point indexing, or a local basis per voxel work as well ({doc}`../user-guide/orientation-bases`).

:::{media}
:light: odf_basis_light.webp
:dark: odf_basis_dark.webp
:alt: Animation: the bulk orientation distribution in the Rodrigues fundamental zone, from a uniform grid to the few regions where the sample's orientations lie.
:width: 1280
:height: 640

Every orientation of every level as a point in the Rodrigues fundamental zone of the cubic group; brightness is
its fitted weight. The fit starts from a uniform 4° grid (11 935 orientations, all equal) and is refined only
around orientations with weight: 46 091 at 2°, 226 230 at 1°, 1.59 million at 0.5°. The basis is the support of
the finest level above 3 % of its maximum, thinned to 0.4°: 34 845 orientations.
:::

## <span class="dt-step-number">4</span>Reconstruct

A forward operator predicts every measurement from the coefficients. A pole-figure transform gives, for every
kernel, the intensity it diffracts into each (ω, η, ring) bin, and a parallel-beam projection sums the voxels
along the beam at every translation. A solver then fits non-negative coefficients to the data: by default the
Poisson likelihood of the detected photons, minimised by stochastic primal-dual iterations over subsets of the
rotation angles ({doc}`../user-guide/data-terms`).

:::{media}
:src: fitting.webp
:alt: Animation of 200 FISTA iterations: the rod with the orientation map of the measured slice, the map in 2D, and the predicted against the measured data of one ring at one beam position.
:width: 1600
:height: 640

200 FISTA iterations (Huber data term) with the 34 845 orientations of step 3, shown faster towards the end:
the rod with the orientation map of the slice inside, the map, and the predicted against the measured
intensities of ring 111 (η against ω) at the central beam position.
:::

```{raw} html
<div class="dt-widget" data-widget="forward-model"></div>
```

Try the sliders. At every rotation angle the prediction is a product of two factors: the pole-figure factor depends on the orientation (and on where
the detector looks), the projection factor on where in the slice that orientation sits. The operators use exactly this split, so the
two factors are computed and stored separately.

Terms used in the figure: a *ring* is the diffraction from one family of lattice planes {hkl}, at its scattering angle 2θ; a *pole* is the normal of
one of those planes in a crystal of the given orientation; a *kernel* (or basis function) is a narrow Gaussian distribution of orientations around one
orientation of the basis, of width σ; x[k] is the image of how much of orientation k each voxel contains.

## The result

:::{media}
:light: al1050_light.webp
:dark: al1050_dark.webp
:alt: Al1050 deformed 15 %: orientation map of the reconstructed slice with the lattice orientations of selected grains.
:width: 1056
:height: 660
:class: narrow

The reconstructed slice: inverse pole figure colours of the dominant orientation in every voxel, with the
lattice orientation of selected grains.
:::

The scan has 151 translations of 10 µm and a full turn in 3000 frames (binned to 500 rotation steps), integrated
into 360 azimuthal bins of every ring. The slice is reconstructed on 115 × 115 voxels. The bulk ODF (4 levels
from 4° to 0.5°) took 26.5 minutes, and 200 FISTA iterations with the 34 845 orientations took 4 minutes on one
NVIDIA L40S. The integration and reconstruction notebooks are in
[basis_adaptive_textom](https://github.com/msaca-okse/basis_adaptive_textom) (this pipeline on its `odf-basis`
branch, the one with a basis from point-by-point indexing on `main`); simulated samples with ground truth are in
[adaptive_basis_simulation](https://github.com/msaca-okse/adaptive_basis_simulation).
