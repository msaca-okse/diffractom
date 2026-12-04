# How it works

This page follows one scanning-3DXRD reconstruction from measurement to orientation map: an aluminum rod
(Al1050, deformed 15 %) measured at DanMAX, MAX IV. Bragg-edge data use their own operator
({doc}`../user-guide/bragg-edge`) but the same solvers and orientation bases.

In tomography terms: the unknown is one image x[k] per orientation k of a fixed set (the *basis*). Each image is
projected by an ordinary parallel-beam projection S, and multiplied by a known *pole-figure factor* PF that says
where on the detector orientation k diffracts at rotation angle ω:

$$
d(\omega, y, \eta, \text{ring}) = \sum_k \mathrm{PF}_k(\omega, \eta, \text{ring}) \; S\{x[k]\}(\omega, y)
$$

The reconstruction finds non-negative images x[k] that make d match the measured data.

Terms: a *ring* is the diffraction from one family of lattice planes {hkl}, at scattering angle 2θ; η is the
azimuth on the detector ring; a *pole* is the normal of one of those planes in a crystal; a *kernel* is a
Gaussian spread of orientations, of width σ, around one orientation of the basis; the *ODF* (orientation
distribution function) is the share of each orientation.

## 1. Measure

A pencil beam crosses one slice of the sample. At every rotation angle ω the sample is translated across the beam
(translation y), and each detector frame records the diffraction of all voxels along the beam.

:::{media}
:src: acquisition.webp
:alt: Animation: a small aluminum rod turns and steps across a pencil beam; the detector shows the measured diffraction pattern at every rotation angle and beam position.
:width: 1280
:height: 640

The rod turns and steps across the pencil beam; the detector shows measured frames of the scan.
:::

```{raw} html
<div class="dt-widget" data-widget="scan-explorer" data-mode="scan"></div>
```

A voxel is measured whenever the beam passes through it, so every frame mixes all voxels on one line, and every
voxel traces a sine curve in the data. Move the sliders to see this. The axes and angles are defined in
{doc}`../user-guide/conventions`.

## 2. Reduce

Each frame is integrated over azimuthal bins η of every diffraction ring. The result, one intensity per rotation
angle ω, translation y, azimuth η and ring, is the data that diffractom fits: an array of shape
`(N_Omega, My, N_eta, N_rings)`, passed as `(N_Omega, My, N_eta * N_rings)`.

:::{media}
:light: unroll_light.webp
:dark: unroll_dark.webp
:alt: Animation: a detector image unrolls into azimuth and scattering angle, and each ring window becomes one band of intensities along the azimuth.
:width: 900
:height: 450
:class: narrow

A detector frame unrolled into azimuth η and scattering angle 2θ. Each ring window becomes one band of
intensities along η.
:::

{doc}`../user-guide/preparing-data` covers this step for your own scan.

## 3. Choose an orientation basis

The orientation distribution of each voxel is a non-negative sum of narrow Gaussian kernels centered on a set of
orientations, the basis. Here the basis comes from the bulk texture. Summed over all translations, the data are a
powder-like measurement of the whole slice. diffractom fits them on a uniform grid of orientations, refines the
grid around the orientations that carry weight, and keeps the orientations of the finest level. Other choices
(a uniform grid, orientations from indexing, a local basis per voxel) are in
{doc}`../user-guide/orientation-bases`.

:::{media}
:light: odf_basis_light.webp
:dark: odf_basis_dark.webp
:alt: Animation: the bulk orientation distribution in the Rodrigues fundamental zone, from a uniform grid to the few regions where the sample's orientations lie.
:width: 1280
:height: 640

The orientations of each level in the Rodrigues fundamental zone; brightness is the fitted weight. From a
uniform 4° grid (11 935 orientations) to 1.59 million at 0.5°, refined only where there is weight. The basis
keeps 34 845 of them.
:::

## 4. Reconstruct

The forward operator predicts every measurement from the coefficients in two factors. A pole-figure factor gives
the intensity each kernel diffracts into each (ω, η, ring) bin; a parallel-beam projection sums the voxels along
the beam at every translation. A solver fits non-negative coefficients to the data, by default by minimizing the
Poisson loss with SPDHG ({doc}`../user-guide/data-terms`).

:::{media}
:src: fitting.webp
:alt: Animation of 200 FISTA iterations: the rod with the orientation map of the measured slice, the map in 2D, and the predicted against the measured data of one ring at one beam position.
:width: 1600
:height: 640

200 FISTA iterations (Huber loss; this run predates the Poisson default) with the basis of
step 3: the orientation map, and the predicted and measured intensity of ring 111 at the central beam position.
:::

```{raw} html
<div class="dt-widget" data-widget="forward-model"></div>
```

The pole-figure factor depends only on the orientation, the projection only on where in the slice the orientation
sits. The operators store the two factors separately, which keeps the memory at the size of the two factors
rather than their product. The widget uses a small toy geometry, not the Al1050 scan.

## The result

:::{media}
:light: al1050_light.webp
:dark: al1050_dark.webp
:alt: Al1050 deformed 15 %: orientation map of the reconstructed slice with the lattice orientations of selected grains.
:width: 1056
:height: 660
:class: narrow

The dominant orientation of every voxel (inverse pole figure colors), with the lattice orientation of
selected grains.
:::

| Step | Size or time |
|---|---|
| Scan | 151 translations of 10 µm, 3000 frames over 360° (binned to 500), 360 azimuthal bins |
| Reconstruction | 115 × 115 voxels of 10 µm (the rod is narrower than the scan), 34 845 orientations |
| Bulk ODF, 4 levels from 4° to 0.5° | 26.5 min on one L40S |
| 200 FISTA iterations | 4 min on one L40S |

The {doc}`Al1050 tutorial <../tutorials/examples/al1050_odf_basis/al1050_odf_basis>` runs these steps with the
data reduction scripts in `examples/al1050_odf_basis`.
