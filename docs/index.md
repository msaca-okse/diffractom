---
html_theme.sidebar_secondary.remove: true
myst:
  html_meta:
    description: "diffractom: 3D texture reconstruction for diffraction data, on the GPU."
---

# diffractom

```{raw} html
<div class="dt-hero">
  <img class="dt-wordmark only-light" src="_static/logo/wordmark_light.webp" width="900" height="232"
       alt="diffractom: 3D texture reconstruction for diffraction data">
  <img class="dt-wordmark only-dark" src="_static/logo/wordmark_dark.webp" width="900" height="232"
       alt="diffractom: 3D texture reconstruction for diffraction data">
  <p class="dt-lead">diffractom reconstructs the crystallographic texture inside polycrystalline samples from
  diffraction data: for every voxel of a slice, the distribution of crystal orientations. It fits the intensity
  along the diffraction rings rather than individual spots, so it also works where spots overlap and grains
  cannot be indexed one by one. Everything that grows with the problem runs on one GPU (OpenCL).</p>
  <div class="dt-actions">
    <a class="primary" href="getting-started/index.html">Get started</a>
    <a href="how-it-works/index.html">How it works</a>
    <a href="api/index.html">API reference</a>
  </div>
</div>
```

::::{container} dt-carousel
:::{media}
:src: acquisition.webp
:title: Scanning 3DXRD
:alt: Animation: a small aluminium rod turns and steps across a pencil beam; the detector shows the measured diffraction pattern at every rotation angle and beam position.
:width: 1280
:height: 640
:eager:
:class: narrow

A scanning diffraction measurement of an aluminium rod (Al1050, DanMAX at MAX IV), shown with its measured
detector frames. diffractom turns thousands of such frames into an orientation map of the slice.
:::

:::{media}
:src: acquisition_bragg_edge.webp
:title: Bragg-edge imaging
:alt: Animation: neutron pulses from a small source spread into a rainbow on their way, short wavelengths first, pass through a steel rod and stop at the detector; the detector image and the spectrum of a marked 8 × 8 pixel region grow with every pulse; the rod turns by 30 degrees after every three pulses and is then lowered for three open-beam pulses; finally the attenuation, −ln(projection / open beam), of the region shows the Bragg edges.
:width: 1920
:height: 960
:class: narrow

A time-of-flight neutron imaging measurement of a 304L steel rod (RADEN at J-PARC), shown with its measured counts at
0°, 30° and 60°, three of its nine rotation angles (the multiples of 30° and 45° from 0° to 180°). Every pulse lights
the whole field of view, and the detector sorts the neutrons by their arrival time, that is by wavelength; three
pulses are shown per angle, where 70,000 to 93,000 were recorded. The graphs follow the marked 8 × 8 pixels. A
measurement without the sample, the open beam, turns the counts into the attenuation, −ln(projection / open beam), in
which the Bragg edges stand out. diffractom's Bragg-edge operators reconstruct the texture from the attenuation
spectra of all detector pixels.
:::
::::

::::{grid} 1 2 3 3
:gutter: 3
:margin: 4 4 0 0

:::{grid-item-card} Get started
:link: getting-started/index
:link-type: doc

Install diffractom, run a first reconstruction on the example data, and follow the example notebook.
:::

:::{grid-item-card} How it works
:link: how-it-works/index
:link-type: doc

One example pipeline on real data in four steps: measure, reduce, choose an orientation basis, reconstruct.
:::

:::{grid-item-card} User guide
:link: user-guide/index
:link-type: doc

Geometry and conventions, data terms and solvers, orientation bases, ring intensities, GPU memory.
:::

:::{grid-item-card} Tutorials
:link: tutorials/index
:link-type: doc

Notebooks from integrated data to orientation maps.
:::

:::{grid-item-card} API reference
:link: api/index
:link-type: doc

Every operator, solver and helper, generated from the docstrings.
:::

:::{grid-item-card} Citing
:link: about/citing
:link-type: doc

Software DOI, licence and versions.
:::
::::

```{toctree}
:hidden:

getting-started/index
how-it-works/index
user-guide/index
tutorials/index
api/index
about/citing
```
