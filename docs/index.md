---
html_theme.sidebar_secondary.remove: true
myst:
  html_meta:
    description: "diffractom: GPU reconstruction of crystallographic texture from scanning diffraction and neutron Bragg-edge data."
---

# diffractom

diffractom is a Python library for reconstructing spatially varying crystallographic texture and for grain mapping.
It supports two imaging modalities: scanning diffraction tomography (s3DXRD, HEDM, XRD-CT) and neutron Bragg-edge
imaging with time-of-flight data. Its algorithms build on the work of mumott [1], TexTOM [2], ImageD11 [3], MTEX [4]
and GSAS-II [5].

diffractom is built for large datasets: the heavy computations are written in OpenCL and run on GPUs. It is an
optimization framework: a reconstruction minimizes the misfit between the measured data and the prediction of a
forward model.

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item}
```{media}
:src: acquisition.webp
:alt: Animation: an aluminum rod turns and steps across a pencil beam; the detector shows the measured diffraction pattern at every rotation angle and beam position.
:width: 1280
:height: 640
:eager:

**Scanning 3DXRD.** An Al1050 rod measured at DanMAX (MAX IV), with its detector frames.
```
:::

:::{grid-item}
```{media}
:src: acquisition_bragg_edge.webp
:alt: Animation: neutron pulses pass through a steel rod; the detector sorts the neutrons by arrival time, and the attenuation spectrum of a marked region shows the Bragg edges.
:width: 1920
:height: 960
:eager:

**Neutron Bragg-edge imaging.** A 304L steel rod measured at RADEN (J-PARC). The time of flight gives each neutron's
wavelength, so every detector pixel records a spectrum with Bragg edges.
```
:::
::::

## Where to start

- {doc}`getting-started/install`, then {doc}`getting-started/first-reconstruction`: a scanning-3DXRD fit of the
  example data in the repository, about 6 s on a V100.
- {doc}`how-it-works/index`: the steps from detector frames to an orientation map, on the Al1050 data.
- {doc}`user-guide/index`: the basics (geometry, data preparation, orientation bases, losses, regularizers and
  solvers), then held-out evaluation, refinement, several phases, GPU memory and Bragg-edge imaging.
- {doc}`tutorials/index`: notebooks with measured and simulated data.
- {doc}`api/index`: every public class and function.

## References

1. L. C. Nielsen et al. (2025). mumott: a Python package for the analysis of multi-modal tensor tomography data.
   *J. Appl. Cryst.* 58, 1834–1845. [doi:10.1107/S1600576725007289](https://doi.org/10.1107/S1600576725007289)
2. M. P. K. Frewein et al. (2024). Texture tomography, a versatile framework to study crystalline texture in 3D.
   *IUCrJ* 11, 809–820. [doi:10.1107/S2052252524006547](https://doi.org/10.1107/S2052252524006547)
3. J. Wright. ImageD11. [github.com/FABLE-3DXRD/ImageD11](https://github.com/FABLE-3DXRD/ImageD11)
4. R. Hielscher and H. Schaeben (2008). A novel pole figure inversion method: specification of the MTEX algorithm.
   *J. Appl. Cryst.* 41, 1024–1037. [doi:10.1107/S0021889808030112](https://doi.org/10.1107/S0021889808030112)
5. B. H. Toby and R. B. Von Dreele (2013). GSAS-II: the genesis of a modern open-source all purpose crystallography
   software package. *J. Appl. Cryst.* 46, 544–549.
   [doi:10.1107/S0021889813003531](https://doi.org/10.1107/S0021889813003531)

```{toctree}
:hidden:

getting-started/index
how-it-works/index
user-guide/index
tutorials/index
api/index
about/citing
```
