# Derivatives of the forward model

`diffractom.differentiable` holds the derivatives of the forward model with respect to its continuous parameters:
the orientations and widths of the basis kernels, the Bragg angles, the azimuth zero, the tilt of the rotation
axis, the center of rotation and per-angle shifts, plus absorption and lattice parameters through separate
operators. They make it possible to refine parameters that are fixed in an ordinary reconstruction. The float64
`ReferenceModel` implements the model with analytic derivatives; `PFGradient` and `ProjGradient` compute the same
on the GPU, and `set_pf_parameters` / `set_geometry` rebuild an operator at new parameter values.

The rest of this page describes the model, which parameters have derivatives, how they are computed, and how they
were checked.

:::{media}
:light: refine_light.webp
:dark: refine_dark.webp
:alt: Animation of eight refinement steps: three diffraction spots (color) with the predicted spots as contours, which move onto the spots and shrink as the orientation and kernel width are refined; below, the angle error, kernel width and misfit fall.
:width: 1280
:height: 640

Eight refinement steps on a noise-free single crystal: predicted spots (contours) move onto the measured ones
(color) as the orientation and the kernel width σ are refined. The start is 0.45° off with σ = 0.4°; the true
spread is 0.15°. On a simulated sample with 1° mosaicity, these steps alternated with the solver lowered the
median misorientation from 0.22° to 0.10°.
:::

Worked example: {doc}`../tutorials/examples/orientation_refinement/orientation_refinement` refines a uniform 4° grid on the simulated example
(Gauss-Newton steps on every kernel's rotation and width, alternating with SPDHG epochs) and scores it on held-out
angles and against the orientations of the sample. `OrientationRefiner` is described in {doc}`refinement`.

## 1. The model

```{include} ../differentiable_model.md
:start-after: "## 1. The model"
```
