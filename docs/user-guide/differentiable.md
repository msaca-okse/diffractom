# Derivatives of the forward model

`diffractom.differentiable` holds the derivatives of the forward model with respect to its continuous parameters:
the orientations and widths of the basis kernels, the Bragg angles, the azimuth zero, the tilt of the rotation
axis, the centre of rotation and per-angle shifts, plus absorption and lattice parameters through separate
operators. They make it possible to refine parameters that are fixed in an ordinary reconstruction. The float64
`ReferenceModel` implements the model with analytic derivatives; `PFGradient` and `ProjGradient` compute the same
on the GPU, and `set_pf_parameters` / `set_geometry` rebuild an operator at new parameter values.

The notes below are the design document of the module: the model, what can be differentiated, how, and how it was
checked.

:::{media}
:light: refine_light.webp
:dark: refine_dark.webp
:alt: Animation of eight refinement steps: three diffraction spots (colour) with the predicted spots as contours, which move onto the spots and shrink as the orientation and kernel width are refined; below, the angle error, kernel width and misfit fall.
:width: 1280
:height: 640

A synthetic, noise-free single crystal, with one spot of each of three rings (panels centred on the true spot at (ω₀, η₀)). The kernel width σ is the
orientation spread of the basis function. The start is 0.45° off with σ = 0.4°, where the true spread is 0.15°. Each step uses the derivatives of the
forward model with respect to the three rotation angles and σ. In a full reconstruction these steps alternate with the solver: on the simulated sample
with 1° mosaicity (about 7 500 voxels) the median misorientation to the ground truth fell from 0.22° to 0.10°.
:::

:::{placeholder} Refining orientations, a worked example
:kind: tutorial

A notebook with the whole loop on a simulated sample: a reconstruction, Gauss-Newton steps on orientations and widths, the solver again;
the misorientation to the truth before and after, and the held-out error on real data.
:::

## 1. The model

```{include} ../differentiable_model.md
:start-after: "## 1. The model"
```
