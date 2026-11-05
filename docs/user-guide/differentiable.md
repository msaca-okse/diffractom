# Derivatives of the forward model

`diffractom.differentiable` holds the derivatives of the forward model with respect to its continuous parameters:
the orientations and widths of the basis kernels, the Bragg angles, the azimuth zero, the tilt of the rotation
axis, the centre of rotation and per-angle shifts, plus absorption and lattice parameters through separate
operators. They make it possible to refine parameters that are fixed in an ordinary reconstruction. The float64
`ReferenceModel` implements the model with analytic derivatives; `PFGradient` and `ProjGradient` compute the same
on the GPU, and `set_pf_parameters` / `set_geometry` rebuild an operator at new parameter values.

The notes below are the design document of the module: the model, what can be differentiated, how, and how it was
checked.

:::{placeholder} Refining orientations, a worked example
:kind: tutorial

A reconstruction followed by Gauss-Newton steps on the orientations and widths of the basis, alternating with the
solver, on a simulated sample with ground truth: the misorientation to the truth before and after, and the
held-out error on real data.
:::

## 1. The model

```{include} ../differentiable_model.md
:start-after: "## 1. The model"
```
