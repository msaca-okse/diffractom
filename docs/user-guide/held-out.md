# Held-out evaluation, scale factors and orientation refinement

Model choices are compared on rotation angles the fit did not see.
`diffractom.evaluation.block_split(N_Omega)` holds out every fifth block of 5
angles; a loss with `rows=fitted` fits the rest only (SPDHG and OSEM take
interleaved subsets of them, `evaluation.interleaved_subsets`), and
`loss(A x, rows=~fitted, per_point=True)` (`evaluation.poisson_deviance`) is the
held-out deviance per data point (lower is better; a perfect model gives about
0.5 at high counts).

```python
from diffractom import Poisson, SPDHG, em_scales, LocalSupport
from diffractom.differentiable import OrientationRefiner
from diffractom.evaluation import block_split

fitted = block_split(N_Omega)
loss = Poisson(b, gain=gain, weights=weights, rows=fitted)
x = SPDHG(op, loss, subsets=8).run(30)
# Gauss-Newton steps on every orientation's rotation and kernel width, each followed by a refit
ref = OrientationRefiner(op, b, gain=gain, weights=weights, fit_rows=fitted, max_rot_deg=0.2, sigma_min_deg=0.1)
x = ref.run(x, lambda x: SPDHG(op, loss, subsets=8).run(20, x0=x), n_steps=6)
held_out = loss(op.direct(x), rows=~fitted, per_point=True)
```

- `OrientationRefiner` takes damped Gauss-Newton steps per orientation (rotation and width, from the
  `PFGradient` blocks), limited to a trust region, with a line search at fixed coefficients. It needs
  `pf_mode` "sparse" or "generated". On Al1050 it predicted the held-out angles 2.3 % better than an
  equally long fit without it ({doc}`differentiable`).
- `em_scales(queue, [A_1 x_1, A_2 x_2, ...], b, channels=window_of_segment, ties=...)` fits a scale per
  component and channel by EM, with the components fixed: phase intensity shares, window scales shared
  by all phases (`ties`), per-phase window scales, a background level. Fit them on the fitted angles
  (`rows=fitted`).
- `LocalSupport.from_coefficients(x_global, top=3, dilate=2)` turns a fit with a global basis (a uniform
  10-15 degree grid or a bulk-ODF basis) into a local basis: the largest orientations of every voxel,
  grown by 2 voxels.

Worked examples: {doc}`../tutorials/examples/orientation_refinement/orientation_refinement` (Gauss-Newton steps on a uniform grid) and
{doc}`../tutorials/examples/local_basis/local_basis` (a local basis from a first fit), both scored on held-out angles.
