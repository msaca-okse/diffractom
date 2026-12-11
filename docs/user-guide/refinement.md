# Orientation refinement and scale factors

After a first fit, two kinds of parameters that the coefficients cannot absorb can be refined: the orientations
and kernel widths of the basis, and intensity scales of whole components (phases, integration windows, a
background). Check every such step on held-out angles ({doc}`held-out`).

```python
from diffractom import Poisson, OSEM
from diffractom.differentiable import OrientationRefiner
from diffractom.evaluation import block_split

fitted = block_split(N_Omega)
loss = Poisson(b, gain=gain, weights=weights, rows=fitted)
x = OSEM(op, loss, subsets=2).run(30)
# Gauss-Newton steps on the rotation and kernel width of every
# orientation, each followed by a refit (5 OSEM epochs, 2 subsets), until the
# loss on the fitted angles stops falling
x = OrientationRefiner(op, loss).run(x)
held_out = loss(op.direct(x), rows=~fitted, per_point=True)
```

- `OrientationRefiner` takes damped Gauss-Newton steps per orientation (rotation and width), limited to a trust
  region, with a line search at fixed coefficients. It needs the operator option `pf_mode="sparse"`,
  `"generated"` or `"spots"` (`"auto"` may choose `"dense"` where spots cannot represent the operator). On Al1050 it predicted the held-out angles 2.3 % better than an
  equally long fit without it (the model: {doc}`differentiable`).
- The refit between steps is OSEM by default (since 2026-12-11; `run(x, refit="spdhg")` gives the SPDHG refit of earlier
  versions). On five ESRF ID11 datasets OSEM for the fit and the refits reached a 17-26 % lower held-out deviance
  than SPDHG at the same basis and steps, and 2 subsets did as well as or better than 8.
- `em_scales(queue, [A_1 x_1, A_2 x_2, ...], b, channels=window_of_segment, ties=...)` fits a scale per
  component and channel by EM, with the components fixed: phase intensity shares, window scales shared by all
  phases (`ties`), per-phase window scales, a background level. Fit them on the fitted angles (`rows=fitted`).

Worked example: {doc}`../tutorials/examples/orientation_refinement/orientation_refinement` (Gauss-Newton steps on a
uniform grid, scored on held-out angles).
