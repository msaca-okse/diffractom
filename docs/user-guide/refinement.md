# Orientation refinement and scale factors

After a first fit, two kinds of parameters that the coefficients cannot absorb can be refined: the orientations
and kernel widths of the basis, and intensity scales of whole components (phases, integration windows, a
background). Check every such step on held-out angles ({doc}`held-out`).

```python
from diffractom import Poisson, SPDHG
from diffractom.differentiable import OrientationRefiner
from diffractom.evaluation import block_split

fitted = block_split(N_Omega)
loss = Poisson(b, gain=gain, weights=weights, rows=fitted)
x = SPDHG(op, loss, subsets=8).run(30)
# Gauss-Newton steps on the rotation and kernel width of every
# orientation, each followed by a refit (5 SPDHG epochs), until the
# loss on the fitted angles stops falling
x = OrientationRefiner(op, loss).run(x)
held_out = loss(op.direct(x), rows=~fitted, per_point=True)
```

- `OrientationRefiner` takes damped Gauss-Newton steps per orientation (rotation and width), limited to a trust
  region, with a line search at fixed coefficients. It needs the operator option `pf_mode="sparse"`,
  `"generated"` or `"spots"` (`"auto"` may choose `"dense"` where spots cannot represent the operator). On Al1050 it predicted the held-out angles 2.3 % better than an
  equally long fit without it (the model: {doc}`differentiable`).
- `em_scales(queue, [A_1 x_1, A_2 x_2, ...], b, channels=window_of_segment, ties=...)` fits a scale per
  component and channel by EM, with the components fixed: phase intensity shares, window scales shared by all
  phases (`ties`), per-phase window scales, a background level. Fit them on the fitted angles (`rows=fitted`).

Worked example: {doc}`../tutorials/examples/orientation_refinement/orientation_refinement` (Gauss-Newton steps on a
uniform grid, scored on held-out angles).
