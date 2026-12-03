# Several phases and integration windows

Each phase gets its own operator (its material, orientations and, where the
phases' rings overlap, `rings`: the reflections and window fractions of every
integration window shared by all phases). `SumOperator` adds their predictions;
the solvers then fit all phases at once on the joint coefficient vector:

```python
from diffractom import SumOperator, Poisson, SPDHG

op = SumOperator([op_quartz, op_feldspar])        # same data shape, same OpenCL context
x = SPDHG(op, Poisson(b, gain=gain), subsets=8).run(30)
x_quartz, x_feldspar = op.split(x)                # each phase's coefficients
```

`em_scales` fits one scale per phase (and per window) to fixed predictions, e.g. the
phases' intensity shares.

## Windows that hold several reflections

A data channel can also be an integration window that holds several reflections
(`rings=[(reflection indices, weights), ...]`, e.g. a rock's phase windows). By
default all reflections of a window are evaluated at its mean two-theta. For
low-symmetry phases the reflections of one window can lie tenths of a degree
apart, which moves their spots in (omega, eta) by more than a narrow kernel's
width. `reflection_two_theta=True` evaluates every reflection at its own Bragg
angle. The probed directions are then stored once for all channels instead of
once per channel, so the memory of the quadrature nodes no longer grows with the
number of windows. The PF modes, the local basis and the gradients
(`differentiable.PFGradient`, `set_pf_parameters`) support it. The default keeps
earlier results bitwise.

Narrow windows also cut the radial profile of a reflection, and with a pencil beam
how much they cut depends on the grain: a grain at depth x along the beam has its
rings shifted by -(x / D) sin(2 theta) cos(2 theta), for a sample-detector distance
D. `window_parallax=dict(windows=..., sigma=..., distance=..., positions=...,
covariances=...)` replaces the fixed window weights by the fraction of the
reflection's radial profile (Gaussian, or pseudo-Voigt with `lorentz` and `gamma`)
inside its window at the shifted angle, per orientation and rotation angle; the
spread of the orientation's depths widens the profile. Give the reflections weight 1
in `rings`. It needs a sparse PF mode; `differentiable.PFGradient` supports it. On
a rock with windows of about 0.13 degrees it lowered the held-out misfit by 15 %.
