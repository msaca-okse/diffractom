# Subsets of the rotation angles

Stochastic solvers update the fit from one subset of the rotation angles at a time. `SPDHG(op, loss, subsets=M)`
sets this up itself; the operator methods below are for writing your own.

`op.set_omega_subsets(M)` splits the angles into `M` interleaved subsets, or takes a list of index arrays. Then
`op.direct_cl(x, data, subset=m)` and `op.adjoint_cl(data, x, subset=m)` compute only the data rows of subset
`m`. With the native projector a subset costs its share of the angles. The FFT projector repeats its 2D FFTs for
every subset, so use it with few subsets.

SPDHG (Chambolle, Ehrhardt, Richtárik and Schönlieb, 2018) updates the dual variables of one subset per
iteration, so an epoch over all subsets costs about one full iteration. Good fits took several times fewer epochs
than PDHG or FISTA needed iterations. The local-basis operator ({doc}`local-basis`) supports subsets too.

Angles that are not in the loss (`Poisson(b, rows=fitted)`) are not fitted; SPDHG then splits only the fitted
angles into subsets. This is how angles are held out for validation ({doc}`held-out`): fit some angles, score the
prediction of the others.

(choosing-tv)=
## Choosing the TV weight

Write the weight as `weight = c * D / TV`, where D is the deviance and TV the total variation of an unregularized
fit; c is then the share of the loss that the regularizer adds at that fit. Fit with several values of c on the
same split and keep the lowest held-out deviance. On the example data that was c = 0.03, in all five placements
of the held-out blocks.

:::{media}
:light: holdout_light.webp
:dark: holdout_dark.webp
:alt: Left: the measured intensity over rotation angle and translation, with hatched stripes marking the held-out angles. Middle: change of the held-out deviance against the total-variation weight for five splits, lowest at 0.03. Right: density maps of fits without TV, at 0.03 and at 0.3.
:width: 1920
:height: 735

Choosing the TV weight on held-out angles. Left: one ring of the example data; hatched stripes are the held-out
blocks of rotation steps. Middle: change in held-out deviance against the TV weight, for five placements of the
blocks; lowest at c = 0.03 in all five (0.8 % below no regularization). Right: density maps without TV, at 0.03
and at 0.3. The held-out deviance changes by less than 1 % while the speckle disappears, so look at the images
too.
:::

```python
import numpy as np
from diffractom import Poisson, SPDHG, TV
from diffractom.evaluation import block_split

def total_variation(x):       # isotropic, forward differences, summed over orientations
    dy = np.diff(x, axis=1, append=x[:, -1:, :])
    dx = np.diff(x, axis=2, append=x[:, :, -1:])
    return float(np.sum(np.hypot(dx, dy)))

fitted = block_split(N_Omega)               # every fifth block of 5 rotation steps held out
loss = Poisson(b, gain=gain, rows=fitted)
x0 = SPDHG(op, loss, subsets=8).run(100)    # unregularized fit
D, tv = loss(op.direct(x0)), total_variation(x0)

for c in [0.003, 0.01, 0.03, 0.1, 0.3]:
    x = SPDHG(op, loss, TV(c * D / tv), subsets=8).run(100)
    print(c, loss(op.direct(x), rows=~fitted, per_point=True))
```
