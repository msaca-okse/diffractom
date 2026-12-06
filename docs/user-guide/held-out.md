# Held-out angles and the regularization weight

A fit can be scored on rotation angles it did not see: hold some angles out, fit the rest, and compare the
prediction of the held-out angles with their data. This is how the regularization weight is chosen and how two
models (bases, options) are compared.

`diffractom.evaluation.block_split(N_Omega)` holds out every fifth block of 5 rotation steps. A loss with
`rows=fitted` fits only the other angles (SPDHG and OSEM split them into subsets), and
`loss(op.direct(x), rows=~fitted, per_point=True)` is the held-out deviance per data point: lower is better, and a
perfect model gives about 0.5 at high counts.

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

# isotropic TV with forward differences, summed over orientations
def total_variation(x):
    dy = np.diff(x, axis=1, append=x[:, -1:, :])
    dx = np.diff(x, axis=2, append=x[:, :, -1:])
    return float(np.sum(np.hypot(dx, dy)))

# hold out every fifth block of 5 rotation steps
fitted = block_split(N_Omega)
loss = Poisson(b, gain=gain, rows=fitted)
x0 = SPDHG(op, loss, subsets=8).run(100)    # unregularized fit
D, tv = loss(op.direct(x0)), total_variation(x0)

for c in [0.003, 0.01, 0.03, 0.1, 0.3]:
    x = SPDHG(op, loss, TV(c * D / tv), subsets=8).run(100)
    print(c, loss(op.direct(x), rows=~fitted, per_point=True))
```
