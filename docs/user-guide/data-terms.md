# Losses, regularizers and solvers

A reconstruction minimizes a **loss** (the misfit to the data) plus optional **regularizers**, over non-negative
coefficients; a **solver** does the minimization. Choose a loss and a solver, and optionally one or more
regularizers: every solver works with every loss and every regularizer. FISTA, PDHG and SPDHG converge to the same
minimum; OSEM with subsets ends close to it. They differ in speed.

```python
from diffractom import Poisson, SPDHG, TV

loss = Poisson(b, gain=gain, weights=weights)
solver = SPDHG(op, loss, TV(weight), subsets=8)
x = solver.run(30)          # 30 epochs (passes over all rotation angles) from x = 0; run(n, x0=x) continues
print(solver.describe())    # what runs, with which steps
```

For measured data: the Poisson loss with the counting `gain` ({ref}`gain-and-background`), weight 0 for segments
behind detector gaps ({doc}`preparing-data`), SPDHG with 8 subsets for 30–50 epochs, and TV with the weight of
{ref}`tv-weight`.

| Losses | |
|---|---|
| `Poisson(b, gain=, weights=, background=)` | Photon-counting data: every data point weighted by its own counting statistics. The choice for measured diffraction data. |
| `Huber(b, delta, weights=)` | Quadratic misfit up to `delta` (data units), linear beyond: robust against outliers. `Huber(b)` (no `delta`) is least squares; `LeastSquares(b, weights=)` is the same. |

| Regularizers | |
|---|---|
| `L1(weight)` | The sum of the coefficients: favors few orientations per voxel. |
| `TV(weight)` | The total variation of every orientation's image: favors grains with sharp boundaries and removes the speckle of unregularized fits. |

Give several as a list, e.g. `[L1(a), TV(c)]`. The coefficients are always non-negative and zero outside the field
of view (`support="fov"`, {doc}`../getting-started/first-reconstruction`). The weights are in the units of the loss
(photons for Poisson) per coefficient unit, the same for every solver. (The experimental local basis takes `L1`
and its own `TreeTV`, {doc}`local-basis`.)

| Solvers | | |
|---|---|---|
| `SPDHG(op, loss, reg, subsets=8)` | Stochastic primal-dual over subsets of the rotation angles. | The default: the fewest passes over the data. |
| `PDHG(op, loss, reg)` | The deterministic primal-dual method (Chambolle-Pock). | When a run must not depend on a random order. |
| `FISTA(op, loss, reg)` | Accelerated proximal gradient. | Least squares; comparisons with fits of earlier versions. |
| `OSEM(op, loss, reg, subsets=8)` | Multiplicative updates over subsets (EM for Poisson; `subsets=None`: MLEM). | Dense problems where many orientations overlap in every data point. |

None of them needs a step size: the steps are set from the operator and the data.

(tv-weight)=
## The TV weight

Fit once without regularization, then set the TV weight to `c * D / TV`: D is the loss and TV the total variation
of that fit, so c is the share of the loss that TV adds. c = 0.03 was best on the example data; c = 0.01–0.03 is a
good start. {doc}`held-out` shows how to check c on rotation angles left out of the fit.

```python
import numpy as np

def total_variation(x):    # isotropic TV of every orientation's image, summed
    dy = np.diff(x, axis=1, append=x[:, -1:, :])
    dx = np.diff(x, axis=2, append=x[:, :, -1:])
    return float(np.sum(np.hypot(dx, dy)))

x0 = SPDHG(op, loss, subsets=8).run(30)
D, tv = loss(op.direct(x0)), total_variation(x0)
x = SPDHG(op, loss, TV(0.03 * D / tv), subsets=8).run(30, x0=x0)
```

## The Poisson loss

Photon-counting data are Poisson distributed, so the Poisson loss is the default choice. It measures the misfit as
the Poisson deviance, in photons:
every data point is weighted by its own counting statistics, which matters most for the many low-count and empty
bins of a scan.

:::{media}
:light: dataterm_light.webp
:dark: dataterm_dark.webp
:alt: Top: share of voxels more than 5 degrees off against the photon count, the same against iterations at the lowest count for least squares and the Poisson likelihood, and the held-out misfit against iterations. Bottom: three error maps at the lowest count.
:width: 1920
:height: 1320

A simulated sample at three photon counts, fitted without regularization. At 1.1 photons per nonempty data
point, the least-squares loss (fitted with FISTA) drifts away from the truth after about 50 iterations; at 400
iterations over a quarter of the voxels are more than 5° off. The Poisson loss (fitted with SPDHG) stays at
4.3–4.6 % from 10 to 200 epochs.
The held-out misfit keeps falling for both, so it cannot tell when to stop least squares. Bottom: error maps.
:::

(gain-and-background)=
### Gain and background

The `gain` is the counting gain of the data (variance / mean, in data units per detected photon). `pyfai_gain`
computes it from the integration's pyFAI geometry and settings, and `gain_from_pairs` estimates it from data
recorded twice ({doc}`../tutorials/examples/poisson_gain/poisson_gain`):

```python
from diffractom import pyfai_gain

# gain per (eta bin, ring) of ring-window sums of pyFAI integrate2d bins, with
# the settings of the integration: ai (AzimuthalIntegrator), detector mask,
# npt_rad radial bins, N_eta azimuthal bins, ring_windows ((N_rings, 2) radial
# limits of every ring's window, in `unit`)
gain, _ = pyfai_gain(ai, mask, npt_rad, N_eta, ring_windows, unit="q_nm^-1",
                     radial_range=radial_range,
                     polarization_factor=polarization_factor)
# if you scaled the data per ring by ring_scale, scale the gain the same way
gain = gain * ring_scale
x = SPDHG(op, Poisson(b, gain=gain, weights=weights), subsets=8).run(30)
```

Data that are not counts (e.g. simulations) need no gain. A known `background` is added to the prediction; at low
counts diffuse scattering under the rings should be modeled this way, or removed in the reduction, rather than
left to the orientations.

## Why regularize

Unregularized fits get speckled: on the example data, voxels inside grains become nearly empty (67 after 30
epochs, 107 after 100). With TV at c = 0.01–0.03 ({ref}`tv-weight`), 11–36 such voxels were left after 100 epochs,
and the rotation angles left out of the fit were predicted slightly better.

## The solvers compared

:::{media}
:light: solvers_light.webp
:dark: solvers_dark.webp
:alt: Held-out deviance against iterations on a log scale for SPDHG, PDHG and FISTA with the Poisson loss; SPDHG falls fastest and all three meet.
:width: 1080
:height: 660

Three solvers on the same simulated sample (1.6 photons per nonempty data point), scored on held-out rotation
angles. All three minimize the same objective and end at the same held-out deviance; SPDHG gets there in the
fewest passes over the data. One SPDHG epoch (8 subsets) costs about one PDHG iteration, here 0.3 s.
:::

- **SPDHG** (Chambolle, Ehrhardt, Richtárik and Schönlieb, 2018) updates the fit from one subset of the rotation
  angles at a time; an epoch over all subsets costs about one forward and one adjoint of the full operator. Good
  fits took 20–50 epochs.
- **PDHG** (Chambolle and Pock, 2011, with diagonal preconditioning) updates from all angles at once. On the Al1050
  bulk ODF with least squares it reached a 5 % lower objective than FISTA in the same 50 iterations.
- **FISTA** takes gradient steps with momentum: with least squares and Huber the step is 1 / L (L from a few power
  iterations); with the Poisson loss, which has no fixed L, it uses a diagonal metric with backtracking.
- **OSEM** multiplies the coefficients by a correction from one subset at a time (EM for the Poisson loss). It has
  no step size, but a coefficient at zero stays at zero, and with subsets it ends near, not at, the minimum. It can
  beat SPDHG on dense problems, where many orientations overlap in every data point.

Scripts written for diffractom 0.3 use the solver classes `SPDHGPoisson`, `PDHGPoisson`, `FISTAPoisson`,
`OSEMPoisson` and `FISTAHuber`; they still work, with a warning.
