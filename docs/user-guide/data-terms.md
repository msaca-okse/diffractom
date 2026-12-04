# Losses, regularizers and solvers

A reconstruction is a **loss** (the data, their noise model and weights), optional **regularizers** and a
**solver**:

```python
from diffractom import Poisson, LeastSquares, Huber, L1, TV, TreeTV, SPDHG, PDHG, FISTA, OSEM

loss = Poisson(b, gain=gain, weights=weights)    # or LeastSquares(b, weights=...), Huber(b, delta, weights=...)
solver = SPDHG(op, loss, TV(0.1), subsets=8)     # regularizers: L1(weight), TV(weight), TreeTV(tree, weight)
x = solver.run(30)                               # from x0=None (zeros) or x0=x
print(solver.describe())                         # what ran, with which step parameters
```

| solver | loss | regularizers | step parameters |
|---|---|---|---|
| `SPDHG(op, loss, reg, subsets=M)` (recommended) | Poisson | L1, TV, TreeTV | `rho="auto"` |
| `PDHG(op, loss, reg)` | Poisson, LeastSquares | L1 | `rho="auto"` |
| `FISTA(op, loss, reg)` | LeastSquares, Huber | L1, TV | `L="auto"` (power iteration) |
| `FISTA(op, loss, reg)` | Poisson | L1 | none (backtracking) |
| `OSEM(op, loss, reg, subsets=M)` | Poisson | L1 | none |

The coefficients are always non-negative, and zero outside the solver's `support` (`"fov"` by default: the
field of view, {doc}`../getting-started/first-reconstruction`). The step parameters are set automatically and
`solver.describe()` reports them; other combinations raise an error. A loss also scores a prediction:
`loss(op.direct(x), rows=held_out, per_point=True)` ({doc}`held-out`). The solver classes of diffractom 0.3
(`SPDHGPoisson`, `PDHGPoisson`, `FISTAPoisson`, `OSEMPoisson`, `FISTAHuber`) still work and warn that they are
deprecated; they compute the same iterates.

## The Poisson loss

Photon-counting data are Poisson distributed, so the Poisson loss (the deviance in photons) is the default
choice: every data point is weighted by its own counting statistics, which matters most for the many low-count and
empty bins of a scan.

:::{media}
:light: dataterm_light.webp
:dark: dataterm_dark.webp
:alt: Top: share of voxels more than 5 degrees off against the photon count, the same against iterations at the lowest count for least squares and the Poisson likelihood, and the held-out misfit against iterations. Bottom: three error maps at the lowest count.
:width: 1920
:height: 1320

A simulated sample (grains spread over about 10° of orientation; basis: the orientations found by indexing the diffraction spots voxel by voxel) at
three counting levels. A data point is one (rotation step, translation, azimuth bin, ring); most of them are empty, and the photon counts are medians over
the others. Neither fit is regularized. Top middle: at 1.1 photons, least squares (FISTA) drifts away from the truth after about 50 iterations, to over a
quarter of the voxels more than 5° off at 400; the Poisson likelihood (SPDHG) stays at 4.3-4.6 % from 10 to 200 epochs. Both were fitted on 80 % of the
rotation angles, and the error on the held-out angles keeps falling for both (top right): it cannot tell when to stop least squares, whose best stop
(open squares) is known only from the ground truth. Bottom: error maps of the fits on all angles. Least squares speckles all over the slice; the Poisson
errors, present without noise too, sit at grain boundaries.
:::

Four solvers minimize it:

- `SPDHG(op, loss, subsets=M)` (recommended): stochastic primal-dual hybrid gradient over `M` interleaved subsets
  of the rotation angles ({doc}`subsets`). An epoch over all subsets costs about one forward and one adjoint of the
  full operator; good fits took 20-50 epochs. Without regularization the fit gets speckled with many more (as other
  maximum-likelihood reconstructions): on the example data voxels inside grains become nearly empty (67 after 30
  epochs, 107 after 100). `TV(weight)` adds the total variation of every orientation's image as one more block of
  the stochastic iteration; a weight of 1-3 % of the loss at an unregularized fit (`weight = c * D / TV`) left
  11-36 such voxels after 100 epochs and predicted held-out angles slightly better. `TreeTV` couples the images of
  neighboring orientations too (hierarchical TV on the local basis).
- `PDHG`: the deterministic Chambolle-Pock method (diagonally preconditioned, no line search). With
  `LeastSquares` its dual step is in closed form and it needs no Lipschitz constant; on the Al1050 bulk ODF it
  reached a 5 % lower objective than `FISTA` after the same 50 iterations, in the same time.
- `FISTA` with the Poisson loss: FISTA in a diagonal (separable quadratic surrogate) metric with backtracking,
  because the likelihood has no global Lipschitz constant.
- `OSEM(op, loss, subsets=M)`: expectation maximization over ordered subsets of the angles (`subsets=None` is
  MLEM). The update is multiplicative, so there is no step size; it cannot move a coefficient that is zero
  (`start_floor` lifts the start) and does not converge exactly with many subsets. On dense problems, where many
  orientations overlap in every column, it can beat SPDHG.

:::{media}
:light: solvers_light.webp
:dark: solvers_dark.webp
:alt: Held-out deviance against iterations on a log scale for SPDHG, PDHG and FISTA with the Poisson loss; SPDHG falls fastest and all three meet.
:width: 1080
:height: 660

The three solvers on the same sample at 1.6 photons per non-empty data point, with every fifth block of five rotation steps held out; the deviance is
the Poisson misfit per held-out data point (small, because most data points are empty). All three minimise the same objective and end at the same
held-out deviance; SPDHG gets there in the fewest passes over the data. An SPDHG epoch updates each of its 8 angle subsets once and costs about one PDHG
iteration; each took about 0.3 s here (FISTA a little more, for its backtracking).
:::

### Gain and background

`Poisson(b, gain=..., weights=..., background=..., rows=...)`. The `gain` is the counting gain of the data
(variance / mean, in data units per detected photon); `pyfai_gain` computes it from the integration's pyFAI
geometry and settings, and `gain_from_pairs` estimates it from data recorded twice
({doc}`../tutorials/examples/poisson_gain/poisson_gain`):

```python
from diffractom import pyfai_gain

# gain per (eta bin, ring) of ring-window sums of pyFAI integrate2d bins, with the integration's settings
gain, _ = pyfai_gain(ai, mask, npt_rad, N_eta, ring_windows, unit="q_nm^-1", radial_range=radial_range,
                     polarization_factor=polarization_factor)
gain = gain * ring_scale  # if the data were rescaled per ring (averaging n repeats: divide by n)
x = SPDHG(op, Poisson(b, gain=gain, weights=weights), subsets=8).run(30)
```

The gain may be given per segment, per (translation, segment) or per data point; data that are not counts (e.g.
simulations) need none, since a constant gain does not change the minimizer. A known `background` is added to the
prediction. At low counts it matters: the likelihood penalizes a prediction of nearly zero where photons were
detected, so diffuse scattering under the rings should be modeled (or removed in the reduction) rather than left
to the orientations. The primal-dual step balance `rho` (`"auto"` by default) is discussed in the docstring of
`diffractom.optimization.spdhg_poisson`.

## Least squares and Huber

`FISTA` with `LeastSquares(b, weights=...)` or `Huber(b, delta, weights=...)` minimizes a weighted least-squares
or Huber misfit instead, with the regularizers `L1` and `TV`. The step is 1/L, with `L="auto"` (1.1 times a
6-step power iteration of the operator, times the largest weight) or a given `L`:

```python
from diffractom import FISTA, Huber, TV

x = FISTA(op, Huber(b, 30.0, weights=weights), TV(0.05)).run(100, verbose=1)
```

The `weights` are one per segment (eta bin, ring), one per (translation, segment) or one per data point; zero
excludes the data point.

## Where the arrays live

`solver.run(n, x0=...)`: a NumPy `x0` (or none) keeps the coefficient arrays in host memory and streams them
through the GPU (build the operator with `reserve_coefficient_arrays=0`); a pyopencl `x0` keeps everything on the
GPU ({doc}`memory`).
