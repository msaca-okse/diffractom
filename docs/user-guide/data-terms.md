# Losses, regularizers and solvers

A reconstruction is a **loss** (the data, their noise model and weights), optional **regularizers** and a
**solver**:

```python
from diffractom import Poisson, SPDHG, TV

loss = Poisson(b, gain=gain, weights=weights)
solver = SPDHG(op, loss, TV(weight), subsets=8)  # weight: see "Choosing the TV weight"
x = solver.run(30)                               # 30 epochs from x = 0; run(n, x0=x) continues
print(solver.describe())                         # the solver, loss and step parameters
```

For measured data: the Poisson loss with the counting `gain` ({ref}`gain-and-background`), weight 0 for segments
behind detector gaps ({doc}`preparing-data`), SPDHG with 8 subsets for 30–50 epochs, and TV with a weight chosen
on held-out angles ({ref}`choosing-tv`).

The combinations that work (others raise an error):

| solver | loss | regularizers | step parameters |
|---|---|---|---|
| `SPDHG(op, loss, reg, subsets=M)`, recommended | Poisson | L1, TV, TreeTV | `rho="auto"` |
| `PDHG(op, loss, reg)` | Poisson, LeastSquares | L1 | `rho="auto"` |
| `FISTA(op, loss, reg)` | LeastSquares, Huber | L1, TV | `L="auto"` (power iteration) |
| | Poisson | L1 | none (backtracking) |
| `OSEM(op, loss, reg, subsets=M)` | Poisson | L1 | none |

The coefficients are non-negative, and zero outside the field of view (`support="fov"`,
{doc}`../getting-started/first-reconstruction`). `L1(weight)` penalizes the sum of the coefficients and favors few
orientations per voxel; `TV(weight)` penalizes the total variation of every orientation's image; `TreeTV` also
couples the images of neighboring orientations (for a local basis built as a tree). A loss also scores a
prediction: `loss(op.direct(x), rows=held_out, per_point=True)` ({doc}`held-out`).

## Poisson loss

Photon-counting data are Poisson distributed, so the Poisson loss (the deviance in photons) is the default
choice: every data point is weighted by its own counting statistics, which matters most for the many low-count and
empty bins of a scan.

:::{media}
:light: dataterm_light.webp
:dark: dataterm_dark.webp
:alt: Top: share of voxels more than 5 degrees off against the photon count, the same against iterations at the lowest count for least squares and the Poisson likelihood, and the held-out misfit against iterations. Bottom: three error maps at the lowest count.
:width: 1920
:height: 1320

A simulated sample at three photon counts, fitted without regularization. At 1.1 photons per nonempty data
point, least squares (FISTA) drifts away from the truth after about 50 iterations; at 400 iterations over a
quarter of the voxels are more than 5° off. The Poisson loss (SPDHG) stays at 4.3–4.6 % from 10 to 200 epochs.
The held-out misfit keeps falling for both, so it cannot tell when to stop least squares. Bottom: error maps.
:::

The solvers for the Poisson loss:

- `SPDHG(op, loss, subsets=M)` (recommended): stochastic primal-dual hybrid gradient over `M` interleaved subsets
  of the rotation angles ({doc}`subsets`). One epoch costs about one forward and one adjoint of the full operator;
  good fits took 20–50 epochs.
- `PDHG`: the deterministic Chambolle-Pock method, diagonally preconditioned. With `LeastSquares` it needs no
  Lipschitz constant; on the Al1050 bulk ODF it reached a 5 % lower objective than `FISTA` in the same 50
  iterations and the same time.
- `FISTA` with the Poisson loss: a diagonal (separable quadratic surrogate) metric with backtracking, since the
  Poisson loss has no global Lipschitz constant.
- `OSEM(op, loss, subsets=M)`: expectation maximization over ordered subsets (`subsets=None` is MLEM). The update
  is multiplicative, so it has no step size but cannot move a coefficient away from zero (`start_floor` lifts the
  start). It can beat SPDHG on dense problems, where many orientations overlap in every data point.

Unregularized Poisson fits get speckled: on the example data, voxels inside grains become nearly empty (67 after
30 epochs, 107 after 100). `TV(weight)` penalizes the total variation of every orientation's image. With a weight
of 1–3 % of the loss at an unregularized fit (`weight = c * D / TV`), 11–36 such voxels were left after 100
epochs, and the held-out angles were predicted slightly better ({doc}`subsets` shows how to choose c). `TreeTV`
also couples the images of neighboring orientations.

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

(gain-and-background)=
### Gain and background

`Poisson(b, gain=..., weights=..., background=..., rows=...)`. The `gain` is the counting gain of the data
(variance / mean, in data units per detected photon); `pyfai_gain` computes it from the integration's pyFAI
geometry and settings, and `gain_from_pairs` estimates it from data recorded twice
({doc}`../tutorials/examples/poisson_gain/poisson_gain`):

```python
from diffractom import pyfai_gain

# gain per (eta bin, ring) for ring-window sums of pyFAI integrate2d bins,
# with the same settings as the integration
gain, _ = pyfai_gain(ai, mask, npt_rad, N_eta, ring_windows, unit="q_nm^-1",
                     radial_range=radial_range,
                     polarization_factor=polarization_factor)
# if you scaled the data per ring by ring_scale, scale the gain the same way
# (averaging n repeats: divide by n)
gain = gain * ring_scale
x = SPDHG(op, Poisson(b, gain=gain, weights=weights), subsets=8).run(30)
```

The gain may be given per segment, per (translation, segment) or per data point; data that are not counts (e.g.
simulations) need none, since a constant gain does not change the minimizer. A known `background` is added to the
prediction. At low counts it matters: the likelihood penalizes a prediction of nearly zero where photons were
detected, so diffuse scattering under the rings should be modeled (or removed in the reduction) rather than left
to the orientations. The primal-dual step balance `rho` (`"auto"` by default) is discussed in the docstring of
`diffractom.optimization.spdhg_poisson`.

## Least squares and Huber loss

`FISTA` with `LeastSquares(b, weights=...)` or `Huber(b, delta, weights=...)` minimizes a weighted least-squares
or Huber misfit instead, with the regularizers `L1` and `TV`. The step is 1/L, with `L="auto"` (1.1 times a
6-step power iteration of the operator, times the largest weight) or a given `L`:

```python
from diffractom import FISTA, Huber, TV

x = FISTA(op, Huber(b, 30.0, weights=weights), TV(0.05)).run(100, verbose=1)
```

The `weights` are one per segment (eta bin, ring), one per (translation, segment) or one per data point; zero
excludes the data point.

## Coefficients on the GPU or in host memory

`solver.run(n, x0=...)`: a NumPy `x0` (or none) keeps the coefficient arrays in host memory and streams them
through the GPU (build the operator with `reserve_coefficient_arrays=0`); a pyopencl `x0` keeps everything on the
GPU ({doc}`memory`).

## Deprecated names

The solver classes of diffractom 0.3 (`SPDHGPoisson`, `PDHGPoisson`, `FISTAPoisson`, `OSEMPoisson`, `FISTAHuber`)
still work, warn that they are deprecated, and compute the same iterates as the new classes.
