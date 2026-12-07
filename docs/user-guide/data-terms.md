# Losses, regularizers and solvers

A fit looks for non-negative coefficients `x` whose prediction `op.direct(x)` matches the data `b`. Three choices
define it:

- a **loss**, which measures the misfit between the prediction and the data;
- optional **regularizers**, penalties on `x` that favor some solutions over others;
- a **solver**, the algorithm that minimizes the loss plus the regularizers.

Every solver works with every loss and every regularizer.

```python
from diffractom import Poisson, SPDHG, TV

loss = Poisson(b, gain=gain, weights=weights)
solver = SPDHG(op, loss, TV(weight), subsets=8)
# 30 epochs (passes over all rotation angles), from x = 0
x = solver.run(30)
x = solver.run(20, x0=x)      # 20 more, from x
```

## Losses

| Loss | Misfit | Suited to |
|---|---|---|
| `Poisson(b, gain=, weights=, background=)` | The Poisson deviance: the negative log-likelihood of photon counts. | Counting data. Needs the gain ({doc}`preparing-data`). |
| `LeastSquares(b, weights=)` | The sum of squared differences. | Noise of about the same size in every data point. |
| `Huber(b, delta, weights=)` | Squared differences up to `delta` (in data units), absolute differences beyond. | Data with a few outliers. Without `delta` it is least squares. |

`weights` gives every data point a weight; 0 leaves it out (missing data, {doc}`preparing-data`). `weights`,
`gain` and `background` take one value per ring, per segment, per translation and segment, or per data point
({doc}`geometry`).

## Regularizers

| Regularizer | Penalty | Favors |
|---|---|---|
| `L1(weight)` | `weight` times the sum of all coefficients. | Few orientations per voxel. |
| `TV(weight)` | `weight` times the total variation of every orientation's image (the sum of its gradient magnitudes). | Images that are constant inside grains, with sharp grain boundaries. |

Give several as a list: `[L1(a), TV(c)]`. Without a regularizer, fits of noisy data become speckled: single voxels
inside grains are left nearly empty.

(regularization-weight)=
### The regularization weight

The weight sets how strong the penalty is, in the units of the loss (photons for `Poisson`). To choose it, fit
once without the regularizer, then set the weight so that the regularizer adds a share c of that fit's loss:

```python
from diffractom.evaluation import total_variation

x0 = SPDHG(op, loss, subsets=8).run(30)
D = loss(op.direct(x0))
c = 0.03
tv = TV(c * D / total_variation(x0))    # L1: L1(c * D / x0.sum())
x = SPDHG(op, loss, tv, subsets=8).run(30, x0=x0)
```

Compare a few values of c on rotation angles left out of the fit ({doc}`held-out`). For TV on the example data,
c = 0.03 was best.

## Solvers

| Solver | Method |
|---|---|
| `SPDHG(op, loss, reg, subsets=8)` | Stochastic primal-dual hybrid gradient: updates from one subset of the rotation angles at a time, in random order. |
| `PDHG(op, loss, reg)` | Primal-dual hybrid gradient (Chambolle-Pock): updates from all rotation angles at once. |
| `FISTA(op, loss, reg)` | Accelerated proximal gradient: gradient steps with momentum. |
| `OSEM(op, loss, reg, subsets=8)` | Ordered-subsets expectation maximization: multiplies the coefficients by a correction from one subset at a time (`subsets=None`: MLEM). |

SPDHG, PDHG and FISTA converge to the same minimum. OSEM with subsets ends close to it, and a coefficient that
reaches zero stays zero.

The solvers have parameters such as step sizes. By default these are set automatically; `solver.describe()`
prints them, and the {doc}`API reference <../api/index>` shows how to set them by hand.

All solvers keep the coefficients non-negative and zero outside the field of view: the voxels that stay inside the
translation range at every rotation angle (`support="fov"`; `support=None` turns this off, and a boolean
`(Ny, Nx)` array sets another support).

## Choosing

:::{media}
:light: dataterm_light.webp
:dark: dataterm_dark.webp
:alt: Top: share of voxels more than 5 degrees off against the photon count, the same against iterations at the lowest count for least squares and the Poisson loss, and the held-out misfit against iterations. Bottom: three error maps at the lowest count.
:width: 1920
:height: 1320

Least squares and the Poisson loss on a simulated sample at three photon counts, without regularizer. Top left: the
share of voxels more than 5° off. Top middle: at 1.1 photons per non-empty data point, least squares (FISTA) is
best after about 50 iterations and then fits the noise; the Poisson loss (SPDHG) stays at about 4 %. Top right: the
misfit on held-out rotation angles keeps falling for both, so it does not tell when to stop least squares. Bottom:
error maps.
:::

:::{media}
:light: solvers_light.webp
:dark: solvers_dark.webp
:alt: Held-out deviance against iterations on a log scale for SPDHG, PDHG and FISTA with the Poisson loss; SPDHG falls fastest and all three meet.
:width: 1080
:height: 660

SPDHG, PDHG and FISTA with the Poisson loss on a simulated sample, scored on held-out rotation angles. All three end
at the same misfit; SPDHG gets there in the fewest passes over the data. One SPDHG epoch (8 subsets) costs about
as much as one PDHG iteration, here 0.3 s.
:::

- **Loss.** Without noise the two losses give the same maps. With about one photon per data point, least squares
  fits the noise and must be stopped early; the Poisson loss does not (first figure).
- **Solver.** On the example data SPDHG needed the fewest passes over the data (second figure); PDHG gives the same
  result without the random order of the subsets. OSEM can be faster when many orientations overlap in every data
  point.
