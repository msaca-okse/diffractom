# Data terms and solvers

Photon-counting data are Poisson distributed, so diffractom minimises the Poisson deviance by default: every data
point is weighted by its own counting statistics, which matters most for the many low-count and empty bins of a
scan. Three solvers minimise it, all for non-negative coefficients (`prox_kind` `"nonneg"` or `"nonneg_l1"` with
weight `lam`):

- `SPDHGPoisson(op, subsets=M)` (recommended): stochastic primal-dual hybrid gradient over `M` interleaved subsets
  of the rotation angles ({doc}`subsets`). An epoch over all subsets costs about one forward and one adjoint of the
  full operator; good fits took 20-50 epochs. Without regularisation the fit gets speckled with many more (as other
  maximum-likelihood reconstructions): on the example data voxels inside grains become nearly empty (67 after 30
  epochs, 107 after 100). `tv=` adds the total variation of every orientation's image as one more block of the
  stochastic iteration; a weight of 1-3 % of the data term at an unregularised fit (`tv = c * D / TV`) left 11-36
  such voxels after 100 epochs and predicted held-out angles slightly better.
- `PDHGPoisson`: the deterministic Chambolle-Pock method (diagonally preconditioned, no line search).
- `FISTAPoisson`: FISTA in a diagonal (separable quadratic surrogate) metric with backtracking, because the
  likelihood has no global Lipschitz constant.

`run(x0, b, ..., gain=..., background=..., weights=...)`. A NumPy `x0` keeps the coefficient arrays in host memory
and streams them through the GPU (build the operator with `reserve_coefficient_arrays=0`); a pyopencl `x0` keeps
everything on the GPU. The `gain` is the counting gain of the data (variance / mean, in data units per detected
photon); `pyfai_gain` computes it from the integration's pyFAI geometry and settings (`gain_from_pairs` estimates
it from data recorded twice):

```python
from diffractom import pyfai_gain

# gain per (eta bin, ring) of ring-window sums of pyFAI integrate2d bins, with the integration's settings
gain, _ = pyfai_gain(ai, mask, npt_rad, N_eta, ring_windows, unit="q_nm^-1", radial_range=radial_range,
                     polarization_factor=polarization_factor)
gain = gain * ring_scale  # if the data were rescaled per ring (averaging n repeats: divide by n)
x = SPDHGPoisson(op, subsets=8).run(x, b, n_epochs=30, gain=gain, weights=weights)
```

The gain may be given per segment, per (translation, segment) or per data point; data that are not counts (e.g.
simulations) need none, since a constant gain does not change the minimiser. A known `background` is added to the
prediction. At low counts it matters: the likelihood penalises a prediction of nearly zero where photons were
detected, so diffuse scattering under the rings should be modelled (or removed in the reduction) rather than left
to the orientations. The primal-dual step balance `rho` (`"auto"` by default) is discussed in the solvers'
docstrings.

`FISTAL2` and `FISTAHuber` minimise a least-squares or Huber misfit instead (step `L` from `estimate_L_power` or
`estimate_L_power_streamed`), with `prox_kind` `"nonneg"`, `"l1"`, `"nonneg_l1"` and `"nonneg_tv"` (weight
`lam`). Their `weights` are one per segment (eta bin, ring), zero excluding the segment.

```python
from diffractom import FISTAHuber, estimate_L_power_streamed

L = estimate_L_power_streamed(op, niter=6)
x = FISTAHuber(op, prox_kind="nonneg", L=1.1 * L, huber_delta=30).run(x, b, niter=100, weights=weights)
```

:::{media}
:light: dataterm_light.webp
:dark: dataterm_dark.webp
:alt: Left: share of voxels more than 5 degrees off against the photon count for least squares and the Poisson likelihood. Middle: two error maps. Right: held-out deviance against passes over the data for three Poisson solvers.
:width: 1920
:height: 690

A simulated sample (10° mosaicity, indexed basis) at three counting levels. Left and middle: with few photons per data point, least squares fits the noise,
and a quarter of the voxels end up more than 5° off; the Poisson likelihood stays at 4 %. Least squares ran 400 FISTA iterations here. Stopped earlier it does
better, but the data give no rule for when to stop. Right: the three Poisson solvers reach the same fit, SPDHG in the fewest passes over the data (held-out
rotation angles, 1.6 photons per data point).
:::
