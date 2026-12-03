# Subsets of the rotation angles

`op.set_omega_subsets(M)` splits the angles into `M` interleaved subsets (or takes a list of index arrays);
`op.direct_cl(x, data, subset=m)` and `op.adjoint_cl(data, x, subset=m)` then compute only the data rows of subset
`m` (native or FFT projector, sparse PF modes; PF batches that are generated in every call generate only the
subset's rows). With the native projector a subset costs about its share of the angles; the FFT projector repeats
its 2D FFTs for every subset, so it suits few subsets.

`SPDHG(op, loss, subsets=M)` uses them for stochastic primal-dual (Chambolle, Ehrhardt, Richtárik & Schönlieb):
every iteration updates the dual variables of one subset, so an epoch over all subsets costs about one full
iteration, and good fits took several times fewer epochs than PDHG's or FISTA's iterations
(`run(n_epochs, x0=...)`). Each iteration is one pass over the orientation batches; with a NumPy `x0` the
coefficient arrays that do not fit on the GPU (x, z = Aᵀy, the step sizes; `resident="auto"`) stay in host memory
and are streamed through it. Angles left out of the loss (`rows=`, the fitted angles: SPDHG then takes interleaved subsets of them) or out of
explicit subsets (lists of angle indices) are not fitted, e.g. to hold angles out for validation ({doc}`held-out`). The local-basis operator ({doc}`local-basis`) has subsets too.

:::{media}
:light: holdout_light.webp
:dark: holdout_dark.webp
:alt: Left: the measured intensity over rotation angle and translation, with hatched stripes marking the held-out angles. Middle: change of the held-out deviance against the total-variation weight for five splits, lowest at 0.03. Right: density maps of fits without TV, at 0.03 and at 0.3.
:width: 1920
:height: 735

The example data (the intensity of one diffraction ring, summed over the detector azimuth) with every fifth block of five rotation steps held out
(hatched; blocks rather than single steps, so that neighbouring angles cannot stand in for them). Middle: SPDHG fits of 100 epochs on the other angles for
several total-variation weights, as the change in deviance (Poisson misfit per data point) on the held-out angles against the fit without regularisation;
lower is better. The held-out deviance itself differs by 3 % between the five shifts of the held-out blocks, more than the weight changes it, but the change
is nearly the same in all five (dots): compare settings on the same split. It is lowest at c = 0.03 in every split, 0.8 % below no regularisation; c = 0.3
costs 3.5 %. Right: the total density of one split's fits. Without regularisation, voxels inside grains are left nearly empty (below 5 % of the maximum
next to dense neighbours); c = 0.03 removes most of them, c = 0.3 flattens the grains. The held-out error changes by less than 1 % while the speckle goes
away: it measures how well the angles are predicted, not how clean the image is, so look at the images too.
:::

```python
from diffractom import Poisson, SPDHG, TV

# weight = c * D / TV, with the deviance D and the total variation TV of an unregularized fit
for shift in range(5):                                         # the five shifts of the held-out blocks
    fitted = (np.arange(N_Omega) // 5) % 5 != shift            # every fifth block of 5 rotation steps held out
    loss = Poisson(b, rows=fitted)
    for weight in tv_weights:
        x = SPDHG(op, loss, TV(weight), subsets=8).run(100)
        held_out = loss(op.direct(x), rows=~fitted, per_point=True)
```
