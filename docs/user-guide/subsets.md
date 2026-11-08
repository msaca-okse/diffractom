# Subsets of the rotation angles

`op.set_omega_subsets(M)` splits the angles into `M` interleaved subsets (or takes a list of index arrays);
`op.direct_cl(x, data, subset=m)` and `op.adjoint_cl(data, x, subset=m)` then compute only the data rows of subset
`m` (native or FFT projector, sparse PF modes; PF batches that are generated in every call generate only the
subset's rows). With the native projector a subset costs about its share of the angles; the FFT projector repeats
its 2D FFTs for every subset, so it suits few subsets.

`SPDHGPoisson(op, subsets=M)` uses them for stochastic primal-dual (Chambolle, Ehrhardt, Richtárik & Schönlieb):
every iteration updates the dual variables of one subset, so an epoch over all subsets costs about one full
iteration, and good fits took several times fewer epochs than PDHGPoisson's or FISTAPoisson's iterations
(`run(x0, b, n_epochs, ...)`). Each iteration is one pass over the orientation batches; with a NumPy `x0` the
coefficient arrays that do not fit on the GPU (x, z = Aᵀy, the step sizes; `resident="auto"`) stay in host memory
and are streamed through it. Passing lists of angle indices that leave some angles out fits the others only (e.g.
to hold angles out for validation). The local-basis operator ({doc}`local-basis`) has subsets too.

:::{media}
:light: holdout_light.webp
:dark: holdout_dark.webp
:alt: Left: the measured intensity over rotation angle and translation with stripes marking the held-out angles. Middle: deviance on fitted and held-out angles against epochs. Right: held-out deviance against the total-variation weight, with a minimum.
:width: 1920
:height: 705

The example data with every fifth block of five rotation steps held out (stripes). The held-out error follows the fit, slightly higher, so it can judge
settings the fit itself cannot. Here it picks the weight of the total variation (`tv=`, relative to the data term at an unregularised fit): small weights help
a little; above 0.1 the images get too smooth.
:::

```python
test = (np.arange(N_Omega) // 5) % 5 == 2                  # every fifth block of 5 rotation steps
train = np.nonzero(~test)[0]
x = SPDHGPoisson(op, subsets=[train[m::8] for m in range(8)]).run(x, b, n_epochs=100)
# compare op.direct(x)[test] with b[test]
```
