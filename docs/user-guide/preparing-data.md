# Preparing your data

The standard forward model (`SinglePhaseForwardOperator`) fits azimuthally integrated data: one number per
*segment*, one azimuthal bin of one ring, for every rotation bin and translation, in an array `b` of shape
`(N_Omega, My, N_eta, N_rings)`. This page computes `b` from the detector frames with `diffractom.RingBinner` (pyFAI's
geometry), together with two arrays the fit also needs: `weights`, which mark missing data, and `gain`, which
converts the values to photon counts.

:::{media}
:light: pyfai_steps_light.webp
:dark: pyfai_steps_dark.webp
:alt: Four panels: a detector image with powder rings and thin outlines around each ring; the same intensities as a map of azimuth against q with the ring ranges shaded; the summed data as a map of azimuth against ring number with blank gaps; the gain as a map of azimuth against ring number.
:width: 2560
:height: 1040

One rotation bin of the Al1050 example (20 frames). Left to right: the detector, with the q range of each of the 14
rings outlined; the output of `integrate2d`, with the ring ranges shaded; the data, the sum over each ring's range,
blank where a ring range runs into a detector gap; the gain of every segment.
:::

## 1. Ring windows and the binner

```python
import numpy as np
import pyFAI
import diffractom

# the detector geometry, from a pyFAI calibration
ai = pyFAI.load("detector.poni")
# True: pixels to ignore (gaps, beamstop, hot pixels)
mask = np.load("mask.npy").astype(bool)

# one window of +-0.05 degrees around every reflection family of the material
# (families closer than a window share one ring)
rings = diffractom.RingTable.from_material(mat, half_width=np.deg2rad(0.05),
                                           two_theta_max=np.deg2rad(20))
binner = diffractom.RingBinner(ai, rings, n_eta=360, mask=mask,
                               rotation_axis="up", rows="down", columns="right")
cfg.update(binner.cfg)     # eta_angles, eta_0_direction, wavelength
```

`RingBinner` assigns every unmasked detector pixel to a *segment*: one of `n_eta` azimuthal bins (pyFAI's χ over
[−180°, 180°), as `integrate2d`'s bins) of one ring window. It then sums the pixels of each segment, frame by frame.

- **Ring windows.** Make each window wide enough to hold its peak at every η, and keep neighboring windows apart.
  `RingTable.from_material` merges families whose windows would overlap into one ring; `select` and `drop` choose
  rings, `save` and `load` keep the table with the results, and `rings.operator_rings(mat)` tells the operator which
  reflections each ring holds.
- **Corrections.** By default the binner accounts for each pixel's solid angle and for polarization with pyFAI's
  factor 0.99 (a synchrotron beam polarized in the horizontal plane). Set `polarization_factor` for your source
  (0 for an unpolarized laboratory source, `None` for none). Do not correct the data for the Lorentz factor: its azimuthal part
  (1 / |sin η|) is in the model, and its 2θ part (1 / sin θ) is one number per ring, which goes into the ring's scale
  (step 6, or the structure factors).
- **η.** pyFAI's azimuth χ is measured in the stored image, from its column axis (χ = 0) towards its row axis
  (χ = 90°); `geometry_from_pyfai` takes care of a poni with an `orientation` other than 3. Whether it turns right- or left-handed about the beam depends on how
  your detector reads out its image, so the binner needs to know in which direction the row and column indices grow,
  seen from the sample (`rows`, `columns`), and which way the rotation axis points. It passes them to
  `geometry_from_pyfai` ({doc}`geometry`). `binner.cfg` then holds `eta_0_direction`, `eta_sign`, `eta_angles` (χ as
  is) and the wavelength.

## 2. Sort the frames into the data array

```python
b = np.zeros((N_Omega, My, N_eta, N_rings), np.float32)
for j in range(My):                        # translations
    frames = read_scan(j)                  # (N_Omega, H, W), sorted by rotation angle
    b[:, j] = binner(frames)
```

`read_scan` is your reader of the beamline's files: it returns the frames of one translation in order of increasing
rotation angle (reverse the frames of scans that ran backwards). An h5py dataset works as is; the binner reads it a
few frames at a time. To make the fit faster, sum groups of `n` consecutive frames into one rotation bin
(`binner(frames).reshape(-1, n, N_eta, N_rings).sum(1)`). `cfg["rotation_angles"]` holds the center of every bin:

```python
# omega: the rotation angle recorded with every frame (here in
# degrees); "start": recorded when the frame's exposure started
# ("center", "end")
cfg["rotation_angles"] = diffractom.rotation_angles_from_frames(
    np.deg2rad(omega), "start", n)
```

## 3. Mark missing data

A segment whose window runs into a detector gap, the beamstop or the detector edge has fewer live pixels.
`binner.weights` is 0 where less than 90 % of a segment's pixels are live (`min_coverage`). On Al1050 about a
quarter of the segments get weight 0. The Al1050 example also gives weight 0 to the η bins within 10° of the
rotation axis: spots there cross the diffraction condition at a grazing angle.

## 4. The gain

The Poisson loss ({doc}`data-terms`) needs to know how many photons each value stands for: a value made of few
photons is noisier than one made of many, and the loss weights every data point by its own noise. It reads a value
v as v / g photons, with the *gain* g.

The binner's values are the photon counts of each segment times its gain,
g = 1 / (live fraction of the segment × mean solid angle × polarization of its live pixels). They are corrected for
the detector's response and for masked pixels, so the model can treat every segment as complete and uniform, and
v / g is exactly the count. Pass `binner.gain` (shape `(N_eta, N_rings)`) to the loss with the data
(`binner(frames, raw=True)` gives the counts themselves).

When you change the scale of the data, change the gain by the same factor. Summing frames keeps it (the counts add
up); the mean of two measurements halves it; scaling the rings (step 6) multiplies it by the ring's factor. Do not
divide the data by a beam monitor alone: if the incident flux varies, multiply data and gain by the same
per-frame factor (a data-shaped gain).

### Data integrated with `integrate2d`

If your frames were already integrated with pyFAI's `integrate2d` (one value per (η, radial) bin), sum the radial
bins inside each window. `res.intensity` is not a count: it is the bin's counts divided by the sum of its pixels'
correction factors, so a value v stands for v / g photons with g = 1 / `res.sum_normalization`, averaged over the
window's radial bins. `diffractom.pyfai_gain` computes this gain from the integration settings. If some translations
were measured twice, `diffractom.gain_from_pairs(first, second)` estimates the gain from the scatter between the two
measurements; it also counts noise other than photon statistics, such as beam drift. Simulated data without noise
need no gain.

## 5. The background

The model predicts diffraction only. What lies under the rings besides it (scattering from air and from the sample
itself, fluorescence) has to go to the loss, or the fit explains it with a random texture. The binner measures it
beside the rings, in a window on each side, and interpolates to the ring:

```python
# the mean radial profile of many frames shows where the peaks end
profile = ai.integrate1d(mean_frame, 4000, unit="2th_rad", mask=mask)
binner = diffractom.RingBinner(ai, rings, n_eta=360, mask=mask,
                               rotation_axis="up", rows="down", columns="right",
                               side_windows=rings.side_windows(profile))
values, background = binner(frames, background=True)     # the same shape and units
```

- **It works for any texture.** The background of a segment is a fixed weighted sum of the counts beside its ring in
  the same frame, so it does not matter whether the ring is smooth (a powder) or made of a few spots. (A median over
  the rotation angle, `diffractom.utils.counting.median_background`, works for spotty rings only.)
- **Where the windows go.** Within a short distance of each ring, `side_windows` takes the pair of windows whose
  connecting line is lowest under the ring. That avoids the tails of the peak and peaks of phases that are not in the
  table. Plot the windows on the profile once to check them. `side_windows()` without a profile takes the nearest
  free place in the table, and counts a peak it does not know as background.
- **Limits.** The background is a straight line between the two windows, so a broad hump under a ring (an amorphous
  halo) is partly missed. In crowded patterns, such as rocks with several minerals, no place beside a ring is free of
  peaks and the estimate is rougher.
- **Noise.** The counts beside the ring are averaged over 30° of azimuth (`background_eta_width`). If the background
  holds well below one photon per segment, also average it over a few neighboring rotation angles.

Treat the background as you treat the data: sum it over the same frames, and scale it with the same factors.
`SparseCounts` takes only a background that is the same at every rotation angle: give it `background.mean(0)`.
Which background suits which data, with numbers: section 3.6 of {doc}`../for_agents`.

## 6. Scale the rings

A material made from lattice parameters (`Material.from_lattice_parameters`) does not know how bright each ring is,
so the operator predicts every ring with the same total. Scale the measured rings to a common total of
diffracted intensity, and the gain and the background with them:

```python
ring_totals = (b - background).sum(axis=(0, 1, 2))        # (N_rings,)
scale = ring_totals.mean() / ring_totals
b, gain, background = b * scale, gain * scale, background * scale
```

A material from a CIF file predicts each ring's intensity from structure factors; then skip this step
({doc}`structure-factors`).

## The result

`b`, `binner.weights`, `binner.gain` and the background (scaled as in step 6) go into the loss:
`Poisson(b, gain=gain, weights=weights, background=background)` ({doc}`data-terms`); `rings.operator_rings(mat)` goes
to the operator as `rings=`.

The Al1050 example does all of this for DanMAX files: `examples/al1050_odf_basis/integrate.py` integrates the
frames (steps 1 and 2; `danmax.py` holds the file and motor readers, the part to change for another beamline). The
{doc}`Al1050 tutorial <../tutorials/examples/al1050_odf_basis/al1050_odf_basis>` then sums the frames into rotation
bins, marks the missing data, estimates the gain from the translations measured twice and scales the rings.
