# Preparing your data

The standard forward model (`SinglePhaseForwardOperator`) fits azimuthally integrated data: one number per
*segment*, one azimuthal bin of one ring, for every rotation bin and translation, in an array `b` of shape
`(N_Omega, My, N_eta, N_rings)`. This page computes `b` from the detector frames with pyFAI, together with two
arrays the fit also needs: `weights`, which mark missing data, and `gain`, which converts the values to photon
counts.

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

## 1. Integrate every frame

```python
import numpy as np
import pyFAI

# the detector geometry, from a calibration
ai = pyFAI.load("detector.poni")
# nonzero: pixels to ignore (gaps, beamstop, hot pixels)
mask = np.load("mask.npy")

# the q range of every ring (nm^-1): 1.2 nm^-1 around its peak
# (mat: the Material; d in Angstrom)
q_rings = 2 * np.pi / mat.d_spacings() * 10
ring_ranges = [(q - 0.6, q + 0.6) for q in q_rings]

res = ai.integrate2d(frame, npt_rad=600, npt_azim=360,
                     unit="q_nm^-1", mask=mask,
                     radial_range=(min(q_rings) - 1, max(q_rings) + 1),
                     polarization_factor=0.99)
# in_ring[r, p]: radial bin r lies in the q range of ring p
in_ring = np.stack([(res.radial >= lo) & (res.radial < hi)
                    for lo, hi in ring_ranges], axis=1)
values = res.intensity @ in_ring    # (N_eta, N_rings)
```

`integrate2d` divides the detector into bins of q (`npt_rad`) and azimuth η (`npt_azim`, which becomes `N_eta`).
`res.intensity` has one value per bin, shape `(N_eta, npt_rad)`. Summing the bins inside a ring's q range gives
one value per segment.

- **Ring ranges.** Make each range wide enough to hold its peak at every η, and keep neighboring ranges apart.
  Use several radial bins per range (here about 10).
- **Corrections.** pyFAI corrects for the solid angle by default. Set `polarization_factor` for your beamline (about
  0.99 for a synchrotron with horizontal polarization). Do not correct for the Lorentz factor; the model includes it.
- **η.** Use pyFAI's azimuth χ as `eta_angles` (in radians). χ is measured in the stored image, from its column axis
  (χ = 0) towards its row axis (χ = 90°), whatever the poni's `orientation`, so whether it turns right- or
  left-handed about the beam depends on how your detector reads out its image. Tell `geometry_from_pyfai` the
  readout (`rows="down", columns="right"` for pixel (0, 0) at the top left, seen from the sample); it returns
  `eta_0_direction`, `eta_sign` and the wavelength ({doc}`geometry`).

## 2. Sort the frames into the data array

```python
b = np.zeros((N_Omega, My, N_eta, N_rings), np.float32)
for j in range(My):                  # translations
    for i in range(N_Omega):         # rotation angles
        res = ai.integrate2d(read_frame(i, j), ...)
        b[i, j] = res.intensity @ in_ring
```

`read_frame` is your reader of the beamline's files. To make the fit faster, sum groups of `n` consecutive frames
into one rotation bin. `cfg["rotation_angles"]` holds the center of every bin:

```python
# omega: the rotation angle recorded with every frame (here in
# degrees); "start": recorded when the frame's exposure started
# ("center", "end")
cfg["rotation_angles"] = diffractom.rotation_angles_from_frames(
    np.deg2rad(omega), "start", n)
```

## 3. Mark missing data

A segment whose ring range runs into a detector gap, the beamstop or the detector edge has too low a value. Give it
weight 0:

```python
# res.count: the number of unmasked pixels in every bin (the same for
# every frame); covered: every radial bin of the ring has pixels
n_full = (res.count > 0).astype(int) @ in_ring
covered = n_full == in_ring.sum(axis=0)
weights = covered.astype(np.float32)        # (N_eta, N_rings)
```

On Al1050, 23 % of the segments get weight 0 (blank in the figure). The Al1050 example also gives weight 0 to the
η bins within 10° of the rotation axis: spots there cross the diffraction condition at a grazing angle.

## 4. The gain

The Poisson loss ({doc}`data-terms`) needs the data in photon counts. A value made of few photons is noisier
than one made of many, and the loss weights every data point by its own noise.

pyFAI's values are not photon counts. For every bin, `res.intensity` is the bin's counts divided by the sum of its
pixels' correction factors (`res.sum_signal / res.sum_normalization`): about the mean count per pixel, corrected for
solid angle and polarization. A value v therefore stands for v / g photons, with the *gain*
g = 1 / `res.sum_normalization`. For a segment, average g over the ring's radial bins:

```python
# (N_eta, npt_rad), the same for every frame
norm = res.sum_normalization
g = np.where(norm > 0, 1 / np.where(norm > 0, norm, 1), 0)
# (N_eta, N_rings): data units per photon
gain = (g @ in_ring) / in_ring.sum(axis=0)
```

On Al1050, the gain runs from 0.27 for the innermost ring to 0.08 for the outermost (outer rings have more pixels per
bin), and v / g matches the photon count of every segment to within a few percent. `diffractom.pyfai_gain`
computes the same from the integration settings.

When you change the scale of the data, change the gain by the same factor. Summing frames keeps it (the counts add
up); the mean of two measurements halves it; scaling the rings (step 5) multiplies it by the ring's factor.

If some translations were measured twice, `diffractom.gain_from_pairs(first, second)` estimates the gain from the
scatter between the two measurements. It also counts noise other than photon statistics, such as beam drift.
Simulated data without noise need no gain.

## 5. Scale the rings

A material made from lattice parameters (`Material.from_lattice_parameters`) does not know how bright each ring is,
so the operator predicts every ring with the same total. Scale the measured rings to a common total, and the gain
with them:

```python
ring_totals = b.sum(axis=(0, 1, 2))        # (N_rings,)
scale = ring_totals.mean() / ring_totals
b, gain = b * scale, gain * scale
```

A material from a CIF file predicts each ring's intensity from structure factors; then skip this step
({doc}`structure-factors`).

## The result

`b`, `weights` and `gain` go into the loss: `Poisson(b, gain=gain, weights=weights)` ({doc}`data-terms`).

The model has no background term. If the rings sit on strong diffuse scattering, estimate it from the radial bins
just outside each ring's range and give it to the loss as `background=` (same shapes as `weights`, or one value per
data point).

The Al1050 example does all of this for DanMAX files: `examples/al1050_odf_basis/integrate.py` integrates the
frames (steps 1 and 2; `danmax.py` holds the file and motor readers, the part to change for another beamline). The
{doc}`Al1050 tutorial <../tutorials/examples/al1050_odf_basis/al1050_odf_basis>` then sums the frames into rotation
bins, marks the missing data, estimates the gain from the translations measured twice and scales the rings.
