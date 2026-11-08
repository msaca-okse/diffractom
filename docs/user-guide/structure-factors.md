# Ring intensities from structure factors

With `normalized=True` the operator predicts every ring up to a scale, so the data are usually divided by their
ring totals. A material built from a CIF file (any space group; `Material.from_cif`, or `Material.from_sites` for a
list of atoms) also predicts the ring intensities: m |F|² with the Debye-Waller factor, the Lorentz factor of a
rotation scan and a factor for how the data were reduced (`IntensityModel`; the theory is in the docstring of
`diffractom.crystallography.intensity`). For one phase, put the rings on their physical scale and keep the
ring-normalised operator:

```python
from diffractom import IntensityModel
from diffractom.crystallography import ring_scale_factors

mat = Material.from_cif("aluminum.cif", wavelength_A=wavelength, hkl_list=hkl_list)
mat.set_displacement(B=0.85)   # only if the CIF has no displacement parameters
model = IntensityModel(data="q_bin_mean")   # pyFAI integrate2d means in q bins, summed per ring
b = (data * ring_scale_factors(mat, wavelength, model)).reshape(N_Omega, My, N_eta * N_rings)
```

`normalized=False, intensity_model=model` instead multiplies every ring by its predicted intensity, so
coefficients of different phases share one scale. Unnormalised intensities need the background under the rings
removed in the data reduction and segments partly off the detector excluded (`diffractom.utils.segment_coverage`).

:::{media}
:light: ring_factors_light.webp
:dark: ring_factors_dark.webp
:alt: Animation: points for the strength of each aluminium ring, starting equal and changing as factors are applied (multiplicity, structure factor, Lorentz factor, data reduction), ending on top of the strengths measured from simulated data.
:width: 1280
:height: 640

The predicted strength of every aluminium ring, built up one factor at a time. The open circles are the ring strengths in simulated data of
an aluminium sample with 10° mosaicity. The simulation uses the same physics (and its form-factor table is used here), so this checks that
the chain of factors is complete: 2 % rms difference after one overall scale, with no fit per ring. On measured Al1050 data, the same model
matches the background-subtracted rings to 3.9 % rms, with a Debye-Waller B of 0.85 Å² (`Material.set_displacement`).
:::
