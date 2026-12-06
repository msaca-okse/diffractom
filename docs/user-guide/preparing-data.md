# Preparing your data

diffractom fits one number per rotation step ω, translation y, azimuthal bin η and ring: an array of shape
`(N_Omega, My, N_eta, N_rings)`, the shape the operators take and return.

1. **Integrate every frame** with pyFAI (`integrate2d` in q or 2θ, with the detector mask, solid-angle and
   polarization corrections) and sum each ring over a window around its peak. Rings close to each other can share
   a window; the material then needs all their reflections ({doc}`multi-phase`).
2. **Sort by translation and rotation.** Summing neighboring rotation steps into one bin makes every iteration
   faster (the Al1050 example sums 6 frames per bin); average repeated translations. Half turns (0–180°) and full
   turns both work; `rotation_angles` holds the center of every rotation bin ({doc}`geometry`).
   `diffractom.rotation_angles_from_frames(omega, label, frames_per_bin)` gives them from the frames' recorded
   angles (`label`: `"start"`, `"center"` or `"end"`, the point of each frame's rotation where the angle was
   recorded), and `diffractom.geometry_from_pyfai(poni, rotation_axis)` returns a dictionary with the azimuth
   directions and the wavelength to merge into `cfg` (`rotation_axis`: `"up"` or `"down"` in pyFAI's frame), with
   `eta_angles` = the χ bin centers of `integrate2d`.
3. **Mark missing data.** Segments behind detector gaps or the beamstop, or partly off the detector, get weight 0
   in the loss: `Poisson(b, weights=w)` with one weight per ring, per (η, ring), per (translation, segment) or per
   data point
   (`diffractom.utils.segment_coverage` finds segments partly off the detector).
4. **The counting gain.** For the Poisson loss, the data units per detected photon: `pyfai_gain` from the
   integration's settings, or `gain_from_pairs` from translations recorded twice ({doc}`data-terms`). Rescaling
   the data (per ring, or averaging repeats) rescales the gain with them.
5. **Normalize the rings.** With `normalized=True` every ring is predicted up to a scale, so divide each ring by
   its total over all data points, `b / b.sum(axis=(0, 1, 2))`, and the gain by the same factor. (With a material
   from a CIF file the ring intensities can be predicted from structure factors instead, {doc}`structure-factors`.)

The Al1050 example does all of this for DanMAX HDF5 files: `examples/al1050_odf_basis/integrate.py` (pyFAI
integration of all frames over 14 ring windows, with the detector mask and the polarization correction),
`danmax.py` (the frame and motor readers, the part to adapt to other beamlines) and `integrated_data.py` (the
reader of the integrated array); the {doc}`Al1050 tutorial <../tutorials/examples/al1050_odf_basis/al1050_odf_basis>`
sorts, bins and averages the repeated translations.
