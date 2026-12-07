# Preparing your data

diffractom fits one number per rotation step ω, translation y, azimuthal bin η and ring: an array of shape
`(N_Omega, My, N_eta, N_rings)`, the shape the operators take and return.

1. **Integrate every frame** with pyFAI (`integrate2d` in q or 2θ, with the detector mask, solid-angle and
   polarization corrections) and sum each ring over a window around its peak. Rings close to each other can share
   a window; the material then needs all their reflections ({doc}`multi-phase`).
2. **Sort by translation and rotation.** Summing neighboring rotation steps into one bin makes every iteration
   faster (the Al1050 example sums 6 frames per bin); average repeated translations. Half turns (0–180°) and full
   turns both work; `rotation_angles` holds the center of every rotation bin ({doc}`geometry`). Two helpers fill
   most of `cfg`:

   ```python
   # omega: the recorded angle of every frame (radians); "start", "center" or "end": where in the frame's
   # rotation it was recorded; 6 frames summed per bin
   cfg["rotation_angles"] = diffractom.rotation_angles_from_frames(np.deg2rad(omega), "start", 6)
   # a .poni file (or a pyFAI AzimuthalIntegrator) and the rotation axis, "up" or "down" in the lab (the direction
   # about which a positive angle turns the sample counterclockwise): eta_0/90 directions and the wavelength
   cfg.update(diffractom.geometry_from_pyfai("detector.poni", "up"))
   cfg["eta_angles"] = np.deg2rad(chi)   # the chi bin centers of pyFAI's integrate2d (degrees)
   ```
3. **Mark missing data.** Segments behind detector gaps or the beamstop, or partly off the detector, get weight 0
   in the loss: `Poisson(b, weights=w)` with one weight per ring, per (η, ring), per (translation, segment) or per
   data point. `diffractom.utils.segment_coverage(two_theta, eta, solid_angle, valid, ring_edges, eta_edges)`
   gives the covered fraction of every segment from the detector's pixel maps; give weight 0 to segments that are
   not fully covered, e.g. `weights = (coverage > 0.99).astype(np.float32)`.
4. **The counting gain.** The Poisson loss needs the gain: data units per detected photon. Get it with
   `pyfai_gain` from the integration settings, or with `gain_from_pairs` from translations measured twice
   ({ref}`gain-and-background`). Whatever factor the data are multiplied by (ring normalization, averaging
   repeats), multiply the gain by the same factor.
5. **Background.** Diffuse scattering under the rings is not part of the model: subtract it in the reduction
   (before normalizing), or give it to the Poisson loss as `background=` ({ref}`gain-and-background`).
6. **Normalize the rings.** With `normalized=True` every ring is predicted up to a scale, so divide each ring by
   its total over all data points, `ring_totals = b.sum(axis=(0, 1, 2))`, `b = b / ring_totals`, and the gain by
   the same factor. (With a material
   from a CIF file the ring intensities can be predicted from structure factors instead, {doc}`structure-factors`.)

The Al1050 example does all of this for DanMAX HDF5 files: `examples/al1050_odf_basis/integrate.py` (pyFAI
integration of all frames over 14 ring windows, with the detector mask and the polarization correction),
`danmax.py` (the frame and motor readers, the part to adapt to other beamlines) and `integrated_data.py` (the
reader of the integrated array); the {doc}`Al1050 tutorial <../tutorials/examples/al1050_odf_basis/al1050_odf_basis>`
sorts, bins and averages the repeated translations.
