# Geometry and the scan

The sample turns about a rotation axis and is moved sideways through a narrow beam. At every rotation angle ω and
translation, the detector records the diffraction rings. A dictionary, `cfg`, describes this scan. In the figure,
choose a rotation bin, a translation and a voxel, and change the scan settings; the `cfg` printed below the figure
follows.

```{raw} html
<div class="dt-widget" data-widget="scan-explorer" data-mode="full"></div>
```

## Axes

By default the beam runs along +x and the sample turns about +z. A positive rotation angle turns the sample
counterclockwise, seen from +z (right-hand rule). y = z × x completes the right-handed frame. The axes turn with
the sample and coincide with the laboratory axes at rotation angle 0. All directions in `cfg` and all orientations
(rotation matrices from the crystal axes to these axes) refer to them.

If your beamline or your sample has its own axes, give the beam and the rotation axis in them, and diffractom uses
those axes:

| Your axes | `beam_direction` | `rotation_axis` |
|---|---|---|
| diffractom's default | `[1, 0, 0]` | `[0, 0, 1]` |
| x horizontal, y up, z along the beam (e.g. cSAXS); the sample turns about y | `[0, 0, 1]` | `[0, 1, 0]` |
| sample axes (RD, TD, ND); at rotation angle 0, RD lies along the rotation axis and ND along the beam | `[0, 0, 1]` | `[1, 0, 0]` |

`eta_0_direction` is then given in your axes, and so are orientations: those of the basis you give the operator,
and those it returns (`op.orientations`). Pole figures and orientation maps of the result refer to your axes. If a
positive rotation angle turns the sample clockwise seen from the tip of your axis, point `rotation_axis` the other
way (e.g. `[0, -1, 0]`).

## The `cfg` dictionary

| Key | Description |
|---|---|
| `Nx`, `Ny` | Size of the reconstructed image, in voxels. Usually both equal the number of translations. |
| `translations` | Positions of the translation scan, equally spaced, in any length unit. |
| `rotation_angles` | Rotation angle at the center of every rotation bin (radians). |
| `rotation_motion` | `"continuous"`: the sample turns during each exposure; `"step"`: it stands still. |
| `eta_angles` | Azimuth η at the center of every azimuthal bin on the detector (radians, equally spaced). |
| `eta_0_direction` | Where η = 0 points, seen from the sample at rotation angle 0: a unit vector perpendicular to the beam. η turns right-handed about the beam: η = 90° points along `beam_direction` × `eta_0_direction` (unless `eta_sign` is −1). |
| **Optional** | |
| `eta_sign` | `-1` if your η turns the other way (left-handed about the beam: η = 90° along `eta_0_direction` × `beam_direction`). Default `+1`. `geometry_from_pyfai` gives it. |
| `beam_direction`, `rotation_axis` | Your axes (above). Default `[1, 0, 0]` and `[0, 0, 1]`. |
| `wavelength` or `energy` | Å or keV. Default: the material's wavelength. |
| `rotation_axis_position` | Where the beam crosses the rotation axis, in the unit of `translations`. Default: the middle of the translations. |
| `voxel_size` | Voxel edge, in the unit of `translations`. Default: one translation step. |
| `rotation_bin_width` | Continuous scans: the rotation of each bin (radians). Default: the spacing of `rotation_angles`. |

All angles are in radians (`np.deg2rad`), except the angles of a unit cell, which are in degrees as in CIF files.

For data integrated with pyFAI ({doc}`preparing-data`), pyFAI's χ bins are the `eta_angles`, and one call gives
the rest from how the detector reads out its image:

```python
res = ai.integrate2d(frame, npt_rad, npt_azim, ...)
cfg["eta_angles"] = np.deg2rad(res.azimuthal)          # pyFAI's chi, as is
cfg.update(diffractom.geometry_from_pyfai(
    "detector.poni",
    "up",              # a positive rotation angle turns the sample counterclockwise seen from above ("down": clockwise)
    rows="down",       # the row index grows downwards on the detector, seen from the sample
    columns="right",   # the column index grows to the right, seen from the sample
    frame=cfg))        # gives eta_0_direction, eta_sign and wavelength
```

`rows` and `columns` are each `"up"`, `"down"`, `"left"` or `"right"`, seen from the sample looking downstream.
pyFAI's χ turns from the stored image's column axis towards its row axis, whatever the poni's `orientation`, so its
sense about the beam depends on this readout. DanMAX's Pilatus: `rows="down", columns="right"` (pixel (0, 0) top
left). pyFAI's native orientation and ESRF ID11: `rows="up", columns="right"` (bottom left). An ImageD11 parameter
file says the same: o11 = −1 means rows `"down"`, +1 `"up"`; o22 = −1 means columns `"right"`, +1 `"left"` (with
o12 and o21 nonzero the image is transposed: o21 = −1 rows `"right"`, +1 `"left"`; o12 = −1 columns `"down"`, +1
`"up"`). If unsure, look at a frame with a shadow of something whose place you know, e.g. the beamstop holder.

`frame=cfg` returns the directions in the axes of `cfg` (the default axes if it has no `beam_direction` and
`rotation_axis`).

## Translations and the image

diffractom assumes that the sample moves towards +y as the translation index of the data grows (y = rotation_axis ×
beam_direction). If your stage moves it the other way, reverse both the data and the positions:
`b = b[:, ::-1]` and `translations = translations[::-1]`.

The reconstruction `x` has shape `(K, Ny, Nx)`. `x[k]` is the image of orientation k: a slice perpendicular to the
rotation axis, centered on it. The row index grows along y, the column index along −x (x: the beam direction at
rotation angle 0). To show the slice seen from the tip of the rotation axis, with x to the right and y up:

```python
plt.imshow(x[k, ::-1, ::-1])
```

## Shapes

| Array | Shape |
|---|---|
| Data `b` | `(N_Omega, My, N_eta, N_rings)` = `op.data_shape`: rotation bins, translations, azimuthal bins, rings |
| Coefficients `x` | `(K, Ny, Nx)` = `op.coeff_shape`: orientations of the basis, image rows, image columns |
| `weights`, `gain`, `background` of a loss | `(N_rings,)`, `(N_eta, N_rings)`, `(My, N_eta, N_rings)` or the shape of `b` |
| Support mask | `(Ny, Nx)`, boolean |

The operators and solvers take and return NumPy arrays (float32).
