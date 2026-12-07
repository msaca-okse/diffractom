# Geometry and the scan

```{raw} html
<div class="dt-widget" data-widget="scan-explorer" data-mode="full"></div>
```

The frame is fixed: the beam runs along +x and the sample turns about +z (a positive rotation angle turns it
counterclockwise seen from +z). The scan is described by a plain dictionary, `cfg`. Move the voxel and change the
rotation range, `rotation_axis_position` or the azimuth directions: the printed `cfg` and the two formulas below it
follow. The operators evaluate the same formulas.

## The `cfg` dictionary

| Key | Type | Description |
|---|---|---|
| `Nx`, `Ny` | int | Reconstruction grid in voxels; usually `Nx = Ny = My` (one voxel per translation step). |
| `translations` | (My,) array | Positions of the translation scan, equally spaced, in any length unit (`My` = their number). |
| `rotation_angles` | (N_Omega,) array | Rotation angle of every data bin (its center), radians, any spacing. Decreasing angles describe the opposite rotation sense. |
| `rotation_motion` | str | `"continuous"`: the sample turns during the exposure of a bin; `"step"`: it stands still. |
| `eta_angles` | (N_eta,) array | Azimuth of every azimuthal bin (its center), radians, equally spaced (pyFAI: `np.deg2rad(integrate2d(...).azimuthal)`). |
| `eta_0_direction`, `eta_90_direction` | [3] | Where azimuth 0 and π/2 point (perpendicular to the beam), in the sample frame at rotation angle 0. |
| `wavelength` or `energy` | float, optional | Å or keV (at most one); default: the material's wavelength (`wavelength_A` of the `Material`). |
| `rotation_axis_position` | float, optional | Where the beam crosses the rotation axis, in the unit of `translations`; default: the middle of the translations. |
| `voxel_size` | float, optional | Voxel edge in the unit of `translations`; default: one translation step. |
| `rotation_bin_width` | float or (N_Omega,), optional | Continuous scans: the rotation each bin covers, radians; default: the spacing of the angles. |

Every angle in diffractom is in radians, except the lattice angles of a unit cell (degrees, as in CIF files): use
`np.deg2rad` on angles recorded in degrees. A cfg with angles above 4π raises an error (they look like degrees).

For data integrated with pyFAI, `diffractom.geometry_from_pyfai(poni, rotation_axis)` gives `eta_0_direction`,
`eta_90_direction` and `wavelength` (with η = pyFAI's χ), and `diffractom.rotation_angles_from_frames` gives
`rotation_angles` from the angles recorded with the frames ({doc}`preparing-data`).

Every key can also be passed to the operator as a keyword argument of the same name, which overrides the
dictionary: `SinglePhaseForwardOperator(cfg, mat, grid, Nx=64)`. An unknown key raises an error.

The operator option `normalized` (default `"auto"`) follows the material: without atoms (from lattice
parameters) every ring is predicted up to a scale, so the data are divided by their ring totals
({doc}`preparing-data`); with atoms (from a CIF file) the operator predicts every ring's intensity from structure
factors ({doc}`structure-factors`; `normalized=True` normalizes the rings anyway). The other options can stay at
their defaults ({doc}`memory`).

## From the scan to the image

diffractom assumes that a larger translation (the order of `translations`) moves the sample towards +y in the lab
frame. If your translation motor runs the other way, the map comes out turned by 180° about the rotation axis.

- k numbers the orientations of the basis; `x[k]` is the coefficient image of orientation k, an array of rows
  `iy` and columns `ix`. The voxel `x[k, iy, ix]` sits at the sample coordinates x = −(ix − (Nx − 1)/2),
  y = iy − (Ny − 1)/2 (in voxels from the rotation axis). So `plt.imshow(x[k])` shows the slice seen from +z,
  turned by 180° (x points left, y down); `plt.imshow(x[k, ::-1, ::-1])` shows it with x to the right and y up.
- A *segment* is one azimuthal bin η of one ring.
- θ is half the scattering angle of a ring and v the plane normal, in the sample frame, that the detector measures
  at (ω, η). A crystal diffracts there when one of its plane normals lies along v.

## Arrays

| Array | Shape |
|---|---|
| Coefficients `x` | `(K, Ny, Nx)` = `op.coeff_shape`: `x[k]` is the image of orientation k (rows y, columns x) |
| Data `b` | `(N_Omega, My, N_eta, N_rings)` = `op.data_shape` |
| Weights, gain and background of a loss | one per ring `(N_rings,)`, one per segment `(N_eta, N_rings)`, one per (translation, segment) `(My, N_eta, N_rings)` or one per data point |
| Support mask | `(Ny, Nx)`, boolean |

The operators and solvers take and return NumPy arrays (float32).

## Crystal frame

Orientation matrices U map the crystal Cartesian frame to the sample frame, with the crystal frame of ImageD11
(a* along x, b* in the xy-plane), so U from ImageD11 indexing can be used directly.

## Scripts written for diffractom 0.3

Angles were in degrees: wrap them in `np.deg2rad`; parameters named `*_deg` lost the suffix (an old name raises an
error that names the new one). The old cfg keys (`N_Omega`, `angle_range` in degrees, ...), the flat data shape and
the solver classes (`SPDHGPoisson`, `FISTAHuber`, ...) still work, with a warning; `diffractom.upgrade_cfg(cfg)`
converts an old `cfg` (CHANGELOG: the full list).
