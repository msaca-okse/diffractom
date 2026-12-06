# Geometry and the scan

```{raw} html
<div class="dt-widget" data-widget="scan-explorer" data-mode="full"></div>
```

The frame is fixed: the beam runs along +x and the sample turns about +z (a positive rotation angle turns it
counterclockwise seen from +z). The scan is described by a plain dictionary, `cfg`. Pick a voxel in the figure and
change the rotation range, `rotation_axis_position` or the azimuth directions: the printed `cfg` and the two formulas
follow. The operators evaluate the same formulas.

## The `cfg` dictionary

| Key | Type | Description |
|---|---|---|
| `Nx`, `Ny` | int | Reconstruction grid in voxels. |
| `translations` | (My,) array | Positions of the translation scan, equally spaced, in any length unit (`My` = their number). |
| `rotation_angles` | (N_Omega,) array | Rotation angle of every data bin (its center), degrees, any spacing. Decreasing angles describe the opposite rotation sense. |
| `rotation_motion` | str | `"continuous"`: the sample turns during the exposure of a bin; `"step"`: it stands still. |
| `eta_angles` | (N_eta,) array | Azimuth of every azimuthal bin (its center), degrees, equally spaced (pyFAI: `integrate2d(...).azimuthal`). |
| `eta_0_direction`, `eta_90_direction` | [3] | Where azimuth 0 and 90° point (perpendicular to the beam), in the sample frame at rotation angle 0. |
| `wavelength` or `energy` | float | Å or keV (exactly one); should match the material's wavelength. |
| `rotation_axis_position` | float, optional | Where the beam crosses the rotation axis, in the unit of `translations`; default: the middle of the translations. |
| `voxel_size` | float, optional | Voxel edge in the unit of `translations`; default: one translation step. |
| `rotation_bin_width` | float or (N_Omega,), optional | Continuous scans: the rotation each bin covers, degrees; default: the spacing of the angles. |

For data integrated with pyFAI, `diffractom.geometry_from_pyfai(poni, rotation_axis)` gives `eta_0_direction`,
`eta_90_direction` and `wavelength` (with η = pyFAI's χ), and `diffractom.rotation_angles_from_frames` gives
`rotation_angles` from the angles recorded with the frames ({doc}`preparing-data`).

Every key can also be passed to the operator as a keyword argument of the same name, which overrides the
dictionary: `SinglePhaseForwardOperator(cfg, mat, grid, Nx=64)`. An unknown key raises an error.

The operator's other options have defaults that suit most problems ({doc}`memory`). The one to choose is
`normalized`: `True` when every ring of the data is normalized to the same total ({doc}`preparing-data`), `False`
to predict the ring intensities from structure factors ({doc}`structure-factors`).

## From the scan to the image

The translation index of a voxel follows from the formula in the figure. It assumes that a larger translation
(the order of `translations`) moves the sample towards +y in the lab frame; the sample axes are then
x = −(ix − c) and y = iy − c, with c = (Nx − 1)/2. If your translation motor runs the other way, the reconstruction
comes out turned by 180° about the rotation axis.

- k numbers the orientations of the basis; `x[k]` is the coefficient image of orientation k.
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

The keys of diffractom ≤ 0.3 (`My`, `N_Omega`, `angle_range`, `cor_offset`, `N_eta`, `eta_angle_range`,
`detector_direction_origin`, `detector_direction_positive_90`, `k_direction_0`, `p_direction_0`) and data shaped
`(N_Omega, My, N_eta * N_rings)` still work, with a warning; both will be removed in a future version.
`diffractom.upgrade_cfg(cfg)` converts an old `cfg`. Before version 0.3 diffractom put the crystal axis a along x,
which differs for hexagonal, trigonal, monoclinic and triclinic cells.
