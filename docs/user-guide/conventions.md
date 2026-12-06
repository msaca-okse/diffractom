# Geometry and conventions

```{raw} html
<div class="dt-widget" data-widget="scan-explorer" data-mode="full"></div>
```

The figure uses the geometry of {doc}`../getting-started/first-reconstruction`. The frame is fixed: the beam
runs along +x and the sample turns about +z (a positive rotation angle turns it counterclockwise seen from +z).
Pick a voxel and change the rotation range, `rotation_axis_position` or the azimuth directions; the printed `cfg`
and the two formulas follow. The operators evaluate the same formulas (checked on a
single voxel against the forward operator).

- k numbers the orientations of the basis; x[k] is the coefficient image of orientation k.
- A *segment* is one azimuthal bin η of one ring; the data are indexed by (rotation bin, translation, azimuthal
  bin, ring).
- θ is half the scattering angle of the ring, and v is the plane normal, in the sample frame, that the detector
  measures at (ω, η). A crystal diffracts there when one of its plane normals lies along v.

The formula for the translation index links the image pixels to the scan. It assumes that a larger translation
index (the order of `translations`) moves the sample towards +y in the lab frame; then the sample axes are x = −(ix − c) and y = iy − c, with
c = (Nx − 1)/2. If your translation motor runs the other way, the reconstruction comes out turned by 180° about
the rotation axis.

## Directions and angles

The beam (+x) and the rotation axis (+z) are fixed. The two azimuth directions are given in the sample frame at
rotation angle 0:

| Key | Meaning |
|---|---|
| `eta_0_direction` | direction of η = 0 (perpendicular to the beam) |
| `eta_90_direction` | direction of η = 90° |

`rotation_angles` holds the center of every rotation bin in degrees. With `rotation_motion="continuous"` the
pole-figure part integrates over each bin (width: the spacing, or `rotation_bin_width`) and the projection is taken
at the bin center; with `"step"` the sample stands still at each angle. Decreasing angles describe the opposite
rotation sense. `rotation_axis_position` is where the beam crosses the rotation axis, in the unit of
`translations`. `eta_angles` holds the azimuthal bin centers. For data integrated with pyFAI,
`diffractom.geometry_from_pyfai(poni, rotation_axis)` gives `eta_0_direction`, `eta_90_direction` and
`wavelength` with η = pyFAI's χ; `rotation_axis` ("up" or "down" in pyFAI's lab frame) is the direction about
which positive rotation angles turn the sample.

## Crystal frame

Orientation matrices U map the crystal Cartesian frame to the sample frame, with the crystal frame of ImageD11
(Busing & Levy: a* along x, b* in the xy-plane, c along z), so U from ImageD11 indexing can be used directly.
Before version 0.3 diffractom put a along x, which differs for hexagonal, trigonal, monoclinic and triclinic cells
(by 30° about c for hexagonal ones); cubic, tetragonal and orthorhombic results are unchanged.

## Arrays

| Array | Shape | Memory order |
|---|---|---|
| Coefficients `x` | `(K, Ny, Nx)`: `x[k]` is the image of orientation k (rows y, columns x) | C |
| Data `b` (single-phase operator) | `(N_Omega, My, N_eta, N_rings)` | C |
| Weights, gain and background of a loss (`Poisson`, `LeastSquares`, `Huber`) | one per ring `(N_rings,)`, one per segment `(N_eta, N_rings)`, one per (translation, segment) `(My, N_eta, N_rings)` or one per data point | C |
| Support mask | `(Ny, Nx)`, boolean | C |

All arrays are float32 and C-contiguous; `op.coeff_shape` and `op.data_shape` give the shapes. The solvers and
`direct` / `adjoint` take NumPy arrays (converted to C-contiguous float32 if needed; the coefficients are then
streamed through the GPU) or `pyopencl.array.Array` objects on the operator's queue (`op.queue`), which must
already be C-contiguous float32 of the right shape; otherwise a `ValueError` or `TypeError` says what is wrong.
Data shaped `(N_Omega, My, N_eta * N_rings)`, the form before version 0.4, still work with a DeprecationWarning.

Reconstruction files written by the companion notebooks store `coeffs` as `(K, Ny, Nx)` with
`attrs["axes"] = "(K, Ny, Nx)"`.
