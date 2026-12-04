# Geometry and conventions

```{raw} html
<div class="dt-widget" data-widget="scan-explorer" data-mode="full"></div>
```

The figure uses the geometry of {doc}`../getting-started/first-reconstruction`: rotation axis `k_direction_0`
along z, beam `p_direction_0` along x. Pick a voxel and change `angle_range`, `cor_offset` or the detector
directions; the printed `cfg` and the two formulas follow. The operators evaluate the same formulas (checked on a
single voxel against the forward operator).

- k numbers the orientations of the basis; x[k] is the coefficient image of orientation k.
- A *segment* is one azimuthal bin η of one ring; the data are indexed by (rotation step, translation, segment).
- θ is half the scattering angle of the ring, and v is the plane normal, in the sample frame, that the detector
  measures at (ω, η). A crystal diffracts there when one of its plane normals lies along v.

The formula for the translation index links the image pixels to the scan. It assumes that a larger translation
index moves the sample towards +y in the lab frame; then the sample axes are x = −(ix − c) and y = iy − c, with
c = (Nx − 1)/2. If your translation motor runs the other way, the reconstruction comes out turned by 180° about
the rotation axis.

## Directions and angles

All directions are given in the sample frame at rotation angle 0:

| Key | Meaning |
|---|---|
| `p_direction_0` | beam direction |
| `k_direction_0` | rotation axis |
| `detector_direction_origin` | direction of η = 0 on the detector |
| `detector_direction_positive_90` | direction of η = 90° on the detector |

`angle_range` gives the rotation range of the scan in degrees. The rotation steps are `N_Omega` equal bins over
it: the pole-figure part integrates over each bin and the projection is taken at the bin center. A decreasing range
describes the opposite rotation sense. `cor_offset` is the distance of the rotation axis from the center of the
translation range, in translation steps. The azimuthal bins are `N_eta` equal bins over `eta_angle_range`
(default [0, 360] degrees).

## Crystal frame

Orientation matrices U map the crystal Cartesian frame to the sample frame, with the crystal frame of ImageD11
(Busing & Levy: a* along x, b* in the xy-plane, c along z), so U from ImageD11 indexing can be used directly.
Before version 0.3 diffractom put a along x, which differs for hexagonal, trigonal, monoclinic and triclinic cells
(by 30° about c for hexagonal ones); cubic, tetragonal and orthorhombic results are unchanged.

## Arrays

| Array | Shape | Memory order |
|---|---|---|
| Coefficients `x` | `(K, Ny, Nx)`: `x[k]` is the image of orientation k (rows y, columns x) | C |
| Data `b` (single-phase operator) | `(N_Omega, My, N_eta * N_rings)`, i.e. `(N_Omega, My, N_eta, N_rings)` flattened with rings fastest | C |
| Weights of a loss (`Poisson`, `LeastSquares`, `Huber`) | one per segment, `(N_eta, N_rings)` or `N_eta * N_rings`; one per (translation, segment); or one per data point | C |
| Support mask | `(Ny, Nx)`, boolean | C |

All arrays are float32 and C-contiguous; `op.coeff_shape` and `op.data_shape` give the shapes. The solvers and
`direct` / `adjoint` take NumPy arrays (converted to C-contiguous float32 if needed; the coefficients are then
streamed through the GPU) or `pyopencl.array.Array` objects on the operator's queue (`op.queue`), which must
already be C-contiguous float32 of the right shape; otherwise a `ValueError` or `TypeError` says what is wrong.

Reconstruction files written by the companion notebooks store `coeffs` as `(K, Ny, Nx)` with
`attrs["axes"] = "(K, Ny, Nx)"`.
