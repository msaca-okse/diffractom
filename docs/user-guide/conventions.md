# Geometry and conventions

:::{placeholder} Conventions explorer
:kind: interactive figure

A 3D view of the scan that follows a `cfg` typed into the page: the sample frame, the beam (`p_direction_0`), the
rotation axis (`k_direction_0`) and the rotation sense of `angle_range`, the translation and `cor_offset`, the
detector with η = 0 (`detector_direction_origin`) and η = 90° (`detector_direction_positive_90`), the image axes
of the coefficient array, and the crystal frame of an orientation matrix U. Every statement it shows will be
checked against the operator (a point source in one voxel, projected and traced back) before it goes on the page.
:::

## Directions and angles

All directions are given in the sample frame at rotation angle 0:

| Key | Meaning |
|---|---|
| `p_direction_0` | beam direction |
| `k_direction_0` | rotation axis |
| `detector_direction_origin` | direction of η = 0 on the detector |
| `detector_direction_positive_90` | direction of η = 90° on the detector |

`angle_range` gives the rotation range of the scan in degrees. The rotation steps are `N_Omega` equal bins over
it: the pole-figure part integrates over each bin and the projection is taken at the bin centre. A decreasing range
describes the opposite rotation sense. `cor_offset` is the distance of the rotation axis from the centre of the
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
| Weights (`FISTAHuber`, `FISTAL2`) | `N_eta * N_rings` elements, e.g. `(N_eta, N_rings)` | C |
| Support mask | `(Ny, Nx)`, boolean | C |

All arrays are float32 and C-contiguous; `op.coeff_shape` and `op.data_shape` give the shapes. The solvers and
`direct` / `adjoint` take NumPy arrays (converted to C-contiguous float32 if needed; the coefficients are then
streamed through the GPU) or `pyopencl.array.Array` objects on the operator's queue (`op.queue`), which must
already be C-contiguous float32 of the right shape; otherwise a `ValueError` or `TypeError` says what is wrong.

Reconstruction files written by the companion notebooks store `coeffs` as `(K, Ny, Nx)` with
`attrs["axes"] = "(K, Ny, Nx)"`.
