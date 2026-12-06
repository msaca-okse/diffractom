# Configuration and operator options

## The `cfg` dictionary

The operators take the scan as a plain dictionary, written before any data are loaded. Every key can also be given
as a keyword argument of the operator, by the same name, e.g. `SinglePhaseForwardOperator(cfg, mat, grid, Nx=64)`;
an unknown key or keyword raises. The frame is fixed: the beam runs along +x and the sample turns about +z
({doc}`conventions`).

| Key | Type | Description |
|---|---|---|
| `Nx`, `Ny` | int | Reconstruction grid in voxels. |
| `translations` | (My,) array | Positions of the translation scan, equally spaced, in any length unit (`My` = their number). |
| `rotation_axis_position` | float, optional | Where the beam crosses the rotation axis, in the unit of `translations`; default: the middle of the translations. |
| `voxel_size` | float, optional | Voxel edge in the unit of `translations` (default: one translation step), e.g. half the step for a grid twice as fine as the scan (`Nx`, `Ny` then count the finer voxels; the image stays centered on the rotation axis; coefficients are densities, so their scale does not change). |
| `rotation_angles` | (N_Omega,) array | Rotation angle of every data bin (its center), degrees, any spacing. |
| `rotation_motion` | str | `"continuous"`: the sample turns during the exposure of a bin (the pole figures are integrated over the bin); `"step"`: it stands still. |
| `rotation_bin_width` | float or (N_Omega,), optional | Continuous scans: the rotation each bin covers, degrees; default: the spacing of equally spaced `rotation_angles`. |
| `eta_angles` | (N_eta,) array | Azimuth of every azimuthal bin (its center), degrees, equally spaced (pyFAI: `integrate2d(...).azimuthal`). |
| `eta_0_direction`, `eta_90_direction` | [3] | Where azimuth 0 and 90° point (perpendicular to the beam), sample frame at rotation angle 0. |
| `wavelength` or `energy` | float | Å or keV (exactly one). Sets the ring 2θ of the detector geometry; should match the material's wavelength. |
| `N_Omega_subdivisions`, `N_eta_subdivisions` | int, optional | Equal sub-bins per rotation and azimuthal bin, only with `quadrature="midpoint"`. |

The keys of diffractom ≤ 0.3 (`My`, `N_Omega`, `angle_range`, `cor_offset`, `N_eta`, `eta_angle_range`,
`detector_direction_origin`, `detector_direction_positive_90`, `k_direction_0`, `p_direction_0`) still work, with a
DeprecationWarning and the same results; `diffractom.upgrade_cfg(cfg)` converts such a cfg, e.g. one stored in a
reconstruction file. A cfg cannot mix the two sets.

## Options of `SinglePhaseForwardOperator`

The main keyword arguments; the {doc}`API reference <../api/index>` has all of them.

| Option | Default | What it sets |
|---|---|---|
| `max_gb` | 2 GB (a quarter of the device memory below 8 GB) | GPU memory budget in GB for the batches of orientations processed together. |
| `normalized` | `False` | `True`: every ring has the same weight (data normalized per ring). `False`: each ring scaled by its intensity predicted from structure factors ({doc}`structure-factors`). |
| `pf_mode` | `"auto"` | How the pole-figure matrix is applied: `"sparse"` (stored CSR), `"generated"` (the same sparse matrix, generated again in every call), `"dense"` (batched GEMM); `"auto"` picks from the fill fraction and the memory ({doc}`memory`). |
| `projector` | `"auto"` | Parallel-beam projection: `"native"` or `"fft"` (Fourier slice, needs pyvkfft); `"auto"` uses `"fft"` above 400 × 400 pixels if pyvkfft is installed. |
| `radon_kernel` | `None` (`"trapezoid"`) | Native projector only: the pixel footprint (`"trapezoid"`) or linear interpolation (`"hat"`, the discretization until 0.2.0; reproduces earlier results bitwise). |
| `quadrature` | `"auto"` | How a pole-figure entry is integrated over its (ω, η) bin: Gauss-Legendre with the fewest nodes whose error bound is below `quadrature_tol` (0.05), `"midpoint"`, or a `QuadratureRule`. |
| `pf_cutoff_sigma` | `4.0` | Where each pole's Gaussian is cut to zero, in units of its width. |
| `reserve_coefficient_arrays` | `"auto"` | Coefficient-sized arrays the default sparse budget leaves room for on the GPU: 3 when three of them take at most a quarter of the free GPU memory, else 0 (the solvers then stream the coefficients from host memory). |
| `ctx`, `queue` | `None` | An existing OpenCL context and queue, to share one context between several operators. |

## Choosing the options

When to change the defaults:

- **Coefficients larger than the GPU** (three coefficient arrays of 4 K Ny Nx bytes on the GPU with the arrays
  there): pass NumPy arrays; the solvers then stream the coefficients from host memory (the default
  `reserve_coefficient_arrays="auto"` leaves no room for them on the GPU then). On an A40 a FISTA iteration took the same time either way (10 000 orientations:
  0.36 s against 0.37 s on 120 × 120 pixels, 2.74 s against 2.77 s on 400 × 400; benchmarks/RESULTS.md).
- **`max_gb`**: the budget for the batches of orientations on the GPU. Leave room for the solver's arrays and for
  other processes on a shared GPU; with `verbose=True` the operator prints what it allocated.
- **`pf_mode`**: keep `"auto"`. `"generated"` gives the same results with little memory when the stored matrix
  does not fit; the gradients of the forward model (orientation refinement) need `"sparse"` or `"generated"`.
- **`projector`**: `"auto"` uses the Fourier-slice projector above 400 × 400 pixels when pyvkfft is installed. It
  repeats its 2D FFTs for every subset of the angles, so with many SPDHG subsets on a large grid compare it with
  `"native"`.
- **`quadrature`**: `"auto"` picks the Gauss-Legendre rule with the fewest nodes that keeps every pole-figure entry
  within 5 % of its exact bin integral; kernels much narrower than a rotation or azimuth bin need more nodes, which
  it adds. `"midpoint"` reproduces results from before version 0.3.
- **`normalized`**: `True` with data normalized per ring; `False` with ring intensities from structure factors
  ({doc}`structure-factors`).
